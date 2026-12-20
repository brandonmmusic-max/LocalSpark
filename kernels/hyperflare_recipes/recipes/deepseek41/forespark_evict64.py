# SPDX-License-Identifier: Apache-2.0
"""Fixed-capacity LiteTree packing, EVICT scheduling and draft-only MoE routing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    _TRITON_AVAILABLE = False
else:
    _TRITON_AVAILABLE = True

SOLODSPARK_RAGGED_MAX_TREE_BATCH = 64
FORESPARK_STATIC_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128)


@dataclass(frozen=True)
class RaggedTreePackingConfig:
    m_total: int = 64
    min_budget_per_active_req: int = 1
    max_budget_per_active_req: int = 10
    allow_overflow_trim: bool = True

    def __post_init__(self):
        if self.m_total not in FORESPARK_STATIC_BUCKETS:
            raise ValueError(f"m_total must be one of {FORESPARK_STATIC_BUCKETS}")
        if not 1 <= self.min_budget_per_active_req <= self.max_budget_per_active_req:
            raise ValueError("expected 1 <= min_budget <= max_budget")


@dataclass(frozen=True)
class RaggedTreePackedBatch:
    """Live prefixes in request order. Tail requests are 0 (safe page-table index).

    positions == -1 marks padding, not the request ID. Empty rows repeat the
    preceding offset. live_counts[1] counts only rows that got a root.
    """

    token_ids: torch.Tensor
    positions: torch.Tensor
    requests: torch.Tensor
    parents: torch.Tensor
    global_parents: torch.Tensor
    query_start_loc: torch.Tensor
    lengths: torch.Tensor
    live_counts: torch.Tensor
    m_total: int

    @property
    def utilization(self) -> float:
        """Read outside graph capture only: materializing a float synchronizes."""
        return self.live_counts[0].item() / self.m_total


def _check_batch(batch, width, active, m_total, device):
    if not 1 <= batch <= SOLODSPARK_RAGGED_MAX_TREE_BATCH or width < 1:
        raise ValueError("expected 1..64 requests and a nonempty tree width")
    if active.shape != (batch,) or active.device != device:
        raise ValueError("active must have shape [B] on the input device")
    if m_total not in FORESPARK_STATIC_BUCKETS:
        raise ValueError(f"m_total must be one of {FORESPARK_STATIC_BUCKETS}")


def allocate_ragged_tree_budgets(
    marginal_utilities: torch.Tensor,
    active: torch.Tensor,
    *,
    m_total: int,
    min_budget: int = 1,
    max_budget: int = 10,
) -> torch.Tensor:
    """Greedily extend active prefixes, breaking ties by lowest request ID.

    Give out mandatory levels round-robin in request order. If even the roots
    do not fit, rank active roots by utility instead. The input is [B, K],
    including root gain in column zero. All valid gains must be nonnegative.
    """
    batch, width = marginal_utilities.shape
    device = marginal_utilities.device
    _check_batch(batch, width, active, m_total, device)
    if not 1 <= min_budget <= max_budget:
        raise ValueError("expected 1 <= min_budget <= max_budget")
    cap = min(max_budget, width)
    floor = min(min_budget, cap)
    gains = marginal_utilities if marginal_utilities.is_floating_point() else marginal_utilities.double()
    if marginal_utilities.is_cuda and _TRITON_AVAILABLE:
        result = torch.empty(batch, device=device, dtype=torch.int32)
        torch.library.wrap_triton(_forespark_ragged_budget_kernel)[(1,)](
            gains.contiguous(),
            active.bool().contiguous(),
            result,
            B=batch,
            K=width,
            M=m_total,
            FLOOR=floor,
            CAP=cap,
            BLOCK=triton.next_power_of_2(batch),
            num_warps=1,
        )
        return result

    # No data-dependent shapes or host reads on the accelerator fallback.
    on = active.bool()
    n_active = on.sum(dtype=torch.int32)
    count = n_active.clamp_min(1)
    rank = on.cumsum(0, dtype=torch.int32)
    base = (m_total // count + (rank <= m_total % count)).clamp_max(floor)
    budgets = torch.where(on & (count <= m_total), base, 0)
    limit = torch.where(count > m_total, 1, cap)
    rows = torch.arange(batch, device=device)
    remaining = (n_active * limit).clamp_max(m_total) - budgets.sum()
    steps = int(remaining) if device.type == "cpu" else min(m_total, batch * cap)
    for step in range(steps):
        valid = on & (budgets < limit) & (step < remaining)
        next_gain = gains[rows, budgets.clamp_max(cap - 1).long()]
        winner = next_gain.masked_fill(~valid, -torch.inf).argmax()
        budgets += valid & (rows == winner)
    return budgets


def pack_ragged_tree_verify_metadata(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_positions: torch.Tensor,
    budgets: torch.Tensor,
    active: torch.Tensor,
    *,
    m_total: int,
) -> RaggedTreePackedBatch:
    """Pack parent-before-child trees. Excess input prefixes trim in row order."""
    batch, width = tree_tokens.shape
    device = tree_tokens.device
    _check_batch(batch, width, active, m_total, device)
    if tree_tokens.shape != tree_parents.shape or tree_tokens.shape != tree_positions.shape:
        raise ValueError("tree inputs must have matching [B, K] shapes")
    if budgets.shape != (batch,) or any(x.device != device for x in (tree_parents, tree_positions, budgets)):
        raise ValueError("expected [B] budgets and all inputs on the same device")
    if tree_tokens.is_cuda and _TRITON_AVAILABLE:

        def empty(n, dtype=torch.int32):
            return torch.empty(n, device=device, dtype=dtype)

        outputs = (
            empty(m_total, torch.int64),
            empty(m_total, torch.int64),
            empty(m_total),
            empty(m_total),
            empty(m_total),
            empty(batch + 1),
            empty(batch),
            empty(2),
        )
        torch.library.wrap_triton(_pack_ragged_tree_metadata_kernel)[(1,)](
            tree_tokens.contiguous(),
            tree_parents.contiguous(),
            tree_positions.contiguous(),
            budgets.int().contiguous(),
            active.bool().contiguous(),
            *outputs,
            B=batch,
            K=width,
            M=m_total,
            BLOCK=triton.next_power_of_2(batch),
        )
        return RaggedTreePackedBatch(*outputs, m_total)

    lengths = torch.where(active.bool(), budgets.int().clamp(0, width), 0)
    ends = lengths.cumsum(0, dtype=torch.int32).clamp_max(m_total)
    qsl = torch.nn.functional.pad(ends, (1, 0))
    lengths = ends - qsl[:-1]
    slots = torch.arange(m_total, device=device, dtype=torch.int32)
    live = slots < ends[-1]
    rows = torch.searchsorted(ends, slots, right=True, out_int32=True).masked_fill_(~live, 0)
    start = qsl[rows]
    local = (slots - start).masked_fill_(~live, 0)
    tokens = tree_tokens[rows, local].long().masked_fill_(~live, 0)
    positions = tree_positions[rows, local].long().masked_fill_(~live, -1)
    parent = tree_parents[rows, local].int()
    parent = torch.where((parent >= 0) & (parent < local), parent, -1)
    flat_parent = torch.where(parent >= 0, start + parent, -1)
    counts = torch.stack((ends[-1], (lengths > 0).sum(dtype=torch.int32)))
    return RaggedTreePackedBatch(tokens, positions, rows, parent, flat_parent, qsl, lengths, counts, m_total)


if _TRITON_AVAILABLE:

    @triton.jit
    def _forespark_ragged_budget_kernel(
        Gains,
        Active,
        Budgets,
        B: tl.constexpr,
        K: tl.constexpr,
        M: tl.constexpr,
        FLOOR: tl.constexpr,
        CAP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.arange(0, BLOCK)
        on = tl.load(Active + row, row < B, other=0) != 0
        count = tl.sum(on.to(tl.int32), 0)
        divisor = tl.maximum(count, 1)
        rank = tl.cumsum(on.to(tl.int32), 0)
        base = tl.minimum(M // divisor + (rank <= M % divisor).to(tl.int32), FLOOR)
        w = tl.where(on & (count <= M), base, 0)
        limit = tl.where(count > M, 1, CAP)
        remaining = tl.minimum(count * limit, M) - tl.sum(w, 0)
        for _ in range(remaining):
            valid = on & (w < limit)
            score = tl.load(Gains + row * K + w, valid, other=-float("inf"))
            winner = tl.argmax(score, axis=0, tie_break_left=True)
            w += (row == winner).to(tl.int32)
        tl.store(Budgets + row, w, row < B)

    @triton.jit
    def _pack_ragged_tree_metadata_kernel(
        Tokens,
        Parents,
        Positions,
        Budgets,
        Active,
        OutTokens,
        OutPositions,
        OutRequests,
        OutParents,
        GlobalParents,
        Qsl,
        Lengths,
        Counts,
        B: tl.constexpr,
        K: tl.constexpr,
        M: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.arange(0, BLOCK)
        on = tl.load(Active + row, row < B, other=0) != 0
        w = tl.load(Budgets + row, on, other=0)
        w = tl.maximum(0, tl.minimum(w, K))
        prefix = tl.cumsum(w, 0)
        ends = tl.minimum(prefix, M)
        lengths = ends - tl.minimum(prefix - w, M)
        total = tl.sum(lengths, 0)
        tl.store(Qsl, 0)
        tl.store(Qsl + row + 1, ends, row < B)
        tl.store(Lengths + row, lengths, row < B)
        tl.store(Counts, total)
        tl.store(Counts + 1, tl.sum((lengths > 0).to(tl.int32), 0))

        slot = tl.arange(0, M)
        live = slot < total
        # Upper bound over the inclusive scan skips even consecutive empty rows.
        passed = slot[None, :] >= ends[:, None]
        req = tl.sum(passed.to(tl.int32), 0)
        start = tl.max(tl.where(passed, ends[:, None], 0), 0)
        local = slot - start
        src = req * K + local
        tok = tl.load(Tokens + src, live, other=0)
        pos = tl.load(Positions + src, live, other=-1)
        parent = tl.load(Parents + src, live, other=-1).to(tl.int32)
        parent = tl.where((parent >= 0) & (parent < local), parent, -1)
        tl.store(OutTokens + slot, tok)
        tl.store(OutPositions + slot, pos)
        tl.store(OutRequests + slot, tl.where(live, req, 0))
        tl.store(OutParents + slot, parent)
        tl.store(GlobalParents + slot, tl.where(parent >= 0, start + parent, -1))


@dataclass(frozen=True)
class SM120MoECostModel:
    """Analytic defaults, not timings. FP4 gate/up/down, one SM120 at peak BW."""

    num_experts: int = 384
    top_k: int = 8
    num_moe_layers: int = 39
    expert_bytes_per_layer: int = 3 * 4096 * 2048 // 2
    hbm_bandwidth_gb_s: float = 1792.0
    fixed_ms: float = 0.5

    def __post_init__(self):
        if self.hbm_bandwidth_gb_s <= 0 or self.fixed_ms < 0:
            raise ValueError("expected positive bandwidth and nonnegative overhead")
        if self.num_moe_layers < 1 or self.expert_bytes_per_layer < 1:
            raise ValueError("expected positive layer and byte counts")


def expected_distinct_experts(
    num_tokens: int | float,  # noqa: PYI041 - token counts or fractional model inputs
    *,
    num_experts: int = 384,
    top_k: int = 8,
) -> float:
    """Mean union size for independent tokens sampling k distinct experts each."""
    if num_tokens < 0 or not 1 <= top_k <= num_experts:
        raise ValueError("expected nonnegative tokens and 1 <= top_k <= num_experts")
    if num_tokens == 0:
        return 0.0
    if num_tokens == 1 or top_k == num_experts:
        return float(top_k)
    return -num_experts * math.expm1(num_tokens * math.log1p(-top_k / num_experts))


def estimate_verify_round_ms(
    num_tokens: int, *, cost_model: SM120MoECostModel = SM120MoECostModel()
) -> float:
    model = cost_model
    union = expected_distinct_experts(num_tokens, num_experts=model.num_experts, top_k=model.top_k)
    expert_bytes = model.num_moe_layers * model.expert_bytes_per_layer * union
    return model.fixed_ms + expert_bytes / (model.hbm_bandwidth_gb_s * 1e6)


def select_evict_staircase_bucket(
    node_reach_probs: torch.Tensor,
    *,
    candidate_buckets: tuple[int, ...] = (4, 6, 8, 12),
    cost_model: SM120MoECostModel = SM120MoECostModel(),
) -> tuple[int, dict[int, float]]:
    """Host scheduler: [N] draft probabilities exclude the guaranteed root.

    Missing drafts have zero gain. Break equal goodput toward the smaller graph.
    """
    if node_reach_probs.ndim != 1 or not candidate_buckets or min(candidate_buckets) < 1:
        raise ValueError("expected a draft probability vector and positive candidate buckets")
    prefix = node_reach_probs[: max(candidate_buckets) - 1].cumsum(0, dtype=torch.float64).tolist()
    expected = [1.0] + [1.0 + value for value in prefix]
    rates = {
        m: expected[min(m - 1, len(prefix))] / estimate_verify_round_ms(m, cost_model=cost_model)
        for m in sorted(candidate_buckets)
    }
    return max(rates, key=rates.get), rates


def _route_weights(scores, normalize, scale):
    if normalize:
        total = scores.sum(-1, keepdim=True)
        scores = scores / torch.where(total > 0, total, 1.0)
    return scores * scale


def coprune_draft_topk(ids, scores, *, num_experts, k_min, normalize, scale):
    """Graph path for already ranked draft routes. No dynamic unique or host reads.

    Reserve a sentinel bin for masked routes. A core occurrence at any token
    admits that expert at every token, but never adds a new top-k candidate.
    """
    if not 1 <= k_min <= ids.shape[-1]:
        raise ValueError("expected 1 <= k_min <= top_k")
    index = ids.long().masked_fill(ids < 0, num_experts)
    core = torch.zeros(num_experts + 1, device=ids.device, dtype=torch.bool)
    core.scatter_(0, index[:, :k_min].reshape(-1), True)
    keep = core[index] & (ids >= 0)
    weights = _route_weights(scores.masked_fill(~keep, 0.0), normalize, scale)
    return ids.masked_fill(~keep, -1), weights


def coprune_draft_moe_routes(
    router_scores: torch.Tensor,
    *,
    top_k: int = 8,
    k_min: int = 3,
    selection_bias: torch.Tensor | None = None,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.5,
    is_target_verifier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Draft-only reference with host telemetry. Input scores are unbiased sqrtsoftplus."""
    if is_target_verifier:
        raise ValueError(
            "CoPrune is strictly restricted to mtp.0..2 draft MoE layers and must NEVER be applied to the target verifier"
        )
    tokens, experts = router_scores.shape
    if not 1 <= k_min <= top_k <= experts:
        raise ValueError("expected 1 <= k_min <= top_k <= num_experts")
    selection = router_scores if selection_bias is None else router_scores + selection_bias
    baseline = selection.topk(top_k, dim=-1).indices
    ids, weights = coprune_draft_topk(
        baseline,
        router_scores.gather(1, baseline),
        num_experts=experts,
        k_min=k_min,
        normalize=norm_topk_prob,
        scale=routed_scaling_factor,
    )
    before = torch.unique(baseline).numel()
    after = torch.unique(baseline[:, :k_min]).numel()
    return (
        ids,
        weights,
        {
            "unique_experts_baseline": float(before),
            "unique_experts_coprune": float(after),
            "hbm_expert_fetch_reduction_pct": 100.0 * (before - after) / before if before else 0.0,
            "mean_active_experts_per_tok": (ids >= 0).sum().item() / tokens if tokens else 0.0,
        },
    )


def verify_target_routing_untouched(
    router_scores: torch.Tensor,
    *,
    top_k: int = 8,
    selection_bias: torch.Tensor | None = None,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.5,
    k_min: int = 3,
) -> bool:
    """Check target IDs and weight bytes before and after sharing inputs with the draft."""

    def target():
        selection = router_scores if selection_bias is None else router_scores + selection_bias
        ids = selection.topk(top_k, dim=-1).indices
        weights = _route_weights(router_scores.gather(1, ids), norm_topk_prob, routed_scaling_factor)
        return ids, weights.view(torch.uint8)

    ids, bits = target()
    coprune_draft_moe_routes(
        router_scores,
        top_k=top_k,
        selection_bias=selection_bias,
        k_min=k_min,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
    )
    after_ids, after_bits = target()
    return torch.equal(ids, after_ids) and torch.equal(bits, after_bits)
