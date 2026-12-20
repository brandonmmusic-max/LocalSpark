# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SoloDSpark adaptive tree rounds and One-Pass 16-row speculative rounds."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.dspark import (
    _build_tree_context_slots,
    _draft_kv_write_3l_kernel,
)
from hyperflare_recipes.components.litetree_solodspark import (
    DEFAULT_COST_OPTIMAL_WIDTHS,
    DEFAULT_SM120_TP4_COST_MS,
    DraftTreeBatch,
    LiteTreeWeights,
    PreparedLiteTreeScorer,
    PreparedPipelinedShortlistLiteTree,
    PreparedTreeBroadcast,
    PreparedVPMarkovShortlists,
    PreparedVPTreeVerifier,
    TreeVerificationResult,
    build_best_first_trees_batched,
    build_markov_coupled_shortlists,
    compute_tree_depth_survival_confidence,
    hedge_scores_batched,
    make_markov_logits_fn,
    map_tree_sample_indices_to_accepted_path,
    sample_and_match_tree_verify,
    select_cost_optimal_tree_budget,
    truncate_draft_trees_batched,
)
from hyperflare_recipes.recipes.deepseek41.dspark import PreparedGlobalKVIndexBroadcast
from hyperflare_recipes.recipes.deepseek41.forespark_evict64 import (
    FORESPARK_STATIC_BUCKETS,
    SOLODSPARK_RAGGED_MAX_TREE_BATCH,
    allocate_ragged_tree_budgets,
    coprune_draft_topk,
    estimate_verify_round_ms,
    pack_ragged_tree_verify_metadata,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.prediction_carry import (
    DEFAULT_CARRY_TOPK,
    DSPARK_NOISE_TOKEN_ID,
    PredictionCarryState,
)
from hyperflare_recipes.components.speculation import PreparedSpeculativeCommit
from hyperflare_recipes.components.window_indices import OnePassWindowLayout
from ignition.components.state import save_hidden
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

SOLODSPARK_MAX_TREE_BATCH = 2
SOLODSPARK_MIN_TREE_BUDGET = 4
SOLODSPARK_MAX_TREE_BUDGET = 16
SOLODSPARK_NARROW_CHAIN_WIDTHS: tuple[int, ...] = (2, 3)
SOLODSPARK_TREE_WIDTHS: tuple[int, ...] = (6, 8)
SOLODSPARK_COST_OPTIMAL_WIDTHS = DEFAULT_COST_OPTIMAL_WIDTHS
SOLODSPARK_SM120_TP4_COST_MS = DEFAULT_SM120_TP4_COST_MS
ONEPASS_VERIFY_ROWS = 8
ONEPASS_PENDING_ROWS = 1
ONEPASS_DRAFT_ROWS = 7
ONEPASS_TOTAL_ROWS = ONEPASS_VERIFY_ROWS + ONEPASS_PENDING_ROWS + ONEPASS_DRAFT_ROWS


def _publish_tree_confidence(
    confidence_output: torch.Tensor | None,
    frame: torch.Tensor | None,
    tree: DraftTreeBatch,
    active: torch.Tensor,
    *,
    batch: int,
    max_tree_budget: int,
) -> None:
    """Publish exact per-depth tree survival confidence ratios into Helios's double-buffered confidence table."""
    if confidence_output is None or frame is None or max_tree_budget <= 1:
        return
    cap = int(confidence_output.shape[1])
    out_d = int(confidence_output.shape[2])
    device = active.device
    rp_src = tree.confidence_reach_probs if tree.confidence_reach_probs is not None else tree.reach_probs
    dep_src = tree.confidence_depths if tree.confidence_depths is not None else tree.depths
    if rp_src is not None and dep_src is not None:
        step_conf = compute_tree_depth_survival_confidence(
            rp_src,
            dep_src,
            active=active,
            max_drafts=out_d,
        )
    else:
        step_conf = torch.full((batch, out_d), 0.5, dtype=torch.float32, device=device)
    if active.is_cuda:
        from hyperflare_recipes.components.packed_speculation import _mask_and_publish_confidence_kernel

        conf_out = torch.empty((batch, out_d), dtype=torch.float32, device=device)
        valid_out = torch.empty((batch,), dtype=torch.bool, device=device)
        act_b = active.to(torch.bool).contiguous()
        torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(1,)](
            step_conf,
            act_b,
            act_b,
            frame,
            conf_out,
            valid_out,
            confidence_output,
            step_conf.stride(0),
            B=batch,
            D=out_d,
            CAP=cap,
            OUT_D=out_d,
            BLOCK_CAP=max(16, triton.next_power_of_2(cap)),
            COMPUTE_VALID=False,
            num_warps=4,
        )
    else:
        masked = torch.where(active[:, None].bool(), step_conf, torch.zeros_like(step_conf))
        padded = torch.zeros((cap, out_d), dtype=torch.float32, device=device)
        padded[:batch, :out_d] = masked[:, :out_d]
        confidence_output.index_copy_(0, frame.long(), padded.unsqueeze(0))


def _expand_token_page_table(page_table: torch.Tensor, batch: int, width: int) -> torch.Tensor:
    """Return a zero-copy shared-row view at ``batch == 1`` or a contiguous expanded table for ``batch > 1``."""
    total = batch * width
    if batch == 1:
        return page_table.expand(total, -1)
    return page_table.unsqueeze(1).expand(batch, width, page_table.shape[1]).reshape(total, -1).contiguous()


@torch.library.custom_op(
    "flare::solodspark_start_draft_kv_commit",
    mutates_args=("draft_windows",),
)
def _start_solodspark_draft_kv_commit(
    normalized_all: torch.Tensor,
    slots: torch.Tensor,
    draft_windows: list[torch.Tensor],
    stream_handle: int,
) -> None:
    """Enqueue the 3-layer FP8 draft SWA ring write on the auxiliary stream behind Helios commit."""
    w0, w1, w2 = draft_windows[0], draft_windows[1], draft_windows[2]
    main = torch.cuda.current_stream(normalized_all.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=normalized_all.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _draft_kv_write_3l_kernel[(normalized_all.shape[1], 3)](
            normalized_all,
            slots,
            w0,
            w1,
            w2,
            normalized_all.stride(0),
            normalized_all.stride(1),
            w0.stride(0),
            w1.stride(0),
            w2.stride(0),
            w0.shape[0] * 128,
            w1.shape[0] * 128,
            w2.shape[0] * 128,
            num_warps=4,
        )


@_start_solodspark_draft_kv_commit.register_fake
def _fake_start_solodspark_draft_kv_commit(normalized_all, slots, draft_windows, stream_handle):
    pass


@torch.library.custom_op(
    "flare::solodspark_join_draft_kv_commit",
    mutates_args=("draft_windows", "pending_buffers", "workspace_buf", "normalized_all"),
)
def _join_solodspark_draft_kv_commit(
    commit_anchor: torch.Tensor,
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    draft_windows: list[torch.Tensor],
    pending_buffers: list[torch.Tensor],
    workspace_buf: torch.Tensor,
    normalized_all: torch.Tensor,
    stream_handle: int,
) -> None:
    """Join the auxiliary draft KV commit stream back onto the main CUDA stream."""
    dev = normalized_all.device
    torch.cuda.current_stream(dev).wait_stream(torch.cuda.ExternalStream(stream_handle, device=dev))


@_join_solodspark_draft_kv_commit.register_fake
def _fake_join_solodspark_draft_kv_commit(
    commit_anchor,
    auxiliary,
    positions,
    slots,
    draft_windows,
    pending_buffers,
    workspace_buf,
    normalized_all,
    stream_handle,
):
    pass


def use_tree_speculation_for_batch(
    method: str | None, batch: int, *, has_litetree: bool = True, use_ragged_tree_packing: bool = False,
) -> bool:
    """Return whether the selected tree layout admits this batch."""
    limit = SOLODSPARK_RAGGED_MAX_TREE_BATCH if use_ragged_tree_packing else SOLODSPARK_MAX_TREE_BATCH
    return method in ("solodspark", "solospec-onepass") and has_litetree and 1 <= int(batch) <= limit


def compute_ratio2_max_odd_nodes(
    starts: torch.Tensor,
    *,
    max_budget: int,
    scratch_page_id: int = -1,
) -> torch.Tensor:
    """Return per-request odd-node staging cap guaranteeing zero collision with committed ratio=2 pages."""
    if scratch_page_id >= 0:
        return torch.full_like(starts, int(max_budget), dtype=torch.int32)
    s = starts.clamp_min(0).to(torch.int64)
    p0 = s // 128
    p_last = (s + int(max_budget) - 1) // 128
    free_in_p0 = 64 - (s % 128) // 2
    cap = torch.where(p_last > p0, torch.full_like(free_in_p0, int(max_budget)), free_in_p0)
    return cap.clamp(1, int(max_budget)).to(torch.int32)


def adaptive_tree_budgets(
    top1_logprobs: torch.Tensor,
    *,
    min_budget: int = SOLODSPARK_MIN_TREE_BUDGET,
    max_budget: int = SOLODSPARK_MAX_TREE_BUDGET,
    high_conf_logp: float = -0.35,
    low_conf_logp: float = -1.60,
) -> torch.Tensor:
    """Compute device-resident per-request adaptive tree budgets in ``[min_budget, max_budget]``.

    High drafter confidence concentrates probability mass on a narrow path (smaller budget);
    lower confidence widens branching up to ``max_budget`` without any host synchronization.
    """
    mean_lp = top1_logprobs.float().mean(dim=-1)
    span = max(float(high_conf_logp) - float(low_conf_logp), 1e-6)
    uncertainty = ((float(high_conf_logp) - mean_lp) / span).clamp(0.0, 1.0)
    raw = float(min_budget) + uncertainty * float(max_budget - min_budget)
    return torch.round(raw).to(torch.int32).clamp(int(min_budget), int(max_budget))


@triton.jit
def _pack_tree_verify_metadata_kernel(
    TreeTokens,
    TreeParents,
    TreePositions,
    TreeLengths,
    Active,
    OutTokenIds,
    OutPositions,
    OutRequests,
    OutParents,
    OutLengths,
    B: tl.constexpr,
    MAX_W: tl.constexpr,
):
    """Pack [B, MAX_W] DraftTreeBatch tensors into flat [B * MAX_W] verification metadata buffers."""
    req = tl.program_id(0).to(tl.int64)
    local = tl.program_id(1).to(tl.int64)
    act = tl.load(Active + req) != 0
    tlen = tl.where(act, tl.load(TreeLengths + req).to(tl.int32), 0)
    flat = req * MAX_W + local
    live = act & (local < tlen)
    tok = tl.load(TreeTokens + flat).to(tl.int64)
    par = tl.load(TreeParents + flat).to(tl.int32)
    pos = tl.load(TreePositions + flat).to(tl.int64)
    tl.store(OutTokenIds + flat, tl.where(live, tok, 0))
    tl.store(OutPositions + flat, tl.where(live, pos, -1))
    tl.store(OutRequests + flat, req.to(tl.int32))
    tl.store(OutParents + flat, tl.where(live, par, -1))
    if local == 0:
        tl.store(OutLengths + req, tlen)


def pack_tree_verify_metadata(
    tree: DraftTreeBatch,
    *,
    active: torch.Tensor,
    starts: torch.Tensor,
    state_rows: torch.Tensor,
    page_table: torch.Tensor,
    qsl: torch.Tensor | None = None,
    live_counts: torch.Tensor | None = None,
    sample_indices: torch.Tensor | None = None,
) -> tuple[Metadata, torch.Tensor]:
    """Build packed verification ``Metadata`` and flat ``tree_parents [B * MAX_W]`` without host sync."""
    batch, max_w = int(tree.tokens.shape[0]), int(tree.tokens.shape[1])
    total = batch * max_w
    device = tree.tokens.device
    token_ids = torch.empty((total,), dtype=torch.int64, device=device)
    positions = torch.empty((total,), dtype=torch.int64, device=device)
    requests = torch.empty((total,), dtype=torch.int32, device=device)
    tree_parents = torch.empty((total,), dtype=torch.int32, device=device)
    lengths = torch.empty((batch,), dtype=torch.int32, device=device)

    if tree.tokens.is_cuda:
        torch.library.wrap_triton(_pack_tree_verify_metadata_kernel)[(batch, max_w)](
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            tree.positions.contiguous(),
            tree.lengths.contiguous(),
            active.to(torch.int32).contiguous(),
            token_ids,
            positions,
            requests,
            tree_parents,
            lengths,
            B=batch,
            MAX_W=max_w,
            num_warps=1,
        )
    else:
        act_b = active.bool()
        tlen = torch.where(act_b, tree.lengths.to(torch.int32), torch.zeros_like(tree.lengths, dtype=torch.int32))
        col = torch.arange(max_w, device=device)[None, :]
        live = act_b[:, None] & (col < tlen[:, None])
        token_ids.copy_(torch.where(live, tree.tokens, 0).reshape(-1))
        positions.copy_(torch.where(live, tree.positions, -1).reshape(-1))
        requests.copy_(torch.arange(batch, dtype=torch.int32, device=device)[:, None].expand(batch, max_w).reshape(-1))
        tree_parents.copy_(torch.where(live, tree.parents, -1).reshape(-1))
        lengths.copy_(tlen)

    if qsl is None:
        qsl = torch.arange(0, total + 1, max_w, dtype=torch.int32, device=device)
    if live_counts is None:
        live_counts = torch.empty((2,), dtype=torch.int32, device=device)
        live_counts[:1].fill_(total)
        live_counts[1:].fill_(batch)
    if sample_indices is None:
        sample_indices = torch.arange(total, dtype=torch.int64, device=device)
    token_page_table = _expand_token_page_table(page_table, batch, max_w)
    meta = Metadata(
        token_ids=token_ids,
        positions=positions,
        requests=requests,
        query_start_loc=qsl,
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        page_table=page_table,
        token_page_table=token_page_table,
        live_counts=live_counts,
        sample_indices=sample_indices,
        max_query_tokens=max_w,
    )
    return meta, tree_parents


@triton.jit
def _pack_onepass_metadata_kernel(
    TreeTokens,
    TreeParents,
    TreePositions,
    TreeLengths,
    PendingTokens,
    Starts,
    Active,
    OutTokenIds,
    OutPositions,
    OutRequests,
    OutParents,
    OutLengths,
    VERIFY_ROWS: tl.constexpr,
    PENDING_ROWS: tl.constexpr,
    DRAFT_ROWS: tl.constexpr,
    TOTAL_ROWS: tl.constexpr,
    NOISE_TOKEN: tl.constexpr,
):
    """Pack [V=8 | P'=1 | D=7] One-Pass rows into flat [B * 16] verification metadata buffers."""
    req = tl.program_id(0).to(tl.int64)
    local = tl.program_id(1).to(tl.int64)
    act = tl.load(Active + req) != 0
    vlen = tl.where(act, tl.minimum(tl.load(TreeLengths + req).to(tl.int32), VERIFY_ROWS), 0)
    start = tl.load(Starts + req).to(tl.int64)
    pend = tl.load(PendingTokens + req).to(tl.int64)
    flat = req * TOTAL_ROWS + local

    if local < VERIFY_ROWS:
        live = act & (local < vlen)
        v_flat = req * VERIFY_ROWS + local
        tok = tl.load(TreeTokens + v_flat).to(tl.int64)
        par = tl.load(TreeParents + v_flat).to(tl.int32)
        pos = tl.load(TreePositions + v_flat).to(tl.int64)
    elif local == VERIFY_ROWS:
        live = act
        tok = pend
        par = tl.full((), -1, tl.int32)
        pos = start
    else:
        live = act
        d_idx = local - (VERIFY_ROWS + PENDING_ROWS)
        tok = tl.full((), NOISE_TOKEN, tl.int64)
        par = tl.full((), -1, tl.int32)
        pos = start + 1 + d_idx

    tl.store(OutTokenIds + flat, tl.where(live, tok, 0))
    tl.store(OutPositions + flat, tl.where(live, pos, -1))
    tl.store(OutRequests + flat, req.to(tl.int32))
    tl.store(OutParents + flat, tl.where(live, par, -1))
    if local == 0:
        tl.store(OutLengths + req, tl.where(act, TOTAL_ROWS, 0).to(tl.int32))


def pack_onepass_verify_metadata(
    tree: DraftTreeBatch,
    *,
    pending_tokens: torch.Tensor,
    active: torch.Tensor,
    starts: torch.Tensor,
    state_rows: torch.Tensor,
    page_table: torch.Tensor,
    layout: OnePassWindowLayout,
    noise_token_id: int = DSPARK_NOISE_TOKEN_ID,
    qsl: torch.Tensor | None = None,
    live_counts: torch.Tensor | None = None,
    sample_indices: torch.Tensor | None = None,
) -> tuple[Metadata, torch.Tensor]:
    """Pack One-Pass ``[V | P' | D]`` rows into flat ``[B * total_rows]`` verification metadata."""
    batch = int(starts.numel())
    v_rows = layout.verify_rows
    p_rows = layout.pending_rows
    d_rows = layout.draft_rows
    total_rows = layout.total_rows
    if int(tree.tokens.shape[1]) != v_rows:
        raise ValueError(f"One-Pass verify tree width {tree.tokens.shape[1]} != verify_rows {v_rows}")
    total = batch * total_rows
    device = starts.device
    token_ids = torch.empty((total,), dtype=torch.int64, device=device)
    positions = torch.empty((total,), dtype=torch.int64, device=device)
    requests = torch.empty((total,), dtype=torch.int32, device=device)
    tree_parents = torch.empty((total,), dtype=torch.int32, device=device)
    lengths = torch.empty((batch,), dtype=torch.int32, device=device)

    if starts.is_cuda and tree.tokens.is_cuda:
        torch.library.wrap_triton(_pack_onepass_metadata_kernel)[(batch, total_rows)](
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            tree.positions.contiguous(),
            tree.lengths.contiguous(),
            pending_tokens.to(torch.int64).contiguous(),
            starts.contiguous(),
            active.to(torch.int32).contiguous(),
            token_ids,
            positions,
            requests,
            tree_parents,
            lengths,
            VERIFY_ROWS=v_rows,
            PENDING_ROWS=p_rows,
            DRAFT_ROWS=d_rows,
            TOTAL_ROWS=total_rows,
            NOISE_TOKEN=int(noise_token_id),
            num_warps=1,
        )
    else:
        act_l = active.bool().detach().cpu().tolist()
        vlen_l = tree.lengths.detach().cpu().tolist()
        st_l = starts.detach().cpu().tolist()
        pend_l = pending_tokens.detach().cpu().tolist()
        ttok = tree.tokens.detach().cpu().tolist()
        tpar = tree.parents.detach().cpu().tolist()
        tpos = tree.positions.detach().cpu().tolist()
        for req in range(batch):
            act = bool(act_l[req])
            lengths[req] = total_rows if act else 0
            vl = min(int(vlen_l[req]), v_rows) if act else 0
            for local in range(total_rows):
                flat = req * total_rows + local
                requests[flat] = req
                if local < v_rows:
                    live = act and local < vl
                    token_ids[flat] = int(ttok[req][local]) if live else 0
                    positions[flat] = int(tpos[req][local]) if live else -1
                    tree_parents[flat] = int(tpar[req][local]) if live else -1
                elif local == v_rows:
                    token_ids[flat] = int(pend_l[req]) if act else 0
                    positions[flat] = int(st_l[req]) if act else -1
                    tree_parents[flat] = -1
                else:
                    d_idx = local - (v_rows + p_rows)
                    token_ids[flat] = int(noise_token_id) if act else 0
                    positions[flat] = (int(st_l[req]) + 1 + d_idx) if act else -1
                    tree_parents[flat] = -1

    if qsl is None:
        qsl = torch.arange(0, total + 1, total_rows, dtype=torch.int32, device=device)
    if live_counts is None:
        live_counts = torch.empty((2,), dtype=torch.int32, device=device)
        live_counts[:1].fill_(total)
        live_counts[1:].fill_(batch)
    if sample_indices is None:
        sample_indices = torch.arange(total, dtype=torch.int64, device=device)
    token_page_table = (
        page_table.unsqueeze(1).expand(batch, total_rows, page_table.shape[1]).reshape(total, -1).contiguous()
    )
    meta = Metadata(
        token_ids=token_ids,
        positions=positions,
        requests=requests,
        query_start_loc=qsl,
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        page_table=page_table,
        token_page_table=token_page_table,
        live_counts=live_counts,
        sample_indices=sample_indices,
        max_query_tokens=total_rows,
    )
    return meta, tree_parents


@dataclass(frozen=True)
class OnePassTreeState:
    """Persistent per-slot pending V=8 tree state carried between One-Pass 16-row rounds."""

    tokens: torch.Tensor      # [slots, V] int64
    parents: torch.Tensor     # [slots, V] int32
    depths: torch.Tensor      # [slots, V] int32
    lengths: torch.Tensor     # [slots] int32
    valid: torch.Tensor       # [slots] bool
    generation: torch.Tensor  # [slots] int64

    @classmethod
    def allocate(cls, slots: int, verify_rows: int, device: torch.device | str) -> "OnePassTreeState":
        dev = torch.device(device)
        return cls(
            tokens=torch.zeros((slots, verify_rows), dtype=torch.int64, device=dev),
            parents=torch.full((slots, verify_rows), -1, dtype=torch.int32, device=dev),
            depths=torch.full((slots, verify_rows), -1, dtype=torch.int32, device=dev),
            lengths=torch.ones((slots,), dtype=torch.int32, device=dev),
            valid=torch.zeros((slots,), dtype=torch.bool, device=dev),
            generation=torch.full((slots,), -1, dtype=torch.int64, device=dev),
        )

    def load_batch(
        self,
        slots: torch.Tensor,
        generations: torch.Tensor,
        pending_tokens: torch.Tensor,
        starts: torch.Tensor,
    ) -> DraftTreeBatch:
        """Load per-request pending trees, falling back to single-node [pending_token] when stale."""
        cap = int(self.tokens.shape[0])
        v_rows = int(self.tokens.shape[1])
        batch = int(slots.numel())
        safe = slots.clamp(0, cap - 1).long()
        in_cap = (slots >= 0) & (slots < cap)
        use_saved = in_cap & self.valid[safe] & (self.generation[safe] == generations)

        saved_tok = self.tokens[safe].clone()
        saved_par = self.parents[safe].clone()
        saved_dep = self.depths[safe].clone()
        saved_len = self.lengths[safe].clamp(1, v_rows)

        # Always force node 0 token to the current authoritative pending_token.
        saved_tok[:, 0] = pending_tokens
        saved_par[:, 0] = -1
        saved_dep[:, 0] = 0

        col = torch.arange(v_rows, device=slots.device)[None, :]
        fallback_tok = torch.where(col == 0, pending_tokens[:, None], torch.zeros_like(saved_tok))
        fallback_par = torch.full_like(saved_par, -1)
        fallback_dep = torch.where(col == 0, torch.zeros_like(saved_dep), torch.full_like(saved_dep, -1))
        fallback_len = torch.ones((batch,), dtype=torch.int32, device=slots.device)

        tok = torch.where(use_saved[:, None], saved_tok, fallback_tok)
        par = torch.where(use_saved[:, None], saved_par, fallback_par)
        dep = torch.where(use_saved[:, None], saved_dep, fallback_dep)
        lengths = torch.where(use_saved, saved_len, fallback_len)
        live_node = dep >= 0
        pos = torch.where(live_node, starts[:, None] + dep.to(torch.int64), torch.full_like(tok, -1))
        return DraftTreeBatch(tokens=tok, parents=par, depths=dep, positions=pos, lengths=lengths)

    def store_batch(
        self,
        slots: torch.Tensor,
        generations: torch.Tensor,
        active: torch.Tensor,
        next_tree: DraftTreeBatch,
    ) -> None:
        """Persist next round's drafted V=8 tree for each active slot without host sync."""
        cap = int(self.tokens.shape[0])
        safe = slots.clamp(0, cap - 1).long()
        ok = active.bool() & (slots >= 0) & (slots < cap)
        self.tokens[safe] = torch.where(ok[:, None], next_tree.tokens, self.tokens[safe])
        self.parents[safe] = torch.where(ok[:, None], next_tree.parents, self.parents[safe])
        self.depths[safe] = torch.where(ok[:, None], next_tree.depths, self.depths[safe])
        self.lengths[safe] = torch.where(ok, next_tree.lengths, self.lengths[safe])
        self.valid[safe] = torch.where(ok, torch.ones_like(ok), self.valid[safe])
        self.generation[safe] = torch.where(ok, generations, self.generation[safe])


class _DraftExperts:
    """Filter the draft router's ranked top-k immediately before expert dispatch."""

    def __init__(self, experts, text):
        self.experts = experts
        self.normalize = text["norm_topk_prob"]
        self.scale = text["routed_scaling_factor"] if self.normalize else 1.0

    def __getattr__(self, name):
        return getattr(self.experts, name)

    def __call__(self, source, ids, weights, *, router_logits, **kwargs):
        # The prepared router already applied bias for selection only. The
        # original normalization cancels when renormalizing the retained set.
        ids, weights = coprune_draft_topk(
            ids, weights, num_experts=router_logits.shape[-1], k_min=3,
            normalize=self.normalize, scale=self.scale,
        )
        return self.experts(source, ids, weights, router_logits=router_logits, **kwargs)


def _coprune_draft(draft):
    """Keep shared backbones and every target layer untouched, including split tails."""
    tail = getattr(draft, "final_ffn", None)
    if len(draft.layers) + int(tail is not None) != 3 or len(draft.weights.draft.layers) != 3:
        raise ValueError("CoPrune requires exactly the mtp.0..2 draft layers")

    def wrap(layer):
        result = copy(layer)
        result.experts = _DraftExperts(layer.experts, draft.weights.config.text)
        return result

    result = copy(draft)
    result.layers = tuple(wrap(layer) for layer in draft.layers)
    if tail is not None:
        result.final_ffn = wrap(tail)
    return result


def _ragged_verify_metadata(tree, active, starts, state_rows, page_table, m_total):
    """Keep packed decoder storage separate from LiteTree's local node grid."""
    width = tree.tokens.shape[1]
    col = torch.arange(width, device=starts.device)
    # Exhausted trees rank behind every real candidate, including zero-gain ones.
    gains = tree.reach_probs.masked_fill(col[None, :] >= tree.lengths[:, None], -1.0)
    budgets = allocate_ragged_tree_budgets(gains, active, m_total=m_total, max_budget=width)
    lengths = torch.minimum(budgets, tree.lengths)
    tree = replace(truncate_draft_trees_batched(tree, lengths), lengths=lengths, selected_budget=lengths)
    packed = pack_ragged_tree_verify_metadata(
        tree.tokens, tree.parents, tree.positions, lengths, active, m_total=m_total,
    )
    meta = Metadata(
        token_ids=packed.token_ids, positions=packed.positions, requests=packed.requests,
        query_start_loc=packed.query_start_loc, starts=starts, lengths=packed.lengths,
        state_rows=state_rows, page_table=page_table,
        token_page_table=page_table.index_select(0, packed.requests.long()),
        live_counts=packed.live_counts, sample_indices=torch.arange(m_total, device=starts.device),
        max_query_tokens=width,
    )
    # Padded verifier columns must never alias another request, even at qsl == M.
    flat = packed.query_start_loc[:-1, None] + col
    grid = torch.where(col < lengths[:, None], flat, 0)
    return tree, meta, packed.parents, grid


class SoloDSparkTreeRound:
    """CUDA-graph-safe SoloDSpark tree round (B = 1..2, opt-in ragged B = 1..64).

    Pipeline per round (zero host synchronization):
      1. Blend top-8 soft Verifier Prediction Carry into DSpark draft embeddings (noise tail 128799).
      2. Run DSpark 3-layer draft forward -> draft hidden states + top-K candidate tokens/log-probs.
      3. Score transition lattice with ``PreparedLiteTreeScorer`` (+ optional Markov fusion sidecar).
      4. Apply deterministic MurmurHash3 Gumbel Hedge (``w=0.5``) and FP64 best-first tree builder
         with adaptive per-request budgets ``8..16`` (bounded by ratio=2 free staging capacity).
      5. Run tree-verify ``PreparedDecoder`` (collision-free SWA + read-only global KV + tree Engram).
      6. Run device-resident sample-and-match tree verification returning ``TreeVerificationResult``
         and standard Helios ``SpeculativeAcceptance``.
      7. Commit standard Helios ``CompletionOutputs``, path-indexed SWA + deferred global KV +
         Engram history + DSpark context rings + ``last_hidden[terminal_node]`` + top-8 Carry.
    """

    def __init__(
        self,
        *,
        decoder,
        draft,
        context,
        litetree: PreparedLiteTreeScorer,
        carry: PredictionCarryState | None = None,
        embed_weight: torch.Tensor,
        batch: int,
        max_tree_budget: int = SOLODSPARK_MAX_TREE_BUDGET,
        min_tree_budget: int = SOLODSPARK_MIN_TREE_BUDGET,
        hedge_weight: float = 0.5,
        hedge_top_p: float = 0.95,
        carry_topk: int = DEFAULT_CARRY_TOPK,
        carry_enabled: bool | None = None,
        noise_token_id: int = DSPARK_NOISE_TOKEN_ID,
        scratch_page_id: int = -1,
        commit_op: PreparedSpeculativeCommit | None = None,
        use_cost_optimal_sizing: bool = True,
        cost_optimal_widths: tuple[int, ...] = SOLODSPARK_COST_OPTIMAL_WIDTHS,
        cost_optimal_ms: tuple[float, ...] = SOLODSPARK_SM120_TP4_COST_MS,
        markov_root_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        markov_mix_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        markov_embed: torch.Tensor | None = None,
        markov_head=None,
        parent_mix_k: int = 1,
        vp_shortlist: PreparedVPMarkovShortlists | None = None,
        vp_verifier: PreparedVPTreeVerifier | None = None,
        auxiliary_stream: torch.cuda.Stream | None = None,
        overlap_context: bool = False,
        overlap_context_main: bool = False,
        context_main_dependencies: tuple[torch.Tensor, ...] = (),
        confidence_slots: int = 0,
        confidence_output: torch.Tensor | None = None,
        confidence_frame: torch.Tensor | None = None,
        tree_broadcast: PreparedTreeBroadcast | None = None,
        global_kv_index_broadcast: PreparedGlobalKVIndexBroadcast | None = None,
        async_early_engram: bool = False,
        use_ragged_tree_packing: bool = False,
        ragged_m_total: int = 64,
        use_evict_staircase: bool = False,
        use_draft_coprune: bool = False,
    ) -> None:
        limit = SOLODSPARK_RAGGED_MAX_TREE_BATCH if use_ragged_tree_packing else SOLODSPARK_MAX_TREE_BATCH
        if not 1 <= batch <= limit:
            raise ValueError(f"SoloDSparkTreeRound supports B in [1, {limit}], got {batch}")
        if use_ragged_tree_packing and ragged_m_total not in FORESPARK_STATIC_BUCKETS:
            raise ValueError(f"ragged_m_total must be one of {FORESPARK_STATIC_BUCKETS}")
        self.use_ragged_tree_packing = use_ragged_tree_packing
        self.ragged_m_total = ragged_m_total
        self.use_evict_staircase = use_evict_staircase
        self.use_draft_coprune = use_draft_coprune
        if use_evict_staircase:
            cost_optimal_widths = (4, 6, 8, 12)
            cost_optimal_ms = tuple(estimate_verify_round_ms(m) for m in cost_optimal_widths)
        if not 1 <= min_tree_budget <= max_tree_budget <= 64:
            raise ValueError(f"Invalid tree budget range [{min_tree_budget}, {max_tree_budget}]")
        if len(cost_optimal_widths) != len(cost_optimal_ms) or not cost_optimal_widths:
            raise ValueError("cost_optimal_widths and cost_optimal_ms must be non-empty tuples of equal length")
        resolved_carry_enabled = (carry is not None) if carry_enabled is None else bool(carry_enabled)
        if resolved_carry_enabled and carry is None:
            raise ValueError("SoloDSparkTreeRound requires carry state when carry_enabled=True")
        self.decoder = decoder
        self.draft = _coprune_draft(draft) if use_draft_coprune else draft
        self.context = context
        self.litetree = litetree
        self.carry = carry
        self.carry_enabled = resolved_carry_enabled
        self.embed_weight = embed_weight
        self.batch = int(batch)
        self.max_tree_budget = int(max_tree_budget)
        self.min_tree_budget = int(min_tree_budget)
        self.hedge_weight = float(hedge_weight)
        self.hedge_top_p = float(hedge_top_p)
        self.carry_topk = int(carry_topk)
        self.noise_token_id = int(noise_token_id)
        self.scratch_page_id = int(scratch_page_id)
        self.commit_op = commit_op
        self.use_cost_optimal_sizing = bool(use_cost_optimal_sizing or use_evict_staircase)
        self.parent_mix_k = max(1, int(parent_mix_k))
        self.vp_shortlist = vp_shortlist
        self.vp_verifier = vp_verifier
        self._aux_stream = auxiliary_stream
        self._has_aux_stream = auxiliary_stream is not None
        self._aux_stream_handle = int(auxiliary_stream.cuda_stream) if auxiliary_stream is not None else 0
        self._draft_split_head = (
            callable(getattr(draft, "run_backbone", None)) and callable(getattr(draft, "run_head", None))
        )
        self._supports_early_engram = (
            not use_ragged_tree_packing
            and callable(getattr(decoder, "publish_tree_engram", None))
            and bool(getattr(getattr(decoder, "table_requests", None), "tree_verify", False))
        )
        self.tree_broadcast = tree_broadcast
        self.global_kv_index_broadcast = global_kv_index_broadcast
        self._async_early_engram = bool(
            async_early_engram
            and self._supports_early_engram
            and self._has_aux_stream
            and callable(getattr(getattr(decoder, "table_requests", None), "start_publish_tree_engram", None))
        )
        self._use_vp_raw_lse = bool(vp_verifier is not None and getattr(vp_verifier, "compute_raw_lse", False))
        self._overlap_context = bool(overlap_context and context is not None)
        self._overlap_context_main = bool((not self._overlap_context) and overlap_context_main and context is not None)
        self._context_main_dependencies = tuple(context_main_dependencies)
        self._can_async_draft_kv_commit = bool(
            self._overlap_context
            and commit_op is not None
            and getattr(context, "fused_commit", False)
            and getattr(context, "draft_windows", None) is not None
            and getattr(context, "stream_handle", None) is not None
        )
        self.confidence_output = confidence_output
        self.confidence_frame = confidence_frame
        self._publish_confidence_enabled = bool(
            confidence_output is not None and confidence_frame is not None and self.max_tree_budget > 1
        )
        inferred_slots = (
            int(confidence_output.shape[2])
            if self._publish_confidence_enabled and int(confidence_slots) <= 0
            else max(0, int(confidence_slots))
        )
        self.confidence_slots = inferred_slots
        self._confidence_width = (
            max(self.max_tree_budget, self.confidence_slots + 1) if self.confidence_slots > 0 else None
        )
        self.pipelined_scorer = (
            PreparedPipelinedShortlistLiteTree(vp_shortlist, litetree, auxiliary_stream=auxiliary_stream)
            if vp_shortlist is not None
            else None
        )
        if markov_root_fn is not None:
            self._markov_root_fn = markov_root_fn
            self._markov_mix_fn = markov_mix_fn
        elif markov_embed is not None and markov_head is not None:
            self._markov_root_fn = make_markov_logits_fn(markov_embed, markov_head)
            self._markov_mix_fn = None
        else:
            self._markov_root_fn = None
            self._markov_mix_fn = None
        active_pairs = [
            (int(v), float(c))
            for v, c in zip(cost_optimal_widths, cost_optimal_ms)
            if self.min_tree_budget <= int(v) <= self.max_tree_budget
        ]
        if not active_pairs:
            active_pairs = [(self.max_tree_budget, float(cost_optimal_ms[-1]))]
        self.cost_optimal_widths = tuple(v for v, _ in active_pairs)
        self.cost_optimal_ms = tuple(c for _, c in active_pairs)
        dev = embed_weight.device
        total = self.batch * self.max_tree_budget
        self._verify_qsl = persistent_copy(
            torch.arange(0, total + 1, self.max_tree_budget, dtype=torch.int32, device=dev)
        )
        self._verify_live_counts = persistent_copy(
            torch.tensor([total, self.batch], dtype=torch.int32, device=dev)
        )
        self._verify_sample_indices = persistent_copy(
            torch.arange(total, dtype=torch.int64, device=dev)
        )
        record_numeric_tensor(self._verify_qsl)
        record_numeric_tensor(self._verify_live_counts)
        record_numeric_tensor(self._verify_sample_indices)

    def run_step(
        self,
        *,
        slots: torch.Tensor,
        generations: torch.Tensor,
        pending_tokens: torch.Tensor,
        starts: torch.Tensor,
        state_rows: torch.Tensor,
        page_table: torch.Tensor,
        active: torch.Tensor,
        seeds: torch.Tensor,
        draft_metadata: Metadata,
        temperatures: torch.Tensor | None = None,
        eos_ids: torch.Tensor | None = None,
        eos_counts: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        fixed_budget: int | None = None,
        pool=None,
        global_kv_indices: torch.Tensor | None = None,
    ) -> tuple[DraftTreeBatch, TreeVerificationResult]:
        """Execute one complete SoloDSpark tree round end-to-end on device."""
        device = starts.device
        batch = self.batch
        block_size = int(draft_metadata.max_query_tokens)
        k_cand = int(self.litetree.config.top_k)
        use_aux = self._has_aux_stream and pending_tokens.is_cuda

        # Stage 1: Fork LiteTree root projection + depth-0 sharded Markov logits behind draft backbone.
        draft_kw: dict[str, object] = {}
        if self.carry_enabled:
            blended_emb = self.carry.blend_embeddings(
                self.embed_weight,
                slots,
                generations,
                pending_tokens,
                active,
                block_size=block_size,
            )
            draft_kw["precomputed_embedding"] = blended_emb
        if global_kv_indices is not None:
            draft_kw["global_kv_indices"] = global_kv_indices

        root_state = None
        mk_d0_local = None
        root_pending: list[torch.Tensor] = []
        if use_aux:
            root_state, mk_d0_local, root_pending = self.litetree.start_prepare_root(
                pending_tokens,
                auxiliary_stream_handle=self._aux_stream_handle,
                vp_shortlist=self.vp_shortlist,
                anchors=(draft_metadata.token_ids, draft_metadata.positions),
            )

        # Stage 2: Run draft backbone, fork LiteTree hidden projection behind draft LM head, then join.
        hidden_state = None
        hidden_pending: list[torch.Tensor] = []
        if use_aux and self._draft_split_head:
            _, normed_flat = self.draft.run_backbone(draft_metadata, **draft_kw)
            normed_3d = normed_flat.view(batch, -1, normed_flat.shape[-1])
            draft_depth = min(
                int(normed_3d.shape[1]),
                int(self.litetree.config.depth),
                max(1, self.max_tree_budget - 1),
            )
            head_hidden = normed_3d[:, :draft_depth, :].contiguous()
            hidden_state, hidden_pending = self.litetree.start_prepare_hidden(
                head_hidden,
                auxiliary_stream_handle=self._aux_stream_handle,
                anchors=(normed_flat,),
            )
            draft_logits = self.draft.run_head(normed_flat)
            draft_logits_3d = draft_logits.view(batch, -1, draft_logits.shape[-1])
        else:
            draft_logits, _, draft_features = self.draft(draft_metadata, **draft_kw)
            draft_logits_3d = draft_logits.view(batch, -1, draft_logits.shape[-1])
            draft_depth = min(
                int(draft_logits_3d.shape[1]),
                int(self.litetree.config.depth),
                max(1, self.max_tree_budget - 1),
            )
            lt_hidden_src = draft_features.get("normed_hidden")
            if lt_hidden_src is None:
                lt_hidden_src = draft_features["head_hidden"]
            head_hidden = lt_hidden_src[:, :draft_depth, :].contiguous()

        if root_pending or hidden_pending:
            PreparedLiteTreeScorer.join_auxiliary(
                [*root_pending, *hidden_pending],
                [draft_logits],
                auxiliary_stream_handle=self._aux_stream_handle,
            )

        # Stage 3: Pipelined vocabulary-parallel Markov shortlists overlapped with LiteTree + fused Hedge.
        draft_logits_d = draft_logits_3d[:, :draft_depth, :]
        if self.pipelined_scorer is not None:
            top_lp, top_ids, unhedged_scores, _, hedged_scores = self.pipelined_scorer(
                draft_logits_d,
                pending_tokens,
                head_hidden,
                temperatures=temperatures,
                seeds=seeds if self.hedge_weight > 0.0 else None,
                root_positions=starts if self.hedge_weight > 0.0 else None,
                hedge_w=self.hedge_weight,
                hedge_top_p=self.hedge_top_p,
                root_state=root_state,
                hidden_state=hidden_state,
                precomputed_markov_d0=mk_d0_local,
            )
            lattice_scores = unhedged_scores if hedged_scores is None else hedged_scores
        else:
            if self._markov_root_fn is not None:
                top_lp, top_ids = build_markov_coupled_shortlists(
                    draft_logits_d,
                    pending_tokens,
                    top_k=k_cand,
                    markov_root_fn=self._markov_root_fn,
                    markov_mix_fn=self._markov_mix_fn,
                    noise_token_id=self.noise_token_id,
                    parent_mix_k=self.parent_mix_k,
                    temperatures=temperatures,
                )
            else:
                z_d = draft_logits_d.float().clone()
                if 0 <= self.noise_token_id < z_d.shape[-1]:
                    z_d[:, :, self.noise_token_id] = -float("inf")
                lse = torch.logsumexp(z_d, dim=-1, keepdim=True)
                top_vals, top_ids = torch.topk(z_d, k=k_cand, dim=-1)
                top_lp = (top_vals - lse).contiguous()
                top_ids = top_ids.to(torch.int64).contiguous()

            if self.hedge_weight > 0.0 and top_ids.is_cuda:
                unhedged_scores, _, lattice_scores = self.litetree.score_with_hedge(
                    pending_tokens,
                    head_hidden,
                    top_lp,
                    top_ids,
                    seeds=seeds,
                    root_positions=starts,
                    hedge_w=self.hedge_weight,
                    hedge_top_p=self.hedge_top_p,
                    temperatures=temperatures,
                    root_state=root_state,
                    hidden_state=hidden_state,
                )
            else:
                unhedged_scores, _ = self.litetree.score(
                    pending_tokens,
                    head_hidden,
                    top_lp,
                    top_ids,
                    root_state=root_state,
                    hidden_state=hidden_state,
                )
                if self.hedge_weight > 0.0:
                    hedged_scores = hedge_scores_batched(
                        unhedged_scores,
                        top_ids,
                        top_lp,
                        seeds,
                        starts,
                        w=self.hedge_weight,
                        top_p=self.hedge_top_p,
                    )
                    if isinstance(temperatures, torch.Tensor):
                        use_hedge = (
                            temperatures.to(device=device, dtype=torch.float32).reshape(batch) > 0.0
                        ).view(batch, 1, 1, 1)
                        lattice_scores = torch.where(use_hedge, hedged_scores, unhedged_scores)
                    elif temperatures is not None and float(temperatures) <= 0.0:
                        lattice_scores = unhedged_scores
                    else:
                        lattice_scores = hedged_scores
                else:
                    lattice_scores = unhedged_scores

        # Stage 4: Prefix-sliced best-first tree build with optional full-width survival confidence expansion.
        max_odd = compute_ratio2_max_odd_nodes(
            starts,
            max_budget=self.max_tree_budget,
            scratch_page_id=self.scratch_page_id,
        )
        if fixed_budget is not None or (self.use_ragged_tree_packing and not self.use_evict_staircase):
            width = self.max_tree_budget if fixed_budget is None else int(fixed_budget)
            budgets = torch.full((batch,), width, dtype=torch.int32, device=device)
            tree = build_best_first_trees_batched(
                lattice_scores,
                top_ids,
                pending_tokens,
                starts,
                max_budget=self.max_tree_budget,
                budgets=budgets,
                max_odd_nodes=max_odd,
                sizing_scores=unhedged_scores,
                confidence_width=self._confidence_width,
            )
        elif self.use_cost_optimal_sizing:
            tree = build_best_first_trees_batched(
                lattice_scores,
                top_ids,
                pending_tokens,
                starts,
                max_budget=self.max_tree_budget,
                max_odd_nodes=max_odd,
                sizing_scores=unhedged_scores,
                candidate_widths=self.cost_optimal_widths,
                cost_ms=self.cost_optimal_ms,
                confidence_width=self._confidence_width,
            )
        else:
            budgets = adaptive_tree_budgets(
                top_lp[:, :, 0],
                min_budget=self.min_tree_budget,
                max_budget=self.max_tree_budget,
            )
            tree = build_best_first_trees_batched(
                lattice_scores,
                top_ids,
                pending_tokens,
                starts,
                max_budget=self.max_tree_budget,
                budgets=budgets,
                max_odd_nodes=max_odd,
                sizing_scores=unhedged_scores,
                confidence_width=self._confidence_width,
            )

        if self.tree_broadcast is not None:
            tree = self.tree_broadcast(tree, starts=starts)

        # Stage 5: Early tree Engram publish + confidence update before verify metadata packing and decoder.
        if self.use_ragged_tree_packing:
            tree, verify_meta, tree_parents, packed_grid = _ragged_verify_metadata(
                tree, active, starts, state_rows, page_table, self.ragged_m_total,
            )
            active = tree.lengths > 0
        raw_history = None
        if self._supports_early_engram:
            active_lengths = torch.where(
                active.bool(),
                tree.lengths.to(torch.int32),
                torch.zeros_like(tree.lengths, dtype=torch.int32),
            )
            if self._async_early_engram and tree.tokens.is_cuda:
                pending_engram = self.decoder.table_requests.start_publish_tree_engram(
                    token_ids=tree.tokens,
                    tree_parents=tree.parents,
                    starts=starts,
                    state_rows=state_rows,
                    auxiliary_stream_handle=self._aux_stream_handle,
                    has_auxiliary_stream=True,
                    query_start_loc=self._verify_qsl,
                    live_counts=self._verify_live_counts,
                    lengths=active_lengths,
                    anchors=(tree.tokens,),
                )
                raw_history = pending_engram.raw_history
            else:
                raw_history = self.decoder.publish_tree_engram(
                    token_ids=tree.tokens,
                    tree_parents=tree.parents,
                    starts=starts,
                    state_rows=state_rows,
                    query_start_loc=self._verify_qsl,
                    live_counts=self._verify_live_counts,
                    lengths=active_lengths,
                )
        if self._publish_confidence_enabled:
            _publish_tree_confidence(
                self.confidence_output,
                self.confidence_frame,
                tree,
                active,
                batch=batch,
                max_tree_budget=self.max_tree_budget,
            )

        if not self.use_ragged_tree_packing:
            verify_meta, tree_parents = pack_tree_verify_metadata(
                tree,
                active=active,
                starts=starts,
                state_rows=state_rows,
                page_table=page_table,
                qsl=self._verify_qsl,
                live_counts=self._verify_live_counts,
                sample_indices=self._verify_sample_indices,
            )
        if raw_history is not None:
            hidden, logits, auxiliary, records = self.decoder(
                verify_meta,
                tree_parents=tree_parents,
                scratch_page_id=self.scratch_page_id,
                precomputed_raw_history=raw_history,
            )
        else:
            hidden, logits, auxiliary, records = self.decoder(
                verify_meta,
                tree_parents=tree_parents,
                scratch_page_id=self.scratch_page_id,
            )

        # Stage 6: Fork DSpark context preparation on auxiliary stream behind vocabulary-parallel tree verification.
        pending_context = None
        pending_context_main = None
        if auxiliary is not None:
            if self._overlap_context:
                pending_context = self.context.start_prepare(auxiliary, verify_meta, anchors=(logits,))
            elif self._overlap_context_main:
                pending_context_main = self.context.start_prepare_main(auxiliary, anchors=(logits,))

        if self.use_ragged_tree_packing:
            # Sampling and logprob commit both consume the original [B, W] grid.
            logits = logits.index_select(0, packed_grid.flatten())
        verify_logits_3d = logits.view(batch, self.max_tree_budget, -1)
        if self.vp_verifier is not None:
            verification = self.vp_verifier(
                tree,
                verify_logits_3d,
                seeds=seeds,
                root_positions=starts,
                active=active,
                slots=slots,
                temperature=1.0 if temperatures is None else temperatures,
                token_limits=token_limits,
                eos_ids=eos_ids,
                eos_counts=eos_counts,
                carry_block=self.carry.max_block if self.carry_enabled else 1,
            )
        else:
            verification = sample_and_match_tree_verify(
                tree,
                seeds=seeds,
                root_positions=starts,
                active=active,
                target_logits=verify_logits_3d,
                temperature=1.0 if temperatures is None else temperatures,
                token_limits=token_limits,
                row_slot_ids=slots if eos_ids is not None else None,
                eos_ids=eos_ids,
                eos_counts=eos_counts,
                carry_block=self.carry.max_block if self.carry_enabled else 1,
                carry_topk=self.carry_topk,
                mask_token_id=self.noise_token_id,
                compute_carry_top8=self.carry_enabled,
            )

        # Stage 7: Path-indexed decoder + hidden commits concurrent with auxiliary context preparation,
        # followed by overlapped draft KV commit on the auxiliary stream beside Helios commit + VP logprobs.
        accepted_counts = torch.where(active.bool(), verification.path_len, torch.zeros_like(verification.path_len))
        if self.global_kv_index_broadcast is not None:
            self.decoder.commit(
                accepted_counts,
                records,
                verify_meta,
                accepted_path=verification.path_nodes,
                broadcast_indices_fn=self.global_kv_index_broadcast,
            )
        else:
            self.decoder.commit(accepted_counts, records, verify_meta, accepted_path=verification.path_nodes)
        if pool is not None:
            if self.use_ragged_tree_packing:
                term_flat = packed_grid.gather(1, verification.terminal_node.long().clamp_min(0)[:, None]).flatten()
            else:
                term_flat = (
                    torch.arange(batch, dtype=torch.int64, device=device) * self.max_tree_budget
                    + verification.terminal_node.to(torch.int64)
                )
            save_hidden(hidden[term_flat], pool.last_hidden, state_rows, active.bool())
        if (
            self.carry_enabled
            and self.carry is not None
            and verification.carry_top8_ids is not None
            and verification.carry_top8_probs is not None
        ):
            self.carry.update(
                verification.carry_top8_ids,
                verification.carry_top8_probs,
                verification.bonus_tokens,
                slots,
                generations,
                active.bool(),
                carry_src_rows=verification.carry_src_rows,
                verify_tokens=tree.tokens,
            )

        if pending_context is not None and self._can_async_draft_kv_commit and accepted_counts.is_cuda:
            ctx_aux, ctx_pos, ctx_bufs, ctx_ws, ctx_norm = pending_context
            ctx_slots = _build_tree_context_slots(verify_meta, accepted_counts, verification.path_nodes)
            draft_windows = list(self.context.draft_windows)
            _start_solodspark_draft_kv_commit(
                ctx_norm,
                ctx_slots,
                draft_windows,
                self.context.stream_handle,
            )
            logits_c = logits.contiguous()
            order_barrier(logits_c, draft_windows)
            order_barrier(verification.path_input_tokens, draft_windows)
            path_sample_idx = map_tree_sample_indices_to_accepted_path(
                self._verify_sample_indices,
                verification.path_nodes,
                batch=batch,
                width=self.max_tree_budget,
            )
            commit_kw: dict[str, object] = {}
            if self._use_vp_raw_lse and verification.path_raw_lse is not None:
                commit_kw["raw_lse"] = verification.path_raw_lse
            committed = self.commit_op(
                logits_c,
                acceptance=verification.acceptance,
                inputs=verification.path_input_tokens,
                slots=slots,
                generations=generations,
                token_limits=token_limits,
                sample_indices=path_sample_idx,
                **commit_kw,
            )
            _join_solodspark_draft_kv_commit(
                committed.emitted_count,
                ctx_aux,
                ctx_pos,
                ctx_slots,
                draft_windows,
                ctx_bufs,
                ctx_ws,
                ctx_norm,
                self.context.stream_handle,
            )
        else:
            if self.commit_op is not None:
                path_sample_idx = map_tree_sample_indices_to_accepted_path(
                    self._verify_sample_indices,
                    verification.path_nodes,
                    batch=batch,
                    width=self.max_tree_budget,
                )
                commit_kw = {}
                if self._use_vp_raw_lse and verification.path_raw_lse is not None:
                    commit_kw["raw_lse"] = verification.path_raw_lse
                self.commit_op(
                    logits.contiguous(),
                    acceptance=verification.acceptance,
                    inputs=verification.path_input_tokens,
                    slots=slots,
                    generations=generations,
                    token_limits=token_limits,
                    sample_indices=path_sample_idx,
                    **commit_kw,
                )
            if pending_context is not None:
                self.context.commit_prepared(
                    pending_context,
                    accepted_counts,
                    verify_meta,
                    accepted_path=verification.path_nodes,
                )
            elif pending_context_main is not None:
                self.context.commit_prepared_main(
                    pending_context_main,
                    accepted_counts,
                    verify_meta,
                    dependencies=self._context_main_dependencies,
                    accepted_path=verification.path_nodes,
                )
            elif self.context is not None and auxiliary is not None:
                self.context(auxiliary, accepted_counts, verify_meta, accepted_path=verification.path_nodes)
        return tree, verification


class SoloSpecOnePassRound:
    """CUDA-graph-safe One-Pass 16-row (V=8, P'=1, D=7) round (B = 1..2).

    Executes verification of ``V=8`` drafted tree nodes and drafting of the next round's
    ``V=8`` tree in a single packed 16-row forward pass:
      - ``V`` rows ``[0:8]`` and ``P'`` row ``[8]`` run untouched frozen base weights,
        exact routing, and exact Engram lookup (0-ULP bit-identical to standalone verify).
      - ``D`` rows ``[9:16]`` run row-selective ``r=128`` BF16 MLA LoRA, ``pvd_pool_k6``
        V-pool-constrained MoE routing, and Engram zero-masking.
      - ``P'`` and ``D`` rows are never committed into KV or Engram continuation state.
    """

    def __init__(
        self,
        *,
        decoder,
        litetree: PreparedLiteTreeScorer,
        tree_state: OnePassTreeState,
        batch: int,
        layout: OnePassWindowLayout | None = None,
        hedge_weight: float = 0.5,
        hedge_top_p: float = 0.95,
        carry_topk: int = DEFAULT_CARRY_TOPK,
        noise_token_id: int = DSPARK_NOISE_TOKEN_ID,
        scratch_page_id: int = -1,
    ) -> None:
        if not 1 <= batch <= SOLODSPARK_MAX_TREE_BATCH:
            raise ValueError(f"SoloSpecOnePassRound supports B in [1, {SOLODSPARK_MAX_TREE_BATCH}], got {batch}")
        self.layout = layout or OnePassWindowLayout(
            verify_rows=ONEPASS_VERIFY_ROWS,
            pending_rows=ONEPASS_PENDING_ROWS,
            draft_rows=ONEPASS_DRAFT_ROWS,
        )
        self.decoder = decoder
        self.litetree = litetree
        self.tree_state = tree_state
        self.batch = int(batch)
        self.hedge_weight = float(hedge_weight)
        self.hedge_top_p = float(hedge_top_p)
        self.carry_topk = int(carry_topk)
        self.noise_token_id = int(noise_token_id)
        self.scratch_page_id = int(scratch_page_id)
        self.commit_op: PreparedSpeculativeCommit | None = None
        dev = tree_state.tokens.device
        total = self.batch * self.layout.total_rows
        self._verify_qsl = persistent_copy(
            torch.arange(0, total + 1, self.layout.total_rows, dtype=torch.int32, device=dev)
        )
        self._verify_live_counts = persistent_copy(
            torch.tensor([total, self.batch], dtype=torch.int32, device=dev)
        )
        self._verify_sample_indices = persistent_copy(
            torch.arange(total, dtype=torch.int64, device=dev)
        )
        self._v_sample_indices = persistent_copy(
            torch.arange(self.batch * self.layout.verify_rows, dtype=torch.int64, device=dev)
        )
        record_numeric_tensor(self._verify_qsl)
        record_numeric_tensor(self._verify_live_counts)
        record_numeric_tensor(self._verify_sample_indices)
        record_numeric_tensor(self._v_sample_indices)

    def run_step(
        self,
        *,
        slots: torch.Tensor,
        generations: torch.Tensor,
        pending_tokens: torch.Tensor,
        starts: torch.Tensor,
        state_rows: torch.Tensor,
        page_table: torch.Tensor,
        active: torch.Tensor,
        seeds: torch.Tensor,
        temperatures: torch.Tensor | None = None,
        eos_ids: torch.Tensor | None = None,
        eos_counts: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        pool=None,
    ) -> tuple[DraftTreeBatch, TreeVerificationResult, DraftTreeBatch]:
        """Execute one packed 16-row [V=8 | P'=1 | D=7] One-Pass round on device."""
        device = starts.device
        batch = self.batch
        v_rows = self.layout.verify_rows
        exact_rows = self.layout.exact_rows
        d_rows = self.layout.draft_rows
        total_rows = self.layout.total_rows
        k_cand = int(self.litetree.config.top_k)

        # 1. Load previous round's pending V=8 tree (or single root [pending_token] on first round).
        verify_tree = self.tree_state.load_batch(slots, generations, pending_tokens, starts)

        # 2. Pack [V=8 | P'=1 | D=7] metadata + tree_parents and run ONE single decoder forward.
        verify_meta, tree_parents = pack_onepass_verify_metadata(
            verify_tree,
            pending_tokens=pending_tokens,
            active=active,
            starts=starts,
            state_rows=state_rows,
            page_table=page_table,
            layout=self.layout,
            noise_token_id=self.noise_token_id,
            qsl=self._verify_qsl,
            live_counts=self._verify_live_counts,
            sample_indices=self._verify_sample_indices,
        )
        hidden, logits, _, records = self.decoder(
            verify_meta,
            tree_parents=tree_parents,
            scratch_page_id=self.scratch_page_id,
        )

        # 3. Verify ONLY the V=8 rows (bit-identical to standalone verify; P' and D are isolated).
        logits_3d = logits.view(batch, total_rows, -1)
        hidden_3d = hidden.view(batch, total_rows, -1)
        v_logits = logits_3d[:, :v_rows, :].contiguous()
        verification = sample_and_match_tree_verify(
            verify_tree,
            seeds=seeds,
            root_positions=starts,
            active=active,
            target_logits=v_logits,
            temperature=1.0 if temperatures is None else temperatures,
            token_limits=token_limits,
            row_slot_ids=slots if eos_ids is not None else None,
            eos_ids=eos_ids,
            eos_counts=eos_counts,
            carry_block=v_rows,
            carry_topk=self.carry_topk,
            mask_token_id=self.noise_token_id,
            compute_carry_top8=False,
        )

        # 4. Draft next round's V=8 tree from D rows [9:16] via LiteTree + Gumbel Hedge.
        draft_depth = min(d_rows, int(self.litetree.config.depth))
        d_logits = logits_3d[:, exact_rows : exact_rows + draft_depth, :].float()
        d_hidden = hidden_3d[:, exact_rows : exact_rows + draft_depth, :].contiguous()
        d_lse = torch.logsumexp(d_logits, dim=-1, keepdim=True)
        d_top_vals, d_top_ids = torch.topk(d_logits, k=k_cand, dim=-1)
        d_top_lp = (d_top_vals - d_lse).contiguous()
        d_top_ids = d_top_ids.to(torch.int64).contiguous()

        next_roots = verification.bonus_tokens
        next_starts = starts + verification.path_len.to(torch.int64)
        lattice_scores, _ = self.litetree.score(next_roots, d_hidden, d_top_lp, d_top_ids)
        if self.hedge_weight > 0.0:
            lattice_scores = hedge_scores_batched(
                lattice_scores,
                d_top_ids,
                d_top_lp,
                seeds,
                next_starts,
                w=self.hedge_weight,
                top_p=self.hedge_top_p,
            )
        next_max_odd = compute_ratio2_max_odd_nodes(
            next_starts,
            max_budget=v_rows,
            scratch_page_id=self.scratch_page_id,
        )
        next_tree = build_best_first_trees_batched(
            lattice_scores,
            d_top_ids,
            next_roots,
            next_starts,
            max_budget=v_rows,
            max_odd_nodes=next_max_odd,
        )

        # 5. Commit ONLY the accepted V branch into KV / Engram, and persist next_tree for next round.
        accepted_counts = torch.where(active.bool(), verification.path_len, torch.zeros_like(verification.path_len))
        if self.global_kv_index_broadcast is not None:
            self.decoder.commit(
                accepted_counts,
                records,
                verify_meta,
                accepted_path=verification.path_nodes,
                broadcast_indices_fn=self.global_kv_index_broadcast,
            )
        else:
            self.decoder.commit(accepted_counts, records, verify_meta, accepted_path=verification.path_nodes)
        if pool is not None:
            term_flat = (
                torch.arange(batch, dtype=torch.int64, device=device) * total_rows
                + verification.terminal_node.to(torch.int64)
            )
            save_hidden(hidden[term_flat], pool.last_hidden, state_rows, active.bool())
        self.tree_state.store_batch(slots, generations, active, next_tree)
        if self.commit_op is not None:
            path_sample_idx = map_tree_sample_indices_to_accepted_path(
                self._v_sample_indices,
                verification.path_nodes,
                batch=batch,
                width=v_rows,
            )
            self.commit_op(
                v_logits.reshape(-1, v_logits.shape[-1]).contiguous(),
                acceptance=verification.acceptance,
                inputs=verification.path_input_tokens,
                slots=slots,
                generations=generations,
                sample_indices=path_sample_idx,
            )
        return verify_tree, verification, next_tree


class _LocalMarkovProjection:
    """Zero-collective full-vocabulary FP32 Markov logits from replicated embed and FP8/BF16 head."""

    def __init__(self, markov_embed: torch.Tensor, markov_head, tokens: torch.Tensor, *, session, name: str) -> None:
        from hyperflare_recipes.components.embedding import PreparedEmbedding
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.markov_sampling import (
            PreparedRowScaledFP8MarkovProjection,
            RowScaledFP8MarkovWeight,
        )

        rows, device = int(tokens.numel()), tokens.device
        rank = int(markov_embed.shape[1])
        vocab = int(markov_embed.shape[0])
        embedding = torch.zeros((rows, rank), dtype=torch.bfloat16, device=device)
        output = torch.zeros((rows, vocab), dtype=torch.float32, device=device)
        self.embed = PreparedEmbedding(
            markov_embed, tokens, embedding, session=session, name=name + ".embed"
        ).functional(session=session, dynamic_inputs=True)
        if isinstance(markov_head, RowScaledFP8MarkovWeight):
            self.projection = PreparedRowScaledFP8MarkovProjection(
                embedding, markov_head, output, session=session, name=name + ".head"
            ).functional(session=session)
        else:
            self.projection = UnquantizedProjection(
                embedding, markov_head, output, session=session, name=name + ".head"
            ).functional(session=session)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.projection(self.embed(token_ids=tokens)).float()


class PreparedSoloDSparkHeliosRound:
    """Helios-callable SoloDSpark tree round, optionally with fixed-capacity verification."""

    def __init__(
        self,
        owner,
        batch: int,
        max_tree_budget: int,
        name: str,
        *,
        min_tree_budget: int = SOLODSPARK_MIN_TREE_BUDGET,
        hedge_weight: float = 0.5,
        hedge_top_p: float = 0.95,
        use_cost_optimal_sizing: bool = False,
        cost_optimal_widths: tuple[int, ...] = SOLODSPARK_COST_OPTIMAL_WIDTHS,
        cost_optimal_ms: tuple[float, ...] = SOLODSPARK_SM120_TP4_COST_MS,
        carry_enabled: bool | None = None,
        parent_mix_k: int = 1,
        draft_block_size: int | None = None,
        prefix_limits: torch.Tensor | None = None,
        confidence_output: torch.Tensor | None = None,
        shared_draft_op=None,
        shared_draft_backbone=None,
        shared_litetree=None,
        shared_markov_root=None,
        shared_markov_mix=None,
        shared_vp_shortlist_gather=None,
        use_ragged_tree_packing: bool = False,
        ragged_m_total: int = 64,
        use_evict_staircase: bool = False,
        use_draft_coprune: bool = False,
    ) -> None:
        if use_ragged_tree_packing and ragged_m_total not in FORESPARK_STATIC_BUCKETS:
            raise ValueError(f"ragged_m_total must be one of {FORESPARK_STATIC_BUCKETS}")
        self.use_ragged_tree_packing = use_ragged_tree_packing
        self.ragged_m_total = ragged_m_total
        self.use_evict_staircase = use_evict_staircase
        self.use_draft_coprune = use_draft_coprune
        self.owner = owner
        self.batch = int(batch)
        self.max_tree_budget = int(max_tree_budget)
        self.min_tree_budget = int(min(min_tree_budget, max_tree_budget))
        self.hedge_weight = float(hedge_weight)
        self.hedge_top_p = float(hedge_top_p)
        self.use_cost_optimal_sizing = bool(use_cost_optimal_sizing or use_evict_staircase)
        self.cost_optimal_widths = tuple(int(v) for v in cost_optimal_widths)
        self.cost_optimal_ms = tuple(float(c) for c in cost_optimal_ms)
        self.carry_enabled = carry_enabled
        self.parent_mix_k = max(1, int(parent_mix_k))
        self.draft_block_size = None if draft_block_size is None else int(draft_block_size)
        self.prefix_limits = prefix_limits
        self.confidence_output = confidence_output
        self.shared_draft_op = shared_draft_op
        self.shared_draft_backbone = shared_draft_backbone
        self.shared_litetree = shared_litetree
        self.shared_markov_root = shared_markov_root
        self.shared_markov_mix = shared_markov_mix
        self.shared_vp_shortlist_gather = shared_vp_shortlist_gather
        self.name = name
        self.round: SoloDSparkTreeRound | None = None
        self.commit_op: PreparedSpeculativeCommit | None = None
        self.draft_op = None
        self.litetree_scorer: PreparedLiteTreeScorer | None = None
        self.markov_root = None
        self.markov_mix = None
        self.vp_shortlist_gather = None
        self._draft_meta_qsl: torch.Tensor | None = None
        self._draft_meta_live: torch.Tensor | None = None
        self._draft_meta_samples: torch.Tensor | None = None
        self._resolved_draft_block_size: int = 0
        self._has_parameters: bool = False
        self._state_rows_2d: bool = False

    def prepare(self) -> None:
        o = self.owner
        b = self.batch
        w = self.max_tree_budget
        device = o.pool.backing.device
        solodspark = getattr(o.weights, "solodspark", None)
        if solodspark is None or solodspark.litetree is None:
            raise ValueError("SoloDSpark tree round requires loaded weights.solodspark.litetree artifacts")
        block = int(o.block_size) if self.draft_block_size is None else self.draft_block_size
        self._resolved_draft_block_size = block
        draft_tokens = b * block
        verify_tokens = self.ragged_m_total if self.use_ragged_tree_packing else b * w
        blocks = int(o.inputs.page_tables.shape[1])
        self._has_parameters = hasattr(o.requests, "parameters")
        self._state_rows_2d = o.inputs.request_state_rows.ndim == 2

        draft_qsl = persistent_copy(torch.arange(0, draft_tokens + 1, block, dtype=torch.int32, device=device))
        draft_live = persistent_copy(torch.tensor([draft_tokens, b], dtype=torch.int32, device=device))
        draft_samples = persistent_copy(torch.arange(draft_tokens, dtype=torch.int64, device=device))
        record_numeric_tensor(draft_qsl)
        record_numeric_tensor(draft_live)
        record_numeric_tensor(draft_samples)
        self._draft_meta_qsl = draft_qsl
        self._draft_meta_live = draft_live
        self._draft_meta_samples = draft_samples

        draft_pt = torch.zeros((b, blocks), dtype=torch.int32, device=device)
        draft_meta = Metadata(
            token_ids=torch.zeros((draft_tokens,), dtype=torch.int64, device=device),
            positions=torch.arange(draft_tokens, dtype=torch.int64, device=device),
            requests=torch.arange(b, dtype=torch.int32, device=device)[:, None].expand(b, block).reshape(-1).contiguous(),
            query_start_loc=draft_qsl,
            starts=torch.zeros((b,), dtype=torch.int64, device=device),
            lengths=torch.full((b,), block, dtype=torch.int32, device=device),
            state_rows=torch.arange(1, b + 1, dtype=torch.int64, device=device),
            page_table=draft_pt,
            token_page_table=_expand_token_page_table(draft_pt, b, block),
            live_counts=draft_live,
            sample_indices=draft_samples,
            max_query_tokens=block,
        )
        verify_pt = torch.zeros((b, blocks), dtype=torch.int32, device=device)
        if self.use_ragged_tree_packing:
            live = min(verify_tokens, b * w)
            verify_qsl = torch.arange(b + 1, dtype=torch.int32, device=device) * live // b
            verify_lengths = verify_qsl.diff()
            verify_requests = torch.searchsorted(
                verify_qsl[1:], torch.arange(verify_tokens, dtype=torch.int32, device=device),
                right=True, out_int32=True,
            ).remainder_(b)
            verify_pages = verify_pt.index_select(0, verify_requests.long())
        else:
            live = verify_tokens
            verify_qsl = torch.arange(0, verify_tokens + 1, w, dtype=torch.int32, device=device)
            verify_lengths = torch.full((b,), w, dtype=torch.int32, device=device)
            verify_requests = torch.arange(b, dtype=torch.int32, device=device)[:, None].expand(b, w).reshape(-1).contiguous()
            verify_pages = _expand_token_page_table(verify_pt, b, w)
        verify_meta = Metadata(
            token_ids=torch.zeros((verify_tokens,), dtype=torch.int64, device=device),
            positions=torch.arange(verify_tokens, dtype=torch.int64, device=device),
            requests=verify_requests,
            query_start_loc=verify_qsl,
            starts=torch.zeros((b,), dtype=torch.int64, device=device),
            lengths=verify_lengths,
            state_rows=torch.arange(1, b + 1, dtype=torch.int64, device=device),
            page_table=verify_pt,
            token_page_table=verify_pages,
            live_counts=torch.tensor([live, min(live, b)], dtype=torch.int32, device=device),
            sample_indices=torch.arange(verify_tokens, dtype=torch.int64, device=device),
            max_query_tokens=w,
        )
        if live < verify_tokens:
            verify_meta.positions[live:].fill_(-1)
        effective_carry = bool(solodspark.carry_enabled) if self.carry_enabled is None else bool(self.carry_enabled)
        shard = getattr(o.weights, "shard", None)
        world_size = 1 if shard is None else int(shard.world_size)
        rank = 0 if shard is None else int(shard.rank)
        use_vp = bool(
            getattr(o, "vocabulary_parallel_sampling", False)
            and world_size > 1
            and getattr(o, "sampling_runtime", None) is not None
            and getattr(o, "logprob_runtime", None) is not None
            and not effective_carry
        )
        draft_depth = min(block, int(solodspark.litetree.config.depth), max(1, w - 1))

        if self.shared_draft_op is not None:
            draft_op = self.shared_draft_op
        else:
            draft_scratch = o.draft_scratch.rows(draft_tokens, draft_tokens)
            draft_kwargs: dict[str, object] = dict(
                session=o.session,
                name=f"{self.name}.draft",
                workspace=o.workspace,
                vocabulary_parallel=use_vp,
                logit_slice=(0, draft_depth),
                **o.collectives,
            )
            if self.shared_draft_backbone is not None:
                draft_kwargs["backbone"] = self.shared_draft_backbone
            draft_op = o.forwards.draft(
                o.weights, draft_scratch, draft_meta, o.pool, **draft_kwargs
            )
            if hasattr(draft_op, "release_outputs"):
                draft_op.release_outputs()
        self.draft_op = draft_op

        verify_scratch = o.scratch.rows(verify_tokens, verify_tokens)
        decoder_op = o.forwards.decoder(
            o.weights, o.tables, verify_scratch, verify_meta, o.pool,
            mode="verify", session=o.session, name=f"{self.name}.verify", workspace=o.workspace,
            vocabulary_parallel=use_vp, tree_verify=True, **o.collectives,
        )
        dec_local_logits = getattr(decoder_op, "local_logits", None)
        weight_head = getattr(o.weights, "head", None)
        verify_local_vocab = (
            int(dec_local_logits.shape[-1])
            if dec_local_logits is not None
            else (int(weight_head.shape[0]) if weight_head is not None else int(o.requests.vocab_size))
        )
        if hasattr(decoder_op, "release_outputs"):
            decoder_op.release_outputs()
        aux_shape = getattr(decoder_op, "auxiliary_shape", (verify_tokens, 0))
        context_op = (
            o.forwards.context(
                o.weights,
                torch.zeros(aux_shape, dtype=torch.bfloat16, device=device),
                verify_meta,
                o.pool,
                session=o.session,
                name=f"{self.name}.context",
                workspace=o.workspace,
            ).functional()
            if aux_shape[1] > 0
            else None
        )
        draft_weights = getattr(o.weights, "draft", None)
        if self.shared_litetree is not None:
            litetree_scorer = self.shared_litetree
        else:
            lt_markov_embed = None
            lt_markov_head = None
            if solodspark.litetree.markov_fusion is None and draft_weights is not None:
                lt_markov_embed = getattr(draft_weights, "markov_embedding", None)
                lt_markov_head = (
                    solodspark.replicated_markov_head
                    if solodspark.replicated_markov_head is not None
                    else getattr(draft_weights, "markov_head", None)
                )
            litetree_scorer = PreparedLiteTreeScorer(
                solodspark.litetree,
                o.weights.embedding,
                markov_embed=lt_markov_embed,
                markov_head=lt_markov_head,
                bf16_projections=bool(device.type == "cuda"),
            )
        self.litetree_scorer = litetree_scorer

        vp_shortlist = None
        vp_verifier = None
        markov_root = self.shared_markov_root
        markov_mix = self.shared_markov_mix
        if use_vp:
            draft_local_vocab = int(draft_op.local_logit_shape[-1])
            draft_start = rank * draft_local_vocab
            verify_start = rank * verify_local_vocab
            mk_embed = getattr(draft_weights, "markov_embedding", None) if draft_weights is not None else None
            mk_head = getattr(draft_weights, "markov_head", None) if draft_weights is not None else None
            vp_shortlist = PreparedVPMarkovShortlists(
                batch=b,
                depth=draft_depth,
                local_vocab=draft_local_vocab,
                vocab_size=o.requests.vocab_size,
                top_k=int(solodspark.litetree.config.top_k),
                start=draft_start,
                world_size=world_size,
                device=device,
                markov_embed=mk_embed,
                markov_head=mk_head,
                noise_token_id=o.weights.config.draft.noise_token,
                parent_mix_k=self.parent_mix_k,
                runtime=o.logprob_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.vp_shortlist",
                shared_gather=self.shared_vp_shortlist_gather,
            )
            self.vp_shortlist_gather = vp_shortlist.gather
            vp_verifier = PreparedVPTreeVerifier(
                batch=b,
                nodes=w,
                local_vocab=verify_local_vocab,
                vocab_size=o.requests.vocab_size,
                start=verify_start,
                world_size=world_size,
                device=device,
                requests=o.requests,
                apply_filters=bool(getattr(o, "vocabulary_filter_targets", False)),
                compute_raw_lse=True,
                runtime=o.sampling_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.vp_verify",
            )
        elif (
            markov_root is None
            and o.forwards.markov is not None
            and draft_weights is not None
            and getattr(draft_weights, "markov_head", None) is not None
        ):
            replicated_mk = getattr(solodspark, "replicated_markov_head", None)
            m_mix = min(self.parent_mix_k, int(solodspark.litetree.config.top_k))
            if replicated_mk is not None:
                markov_root = _LocalMarkovProjection(
                    draft_weights.markov_embedding,
                    replicated_mk,
                    torch.zeros(b, dtype=torch.int64, device=device),
                    session=o.session,
                    name=f"{self.name}.markov_root",
                )
                if draft_depth > 1:
                    markov_mix = _LocalMarkovProjection(
                        draft_weights.markov_embedding,
                        replicated_mk,
                        torch.zeros(b * m_mix, dtype=torch.int64, device=device),
                        session=o.session,
                        name=f"{self.name}.markov_mix",
                    )
            else:
                mk_head = draft_weights.markov_head
                mk_rows = int(mk_head.shape[0]) if isinstance(mk_head, torch.Tensor) else int(mk_head.out_features)
                mk_vocab = int(draft_weights.markov_embedding.shape[0])
                mk_rt = o.collectives["vocabulary_runtime"] if mk_rows != mk_vocab else None
                markov_root = o.forwards.markov(
                    o.weights,
                    torch.zeros(b, dtype=torch.int64, device=device),
                    runtime=mk_rt,
                    coordinator=o.collectives["coordinator"],
                    session=o.session,
                    name=f"{self.name}.markov_root",
                )
                if draft_depth > 1:
                    markov_mix = o.forwards.markov(
                        o.weights,
                        torch.zeros(b * m_mix, dtype=torch.int64, device=device),
                        runtime=mk_rt,
                        coordinator=o.collectives["coordinator"],
                        session=o.session,
                        name=f"{self.name}.markov_mix",
                    )
        self.markov_root = markov_root
        self.markov_mix = markov_mix

        if effective_carry and (not hasattr(o, "prediction_carry") or o.prediction_carry is None):
            o.prediction_carry = PredictionCarryState.allocate(
                o.requests.capacity,
                max(block, w),
                device,
                topk=DEFAULT_CARRY_TOPK,
                mask_id=o.weights.config.draft.noise_token,
            )
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        dummy_acc = SpeculativeAcceptance.allocate(b, w, device)
        dummy_in = torch.zeros((b, w), dtype=torch.int64, device=device)
        dummy_limits = torch.full((b,), w, dtype=torch.int32, device=device)
        if use_vp:
            from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs

            dummy_local_logits = torch.zeros((b * w, verify_local_vocab), dtype=torch.float32, device=device)
            dummy_sample_idx = torch.arange(b * w, dtype=torch.int64, device=device)
            dummy_raw_lse = torch.zeros((b, w), dtype=torch.float32, device=device)
            vp_logprobs = PreparedVocabularyParallelLogprobs(
                dummy_local_logits,
                o.completion,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                o.frame,
                vocabulary=o.requests.vocab_size,
                offset=rank * verify_local_vocab,
                runtime=o.logprob_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.logprobs",
                sample_indices=dummy_sample_idx,
                batch=b,
                width=w,
                raw_lse=dummy_raw_lse,
            )
            commit_op = PreparedSpeculativeCommit(
                o.requests,
                dummy_acc,
                dummy_in,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                o.completion,
                o.frame,
                o.sequence,
                logits=None,
                logprobs=vp_logprobs,
                rng=o.rng,
                draft_context_lag=0,
                token_limits=dummy_limits,
                verification_width=w,
                compact_logits=False,
            )
            commit_op.prepare()
            self.commit_op = commit_op.functional(session=o.session)
        else:
            dummy_logits = torch.zeros((b * w, o.requests.vocab_size), dtype=torch.float32, device=device)
            commit_op = PreparedSpeculativeCommit(
                o.requests,
                dummy_acc,
                dummy_in,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                o.completion,
                o.frame,
                o.sequence,
                logits=dummy_logits,
                rng=o.rng,
                draft_context_lag=0,
                token_limits=dummy_limits,
                verification_width=w,
                compact_logits=True,
            )
            commit_op.prepare()
            self.commit_op = commit_op.functional()
        aux_stream = (
            o.workspace.auxiliary_stream
            if isinstance(o.workspace, ScratchArena) and getattr(o.workspace, "overlap", False)
            else None
        )
        overlap_context = bool(
            context_op is not None
            and callable(getattr(context_op, "can_overlap_with", None))
            and context_op.can_overlap_with(
                getattr(o, "sampling_runtime", None),
                getattr(o, "logprob_runtime", None),
                getattr(o, "result_runtime", None),
            )
        )
        overlap_context_main = bool(
            (not overlap_context)
            and context_op is not None
            and callable(getattr(context_op, "can_overlap_main", None))
            and context_op.can_overlap_main()
        )
        context_main_deps = (
            (o.pool.last_hidden,)
            if (o.completion is None or o.completion.logprobs is None)
            else (o.completion.logprobs, o.pool.last_hidden)
        )
        publish_conf = self.confidence_output is not None and w > 1
        conf_slots = int(self.confidence_output.shape[2]) if publish_conf else 0
        conf_width = max(w, conf_slots + 1) if publish_conf else 0
        result_runtime = getattr(o, "result_runtime", None)
        tree_broadcast = None
        global_kv_index_broadcast = None
        if world_size > 1 and result_runtime is not None:
            tree_broadcast = PreparedTreeBroadcast(
                batch=b,
                width=w,
                confidence_width=conf_width,
                world_size=world_size,
                device=device,
                runtime=result_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.tree_bcast",
            )
            gk_state = getattr(decoder_op, "global_kv_index_state", None)
            if gk_state is not None:
                global_kv_index_broadcast = PreparedGlobalKVIndexBroadcast(
                    batch=b,
                    topk=int(gk_state.indices.shape[1]),
                    device=device,
                    runtime=result_runtime,
                    session=o.session,
                    coordinator=o.collectives["coordinator"],
                    name=f"{self.name}.global_kv_index_bcast",
                )
        async_early_engram = False
        if (
            not self.use_ragged_tree_packing
            and aux_stream is not None
            and callable(getattr(getattr(decoder_op, "table_requests", None), "start_publish_tree_engram", None))
        ):
            for layer in getattr(decoder_op, "layers", ()):
                engram_mod = getattr(layer, "engram", None)
                if engram_mod is not None and callable(getattr(engram_mod, "enable_async_publish_sync", None)):
                    engram_mod.enable_async_publish_sync(int(aux_stream.cuda_stream))
                    async_early_engram = True
                    break
        self.round = SoloDSparkTreeRound(
            decoder=decoder_op,
            draft=draft_op,
            context=context_op,
            litetree=litetree_scorer,
            carry=o.prediction_carry if effective_carry else None,
            carry_enabled=effective_carry,
            embed_weight=o.weights.embedding,
            batch=b,
            max_tree_budget=w,
            min_tree_budget=self.min_tree_budget,
            hedge_weight=self.hedge_weight,
            hedge_top_p=self.hedge_top_p,
            noise_token_id=o.weights.config.draft.noise_token,
            commit_op=self.commit_op,
            use_cost_optimal_sizing=self.use_cost_optimal_sizing,
            cost_optimal_widths=self.cost_optimal_widths,
            cost_optimal_ms=self.cost_optimal_ms,
            markov_root_fn=markov_root,
            markov_mix_fn=markov_mix,
            parent_mix_k=self.parent_mix_k,
            vp_shortlist=vp_shortlist,
            vp_verifier=vp_verifier,
            auxiliary_stream=aux_stream,
            overlap_context=overlap_context,
            overlap_context_main=overlap_context_main,
            context_main_dependencies=context_main_deps,
            confidence_slots=conf_slots,
            confidence_output=self.confidence_output if publish_conf else None,
            confidence_frame=o.frame if publish_conf else None,
            tree_broadcast=tree_broadcast,
            global_kv_index_broadcast=global_kv_index_broadcast,
            async_early_engram=async_early_engram,
            use_ragged_tree_packing=self.use_ragged_tree_packing,
            ragged_m_total=self.ragged_m_total,
            use_evict_staircase=self.use_evict_staircase,
            use_draft_coprune=self.use_draft_coprune,
        )

    def _publish_confidence(self, tree: DraftTreeBatch, active: torch.Tensor) -> None:
        _publish_tree_confidence(
            self.confidence_output,
            self.owner.frame,
            tree,
            active,
            batch=self.batch,
            max_tree_budget=self.max_tree_budget,
        )

    def __call__(self):
        if self.round is None:
            raise RuntimeError("PreparedSoloDSparkHeliosRound.prepare() must run before invocation")
        o = self.owner
        b = self.batch
        w = self.max_tree_budget
        block = self._resolved_draft_block_size
        device = o.pool.backing.device
        slots = o.inputs.row_slot_ids[:b]
        generations = o.inputs.row_generations[:b]
        safe = slots.clamp(0, o.requests.capacity - 1).long()
        row_idx = torch.arange(b, dtype=torch.int64, device=device)
        active = (
            (row_idx < o.inputs.live_rows.to(torch.int64))
            & (slots >= 0)
            & (slots < o.requests.capacity)
            & (o.requests.generation[safe] == generations)
            & (o.requests.status[safe] == 1)
        )
        starts = torch.where(active, o.requests.consumed_tokens[safe], torch.zeros_like(o.requests.consumed_tokens[safe]))
        raw_state_rows = o.inputs.request_state_rows
        slot_state_rows = raw_state_rows[safe, 0] if self._state_rows_2d else raw_state_rows[safe]
        state_rows = torch.where(active, slot_state_rows, torch.zeros_like(slot_state_rows))
        pending_tokens = torch.where(
            active,
            o.requests.pending_token[safe],
            torch.zeros_like(o.requests.pending_token[safe]),
        ).clamp(0, o.requests.vocab_size - 1)
        page_table = torch.where(
            active[:, None],
            o.inputs.page_tables[safe],
            torch.full_like(o.inputs.page_tables[safe], -1),
        ).contiguous()
        # View as int64 before CUDA indexing (index_cuda rejects uint64) and mask sign bit so
        # Helios uint64 seeds never become negative int64 (which disables Gumbel sampling).
        seeds = o.requests.seed.view(torch.int64)[safe] & 0x7FFFFFFFFFFFFFFF
        temperatures = (
            o.requests.parameters[safe, 0].to(torch.float32)
            if self._has_parameters
            else None
        )
        remaining = (o.requests.max_new_tokens[safe] - o.requests.generated_tokens[safe]).clamp(1, w)
        if self.prefix_limits is not None:
            host_lim = self.prefix_limits[:b].to(torch.int64).clamp(1, w)
        else:
            host_lim = o.inputs.query_lengths[:b].to(torch.int64).clamp(1, w)
        token_limits = torch.minimum(remaining, host_lim).to(torch.int32)

        col = torch.arange(block, dtype=torch.int64, device=device)[None, :]
        draft_pos = torch.where(active[:, None], starts[:, None] + col, torch.full((b, block), -1, dtype=torch.int64, device=device))
        draft_tok = torch.where(col == 0, pending_tokens[:, None], torch.full((b, block), o.weights.config.draft.noise_token, dtype=torch.int64, device=device))
        draft_meta = Metadata(
            token_ids=draft_tok.reshape(-1),
            positions=draft_pos.reshape(-1),
            requests=torch.arange(b, dtype=torch.int32, device=device)[:, None].expand(b, block).reshape(-1).contiguous(),
            query_start_loc=self._draft_meta_qsl,
            starts=starts,
            lengths=torch.where(active, torch.full((b,), block, dtype=torch.int32, device=device), torch.zeros((b,), dtype=torch.int32, device=device)),
            state_rows=state_rows,
            page_table=page_table,
            token_page_table=_expand_token_page_table(page_table, b, block),
            live_counts=self._draft_meta_live,
            sample_indices=self._draft_meta_samples,
            max_query_tokens=block,
        )
        self.round.run_step(
            slots=slots,
            generations=generations,
            pending_tokens=pending_tokens,
            starts=starts,
            state_rows=state_rows,
            page_table=page_table,
            active=active,
            seeds=seeds,
            draft_metadata=draft_meta,
            temperatures=temperatures,
            eos_ids=o.requests.eos_token_ids,
            eos_counts=o.requests.eos_count,
            token_limits=token_limits,
            fixed_budget=w if not self.use_cost_optimal_sizing else None,
            pool=o.pool,
        )
        return None


class PreparedSoloSpecOnePassHeliosRound:
    """Helios-callable One-Pass 16-row (V=8, P'=1, D=7) round registered for B = 1..2."""

    def __init__(
        self,
        owner,
        batch: int,
        name: str,
        *,
        layout: OnePassWindowLayout | None = None,
        hedge_weight: float = 0.5,
        hedge_top_p: float = 0.95,
    ) -> None:
        self.owner = owner
        self.batch = int(batch)
        self.name = name
        self.layout = layout or OnePassWindowLayout(
            verify_rows=ONEPASS_VERIFY_ROWS,
            pending_rows=ONEPASS_PENDING_ROWS,
            draft_rows=ONEPASS_DRAFT_ROWS,
        )
        self.hedge_weight = float(hedge_weight)
        self.hedge_top_p = float(hedge_top_p)
        self.round: SoloSpecOnePassRound | None = None
        self.commit_op: PreparedSpeculativeCommit | None = None

    def prepare(self) -> None:
        o = self.owner
        b = self.batch
        total_rows = self.layout.total_rows
        v_rows = self.layout.verify_rows
        verify_tokens = b * total_rows
        device = o.pool.backing.device
        onepass = getattr(o.weights, "solospec_onepass", None)
        if onepass is None:
            raise ValueError("SoloSpec One-Pass round requires loaded weights.solospec_onepass artifacts")
        blocks = int(o.inputs.page_tables.shape[1])
        verify_qsl = torch.arange(0, verify_tokens + 1, total_rows, dtype=torch.int32, device=device)
        verify_meta = Metadata(
            token_ids=torch.zeros((verify_tokens,), dtype=torch.int64, device=device),
            positions=torch.arange(verify_tokens, dtype=torch.int64, device=device),
            requests=torch.arange(b, dtype=torch.int32, device=device)[:, None].expand(b, total_rows).reshape(-1).contiguous(),
            query_start_loc=verify_qsl,
            starts=torch.zeros((b,), dtype=torch.int64, device=device),
            lengths=torch.full((b,), total_rows, dtype=torch.int32, device=device),
            state_rows=torch.arange(1, b + 1, dtype=torch.int64, device=device),
            page_table=torch.zeros((b, blocks), dtype=torch.int32, device=device),
            token_page_table=torch.zeros((verify_tokens, blocks), dtype=torch.int32, device=device),
            live_counts=torch.tensor([verify_tokens, b], dtype=torch.int32, device=device),
            sample_indices=torch.arange(verify_tokens, dtype=torch.int64, device=device),
            max_query_tokens=total_rows,
        )
        verify_scratch = o.scratch.rows(verify_tokens, verify_tokens)
        decoder_op = o.forwards.decoder(
            o.weights, o.tables, verify_scratch, verify_meta, o.pool,
            mode="verify", session=o.session, name=f"{self.name}.onepass", workspace=o.workspace,
            vocabulary_parallel=False, tree_verify=True,
            onepass_layout=self.layout,
            onepass_lora_layers=onepass.layers,
            onepass_pvd_pool_k6=True,
            **o.collectives,
        )
        litetree_scorer = PreparedLiteTreeScorer(onepass.litetree, o.weights.embedding)
        if not hasattr(o, "onepass_tree_state") or o.onepass_tree_state is None:
            o.onepass_tree_state = OnePassTreeState.allocate(o.requests.capacity, v_rows, device)
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        dummy_acc = SpeculativeAcceptance.allocate(b, v_rows, device)
        dummy_in = torch.zeros((b, v_rows), dtype=torch.int64, device=device)
        dummy_logits = torch.zeros((b * v_rows, o.requests.vocab_size), dtype=torch.float32, device=device)
        commit_op = PreparedSpeculativeCommit(
            o.requests,
            dummy_acc,
            dummy_in,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=dummy_logits,
            rng=o.rng,
            compact_logits=True,
        )
        commit_op.prepare()
        self.commit_op = commit_op.functional()
        self.round = SoloSpecOnePassRound(
            decoder=decoder_op,
            litetree=litetree_scorer,
            tree_state=o.onepass_tree_state,
            batch=b,
            layout=self.layout,
            hedge_weight=self.hedge_weight,
            hedge_top_p=self.hedge_top_p,
        )
        self.round.commit_op = self.commit_op

    def __call__(self):
        if self.round is None:
            raise RuntimeError("PreparedSoloSpecOnePassHeliosRound.prepare() must run before invocation")
        o = self.owner
        b = self.batch
        device = o.pool.backing.device
        slots = o.inputs.row_slot_ids[:b]
        generations = o.inputs.row_generations[:b]
        safe = slots.clamp(0, o.requests.capacity - 1).long()
        row_idx = torch.arange(b, dtype=torch.int64, device=device)
        active = (row_idx < o.inputs.live_rows.to(torch.int64)) & (slots >= 0) & (slots < o.requests.capacity)
        active = active & (o.requests.status[safe] != 2)
        starts = o.requests.consumed_tokens[safe]
        raw_state_rows = o.inputs.request_state_rows
        state_rows = raw_state_rows[safe, 0] if raw_state_rows.ndim == 2 else raw_state_rows[safe]
        pending_tokens = o.requests.pending_token[safe]
        page_table = o.inputs.page_tables[safe]
        seeds = o.requests.seed.view(torch.int64)[safe] & 0x7FFFFFFFFFFFFFFF
        temperatures = (
            o.requests.parameters[safe, 0].to(torch.float32)
            if hasattr(o.requests, "parameters")
            else None
        )
        return self.round.run_step(
            slots=slots,
            generations=generations,
            pending_tokens=pending_tokens,
            starts=starts,
            state_rows=state_rows,
            page_table=page_table,
            active=active,
            seeds=seeds,
            temperatures=temperatures,
            eos_ids=o.requests.eos_token_ids,
            eos_counts=o.requests.eos_count,
            pool=o.pool,
        )
