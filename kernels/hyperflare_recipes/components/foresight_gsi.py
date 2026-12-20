"""Traversal verification for stochastic trees and optional fixed-tree guidance.

Node 0 is committed. Inputs are [batch, nodes], lengths include node 0, and
probability rows [batch, nodes, vocab] condition on the token at that node.
Siblings are in proposal order. Positive-temperature inputs are probabilities
*after* sampling transforms, including temperature. Never substitute calibrated
reach estimates or a deterministic top-k lattice for a stochastic proposal law.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    _TRITON_AVAILABLE = False
else:
    _TRITON_AVAILABLE = True


class ForesightPhase(str, Enum):
    THINK = "THINK"
    INITIAL_IMPL = "INITIAL_IMPL"
    REPAIR_IMPL = "REPAIR_IMPL"
    OTHER = "OTHER"


@dataclass(frozen=True)
class ForesightGSIConfig:
    foresight_beta: float = 0.0
    lambda_entropy: float = 0.25
    lambda_proto: float = 0.50
    active_phases: tuple[str, ...] = ("INITIAL_IMPL", "REPAIR_IMPL")
    min_fork_children: int = 2
    max_reward_clip: float = 8.0
    vp_summary_entropy_slot: int = 30
    vp_summary_proto_slot: int = 31

    def __post_init__(self):
        if not math.isfinite(self.foresight_beta) or self.foresight_beta < 0:
            raise ValueError("foresight_beta must be finite and nonnegative")
        if self.min_fork_children < 2:
            raise ValueError("guidance requires at least two children")
        if not math.isfinite(self.max_reward_clip) or self.max_reward_clip <= 0:
            raise ValueError("max_reward_clip must be finite and positive")
        if {self.vp_summary_entropy_slot, self.vp_summary_proto_slot} != {30, 31}:
            raise ValueError("only VP slots 30 and 31 are reserved for foresight")

    def enabled(self, phase: str) -> bool:
        return (
            self.foresight_beta > 0
            and phase in ("INITIAL_IMPL", "REPAIR_IMPL")
            and phase in self.active_phases
        )


_DEFAULT = ForesightGSIConfig()
_VP_SUMMARY_WORDS = 32


def pack_vp_summary_foresight_slots(
    summary_words: torch.Tensor,
    target_entropy: torch.Tensor,
    proto_cosine: torch.Tensor,
    *,
    cfg: ForesightGSIConfig = _DEFAULT,
) -> torch.Tensor:
    """Fill only the two reserved FP32 words of an existing collective buffer."""
    if summary_words.shape[-1:] != (_VP_SUMMARY_WORDS,) or summary_words.dtype != torch.float32:
        raise ValueError("expected a 32-word FP32 summary")
    if target_entropy.shape != summary_words.shape[:-1] or proto_cosine.shape != target_entropy.shape:
        raise ValueError("expected one entropy and cosine per summary row")
    summary_words[..., cfg.vp_summary_entropy_slot].copy_(target_entropy)
    summary_words[..., cfg.vp_summary_proto_slot].copy_(proto_cosine)
    return summary_words


def compute_target_topk_entropy_and_proto_score(
    logits: torch.Tensor,
    hidden_last: torch.Tensor | None = None,
    code_prototype: torch.Tensor | None = None,
    *,
    top_k: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local, renormalized top-k entropy in nats and last-layer cosine."""
    if top_k < 1 or not logits.size(-1):
        raise ValueError("top_k and vocabulary size must be positive")
    top = logits.topk(min(top_k, logits.size(-1)), sorted=False).values.float()
    # Empty (masked or padded) shards contribute no evidence.
    probs = top.softmax(-1).nan_to_num(0.0)
    entropy = torch.special.entr(probs).sum(-1)
    if hidden_last is None or code_prototype is None:
        return entropy, torch.zeros_like(entropy)
    cosine = torch.cosine_similarity(hidden_last.float(), code_prototype.float(), dim=-1)
    return entropy, cosine.reshape_as(entropy)


@dataclass(frozen=True)
class TraversalResult:
    path_len: torch.Tensor
    path_nodes: torch.Tensor
    emitted_tokens: torch.Tensor
    terminal_node: torch.Tensor
    bonus_tokens: torch.Tensor
    # Conditional on this particular proposal tree, before drawing uniforms.
    terminal_probs: torch.Tensor
    residual_probs: torch.Tensor

    @property
    def accepted_drafts(self):
        return self.path_len - 1


def _normalize(x):
    total = x.sum(-1, keepdim=True)
    return x / torch.where(total > 0, total, 1.0)


def _tree_indices(tokens, parents, lengths, probs):
    batch, width = tokens.shape
    if not width or parents.shape != tokens.shape or lengths.shape != (batch,):
        raise ValueError("expected matching [B, W] trees and [B] lengths")
    if probs.ndim != 3 or probs.shape[:2] != tokens.shape or not probs.size(-1):
        raise ValueError("probabilities must have shape [B, W, V]")
    node = torch.arange(width, device=tokens.device)
    edge = (node > 0) & (node < lengths[:, None])
    if tokens.device.type == "cpu":
        if ((lengths < 1) | (lengths > width)).any():
            raise ValueError("tree_lengths must include the committed root")
        if (edge & ((parents < 0) | (parents >= node))).any():
            raise ValueError("expected parent before child")
        if (edge & ((tokens < 0) | (tokens >= probs.size(-1)))).any():
            raise ValueError("draft token outside vocabulary")
        invalid = ~probs.isfinite().all(-1) | (probs < 0).any(-1) | (probs.sum(-1) <= 0)
        if (invalid & (node < lengths[:, None])).any():
            raise ValueError("each live target row needs finite, nonnegative mass with positive sum")
    return edge, torch.where(edge, parents.long(), 0), torch.where(edge, tokens.long(), 0)


def _law(tokens, parents, lengths, target, draft, *, bottom_up, replacement, guidance=None):
    """Weng et al. (2025), Alg. 3, integrating out all postorder coins.

    A subtree entered with budget a must return a continuation of law a*p
    or escape to its parent with mass 1-a. For child x drawn from q, recurse
    with min(1, a*p[x]/q[x]). By induction that consumes min(q, a*p) with
    the correct suffix law. On escape the remaining measure is (a*p-q)+
    plus the untouched atom 1-a. Normalize both by their joint mass before
    testing the next sibling. At a leaf simply spend a on the bonus. The root
    has no escape atom, proving the target law after averaging over proposals.

    All sibling budgets can be computed assuming previous siblings failed.
    Then a reverse pass multiplies the *conditional*, realized subtree failure
    probabilities. This is postorder DFS even for breadth-first storage.
    """
    edge, parent, token = _tree_indices(tokens, parents, lengths, target)
    batch, width = tokens.shape
    rows = torch.arange(batch, device=tokens.device)
    if draft.shape != target.shape:
        raise ValueError("target and draft must have matching probability rows")
    p = _normalize(target.double())
    q = _normalize(draft.double())
    if guidance is not None:
        forks, policy = guidance
        guided = edge & forks.gather(1, parent)
        # Remove fork candidates from the bonus law. Their original total
        # mass is conserved; only the conditional choice changes.
        for v in range(1, width):
            u, x = parent[:, v], token[:, v]
            p[rows, u, x] = torch.where(guided[:, v], 0.0, p[rows, u, x])
        child_mass = (1 - p.sum(-1)).clamp(0, 1)
        edge = edge & ~guided
    budget = p.new_ones((batch, width))
    accept = torch.ones_like(budget)
    for v in range(1, width):
        live, u, x = edge[:, v], parent[:, v], token[:, v]
        a = budget[rows, u]
        proposal = q[rows, u]
        qx = proposal[rows, x]
        if tokens.device.type == "cpu":
            invalid = ~proposal.isfinite().all(-1) | (proposal < 0).any(-1) | (qx <= 0)
            if (live & invalid).any():
                raise ValueError("invalid proposal; check sibling replacement policy")
        mass = a[:, None] * p[rows, u]
        rate = (mass[rows, x] / torch.where(live, qx, 1.0)).clamp_max(1)
        accept[:, v] = torch.where(live, rate, 0.0)
        if guidance is not None:
            accept[:, v] = torch.where(guided[:, v], 1.0, accept[:, v])
        left = (mass - proposal).clamp_min_(0)
        if bottom_up:
            budget[:, v] = accept[:, v]
            z = left.sum(-1)
            denom = z + (1 - a)
            budget[rows, u] = torch.where(live, z / torch.where(denom > 0, denom, 1.0), a)
        p[rows, u] = torch.where(live[:, None], _normalize(left), p[rows, u])
        if not replacement:
            proposal[rows, x] = 0
            q[rows, u] = torch.where(live[:, None], _normalize(proposal), q[rows, u])

    if bottom_up:
        fail = 1 - budget
        for v in reversed(range(1, width)):
            fail[rows, parent[:, v]] *= torch.where(edge[:, v], fail[:, v], 1.0)
    else:
        fail = 1 - accept
    # Allocate the probability of visiting each node in sibling order. The
    # top-down comparator tests the child's own coin *before* its descendants.
    visit = torch.zeros_like(budget)
    visit[:, 0] = 1
    for v in range(1, width):
        u = parent[:, v]
        remaining = visit[rows, u]
        visit[:, v] = remaining * (edge[:, v] if bottom_up else accept[:, v])
        if guidance is not None:
            split = remaining * budget[rows, u] * child_mass[rows, u] * policy[rows, u, v]
            visit[:, v] = torch.where(guided[:, v], split, visit[:, v])
        visit[rows, u] = remaining * torch.where(edge[:, v], fail[:, v], 1.0)
    if guidance is not None:
        visit *= torch.where(forks, 1 - child_mass, 1.0)
        p = torch.where(forks[:, :, None], _normalize(p), p)
    return visit * budget, p


def _draw(weights, uniform):
    cdf = weights.cumsum(-1)
    return (cdf > uniform[:, None] * cdf[:, -1:]).int().argmax(-1)


def _sample(tokens, parents, terminal_probs, residual, rng_uniforms, generator):
    batch, width = tokens.shape
    if rng_uniforms is None:
        rng_uniforms = torch.rand((batch, 2), device=tokens.device, dtype=torch.float64, generator=generator)
    if rng_uniforms.shape != (batch, 2):
        raise ValueError("expected [B, 2] uniforms for terminal and bonus")
    if tokens.device.type == "cpu" and not ((rng_uniforms >= 0) & (rng_uniforms < 1)).all():
        raise ValueError("uniforms must be in [0, 1)")
    rows = torch.arange(batch, device=tokens.device)
    terminal = _draw(terminal_probs, rng_uniforms[:, 0])
    bonus = _draw(residual[rows, terminal], rng_uniforms[:, 1])
    path = torch.zeros_like(tokens, dtype=torch.bool)
    path[rows, terminal] = True
    for v in reversed(range(1, width)):
        path[rows, parents[:, v].long().clamp(0, v - 1)] |= path[:, v]
    nodes = torch.arange(width, device=tokens.device)
    indices = torch.where(path, nodes, width).sort(-1).values
    counts = path.sum(-1)
    path_nodes = torch.where(indices < width, indices, 0)
    emitted = tokens.long().gather(1, path_nodes.roll(-1, 1)).masked_fill_(indices == width, -1)
    emitted[rows, counts - 1] = bonus
    return TraversalResult(counts.int(), path_nodes.int(), emitted, terminal, bonus, terminal_probs, residual)


def _fixed_law(tokens, parents, lengths, target):
    """Sample-and-match on a known tree, including deterministic greedy decoding."""
    edge, parent, token = _tree_indices(tokens, parents, lengths, target)
    rows = torch.arange(tokens.size(0), device=tokens.device)
    p = _normalize(target.double())
    reach = p.new_zeros(tokens.shape)
    reach[:, 0] = 1
    for v in range(1, tokens.size(1)):
        u, x = parent[:, v], token[:, v]
        prob = p[rows, u, x]
        reach[:, v] = torch.where(edge[:, v], reach[rows, u] * prob, 0.0)
        p[rows, u, x] = torch.where(edge[:, v], 0.0, prob)
    return reach * p.sum(-1), _normalize(p)


def _verify(
    tokens, parents, lengths, target, draft, bottom_up, rng_uniforms, generator, temperature, replacement
):
    if temperature < 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and nonnegative")
    if temperature == 0:
        greedy = torch.zeros_like(target).scatter_(-1, target.argmax(-1, keepdim=True), 1)
        law = _fixed_law(tokens, parents, lengths, greedy)
        rng_uniforms = target.new_zeros((tokens.size(0), 2))
    else:
        law = _law(tokens, parents, lengths, target, draft, bottom_up=bottom_up, replacement=replacement)
    return _sample(tokens, parents, *law, rng_uniforms, generator)


def bottom_up_traversal_verify(
    tree_tokens,
    tree_parents,
    tree_lengths,
    target_probs,
    draft_probs,
    *,
    rng_uniforms=None,
    generator=None,
    temperature: float = 1.0,
    replacement: bool = False,
) -> TraversalResult:
    """Exact for ordered draws without replacement (or iid with replacement=True)."""
    return _verify(
        tree_tokens,
        tree_parents,
        tree_lengths,
        target_probs,
        draft_probs,
        True,
        rng_uniforms,
        generator,
        temperature,
        replacement,
    )


def top_down_tree_verify(
    tree_tokens,
    tree_parents,
    tree_lengths,
    target_probs,
    draft_probs,
    *,
    rng_uniforms=None,
    generator=None,
    temperature: float = 1.0,
    replacement: bool = False,
) -> TraversalResult:
    """Token-level recursive rejection sampling under the same proposal law."""
    return _verify(
        tree_tokens,
        tree_parents,
        tree_lengths,
        target_probs,
        draft_probs,
        False,
        rng_uniforms,
        generator,
        temperature,
        replacement,
    )


def _rewards(parent, edge, logp, entropy, cosine, cfg):
    score = logp - cfg.lambda_entropy * entropy + cfg.lambda_proto * cosine
    if score.is_cuda or score.dtype != torch.float64:
        score = score.float()
    batch, width = score.shape
    best = torch.full_like(score, -torch.inf)
    if _TRITON_AVAILABLE and score.is_cuda:
        torch.library.wrap_triton(_foresight_gsi_reward_and_traverse_kernel)[(batch,)](
            score.contiguous(),
            parent.contiguous(),
            edge.contiguous(),
            best,
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
        )
    else:
        # Each lane starts at one possible endpoint w, then visits every
        # ancestor c. Include both endpoints, so c == w has length one.
        cur = torch.arange(width, device=score.device).expand(batch, -1)
        total = torch.zeros_like(score)
        for length in range(1, width):
            total += score.gather(1, cur)
            candidate = torch.where(edge & (cur > 0), total / length, -torch.inf)
            best.scatter_reduce_(1, cur, candidate, reduce="amax")
            cur = parent.gather(1, cur)
    return torch.where(edge, best.clamp_(-cfg.max_reward_clip, cfg.max_reward_clip), 0.0)


def _features(tokens, parents, lengths, probs, entropy, cosine):
    edge, parent, token = _tree_indices(tokens, parents, lengths, probs)
    rows = torch.arange(tokens.size(0), device=tokens.device)[:, None]
    logp = probs[rows, parent, token].log()
    if entropy is None:
        top = probs.topk(min(16, probs.size(-1)), sorted=False).values
        if top.dtype != torch.float64:
            top = top.float()
        entropy = torch.special.entr(_normalize(top)).sum(-1)
    if cosine is None:
        cosine = torch.zeros_like(entropy)
    return parent, edge, logp, entropy, cosine


def compute_subtree_foresight_rewards(
    tree_tokens,
    tree_parents,
    tree_lengths,
    target_probs,
    target_entropy=None,
    proto_cosine=None,
    *,
    cfg: ForesightGSIConfig = _DEFAULT,
) -> torch.Tensor:
    """Best inclusive path mean from each candidate, zero at root and padding."""
    features = _features(tree_tokens, tree_parents, tree_lengths, target_probs, target_entropy, proto_cosine)
    return _rewards(*features, cfg)


def _fork_policy(parent, edge, logp, entropy, cosine, cfg):
    reward = _rewards(parent, edge, logp, entropy, cosine, cfg)
    node = torch.arange(parent.size(1), device=parent.device)
    children = edge[:, None, :] & (parent[:, None, :] == node[:, None])
    valid = children & logp[:, None, :].isfinite()
    forks = (children.sum(-1) >= cfg.min_fork_children) & valid.any(-1)
    scores = (logp + cfg.foresight_beta * reward)[:, None, :]
    policy = scores.masked_fill(~valid, -torch.inf).softmax(-1).nan_to_num_(0.0)
    return forks, policy


def foresight_gsi_verify(
    tree_tokens,
    tree_parents,
    tree_lengths,
    target_probs,
    draft_probs,
    *,
    cfg: ForesightGSIConfig = _DEFAULT,
    phase: str = ForesightPhase.OTHER,
    target_entropy=None,
    proto_cosine=None,
    rng_uniforms=None,
    generator=None,
    temperature: float = 1.0,
    replacement: bool = False,
) -> TraversalResult:
    """Guide only explicit post-think phases. Caller tracks the closing think tag.

    Guidance is conditional on the realized candidate set, not a new proposal
    distribution. At a fork preserve non-child mass and split child mass by
    the tilted policy. Resume exact traversal below each selected child.
    """
    if not cfg.enabled(phase) or temperature == 0:
        return bottom_up_traversal_verify(
            tree_tokens,
            tree_parents,
            tree_lengths,
            target_probs,
            draft_probs,
            rng_uniforms=rng_uniforms,
            generator=generator,
            temperature=temperature,
            replacement=replacement,
        )
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    features = _features(tree_tokens, tree_parents, tree_lengths, target_probs, target_entropy, proto_cosine)
    forks, policy = _fork_policy(*features, cfg)
    law = _law(
        tree_tokens,
        tree_parents,
        tree_lengths,
        target_probs,
        draft_probs,
        bottom_up=True,
        replacement=replacement,
        guidance=(forks, policy),
    )
    return _sample(tree_tokens, tree_parents, *law, rng_uniforms, generator)


if _TRITON_AVAILABLE:

    @triton.jit
    def _foresight_gsi_reward_and_traverse_kernel(
        Score,
        Parent,
        Edge,
        Best,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """One endpoint per lane. Reduce all inclusive means at their ancestor."""
        base = tl.program_id(0) * WIDTH
        node = tl.arange(0, BLOCK)
        live = tl.load(Edge + base + node, node < WIDTH, other=0).to(tl.int1)
        total = tl.full((BLOCK,), 0.0, tl.float32)
        for length in range(1, WIDTH):
            total += tl.load(Score + base + node, live, other=0.0)
            tl.atomic_max(Best + base + node, total / length, mask=live, sem="relaxed")
            node = tl.load(Parent + base + node, live, other=0).to(tl.int32)
            live = live & (node > 0)


def guide_vp_samples(tree, sampled, summary, edge_log_probs, uniforms, enabled, cfg):
    """Resample only stock winners in a fork, keeping all outside mass intact.

    Edge log probabilities are replicated, not shard-local. The two new local
    statistics are averaged over ranks. No vocabulary gather is needed.
    """
    batch, width = tree.tokens.shape
    if edge_log_probs.shape != (batch, width):
        raise ValueError("expected one log probability per incoming edge")
    stats = summary.view(batch, width, -1, _VP_SUMMARY_WORDS)
    entropy = stats[..., cfg.vp_summary_entropy_slot].mean(-1)
    cosine = stats[..., cfg.vp_summary_proto_slot].mean(-1)
    node = torch.arange(width, device=sampled.device)
    edge = (node > 0) & (node < tree.lengths[:, None])
    parent = torch.where(edge, tree.parents.long(), 0)
    forks, policy = _fork_policy(parent, edge, edge_log_probs, entropy, cosine, cfg)
    hit = edge & (sampled.gather(1, parent) == tree.tokens)
    matched = torch.zeros_like(parent).scatter_add_(1, parent, hit.long()) > 0
    choice = _draw(policy.reshape(-1, width), uniforms.reshape(-1)).view(batch, width)
    return torch.where(enabled[:, None] & forks & matched, tree.tokens.gather(1, choice), sampled)


def traversal_vp_samples(tree, sampled, target_probs, draft_probs, uniforms, enabled, cfg, phase, summary):
    """Project a stochastic traversal onto the stock walk's per-node samples.

    Only use with actual ordered stochastic proposals and replicated probability
    rows. The existing walk still handles limits, EOS, carry and raw logprobs.
    """
    fields = {}
    if cfg is not None and cfg.enabled(phase):
        stats = summary.view(*tree.tokens.shape, -1, _VP_SUMMARY_WORDS)
        fields = {
            "cfg": cfg,
            "phase": phase,
            "target_entropy": stats[..., cfg.vp_summary_entropy_slot].mean(-1),
            "proto_cosine": stats[..., cfg.vp_summary_proto_slot].mean(-1),
        }
    result = foresight_gsi_verify(
        tree.tokens, tree.parents, tree.lengths, target_probs, draft_probs, rng_uniforms=uniforms, **fields
    )
    width = sampled.size(1)
    live = torch.arange(width, device=sampled.device) < result.path_len[:, None]
    # Route padding to a scratch column, never overwrite the committed root.
    index = torch.where(live, result.path_nodes.long(), width)
    updated = torch.nn.functional.pad(sampled, (0, 1)).scatter_(1, index, result.emitted_tokens)
    return torch.where(enabled[:, None], updated[:, :width], sampled)
