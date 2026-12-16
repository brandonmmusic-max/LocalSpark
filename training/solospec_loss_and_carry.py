"""SoloSpec expected acceptance length (EL) and position-decayed cross-entropy (CE) losses, plus soft top-k verifier carry blending for DeepSeek-V4.1-Flash-1214.

The module implements the active-set SoloSpec objective over reachable draft decisions up to and including the
first rejection or EOS, within the remaining generation budget. Position zero is the already-pending token; if it
is EOS or no draft position is reachable, the block contributes zero draft loss.

Formulas (draft distribution q_k, aligned verifier distribution p_k, active draft positions k = 1..n):

    a_k  = sum_v min(q_k(v), p_k(v)) = 1 - TV(q_k, p_k)
    E[L] = sum_j prod_{k <= j} a_k
    L_EL = mean over blocks with active positions of (1 - E[L] / n)
    L_CE = sum_i exp(-ce_position_decay * j_i) * CE_i / sum_i exp(-ce_position_decay * j_i)

The soft carry shifts the verifier's top-k distributions for uncommitted positions into the next block:
position 0 is one-hot on the bonus token, carried positions use top-k renormalized verifier distributions with
the mask/noise token stripped, and unmatched tail positions are one-hot on DSPARK_NOISE_TOKEN_ID.

All operations are pure PyTorch and run on CPU and CUDA without external side effects.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "DSPARK_NOISE_TOKEN_ID",
    "DEFAULT_EL_WEIGHT",
    "DEFAULT_CE_WEIGHT",
    "DEFAULT_CE_POSITION_DECAY",
    "DEFAULT_CARRY_TOPK",
    "el_loss",
    "ce_loss",
    "accept_greedy",
    "block_boundaries",
    "align_verifier_targets",
    "SoloSpecLossOutput",
    "SoloSpecLoss",
    "build_carry_distributions",
    "blend_carry_embeddings",
    "PredictionCarryBlender",
]

# DeepSeek-V4.1-Flash-1214 mask/noise token id (vocab_size = 129280, hidden_size = 5120).
DSPARK_NOISE_TOKEN_ID = 128799
DEFAULT_EL_WEIGHT = 2.7
DEFAULT_CE_WEIGHT = 0.3
DEFAULT_CE_POSITION_DECAY = 0.043
DEFAULT_CARRY_TOPK = 8

_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _validate_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, got bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result}")
    return result


def _validate_positive_float(value: object, name: str) -> float:
    result = _validate_finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0, got {result}")
    return result


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from exc
    return int(result)


def _validate_positive_int(value: object, name: str) -> int:
    result = _validate_int(value, name)
    if result < 1:
        raise ValueError(f"{name} must be >= 1, got {result}")
    return result


def _validate_non_negative_int(value: object, name: str) -> int:
    result = _validate_int(value, name)
    if result < 0:
        raise ValueError(f"{name} must be >= 0, got {result}")
    return result


def _validate_3d_logits(tensor: Tensor, name: str) -> tuple[int, int, int]:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have shape [B, L, V], got {tuple(tensor.shape)}")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype, got {tensor.dtype}")
    batch, length, vocab = tensor.shape
    if vocab < 1:
        raise ValueError(f"{name} vocab dimension must be >= 1, got {vocab}")
    return batch, length, vocab


def _validate_logit_pair(draft_logits: Tensor, verify_logits: Tensor) -> tuple[int, int, int]:
    b, l, v = _validate_3d_logits(draft_logits, "draft_logits")
    vb, vl, vv = _validate_3d_logits(verify_logits, "verify_logits")
    if (b, l, v) != (vb, vl, vv):
        raise ValueError(
            "draft_logits and verify_logits must have identical shape [B, L, V], got "
            f"{tuple(draft_logits.shape)} and {tuple(verify_logits.shape)}"
        )
    if draft_logits.device != verify_logits.device:
        raise ValueError(
            f"draft_logits and verify_logits must be on the same device, got "
            f"{draft_logits.device} and {verify_logits.device}"
        )
    return b, l, v


def _validate_integer_tensor(
    tensor: Tensor,
    name: str,
    *,
    ndim: int,
    shape: tuple[int, ...] | None = None,
    device: torch.device | None = None,
) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {tuple(tensor.shape)}")
    if tensor.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on device {device}, got {tensor.device}")


def _validate_active(active: Tensor, shape: tuple[int, int], device: torch.device) -> None:
    if not isinstance(active, Tensor):
        raise TypeError(f"active must be a torch.Tensor, got {type(active).__name__}")
    if active.ndim != 2:
        raise ValueError(f"active must have shape [B, L], got {tuple(active.shape)}")
    if active.dtype != torch.bool:
        raise TypeError(f"active must have dtype torch.bool, got {active.dtype}")
    if tuple(active.shape) != shape:
        raise ValueError(f"active must have shape {shape}, got {tuple(active.shape)}")
    if active.device != device:
        raise ValueError(f"active must be on device {device}, got {active.device}")


def _shift_right(tensor: Tensor) -> Tensor:
    """Shift a block-indexed tensor right by one position, duplicating row zero."""
    return torch.cat([tensor[:, :1], tensor[:, :-1]], dim=1)


def _differentiable_zero(logits: Tensor, active: Tensor) -> Tensor:
    """Return a differentiable fp32 zero scalar on the logits device for empty active sets."""
    return logits[active].sum(dtype=torch.float32) * 0.0


def _el_loss_and_expected(
    draft_logits: Tensor,
    teacher_logits: Tensor,
    active: Tensor,
    temperature: float,
) -> tuple[Tensor, float]:
    rows = active.nonzero(as_tuple=True)
    if rows[0].numel() == 0:
        return _differentiable_zero(draft_logits, active), 0.0

    draft_rows = draft_logits[rows].float()
    verify_rows = teacher_logits[rows].float().detach()
    if temperature != 1.0:
        draft_rows = draft_rows / temperature
        verify_rows = verify_rows / temperature

    log_q = F.log_softmax(draft_rows, dim=-1)
    log_p = F.log_softmax(verify_rows, dim=-1)
    accept = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)

    a = torch.ones(active.shape, dtype=accept.dtype, device=accept.device).index_put(rows, accept)
    expected_len = (torch.cumprod(a, dim=1) * active).sum(1)
    n = active.sum(1)
    has_rows = n > 0

    loss = (1.0 - expected_len[has_rows] / n[has_rows]).sum() / has_rows.sum().clamp_min(1)
    expected_mean = (expected_len[has_rows].sum() / has_rows.sum().clamp_min(1)).detach()
    return loss, float(expected_mean.item())


def el_loss(
    draft_logits: Tensor,
    verify_logits: Tensor,
    active: Tensor,
    temperature: float = 1.0,
) -> Tensor:
    """Expected acceptance length loss over active draft positions.

    Args:
        draft_logits: Draft logits of shape [B, L, V]. Gradients flow only through this tensor.
        verify_logits: Verifier logits aligned to block positions, shape [B, L, V]. Row j must be the
            verifier distribution for block position j (aligned when called from a training step).
            The tensor is detached internally.
        active: Boolean mask of shape [B, L] marking reachable draft decisions; each block has one
            contiguous active run starting at position 1 when non-empty.
        temperature: Softmax temperature applied to both distributions; 1.0 matches temperature-1 parity.

    Returns:
        Scalar fp32 loss. Blocks with zero active positions are excluded from the mean. An active set
        with no True entries returns a differentiable fp32 zero scalar.
    """
    b, l, _ = _validate_logit_pair(draft_logits, verify_logits)
    _validate_active(active, (b, l), draft_logits.device)
    temp = _validate_positive_float(temperature, "temperature")
    loss, _ = _el_loss_and_expected(draft_logits, verify_logits, active, temp)
    return loss


def ce_loss(
    draft_logits: Tensor,
    targets: Tensor,
    active: Tensor,
    position_decay: float = DEFAULT_CE_POSITION_DECAY,
) -> Tensor:
    """Position-decayed cross-entropy of the draft against aligned target token ids.

    Args:
        draft_logits: Draft logits of shape [B, L, V].
        targets: Token ids of shape [B, L], aligned with block positions and the active mask.
        active: Boolean mask of shape [B, L] selecting supervised draft positions.
        position_decay: Positive decay coefficient; position j is weighted by exp(-position_decay * j).

    Returns:
        Scalar fp32 weighted-mean cross-entropy. An active set with no True entries returns a
        differentiable fp32 zero scalar.
    """
    b, l, _ = _validate_3d_logits(draft_logits, "draft_logits")
    _validate_integer_tensor(targets, "targets", ndim=2, shape=(b, l), device=draft_logits.device)
    _validate_active(active, (b, l), draft_logits.device)
    decay = _validate_finite_float(position_decay, "position_decay")

    rows = active.nonzero(as_tuple=True)
    if rows[0].numel() == 0:
        return _differentiable_zero(draft_logits, active)

    weights = torch.exp(-decay * rows[1].float())
    ce = F.cross_entropy(draft_logits[rows].float(), targets[rows].to(torch.long), reduction="none")
    return (ce * weights).sum() / weights.sum().clamp_min(1e-9)


def accept_greedy(
    proposal: Tensor,
    verify_logits: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Greedy verifier acceptance for a proposed block.

    Row j of verify_logits is the verifier distribution for block position j + 1. Proposed token j is
    accepted when it equals the verifier's greedy token at row j - 1 and every earlier proposal was
    accepted. The bonus token is the verifier greedy token immediately following the accepted prefix.

    Args:
        proposal: Proposed token ids of shape [B, L], with the pending token at position 0.
        verify_logits: Verifier logits of shape [B, L, V].

    Returns:
        Tuple (greedy, n_accept, bonus):
            greedy: [B, L] int64 greedy verifier token ids per verifier row.
            n_accept: [B] int64 number of accepted draft tokens, in [0, L - 1].
            bonus: [B] int64 verifier token following the accepted prefix.
    """
    b, l, _ = _validate_3d_logits(verify_logits, "verify_logits")
    if l < 1:
        raise ValueError(f"verify_logits block length L must be >= 1, got {l}")
    _validate_integer_tensor(proposal, "proposal", ndim=2, shape=(b, l), device=verify_logits.device)

    proposal_long = proposal.to(torch.long)
    greedy = verify_logits.argmax(dim=-1)
    n_accept = (proposal_long[:, 1:] == greedy[:, :-1]).int().cumprod(dim=1).sum(dim=1).long()
    bonus = greedy.gather(1, n_accept.unsqueeze(1)).squeeze(1)
    return greedy, n_accept, bonus


def block_boundaries(
    proposal: Tensor,
    n_accept: Tensor,
    bonus: Tensor,
    remaining: Tensor,
    eos_id: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute committed rows, supervised draft positions, and completion flags for one block.

    Position 0 is the pending token. A draft decision that predicts EOS is supervised when within budget,
    while EOS itself is never a content token. A bonus after a rejection is pending for the next block
    unless it is EOS and is supervised only when that draft position was reachable.

    Args:
        proposal: Proposed token ids of shape [B, L].
        n_accept: Accepted draft count per block, shape [B].
        bonus: Bonus token per block, shape [B].
        remaining: Remaining token budget per block, shape [B]; expected to be clamped to >= 0.
        eos_id: End-of-sequence token id.

    Returns:
        Tuple (kept, active, finished):
            kept: [B] int64 number of verify-pass rows committed for each block.
            active: [B, L] bool supervised draft positions.
            finished: [B] bool blocks that terminate generation.
    """
    _validate_integer_tensor(proposal, "proposal", ndim=2)
    b, l = proposal.shape
    if l < 1:
        raise ValueError(f"proposal block length L must be >= 1, got {l}")
    device = proposal.device
    _validate_integer_tensor(n_accept, "n_accept", ndim=1, shape=(b,), device=device)
    _validate_integer_tensor(bonus, "bonus", ndim=1, shape=(b,), device=device)
    _validate_integer_tensor(remaining, "remaining", ndim=1, shape=(b,), device=device)
    eos = _validate_int(eos_id, "eos_id")

    width = proposal.shape[1]
    positions = torch.arange(width, device=device, dtype=torch.long)
    proposal_long = proposal.to(torch.long)
    first_eos = torch.where(proposal_long == eos, positions, width).amin(dim=1)

    n_accept_long = n_accept.to(torch.long)
    remaining_long = remaining.to(torch.long)
    bonus_long = bonus.to(torch.long)
    verified = 1 + n_accept_long

    kept = torch.minimum(torch.minimum(verified, first_eos), remaining_long)
    active = (
        (positions > 0)
        & (positions <= kept[:, None])
        & (positions < remaining_long[:, None])
    )
    finished = (kept < verified) | (kept == remaining_long) | (bonus_long == eos)
    return kept, active, finished


def align_verifier_targets(
    verify_logits: Tensor,
    greedy: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Align verifier logits and greedy tokens to draft block positions.

    Shifts both tensors right by one position using ``cat([x[:, :1], x[:, :-1]], dim=1)`` so index j of
    the result corresponds to verifier row j - 1 predicting block position j. Row zero duplicates row zero.

    Args:
        verify_logits: Raw verifier logits of shape [B, L, V].
        greedy: Optional raw verifier greedy token ids of shape [B, L]. When omitted, derived by argmax.

    Returns:
        Tuple (teacher_logits, targets) with shapes [B, L, V] and [B, L].
    """
    b, l, _ = _validate_3d_logits(verify_logits, "verify_logits")
    if greedy is None:
        greedy = verify_logits.argmax(dim=-1)
    else:
        _validate_integer_tensor(greedy, "greedy", ndim=2, shape=(b, l), device=verify_logits.device)

    teacher_logits = _shift_right(verify_logits)
    targets = _shift_right(greedy)
    return teacher_logits, targets


@torch.no_grad()
def build_carry_distributions(
    verify_logits: Tensor,
    n_committed: Tensor,
    bonus: Tensor,
    topk: int = DEFAULT_CARRY_TOPK,
    mask_id: int = DSPARK_NOISE_TOKEN_ID,
    temperature: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Build the soft top-k verifier carry distributions for the next block.

    When c tokens of a block are committed, current block positions c + 1 .. L - 1 become positions
    1 .. L - 1 - c of the next block, each carrying the verifier's top-k distribution for that position
    with the mask token removed and renormalized. Position 0 is one-hot on the bonus token; positions
    past the current block are one-hot on the mask token.

    When ``topk == 1`` and the sole top-1 token is the mask token, the row falls back to the next-best
    non-mask token with probability 1.0 (or keeps the mask token with probability 1.0 for a one-entry
    vocabulary) so carried probabilities never collapse to zero. For ``topk >= 2`` or a top-1 token
    other than the mask token, behavior matches the reference carry exactly.

    Args:
        verify_logits: Verifier logits of shape [B, L, V].
        n_committed: Committed row count c per slot, shape [B], in [0, L].
        bonus: Bonus token id per slot, shape [B].
        topk: Number of verifier support entries retained per position.
        mask_id: Mask/noise token id stripped from support and used for unfilled tail positions.
        temperature: Softmax temperature over verifier logits.

    Returns:
        Tuple (ids, probs):
            ids: [B, L, topk] int64 token ids.
            probs: [B, L, topk] fp32 probabilities.
    """
    b, l, v = _validate_3d_logits(verify_logits, "verify_logits")
    if l < 1:
        raise ValueError(f"verify_logits block length L must be >= 1, got {l}")
    topk_i = _validate_positive_int(topk, "topk")
    if topk_i > v:
        raise ValueError(f"topk must be <= vocab size {v}, got {topk_i}")
    mask_i = _validate_non_negative_int(mask_id, "mask_id")
    temp = _validate_positive_float(temperature, "temperature")
    _validate_integer_tensor(n_committed, "n_committed", ndim=1, shape=(b,), device=verify_logits.device)
    _validate_integer_tensor(bonus, "bonus", ndim=1, shape=(b,), device=verify_logits.device)

    if temp != 1.0:
        probs = torch.softmax(verify_logits.float() / temp, dim=-1)
    else:
        probs = torch.softmax(verify_logits.float(), dim=-1)
    top_probs, top_ids = probs.topk(topk_i, dim=-1)
    top_probs = top_probs * (top_ids != mask_i)
    top_probs = top_probs / top_probs.sum(-1, keepdim=True).clamp_min(1e-9)

    if topk_i == 1:
        is_mask_top1 = top_ids[..., 0] == mask_i
        if bool(is_mask_top1.any()):
            if v > 1:
                probs_without_mask = probs.clone()
                probs_without_mask[..., mask_i] = -1.0
                fallback_ids = probs_without_mask.argmax(dim=-1, keepdim=True)
                top_ids = torch.where(is_mask_top1.unsqueeze(-1), fallback_ids, top_ids)
                top_probs = torch.where(is_mask_top1.unsqueeze(-1), torch.ones_like(top_probs), top_probs)
            else:
                top_probs = torch.where(is_mask_top1.unsqueeze(-1), torch.ones_like(top_probs), top_probs)

    block_len = l
    m = torch.arange(block_len, device=verify_logits.device)
    n_long = n_committed.to(torch.long)
    row = n_long.unsqueeze(1) + m - 1
    carried = (m >= 1) & (row <= block_len - 2)
    row = row.clamp(0, block_len - 1).unsqueeze(-1).expand(-1, -1, topk_i)

    ids = torch.where(carried.unsqueeze(-1), top_ids.gather(1, row), mask_i)
    p = torch.where(carried.unsqueeze(-1), top_probs.gather(1, row), 0.0)
    p[..., 0] = torch.where(carried, p[..., 0], 1.0)
    ids[:, 0] = bonus.to(torch.long).unsqueeze(1)
    p[:, 0] = 0.0
    p[:, 0, 0] = 1.0
    return ids, p


def blend_carry_embeddings(
    embed_weight: Tensor,
    input_ids: Tensor,
    input_probs: Tensor,
    *,
    accumulate_fp32: bool = False,
) -> Tensor:
    """Blend token embeddings by per-position probability distributions.

    Computes ``sum_v probs[v] * embed_weight[ids[v]]`` over the support dimension K for each [B, L]
    position. With ``accumulate_fp32=False`` the multiplication and reduction use ``embed_weight.dtype``,
    matching the draft-pass soft input formula. With ``accumulate_fp32=True`` the multiply-reduce
    accumulates in fp32 and casts the result back to ``embed_weight.dtype``.

    Args:
        embed_weight: Token embedding matrix of shape [V, H].
        input_ids: Support token ids of shape [B, L, K], with values in [0, V).
        input_probs: Support probabilities of shape [B, L, K].
        accumulate_fp32: Whether to perform the weighted reduction in fp32.

    Returns:
        Blended embeddings of shape [B, L, H] in ``embed_weight.dtype``.
    """
    if not isinstance(embed_weight, Tensor):
        raise TypeError(f"embed_weight must be a torch.Tensor, got {type(embed_weight).__name__}")
    if embed_weight.ndim != 2:
        raise ValueError(f"embed_weight must have shape [V, H], got {tuple(embed_weight.shape)}")
    if not embed_weight.is_floating_point():
        raise TypeError(f"embed_weight must have a floating dtype, got {embed_weight.dtype}")
    vocab = embed_weight.shape[0]
    if vocab < 1:
        raise ValueError(f"embed_weight vocab dimension must be >= 1, got {vocab}")

    _validate_integer_tensor(input_ids, "input_ids", ndim=3, device=embed_weight.device)
    if not isinstance(input_probs, Tensor):
        raise TypeError(f"input_probs must be a torch.Tensor, got {type(input_probs).__name__}")
    if input_probs.ndim != 3:
        raise ValueError(f"input_probs must have shape [B, L, K], got {tuple(input_probs.shape)}")
    if not input_probs.is_floating_point():
        raise TypeError(f"input_probs must have a floating dtype, got {input_probs.dtype}")
    if input_probs.shape != input_ids.shape:
        raise ValueError(
            f"input_probs and input_ids must have identical shape [B, L, K], got "
            f"{tuple(input_probs.shape)} and {tuple(input_ids.shape)}"
        )
    if input_probs.device != embed_weight.device:
        raise ValueError(
            f"input_probs must be on device {embed_weight.device}, got {input_probs.device}"
        )

    ids = input_ids if input_ids.dtype == torch.long else input_ids.to(torch.long)
    embeddings = F.embedding(ids, embed_weight)

    if bool(accumulate_fp32):
        blended = (
            embeddings.to(torch.float32) * input_probs.to(torch.float32).unsqueeze(-1)
        ).sum(dim=-2)
        return blended.to(embed_weight.dtype)

    weights = input_probs.unsqueeze(-1).to(embed_weight.dtype)
    return (embeddings * weights).sum(dim=-2)


@dataclass
class SoloSpecLossOutput:
    """Structured result of :class:`SoloSpecLoss`.

    Attributes:
        total: Differentiable fp32 scalar ``el_weight * el + ce_weight * ce``.
        el: Differentiable fp32 scalar expected acceptance length loss.
        ce: Differentiable fp32 scalar position-decayed cross-entropy loss.
        expected_accept_len: Mean expected accepted draft tokens over blocks with active positions.
        active_tokens: Number of True entries in the active mask.
        active_blocks: Number of blocks with at least one active position.
    """

    total: Tensor
    el: Tensor
    ce: Tensor
    expected_accept_len: float
    active_tokens: int
    active_blocks: int


def _reduced_vocab_loss(
    draft_logits: Tensor,
    teacher_logits: Tensor,
    targets: Tensor,
    active: Tensor,
    out_k: int,
    temperature: float,
    position_decay: float,
) -> tuple[Tensor, Tensor, float]:
    """Approximate EL and CE restricted to a per-row top-k union vocabulary plus the target token."""
    rows = active.nonzero(as_tuple=True)
    if rows[0].numel() == 0:
        zero = _differentiable_zero(draft_logits, active)
        return zero, zero, 0.0

    v = draft_logits.shape[2]
    k = min(out_k, v)
    row_count = rows[0].numel()

    draft_rows = draft_logits[rows]
    verify_rows = teacher_logits[rows].detach()
    target_rows = targets[rows].to(torch.long)

    draft_top = torch.topk(draft_rows.detach().float(), k, dim=-1).indices
    verify_top = torch.topk(verify_rows.float(), k, dim=-1).indices

    valid_target = target_rows != -100
    safe_target = torch.where(valid_target, target_rows, torch.zeros_like(target_rows))

    union_ids = torch.cat([verify_top, draft_top, safe_target.unsqueeze(-1)], dim=-1)
    sorted_ids, _ = torch.sort(union_ids, dim=-1)
    keep = torch.cat(
        [
            torch.ones((row_count, 1), dtype=torch.bool, device=sorted_ids.device),
            sorted_ids[:, 1:] != sorted_ids[:, :-1],
        ],
        dim=1,
    )

    draft_union_raw = torch.gather(draft_rows, 1, sorted_ids).float()
    verify_union = torch.gather(verify_rows, 1, sorted_ids).float()
    draft_union_untempered = draft_union_raw.masked_fill(~keep, float("-inf"))
    if temperature != 1.0:
        draft_union = (draft_union_raw / temperature).masked_fill(~keep, float("-inf"))
        verify_union = (verify_union / temperature).masked_fill(~keep, float("-inf"))
    else:
        draft_union = draft_union_untempered
        verify_union = verify_union.masked_fill(~keep, float("-inf"))

    log_q = F.log_softmax(draft_union, dim=-1)
    log_p = F.log_softmax(verify_union, dim=-1)
    accept = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)

    a = torch.ones(active.shape, dtype=accept.dtype, device=accept.device).index_put(rows, accept)
    expected_len = (torch.cumprod(a, dim=1) * active).sum(1)
    n = active.sum(1)
    has_rows = n > 0
    el = (1.0 - expected_len[has_rows] / n[has_rows]).sum() / has_rows.sum().clamp_min(1)
    expected_mean = (expected_len[has_rows].sum() / has_rows.sum().clamp_min(1)).detach()

    # Cross-entropy is untempered; reuse log_q when temperature == 1.0.
    log_q_ce = log_q if temperature == 1.0 else F.log_softmax(draft_union_untempered, dim=-1)
    target_pos = torch.searchsorted(
        sorted_ids.contiguous(), safe_target.unsqueeze(1), right=False
    ).squeeze(1)
    ce_rows = -log_q_ce.gather(1, target_pos.unsqueeze(1)).squeeze(1)
    ce_rows = torch.where(valid_target, ce_rows, torch.zeros_like(ce_rows))
    weights = torch.exp(-position_decay * rows[1].float())
    ce = (ce_rows * weights).sum() / weights.sum().clamp_min(1e-9)
    return el, ce, float(expected_mean.item())


class SoloSpecLoss(nn.Module):
    """Active-set SoloSpec loss module computing ``el_weight * L_EL + ce_weight * L_CE``.

    With ``align_targets=True``, the verifier logits are shifted right by one position internally so the
    caller supplies raw verifier logits. With ``align_targets=False``, the caller supplies verifier logits
    already aligned to draft block positions (the output of :func:`align_verifier_targets`). Explicit
    ``targets`` are always indexed by block position (aligned with ``active`` and ``draft_logits``); when
    omitted, targets are obtained by argmax of the aligned verifier logits.

    When ``out_k`` is set and smaller than the vocabulary size, EL and CE are evaluated on the per-row
    union of the top-``out_k`` draft tokens, top-``out_k`` verifier tokens, and the target token. Leaving
    ``out_k`` as None (or setting it >= V) evaluates the full vocabulary exactly.
    """

    def __init__(
        self,
        el_weight: float = DEFAULT_EL_WEIGHT,
        ce_weight: float = DEFAULT_CE_WEIGHT,
        ce_position_decay: float = DEFAULT_CE_POSITION_DECAY,
        temperature: float = 1.0,
        align_targets: bool = True,
        out_k: int | None = None,
    ) -> None:
        super().__init__()
        self.el_weight = _validate_finite_float(el_weight, "el_weight")
        self.ce_weight = _validate_finite_float(ce_weight, "ce_weight")
        self.ce_position_decay = _validate_finite_float(ce_position_decay, "ce_position_decay")
        self.temperature = _validate_positive_float(temperature, "temperature")
        self.align_targets = bool(align_targets)
        self.out_k = None if out_k is None else _validate_positive_int(out_k, "out_k")

    def forward(
        self,
        draft_logits: Tensor,
        verify_logits: Tensor,
        active: Tensor,
        targets: Tensor | None = None,
    ) -> SoloSpecLossOutput:
        b, l, v = _validate_logit_pair(draft_logits, verify_logits)
        _validate_active(active, (b, l), draft_logits.device)
        if targets is not None:
            _validate_integer_tensor(
                targets, "targets", ndim=2, shape=(b, l), device=draft_logits.device
            )

        teacher_logits = _shift_right(verify_logits) if self.align_targets else verify_logits
        if targets is None:
            targets = teacher_logits.argmax(dim=-1)

        if self.out_k is not None and self.out_k < v:
            el, ce, expected_accept_len = _reduced_vocab_loss(
                draft_logits,
                teacher_logits,
                targets,
                active,
                self.out_k,
                self.temperature,
                self.ce_position_decay,
            )
        else:
            el, expected_accept_len = _el_loss_and_expected(
                draft_logits, teacher_logits, active, self.temperature
            )
            ce = ce_loss(draft_logits, targets, active, self.ce_position_decay)

        total = self.el_weight * el + self.ce_weight * ce
        active_tokens = int(active.sum().item())
        active_blocks = int((active.sum(dim=1) > 0).sum().item())
        return SoloSpecLossOutput(
            total=total,
            el=el,
            ce=ce,
            expected_accept_len=expected_accept_len,
            active_tokens=active_tokens,
            active_blocks=active_blocks,
        )


class PredictionCarryBlender(nn.Module):
    """Soft top-k verifier prediction carry builder and embedding blender.

    ``forward`` blends existing carry ``(input_ids, input_probs)`` distributions into embeddings.
    ``next_block_inputs`` builds carry distributions from verifier logits, and
    ``next_block_embeddings`` combines carry construction with embedding blending in one call.
    """

    def __init__(
        self,
        topk: int = DEFAULT_CARRY_TOPK,
        mask_id: int = DSPARK_NOISE_TOKEN_ID,
        temperature: float = 1.0,
        accumulate_fp32: bool = False,
    ) -> None:
        super().__init__()
        self.topk = _validate_positive_int(topk, "topk")
        self.mask_id = _validate_non_negative_int(mask_id, "mask_id")
        self.temperature = _validate_positive_float(temperature, "temperature")
        self.accumulate_fp32 = bool(accumulate_fp32)

    def forward(
        self,
        embed_weight: Tensor,
        input_ids: Tensor,
        input_probs: Tensor,
        *,
        accumulate_fp32: bool | None = None,
    ) -> Tensor:
        acc = self.accumulate_fp32 if accumulate_fp32 is None else bool(accumulate_fp32)
        return blend_carry_embeddings(
            embed_weight, input_ids, input_probs, accumulate_fp32=acc
        )

    def next_block_inputs(
        self,
        verify_logits: Tensor,
        n_committed: Tensor,
        bonus: Tensor,
        *,
        topk: int | None = None,
        mask_id: int | None = None,
        temperature: float | None = None,
    ) -> tuple[Tensor, Tensor]:
        return build_carry_distributions(
            verify_logits=verify_logits,
            n_committed=n_committed,
            bonus=bonus,
            topk=self.topk if topk is None else topk,
            mask_id=self.mask_id if mask_id is None else mask_id,
            temperature=self.temperature if temperature is None else temperature,
        )

    def next_block_embeddings(
        self,
        verify_logits: Tensor,
        n_committed: Tensor,
        bonus: Tensor,
        embed_weight: Tensor,
        *,
        topk: int | None = None,
        mask_id: int | None = None,
        temperature: float | None = None,
        accumulate_fp32: bool | None = None,
    ) -> Tensor:
        ids, probs = self.next_block_inputs(
            verify_logits,
            n_committed,
            bonus,
            topk=topk,
            mask_id=mask_id,
            temperature=temperature,
        )
        acc = self.accumulate_fp32 if accumulate_fp32 is None else bool(accumulate_fp32)
        return blend_carry_embeddings(embed_weight, ids, probs, accumulate_fp32=acc)


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _ref_el(d: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        rows = mask.nonzero(as_tuple=True)
        log_q = F.log_softmax(d[rows].float(), dim=-1)
        log_p = F.log_softmax(v[rows].float().detach(), dim=-1)
        acc = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)
        a = torch.ones(mask.shape, dtype=acc.dtype, device=acc.device).index_put(rows, acc)
        exp_len = (torch.cumprod(a, dim=1) * mask).sum(1)
        n = mask.sum(1)
        has = n > 0
        return (1.0 - exp_len[has] / n[has]).sum() / has.sum().clamp_min(1)

    def _ref_ce(d: Tensor, t: Tensor, mask: Tensor, decay: float) -> Tensor:
        rows = mask.nonzero(as_tuple=True)
        w = torch.exp(-decay * rows[1].float())
        ce = F.cross_entropy(d[rows].float(), t[rows], reduction="none")
        return (ce * w).sum() / w.sum().clamp_min(1e-9)

    def _ref_carry(vl: Tensor, nc: Tensor, bn: Tensor, k: int, mid: int) -> tuple[Tensor, Tensor]:
        _, block_len, _ = vl.shape
        probs = torch.softmax(vl.float(), dim=-1)
        tp, ti = probs.topk(k, dim=-1)
        tp = tp * (ti != mid)
        tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-9)
        m = torch.arange(block_len, device=vl.device)
        row = nc.unsqueeze(1) + m - 1
        carried = (m >= 1) & (row <= block_len - 2)
        row = row.clamp(0, block_len - 1).unsqueeze(-1).expand(-1, -1, k)
        ids = torch.where(carried.unsqueeze(-1), ti.gather(1, row), mid)
        p = torch.where(carried.unsqueeze(-1), tp.gather(1, row), 0.0)
        p[..., 0] = torch.where(carried, p[..., 0], 1.0)
        ids[:, 0] = bn.unsqueeze(1)
        p[:, 0] = 0.0
        p[:, 0, 0] = 1.0
        return ids, p

    bsz, seq, vocab, hidden = 3, 5, 17, 6
    draft = torch.randn(bsz, seq, vocab, device=device, requires_grad=True)
    verify = torch.randn(bsz, seq, vocab, device=device)
    active = torch.zeros(bsz, seq, dtype=torch.bool, device=device)
    active[0, 1:4] = True
    active[2, 1:3] = True
    targets = torch.randint(0, vocab, (bsz, seq), device=device)

    assert torch.equal(el_loss(draft, verify, active), _ref_el(draft, verify, active))
    assert torch.equal(
        ce_loss(draft, targets, active, DEFAULT_CE_POSITION_DECAY),
        _ref_ce(draft, targets, active, DEFAULT_CE_POSITION_DECAY),
    )

    empty_active = torch.zeros(bsz, seq, dtype=torch.bool, device=device)
    zero_el = el_loss(draft, verify, empty_active)
    zero_ce = ce_loss(draft, targets, empty_active)
    assert zero_el.item() == 0.0 and zero_ce.item() == 0.0
    assert zero_el.requires_grad and zero_ce.requires_grad
    draft.grad = None
    (zero_el + zero_ce).backward()
    assert draft.grad is not None and torch.all(draft.grad == 0)

    proposal = torch.randint(0, vocab, (bsz, seq), device=device)
    greedy, n_accept, bonus = accept_greedy(proposal, verify)
    ref_greedy = verify.argmax(-1)
    ref_accept = (proposal[:, 1:] == ref_greedy[:, :-1]).int().cumprod(1).sum(1).long()
    ref_bonus = ref_greedy.gather(1, ref_accept.unsqueeze(1)).squeeze(1)
    assert torch.equal(greedy, ref_greedy)
    assert torch.equal(n_accept, ref_accept)
    assert torch.equal(bonus, ref_bonus)

    remaining = torch.tensor([10, 0, 2], device=device, dtype=torch.long)
    kept, active_bd, finished = block_boundaries(proposal, n_accept, bonus, remaining, eos_id=1)
    positions = torch.arange(seq, device=device)
    first_eos = torch.where(proposal == 1, positions, seq).amin(dim=1)
    verified = 1 + n_accept
    ref_kept = torch.minimum(torch.minimum(verified, first_eos), remaining)
    ref_active_bd = (
        (positions > 0)
        & (positions <= ref_kept[:, None])
        & (positions < remaining[:, None])
    )
    ref_finished = (ref_kept < verified) | (ref_kept == remaining) | (bonus == 1)
    assert torch.equal(kept, ref_kept)
    assert torch.equal(active_bd, ref_active_bd)
    assert torch.equal(finished, ref_finished)

    teacher, aligned_targets = align_verifier_targets(verify)
    assert torch.equal(teacher, torch.cat([verify[:, :1], verify[:, :-1]], dim=1))
    assert torch.equal(
        aligned_targets, torch.cat([ref_greedy[:, :1], ref_greedy[:, :-1]], dim=1)
    )

    mask_id = 3
    n_committed = torch.tensor([0, 2, seq], device=device, dtype=torch.long)
    carry_bonus = torch.tensor([4, 5, 6], device=device, dtype=torch.long)
    carry_logits = torch.randn(bsz, seq, vocab, device=device)
    carry_logits[..., mask_id] += 3.0
    carry_ids, carry_probs = build_carry_distributions(
        carry_logits, n_committed, carry_bonus, topk=4, mask_id=mask_id
    )
    ref_ids, ref_probs = _ref_carry(carry_logits, n_committed, carry_bonus, 4, mask_id)
    assert torch.equal(carry_ids, ref_ids)
    assert torch.equal(carry_probs, ref_probs)

    ids1, probs1 = build_carry_distributions(
        carry_logits, n_committed, carry_bonus, topk=1, mask_id=mask_id
    )
    assert torch.allclose(probs1.sum(-1), torch.ones_like(probs1.sum(-1)))
    plain_logits = torch.randn(bsz, seq, vocab, device=device)
    plain_logits[..., mask_id] = -100.0
    ids1p, probs1p = build_carry_distributions(
        plain_logits, n_committed, carry_bonus, topk=1, mask_id=mask_id
    )
    ref_ids1, ref_probs1 = _ref_carry(plain_logits, n_committed, carry_bonus, 1, mask_id)
    assert torch.equal(ids1p, ref_ids1) and torch.equal(probs1p, ref_probs1)

    embed = torch.randn(vocab, hidden, device=device, dtype=torch.float32)
    blended = blend_carry_embeddings(embed, carry_ids, carry_probs)
    manual = (F.embedding(carry_ids, embed) * carry_probs.unsqueeze(-1)).sum(-2)
    assert torch.equal(blended, manual)
    blended32 = blend_carry_embeddings(embed, carry_ids, carry_probs, accumulate_fp32=True)
    assert blended32.dtype == embed.dtype and blended32.shape == (bsz, seq, hidden)

    loss_fn = SoloSpecLoss()
    teacher_full, targets_full = align_verifier_targets(verify)
    ref_el_full = _ref_el(draft, teacher_full, active)
    ref_ce_full = _ref_ce(draft, targets_full, active, DEFAULT_CE_POSITION_DECAY)
    ref_total = DEFAULT_EL_WEIGHT * ref_el_full + DEFAULT_CE_WEIGHT * ref_ce_full
    out = loss_fn(draft, verify, active)
    assert torch.equal(out.el, ref_el_full)
    assert torch.equal(out.ce, ref_ce_full)
    assert torch.equal(out.total, ref_total)
    assert out.active_tokens == int(active.sum().item())
    assert out.active_blocks == int((active.sum(1) > 0).sum().item())
    assert out.expected_accept_len > 0.0

    out_aligned = SoloSpecLoss(align_targets=False)(
        draft, teacher_full, active, targets_full
    )
    assert torch.equal(out_aligned.total, out.total)

    verify_req = verify.clone().requires_grad_(True)
    draft.grad = None
    out_req = loss_fn(draft, verify_req, active)
    out_req.total.backward()
    assert draft.grad is not None and torch.isfinite(draft.grad).all()
    assert draft.grad.abs().sum() > 0
    assert verify_req.grad is None

    out_k_full = SoloSpecLoss(out_k=vocab)(draft, verify, active)
    assert torch.equal(out_k_full.total, out.total)
    draft.grad = None
    out_k_small = SoloSpecLoss(out_k=4)(draft, verify, active)
    assert torch.isfinite(out_k_small.total).all()
    out_k_small.total.backward()
    assert draft.grad is not None and torch.isfinite(draft.grad).all()

    out_empty = loss_fn(draft, verify, empty_active)
    assert out_empty.total.item() == 0.0 and out_empty.expected_accept_len == 0.0
    assert out_empty.active_tokens == 0 and out_empty.active_blocks == 0

    blender = PredictionCarryBlender(topk=4, mask_id=mask_id)
    next_emb = blender.next_block_embeddings(
        carry_logits, n_committed, carry_bonus, embed
    )
    assert torch.equal(next_emb, blend_carry_embeddings(embed, carry_ids, carry_probs))
    assert torch.equal(blender(embed, carry_ids, carry_probs), next_emb)

    single_logits = torch.randn(1, 1, vocab, device=device)
    single_active = torch.tensor([[True]], device=device)
    assert torch.isfinite(
        el_loss(single_logits, single_logits, single_active)
    ).item()
    assert torch.isfinite(
        ce_loss(single_logits, torch.tensor([[0]], device=device), single_active)
    ).item()
    single_ids, single_probs = build_carry_distributions(
        single_logits,
        torch.tensor([1], device=device),
        torch.tensor([0], device=device),
        topk=2,
        mask_id=mask_id,
    )
    assert single_ids.shape == (1, 1, 2) and single_probs.shape == (1, 1, 2)

    print("solospec_loss_and_carry self-check passed")
