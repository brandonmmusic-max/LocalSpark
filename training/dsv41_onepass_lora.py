"""DeepSeek-V4.1-Flash-1214 one-pass packed [V, P', D] training utilities.

This module implements the packed one-pass verifier/refiner primitives for
DeepSeek-V4.1-Flash-1214 SoloSpec + DSpark hybrid training:

* Exact ``sqrtsoftplus`` + ``noaux_tc`` top-k routing on ``V`` and ``P'`` rows
  with row-isolated draft routing policies (``standard``, ``verifier_pool``,
  ``verifier_biased``, ``shared_block_pool``, ``truncate``).
* Row-selective MLA LoRA for ``wq_a``, ``wq_b``, ``wkv``, and ``wo_b`` with
  thin QR-SVD rank compression to the deployment rank.
* Engram zero-masking on draft rows so packed residuals pass through the draft
  suffix bit-identically without embedding lookups.
* A compact end-to-end layer harness for verifying 0-ULP bit-identity on the
  exact prefix of the packed tensor.

All row-selective components slice the exact prefix before any projection or
kernel invocation, so changing draft rows, draft routing policies, or LoRA
enablement cannot alter a single bit of the ``V`` and ``P'`` outputs. Triton
CUDA kernels are optional; CPU and CUDA PyTorch fallbacks implement the same
mathematical contract.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on CPU-only environments
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


__all__ = [
    "DSV41OnePassConfig",
    "PackedLayout",
    "route_exact_sqrtsoftplus_noaux_tc",
    "DSV41PVDMixedTopKRouter",
    "RowSelectiveLoRALinear",
    "DSV41MLALoRA",
    "compress_lora_svd",
    "compress_adapter_state_dict_svd",
    "DSV41EngramGate",
    "build_engram_token_mask",
    "apply_engram_draft_zero_mask",
    "DSV41SwiGLUExpert",
    "DSV41OnePassLayerHarness",
    "SOLO_SPEC_ROW_VOTES",
]

# SoloSpec row vote weights for block rows 1, 2, ... (row 0 is the pending row
# and does not vote). The final weight is held for all later rows.
SOLO_SPEC_ROW_VOTES: Tuple[float, ...] = (
    (10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5)
    + (1.0,) * 10
    + (0.5,) * 12
)
_ROW_VOTES = SOLO_SPEC_ROW_VOTES


# ---------------------------------------------------------------------------
# Configuration and packed layout
# ---------------------------------------------------------------------------


@dataclass
class DSV41OnePassConfig:
    """DeepSeek-V4.1-Flash-1214 one-pass SoloSpec/DSpark configuration."""

    hidden_size: int = 5120
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    rms_norm_eps: float = 1e-20

    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 2304
    swiglu_limit: float = 10.0
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    gate_temp: float = 1.0

    hc_mult: int = 4
    engram_layer_ids: Tuple[int, ...] = (1, 14)

    lora_rank: int = 256
    lora_alpha: float = 512.0
    lora_deploy_rank: int = 128
    lora_target_projections: Tuple[str, ...] = ("wq_a", "wq_b", "wkv", "wo_b")

    dspark_noise_token_id: int = 128799

    # Additional metadata mirrored from DeepSeek-V4.1-Flash-1214 config.json.
    attention_bias: bool = False
    vision_enabled: bool = True
    image_token_id: int = 129264
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_max_ngram_size: int = 4
    engram_num_embeddings: Tuple[int, ...] = (384006168, 384016682)
    engram_pad_token_id: int = 2

    @property
    def wq_b_out_features(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def wo_a_in_features(self) -> int:
        return self.wq_b_out_features // self.o_groups

    @property
    def wo_b_in_features(self) -> int:
        return self.o_groups * self.o_lora_rank

    @property
    def engram_hash_cols(self) -> int:
        return (self.engram_max_ngram_size - 1) * self.engram_n_heads


@dataclass
class PackedLayout:
    """Row layout of a packed ``[V, P', D]`` one-pass tensor.

    ``V`` rows are exact verifier rows, ``P'`` rows are exact duplicated
    pending rows, and ``D`` rows are draft/refiner rows.
    """

    verify_rows: int
    pending_rows: int
    draft_rows: int

    def __post_init__(self) -> None:
        for name in ("verify_rows", "pending_rows", "draft_rows"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"PackedLayout.{name} must be a non-negative int, got {value!r}"
                )

    @property
    def exact_rows(self) -> int:
        return self.verify_rows + self.pending_rows

    @property
    def total_rows(self) -> int:
        return self.verify_rows + self.pending_rows + self.draft_rows

    def draft_row_mask(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Boolean ``[total_rows]`` mask that is ``True`` on ``D`` rows only."""
        rows = torch.arange(self.total_rows, device=device)
        return rows >= self.exact_rows

    def exact_row_mask(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Boolean ``[total_rows]`` mask that is ``True`` on ``V`` and ``P'`` rows."""
        rows = torch.arange(self.total_rows, device=device)
        return rows < self.exact_rows


# ---------------------------------------------------------------------------
# Optional Triton kernels
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _dsv41_build_expert_pool_kernel(
        expert_ids,
        pool,
        stride_im: tl.constexpr,
        stride_ik: tl.constexpr,
        SOURCE_ROWS: tl.constexpr,
        TOPK: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_SOURCE: tl.constexpr,
        BLOCK_EXPERTS: tl.constexpr,
    ):
        """Build a single int32 membership vector for the active expert pool."""
        expert_offsets = tl.arange(0, BLOCK_EXPERTS)
        tl.store(pool + expert_offsets, 0, mask=expert_offsets < NUM_EXPERTS)
        tl.debug_barrier()

        source_offsets = tl.arange(0, BLOCK_SOURCE)
        source_mask = source_offsets < SOURCE_ROWS * TOPK
        source_row = source_offsets // TOPK
        source_col = source_offsets - source_row * TOPK
        ids = tl.load(
            expert_ids + source_row * stride_im + source_col * stride_ik,
            mask=source_mask,
            other=-1,
        ).to(tl.int32)
        valid = source_mask & (ids >= 0) & (ids < NUM_EXPERTS)
        tl.atomic_xchg(pool + ids, 1, mask=valid)

    @triton.jit
    def _dsv41_reroute_sqrtsoftplus_pool_kernel(
        scores,
        sel_bias,
        pool,
        out_weights,
        out_ids,
        stride_sm: tl.constexpr,
        stride_sn: tl.constexpr,
        stride_bm: tl.constexpr,
        stride_bn: tl.constexpr,
        stride_wm: tl.constexpr,
        stride_wk: tl.constexpr,
        stride_im: tl.constexpr,
        stride_ik: tl.constexpr,
        TOPK: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        ROUTE_SCALE: tl.constexpr,
        POOL_BIAS: tl.constexpr,
        STRICT_POOL: tl.constexpr,
    ):
        """Select and renormalize top-k experts from sqrtsoftplus scores.

        ``scores`` are unbiased ``sqrt(softplus(logits / gate_temp))`` values.
        ``sel_bias`` is the noaux_tc selection bias (shared with row stride 0
        or per-row with a nonzero row stride). ``pool`` is a 0/1 membership
        vector over experts. With ``STRICT_POOL`` every pool member ranks ahead
        of non-pool experts, so ``|pool| < TOPK`` fills remaining slots from
        the global ranking. Otherwise ``POOL_BIAS`` is added to pool members.
        Output weights always come from unbiased scores, normalized with
        ``1e-20`` and multiplied by ``ROUTE_SCALE``.
        """
        row = tl.program_id(0)
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < NUM_EXPERTS

        s = tl.load(
            scores + row * stride_sm + offs_n * stride_sn,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        b = tl.load(
            sel_bias + row * stride_bm + offs_n * stride_bn,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        in_pool = (
            tl.load(pool + offs_n, mask=mask_n, other=0)
            .to(tl.int32)
            != 0
        )

        if STRICT_POOL:
            sel = s + b
        else:
            pool_bonus = tl.where(in_pool, POOL_BIAS, 0.0)
            sel = s + b + pool_bonus

        sel = tl.where(mask_n, sel, -float("inf"))
        sel = tl.where(sel == sel, sel, -1.0e30)

        offs_k = tl.arange(0, BLOCK_K)
        selected_ids = tl.zeros([BLOCK_K], dtype=tl.int32)
        selected_scores = tl.zeros([BLOCK_K], dtype=tl.float32)
        current = sel
        active_pool = in_pool & mask_n

        for k in tl.static_range(TOPK):
            if STRICT_POOL:
                has_pool = tl.sum(active_pool.to(tl.int32), axis=0) > 0
                cand = tl.where(
                    has_pool,
                    tl.where(active_pool, current, -float("inf")),
                    current,
                )
            else:
                cand = current
            max_value = tl.max(cand, axis=0)
            is_max = cand == max_value
            winner = tl.min(
                tl.where(is_max, offs_n, NUM_EXPERTS + 1), axis=0
            ).to(tl.int32)
            winner_score = tl.sum(
                tl.where(offs_n == winner, s, 0.0), axis=0
            )
            selected_ids = tl.where(offs_k == k, winner, selected_ids)
            selected_scores = tl.where(
                offs_k == k, winner_score, selected_scores
            )
            current = tl.where(
                offs_n == winner, -float("inf"), current
            )
            active_pool = active_pool & (offs_n != winner)

        valid_k = offs_k < TOPK
        if NORM_TOPK:
            denom = (
                tl.sum(tl.where(valid_k, selected_scores, 0.0), axis=0)
                + 1.0e-20
            )
            out_w = (
                tl.where(valid_k, selected_scores / denom, 0.0)
                * ROUTE_SCALE
            )
        else:
            out_w = (
                tl.where(valid_k, selected_scores, 0.0) * ROUTE_SCALE
            )

        tl.store(
            out_weights + row * stride_wm + offs_k * stride_wk,
            out_w,
            mask=valid_k,
        )
        tl.store(
            out_ids + row * stride_im + offs_k * stride_ik,
            selected_ids,
            mask=valid_k,
        )

else:  # pragma: no cover - CPU-only import path
    _dsv41_build_expert_pool_kernel = None
    _dsv41_reroute_sqrtsoftplus_pool_kernel = None


# ---------------------------------------------------------------------------
# Exact DeepSeek-V4.1 router and packed mixed-topk router
# ---------------------------------------------------------------------------


def _flatten_bool_mask(
    mask: torch.Tensor | None,
    num_rows: int,
    device: torch.device | str,
) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    tensor = torch.as_tensor(mask, device=device)
    if tensor.dtype != torch.bool:
        tensor = tensor.to(torch.bool)
    if tensor.numel() != num_rows:
        raise ValueError(
            f"mask must have {num_rows} elements, got {tensor.numel()}"
        )
    return tensor.reshape(-1)


def _selection_bias_for_rows(
    bias: torch.Tensor,
    bias_vl: torch.Tensor | None,
    image_mask_rows: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    bias_f = bias.to(device=device, dtype=torch.float32)
    if image_mask_rows is None or bias_vl is None:
        return bias_f
    bias_vl_f = bias_vl.to(device=device, dtype=torch.float32)
    mask_rows = torch.as_tensor(
        image_mask_rows, device=device, dtype=torch.bool
    )
    if mask_rows.numel() != bias_f.new_empty(0).numel() and mask_rows.ndim == 0:
        mask_rows = mask_rows.reshape(1)
    return torch.where(mask_rows.unsqueeze(-1), bias_vl_f, bias_f)


def route_exact_sqrtsoftplus_noaux_tc(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int = 6,
    gate_temp: float = 1.0,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.5,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact DeepSeek-V4.1 ``sqrtsoftplus`` + ``noaux_tc`` routing.

    Args:
        x: ``[..., dim]`` hidden states.
        weight: ``[n_experts, dim]`` router weights.
        bias: ``[n_experts]`` noaux_tc selection bias.
        top_k: Number of routed experts per row.
        gate_temp: Router temperature divisor.
        norm_topk_prob: Renormalize selected unbiased scores by their sum.
        routed_scaling_factor: Multiplicative scale applied after normalization.
        bias_vl: Optional ``[n_experts]`` bias for image-span tokens.
        image_mask: Optional boolean mask matching ``x.shape[:-1]``.

    Returns:
        ``(weights, indices, scores)`` where ``weights`` is fp32
        ``[..., top_k]``, ``indices`` is int64 ``[..., top_k]``, and ``scores``
        is the unbiased fp32 sqrtsoftplus score tensor ``[..., n_experts]``.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be rank-2, got {tuple(weight.shape)}")
    if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
        raise ValueError(
            f"bias must have shape ({weight.shape[0]},), got {tuple(bias.shape)}"
        )
    if bias_vl is not None and (
        bias_vl.ndim != 1 or bias_vl.shape[0] != weight.shape[0]
    ):
        raise ValueError(
            f"bias_vl must have shape ({weight.shape[0]},), "
            f"got {tuple(bias_vl.shape)}"
        )
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"x last dim must equal {weight.shape[1]}, got {tuple(x.shape)}"
        )
    n_experts = weight.shape[0]
    top_k = int(top_k)
    if top_k < 1 or top_k > n_experts:
        raise ValueError(
            f"top_k must be in [1, {n_experts}], got {top_k}"
        )

    leading_shape = x.shape[:-1]
    dim = x.shape[-1]
    x_2d = x.reshape(-1, dim)
    n_rows = x_2d.shape[0]
    device = x.device

    if n_rows == 0:
        weights = torch.empty(
            (0, top_k), dtype=torch.float32, device=device
        )
        indices = torch.empty(
            (0, top_k), dtype=torch.int64, device=device
        )
        scores = torch.empty(
            (0, n_experts), dtype=torch.float32, device=device
        )
        return (
            weights.reshape(*leading_shape, top_k),
            indices.reshape(*leading_shape, top_k),
            scores.reshape(*leading_shape, n_experts),
        )

    weight_f = weight.to(device=device, dtype=torch.float32)
    logits = F.linear(x_2d.to(torch.float32), weight_f) / gate_temp
    scores = F.softplus(logits).sqrt()

    mask_flat = _flatten_bool_mask(image_mask, n_rows, device)
    sel_bias = _selection_bias_for_rows(
        bias, bias_vl, mask_flat, device
    )

    indices = (scores + sel_bias).topk(top_k, dim=-1).indices
    weights = scores.gather(1, indices)
    if norm_topk_prob and top_k > 1:
        weights = weights / (
            weights.sum(dim=-1, keepdim=True) + 1e-20
        )
    weights = weights * routed_scaling_factor

    return (
        weights.reshape(*leading_shape, top_k),
        indices.reshape(*leading_shape, top_k),
        scores.reshape(*leading_shape, n_experts),
    )


def _solo_spec_row_votes(
    draft_rows: int,
    pending_rows: int,
    device: torch.device,
) -> torch.Tensor:
    """Return SoloSpec vote weights for the ``D`` rows of a packed block.

    The pending prefix occupies block position 0, so the first draft row uses
    ``10.0`` when ``pending_rows`` is 0 or 1. Later draft rows follow the
    ``_ROW_VOTES`` decay and clamp at the final weight.
    """
    if draft_rows <= 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    start = max(int(pending_rows) - 1, 0)
    positions = torch.arange(
        draft_rows, dtype=torch.int64, device=device
    ) + start
    positions = positions.clamp(max=len(_ROW_VOTES) - 1)
    table = torch.tensor(_ROW_VOTES, dtype=torch.float32, device=device)
    return table[positions]


def _pad_route_columns(
    weights: torch.Tensor,
    indices: torch.Tensor,
    target_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if weights.shape != indices.shape:
        raise ValueError(
            f"weights and indices shape mismatch: {tuple(weights.shape)} "
            f"vs {tuple(indices.shape)}"
        )
    if weights.ndim != 2:
        raise ValueError(f"route tensors must be rank-2, got {weights.ndim}")
    current_k = weights.shape[1]
    if current_k == target_k:
        return weights, indices
    if current_k > target_k:
        raise ValueError(
            f"cannot pad route width {current_k} down to {target_k}"
        )
    pad = target_k - current_k
    extra_w = torch.zeros(
        (weights.shape[0], pad),
        dtype=weights.dtype,
        device=weights.device,
    )
    extra_i = torch.full(
        (indices.shape[0], pad),
        -1,
        dtype=indices.dtype,
        device=indices.device,
    )
    return (
        torch.cat([weights, extra_w], dim=1),
        torch.cat([indices, extra_i], dim=1),
    )


class DSV41PVDMixedTopKRouter(nn.Module):
    """DeepSeek-V4.1 router with row-selective packed draft routing.

    ``forward`` computes exact ``V`` and ``P'`` routes on ``x[:exact_rows]``
    alone. Draft rows support:

    * ``standard``: exact ``sqrtsoftplus`` + ``noaux_tc`` routing on ``D``.
    * ``verifier_pool``: rank ``D`` rows strictly inside the ``V``-active
      expert pool, filling from global selection scores if the pool is smaller
      than ``draft_topk``.
    * ``verifier_biased``: add ``pool_bias`` to the selection score of
      ``V``-active experts, then select top-k.
    * ``shared_block_pool``: vote across ``D`` rows using SoloSpec row weights
      and pool bias, selecting one shared expert set for all draft rows while
      each row weights it from its own unbiased scores.
    * ``truncate``: select top-``top_k`` on ``D`` and conditionally keep the
      leading ``draft_topk`` routes when their unscaled retained mass meets
      ``min_retained_mass``.

    Every mode derives output weights from unbiased sqrtsoftplus scores,
    normalizes with ``1e-20``, and applies ``routed_scaling_factor`` (1.5).
    """

    def __init__(
        self,
        hidden_size: int,
        n_routed_experts: int,
        *,
        top_k: int = 6,
        gate_temp: float = 1.0,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.5,
        scoring_func: str = "sqrtsoftplus",
        topk_method: str = "noaux_tc",
        vision_enabled: bool = True,
        dtype: torch.dtype | None = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if scoring_func != "sqrtsoftplus":
            raise ValueError(
                f"DSV41PVDMixedTopKRouter requires sqrtsoftplus, "
                f"got {scoring_func!r}"
            )
        if topk_method != "noaux_tc":
            raise ValueError(
                f"DSV41PVDMixedTopKRouter requires noaux_tc, "
                f"got {topk_method!r}"
            )
        if hidden_size <= 0 or n_routed_experts <= 0:
            raise ValueError("hidden_size and n_routed_experts must be positive")
        top_k = int(top_k)
        if top_k < 1 or top_k > n_routed_experts:
            raise ValueError(
                f"top_k must be in [1, {n_routed_experts}], got {top_k}"
            )

        self.hidden_size = int(hidden_size)
        self.n_routed_experts = int(n_routed_experts)
        self.top_k = top_k
        self.gate_temp = float(gate_temp)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.scoring_func = scoring_func
        self.topk_method = topk_method

        param_dtype = dtype if dtype is not None else torch.float32
        self.weight = nn.Parameter(
            torch.empty(
                self.n_routed_experts,
                self.hidden_size,
                dtype=param_dtype,
                device=device,
            )
        )
        self.bias = nn.Parameter(
            torch.zeros(
                self.n_routed_experts,
                dtype=torch.float32,
                device=device,
            )
        )
        if vision_enabled:
            self.bias_vl = nn.Parameter(
                torch.zeros(
                    self.n_routed_experts,
                    dtype=torch.float32,
                    device=device,
                )
            )
        else:
            self.register_parameter("bias_vl", None)

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    @classmethod
    def from_config(
        cls,
        cfg: DSV41OnePassConfig,
        *,
        vision_enabled: bool | None = None,
        **kwargs: Any,
    ) -> "DSV41PVDMixedTopKRouter":
        if vision_enabled is None:
            vision_enabled = cfg.vision_enabled
        return cls(
            hidden_size=cfg.hidden_size,
            n_routed_experts=cfg.n_routed_experts,
            top_k=cfg.num_experts_per_tok,
            gate_temp=cfg.gate_temp,
            norm_topk_prob=cfg.norm_topk_prob,
            routed_scaling_factor=cfg.routed_scaling_factor,
            scoring_func=cfg.scoring_func,
            topk_method=cfg.topk_method,
            vision_enabled=vision_enabled,
            **kwargs,
        )

    def _norm_and_scale(
        self, selected_scores: torch.Tensor, k: int
    ) -> torch.Tensor:
        if self.norm_topk_prob and k > 1:
            selected_scores = selected_scores / (
                selected_scores.sum(dim=-1, keepdim=True) + 1e-20
            )
        return selected_scores * self.routed_scaling_factor

    def _build_pool_mask(
        self,
        idx_exact: torch.Tensor,
        source_rows: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = torch.zeros(
            self.n_routed_experts, dtype=torch.bool, device=device
        )
        if source_rows <= 0 or idx_exact.numel() == 0:
            return mask
        ids = idx_exact[:source_rows].reshape(-1).to(torch.long)
        valid = ids[
            (ids >= 0) & (ids < self.n_routed_experts)
        ]
        if valid.numel() > 0:
            mask[valid] = True
        return mask

    def _triton_pool_and_reroute(
        self,
        idx_exact: torch.Tensor,
        source_rows: int,
        scores_d: torch.Tensor,
        sel_bias_d: torch.Tensor,
        draft_topk: int,
        pool_bias: float,
        strict_pool: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not _TRITON_AVAILABLE or triton is None:
            raise RuntimeError("Triton is not available")
        d_rows, n_experts = scores_d.shape
        device = scores_d.device

        pool_i32 = torch.empty(
            (n_experts,), dtype=torch.int32, device=device
        )
        if source_rows > 0:
            src_ids = idx_exact[:source_rows].contiguous()
            block_source = triton.next_power_of_2(
                source_rows * self.top_k
            )
            block_experts = triton.next_power_of_2(n_experts)
            if block_source > 131072 or block_experts > 8192:
                raise RuntimeError("expert pool block size too large")
            _dsv41_build_expert_pool_kernel[(1,)](
                src_ids,
                pool_i32,
                src_ids.stride(0),
                src_ids.stride(1),
                SOURCE_ROWS=source_rows,
                TOPK=self.top_k,
                NUM_EXPERTS=n_experts,
                BLOCK_SOURCE=block_source,
                BLOCK_EXPERTS=block_experts,
                num_warps=8,
                num_stages=1,
            )
        else:
            pool_i32.zero_()

        scores_c = scores_d.contiguous()
        if sel_bias_d.ndim == 1:
            bias_c = sel_bias_d.contiguous()
            bias_stride_m = 0
            bias_stride_n = bias_c.stride(0)
        else:
            bias_c = sel_bias_d.contiguous()
            bias_stride_m = bias_c.stride(0)
            bias_stride_n = bias_c.stride(1)

        out_w = torch.empty(
            (d_rows, draft_topk), dtype=torch.float32, device=device
        )
        out_ids = torch.empty(
            (d_rows, draft_topk), dtype=torch.int32, device=device
        )
        block_n = max(16, triton.next_power_of_2(n_experts))
        block_k = max(2, triton.next_power_of_2(draft_topk))

        _dsv41_reroute_sqrtsoftplus_pool_kernel[(d_rows,)](
            scores_c,
            bias_c,
            pool_i32,
            out_w,
            out_ids,
            scores_c.stride(0),
            scores_c.stride(1),
            bias_stride_m,
            bias_stride_n,
            out_w.stride(0),
            out_w.stride(1),
            out_ids.stride(0),
            out_ids.stride(1),
            TOPK=draft_topk,
            NUM_EXPERTS=n_experts,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NORM_TOPK=bool(self.norm_topk_prob and draft_topk > 1),
            ROUTE_SCALE=float(self.routed_scaling_factor),
            POOL_BIAS=float(pool_bias),
            STRICT_POOL=bool(strict_pool),
            num_warps=4,
            num_stages=1,
        )
        return out_w, out_ids

    def forward(
        self,
        x: torch.Tensor,
        layout: PackedLayout,
        *,
        draft_mode: str = "verifier_pool",
        draft_topk: int = 6,
        pool_bias: float = 1.0,
        min_retained_mass: float = 0.0,
        use_triton: bool = False,
        image_mask: torch.Tensor | None = None,
        include_pending_in_pool: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Route packed ``[V, P', D]`` rows with exact-prefix isolation."""
        if not isinstance(layout, PackedLayout):
            raise TypeError("layout must be a PackedLayout")
        if x.ndim != 2:
            raise ValueError(
                f"router x must be rank-2 [M, dim], got {tuple(x.shape)}"
            )
        if x.shape[0] != layout.total_rows:
            raise ValueError(
                f"x rows {x.shape[0]} do not match layout.total_rows "
                f"{layout.total_rows}"
            )
        if x.shape[1] != self.hidden_size:
            raise ValueError(
                f"x hidden dim {x.shape[1]} does not match router "
                f"{self.hidden_size}"
            )

        allowed_modes = {
            "standard",
            "verifier_pool",
            "verifier_biased",
            "shared_block_pool",
            "truncate",
        }
        if draft_mode not in allowed_modes:
            raise ValueError(
                f"unsupported draft_mode {draft_mode!r}; expected one of "
                f"{sorted(allowed_modes)}"
            )
        draft_topk = int(draft_topk)
        if draft_topk < 1 or draft_topk > self.n_routed_experts:
            raise ValueError(
                f"draft_topk must be in [1, {self.n_routed_experts}], "
                f"got {draft_topk}"
            )
        if draft_mode == "truncate":
            if draft_topk > self.top_k:
                raise ValueError(
                    f"truncate draft_topk must be <= top_k={self.top_k}, "
                    f"got {draft_topk}"
                )
            if not 0.0 <= float(min_retained_mass) <= 1.0:
                raise ValueError(
                    "min_retained_mass must be in [0, 1], got "
                    f"{min_retained_mass}"
                )

        exact_rows = layout.exact_rows
        draft_rows = layout.draft_rows
        n_experts = self.n_routed_experts
        device = x.device
        k_out = max(self.top_k, draft_topk)

        mask_flat = (
            _flatten_bool_mask(image_mask, layout.total_rows, device)
            if image_mask is not None
            else None
        )
        mask_exact = (
            mask_flat[:exact_rows] if mask_flat is not None else None
        )
        mask_draft = (
            mask_flat[exact_rows:] if mask_flat is not None else None
        )

        # Exact prefix: evaluated on a contiguous exact-only slice.
        if exact_rows > 0:
            x_exact = x[:exact_rows].contiguous()
            w_exact, idx_exact, _ = route_exact_sqrtsoftplus_noaux_tc(
                x_exact,
                self.weight,
                self.bias,
                top_k=self.top_k,
                gate_temp=self.gate_temp,
                norm_topk_prob=self.norm_topk_prob,
                routed_scaling_factor=self.routed_scaling_factor,
                bias_vl=self.bias_vl,
                image_mask=mask_exact,
            )
        else:
            w_exact = torch.empty(
                (0, self.top_k), dtype=torch.float32, device=device
            )
            idx_exact = torch.empty(
                (0, self.top_k), dtype=torch.int64, device=device
            )

        if draft_rows == 0:
            w_exact, idx_exact = _pad_route_columns(
                w_exact, idx_exact, k_out
            )
            return w_exact, idx_exact

        x_draft = x[exact_rows:].contiguous()
        source_rows = (
            layout.exact_rows
            if include_pending_in_pool
            else layout.verify_rows
        )
        pool_mask = self._build_pool_mask(
            idx_exact, source_rows, device
        )

        bias_f = self.bias.to(device=device, dtype=torch.float32)
        bias_vl_f = (
            self.bias_vl.to(device=device, dtype=torch.float32)
            if self.bias_vl is not None
            else None
        )

        if draft_mode == "standard":
            w_draft, idx_draft, _ = route_exact_sqrtsoftplus_noaux_tc(
                x_draft,
                self.weight,
                self.bias,
                top_k=draft_topk,
                gate_temp=self.gate_temp,
                norm_topk_prob=self.norm_topk_prob,
                routed_scaling_factor=self.routed_scaling_factor,
                bias_vl=self.bias_vl,
                image_mask=mask_draft,
            )
            draft_cols = draft_topk
        else:
            weight_f = self.weight.to(
                device=device, dtype=torch.float32
            )
            logits_d = (
                F.linear(x_draft.to(torch.float32), weight_f)
                / self.gate_temp
            )
            scores_d = F.softplus(logits_d).sqrt()
            sel_bias_d = _selection_bias_for_rows(
                bias_f, bias_vl_f, mask_draft, device
            )

            if draft_mode in ("verifier_pool", "verifier_biased"):
                strict_pool = draft_mode == "verifier_pool"
                triton_done = False
                if (
                    use_triton
                    and _TRITON_AVAILABLE
                    and x_draft.is_cuda
                    and n_experts <= 8192
                    and draft_topk <= 16
                ):
                    triton_w, triton_ids = (
                        self._triton_pool_and_reroute(
                            idx_exact,
                            source_rows,
                            scores_d,
                            sel_bias_d,
                            draft_topk,
                            pool_bias,
                            strict_pool,
                        )
                    )
                    w_draft = triton_w
                    idx_draft = triton_ids.to(torch.int64)
                    triton_done = True

                if not triton_done:
                    sel = scores_d + sel_bias_d
                    if draft_mode == "verifier_pool":
                        pool_count = int(
                            pool_mask.sum().item()
                        )
                        if pool_count == 0:
                            idx_draft = sel.topk(
                                draft_topk, dim=-1
                            ).indices
                        elif pool_count >= draft_topk:
                            neg_inf = torch.full_like(
                                sel, float("-inf")
                            )
                            masked = torch.where(
                                pool_mask.unsqueeze(0),
                                sel,
                                neg_inf,
                            )
                            idx_draft = masked.topk(
                                draft_topk, dim=-1
                            ).indices
                        else:
                            pool_cols = torch.nonzero(
                                pool_mask, as_tuple=False
                            ).flatten()
                            pool_sel = sel[:, pool_cols]
                            order = torch.argsort(
                                pool_sel,
                                dim=-1,
                                descending=True,
                                stable=True,
                            )
                            pool_sorted = pool_cols[order]
                            remain = draft_topk - pool_count
                            neg_inf = torch.full_like(
                                sel, float("-inf")
                            )
                            outside_sel = torch.where(
                                pool_mask.unsqueeze(0),
                                neg_inf,
                                sel,
                            )
                            outside_top = outside_sel.topk(
                                remain, dim=-1
                            ).indices
                            idx_draft = torch.cat(
                                [pool_sorted, outside_top], dim=-1
                            )
                    else:
                        pool_bonus = (
                            float(pool_bias)
                            * pool_mask.to(scores_d.dtype)
                        ).unsqueeze(0)
                        biased_sel = sel + pool_bonus
                        idx_draft = biased_sel.topk(
                            draft_topk, dim=-1
                        ).indices

                    selected_scores = scores_d.gather(1, idx_draft)
                    w_draft = self._norm_and_scale(
                        selected_scores, draft_topk
                    )
                draft_cols = draft_topk

            elif draft_mode == "shared_block_pool":
                sel_full = scores_d + sel_bias_d
                votes = _solo_spec_row_votes(
                    draft_rows, layout.pending_rows, device
                )
                v_sum = votes.sum().clamp_min(1e-20)
                v_norm = votes / v_sum
                pooled = (
                    sel_full * v_norm.unsqueeze(-1)
                ).sum(dim=0)
                pooled = pooled + (
                    float(pool_bias)
                    * pool_mask.to(scores_d.dtype)
                )
                shared_idx = torch.argsort(
                    pooled,
                    dim=-1,
                    descending=True,
                    stable=True,
                )[:draft_topk]
                idx_draft = shared_idx.unsqueeze(0).expand(
                    draft_rows, draft_topk
                ).contiguous()
                selected_scores = scores_d.gather(1, idx_draft)
                w_draft = self._norm_and_scale(
                    selected_scores, draft_topk
                )
                draft_cols = draft_topk

            else:  # truncate
                sel = scores_d + sel_bias_d
                idx_full = sel.topk(
                    self.top_k, dim=-1
                ).indices
                scored_full = scores_d.gather(1, idx_full)
                if self.norm_topk_prob and self.top_k > 1:
                    w_norm = scored_full / (
                        scored_full.sum(
                            dim=-1, keepdim=True
                        )
                        + 1e-20
                    )
                else:
                    w_norm = scored_full

                if draft_topk < self.top_k:
                    keep = (
                        torch.arange(self.top_k, device=device)
                        .unsqueeze(0)
                        < draft_topk
                    )
                    keep_f = keep.to(w_norm.dtype)
                    kept_mass = (
                        w_norm * keep_f
                    ).sum(dim=-1, keepdim=True)
                    truncate = kept_mass >= float(
                        min_retained_mass
                    )
                    safe_mass = torch.where(
                        kept_mass > 0,
                        kept_mass,
                        torch.ones_like(kept_mass),
                    )
                    trunc_w = torch.where(
                        keep,
                        w_norm / safe_mass,
                        torch.zeros_like(w_norm),
                    )
                    trunc_idx = torch.where(
                        keep,
                        idx_full,
                        torch.full_like(idx_full, -1),
                    )
                    w_norm_out = torch.where(
                        truncate, trunc_w, w_norm
                    )
                    idx_draft = torch.where(
                        truncate, trunc_idx, idx_full
                    )
                    w_draft = (
                        w_norm_out
                        * self.routed_scaling_factor
                    )
                else:
                    idx_draft = idx_full
                    w_draft = (
                        w_norm * self.routed_scaling_factor
                    )
                draft_cols = self.top_k

        if w_draft.shape[1] != draft_cols:
            raise RuntimeError(
                "internal router width mismatch: "
                f"{w_draft.shape[1]} vs {draft_cols}"
            )

        w_exact, idx_exact = _pad_route_columns(
            w_exact, idx_exact, k_out
        )
        w_draft, idx_draft = _pad_route_columns(
            w_draft, idx_draft, k_out
        )
        weights = torch.cat([w_exact, w_draft], dim=0)
        indices = torch.cat([idx_exact, idx_draft], dim=0)
        return weights, indices


# ---------------------------------------------------------------------------
# Row-selective MLA LoRA and QR-SVD rank compression
# ---------------------------------------------------------------------------


def _parse_lora_state_dict_key(
    key: str,
) -> Optional[Tuple[str, str, str]]:
    """Parse ``prefix.lora_A[.suffix]`` / ``prefix.lora_B[.suffix]`` keys."""
    for side_name, side_tag in (("lora_A", "A"), ("lora_B", "B")):
        marker = "." + side_name
        idx = key.rfind(marker)
        if idx != -1:
            suffix = key[idx + len(marker):]
            if suffix == "" or suffix.startswith("."):
                return key[:idx], side_tag, suffix
        if key.startswith(side_name):
            suffix = key[len(side_name):]
            if suffix == "" or suffix.startswith("."):
                return "", side_tag, suffix
    return None


def compress_lora_svd(
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    target_rank: int = 128,
    *,
    src_alpha: float = 512.0,
    dst_alpha: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Compress a LoRA pair to ``target_rank`` via thin QR-SVD.

    The adapter delta is ``(src_alpha / src_rank) * (lora_B @ lora_A)`` with
    ``lora_A`` shaped ``[src_rank, in_features]`` and ``lora_B`` shaped
    ``[out_features, src_rank]``. Thin QR factors are formed on both operands,
    the small core matrix is SVD-truncated, and the resulting singular values
    are split symmetrically across the new ``B`` and ``A`` factors after
    absorbing ``1 / (dst_alpha / target_rank)``. When ``dst_alpha`` is omitted
    it defaults to ``src_alpha * target_rank / src_rank`` so the effective
    scaling stays constant (256/512 and 128/256 both scale by 2.0).

    Returns:
        ``(new_A, new_B, metrics)`` with fp32 adapters of shapes
        ``[target_rank, in_features]`` and ``[out_features, target_rank]``.
    """
    if lora_A.ndim != 2 or lora_B.ndim != 2:
        raise ValueError(
            "lora_A and lora_B must be rank-2, got "
            f"{tuple(lora_A.shape)} and {tuple(lora_B.shape)}"
        )
    src_rank, in_features = int(lora_A.shape[0]), int(lora_A.shape[1])
    out_features, src_rank_b = int(lora_B.shape[0]), int(lora_B.shape[1])
    if src_rank != src_rank_b:
        raise ValueError(
            f"LoRA rank mismatch: A has {src_rank}, B has {src_rank_b}"
        )
    target_rank = int(target_rank)
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")

    src_alpha = float(src_alpha)
    if dst_alpha is None:
        dst_alpha_eff = (
            src_alpha * target_rank / src_rank
            if src_rank > 0
            else src_alpha
        )
    else:
        dst_alpha_eff = float(dst_alpha)
    scaling_dst = dst_alpha_eff / target_rank
    if scaling_dst == 0.0:
        raise ValueError("dst_alpha / target_rank must be nonzero")

    device = lora_A.device
    if src_rank == 0:
        new_A = torch.zeros(
            (target_rank, in_features),
            dtype=torch.float32,
            device=device,
        )
        new_B = torch.zeros(
            (out_features, target_rank),
            dtype=torch.float32,
            device=device,
        )
        metrics: Dict[str, Any] = {
            "src_rank": 0,
            "target_rank": target_rank,
            "kept_rank": 0,
            "dst_alpha": dst_alpha_eff,
            "src_alpha": src_alpha,
            "scaling_src": 0.0,
            "scaling_dst": scaling_dst,
            "retained_energy": 1.0,
            "relative_frobenius_error": 0.0,
            "singular_values_top5": [],
            "zero_padded": True,
        }
        return new_A, new_B, metrics

    scaling_src = src_alpha / src_rank
    A64 = lora_A.detach().to(device=device, dtype=torch.float64)
    B64 = lora_B.detach().to(device=device, dtype=torch.float64)

    Q_b, R_b = torch.linalg.qr(B64, mode="reduced")
    Q_a, R_a = torch.linalg.qr(A64.T, mode="reduced")
    core = scaling_src * (R_b @ R_a.T)

    U, S, Vh = torch.linalg.svd(core, full_matrices=False)
    k = min(target_rank, int(S.numel()))
    S_top = S[:k]
    S_scaled = (S_top / scaling_dst).clamp_min(0.0)
    sqrt_s = torch.sqrt(S_scaled)

    B_core = (Q_b @ U[:, :k]) * sqrt_s.unsqueeze(0)
    A_core = sqrt_s.unsqueeze(1) * (Vh[:k, :] @ Q_a.T)

    if k < target_rank:
        new_B64 = torch.zeros(
            (out_features, target_rank),
            dtype=torch.float64,
            device=device,
        )
        new_A64 = torch.zeros(
            (target_rank, in_features),
            dtype=torch.float64,
            device=device,
        )
        new_B64[:, :k] = B_core
        new_A64[:k, :] = A_core
    else:
        new_B64 = B_core
        new_A64 = A_core

    total_energy_t = (S * S).sum()
    kept_energy_t = (S_top * S_top).sum()
    total_energy = float(total_energy_t.item())
    kept_energy = float(kept_energy_t.item())
    retained_energy = (
        1.0 if total_energy <= 0.0 else kept_energy / total_energy
    )

    core_norm = float(torch.linalg.norm(core).item())
    if k > 0:
        recon = (
            U[:, :k] * S_top.unsqueeze(0)
        ) @ Vh[:k, :]
        err = float(torch.linalg.norm(core - recon).item())
    else:
        err = core_norm
    rel_err = 0.0 if core_norm <= 0.0 else err / core_norm

    metrics = {
        "src_rank": src_rank,
        "target_rank": target_rank,
        "kept_rank": k,
        "dst_alpha": dst_alpha_eff,
        "src_alpha": src_alpha,
        "scaling_src": scaling_src,
        "scaling_dst": scaling_dst,
        "retained_energy": retained_energy,
        "relative_frobenius_error": rel_err,
        "singular_values_top5": [
            float(x) for x in S[:5].detach().cpu().tolist()
        ],
        "zero_padded": bool(k < target_rank),
    }

    return (
        new_A64.to(torch.float32).contiguous(),
        new_B64.to(torch.float32).contiguous(),
        metrics,
    )


def compress_adapter_state_dict_svd(
    state_dict: Mapping[str, Any],
    target_rank: int = 128,
    src_alpha: float = 512.0,
    dst_alpha: float | None = None,
    *,
    return_metrics: bool = False,
) -> Mapping[str, Any] | Tuple[Mapping[str, Any], Dict[str, Any]]:
    """Compress every LoRA A/B pair in a PEFT or native state dict.

    Supported key forms include ``...lora_A.weight``,
    ``...lora_A.default.weight``, and native ``...lora_A`` direct parameters.
    A and B keys are paired by their prefix and trailing suffix, so PEFT adapter
    names and weights are preserved. Non-LoRA entries are copied through
    unchanged. If a matching scalar ``.lora_alpha``/``.alpha`` entry exists it
    is updated to the effective destination alpha.
    """
    if not isinstance(state_dict, Mapping):
        raise TypeError("state_dict must be a mapping")
    target_rank = int(target_rank)
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")

    grouped: Dict[Tuple[str, str], Dict[str, Tuple[str, torch.Tensor]]] = {}
    for key, value in state_dict.items():
        if not isinstance(key, str):
            continue
        parsed = _parse_lora_state_dict_key(key)
        if parsed is None:
            continue
        prefix, side, suffix = parsed
        if not torch.is_tensor(value):
            continue
        bucket = grouped.setdefault((prefix, suffix), {})
        bucket[side] = (key, value)

    replacements: Dict[str, Any] = {}
    metrics_out: Dict[str, Any] = {}
    alpha_updates: Dict[str, Any] = {}

    for (prefix, suffix), pair in grouped.items():
        if "A" not in pair or "B" not in pair:
            continue
        key_a, tensor_a = pair["A"]
        key_b, tensor_b = pair["B"]
        if tensor_a.ndim != 2 or tensor_b.ndim != 2:
            continue

        new_a, new_b, metrics = compress_lora_svd(
            tensor_a,
            tensor_b,
            target_rank,
            src_alpha=src_alpha,
            dst_alpha=dst_alpha,
        )
        replacements[key_a] = new_a
        replacements[key_b] = new_b

        metric_key = prefix if suffix == "" else f"{prefix}{suffix}"
        metrics_out[metric_key] = metrics

        effective_dst_alpha = metrics["dst_alpha"]
        candidate_alpha_keys = []
        if prefix:
            candidate_alpha_keys.extend(
                [f"{prefix}.lora_alpha", f"{prefix}.alpha"]
            )
        else:
            candidate_alpha_keys.extend(["lora_alpha", "alpha"])
        for alpha_key in candidate_alpha_keys:
            if alpha_key in state_dict:
                existing = state_dict[alpha_key]
                if torch.is_tensor(existing):
                    alpha_updates[alpha_key] = existing.new_tensor(
                        float(effective_dst_alpha)
                    )
                elif isinstance(existing, int):
                    alpha_updates[alpha_key] = int(
                        round(effective_dst_alpha)
                    )
                elif isinstance(existing, float):
                    alpha_updates[alpha_key] = float(
                        effective_dst_alpha
                    )

    out: Dict[str, Any] = {}
    for key, value in state_dict.items():
        if key in replacements:
            out[key] = replacements[key]
        elif key in alpha_updates:
            out[key] = alpha_updates[key]
        else:
            out[key] = value

    if return_metrics:
        return out, metrics_out
    return out


class RowSelectiveLoRALinear(nn.Module):
    """Frozen base linear plus a row-selective FP32 LoRA update.

    The base projection is always evaluated on exact and draft rows
    separately. Exact rows are computed on ``x[:layout.exact_rows]`` with the
    base projection alone, so draft content and LoRA enablement cannot perturb
    their output bits. Draft rows receive ``base(x_draft)`` plus the cast LoRA
    delta when enabled.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 256,
        alpha: float = 512.0,
        base_linear: nn.Linear | None = None,
        base_weight: torch.Tensor | None = None,
        base_bias: torch.Tensor | None = None,
        bias: bool = False,
        device: Optional[torch.device] = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        in_features = int(in_features)
        out_features = int(out_features)
        rank = int(rank)
        if rank < 0:
            raise ValueError(f"rank must be >= 0, got {rank}")

        if base_linear is not None:
            if not isinstance(base_linear, nn.Linear):
                raise TypeError("base_linear must be an nn.Linear")
            if (
                base_linear.in_features != in_features
                or base_linear.out_features != out_features
            ):
                raise ValueError(
                    "base_linear dimensions "
                    f"({base_linear.in_features}, {base_linear.out_features}) "
                    f"do not match ({in_features}, {out_features})"
                )
            self.base = base_linear
        else:
            if base_weight is not None:
                if base_weight.ndim != 2 or tuple(base_weight.shape) != (
                    out_features,
                    in_features,
                ):
                    raise ValueError(
                        "base_weight must have shape "
                        f"({out_features}, {in_features}), got "
                        f"{tuple(base_weight.shape)}"
                    )
                weight_dtype = base_weight.dtype
                weight_device = base_weight.device
            else:
                weight_dtype = (
                    dtype if dtype is not None else torch.float32
                )
                weight_device = device
            use_bias = bool(bias) or base_bias is not None
            self.base = nn.Linear(
                in_features,
                out_features,
                bias=use_bias,
                device=weight_device,
                dtype=weight_dtype,
            )
            if base_weight is not None:
                with torch.no_grad():
                    self.base.weight.copy_(base_weight)
            if base_bias is not None:
                if base_bias.ndim != 1 or base_bias.shape[0] != out_features:
                    raise ValueError(
                        f"base_bias must have shape ({out_features},)"
                    )
                if self.base.bias is None:
                    raise RuntimeError("base bias buffer missing")
                with torch.no_grad():
                    self.base.bias.copy_(base_bias)

        self.base.requires_grad_(False)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.lora_alpha = float(alpha)
        self.scaling = (
            self.lora_alpha / rank if rank > 0 else 0.0
        )

        lora_device = self.base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                in_features,
                dtype=torch.float32,
                device=lora_device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                out_features,
                rank,
                dtype=torch.float32,
                device=lora_device,
            )
        )
        if rank > 0:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def _base_empty(self, device: torch.device) -> torch.Tensor:
        return torch.empty(
            (0, self.out_features),
            dtype=self.base.weight.dtype,
            device=device,
        )

    def _forward_dense(
        self, x: torch.Tensor, lora_enabled: bool
    ) -> torch.Tensor:
        y = self.base(x)
        if lora_enabled and self.rank > 0:
            delta = (
                F.linear(
                    F.linear(x.to(torch.float32), self.lora_A),
                    self.lora_B,
                )
                * self.scaling
            )
            y = y + delta.to(y.dtype)
        return y

    def _forward_packed_layout(
        self,
        x: torch.Tensor,
        layout: PackedLayout,
        lora_enabled: bool,
    ) -> torch.Tensor:
        exact_rows = layout.exact_rows
        total_rows = x.shape[0]
        if total_rows != layout.total_rows:
            raise ValueError(
                f"x rows {total_rows} do not match layout.total_rows "
                f"{layout.total_rows}"
            )
        if total_rows == 0:
            return self._base_empty(x.device)

        y_exact = None
        if exact_rows > 0:
            x_exact = x[:exact_rows].contiguous()
            y_exact = self.base(x_exact)

        y_draft = None
        if total_rows - exact_rows > 0:
            x_draft = x[exact_rows:].contiguous()
            y_draft = self._forward_dense(x_draft, lora_enabled)

        if y_exact is None:
            if y_draft is None:
                return self._base_empty(x.device)
            return y_draft
        if y_draft is None:
            return y_exact
        return torch.cat([y_exact, y_draft], dim=0)

    def _forward_masked(
        self,
        x: torch.Tensor,
        draft_mask: torch.Tensor,
        lora_enabled: bool,
    ) -> torch.Tensor:
        total_rows = x.shape[0]
        draft_count = int(draft_mask.sum().item())
        if draft_count == 0:
            return self.base(x)
        if draft_count == total_rows:
            return self._forward_dense(x, lora_enabled)

        exact_mask = ~draft_mask
        x_exact = x[exact_mask].contiguous()
        x_draft = x[draft_mask].contiguous()
        y_exact = self.base(x_exact)
        y_draft = self._forward_dense(x_draft, lora_enabled)
        out = torch.empty(
            (total_rows, self.out_features),
            dtype=y_exact.dtype,
            device=y_exact.device,
        )
        out[exact_mask] = y_exact
        out[draft_mask] = y_draft
        return out

    def forward(
        self,
        x: torch.Tensor,
        layout: PackedLayout | None = None,
        *,
        lora_enabled: bool = True,
        draft_row_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"x last dim must be {self.in_features}, got {x.shape[-1]}"
            )
        orig_shape = x.shape
        x_2d = (
            x
            if x.ndim == 2
            else x.reshape(-1, self.in_features)
        )
        total_rows = x_2d.shape[0]

        if layout is not None:
            if draft_row_mask is not None:
                mask_flat = torch.as_tensor(
                    draft_row_mask,
                    device=x.device,
                    dtype=torch.bool,
                ).reshape(-1)
                expected = layout.draft_row_mask(x.device)
                if (
                    mask_flat.shape != expected.shape
                    or not torch.equal(mask_flat, expected)
                ):
                    raise ValueError(
                        "draft_row_mask disagrees with layout"
                    )
            out_2d = self._forward_packed_layout(
                x_2d, layout, lora_enabled
            )
        elif draft_row_mask is not None:
            mask = torch.as_tensor(
                draft_row_mask, device=x.device, dtype=torch.bool
            )
            mask_flat = mask.reshape(-1)
            if mask_flat.numel() != total_rows:
                raise ValueError(
                    f"draft_row_mask must have {total_rows} elements, "
                    f"got {mask_flat.numel()}"
                )
            out_2d = self._forward_masked(
                x_2d, mask_flat, lora_enabled
            )
        else:
            out_2d = self._forward_dense(x_2d, lora_enabled)

        return out_2d.reshape(*orig_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"rank={self.rank}, lora_alpha={self.lora_alpha}, "
            f"scaling={self.scaling}"
        )


class DSV41MLALoRA(nn.Module):
    """DeepSeek-V4.1 MLA projections with row-selective LoRA.

    Wraps ``wq_a`` (``hidden_size -> q_lora_rank``), ``wq_b``
    (``q_lora_rank -> num_heads * head_dim``), ``wkv``
    (``hidden_size -> head_dim``), and ``wo_b``
    (``o_groups * o_lora_rank -> hidden_size``). Exact packed rows follow the
    frozen base path for the whole projection chain; draft rows receive LoRA
    when enabled.
    """

    def __init__(
        self,
        cfg: DSV41OnePassConfig,
        *,
        rank: int | None = None,
        alpha: float | None = None,
        dtype: torch.dtype | None = None,
        device: Optional[torch.device] = None,
        base_linears: Mapping[str, nn.Linear] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        cap_rank = int(cfg.lora_rank if rank is None else rank)
        cap_alpha = float(cfg.lora_alpha if alpha is None else alpha)
        self.rank = cap_rank
        self.lora_alpha = cap_alpha

        wq_b_out = cfg.num_attention_heads * cfg.head_dim
        if wq_b_out % cfg.o_groups != 0:
            raise ValueError(
                f"num_attention_heads * head_dim ({wq_b_out}) must be "
                f"divisible by o_groups ({cfg.o_groups})"
            )
        self._wq_b_out = wq_b_out
        self._wo_b_in = cfg.o_groups * cfg.o_lora_rank
        self._group_in_dim = wq_b_out // cfg.o_groups
        self._o_groups = cfg.o_groups
        self._o_lora_rank = cfg.o_lora_rank
        self._n_heads = cfg.num_attention_heads
        self._head_dim = cfg.head_dim

        specs = (
            (
                "wq_a",
                cfg.hidden_size,
                cfg.q_lora_rank,
            ),
            (
                "wq_b",
                cfg.q_lora_rank,
                wq_b_out,
            ),
            (
                "wkv",
                cfg.hidden_size,
                cfg.head_dim,
            ),
            (
                "wo_b",
                self._wo_b_in,
                cfg.hidden_size,
            ),
        )
        target_set = set(cfg.lora_target_projections)
        projections: Dict[str, RowSelectiveLoRALinear] = {}
        for name, in_features, out_features in specs:
            use_rank = cap_rank if name in target_set else 0
            base_linear = (
                base_linears.get(name)
                if base_linears is not None
                else None
            )
            projections[name] = RowSelectiveLoRALinear(
                in_features,
                out_features,
                rank=use_rank,
                alpha=cap_alpha,
                base_linear=base_linear,
                bias=cfg.attention_bias,
                device=device,
                dtype=dtype,
            )

        self.wq_a = projections["wq_a"]
        self.wq_b = projections["wq_b"]
        self.wkv = projections["wkv"]
        self.wo_b = projections["wo_b"]

    @classmethod
    def from_config(
        cls,
        cfg: DSV41OnePassConfig,
        **kwargs: Any,
    ) -> "DSV41MLALoRA":
        return cls(cfg, **kwargs)

    def _forward_impl(
        self, x: torch.Tensor, lora_enabled: bool
    ) -> torch.Tensor:
        n_rows = x.shape[0]
        if n_rows == 0:
            return torch.empty(
                (0, self.cfg.hidden_size),
                dtype=self.wo_b.base.weight.dtype,
                device=x.device,
            )

        q_lora = self.wq_a(
            x, layout=None, lora_enabled=lora_enabled
        )
        q = self.wq_b(
            q_lora, layout=None, lora_enabled=lora_enabled
        )
        kv = self.wkv(
            x, layout=None, lora_enabled=lora_enabled
        )

        q_heads = q.view(
            n_rows, self._n_heads, self._head_dim
        )
        kv_mod = torch.tanh(kv.float()).to(kv.dtype).view(
            n_rows, 1, self._head_dim
        )
        mixed = q_heads * kv_mod
        grouped = mixed.reshape(
            n_rows, self._o_groups, self._group_in_dim
        )

        group_in = self._group_in_dim
        o_rank = self._o_lora_rank
        if group_in == o_rank:
            pooled = grouped
        elif group_in > o_rank and group_in % o_rank == 0:
            pooled = grouped.reshape(
                n_rows,
                self._o_groups,
                o_rank,
                group_in // o_rank,
            ).mean(dim=-1)
        elif group_in >= o_rank:
            pooled = F.adaptive_avg_pool1d(
                grouped.float().reshape(
                    n_rows * self._o_groups, 1, group_in
                ),
                o_rank,
            ).reshape(
                n_rows, self._o_groups, o_rank
            ).to(grouped.dtype)
        else:
            pooled = F.pad(grouped, (0, o_rank - group_in))

        pooled_flat = pooled.reshape(
            n_rows, self._o_groups * o_rank
        )
        return self.wo_b(
            pooled_flat, layout=None, lora_enabled=lora_enabled
        )

    def forward(
        self,
        x: torch.Tensor,
        layout: PackedLayout | None = None,
        *,
        lora_enabled: bool = True,
        draft_row_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"DSV41MLALoRA expects rank-2 [M, hidden], "
                f"got {tuple(x.shape)}"
            )
        if x.shape[1] != self.cfg.hidden_size:
            raise ValueError(
                f"x hidden dim must be {self.cfg.hidden_size}, "
                f"got {x.shape[1]}"
            )
        total_rows = x.shape[0]

        if layout is not None:
            if total_rows != layout.total_rows:
                raise ValueError(
                    f"x rows {total_rows} do not match layout.total_rows "
                    f"{layout.total_rows}"
                )
            if draft_row_mask is not None:
                mask_flat = torch.as_tensor(
                    draft_row_mask,
                    device=x.device,
                    dtype=torch.bool,
                ).reshape(-1)
                expected = layout.draft_row_mask(x.device)
                if (
                    mask_flat.shape != expected.shape
                    or not torch.equal(mask_flat, expected)
                ):
                    raise ValueError(
                        "draft_row_mask disagrees with layout"
                    )

            exact_rows = layout.exact_rows
            if total_rows == 0:
                return torch.empty(
                    (0, self.cfg.hidden_size),
                    dtype=self.wo_b.base.weight.dtype,
                    device=x.device,
                )
            y_exact = None
            if exact_rows > 0:
                x_exact = x[:exact_rows].contiguous()
                y_exact = self._forward_impl(
                    x_exact, lora_enabled=False
                )
            y_draft = None
            if total_rows - exact_rows > 0:
                x_draft = x[exact_rows:].contiguous()
                y_draft = self._forward_impl(
                    x_draft, lora_enabled=lora_enabled
                )
            if y_exact is None:
                if y_draft is None:
                    return torch.empty(
                        (0, self.cfg.hidden_size),
                        dtype=self.wo_b.base.weight.dtype,
                        device=x.device,
                    )
                return y_draft
            if y_draft is None:
                return y_exact
            return torch.cat([y_exact, y_draft], dim=0)

        if draft_row_mask is not None:
            mask = torch.as_tensor(
                draft_row_mask, device=x.device, dtype=torch.bool
            ).reshape(-1)
            if mask.numel() != total_rows:
                raise ValueError(
                    f"draft_row_mask must have {total_rows} elements, "
                    f"got {mask.numel()}"
                )
            draft_count = int(mask.sum().item())
            if draft_count == 0:
                return self._forward_impl(x, lora_enabled=False)
            if draft_count == total_rows:
                return self._forward_impl(x, lora_enabled=lora_enabled)
            exact_mask = ~mask
            x_exact = x[exact_mask].contiguous()
            x_draft = x[mask].contiguous()
            y_exact = self._forward_impl(
                x_exact, lora_enabled=False
            )
            y_draft = self._forward_impl(
                x_draft, lora_enabled=lora_enabled
            )
            out = torch.empty(
                (total_rows, self.cfg.hidden_size),
                dtype=y_exact.dtype,
                device=y_exact.device,
            )
            out[exact_mask] = y_exact
            out[mask] = y_draft
            return out

        return self._forward_impl(x, lora_enabled=lora_enabled)

    def compress_to_rank(
        self,
        target_rank: int = 128,
        target_alpha: float | None = None,
    ) -> "DSV41MLALoRA":
        """Return a new module with QR-SVD-compressed rank-``target_rank`` adapters."""
        target_rank = int(target_rank)
        if target_rank < 1:
            raise ValueError(
                f"target_rank must be >= 1, got {target_rank}"
            )
        target_set = set(self.cfg.lora_target_projections)
        projections: Dict[str, RowSelectiveLoRALinear] = {}
        all_metrics: Dict[str, Dict[str, Any]] = {}

        named = (
            ("wq_a", self.wq_a),
            ("wq_b", self.wq_b),
            ("wkv", self.wkv),
            ("wo_b", self.wo_b),
        )
        for name, proj in named:
            base_copy = copy.deepcopy(proj.base)
            base_copy.requires_grad_(False)
            if name not in target_set:
                new_proj = RowSelectiveLoRALinear(
                    proj.in_features,
                    proj.out_features,
                    rank=0,
                    alpha=proj.lora_alpha,
                    base_linear=base_copy,
                )
                projections[name] = new_proj
                all_metrics[name] = {
                    "src_rank": proj.rank,
                    "target_rank": 0,
                    "kept_rank": 0,
                    "dst_alpha": 0.0,
                    "src_alpha": proj.lora_alpha,
                    "retained_energy": 1.0,
                    "relative_frobenius_error": 0.0,
                    "singular_values_top5": [],
                    "zero_padded": True,
                }
                continue

            if target_alpha is None:
                if proj.rank > 0:
                    effective_alpha = (
                        proj.lora_alpha
                        * target_rank
                        / proj.rank
                    )
                else:
                    effective_alpha = proj.lora_alpha
            else:
                effective_alpha = float(target_alpha)

            new_a, new_b, metrics = compress_lora_svd(
                proj.lora_A,
                proj.lora_B,
                target_rank,
                src_alpha=proj.lora_alpha,
                dst_alpha=target_alpha,
            )
            new_proj = RowSelectiveLoRALinear(
                proj.in_features,
                proj.out_features,
                rank=target_rank,
                alpha=effective_alpha,
                base_linear=base_copy,
            )
            with torch.no_grad():
                new_proj.lora_A.copy_(new_a)
                new_proj.lora_B.copy_(new_b)
            projections[name] = new_proj
            all_metrics[name] = metrics

        compressed = self.__class__._from_projections(
            self.cfg, projections, target_rank, target_alpha
        )
        compressed.compression_metrics = all_metrics
        return compressed

    @classmethod
    def _from_projections(
        cls,
        cfg: DSV41OnePassConfig,
        projections: Mapping[str, RowSelectiveLoRALinear],
        rank: int,
        alpha: float | None,
    ) -> "DSV41MLALoRA":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.cfg = cfg
        obj.rank = int(rank)
        obj.lora_alpha = float(
            alpha
            if alpha is not None
            else projections["wq_a"].lora_alpha
        )
        obj.wq_a = projections["wq_a"]
        obj.wq_b = projections["wq_b"]
        obj.wkv = projections["wkv"]
        obj.wo_b = projections["wo_b"]

        wq_b_out = cfg.num_attention_heads * cfg.head_dim
        obj._wq_b_out = wq_b_out
        obj._wo_b_in = cfg.o_groups * cfg.o_lora_rank
        obj._group_in_dim = wq_b_out // cfg.o_groups
        obj._o_groups = cfg.o_groups
        obj._o_lora_rank = cfg.o_lora_rank
        obj._n_heads = cfg.num_attention_heads
        obj._head_dim = cfg.head_dim
        return obj


# ---------------------------------------------------------------------------
# Engram zero-masking on draft rows
# ---------------------------------------------------------------------------


def build_engram_token_mask(
    layout: PackedLayout,
    base_token_mask: torch.Tensor | None = None,
    *,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Build an Engram token mask that is ``False`` on every ``D`` row.

    If ``base_token_mask`` is omitted, exact rows are enabled. A base mask
    matching ``layout.total_rows`` on its last dimension is truncated to
    ``False`` on the draft suffix; a base mask already limited to
    ``layout.exact_rows`` is padded with ``False``.
    """
    exact_rows = layout.exact_rows
    total_rows = layout.total_rows
    if base_token_mask is None:
        mask = torch.ones(
            total_rows, dtype=torch.bool, device=device
        )
        mask[exact_rows:] = False
        return mask

    base = torch.as_tensor(base_token_mask)
    if device is not None:
        base = base.to(device)
    base = base.to(torch.bool)

    if base.ndim == 0:
        raise ValueError("base_token_mask must be at least rank-1")

    if base.shape[-1] == total_rows:
        out = base.clone()
        out[..., exact_rows:] = False
        return out

    if base.shape[-1] == exact_rows:
        out_shape = list(base.shape)
        out_shape[-1] = total_rows
        out = torch.zeros(
            out_shape, dtype=torch.bool, device=base.device
        )
        if exact_rows > 0:
            out[..., :exact_rows] = base
        return out

    raise ValueError(
        "base_token_mask last dimension must equal layout.total_rows "
        f"({total_rows}) or layout.exact_rows ({exact_rows}), got "
        f"{base.shape[-1]}"
    )


def _infer_packed_row_axis(
    tensor: torch.Tensor,
    total_rows: int,
    row_axis: int | None,
) -> int:
    if row_axis is not None:
        axis = int(row_axis)
        if axis < 0:
            axis += tensor.ndim
        if axis < 0 or axis >= tensor.ndim:
            raise ValueError(
                f"row_axis {row_axis} out of range for tensor rank "
                f"{tensor.ndim}"
            )
        if tensor.shape[axis] != total_rows:
            raise ValueError(
                f"row_axis {axis} has size {tensor.shape[axis]}, "
                f"expected {total_rows}"
            )
        return axis
    if tensor.ndim == 0:
        raise ValueError("cannot infer packed row axis on a scalar")
    if tensor.shape[0] == total_rows:
        return 0
    if tensor.ndim >= 2 and tensor.shape[1] == total_rows:
        return 1
    matches = [
        idx
        for idx, size in enumerate(tensor.shape)
        if size == total_rows
    ]
    if not matches:
        raise ValueError(
            f"tensor shape {tuple(tensor.shape)} has no dimension "
            f"equal to layout.total_rows={total_rows}"
        )
    return matches[0]


def apply_engram_draft_zero_mask(
    tensor: torch.Tensor,
    layout: PackedLayout,
    *,
    row_axis: int | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Zero Engram gate/delta entries on the ``D`` rows of a packed tensor.

    Exact-row entries preserve their input bits. The packed row axis is
    inferred from ``layout.total_rows`` unless ``row_axis`` is supplied.
    """
    axis = _infer_packed_row_axis(
        tensor, layout.total_rows, row_axis
    )
    out = tensor if inplace else tensor.clone()
    if layout.draft_rows == 0 or layout.total_rows == 0:
        return out
    slices = [slice(None)] * out.ndim
    slices[axis] = slice(layout.exact_rows, None)
    out[tuple(slices)] = 0
    return out


class DSV41EngramGate(nn.Module):
    """DeepSeek-V4.1 Engram residual gate with draft zero-masking.

    Mirrors the reference Engram computation:

    ``kv = wkv(embed(hash_ids).flatten(-2))``

    ``key, value = kv.split([hc_mult * dim, dim], dim=-1)``

    ``rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(key^2) + eps)``

    ``dot = sum(h * (q_weight * k_weight) * key, -1) * rstd * dim**-0.5``

    ``gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))``

    For a packed ``[V, P', D]`` residual, the exact prefix is evaluated on a
    contiguous exact-only slice. Draft rows perform no embedding lookup and
    pass through bit-identically unchanged, equivalent to forcing their gate
    to zero.
    """

    def __init__(
        self,
        dim: int = 5120,
        hc_mult: int = 4,
        *,
        n_heads: int = 8,
        head_dim: int = 256,
        max_ngram_size: int = 4,
        num_embeddings: int = 1024,
        eps: float = 1e-20,
        clamp_value: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: Optional[torch.device] = None,
        embed_module: nn.Module | None = None,
        wkv: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        if dim <= 0 or hc_mult <= 0:
            raise ValueError("dim and hc_mult must be positive")
        if max_ngram_size <= 1:
            raise ValueError(
                f"max_ngram_size must be > 1, got {max_ngram_size}"
            )
        if n_heads <= 0 or head_dim <= 0:
            raise ValueError("n_heads and head_dim must be positive")

        self.dim = int(dim)
        self.hc_mult = int(hc_mult)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.max_ngram_size = int(max_ngram_size)
        self.n_hash_cols = (
            self.max_ngram_size - 1
        ) * self.n_heads
        self.eps = float(eps)
        self.clamp_value = float(clamp_value)

        if embed_module is not None:
            self.embed = embed_module
            emb_dim = getattr(embed_module, "embedding_dim", None)
            if emb_dim is not None:
                if int(emb_dim) != self.head_dim:
                    raise ValueError(
                        f"embed_module.embedding_dim ({emb_dim}) does not "
                        f"match head_dim ({self.head_dim})"
                    )
        else:
            param_dtype = (
                dtype if dtype is not None else torch.float32
            )
            self.embed = nn.Embedding(
                int(num_embeddings),
                self.head_dim,
                dtype=param_dtype,
                device=device,
            )

        wkv_in = self.n_hash_cols * self.head_dim
        wkv_out = self.dim * (self.hc_mult + 1)
        if wkv is not None:
            if (
                wkv.in_features != wkv_in
                or wkv.out_features != wkv_out
            ):
                raise ValueError(
                    "wkv dimensions "
                    f"({wkv.in_features}, {wkv.out_features}) do not match "
                    f"({wkv_in}, {wkv_out})"
                )
            self.wkv = wkv
        else:
            param_dtype = (
                dtype if dtype is not None else torch.float32
            )
            self.wkv = nn.Linear(
                wkv_in,
                wkv_out,
                bias=False,
                dtype=param_dtype,
                device=device,
            )

        param_device = self.wkv.weight.device
        param_dtype = self.wkv.weight.dtype
        self.q_weight = nn.Parameter(
            torch.ones(
                self.hc_mult,
                self.dim,
                dtype=param_dtype,
                device=param_device,
            )
        )
        self.k_weight = nn.Parameter(
            torch.ones(
                self.hc_mult,
                self.dim,
                dtype=param_dtype,
                device=param_device,
            )
        )

    @classmethod
    def from_config(
        cls,
        cfg: DSV41OnePassConfig,
        *,
        num_embeddings: int = 1024,
        **kwargs: Any,
    ) -> "DSV41EngramGate":
        return cls(
            dim=cfg.hidden_size,
            hc_mult=cfg.hc_mult,
            n_heads=cfg.engram_n_heads,
            head_dim=cfg.engram_head_dim,
            max_ngram_size=cfg.engram_max_ngram_size,
            num_embeddings=num_embeddings,
            eps=cfg.rms_norm_eps,
            **kwargs,
        )

    def _apply_engram_rows(
        self,
        x_rows: torch.Tensor,
        hash_rows: torch.Tensor,
        token_mask_rows: torch.Tensor | None,
    ) -> torch.Tensor:
        n_rows = x_rows.shape[0]
        if n_rows == 0:
            return x_rows
        if hash_rows.shape[0] != n_rows:
            raise ValueError(
                f"hash_ids rows {hash_rows.shape[0]} do not match x rows "
                f"{n_rows}"
            )
        if hash_rows.shape[-1] != self.n_hash_cols:
            raise ValueError(
                f"hash_ids last dim must be {self.n_hash_cols}, got "
                f"{hash_rows.shape[-1]}"
            )

        hash_long = hash_rows.to(torch.long).contiguous()
        emb = self.embed(hash_long)
        if emb.ndim == hash_long.ndim + 1:
            emb_flat = emb.reshape(n_rows, -1)
        elif emb.ndim == hash_long.ndim:
            emb_flat = emb.reshape(n_rows, -1)
        else:
            raise ValueError(
                f"unexpected embedding output shape {tuple(emb.shape)}"
            )
        expected_cols = self.n_hash_cols * self.head_dim
        if emb_flat.shape[-1] != expected_cols:
            raise ValueError(
                f"embedding flattened width {emb_flat.shape[-1]} does not "
                f"match {expected_cols}"
            )

        if emb_flat.dtype != self.wkv.weight.dtype:
            emb_flat = emb_flat.to(self.wkv.weight.dtype)
        kv = self.wkv(emb_flat)
        key, value = kv.split(
            [self.hc_mult * self.dim, self.dim], dim=-1
        )
        key = key.float().unflatten(
            -1, (self.hc_mult, self.dim)
        )
        weight = self.q_weight.float() * self.k_weight.float()
        h = x_rows.float()
        eps = self.eps

        rstd = torch.rsqrt(
            h.square().mean(-1) + eps
        ) * torch.rsqrt(key.square().mean(-1) + eps)
        dot = (
            (h * weight * key).sum(-1)
            * rstd
            * (self.dim ** -0.5)
        )
        gate = torch.sigmoid(
            torch.copysign(
                dot.abs().clamp_min(self.clamp_value).sqrt(), dot
            )
        )
        if token_mask_rows is not None:
            mask = torch.as_tensor(
                token_mask_rows,
                device=x_rows.device,
                dtype=torch.bool,
            )
            if mask.ndim == 1:
                mask_false = (~mask).unsqueeze(-1)
            elif mask.ndim == 2 and mask.shape == (
                n_rows,
                self.hc_mult,
            ):
                mask_false = ~mask
            elif mask.numel() == n_rows:
                mask_false = (
                    ~mask.reshape(n_rows)
                ).unsqueeze(-1)
            else:
                raise ValueError(
                    f"token_mask shape {tuple(mask.shape)} incompatible "
                    f"with {n_rows} rows and hc_mult={self.hc_mult}"
                )
            gate = gate.masked_fill(mask_false, 0)

        out = (
            h
            + gate.unsqueeze(-1)
            * value.float().unsqueeze(-2)
        ).to(x_rows.dtype)
        return out

    @staticmethod
    def _prepare_masks_1d(
        mask: torch.Tensor | None,
        total_rows: int,
        device: torch.device,
        name: str,
    ) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        m = torch.as_tensor(
            mask, device=device, dtype=torch.bool
        ).reshape(-1)
        if m.numel() != total_rows:
            raise ValueError(
                f"{name} must have {total_rows} elements, got {m.numel()}"
            )
        return m

    def _combine_exact_token_mask(
        self,
        token_mask: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        exact_rows: int,
        device: torch.device,
        *,
        is_4d: bool = False,
        batch_size: int | None = None,
    ) -> Optional[torch.Tensor]:
        if is_4d:
            assert batch_size is not None
            tm = None
            if token_mask is not None:
                t = torch.as_tensor(
                    token_mask, device=device, dtype=torch.bool
                )
                if t.ndim == 1:
                    if t.numel() != exact_rows + (token_mask.numel() - token_mask.numel()):
                        pass
                if t.ndim == 1:
                    # 1D masks are shared across batch and sliced along rows.
                    if t.numel() != exact_rows and t.shape[0] != exact_rows:
                        # full mask passed; caller slices later
                        pass
                tm = t
            im = None
            if image_mask is not None:
                im_t = torch.as_tensor(
                    image_mask, device=device, dtype=torch.bool
                )
                im = ~im_t
            if tm is None:
                return im
            if im is None:
                return tm
            return tm & im

        tm = token_mask
        im = None if image_mask is None else ~image_mask
        if tm is None:
            return im
        if im is None:
            return tm
        return tm & im

    def _forward_single_batch(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor | None,
        layout: PackedLayout | None,
        token_mask: torch.Tensor | None,
        image_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        device = x.device
        if x.ndim == 3:
            m_rows, hc, dim = x.shape
            if hc != self.hc_mult or dim != self.dim:
                raise ValueError(
                    f"x trailing shape {(hc, dim)} does not match "
                    f"({self.hc_mult}, {self.dim})"
                )
            if layout is None:
                if m_rows == 0:
                    return x
                if hash_ids is None:
                    return x
                if hash_ids.shape[0] != m_rows:
                    raise ValueError(
                        f"hash_ids rows {hash_ids.shape[0]} != {m_rows}"
                    )
                tm = self._prepare_masks_1d(
                    token_mask, m_rows, device, "token_mask"
                )
                im = self._prepare_masks_1d(
                    image_mask, m_rows, device, "image_mask"
                )
                if tm is not None and im is not None:
                    tm = tm & (~im)
                elif im is not None:
                    tm = ~im
                return self._apply_engram_rows(
                    x, hash_ids, tm
                )

            if m_rows != layout.total_rows:
                raise ValueError(
                    f"x rows {m_rows} != layout.total_rows "
                    f"{layout.total_rows}"
                )
            exact_rows = layout.exact_rows
            if exact_rows == 0:
                return x

            tm_full = self._prepare_masks_1d(
                token_mask, m_rows, device, "token_mask"
            )
            im_full = self._prepare_masks_1d(
                image_mask, m_rows, device, "image_mask"
            )
            tm_exact = None
            if tm_full is not None:
                tm_exact = tm_full[:exact_rows]
            if im_full is not None:
                im_exact_inv = ~im_full[:exact_rows]
                tm_exact = (
                    im_exact_inv
                    if tm_exact is None
                    else tm_exact & im_exact_inv
                )

            if hash_ids is None:
                raise ValueError(
                    "hash_ids is required when layout.exact_rows > 0"
                )
            if hash_ids.shape[0] != m_rows:
                raise ValueError(
                    f"hash_ids rows {hash_ids.shape[0]} != {m_rows}"
                )
            x_exact = x[:exact_rows].contiguous()
            hash_exact = hash_ids[:exact_rows].contiguous()
            out_exact = self._apply_engram_rows(
                x_exact, hash_exact, tm_exact
            )
            if layout.draft_rows == 0:
                return out_exact
            return torch.cat(
                [out_exact, x[exact_rows:]], dim=0
            )

        if x.ndim == 4:
            batch_size, m_rows, hc, dim = x.shape
            if hc != self.hc_mult or dim != self.dim:
                raise ValueError(
                    f"x trailing shape {(hc, dim)} does not match "
                    f"({self.hc_mult}, {self.dim})"
                )
            if m_rows == 0:
                return x

            def _expand_mask_for_batch(
                mask: torch.Tensor | None, name: str
            ) -> Optional[torch.Tensor]:
                if mask is None:
                    return None
                m = torch.as_tensor(
                    mask, device=device, dtype=torch.bool
                )
                if m.ndim == 1:
                    if m.numel() != m_rows:
                        raise ValueError(
                            f"{name} must have {m_rows} elements, got "
                            f"{m.numel()}"
                        )
                    return m.unsqueeze(0).expand(
                        batch_size, m_rows
                    )
                if m.ndim == 2 and m.shape == (
                    batch_size,
                    m_rows,
                ):
                    return m
                raise ValueError(
                    f"{name} shape {tuple(m.shape)} incompatible with "
                    f"batch={batch_size}, rows={m_rows}"
                )

            tm_b = _expand_mask_for_batch(token_mask, "token_mask")
            im_b = _expand_mask_for_batch(image_mask, "image_mask")

            if layout is None:
                if hash_ids is None:
                    return x
                if hash_ids.shape[:2] != (batch_size, m_rows):
                    raise ValueError(
                        "hash_ids leading shape must match x batch/rows"
                    )
                tm = tm_b
                if im_b is not None:
                    tm = (
                        ~im_b
                        if tm is None
                        else tm & (~im_b)
                    )
                tm_flat = (
                    tm.reshape(-1) if tm is not None else None
                )
                x_flat = x.reshape(
                    batch_size * m_rows, hc, dim
                )
                hash_flat = hash_ids.reshape(
                    batch_size * m_rows, -1
                )
                out_flat = self._apply_engram_rows(
                    x_flat, hash_flat, tm_flat
                )
                return out_flat.reshape(
                    batch_size, m_rows, hc, dim
                )

            if m_rows != layout.total_rows:
                raise ValueError(
                    f"x rows {m_rows} != layout.total_rows "
                    f"{layout.total_rows}"
                )
            exact_rows = layout.exact_rows
            if exact_rows == 0:
                return x
            if hash_ids is None:
                raise ValueError(
                    "hash_ids is required when layout.exact_rows > 0"
                )
            if hash_ids.shape[:2] != (batch_size, m_rows):
                raise ValueError(
                    "hash_ids leading shape must match x batch/rows"
                )
            tm_exact = (
                tm_b[:, :exact_rows] if tm_b is not None else None
            )
            if im_b is not None:
                im_inv = ~im_b[:, :exact_rows]
                tm_exact = (
                    im_inv
                    if tm_exact is None
                    else tm_exact & im_inv
                )
            x_exact = x[:, :exact_rows].contiguous()
            hash_exact = hash_ids[:, :exact_rows].contiguous()
            x_exact_flat = x_exact.reshape(
                batch_size * exact_rows, hc, dim
            )
            hash_exact_flat = hash_exact.reshape(
                batch_size * exact_rows, -1
            )
            tm_flat = (
                tm_exact.reshape(-1)
                if tm_exact is not None
                else None
            )
            out_exact_flat = self._apply_engram_rows(
                x_exact_flat, hash_exact_flat, tm_flat
            )
            out_exact = out_exact_flat.reshape(
                batch_size, exact_rows, hc, dim
            )
            if layout.draft_rows == 0:
                return out_exact
            return torch.cat(
                [out_exact, x[:, exact_rows:]], dim=1
            )

        raise ValueError(
            "Engram x must be [M, hc_mult, dim] or "
            f"[B, M, hc_mult, dim], got shape {tuple(x.shape)}"
        )

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor | None = None,
        layout: PackedLayout | None = None,
        *,
        token_mask: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim not in (3, 4):
            raise ValueError(
                "Engram x must be [M, hc_mult, dim] or "
                f"[B, M, hc_mult, dim], got {tuple(x.shape)}"
            )
        if x.ndim == 3:
            return self._forward_single_batch(
                x, hash_ids, layout, token_mask, image_mask
            )

        batch_size = x.shape[0]
        outputs = []
        for b in range(batch_size):
            h_b = (
                hash_ids[b] if hash_ids is not None else None
            )
            if token_mask is not None:
                if token_mask.ndim >= 1 and token_mask.shape[0] == batch_size:
                    tm_b = token_mask[b]
                else:
                    tm_b = token_mask
            else:
                tm_b = None
            if image_mask is not None:
                if image_mask.ndim >= 1 and image_mask.shape[0] == batch_size:
                    im_b = image_mask[b]
                else:
                    im_b = image_mask
            else:
                im_b = None
            outputs.append(
                self._forward_single_batch(
                    x[b], h_b, layout, tm_b, im_b
                )
            )
        if not outputs:
            return x
        return torch.stack(outputs, dim=0)


# ---------------------------------------------------------------------------
# SwiGLU expert and packed one-pass verification harness
# ---------------------------------------------------------------------------


class DSV41SwiGLUExpert(nn.Module):
    """DeepSeek-V4.1 SwiGLU FFN with training clamp limits.

    The up branch is clamped to ``[-swiglu_limit, swiglu_limit]`` and the gate
    branch is clamped above at ``swiglu_limit`` in fp32, matching the reference
    Expert implementation.
    """

    def __init__(
        self,
        dim: int,
        inter_dim: int,
        *,
        swiglu_limit: float = 0.0,
        dtype: torch.dtype | None = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.inter_dim = int(inter_dim)
        self.swiglu_limit = float(swiglu_limit)
        param_dtype = (
            dtype if dtype is not None else torch.float32
        )
        self.w1 = nn.Linear(
            self.dim,
            self.inter_dim,
            bias=False,
            dtype=param_dtype,
            device=device,
        )
        self.w2 = nn.Linear(
            self.inter_dim,
            self.dim,
            bias=False,
            dtype=param_dtype,
            device=device,
        )
        self.w3 = nn.Linear(
            self.dim,
            self.inter_dim,
            bias=False,
            dtype=param_dtype,
            device=device,
        )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(
                up,
                min=-self.swiglu_limit,
                max=self.swiglu_limit,
            )
            gate = torch.clamp(
                gate, max=self.swiglu_limit
            )
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))


class DSV41OnePassLayerHarness(nn.Module):
    """End-to-end packed one-pass layer block for 0-ULP verification.

    Composes fixed-row Engram, row-selective MLA LoRA, the packed mixed-topk
    router, and tiny SwiGLU routed/shared experts with ``swiglu_limit`` from
    the config. Exact ``V`` and ``P'`` rows are processed on a contiguous exact
    branch through every submodule; draft rows go through a separate branch.
    For 3D ``[M, hc_mult, dim]`` residuals, Engram writes into the multi-copy
    stream, the copy-mean hidden state feeds MLA/router/MoE, and the MLA/MoE
    updates are broadcast back across the ``hc_mult`` copies.
    """

    def __init__(
        self,
        cfg: DSV41OnePassConfig,
        *,
        engram_num_embeddings: int = 1024,
        expert_hidden_size: int | None = None,
        dtype: torch.dtype | None = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = cfg.hidden_size
        self.hc_mult = cfg.hc_mult
        self.top_k = cfg.num_experts_per_tok

        self.engram = DSV41EngramGate(
            dim=cfg.hidden_size,
            hc_mult=cfg.hc_mult,
            n_heads=cfg.engram_n_heads,
            head_dim=cfg.engram_head_dim,
            max_ngram_size=cfg.engram_max_ngram_size,
            num_embeddings=engram_num_embeddings,
            eps=cfg.rms_norm_eps,
            dtype=dtype,
            device=device,
        )
        self.mla = DSV41MLALoRA.from_config(
            cfg, dtype=dtype, device=device
        )
        self.router = DSV41PVDMixedTopKRouter.from_config(
            cfg, dtype=dtype, device=device
        )

        if expert_hidden_size is None:
            expert_hidden_size = min(
                int(cfg.moe_intermediate_size), 16
            )
        self.expert_hidden_size = int(expert_hidden_size)
        expert_dtype = dtype if dtype is not None else torch.float32

        self.routed_experts = nn.ModuleList(
            [
                DSV41SwiGLUExpert(
                    cfg.hidden_size,
                    self.expert_hidden_size,
                    swiglu_limit=cfg.swiglu_limit,
                    dtype=expert_dtype,
                    device=device,
                )
                for _ in range(cfg.n_routed_experts)
            ]
        )
        self.shared_expert = DSV41SwiGLUExpert(
            cfg.hidden_size,
            self.expert_hidden_size,
            swiglu_limit=cfg.swiglu_limit,
            dtype=expert_dtype,
            device=device,
        )

    @property
    def experts(self) -> nn.ModuleList:
        return self.routed_experts

    @property
    def shared_experts(self) -> DSV41SwiGLUExpert:
        return self.shared_expert

    def _moe_rows(
        self,
        x_rows: torch.Tensor,
        weights_rows: torch.Tensor,
        idx_rows: torch.Tensor,
    ) -> torch.Tensor:
        n_rows = x_rows.shape[0]
        if n_rows == 0:
            return x_rows
        y = torch.zeros_like(x_rows, dtype=torch.float32)

        if idx_rows.numel() > 0:
            valid_ids = idx_rows[idx_rows >= 0]
            if valid_ids.numel() > 0:
                unique_ids = torch.unique(valid_ids)
                for expert_id_t in unique_ids.tolist():
                    expert_id = int(expert_id_t)
                    if (
                        expert_id < 0
                        or expert_id >= len(self.routed_experts)
                    ):
                        continue
                    positions = idx_rows == expert_id
                    rows, slots = torch.nonzero(
                        positions, as_tuple=True
                    )
                    if rows.numel() == 0:
                        continue
                    w = weights_rows[rows, slots].unsqueeze(-1)
                    out = self.routed_experts[expert_id](
                        x_rows[rows], w
                    )
                    y[rows] += out

        y += self.shared_expert(x_rows)
        return y.type_as(x_rows)

    def _engram_collapse(
        self,
        x_rows: torch.Tensor,
        hash_rows: torch.Tensor | None,
        token_mask_rows: torch.Tensor | None,
        image_mask_rows: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if x_rows.ndim == 2:
            if hash_rows is None:
                return x_rows, None
            n_rows = x_rows.shape[0]
            if n_rows == 0:
                return x_rows, None
            x3 = (
                x_rows.unsqueeze(1)
                .expand(n_rows, self.hc_mult, self.hidden_size)
                .contiguous()
            )
            eng_out = self.engram(
                x3,
                hash_rows,
                layout=None,
                token_mask=token_mask_rows,
                image_mask=image_mask_rows,
            )
            h = eng_out.float().mean(dim=1).to(x3.dtype)
            return h, None

        n_rows = x_rows.shape[0]
        if hash_rows is None:
            eng_out = x_rows
        else:
            eng_out = self.engram(
                x_rows,
                hash_rows,
                layout=None,
                token_mask=token_mask_rows,
                image_mask=image_mask_rows,
            )
        h = eng_out.float().mean(dim=1).to(eng_out.dtype)
        return h, eng_out

    def _forward_single(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor | None,
        layout: PackedLayout,
        *,
        token_mask: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        draft_mode: str,
        draft_topk: int,
        pool_bias: float,
        min_retained_mass: float,
        use_triton: bool,
        lora_enabled: bool,
        include_pending_in_pool: bool,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if x.ndim not in (2, 3):
            raise ValueError(
                f"harness x must be [M, dim] or [M, hc, dim], "
                f"got {tuple(x.shape)}"
            )
        if x.ndim == 3 and (
            x.shape[1] != self.hc_mult
            or x.shape[2] != self.hidden_size
        ):
            raise ValueError(
                f"x trailing shape {tuple(x.shape[1:])} does not match "
                f"({self.hc_mult}, {self.hidden_size})"
            )
        if x.ndim == 2 and x.shape[1] != self.hidden_size:
            raise ValueError(
                f"x hidden dim {x.shape[1]} != {self.hidden_size}"
            )

        m_rows = x.shape[0]
        if m_rows != layout.total_rows:
            raise ValueError(
                f"x rows {m_rows} != layout.total_rows "
                f"{layout.total_rows}"
            )

        device = x.device
        total_rows = layout.total_rows
        exact_rows = layout.exact_rows
        draft_rows = layout.draft_rows

        tm_flat = None
        if token_mask is not None:
            tm_flat = torch.as_tensor(
                token_mask, device=device, dtype=torch.bool
            ).reshape(-1)
            if tm_flat.numel() != total_rows:
                raise ValueError(
                    f"token_mask must have {total_rows} elements, got "
                    f"{tm_flat.numel()}"
                )
        im_flat = None
        if image_mask is not None:
            im_flat = torch.as_tensor(
                image_mask, device=device, dtype=torch.bool
            ).reshape(-1)
            if im_flat.numel() != total_rows:
                raise ValueError(
                    f"image_mask must have {total_rows} elements, got "
                    f"{im_flat.numel()}"
                )

        h_exact = None
        res_exact = None
        attn_exact = None
        moe_exact = None
        eng3_exact = None
        x_exact_rows = None

        if exact_rows > 0:
            x_exact_rows = x[:exact_rows].contiguous()
            hash_exact = (
                hash_ids[:exact_rows].contiguous()
                if hash_ids is not None
                else None
            )
            tm_exact = (
                tm_flat[:exact_rows]
                if tm_flat is not None
                else None
            )
            im_exact = (
                im_flat[:exact_rows]
                if im_flat is not None
                else None
            )
            h_exact, eng3_exact = self._engram_collapse(
                x_exact_rows,
                hash_exact,
                tm_exact,
                im_exact,
            )
            attn_exact = self.mla(
                h_exact, layout=None, lora_enabled=False
            )
            res_exact = h_exact + attn_exact

        h_draft = None
        res_draft = None
        attn_draft = None
        moe_draft = None
        x_draft_rows = None

        if draft_rows > 0:
            x_draft_rows = x[exact_rows:].contiguous()
            # Engram zero-masking: no lookup or gate update on draft rows.
            if x_draft_rows.ndim == 2:
                h_draft = x_draft_rows
            else:
                h_draft = x_draft_rows.float().mean(
                    dim=1
                ).to(x_draft_rows.dtype)
            attn_draft = self.mla(
                h_draft, layout=None, lora_enabled=lora_enabled
            )
            res_draft = h_draft + attn_draft

        if exact_rows > 0 and draft_rows > 0:
            res_all = torch.cat(
                [res_exact, res_draft], dim=0
            )
        elif exact_rows > 0:
            res_all = res_exact
        elif draft_rows > 0:
            res_all = res_draft
        else:
            # Empty packed tensor.
            weight_width = max(self.top_k, int(draft_topk))
            weights = torch.empty(
                (0, weight_width),
                dtype=torch.float32,
                device=device,
            )
            indices = torch.empty(
                (0, weight_width),
                dtype=torch.int64,
                device=device,
            )
            aux = {
                "weights": weights,
                "indices": indices,
                "layout": layout,
            }
            return torch.empty_like(x), aux

        weights_all, indices_all = self.router(
            res_all,
            layout,
            draft_mode=draft_mode,
            draft_topk=int(draft_topk),
            pool_bias=float(pool_bias),
            min_retained_mass=float(min_retained_mass),
            use_triton=bool(use_triton),
            image_mask=im_flat,
            include_pending_in_pool=bool(
                include_pending_in_pool
            ),
        )

        if exact_rows > 0:
            w_exact = weights_all[:exact_rows]
            i_exact = indices_all[:exact_rows]
            moe_exact = self._moe_rows(
                res_exact, w_exact, i_exact
            )
        if draft_rows > 0:
            w_draft = weights_all[exact_rows:]
            i_draft = indices_all[exact_rows:]
            moe_draft = self._moe_rows(
                res_draft, w_draft, i_draft
            )

        if x.ndim == 2:
            out_exact = (
                res_exact + moe_exact
                if exact_rows > 0
                else None
            )
            out_draft = (
                res_draft + moe_draft
                if draft_rows > 0
                else None
            )
            if out_exact is None:
                out = out_draft
            elif out_draft is None:
                out = out_exact
            else:
                out = torch.cat(
                    [out_exact, out_draft], dim=0
                )
        else:
            out_exact = (
                eng3_exact
                + (attn_exact + moe_exact).unsqueeze(1)
                if exact_rows > 0
                else None
            )
            out_draft = (
                x_draft_rows
                + (attn_draft + moe_draft).unsqueeze(1)
                if draft_rows > 0
                else None
            )
            if out_exact is None:
                out = out_draft
            elif out_draft is None:
                out = out_exact
            else:
                out = torch.cat(
                    [out_exact, out_draft], dim=0
                )

        aux = {
            "weights": weights_all,
            "indices": indices_all,
            "layout": layout,
        }
        return out, aux

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor | None = None,
        layout: PackedLayout | None = None,
        *,
        token_mask: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        draft_mode: str = "verifier_pool",
        draft_topk: int | None = None,
        pool_bias: float = 1.0,
        min_retained_mass: float = 0.0,
        use_triton: bool = False,
        lora_enabled: bool = True,
        include_pending_in_pool: bool = False,
        return_aux: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, Any]]:
        if draft_topk is None:
            draft_topk = self.top_k
        draft_topk = int(draft_topk)

        if layout is None:
            if x.ndim == 4:
                m_rows = x.shape[1]
            else:
                m_rows = x.shape[0]
            layout = PackedLayout(m_rows, 0, 0)

        if x.ndim == 4:
            batch_size = x.shape[0]
            outputs = []
            aux_list = []
            for b in range(batch_size):
                h_b = (
                    hash_ids[b]
                    if hash_ids is not None
                    else None
                )
                if token_mask is not None and token_mask.ndim > 1:
                    tm_b = token_mask[b]
                else:
                    tm_b = token_mask
                if image_mask is not None and image_mask.ndim > 1:
                    im_b = image_mask[b]
                else:
                    im_b = image_mask
                out_b, aux_b = self._forward_single(
                    x[b],
                    h_b,
                    layout,
                    token_mask=tm_b,
                    image_mask=im_b,
                    draft_mode=draft_mode,
                    draft_topk=draft_topk,
                    pool_bias=pool_bias,
                    min_retained_mass=min_retained_mass,
                    use_triton=use_triton,
                    lora_enabled=lora_enabled,
                    include_pending_in_pool=include_pending_in_pool,
                )
                outputs.append(out_b)
                aux_list.append(aux_b)
            out = torch.stack(outputs, dim=0)
            if not return_aux:
                return out
            aux = {
                "weights": torch.stack(
                    [a["weights"] for a in aux_list], dim=0
                ),
                "indices": torch.stack(
                    [a["indices"] for a in aux_list], dim=0
                ),
                "layout": layout,
            }
            return out, aux

        out, aux = self._forward_single(
            x,
            hash_ids,
            layout,
            token_mask=token_mask,
            image_mask=image_mask,
            draft_mode=draft_mode,
            draft_topk=draft_topk,
            pool_bias=pool_bias,
            min_retained_mass=min_retained_mass,
            use_triton=use_triton,
            lora_enabled=lora_enabled,
            include_pending_in_pool=include_pending_in_pool,
        )
        if return_aux:
            return out, aux
        return out


# ---------------------------------------------------------------------------
# Smoke runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    smoke_cfg = DSV41OnePassConfig(
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=16,
        o_lora_rank=8,
        o_groups=2,
        n_routed_experts=8,
        num_experts_per_tok=4,
        moe_intermediate_size=8,
        swiglu_limit=10.0,
        lora_rank=8,
        lora_alpha=16.0,
        lora_deploy_rank=4,
        hc_mult=4,
        engram_n_heads=2,
        engram_head_dim=4,
        engram_max_ngram_size=3,
    )
    harness = DSV41OnePassLayerHarness(
        smoke_cfg, engram_num_embeddings=64
    )
    layout = PackedLayout(
        verify_rows=2, pending_rows=1, draft_rows=3
    )
    total = layout.total_rows
    x = torch.randn(total, smoke_cfg.hc_mult, smoke_cfg.hidden_size)
    hash_ids = torch.randint(
        0, 64, (total, smoke_cfg.engram_hash_cols)
    )

    out_a = harness(
        x,
        hash_ids,
        layout,
        draft_mode="verifier_pool",
        draft_topk=smoke_cfg.num_experts_per_tok,
    )
    x_b = x.clone()
    x_b[layout.exact_rows:] = torch.randn_like(
        x_b[layout.exact_rows:]
    )
    hash_b = hash_ids.clone()
    hash_b[layout.exact_rows:] = 0
    out_b = harness(
        x_b,
        hash_b,
        layout,
        draft_mode="verifier_pool",
        draft_topk=smoke_cfg.num_experts_per_tok,
    )
    assert torch.equal(
        out_a[:layout.exact_rows], out_b[:layout.exact_rows]
    ), "exact prefix must be bit-identical under draft perturbation"

    layout_zero = PackedLayout(
        verify_rows=2, pending_rows=1, draft_rows=0
    )
    out_zero = harness(
        x[:layout_zero.total_rows],
        hash_ids[:layout_zero.total_rows],
        layout_zero,
        draft_mode="verifier_pool",
        draft_topk=smoke_cfg.num_experts_per_tok,
    )
    assert torch.equal(
        out_zero, out_a[:layout_zero.total_rows]
    ), "exact prefix must match a zero-draft run bit-for-bit"

    compressed = harness.mla.compress_to_rank(
        smoke_cfg.lora_deploy_rank
    )
    assert compressed.wq_a.rank == smoke_cfg.lora_deploy_rank

    print("dsv41_onepass_lora smoke OK")
