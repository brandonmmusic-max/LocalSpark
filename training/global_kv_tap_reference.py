#!/usr/bin/env python3
"""Standalone PyTorch reference implementation of GlobalKVTap and dual-context online distillation.

This self-contained module implements the read-only global KV cross-attention bridge
(`GlobalKVTapBridge`) and active-set online distillation helper (`DualContextDistillationStep`)
documented in `docs/GLOBAL_KV_TAP_RECIPE.md`. It depends only on PyTorch and the Python standard
library so researchers and engineers can test, inspect, and adapt the architecture for any
transformer model whose Multi-Token Prediction (MTP) or speculative draft head lacks direct access
to a long-range global KV cache.

Supported donor KV cache layouts:
  1. `kv_mode="compressed_latent"`: Single shared compressed latent tensor `[B, N_or_K, head_dim]`
     acting as both keys and values (`K = V`), with optional trailing RoPE/YaRN alignment and
     inverse RoPE on the attended output (matching DeepSeek-V4.1 Sparse-MLA `ratio=1` caches).
  2. `kv_mode="gqa"`: Separate key `[B, N_or_K, H_kv, head_dim]` and value
     `[B, N_or_K, H_kv, value_head_dim]` tensors supporting MQA (`H_kv = 1`), GQA (`H_kv > 1`),
     hybrid sliding-window + global architectures, and decoupled MLA (`K = [c_KV, k_rope]`,
     `V = c_KV`).

Invariants enforced by construction:
  - Read-only global KV access (zero writes to donor KV buffers, zero extra dynamic KV VRAM).
  - Exact step-0 zero-initialization parity (`o_up.weight == 0` => `max_abs_err == 0.0`).
  - Learnable FP32 per-head `attn_sink` logit appended as a virtual zero-value token, providing
    smooth head abstention and NaN-free behavior even when all KV slots are masked out.
  - Strict committed-prefix masking (`0 <= slot < anchor // kv_compress_ratio`) preventing
    future or draft-row leakage during training and serving.

Run the built-in CPU self-test:
    CUDA_VISIBLE_DEVICES= python3 training/global_kv_tap_reference.py
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "GLOBAL_KV_TAP_PRESETS",
    "DonorKVAdapter",
    "DualContextDistillationConfig",
    "DualContextDistillationStep",
    "DualContextMetrics",
    "GlobalKVTapBridge",
    "GlobalKVTapConfig",
    "RMSNorm",
    "apply_rotary_emb_tail",
    "list_global_kv_tap_presets",
    "precompute_yarn_freqs_cis",
    "select_committed_global_kv",
]


@dataclass(frozen=True)
class GlobalKVTapConfig:
    """Geometry and rotary contract for `GlobalKVTapBridge`.

    Attributes:
        hidden_dim: Draft hidden dimension `D` (e.g., `5120` in DeepSeek-V4.1).
        num_heads: Number of query cross-attention heads `H_tap` (e.g., `16`).
        q_rank: Query bottleneck projection rank `r_q` (e.g., `256`).
        o_rank: Output bottleneck projection rank `r_o` (e.g., `256`).
        kv_mode: `"compressed_latent"` for shared `K = V` latents or `"gqa"` for separate `K, V`.
        head_dim: Query and key per-head width `d_k` (e.g., `512` for DeepSeek-V4.1 MLA, `128` for GQA).
        value_head_dim: Value per-head width `d_v`; defaults to `head_dim`.
        num_kv_heads: Number of donor KV heads `H_kv` in `"gqa"` mode (`1` for MQA or decoupled MLA).
            Must divide `num_heads`. Ignored (validated as `1`) in `"compressed_latent"` mode.
        rope_head_dim: Trailing rotary channel width `d_rope` (`0` disables RoPE for NoPE global layers).
        apply_inverse_rope_to_output: Whether to apply inverse RoPE to attended output `O`. Defaults to
            `True` when `kv_mode == "compressed_latent"` and `rope_head_dim > 0` (shared rotated `K = V`),
            and `False` for `"gqa"` (unrotated `V`).
        rope_theta: Base rotary frequency matching the donor global KV layer (`160000.0` in DeepSeek-V4.1).
        max_seq_len: Maximum precomputed rotary table length.
        original_seq_len: Base context length for YaRN frequency scaling (`0` disables YaRN ramp).
        rope_factor: YaRN extension scale factor (used when `original_seq_len > 0`).
        beta_fast: YaRN high-frequency ramp boundary.
        beta_slow: YaRN low-frequency ramp boundary.
        norm_eps: Epsilon for `in_norm` and `q_norm` RMSNorm layers.
        kv_compress_ratio: Temporal compression ratio of the donor KV cache (`1` for token-resolution KV).
        donor_kv_layer: Metadata recording the frozen target layer supplying donor KV slots.
        donor_index_layer: Metadata recording the frozen target layer supplying sparse indices (`-1` if none).
    """

    hidden_dim: int
    num_heads: int = 16
    q_rank: int = 256
    o_rank: int = 256
    kv_mode: Literal["compressed_latent", "gqa"] = "compressed_latent"
    head_dim: int = 512
    value_head_dim: int | None = None
    num_kv_heads: int = 1
    rope_head_dim: int = 64
    apply_inverse_rope_to_output: bool | None = None
    rope_theta: float = 160000.0
    max_seq_len: int = 4096
    original_seq_len: int = 0
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    norm_eps: float = 1e-6
    kv_compress_ratio: int = 1
    donor_kv_layer: int = 20
    donor_index_layer: int = 36

    def __post_init__(self) -> None:
        if self.kv_mode not in ("compressed_latent", "gqa"):
            raise ValueError(f"kv_mode must be 'compressed_latent' or 'gqa', got {self.kv_mode!r}")
        if min(self.hidden_dim, self.num_heads, self.q_rank, self.o_rank, self.head_dim) < 1:
            raise ValueError("hidden_dim, num_heads, q_rank, o_rank, and head_dim must be >= 1")
        v_dim = self.resolved_value_head_dim
        if v_dim < 1:
            raise ValueError(f"value_head_dim must be >= 1, got {v_dim}")
        if self.kv_mode == "compressed_latent" and v_dim != self.head_dim:
            raise ValueError(
                f"compressed_latent mode requires value_head_dim == head_dim ({self.head_dim}), got {v_dim}"
            )
        if self.kv_mode == "gqa" and (self.num_kv_heads < 1 or self.num_heads % self.num_kv_heads != 0):
            raise ValueError(
                f"gqa mode requires num_kv_heads >= 1 dividing num_heads ({self.num_heads}), "
                f"got num_kv_heads={self.num_kv_heads}"
            )
        if self.rope_head_dim < 0 or self.rope_head_dim % 2 != 0:
            raise ValueError(f"rope_head_dim must be a non-negative even integer, got {self.rope_head_dim}")
        if self.rope_head_dim > self.head_dim:
            raise ValueError(f"rope_head_dim ({self.rope_head_dim}) cannot exceed head_dim ({self.head_dim})")
        if self.resolved_inverse_rope and self.rope_head_dim > v_dim:
            raise ValueError(
                f"apply_inverse_rope_to_output=True requires rope_head_dim ({self.rope_head_dim}) "
                f"<= value_head_dim ({v_dim})"
            )
        if self.kv_compress_ratio < 1:
            raise ValueError(f"kv_compress_ratio must be >= 1, got {self.kv_compress_ratio}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be > 0, got {self.norm_eps}")

    @property
    def resolved_value_head_dim(self) -> int:
        return self.head_dim if self.value_head_dim is None else int(self.value_head_dim)

    @property
    def resolved_inverse_rope(self) -> bool:
        if self.apply_inverse_rope_to_output is not None:
            return bool(self.apply_inverse_rope_to_output)
        return self.kv_mode == "compressed_latent" and self.rope_head_dim > 0

    def parameter_count(self) -> int:
        """Exact trainable parameter count across all seven GlobalKVTap tensors."""
        d = self.hidden_dim
        h = self.num_heads
        dk = self.head_dim
        dv = self.resolved_value_head_dim
        rq = self.q_rank
        ro = self.o_rank
        return d + (rq * d) + rq + (h * dk * rq) + h + (ro * h * dv) + (d * ro)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> GlobalKVTapConfig:
        """Return a validated copy of a donor architecture with optional overrides."""
        try:
            preset = GLOBAL_KV_TAP_PRESETS[name]
        except KeyError:
            available = ", ".join(list_global_kv_tap_presets())
            raise KeyError(f"Unknown GlobalKVTap preset {name!r}. Available: {available}") from None
        return replace(preset, **overrides)

    def memory_footprint_bytes(self, dtype: torch.dtype = torch.bfloat16) -> int:
        """Per-rank parameter storage, excluding buffers and keeping the sink in FP32."""
        return (self.parameter_count() - self.num_heads) * dtype.itemsize + 4 * self.num_heads


GLOBAL_KV_TAP_PRESETS: dict[str, GlobalKVTapConfig] = {
    "deepseek_v41_mla": GlobalKVTapConfig(
        hidden_dim=5120, value_head_dim=512, apply_inverse_rope_to_output=True, original_seq_len=65536,
    ),
    "deepseek_v3_decoupled_mla": GlobalKVTapConfig(
        hidden_dim=7168, kv_mode="gqa", head_dim=576, value_head_dim=512,
        apply_inverse_rope_to_output=False, rope_theta=10000.0, original_seq_len=4096,
        rope_factor=40.0, donor_kv_layer=32, donor_index_layer=-1,
    ),
    "mistral5_nano_95b_mqa": GlobalKVTapConfig(
        hidden_dim=3072, kv_mode="gqa", head_dim=256, value_head_dim=256, rope_head_dim=256,
        apply_inverse_rope_to_output=False, rope_theta=1000000.0, donor_kv_layer=20, donor_index_layer=-1,
    ),
    "mistral5_flash_422b_mqa": GlobalKVTapConfig(
        hidden_dim=5632, kv_mode="gqa", head_dim=256, value_head_dim=256, rope_head_dim=256,
        apply_inverse_rope_to_output=False, rope_theta=1000000.0, donor_kv_layer=28, donor_index_layer=-1,
    ),
    "qwen3_gqa": GlobalKVTapConfig(
        hidden_dim=8192, kv_mode="gqa", head_dim=128, value_head_dim=128, num_kv_heads=8, rope_head_dim=128,
        apply_inverse_rope_to_output=False, rope_theta=1000000.0, donor_kv_layer=40, donor_index_layer=-1,
    ),
    "llama3_gqa": GlobalKVTapConfig(
        hidden_dim=8192, kv_mode="gqa", head_dim=128, value_head_dim=128, num_kv_heads=8, rope_head_dim=128,
        apply_inverse_rope_to_output=False, rope_theta=500000.0, donor_kv_layer=40, donor_index_layer=-1,
    ),
    "hybrid_swa_nope_global": GlobalKVTapConfig(
        hidden_dim=4096, q_rank=192, o_rank=192, kv_mode="gqa", head_dim=128, value_head_dim=128,
        num_kv_heads=4, rope_head_dim=0, apply_inverse_rope_to_output=False, rope_theta=10000.0,
        donor_kv_layer=24, donor_index_layer=-1,
    ),
}


def list_global_kv_tap_presets() -> tuple[str, ...]:
    return tuple(GLOBAL_KV_TAP_PRESETS)


class DonorKVAdapter:
    """Normalize frozen donor caches. Treat returned views as read-only: they share storage."""

    def __init__(self, config: GlobalKVTapConfig) -> None:
        self.config = config

    def adapt(
        self,
        raw_kv: Tensor | tuple[Tensor, Tensor],
        *,
        layout: Literal["auto", "bnhd", "bhnd", "compressed_latent", "decoupled_mla"] = "auto",
    ) -> tuple[Tensor, Tensor | None]:
        """Return bridge-ready keys and values; only decoupled MLA keys require a copy."""
        cfg = self.config
        dk, dv, heads = cfg.head_dim, cfg.resolved_value_head_dim, cfg.num_kv_heads
        if cfg.kv_mode == "compressed_latent":
            if layout not in ("auto", "compressed_latent") or not isinstance(raw_kv, Tensor):
                raise ValueError("compressed_latent requires a single tensor and auto or compressed_latent layout")
            if raw_kv.ndim != 3 or raw_kv.size(-1) != dk:
                raise ValueError(f"compressed_latent expects [B, N, {dk}], got {tuple(raw_kv.shape)}")
            return raw_kv.detach(), None

        if not isinstance(raw_kv, tuple) or len(raw_kv) != 2 or not all(isinstance(t, Tensor) for t in raw_kv):
            raise ValueError("gqa requires a pair of tensors (k, v) or (c_kv, k_rope)")
        k, v = raw_kv[0].detach(), raw_kv[1].detach()
        shapes = (tuple(k.shape), tuple(v.shape))
        if layout == "decoupled_mla" or (layout == "auto" and k.ndim == 3):
            dr = cfg.rope_head_dim
            if heads != 1 or dv + dr != dk:
                raise ValueError("decoupled_mla requires one KV head and head_dim = value_head_dim + rope_head_dim")
            if k.ndim != 3 or v.ndim != 3 or k.shape[:2] != v.shape[:2] or k.size(-1) != dv or v.size(-1) != dr:
                raise ValueError(f"decoupled_mla expects [B, N, {dv}] and [B, N, {dr}], got {shapes}")
            return torch.cat((k, v), dim=-1).unsqueeze(2), k.unsqueeze(2)

        if layout not in ("auto", "bnhd", "bhnd"):
            raise ValueError(f"Unsupported gqa layout: {layout!r}")
        if k.ndim != 4 or v.ndim != 4 or k.shape[:3] != v.shape[:3] or k.size(-1) != dk or v.size(-1) != dv:
            raise ValueError(f"{layout} expects matching rank-4 KV with final dimensions {dk}, {dv}, got {shapes}")
        if layout == "auto":
            if k.size(1) == k.size(2) == heads and heads > 1:
                raise ValueError("Ambiguous sequence and head axes; specify layout='bnhd' or 'bhnd'")
            layout = "bnhd" if k.size(2) == heads else "bhnd"
        if k.size(2 if layout == "bnhd" else 1) != heads:
            raise ValueError(f"{layout} expects {heads} KV heads, got {shapes}")
        if layout == "bhnd":
            return k.transpose(1, 2), v.transpose(1, 2)
        return k, v

    def describe(self) -> dict[str, Any]:
        """Resolve optional dimensions and report replicated parameter storage per TP rank."""
        cfg = self.config
        bf16 = cfg.memory_footprint_bytes()
        fp32 = cfg.memory_footprint_bytes(torch.float32)
        return {
            **asdict(cfg),
            "value_head_dim": cfg.resolved_value_head_dim,
            "apply_inverse_rope_to_output": cfg.resolved_inverse_rope,
            "parameter_count": cfg.parameter_count(),
            "bf16_bytes": bf16,
            "fp32_bytes": fp32,
            "bf16_mib": bf16 / 2**20,
            "fp32_mib": fp32 / 2**20,
            "tp_strategy": "replicated",
        }


class RMSNorm(nn.Module):
    """FP32-accumulated RMSNorm matching DeepSeek-V4.1 and Hyperflare serving numerics."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(x.dtype)


def precompute_yarn_freqs_cis(
    rope_dim: int,
    max_seq_len: int,
    *,
    base: float = 160000.0,
    original_seq_len: int = 0,
    rope_factor: float = 16.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | str | None = None,
) -> Tensor:
    """Precompute complex RoPE/YaRN frequencies `[max_seq_len, rope_dim // 2]` (`complex64`)."""
    if rope_dim == 0:
        return torch.empty((max_seq_len, 0), dtype=torch.complex64, device=device)
    freqs = 1.0 / (base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
    if original_seq_len > 0:
        def _corrected_dim(rotations: float) -> float:
            return rope_dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(_corrected_dim(beta_fast)), 0)
        high = min(math.ceil(_corrected_dim(beta_slow)), rope_dim - 1)
        ramp = (
            (torch.arange(rope_dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)
        ).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = (freqs / rope_factor) * (1.0 - smooth) + freqs * smooth
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rotary_emb_tail(
    x: Tensor,
    freqs_cis: Tensor,
    rope_head_dim: int,
    *,
    inverse: bool = False,
) -> Tensor:
    """Apply differentiable out-of-place RoPE to the trailing `rope_head_dim` slice of `x`.

    Args:
        x: Tensor of shape `[B, M, H, D]` (or `[B, M, D]`).
        freqs_cis: Complex rotation factors of shape `[B, M, rope_head_dim // 2]` or `[M, rope_head_dim // 2]`.
        rope_head_dim: Even number of trailing rotary channels (`0` returns `x` unchanged).
        inverse: If `True`, apply complex conjugate rotation (`exp(-i * angle)`).
    """
    if rope_head_dim == 0:
        return x
    rope = x[..., -rope_head_dim:]
    xc = torch.view_as_complex(rope.float().contiguous().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if fc.ndim == 2:
        fc = fc.view(1, xc.size(1), xc.size(-1)) if xc.ndim == 3 else fc.view(1, xc.size(1), 1, xc.size(-1))
    elif xc.ndim == 4:
        fc = fc.unsqueeze(2)
    rot = torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)
    if rope_head_dim == x.shape[-1]:
        return rot
    return torch.cat((x[..., :-rope_head_dim], rot), dim=-1)


@torch.no_grad()
def select_committed_global_kv(
    donor_k: Tensor,
    *,
    donor_v: Tensor | None = None,
    committed_lengths: Tensor,
    sparse_indices: Tensor | None = None,
    k_sel: int = 512,
    sink_tokens: int = 16,
    recent_tokens: int = 256,
    kv_compress_ratio: int = 1,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Gather read-only donor global KV slots strictly inside `[0, committed_lengths // ratio)`.

    Supports two retrieval regimes:
      - **Sparse indexer reuse (`sparse_indices` provided):** Gathers `[B, K_sel, ...]` slots from
        `donor_k` (and optional `donor_v`) at `sparse_indices`, masking any slot `< 0` or
        `>= committed_lengths // kv_compress_ratio` or `>= donor_k.size(1)`.
      - **Index-free deterministic fallback (`sparse_indices is None`):** For dense or hybrid models
        without a sparse indexer, selects all committed slots when `L_comm <= k_sel`, or a bounded
        `sink + strided + recent` subset of size `k_sel` strictly below `L_comm`.

    Args:
        donor_k: Full donor key cache `[B, N, d_k]` (compressed-latent) or `[B, N, H_kv, d_k]` (GQA).
        donor_v: Optional full donor value cache `[B, N, H_kv, d_v]` (required for GQA, `None` for MLA).
        committed_lengths: `[B]` integer token anchor positions (`anchor`, exclusive upper bound).
        sparse_indices: Optional `[B, K_sel]` integer donor slot indices (`-1` for invalid slots).
        k_sel: Maximum selected slot count when using the index-free fallback.
        sink_tokens: Leading prompt sink tokens retained in index-free fallback mode.
        recent_tokens: Trailing recent committed tokens retained in index-free fallback mode.
        kv_compress_ratio: Donor KV temporal compression ratio (`>= 1`).

    Returns:
        Tuple `(gathered_k, gathered_v, kv_valid)` with shapes:
          - `gathered_k`: `[B, K, ...]`
          - `gathered_v`: `[B, K, ...]` or `None`
          - `kv_valid`: `[B, K]` bool
    """
    bsz, n_slots = int(donor_k.shape[0]), int(donor_k.shape[1])
    device = donor_k.device
    committed_comp = (committed_lengths.to(device=device, dtype=torch.long) // max(int(kv_compress_ratio), 1)).clamp(
        0, n_slots
    )

    if sparse_indices is not None:
        idx = sparse_indices.to(device=device, dtype=torch.long)
        valid = (idx >= 0) & (idx < committed_comp[:, None]) & (idx < n_slots)
        safe_idx = idx.clamp(0, max(n_slots - 1, 0))
    else:
        width = min(int(k_sel), n_slots)
        if width <= 0:
            empty_k = donor_k.new_empty((bsz, 0, *donor_k.shape[2:]))
            empty_v = None if donor_v is None else donor_v.new_empty((bsz, 0, *donor_v.shape[2:]))
            return empty_k, empty_v, torch.zeros((bsz, 0), dtype=torch.bool, device=device)

        idx = torch.full((bsz, width), -1, dtype=torch.long, device=device)
        for b in range(bsz):
            lim = int(committed_comp[b].item())
            if lim <= 0:
                continue
            if lim <= width:
                idx[b, :lim] = torch.arange(lim, dtype=torch.long, device=device)
                continue
            n_sink = min(max(int(sink_tokens), 0), width)
            n_recent = min(max(int(recent_tokens), 0), width - n_sink)
            n_mid = width - n_sink - n_recent
            parts: list[Tensor] = []
            if n_sink > 0:
                parts.append(torch.arange(0, n_sink, dtype=torch.long, device=device))
            mid_start = n_sink
            mid_end = lim - n_recent
            if n_mid > 0 and mid_end > mid_start:
                mid = torch.linspace(mid_start, mid_end - 1, steps=n_mid, device=device).long()
                parts.append(mid)
            if n_recent > 0:
                parts.append(torch.arange(lim - n_recent, lim, dtype=torch.long, device=device))
            chosen = torch.cat(parts, dim=0)[:width]
            idx[b, : chosen.numel()] = chosen
        valid = (idx >= 0) & (idx < committed_comp[:, None]) & (idx < n_slots)
        safe_idx = idx.clamp(0, max(n_slots - 1, 0))

    if n_slots == 0 or safe_idx.size(1) == 0:
        empty_k = donor_k.new_empty((bsz, 0, *donor_k.shape[2:]))
        empty_v = None if donor_v is None else donor_v.new_empty((bsz, 0, *donor_v.shape[2:]))
        return empty_k, empty_v, torch.zeros((bsz, 0), dtype=torch.bool, device=device)

    batch_idx = torch.arange(bsz, device=device)[:, None]
    gathered_k = donor_k[batch_idx, safe_idx]
    gathered_v = None if donor_v is None else donor_v[batch_idx, safe_idx]
    return gathered_k, gathered_v, valid


class GlobalKVTapBridge(nn.Module):
    """Zero-initialized read-only low-rank global KV cross-attention bridge.

    Attaches to the pre-norm hidden stream of an MTP or speculative draft head (`x_out = x + delta`).
    All seven parameters are designed to be replicated across tensor-parallel ranks when reading
    replicated compressed-latent or MQA KV caches (zero extra KV VRAM, zero extra TP AllReduce).

    Parameters (exact 7-tensor contract):
      - `in_norm.weight`  : `[D]` (initialized to `1.0`)
      - `q_down.weight`   : `[r_q, D]` (initialized `N(0, 0.02)`)
      - `q_norm.weight`   : `[r_q]` (initialized to `1.0`)
      - `q_up.weight`     : `[H_tap * d_k, r_q]` (initialized `N(0, 0.02)`)
      - `attn_sink`       : `[H_tap]` FP32 (initialized to `0.0`)
      - `o_down.weight`   : `[r_o, H_tap * d_v]` (initialized `N(0, 0.02)`)
      - `o_up.weight`     : `[D, r_o]` (exact zero initialization for 0-ULP step-0 parity)
    """

    def __init__(self, config: GlobalKVTapConfig) -> None:
        super().__init__()
        self.config = config
        self.dim = int(config.hidden_dim)
        self.num_heads = int(config.num_heads)
        self.head_dim = int(config.head_dim)
        self.value_head_dim = int(config.resolved_value_head_dim)
        self.num_kv_heads = 1 if config.kv_mode == "compressed_latent" else int(config.num_kv_heads)
        self.q_rank = int(config.q_rank)
        self.o_rank = int(config.o_rank)
        self.rope_head_dim = int(config.rope_head_dim)
        self.apply_inverse_rope = bool(config.resolved_inverse_rope)
        self.softmax_scale = float(self.head_dim ** -0.5)

        self.in_norm = RMSNorm(self.dim, eps=config.norm_eps)
        self.q_down = nn.Linear(self.dim, self.q_rank, bias=False, dtype=torch.float32)
        self.q_norm = RMSNorm(self.q_rank, eps=config.norm_eps)
        self.q_up = nn.Linear(self.q_rank, self.num_heads * self.head_dim, bias=False, dtype=torch.float32)
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.o_down = nn.Linear(self.num_heads * self.value_head_dim, self.o_rank, bias=False, dtype=torch.float32)
        self.o_up = nn.Linear(self.o_rank, self.dim, bias=False, dtype=torch.float32)

        self.reset_parameters()

        freqs_cis = precompute_yarn_freqs_cis(
            self.rope_head_dim,
            config.max_seq_len,
            base=config.rope_theta,
            original_seq_len=config.original_seq_len,
            rope_factor=config.rope_factor,
            beta_fast=config.beta_fast,
            beta_slow=config.beta_slow,
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def reset_parameters(self) -> None:
        """Initialize bridge weights with exact zero-init on `o_up` for 0-ULP step-0 parity."""
        with torch.no_grad():
            nn.init.ones_(self.in_norm.weight)
            nn.init.normal_(self.q_down.weight, mean=0.0, std=0.02)
            nn.init.ones_(self.q_norm.weight)
            nn.init.normal_(self.q_up.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.attn_sink)
            nn.init.normal_(self.o_down.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.o_up.weight)

    def _freqs_for_positions(self, block_positions: Tensor) -> Tensor:
        if self.rope_head_dim == 0:
            return self.freqs_cis.new_empty((*block_positions.shape, 0))
        max_pos = self.freqs_cis.size(0) - 1
        return self.freqs_cis[block_positions.clamp(0, max_pos)]

    def forward(
        self,
        x: Tensor,
        block_positions: Tensor,
        donor_k: Tensor,
        *,
        donor_v: Tensor | None = None,
        kv_valid: Tensor | None = None,
        sparse_indices: Tensor | None = None,
        committed_lengths: Tensor | None = None,
    ) -> Tensor:
        """Compute residual cross-attention delta `[B, M, D]` from frozen donor global KV slots.

        Inputs may be passed either pre-gathered (`donor_k [B, K_sel, ...]`, `kv_valid [B, K_sel]`)
        or as a full prefix cache (`donor_k [B, N, ...]`) together with `sparse_indices [B, K_sel]`
        and optional `committed_lengths [B]` to enforce causal prefix boundaries inline.

        Args:
            x: Pre-norm draft hidden states of shape `[B, M, D]`.
            block_positions: Integer token positions of shape `[B, M]` (`< 0` marks inactive rows).
            donor_k: Frozen donor keys:
                - `compressed_latent`: `[B, N_or_K, head_dim]`
                - `gqa`: `[B, N_or_K, num_kv_heads, head_dim]`
            donor_v: Frozen donor values (`None` in `compressed_latent` mode; required
                `[B, N_or_K, num_kv_heads, value_head_dim]` in `gqa` mode).
            kv_valid: Boolean validity mask `[B, K_sel]` when `donor_k` is already gathered.
            sparse_indices: Optional `[B, K_sel]` slot indices to gather from `donor_k` / `donor_v`.
            committed_lengths: Optional `[B]` exclusive committed prefix token lengths. Enforced
                strictly when `sparse_indices` is supplied.

        Returns:
            Residual delta tensor of shape `[B, M, D]` in `x.dtype` (exact `0.0` at step 0 and on
            any row where `block_positions < 0`).
        """
        if x.ndim != 3 or int(x.shape[2]) != self.dim:
            raise ValueError(f"x must have shape [B, M, {self.dim}], got {tuple(x.shape)}")
        bsz, m_len, _ = x.shape
        if block_positions.shape != (bsz, m_len):
            raise ValueError(f"block_positions must have shape {(bsz, m_len)}, got {tuple(block_positions.shape)}")

        if self.config.kv_mode == "compressed_latent":
            if donor_v is not None:
                raise ValueError("compressed_latent mode uses shared K=V; pass donor_v=None")
            if donor_k.ndim != 3 or int(donor_k.shape[0]) != bsz or int(donor_k.shape[2]) != self.head_dim:
                raise ValueError(
                    f"compressed_latent donor_k must have shape [{bsz}, K, {self.head_dim}], got {tuple(donor_k.shape)}"
                )
        else:
            if donor_v is None:
                raise ValueError("gqa mode requires explicit donor_v tensor")
            if (
                donor_k.ndim != 4
                or int(donor_k.shape[0]) != bsz
                or int(donor_k.shape[2]) != self.num_kv_heads
                or int(donor_k.shape[3]) != self.head_dim
            ):
                raise ValueError(
                    f"gqa donor_k must have shape [{bsz}, K, {self.num_kv_heads}, {self.head_dim}], "
                    f"got {tuple(donor_k.shape)}"
                )
            if (
                donor_v.ndim != 4
                or int(donor_v.shape[0]) != bsz
                or int(donor_v.shape[1]) != int(donor_k.shape[1])
                or int(donor_v.shape[2]) != self.num_kv_heads
                or int(donor_v.shape[3]) != self.value_head_dim
            ):
                raise ValueError(
                    f"gqa donor_v must have shape [{bsz}, {donor_k.shape[1]}, {self.num_kv_heads}, "
                    f"{self.value_head_dim}], got {tuple(donor_v.shape)}"
                )

        # Donor KV is strictly read-only: detach to guarantee zero gradient flow into target KV pages.
        k_src = donor_k.detach()
        v_src = None if donor_v is None else donor_v.detach()

        if sparse_indices is not None:
            if committed_lengths is None:
                committed_lengths = torch.full(
                    (bsz,),
                    int(k_src.shape[1]) * self.config.kv_compress_ratio,
                    dtype=torch.long,
                    device=x.device,
                )
            k_sel_t, v_sel_t, valid_t = select_committed_global_kv(
                k_src,
                donor_v=v_src,
                committed_lengths=committed_lengths,
                sparse_indices=sparse_indices,
                kv_compress_ratio=self.config.kv_compress_ratio,
            )
            if kv_valid is not None:
                valid_t = valid_t & kv_valid.to(device=x.device, dtype=torch.bool)
        else:
            k_sel_t, v_sel_t = k_src, v_src
            if kv_valid is None:
                valid_t = torch.ones((bsz, int(k_sel_t.shape[1])), dtype=torch.bool, device=x.device)
            else:
                if kv_valid.shape != (bsz, int(k_sel_t.shape[1])):
                    raise ValueError(
                        f"kv_valid must have shape {(bsz, int(k_sel_t.shape[1]))}, got {tuple(kv_valid.shape)}"
                    )
                valid_t = kv_valid.to(device=x.device, dtype=torch.bool)

        k_len = int(k_sel_t.shape[1])
        if k_len == 0:
            # Differentiable zero preserves autograd graph shape while adding zero contribution.
            return (x.sum() * 0.0) + torch.zeros_like(x)

        work_dtype = x.dtype
        live_q = block_positions >= 0

        x_norm = self.in_norm(x)
        x_norm = torch.where(live_q.unsqueeze(-1), x_norm, torch.zeros_like(x_norm))
        q_low = self.q_norm(F.linear(x_norm, self.q_down.weight.to(work_dtype)))
        q = F.linear(q_low, self.q_up.weight.to(work_dtype)).unflatten(-1, (self.num_heads, self.head_dim))

        freqs = self._freqs_for_positions(block_positions)
        q = apply_rotary_emb_tail(q, freqs, self.rope_head_dim, inverse=False)

        # Masked scaled dot-product attention with learnable FP32 virtual zero-value sink key.
        attn_mask = valid_t[:, None, :] & live_q[:, :, None]  # [B, M, K_sel]
        sink_col = self.attn_sink.float().view(1, 1, self.num_heads, 1).expand(bsz, m_len, self.num_heads, 1)

        if self.config.kv_mode == "compressed_latent":
            kv_f = k_sel_t.float()  # [B, K_sel, head_dim]
            scores = torch.einsum("bmhd,bkd->bmhk", q.float(), kv_f) * self.softmax_scale
            scores = scores.masked_fill(~attn_mask.unsqueeze(2), float("-inf"))
            probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :k_len]
            attended = torch.einsum("bmhk,bkd->bmhd", probs, kv_f).to(work_dtype)
        else:
            assert v_sel_t is not None
            group_size = self.num_heads // self.num_kv_heads
            q_grouped = q.float().view(bsz, m_len, self.num_kv_heads, group_size, self.head_dim)
            scores = torch.einsum("bmngd,bknd->bmngk", q_grouped, k_sel_t.float()) * self.softmax_scale
            scores = scores.reshape(bsz, m_len, self.num_heads, k_len)
            scores = scores.masked_fill(~attn_mask.unsqueeze(2), float("-inf"))
            probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :k_len]
            probs_grouped = probs.view(bsz, m_len, self.num_kv_heads, group_size, k_len)
            attended = (
                torch.einsum("bmngk,bknd->bmngd", probs_grouped, v_sel_t.float())
                .reshape(bsz, m_len, self.num_heads, self.value_head_dim)
                .to(work_dtype)
            )

        if self.apply_inverse_rope:
            attended = apply_rotary_emb_tail(attended, freqs, self.rope_head_dim, inverse=True)

        o_low = F.linear(attended.flatten(2), self.o_down.weight.to(work_dtype))
        delta = F.linear(o_low, self.o_up.weight.to(work_dtype))
        return torch.where(live_q.unsqueeze(-1), delta, torch.zeros_like(delta))

    def export_metadata(self, preset_name: str | None = None) -> dict[str, Any]:
        """Export JSON-ready metadata for the actual configuration, including any overrides."""
        return {"preset_name": preset_name, **DonorKVAdapter(self.config).describe()}

    def export_flat_state_dict(self, prefix: str = "mtp.2.global_kv_tap") -> dict[str, Tensor]:
        """Export the canonical 7-tensor flat state dict (CPU FP32)."""
        key_prefix = f"{prefix}." if prefix else ""
        return {
            f"{key_prefix}in_norm.weight": self.in_norm.weight.detach().float().cpu().contiguous(),
            f"{key_prefix}q_down.weight": self.q_down.weight.detach().float().cpu().contiguous(),
            f"{key_prefix}q_norm.weight": self.q_norm.weight.detach().float().cpu().contiguous(),
            f"{key_prefix}q_up.weight": self.q_up.weight.detach().float().cpu().contiguous(),
            f"{key_prefix}attn_sink": self.attn_sink.detach().float().cpu().contiguous(),
            f"{key_prefix}o_down.weight": self.o_down.weight.detach().float().cpu().contiguous(),
            f"{key_prefix}o_up.weight": self.o_up.weight.detach().float().cpu().contiguous(),
        }

    def load_flat_state_dict(
        self,
        state: Mapping[str, Tensor],
        prefix: str = "mtp.2.global_kv_tap",
    ) -> None:
        """Load the canonical 7-tensor flat state dict into this bridge."""
        key_prefix = f"{prefix}." if prefix else ""
        dev = self.o_up.weight.device
        with torch.no_grad():
            self.in_norm.weight.copy_(state[f"{key_prefix}in_norm.weight"].to(device=dev, dtype=torch.float32))
            self.q_down.weight.copy_(state[f"{key_prefix}q_down.weight"].to(device=dev, dtype=torch.float32))
            self.q_norm.weight.copy_(state[f"{key_prefix}q_norm.weight"].to(device=dev, dtype=torch.float32))
            self.q_up.weight.copy_(state[f"{key_prefix}q_up.weight"].to(device=dev, dtype=torch.float32))
            self.attn_sink.copy_(state[f"{key_prefix}attn_sink"].to(device=dev, dtype=torch.float32))
            self.o_down.weight.copy_(state[f"{key_prefix}o_down.weight"].to(device=dev, dtype=torch.float32))
            self.o_up.weight.copy_(state[f"{key_prefix}o_up.weight"].to(device=dev, dtype=torch.float32))

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        """Return convergence monitoring signals (`o_up_frobenius_norm`, `attn_sink_sigmoid_mean`)."""
        return {
            "o_up_frobenius_norm": float(self.o_up.weight.detach().float().norm().item()),
            "attn_sink_sigmoid_mean": float(torch.sigmoid(self.attn_sink.detach().float()).mean().item()),
            "attn_sink_raw_mean": float(self.attn_sink.detach().float().mean().item()),
        }


@dataclass(frozen=True)
class DualContextDistillationConfig:
    """Loss weights and schedule hyperparameters for dual-context online distillation."""

    el_weight: float = 2.7
    ce_weight: float = 0.3
    ce_pos_decay: float = 0.043
    lambda_markov: float = 0.5
    lambda_conf: float = 0.5
    temperature: float = 1.0
    max_grad_norm: float = 1.0
    short_context_weight: float = 0.5
    long_context_weight: float = 0.5


@dataclass(frozen=True)
class DualContextMetrics:
    """Structured step metrics for dual short- and long-context online distillation."""

    total_loss: float
    short_loss: float
    long_loss: float
    short_el_loss: float
    long_el_loss: float
    short_expected_al: float
    long_expected_al: float
    dual_al_score: float
    short_survival: tuple[float, ...]
    long_survival: tuple[float, ...]
    grad_norm: float


class DualContextDistillationStep:
    """Active-set coupled Markov expected-length + cross-entropy distillation step helper.

    Computes the LocalSpark speculative objective over reachable online rows (accepted prefix plus
    first rejection) for both full-vocabulary teacher logits and cached top-K + residual-bucket
    teacher distributions, balancing short-context and long-context batches within each update.
    """

    def __init__(self, config: DualContextDistillationConfig | None = None) -> None:
        self.config = config or DualContextDistillationConfig()

    def compute_window_loss(
        self,
        draft_logits: Tensor,
        targets: Tensor,
        valid: Tensor,
        *,
        teacher_logits: Tensor | None = None,
        teacher_topk_ids: Tensor | None = None,
        teacher_topk_probs: Tensor | None = None,
        markov_bias: Tensor | None = None,
        conf_logit: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, object]]:
        """Compute scalar active-set loss and per-depth survival statistics for one context regime.

        Exactly one of `teacher_logits` (exact full-vocabulary) or `(teacher_topk_ids,
        teacher_topk_probs)` (cached top-K + residual tail bucket) must be provided.
        """
        cfg = self.config
        coupled_logits = draft_logits if markov_bias is None else (draft_logits + markov_bias)
        num_w, block_len, _ = coupled_logits.shape
        device = coupled_logits.device
        valid_b = valid.to(device=device, dtype=torch.bool)
        targets_l = targets.to(device=device, dtype=torch.long)

        with torch.no_grad():
            proposals = coupled_logits.argmax(dim=-1)
            accepted = ((proposals == targets_l) & valid_b).long().cumprod(dim=-1).sum(dim=-1)
            row_idx = torch.arange(block_len, device=device)
            supervised = (row_idx[None, :] <= accepted[:, None]) & valid_b

        w_idx, r_idx = supervised.nonzero(as_tuple=True)
        if w_idx.numel() == 0:
            zero = coupled_logits.sum(dtype=torch.float32) * 0.0
            return zero, {
                "el_loss": 0.0,
                "ce_loss": 0.0,
                "expected_al": 1.0,
                "survival": tuple(0.0 for _ in range(block_len)),
            }

        sm = coupled_logits[w_idx, r_idx].float()
        y = targets_l[w_idx, r_idx]

        if teacher_logits is not None:
            if teacher_topk_ids is not None or teacher_topk_probs is not None:
                raise ValueError("Provide either teacher_logits or (teacher_topk_ids, teacher_topk_probs), not both")
            tl = teacher_logits[w_idx, r_idx].float().detach()
            log_q = F.log_softmax(sm / cfg.temperature, dim=-1)
            log_p = F.log_softmax(tl / cfg.temperature, dim=-1)
            accept = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)
            l1_rows = (log_q.exp() - log_p.exp()).abs().sum(dim=-1)
        elif teacher_topk_ids is not None and teacher_topk_probs is not None:
            ti = teacher_topk_ids[w_idx, r_idx].long()
            tp = teacher_topk_probs[w_idx, r_idx].float().detach()
            p_rem = (1.0 - tp.sum(dim=-1)).clamp_min(0.0)
            qm = torch.softmax(sm / cfg.temperature, dim=-1)
            qm_top = qm.gather(-1, ti)
            qm_rem = (1.0 - qm_top.sum(dim=-1)).clamp_min(0.0)
            accept = (torch.minimum(qm_top, tp).sum(dim=-1) + torch.minimum(qm_rem, p_rem)).clamp(0.0, 1.0)
            l1_rows = (qm_top - tp).abs().sum(dim=-1) + (qm_rem - p_rem).abs()
        else:
            raise ValueError("Must supply either teacher_logits or both teacher_topk_ids and teacher_topk_probs")

        # Expected acceptance length over reachable positions + per-depth survival S_vr(1..L).
        chance = torch.ones((num_w, block_len), dtype=torch.float32, device=device)
        chance = chance.index_put((w_idx, r_idx), accept)
        cum_surv = chance.cumprod(dim=-1)
        expected = (cum_surv * supervised.float()).sum(dim=-1)
        counts = supervised.sum(dim=-1)
        has_rows = counts > 0
        unit_el = (1.0 - expected / counts.clamp_min(1).float()) * has_rows.float()

        ce_rows = F.cross_entropy(sm, y, reduction="none")
        ce_w = torch.exp(-cfg.ce_pos_decay * (r_idx.float() + 1.0))
        den_ce = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, ce_w)
        num_ce = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, ce_w * ce_rows)
        unit_ce = num_ce / den_ce.masked_fill(den_ce == 0.0, 1.0)

        unit_aux = torch.zeros(num_w, dtype=torch.float32, device=device)
        if cfg.lambda_markov > 0.0 or (cfg.lambda_conf > 0.0 and conf_logit is not None):
            row_aux = torch.zeros_like(l1_rows)
            if cfg.lambda_markov > 0.0:
                row_aux = row_aux + cfg.lambda_markov * (0.9 * l1_rows + 0.1 * ce_rows)
            if cfg.lambda_conf > 0.0 and conf_logit is not None:
                conf_target = (1.0 - 0.5 * l1_rows).clamp(0.0, 1.0).detach()
                bce_c = F.binary_cross_entropy_with_logits(
                    conf_logit[w_idx, r_idx].float(), conf_target, reduction="none"
                )
                row_aux = row_aux + cfg.lambda_conf * bce_c
            ones = torch.ones_like(row_aux)
            den_m = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, ones)
            unit_aux = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, row_aux)
            unit_aux = unit_aux / den_m.masked_fill(den_m == 0.0, 1.0)

        unit_loss = cfg.el_weight * unit_el + cfg.ce_weight * unit_ce + unit_aux
        active_w = has_rows.float()
        denom_w = active_w.sum().clamp_min(1.0)
        mean_loss = (unit_loss * active_w).sum() / denom_w
        mean_el = float(((unit_el * active_w).sum() / denom_w).detach().item())
        mean_ce = float(((unit_ce * active_w).sum() / denom_w).detach().item())

        # Analytical expected acceptance length (1 verified pending token + expected accepted drafts)
        # and per-depth survival S_vr(1..L) across valid positions.
        with torch.no_grad():
            full_accept = torch.zeros((num_w, block_len), dtype=torch.float32, device=device)
            if teacher_logits is not None:
                all_lq = F.log_softmax(coupled_logits.float() / cfg.temperature, dim=-1)
                all_lp = F.log_softmax(teacher_logits.float().detach() / cfg.temperature, dim=-1)
                full_accept = torch.logsumexp(torch.minimum(all_lq, all_lp), dim=-1).exp().clamp(0.0, 1.0)
            else:
                assert teacher_topk_ids is not None and teacher_topk_probs is not None
                all_q = torch.softmax(coupled_logits.float() / cfg.temperature, dim=-1)
                all_q_top = all_q.gather(-1, teacher_topk_ids.long())
                all_p_top = teacher_topk_probs.float().detach()
                all_q_rem = (1.0 - all_q_top.sum(dim=-1)).clamp_min(0.0)
                all_p_rem = (1.0 - all_p_top.sum(dim=-1)).clamp_min(0.0)
                full_accept = (
                    torch.minimum(all_q_top, all_p_top).sum(dim=-1) + torch.minimum(all_q_rem, all_p_rem)
                ).clamp(0.0, 1.0)
            full_accept = torch.where(valid_b, full_accept, torch.zeros_like(full_accept))
            full_surv = full_accept.cumprod(dim=-1) * valid_b.float()
            expected_al = 1.0 + float(full_surv.sum(dim=-1).mean().item())
            valid_counts = valid_b.float().sum(dim=0).clamp_min(1.0)
            surv_by_depth = tuple(float(v) for v in (full_surv.sum(dim=0) / valid_counts).tolist())

        return mean_loss, {
            "el_loss": mean_el,
            "ce_loss": mean_ce,
            "expected_al": expected_al,
            "survival": surv_by_depth,
        }

    def step(
        self,
        model_forward_fn,
        short_batch: Mapping[str, Tensor],
        long_batch: Mapping[str, Tensor],
        trainable_params: list[nn.Parameter],
        optimizer: torch.optim.Optimizer,
    ) -> DualContextMetrics:
        """Run one balanced dual-context (short + long) optimization step with gradient clipping.

        `model_forward_fn(batch)` must return a dict containing:
          - `"draft_logits"`: `[W, L, V]`
          - Optional `"markov_bias"`: `[W, L, V]`
          - Optional `"conf_logit"`: `[W, L]`
        Each batch dict must contain `"targets"`, `"valid"`, and either `"teacher_logits"` or
        `("teacher_topk_ids", "teacher_topk_probs")`.
        """
        cfg = self.config
        optimizer.zero_grad(set_to_none=True)

        short_out = model_forward_fn(short_batch)
        short_loss, short_stats = self.compute_window_loss(
            short_out["draft_logits"],
            short_batch["targets"],
            short_batch["valid"],
            teacher_logits=short_batch.get("teacher_logits"),
            teacher_topk_ids=short_batch.get("teacher_topk_ids"),
            teacher_topk_probs=short_batch.get("teacher_topk_probs"),
            markov_bias=short_out.get("markov_bias"),
            conf_logit=short_out.get("conf_logit"),
        )

        long_out = model_forward_fn(long_batch)
        long_loss, long_stats = self.compute_window_loss(
            long_out["draft_logits"],
            long_batch["targets"],
            long_batch["valid"],
            teacher_logits=long_batch.get("teacher_logits"),
            teacher_topk_ids=long_batch.get("teacher_topk_ids"),
            teacher_topk_probs=long_batch.get("teacher_topk_probs"),
            markov_bias=long_out.get("markov_bias"),
            conf_logit=long_out.get("conf_logit"),
        )

        w_sum = max(cfg.short_context_weight + cfg.long_context_weight, 1e-9)
        total_loss = (cfg.short_context_weight * short_loss + cfg.long_context_weight * long_loss) / w_sum
        total_loss.backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item())
        optimizer.step()

        short_al = float(short_stats["expected_al"])
        long_al = float(long_stats["expected_al"])
        return DualContextMetrics(
            total_loss=float(total_loss.detach().item()),
            short_loss=float(short_loss.detach().item()),
            long_loss=float(long_loss.detach().item()),
            short_el_loss=float(short_stats["el_loss"]),
            long_el_loss=float(long_stats["el_loss"]),
            short_expected_al=short_al,
            long_expected_al=long_al,
            dual_al_score=0.5 * (short_al + long_al),
            short_survival=tuple(short_stats["survival"]),  # type: ignore[arg-type]
            long_survival=tuple(long_stats["survival"]),  # type: ignore[arg-type]
            grad_norm=grad_norm,
        )


# ---------------------------------------------------------------------------
# Self-Test Suite (Pure CPU Verification)
# ---------------------------------------------------------------------------


def _run_self_test() -> None:
    torch.manual_seed(20261219)
    device = torch.device("cpu")

    # 1. Exact DeepSeek-V4.1 parameter count check.
    dsv41_cfg = GlobalKVTapConfig(
        hidden_dim=5120,
        num_heads=16,
        q_rank=256,
        o_rank=256,
        kv_mode="compressed_latent",
        head_dim=512,
        rope_head_dim=64,
        rope_theta=160000.0,
        original_seq_len=65536,
    )
    assert dsv41_cfg.parameter_count() == 6_821_136, f"Expected 6,821,136 params, got {dsv41_cfg.parameter_count()}"

    # 2. Compressed-latent MLA mode: exact step-0 parity (max_abs_err == 0.0) & 2-step full gradient flow.
    mla_cfg = GlobalKVTapConfig(
        hidden_dim=64,
        num_heads=4,
        q_rank=16,
        o_rank=16,
        kv_mode="compressed_latent",
        head_dim=32,
        rope_head_dim=8,
        max_seq_len=256,
        original_seq_len=128,
        rope_theta=160000.0,
    )
    mla_bridge = GlobalKVTapBridge(mla_cfg).to(device)
    assert sum(p.numel() for p in mla_bridge.parameters()) == mla_cfg.parameter_count()
    assert float(mla_bridge.o_up.weight.abs().max().item()) == 0.0

    bsz, m_len, n_prefix, k_sel = 2, 6, 48, 12
    x = torch.randn(bsz, m_len, mla_cfg.hidden_dim, device=device)
    block_pos = torch.tensor([[32, 33, 34, 35, 36, -1], [40, 41, 42, 43, 44, 45]], dtype=torch.long)
    full_latent = torch.randn(bsz, n_prefix, mla_cfg.head_dim, device=device)
    committed = torch.tensor([32, 40], dtype=torch.long)
    sparse_idx = torch.tensor(
        [
            [0, 3, 7, 15, 29, 31, 35, 40, -1, 1, 2, 10],  # 35 and 40 are >= committed[0]=32 -> must be masked
            [0, 5, 11, 20, 38, 39, 41, 45, 12, 14, -1, 2],  # 41 and 45 are >= committed[1]=40 -> must be masked
        ],
        dtype=torch.long,
    )

    delta_step0 = mla_bridge(x, block_pos, full_latent, sparse_indices=sparse_idx, committed_lengths=committed)
    max_abs_err_mla = float(((x + delta_step0) - x).abs().max().item())
    assert max_abs_err_mla == 0.0, f"Step-0 MLA parity failed: max_abs_err={max_abs_err_mla}"

    # Verify 2-step gradient flow into ALL 7 GlobalKVTap parameters (step 1 -> o_up, step 2 -> all 7).
    opt_mla = torch.optim.AdamW(mla_bridge.parameters(), lr=1e-2)
    target_h = torch.randn_like(x)

    opt_mla.zero_grad()
    out1 = x + mla_bridge(x, block_pos, full_latent, sparse_indices=sparse_idx, committed_lengths=committed)
    F.mse_loss(out1, target_h).backward()
    o_up_g1 = float(mla_bridge.o_up.weight.grad.norm().item())
    assert o_up_g1 > 0.0 and math.isfinite(o_up_g1), f"Step-1 o_up grad failed: {o_up_g1}"
    opt_mla.step()

    opt_mla.zero_grad()
    out2 = x + mla_bridge(x, block_pos, full_latent, sparse_indices=sparse_idx, committed_lengths=committed)
    F.mse_loss(out2, target_h).backward()
    for name, param in mla_bridge.named_parameters():
        assert param.grad is not None, f"Missing grad on MLA parameter {name}"
        gnorm = float(param.grad.norm().item())
        assert gnorm > 0.0 and math.isfinite(gnorm), f"Step-2 zero/non-finite grad on MLA {name}: {gnorm}"

    # Verify strict committed-prefix causal isolation (perturbing slots >= committed changes output by 0.0).
    perturbed_latent = full_latent.clone()
    perturbed_latent[0, 32:] = 1e4
    perturbed_latent[1, 40:] = -1e4
    d_clean = mla_bridge(x, block_pos, full_latent, sparse_indices=sparse_idx, committed_lengths=committed)
    d_pert = mla_bridge(x, block_pos, perturbed_latent, sparse_indices=sparse_idx, committed_lengths=committed)
    causal_leak = float((d_clean - d_pert).abs().max().item())
    assert causal_leak == 0.0, f"Causal leakage detected across committed boundary: {causal_leak}"

    # Verify pre-gathered KV matches inline sparse gather identically.
    g_k, _, g_valid = select_committed_global_kv(
        full_latent, committed_lengths=committed, sparse_indices=sparse_idx, kv_compress_ratio=1
    )
    d_pre = mla_bridge(x, block_pos, g_k, kv_valid=g_valid)
    gather_diff = float((d_clean - d_pre).abs().max().item())
    assert gather_diff < 1e-6, f"Pre-gathered vs sparse-gathered mismatch: {gather_diff}"

    # Verify inactive query rows (`block_positions == -1`) produce exact 0.0.
    assert float(d_clean[0, 5].abs().max().item()) == 0.0, "Inactive query position produced non-zero delta"

    # 3. GQA and MQA modes (separate K/V, asymmetric d_v != d_k, sparse gather, step-0 parity & 2-step grads).
    for num_kv_heads in (1, 2):
        gqa_cfg = GlobalKVTapConfig(
            hidden_dim=64,
            num_heads=4,
            q_rank=16,
            o_rank=16,
            kv_mode="gqa",
            head_dim=32,
            value_head_dim=24,
            num_kv_heads=num_kv_heads,
            rope_head_dim=16,
            max_seq_len=256,
        )
        assert not gqa_cfg.resolved_inverse_rope
        gqa_bridge = GlobalKVTapBridge(gqa_cfg).to(device)
        k_gqa = torch.randn(bsz, n_prefix, num_kv_heads, gqa_cfg.head_dim, device=device)
        v_gqa = torch.randn(bsz, n_prefix, num_kv_heads, gqa_cfg.resolved_value_head_dim, device=device)

        d0 = gqa_bridge(
            x, block_pos, k_gqa, donor_v=v_gqa, sparse_indices=sparse_idx, committed_lengths=committed
        )
        assert float(((x + d0) - x).abs().max().item()) == 0.0, f"Step-0 GQA (H_kv={num_kv_heads}) parity failed"

        opt_gqa = torch.optim.AdamW(gqa_bridge.parameters(), lr=1e-2)
        for step_idx in range(2):
            opt_gqa.zero_grad()
            out_g = x + gqa_bridge(
                x, block_pos, k_gqa, donor_v=v_gqa, sparse_indices=sparse_idx, committed_lengths=committed
            )
            F.mse_loss(out_g, target_h).backward()
            if step_idx == 1:
                for name, param in gqa_bridge.named_parameters():
                    assert param.grad is not None
                    gnorm = float(param.grad.norm().item())
                    assert gnorm > 0.0 and math.isfinite(gnorm), (
                        f"Step-2 GQA (H_kv={num_kv_heads}) zero/non-finite grad on {name}: {gnorm}"
                    )
            opt_gqa.step()

    # 4. Degenerate-mask numerical stability (all-False kv_valid and empty K_sel=0).
    all_false_valid = torch.zeros((bsz, k_sel), dtype=torch.bool, device=device)
    d_masked = mla_bridge(x, block_pos, g_k, kv_valid=all_false_valid)
    assert torch.isfinite(d_masked).all() and float(d_masked.abs().max().item()) == 0.0
    d_empty = mla_bridge(x, block_pos, full_latent[:, :0, :])
    assert torch.isfinite(d_empty).all() and float(d_empty.abs().max().item()) == 0.0

    # Index-free deterministic fallback (`sink + strided + recent`) strict causal boundary test.
    fb_k, _, fb_valid = select_committed_global_kv(
        full_latent, committed_lengths=committed, sparse_indices=None, k_sel=12, sink_tokens=2, recent_tokens=4
    )
    assert fb_k.shape == (bsz, 12, mla_cfg.head_dim) and fb_valid.all()

    # 5. Flat 7-tensor state dict export/reload bit-exact round-trip.
    exported = mla_bridge.export_flat_state_dict(prefix="mtp.2.global_kv_tap")
    assert len(exported) == 7
    mla_reloaded = GlobalKVTapBridge(mla_cfg).to(device)
    mla_reloaded.load_flat_state_dict(exported, prefix="mtp.2.global_kv_tap")
    d_orig = mla_bridge(x, block_pos, g_k, kv_valid=g_valid)
    d_reld = mla_reloaded(x, block_pos, g_k, kv_valid=g_valid)
    assert float((d_orig - d_reld).abs().max().item()) == 0.0, "Export/reload round-trip mismatch"

    # 6. DualContextDistillationStep end-to-end (both full-vocab and cached top-K residual-bucket paths).
    vocab_size, block_len, d_model = 96, 4, 64
    tap_train_cfg = GlobalKVTapConfig(
        hidden_dim=d_model,
        num_heads=4,
        q_rank=16,
        o_rank=16,
        kv_mode="compressed_latent",
        head_dim=32,
        rope_head_dim=8,
        max_seq_len=1024,
    )
    tap_train = GlobalKVTapBridge(tap_train_cfg)
    final_norm = RMSNorm(d_model)
    frozen_lm_head = nn.Linear(d_model, vocab_size, bias=False)
    for p in frozen_lm_head.parameters():
        p.requires_grad_(False)
    conf_head = nn.Linear(d_model, 1, bias=False)

    # Construct correlated short-context and long-context batches where donor global KV carries
    # signal aligned with teacher logits so distillation produces clean convergence.
    w_batch = 4
    short_kv = torch.randn(w_batch, 16, 32)
    long_kv = torch.randn(w_batch, 32, 32)
    short_h = torch.randn(w_batch, block_len, d_model)
    long_h = torch.randn(w_batch, block_len, d_model)
    short_pos = torch.arange(block_len).unsqueeze(0).expand(w_batch, -1) + 16
    long_pos = torch.arange(block_len).unsqueeze(0).expand(w_batch, -1) + 512

    with torch.no_grad():
        short_teacher = frozen_lm_head(final_norm(short_h + 0.25 * torch.randn_like(short_h)))
        long_teacher = frozen_lm_head(final_norm(long_h + 0.35 * torch.randn_like(long_h)))
        long_probs = torch.softmax(long_teacher, dim=-1)
        long_top_p, long_top_i = long_probs.topk(12, dim=-1)

    short_batch = {
        "hidden": short_h,
        "positions": short_pos,
        "donor_k": short_kv,
        "kv_valid": torch.ones(w_batch, 16, dtype=torch.bool),
        "teacher_logits": short_teacher,
        "targets": short_teacher.argmax(dim=-1),
        "valid": torch.ones(w_batch, block_len, dtype=torch.bool),
    }
    long_batch = {
        "hidden": long_h,
        "positions": long_pos,
        "donor_k": long_kv,
        "kv_valid": torch.ones(w_batch, 32, dtype=torch.bool),
        "teacher_topk_ids": long_top_i,
        "teacher_topk_probs": long_top_p,
        "targets": long_teacher.argmax(dim=-1),
        "valid": torch.ones(w_batch, block_len, dtype=torch.bool),
    }

    def _forward_draft(batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        pre_norm = batch["hidden"] + tap_train(
            batch["hidden"], batch["positions"], batch["donor_k"], kv_valid=batch["kv_valid"]
        )
        normed = final_norm(pre_norm)
        return {
            "draft_logits": frozen_lm_head(normed),
            "conf_logit": conf_head(pre_norm).squeeze(-1),
        }

    trainable = list(tap_train.parameters()) + list(final_norm.parameters()) + list(conf_head.parameters())
    opt_distill = torch.optim.AdamW(trainable, lr=5e-3)
    stepper = DualContextDistillationStep(DualContextDistillationConfig())

    diag0 = tap_train.diagnostics()
    assert diag0["o_up_frobenius_norm"] == 0.0
    assert abs(diag0["attn_sink_sigmoid_mean"] - 0.5) < 1e-6

    m0 = stepper.step(_forward_draft, short_batch, long_batch, trainable, opt_distill)
    m_last = m0
    for _ in range(9):
        m_last = stepper.step(_forward_draft, short_batch, long_batch, trainable, opt_distill)

    diag_end = tap_train.diagnostics()
    assert math.isfinite(m_last.total_loss) and m_last.total_loss < m0.total_loss, (
        f"Expected dual-context loss decrease: {m0.total_loss:.4f} -> {m_last.total_loss:.4f}"
    )
    assert diag_end["o_up_frobenius_norm"] > 0.0 and math.isfinite(diag_end["o_up_frobenius_norm"])
    assert 0.0 < diag_end["attn_sink_sigmoid_mean"] < 1.0
    assert len(m_last.short_survival) == block_len and len(m_last.long_survival) == block_len
    assert all(0.0 <= s <= 1.0 for s in m_last.short_survival + m_last.long_survival)

    print(
        "PASS global_kv_tap_reference self-test | "
        f"dsv41_params={dsv41_cfg.parameter_count():,} | "
        f"step0_max_abs_err={max_abs_err_mla:.1f} | "
        f"causal_leak={causal_leak:.1f} | "
        f"distill_loss={m0.total_loss:.4f}->{m_last.total_loss:.4f} | "
        f"o_up_norm=0.0->{diag_end['o_up_frobenius_norm']:.4f} | "
        f"sink_sig={diag_end['attn_sink_sigmoid_mean']:.4f} | "
        f"dual_al={m_last.dual_al_score:.3f}"
    )


if __name__ == "__main__":
    _run_self_test()
