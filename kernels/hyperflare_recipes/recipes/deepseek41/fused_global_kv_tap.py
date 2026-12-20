# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small-batch GlobalKVTap inference on selected or sparsely indexed, unpacked donor tensors."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    _TRITON_AVAILABLE = False
else:
    _TRITON_AVAILABLE = True

_BLOCK_K = 64
_PREFIX = "mtp.2.global_kv_tap"


@dataclass(frozen=True)
class FusedGlobalKVTapConfig:
    """Geometry, donor metadata and rotary parameters of a GlobalKVTapBridge."""

    hidden_dim: int = 5120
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
            raise ValueError("kv_mode must be 'compressed_latent' or 'gqa'")
        dv = self.resolved_value_head_dim
        if min(self.hidden_dim, self.num_heads, self.q_rank, self.o_rank, self.head_dim, dv) < 1:
            raise ValueError("tap dimensions and ranks must be positive")
        if self.num_kv_heads < 1 or self.num_heads % self.num_kv_heads:
            raise ValueError("num_kv_heads must divide num_heads")
        if self.kv_mode == "compressed_latent" and (self.num_kv_heads != 1 or dv != self.head_dim):
            raise ValueError("compressed_latent requires a single shared K=V head")
        width = min(self.head_dim, dv) if self.resolved_inverse_rope else self.head_dim
        if not 0 <= self.rope_head_dim <= width or self.rope_head_dim % 2:
            raise ValueError("rope_head_dim must be even and fit the rotated heads")
        if self.kv_compress_ratio < 1 or self.max_seq_len < 1 or self.norm_eps <= 0:
            raise ValueError("kv_compress_ratio, max_seq_len and norm_eps must be positive")

    @property
    def resolved_value_head_dim(self) -> int:
        return self.head_dim if self.value_head_dim is None else self.value_head_dim

    @property
    def resolved_inverse_rope(self) -> bool:
        if self.apply_inverse_rope_to_output is not None:
            return self.apply_inverse_rope_to_output
        return self.kv_mode == "compressed_latent" and self.rope_head_dim > 0

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        d, h = self.hidden_dim, self.num_heads
        return {
            "in_norm": (d,),
            "q_down": (self.q_rank, d),
            "q_norm": (self.q_rank,),
            "q_up": (h * self.head_dim, self.q_rank),
            "attn_sink": (h,),
            "o_down": (self.o_rank, h * self.resolved_value_head_dim),
            "o_up": (d, self.o_rank),
        }

    def parameter_count(self) -> int:
        return sum(math.prod(shape) for shape in self.weight_shapes().values())


def _rope_table(c: FusedGlobalKVTapConfig, device: torch.device) -> Tensor:
    """Interleaved FP32 cosine/sine pairs, using the donor's YaRN ramp."""
    width = c.rope_head_dim
    if not width:
        return torch.empty((c.max_seq_len, 0), device=device, dtype=torch.float32)
    pairs = torch.arange(width // 2, dtype=torch.float32, device=device)
    freq = 1.0 / (c.rope_theta ** (2 * pairs / width))
    if c.original_seq_len > 0:

        def boundary(beta: float) -> float:
            return width * math.log(c.original_seq_len / (2 * math.pi * beta)) / (2 * math.log(c.rope_theta))

        lo = max(math.floor(boundary(c.beta_fast)), 0)
        hi = min(math.ceil(boundary(c.beta_slow)), width - 1)
        smooth = 1.0 - ((pairs - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
        freq = (freq / c.rope_factor) * (1.0 - smooth) + freq * smooth
    angles = torch.outer(torch.arange(c.max_seq_len, dtype=torch.float32, device=device), freq)
    return torch.view_as_real(torch.polar(torch.ones_like(angles), angles)).flatten(1)


class FusedGlobalKVTap(nn.Module):
    """Read-only tap. Only the seven checkpoint tensors are persistent buffers."""

    def __init__(self, config: FusedGlobalKVTapConfig, **weights: Tensor) -> None:
        super().__init__()
        self.config = config
        device = weights["in_norm"].device
        self._use_tc = min(config.head_dim, config.resolved_value_head_dim, config.q_rank, config.o_rank) >= 16
        for name, shape in config.weight_shapes().items():
            value = weights[name].detach()
            if value.shape != shape or not value.is_floating_point() or value.device != device:
                raise ValueError(f"{name} must be a floating tensor of shape {shape} on {device}")
            if name == "attn_sink":
                value = value.float()
            # A checkpoint loaded under inference_mode has no mutation counter. Keep a
            # versioned FP32 master for conversions, but don't duplicate native BF16 weights.
            if value.ndim == 2 and value.dtype == torch.float32 and value.is_inference():
                with torch.inference_mode(False):
                    value = value.clone(memory_format=torch.contiguous_format)
            # Only the small-rank fallback streams o_up in transposed order.
            value = value.T.contiguous().T if not self._use_tc and name == "o_up" else value.contiguous()
            self.register_buffer(name, value)
        self.register_buffer("_rope", _rope_table(config, device), persistent=False)
        self._projection_cache: dict[str, tuple[Tensor, int, Tensor]] = {}

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        self._projection_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _projection(self, name: str, dtype: torch.dtype) -> Tensor:
        """One contiguous compute view per projection, rebuilt on assignment or in-place updates."""
        weight = getattr(self, name)
        if weight.dtype == dtype and weight.is_contiguous():
            return weight
        version = None if weight.is_inference() else weight._version
        cached = self._projection_cache.get(name)
        if cached is not None and cached[0] is weight and cached[1] == version and cached[2].dtype == dtype:
            return cached[2]
        view = weight.to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()
        if version is not None:
            self._projection_cache[name] = (weight, version, view)
        return view

    @classmethod
    @torch.inference_mode(False)
    def from_reference_bridge(cls, bridge) -> FusedGlobalKVTap:
        """Snapshot a training bridge without changing its precision, device or gradients."""
        state = {key: tensor.clone() for key, tensor in bridge.state_dict().items()}
        return cls.from_flat_state_dict(bridge.config, state, prefix="")

    @classmethod
    def from_flat_state_dict(
        cls, config: FusedGlobalKVTapConfig, state: Mapping[str, Tensor], prefix: str = _PREFIX
    ) -> FusedGlobalKVTap:
        """Load the seven flat checkpoint keys, accepting the reference config by value."""
        if not isinstance(config, FusedGlobalKVTapConfig):
            config = FusedGlobalKVTapConfig(**vars(config))
        root = f"{prefix}." if prefix else ""
        weights = {
            name: state[root + name + ("" if name == "attn_sink" else ".weight")] for name in config.weight_shapes()
        }
        return cls(config, **weights)

    @classmethod
    def from_tap_weights(
        cls,
        weights,
        *,
        rope_head_dim: int = 64,
        rope_theta: float = 160000.0,
        max_seq_len: int = 4096,
        original_seq_len: int = 0,
        **options,
    ) -> FusedGlobalKVTap:
        """Adapt GlobalKVTapWeights without importing the serving runtime."""
        config = FusedGlobalKVTapConfig(
            hidden_dim=weights.dim,
            num_heads=weights.num_heads,
            head_dim=weights.head_dim,
            q_rank=weights.q_rank,
            o_rank=weights.o_rank,
            donor_kv_layer=weights.kv_source_layer,
            donor_index_layer=weights.index_source_layer,
            rope_head_dim=rope_head_dim,
            rope_theta=rope_theta,
            max_seq_len=max_seq_len,
            original_seq_len=original_seq_len,
            **options,
        )
        return cls(config, **{name: getattr(weights, name) for name in config.weight_shapes()})

    @torch.no_grad()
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
        steering_scale: float | Tensor | None = None,
        pre_norm_residual_hook: Callable[[Tensor, float | Tensor], Tensor] | None = None,
        steering_delta: Tensor | None = None,
        residual_add: Tensor | None = None,
        draft_norm_weight: Tensor | None = None,
        force_reference_path: bool = False,
    ) -> Tensor:
        """Return the tap delta [B,M,D], optionally added to a residual and then RMS-normalized.

        K is [B,N,dk] for shared K=V, or [B,N,Hkv,dk] with a separate V for GQA.
        Sparse indices address donor slots; validity applies to the selected order. A supplied
        token length always caps the readable prefix, even for direct (non-indexed) access.
        Negative positions emit positive zero, including after the optional epilogue.

        For Flare --steering-sidecar integration, the hook returns the pre-norm stream.
        An optional scaled delta is applied after the hook, before in_norm, not to residual_add.
        None and zero bypass steering. Use a scalar or a per-batch/per-row scale for deltas.
        Hooks taking a device scale must be pure, torch.cond-compatible tensor functions.
        CPU and force_reference_path use the same tiled online softmax as the Triton path.
        """
        c = self.config
        if x.ndim != 3 or x.size(-1) != c.hidden_dim or x.device != self.in_norm.device:
            raise ValueError(f"x must be [B, M, {c.hidden_dim}] on the weights' device")
        if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("x must be FP32, BF16 or FP16")
        b, m, d = x.shape
        shared = c.kv_mode == "compressed_latent"
        tail = (c.head_dim,) if shared else (c.num_kv_heads, c.head_dim)
        if donor_k.ndim != len(tail) + 2 or donor_k.shape[0] != b or donor_k.shape[2:] != tail:
            raise ValueError(f"donor_k must have shape [B, N, {tail}]")
        slots = donor_k.size(1)
        if shared != (donor_v is None):
            raise ValueError("donor_v is required only for gqa")
        if donor_v is not None and donor_v.shape != (b, slots, c.num_kv_heads, c.resolved_value_head_dim):
            raise ValueError("donor_v must have shape [B, N, Hkv, dv]")
        if not donor_k.is_floating_point() or (donor_v is not None and not donor_v.is_floating_point()):
            raise ValueError("unpacked floating-point donor tensors are required")
        if sparse_indices is not None and (sparse_indices.ndim != 2 or sparse_indices.size(0) != b):
            raise ValueError("sparse_indices must have shape [B, K_sel]")
        count = slots if sparse_indices is None else sparse_indices.size(1)
        if block_positions.shape != (b, m):
            raise ValueError("block_positions must have shape [B, M]")
        if committed_lengths is not None and committed_lengths.shape != (b,):
            raise ValueError("committed_lengths must have shape [B]")
        if kv_valid is not None and kv_valid.shape != (b, count):
            raise ValueError("kv_valid must have shape [B, K_sel]")
        for index in (block_positions, sparse_indices, committed_lengths):
            if index is not None and index.dtype not in (torch.int32, torch.int64):
                raise ValueError("positions, sparse indices and lengths must be int32 or int64")
        if residual_add is not None and (residual_add.shape != x.shape or residual_add.dtype != x.dtype):
            raise ValueError("residual_add must match x shape and dtype")
        if draft_norm_weight is not None and draft_norm_weight.shape != (d,):
            raise ValueError("draft_norm_weight must have shape [D]")
        for arg in (
            block_positions,
            donor_k,
            donor_v,
            kv_valid,
            sparse_indices,
            committed_lengths,
            residual_add,
            draft_norm_weight,
        ):
            if arg is not None and arg.device != x.device:
                raise ValueError("tap inputs must be on the same device as x")
        if not b or not m:
            return torch.empty_like(x)

        scale = steering_scale
        delta = None
        if scale is not None and (pre_norm_residual_hook is not None or steering_delta is not None):
            device_scale = isinstance(scale, Tensor) and scale.device.type != "cpu"
            if device_scale or (bool(scale.any()) if isinstance(scale, Tensor) else scale != 0):
                if pre_norm_residual_hook is not None:
                    if device_scale:
                        steered = torch.cond(scale.any(), pre_norm_residual_hook, lambda t, s: t.clone(), (x, scale))
                    else:
                        steered = pre_norm_residual_hook(x, scale)
                    if steered.shape != x.shape or steered.device != x.device or steered.dtype != x.dtype:
                        raise ValueError("pre_norm_residual_hook must preserve shape, device and dtype")
                    x = steered
                if steering_delta is not None:
                    if steering_delta.shape != x.shape or steering_delta.device != x.device:
                        raise ValueError("steering_delta must match x shape and device")
                    delta = steering_delta
                    if isinstance(scale, Tensor):
                        if scale.ndim == 1 and scale.numel() == b:
                            scale = scale[:, None]
                        elif scale.ndim == 3 and scale.size(-1) == 1:
                            scale = scale.squeeze(-1)
                        scale = scale.to(device=x.device, dtype=torch.float32).expand(b, m)
                    else:
                        scale = float(scale)

        args = (
            block_positions,
            donor_k,
            donor_v,
            kv_valid,
            sparse_indices,
            committed_lengths,
            residual_add,
            draft_norm_weight,
        )
        if _TRITON_AVAILABLE and x.is_cuda and not force_reference_path:
            return self._triton_forward(x, *args, delta, scale if delta is not None else None)
        if delta is not None:
            if isinstance(scale, Tensor):
                step = torch.where(scale[..., None] != 0, delta.float() * scale[..., None], 0.0)
            else:
                step = delta.float() * scale
            x = (x.float() + step).to(x.dtype)
        return self._torch_forward(x, *args)

    def _norm(self, x: Tensor, weight: Tensor) -> Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.config.norm_eps)
        return (xf * inv * weight.float()).to(x.dtype)

    @staticmethod
    def _rotate(x: Tensor, rotation: Tensor) -> None:
        # Only modify a fresh projection or accumulator, never a donor tensor.
        tail = x[..., -2 * rotation.size(-1) :]
        pairs = torch.view_as_complex(tail.float().contiguous().unflatten(-1, (-1, 2)))
        tail.copy_(torch.view_as_real(pairs * rotation).flatten(-2))

    def _online_attention(
        self,
        q: Tensor,
        live: Tensor,
        k: Tensor,
        v: Tensor | None,
        valid: Tensor | None,
        indices: Tensor | None,
        lengths: Tensor | None,
    ) -> Tensor:
        c = self.config
        b, m, h, dk = q.shape
        n, dv = c.num_kv_heads, c.resolved_value_head_dim
        grouped = q.float().view(b, m, n, h // n, dk)
        slots = k.shape[1]
        if v is None:
            k = k.unsqueeze(2)
        count = slots if indices is None else indices.shape[1]
        if lengths is not None:
            limit = (lengths.long() // c.kv_compress_ratio).clamp(0, slots)[:, None]
        if indices is not None:
            batch = torch.arange(b, device=q.device)[:, None]

        # The sink is already in the partition function but contributes no value.
        peak = self.attn_sink.float().view(1, 1, n, h // n, 1)
        mass = torch.ones_like(peak)
        acc = torch.zeros((b, m, n, h // n, dv), dtype=torch.float32, device=q.device)
        for start in range(0, count if slots else 0, _BLOCK_K):
            tile = slice(start, min(start + _BLOCK_K, count))
            keep = valid[:, tile].bool() if valid is not None else None
            if indices is None:
                keys = k[:, tile]
                values = None if v is None else v[:, tile]
                if lengths is not None:
                    inside = torch.arange(start, tile.stop, device=q.device) < limit
                    keep = inside if keep is None else keep & inside
            else:
                idx = indices[:, tile].long()
                inside = (idx >= 0) & (idx < (limit if lengths is not None else slots))
                keep = inside if keep is None else keep & inside
                safe = idx.clamp(0, slots - 1)
                keys = k[batch, safe]
                values = None if v is None else v[batch, safe]

            keys = keys.float()
            values = keys if values is None else values.float()
            scores = torch.einsum("bmngd,bknd->bmngk", grouped, keys) * (dk**-0.5)
            mask = live[:, :, None, None, None]
            if keep is not None:
                mask = mask & keep[:, None, None, None, :]
                # A zero probability must not propagate an invalid donor NaN.
                values = torch.where(keep[:, :, None, None], values, 0.0)
            scores.masked_fill_(~mask, -torch.inf)
            new_peak = torch.maximum(peak, scores.amax(-1, keepdim=True))
            alpha = (peak - new_peak).exp()
            p = scores.sub_(new_peak).exp_()
            mass = mass * alpha + p.sum(-1, keepdim=True)
            acc.mul_(alpha).add_(torch.einsum("bmngk,bknd->bmngd", p, values))
            peak = new_peak
        return acc.div_(mass).view(b, m, h, dv).to(q.dtype)

    def _torch_forward(
        self,
        x: Tensor,
        pos: Tensor,
        k: Tensor,
        v: Tensor | None,
        valid: Tensor | None,
        indices: Tensor | None,
        lengths: Tensor | None,
        residual: Tensor | None,
        norm: Tensor | None,
    ) -> Tensor:
        c = self.config
        live = pos >= 0
        x_norm = self._norm(torch.where(live[..., None], x, 0.0), self.in_norm)
        low = self._norm(F.linear(x_norm, self.q_down.to(x.dtype)), self.q_norm)
        q = F.linear(low, self.q_up.to(x.dtype)).unflatten(-1, (c.num_heads, c.head_dim))
        if c.rope_head_dim:
            table = self._rope[pos.long().clamp(0, c.max_seq_len - 1)].float()
            rotation = torch.view_as_complex(table.unflatten(-1, (-1, 2))).unsqueeze(2)
            self._rotate(q, rotation)
        attended = self._online_attention(q, live, k, v, valid, indices, lengths)
        if c.rope_head_dim and c.resolved_inverse_rope:
            self._rotate(attended, rotation.conj())
        low = F.linear(attended.flatten(2), self.o_down.to(x.dtype))
        out = F.linear(low, self.o_up.to(x.dtype))
        if residual is not None:
            out = residual + out
        if norm is not None:
            out = self._norm(out, norm)
        return torch.where(live[..., None], out, 0.0)

    def _triton_forward(
        self,
        x: Tensor,
        pos: Tensor,
        k: Tensor,
        v: Tensor | None,
        valid: Tensor | None,
        indices: Tensor | None,
        lengths: Tensor | None,
        residual: Tensor | None,
        norm: Tensor | None,
        delta: Tensor | None,
        scale: Tensor | float | None,
    ) -> Tensor:
        c = self.config
        b, m, d = x.shape
        rows, h = b * m, c.num_heads
        dk, dv = c.head_dim, c.resolved_value_head_dim
        bd = max(32, triton.next_power_of_2(d))
        pos = pos.contiguous()
        tensor_scale = isinstance(scale, Tensor)
        # The public entry point gates CUDA. The interpreter also calls this method directly.
        if self._use_tc:
            normalized = x.new_empty((rows, d))
            _fused_masked_rmsnorm_steer_kernel[(rows,)](
                x.contiguous(),
                pos,
                self.in_norm,
                normalized,
                None if delta is None else delta.contiguous(),
                scale,
                M=m,
                D=d,
                EPS=c.norm_eps,
                BD=bd,
                TENSOR_SCALE=tensor_scale,
                SCALE_B=scale.stride(0) if tensor_scale else 0,
                SCALE_M=scale.stride(1) if tensor_scale else 0,
                num_warps=8,
            )
            low = _project_down(normalized, self._projection("q_down", x.dtype), self.q_norm, c.norm_eps)
        else:
            low = x.new_empty((rows, c.q_rank))
            _fused_masked_rmsnorm_q_down_q_norm_kernel[(rows,)](
                x.contiguous(),
                pos,
                self.in_norm,
                self.q_down,
                self.q_norm,
                low,
                None if delta is None else delta.contiguous(),
                scale,
                M=m,
                D=d,
                R=c.q_rank,
                EPS=c.norm_eps,
                BD=bd,
                BR=triton.next_power_of_2(c.q_rank),
                BK=32,
                TENSOR_SCALE=tensor_scale,
                SCALE_B=scale.stride(0) if tensor_scale else 0,
                SCALE_M=scale.stride(1) if tensor_scale else 0,
                num_warps=8,
                num_stages=1,
            )
        q = x.new_empty((rows, h, dk))
        _fused_q_up_donor_rope_kernel[(h, triton.cdiv(dk, 64), triton.cdiv(rows, 16))](
            low,
            self._projection("q_up", x.dtype),
            pos,
            self._rope,
            q,
            ROWS=rows,
            H=h,
            DK=dk,
            R=c.q_rank,
            ROT=c.rope_head_dim,
            LIMIT=c.max_seq_len,
            BM=16,
            BN=64,
            BK=64,
            num_warps=4,
            num_stages=2,
        )
        attended = x.new_empty((rows, h, dv))
        count = k.size(1) if indices is None else indices.size(1)
        inputs = (
            q,
            k,
            v,
            self.attn_sink,
            pos,
            self._rope,
            None if valid is None else valid.contiguous(),
            None if indices is None else indices.contiguous(),
            None if lengths is None else lengths.contiguous(),
        )
        geometry = {
            "M": m,
            "H": h,
            "KV_HEADS": c.num_kv_heads,
            "SLOTS": k.size(1),
            "K_SEL": count if k.size(1) else 0,
            "RATIO": c.kv_compress_ratio,
            "K_STRIDES": k.stride(),
            "V_STRIDES": () if v is None else v.stride(),
            "DK": dk,
            "DV": dv,
            "ROT": c.rope_head_dim if c.resolved_inverse_rope else 0,
            "LIMIT": c.max_seq_len,
            "SCALE": dk**-0.5,
        }
        out = x.new_empty(x.shape)
        residual = None if residual is None else residual.contiguous()
        norm = None if norm is None else norm.contiguous()
        if self._use_tc:
            _grouped_attention(inputs, geometry, attended)
            o_low = _project_down(attended.view(rows, h * dv), self._projection("o_down", x.dtype), None, c.norm_eps)
            _project_output(o_low, self._projection("o_up", x.dtype), pos, residual, norm, out, c.norm_eps)
            return out

        _fused_sink_flash_xattn_inv_rope_kernel[(rows, h)](
            *inputs,
            attended,
            **geometry,
            BLOCK_K=_BLOCK_K,
            BDK=max(2, triton.next_power_of_2(dk)),
            BDV=max(2, triton.next_power_of_2(dv)),
            num_warps=16 if max(dk, dv) > 256 else 4,
            num_stages=1,
        )
        _fused_o_down_o_up_residual_epilogue_kernel[(rows,)](
            attended,
            self.o_down,
            self.o_up,
            pos,
            residual,
            norm,
            out,
            WIDTH=h * dv,
            D=d,
            R=c.o_rank,
            EPS=c.norm_eps,
            BD=bd,
            BR=max(4, triton.next_power_of_2(c.o_rank)),
            BK=32,
            num_warps=8,
            num_stages=1,
        )
        return out


if _TRITON_AVAILABLE:

    def _project_down(x: Tensor, weight: Tensor, norm: Tensor | None, eps: float) -> Tensor:
        rows, width = x.shape
        rank = weight.size(0)
        bn = 32
        if rows <= 32:
            bm, bk, splits = 16, 128, 16
        elif rows <= 128:
            bm, bk, splits = 32, 64, 4
        else:
            bm, bk, splits = 16, 64, 1
        splits = min(splits, triton.cdiv(width, bk))
        low = x.new_empty((rows, rank))
        partial = low if splits == 1 else x.new_empty((splits, rows, rank), dtype=torch.float32)
        _tc_splitk_gemm_kernel[(triton.cdiv(rank, bn), splits, triton.cdiv(rows, bm))](
            x,
            weight,
            partial,
            ROWS=rows,
            N=rank,
            K=width,
            BM=bm,
            BN=bn,
            BK=bk,
            SPLITS=splits,
            num_warps=4,
            num_stages=2,
        )
        if splits > 1 or norm is not None:
            _reduce_rmsnorm_kernel[(rows,)](
                partial,
                norm,
                low,
                ROWS=rows,
                R=rank,
                EPS=eps,
                SPLITS=splits,
                BR=triton.next_power_of_2(rank),
                BS=triton.next_power_of_2(splits),
                num_warps=4,
            )
        return low

    @triton.jit
    def _normalized_row(
        X,
        InNorm,
        Delta,
        Scale,
        row,
        M: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BD: tl.constexpr,
        TENSOR_SCALE: tl.constexpr,
        SCALE_B: tl.constexpr,
        SCALE_M: tl.constexpr,
    ):
        d = tl.arange(0, BD)
        x = tl.load(X + row * D + d, mask=d < D, other=0.0).to(tl.float32)
        if Delta is not None:
            if TENSOR_SCALE:
                scale = tl.load(Scale + (row // M) * SCALE_B + (row % M) * SCALE_M).to(tl.float32)
            else:
                scale = Scale
            if scale != 0.0:
                step = tl.load(Delta + row * D + d, mask=d < D, other=0.0).to(tl.float32)
                x = (x + step * scale).to(X.dtype.element_ty).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        w = tl.load(InNorm + d, mask=d < D, other=0.0).to(tl.float32)
        return (x * inv * w).to(X.dtype.element_ty)

    @triton.jit
    def _fused_masked_rmsnorm_steer_kernel(
        X,
        Pos,
        InNorm,
        Out,
        Delta,
        Scale,
        M: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BD: tl.constexpr,
        TENSOR_SCALE: tl.constexpr,
        SCALE_B: tl.constexpr,
        SCALE_M: tl.constexpr,
    ):
        row = tl.program_id(0)
        d = tl.arange(0, BD)
        if tl.load(Pos + row) < 0:
            tl.store(Out + row * D + d, 0.0, mask=d < D)
            return
        x = _normalized_row(X, InNorm, Delta, Scale, row, M, D, EPS, BD, TENSOR_SCALE, SCALE_B, SCALE_M)
        tl.store(Out + row * D + d, x, mask=d < D)

    @triton.jit
    def _dot(a, b, acc):
        if a.dtype == tl.float32:
            return tl.dot(a, b, acc, input_precision="ieee")
        return tl.dot(a, b, acc)

    @triton.jit
    def _linear_tile(
        X,
        W,
        row,
        col,
        split,
        ROWS: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        acc = tl.zeros((BM, BN), tl.float32)
        # Interleave whole K tiles. A split never reads into its neighbour, even on ragged K.
        for start in range(0, K, SPLITS * BK):
            k = start + split * BK + tl.arange(0, BK)
            a = tl.load(X + row[:, None] * K + k[None, :], mask=(row[:, None] < ROWS) & (k[None, :] < K), other=0.0)
            w = tl.load(W + col[:, None] * K + k[None, :], mask=(col[:, None] < N) & (k[None, :] < K), other=0.0)
            acc = _dot(a, tl.trans(w), acc)
        return acc

    @triton.jit
    def _tc_splitk_gemm_kernel(
        X,
        W,
        Partial,
        ROWS: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        col = tl.program_id(0) * BN + tl.arange(0, BN)
        split = tl.program_id(1)
        row = tl.program_id(2) * BM + tl.arange(0, BM)
        acc = _linear_tile(X, W, row, col, split, ROWS, N, K, BM, BN, BK, SPLITS)
        dest = Partial + (split * ROWS + row[:, None]) * N + col[None, :]
        tl.store(dest, acc, mask=(row[:, None] < ROWS) & (col[None, :] < N))

    @triton.jit
    def _reduce_rmsnorm_kernel(
        Partial,
        Norm,
        Low,
        ROWS: tl.constexpr,
        R: tl.constexpr,
        EPS: tl.constexpr,
        SPLITS: tl.constexpr,
        BR: tl.constexpr,
        BS: tl.constexpr,
    ):
        row = tl.program_id(0)
        r = tl.arange(0, BR)
        s = tl.arange(0, BS)
        parts = tl.load(
            Partial + (s[:, None] * ROWS + row) * R + r[None, :],
            mask=(s[:, None] < SPLITS) & (r[None, :] < R),
            other=0.0,
        )
        value = tl.sum(parts.to(tl.float32), 0)
        if Norm is not None:
            # Match the reference linear output rounding before rank RMSNorm.
            value = value.to(Low.dtype.element_ty).to(tl.float32)
            inv = tl.rsqrt(tl.sum(value * value, 0) / R + EPS)
            value = value * inv * tl.load(Norm + r, mask=r < R, other=0.0).to(tl.float32)
        tl.store(Low + row * R + r, value, mask=r < R)

    @triton.jit
    def _fused_masked_rmsnorm_q_down_q_norm_kernel(
        X,
        Pos,
        InNorm,
        Down,
        QNorm,
        Low,
        Delta,
        Scale,
        M: tl.constexpr,
        D: tl.constexpr,
        R: tl.constexpr,
        EPS: tl.constexpr,
        BD: tl.constexpr,
        BR: tl.constexpr,
        BK: tl.constexpr,
        TENSOR_SCALE: tl.constexpr,
        SCALE_B: tl.constexpr,
        SCALE_M: tl.constexpr,
    ):
        row = tl.program_id(0)
        r = tl.arange(0, BR)
        if tl.load(Pos + row) < 0:
            tl.store(Low + row * R + r, 0.0, mask=r < R)
            return

        normalized = _normalized_row(X, InNorm, Delta, Scale, row, M, D, EPS, BD, TENSOR_SCALE, SCALE_B, SCALE_M)

        # Retain the whole row in the CTA; stream only the projection weights.
        partial = tl.zeros((BR, BK), tl.float32)
        for start in range(0, D, BK):
            cols = start + tl.arange(0, BK)
            a = tl.gather(normalized, cols, axis=0).to(tl.float32)
            down = tl.load(
                Down + r[:, None] * D + cols[None, :], mask=(r[:, None] < R) & (cols[None, :] < D), other=0.0
            )
            partial += down.to(X.dtype.element_ty).to(tl.float32) * a[None, :]
        low = tl.sum(partial, 1).to(X.dtype.element_ty).to(tl.float32)
        inv_low = tl.rsqrt(tl.sum(low * low, 0) / R + EPS)
        q_weight = tl.load(QNorm + r, mask=r < R, other=0.0).to(tl.float32)
        tl.store(Low + row * R + r, low * inv_low * q_weight, mask=r < R)

    @triton.jit
    def _rotate_tail_tile(
        data,
        pos,
        Table,
        first,
        WIDTH: tl.constexpr,
        ROT: tl.constexpr,
        LIMIT: tl.constexpr,
        SIGN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pair = first + 2 * tl.arange(0, BN // 2) - (WIDTH - ROT)
        offsets = tl.minimum(tl.maximum(pos, 0), LIMIT - 1)[:, None] * ROT + pair[None, :]
        rotate = (pair[None, :] >= 0) & (pair[None, :] < ROT) & (pos[:, None] >= 0)
        cos = tl.load(Table + offsets, mask=rotate, other=1.0).to(tl.float32)
        sin = tl.load(Table + offsets + 1, mask=rotate, other=0.0).to(tl.float32) * SIGN
        a, b = tl.split(tl.reshape(data, (BM, BN // 2, 2)))
        return tl.reshape(tl.join(a * cos - b * sin, b * cos + a * sin), (BM, BN))

    @triton.jit
    def _fused_q_up_donor_rope_kernel(
        Low,
        Up,
        Pos,
        Table,
        Q,
        ROWS: tl.constexpr,
        H: tl.constexpr,
        DK: tl.constexpr,
        R: tl.constexpr,
        ROT: tl.constexpr,
        LIMIT: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        head = tl.program_id(0)
        # Left-pad odd head widths so that no tile straddles a rotary pair.
        first = tl.program_id(1) * BN - DK % 2
        col = first + tl.arange(0, BN)
        row = tl.program_id(2) * BM + tl.arange(0, BM)
        pos = tl.load(Pos + row, mask=row < ROWS, other=-1)
        valid = (col >= 0) & (col < DK)
        acc = tl.zeros((BM, BN), tl.float32)
        for start in range(0, R, BK):
            r = start + tl.arange(0, BK)
            low = tl.load(Low + row[:, None] * R + r[None, :], mask=(pos[:, None] >= 0) & (r[None, :] < R), other=0.0)
            up = tl.load(
                Up + (head * DK + col[:, None]) * R + r[None, :], mask=valid[:, None] & (r[None, :] < R), other=0.0
            )
            acc = _dot(low, tl.trans(up.to(low.dtype)), acc)
        out = acc.to(Q.dtype.element_ty).to(tl.float32)
        if ROT > 0 and first + BN > DK - ROT:
            out = _rotate_tail_tile(out, pos, Table, first, DK, ROT, LIMIT, 1, BM, BN)
        addr = Q + (row[:, None] * H + head) * DK + col[None, :]
        tl.store(addr, tl.where(pos[:, None] >= 0, out, 0.0), mask=(row[:, None] < ROWS) & valid[None, :])

    def _grouped_attention(inputs: tuple, geometry: dict, attended: Tensor) -> None:
        rows, h, dv = attended.shape
        m, n = geometry["M"], geometry["KV_HEADS"]
        groups = (rows // m) * n
        bq = 16
        tiles = triton.cdiv(m * (h // n), bq)
        q, k, v, _, pos, table, _, _, _ = inputs
        width = max(geometry["DK"], dv)
        bd = min(128, triton.next_power_of_2(width))
        # The 64 x 512 native tile needs eight warps to avoid spilling. IEEE and
        # mixed-dtype tiles use FP32 operands and need a smaller working set.
        ieee = q.dtype == torch.float32 or k.dtype != q.dtype or (v is not None and v.dtype != q.dtype)
        if width > 512 or (ieee and width > 256):
            bk = 16
        elif ieee or groups * tiles < 16:
            bk = 32
        else:
            bk = _BLOCK_K
        # Partition KV only while query tiles alone cannot fill a wave of CTAs.
        splits = min(16, triton.cdiv(128, groups * tiles), max(1, triton.cdiv(geometry["K_SEL"], bk)))
        partial, stats = attended, None
        if splits > 1:
            partial = attended.new_empty((splits, rows * h, dv), dtype=torch.float32)
            stats = attended.new_empty((2, splits, rows * h), dtype=torch.float32)
        _fused_sink_flash_xattn_inv_rope_tc_kernel[(groups, tiles, splits)](
            *inputs,
            partial,
            stats,
            **geometry,
            QUERIES=rows * h,
            BQ=bq,
            BK=bk,
            BD=bd,
            SPLITS=splits,
            num_warps=8 if width > 256 else 4,
            num_stages=1,
        )
        if splits > 1:
            _merge_sink_attention_kernel[(rows * h, triton.cdiv(dv, bd))](
                partial,
                stats,
                pos,
                table,
                attended,
                QUERIES=rows * h,
                H=h,
                DV=dv,
                ROT=geometry["ROT"],
                LIMIT=geometry["LIMIT"],
                SPLITS=splits,
                BS=triton.next_power_of_2(splits),
                BD=bd,
                num_warps=4,
            )

    @triton.jit
    def _selected_slots(Valid, Indices, batch, col, limit, K_SEL: tl.constexpr):
        keep = col < K_SEL
        if Valid is not None:
            keep = keep & (tl.load(Valid + batch * K_SEL + col, mask=keep, other=0) != 0)
        if Indices is not None:
            slot = tl.load(Indices + batch * K_SEL + col, mask=keep, other=-1)
        else:
            slot = col
        keep = keep & (slot >= 0) & (slot < limit)
        return tl.where(keep, slot, 0).to(tl.int64), keep

    @triton.jit
    def _store_attended(
        Attended,
        Table,
        result,
        query,
        pos,
        first,
        valid,
        DV: tl.constexpr,
        ROT: tl.constexpr,
        LIMIT: tl.constexpr,
        BQ: tl.constexpr,
        BD: tl.constexpr,
    ):
        d = first + tl.arange(0, BD)
        if ROT > 0 and first + BD > DV - ROT:
            result = result.to(Attended.dtype.element_ty).to(tl.float32)
            result = _rotate_tail_tile(result, pos, Table, first, DV, ROT, LIMIT, -1, BQ, BD)
        tl.store(
            Attended + query[:, None] * DV + d[None, :],
            tl.where(pos[:, None] >= 0, result, 0.0),
            mask=valid[:, None] & (d[None, :] >= 0) & (d[None, :] < DV),
        )

    @triton.jit
    def _fused_sink_flash_xattn_inv_rope_tc_kernel(
        Q,
        K,
        V,
        Sink,
        Pos,
        Table,
        Valid,
        Indices,
        Lengths,
        Out,
        Stats,
        M: tl.constexpr,
        H: tl.constexpr,
        KV_HEADS: tl.constexpr,
        SLOTS: tl.constexpr,
        K_SEL: tl.constexpr,
        RATIO: tl.constexpr,
        K_STRIDES: tl.constexpr,
        V_STRIDES: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        ROT: tl.constexpr,
        LIMIT: tl.constexpr,
        SCALE: tl.constexpr,
        QUERIES: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        group: tl.constexpr = H // KV_HEADS
        batch = tl.program_id(0) // KV_HEADS
        kv_head = tl.program_id(0) % KV_HEADS
        local = tl.program_id(1) * BQ + tl.arange(0, BQ)
        split = tl.program_id(2)
        row = batch * M + local // group
        head = kv_head * group + local % group
        query = row * H + head
        valid = local < M * group
        pos = tl.load(Pos + row, mask=valid, other=-1)
        live = pos >= 0
        if Lengths is not None:
            limit = tl.minimum(SLOTS, tl.maximum(0, tl.load(Lengths + batch)) // RATIO)
        else:
            limit = SLOTS

        # Keep each Q fragment across the KV loop. Left padding keeps odd-width rotary pairs intact.
        q = ()
        for i in tl.static_range(tl.cdiv(DK, BD)):
            d = i * BD - DK % 2 + tl.arange(0, BD)
            a = tl.load(
                Q + query[:, None] * DK + d[None, :],
                mask=live[:, None] & (d[None, :] >= 0) & (d[None, :] < DK),
                other=0.0,
            )
            if Q.dtype.element_ty != K.dtype.element_ty:
                a = a.to(tl.float32)
            q += (a,)
        acc = ()
        for j in tl.static_range(tl.cdiv(DV, BD)):
            acc += (tl.zeros((BQ, BD), tl.float32),)
        # All splits use the sink as a finite lower bound; only split zero counts its mass.
        peak = tl.load(Sink + head).to(tl.float32)
        mass = tl.full((BQ,), 1.0, tl.float32) * (split == 0).to(tl.float32)
        for start in range(0, K_SEL, BK * SPLITS):
            col = start + split * BK + tl.arange(0, BK)
            slot, keep = _selected_slots(Valid, Indices, batch, col, limit, K_SEL)
            base = batch * K_STRIDES[0] + slot * K_STRIDES[1] + kv_head * K_STRIDES[-2]
            keys = ()
            s = tl.zeros((BQ, BK), tl.float32)
            for i in tl.static_range(tl.cdiv(DK, BD)):
                d = i * BD - DK % 2 + tl.arange(0, BD)
                key = tl.load(
                    K + base[:, None] + d[None, :] * K_STRIDES[-1],
                    mask=keep[:, None] & (d[None, :] >= 0) & (d[None, :] < DK),
                    other=0.0,
                )
                key = key.to(q[i].dtype)
                s = _dot(q[i], tl.trans(key), s)
                if V is None:
                    keys += (key,)
            s = tl.where(live[:, None] & keep[None, :], s * SCALE, -float("inf"))
            new_peak = tl.maximum(peak, tl.max(s, 1))
            alpha = tl.exp(peak - new_peak)
            p = tl.exp(s - new_peak[:, None])
            mass = mass * alpha + tl.sum(p, 1)
            peak = new_peak
            updated = ()
            for j in tl.static_range(tl.cdiv(DV, BD)):
                if V is None:
                    values = keys[j]
                else:
                    vbase = batch * V_STRIDES[0] + slot * V_STRIDES[1] + kv_head * V_STRIDES[2]
                    vdim = j * BD - DV % 2 + tl.arange(0, BD)
                    values = tl.load(
                        V + vbase[:, None] + vdim[None, :] * V_STRIDES[3],
                        mask=keep[:, None] & (vdim[None, :] >= 0) & (vdim[None, :] < DV),
                        other=0.0,
                    )
                    if V.dtype.element_ty != Q.dtype.element_ty:
                        values = values.to(tl.float32)
                hi = p.to(values.dtype)
                tile = _dot(hi, values, acc[j] * alpha[:, None])
                if values.dtype == tl.bfloat16:
                    # A single BF16 probability rounding exceeds the bridge's error budget.
                    lo = (p - hi.to(tl.float32)).to(tl.bfloat16)
                    tile = _dot(lo, values, tile)
                updated += (tile,)
            acc = updated

        offset = split * QUERIES + query
        if Stats is not None:
            tl.store(Stats + offset, peak, mask=valid)
            tl.store(Stats + SPLITS * QUERIES + offset, mass, mask=valid)
        for j in tl.static_range(tl.cdiv(DV, BD)):
            first = j * BD - DV % 2
            if Stats is not None:
                vd = first + tl.arange(0, BD)
                tl.store(
                    Out + offset[:, None] * DV + vd[None, :],
                    acc[j],
                    mask=valid[:, None] & (vd[None, :] >= 0) & (vd[None, :] < DV),
                )
            else:
                _store_attended(Out, Table, acc[j] / mass[:, None], query, pos, first, valid, DV, ROT, LIMIT, BQ, BD)

    @triton.jit
    def _merge_sink_attention_kernel(
        Partial,
        Stats,
        Pos,
        Table,
        Attended,
        QUERIES: tl.constexpr,
        H: tl.constexpr,
        DV: tl.constexpr,
        ROT: tl.constexpr,
        LIMIT: tl.constexpr,
        SPLITS: tl.constexpr,
        BS: tl.constexpr,
        BD: tl.constexpr,
    ):
        query = tl.program_id(0)
        first = tl.program_id(1) * BD - DV % 2
        d = first + tl.arange(0, BD)
        s = tl.arange(0, BS)
        offset = s * QUERIES + query
        peak = tl.load(Stats + offset, mask=s < SPLITS, other=-float("inf"))
        mass = tl.load(Stats + SPLITS * QUERIES + offset, mask=s < SPLITS, other=0.0)
        alpha = tl.exp(peak - tl.max(peak, 0))
        parts = tl.load(
            Partial + offset[:, None] * DV + d[None, :],
            mask=(s[:, None] < SPLITS) & (d[None, :] >= 0) & (d[None, :] < DV),
            other=0.0,
        )
        result = tl.sum(parts * alpha[:, None], 0) / tl.sum(mass * alpha, 0)
        pos = tl.load(Pos + query // H)
        _store_attended(
            Attended,
            Table,
            result[None, :],
            query[None],
            pos[None],
            first,
            (query < QUERIES)[None],
            DV,
            ROT,
            LIMIT,
            1,
            BD,
        )

    @triton.jit
    def _fused_sink_flash_xattn_inv_rope_kernel(
        Q,
        K,
        V,
        Sink,
        Pos,
        Table,
        Valid,
        Indices,
        Lengths,
        Attended,
        M: tl.constexpr,
        H: tl.constexpr,
        KV_HEADS: tl.constexpr,
        SLOTS: tl.constexpr,
        K_SEL: tl.constexpr,
        RATIO: tl.constexpr,
        K_STRIDES: tl.constexpr,
        V_STRIDES: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        ROT: tl.constexpr,
        LIMIT: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BDK: tl.constexpr,
        BDV: tl.constexpr,
    ):
        row, head = tl.program_id(0), tl.program_id(1)
        batch = row // M
        kv_head = head // (H // KV_HEADS)
        pos = tl.load(Pos + row)
        dv = tl.arange(0, BDV) - DV % 2
        out = Attended + (row * H + head) * DV + dv
        if pos < 0:
            tl.store(out, 0.0, mask=(dv >= 0) & (dv < DV))
            return

        dk = tl.arange(0, BDK) - DK % 2
        q = tl.load(Q + (row * H + head) * DK + dk, mask=(dk >= 0) & (dk < DK), other=0.0).to(tl.float32)
        if Lengths is not None:
            limit = tl.minimum(SLOTS, tl.maximum(0, tl.load(Lengths + batch)) // RATIO)
        else:
            limit = SLOTS
        peak = tl.load(Sink + head).to(tl.float32)
        mass = 1.0
        acc = tl.zeros((BDV,), tl.float32)
        for start in range(0, K_SEL, BLOCK_K):
            col = start + tl.arange(0, BLOCK_K)
            safe, keep = _selected_slots(Valid, Indices, batch, col, limit, K_SEL)
            base = batch * K_STRIDES[0] + safe * K_STRIDES[1] + kv_head * K_STRIDES[-2]
            keys = tl.load(
                K + base[:, None] + dk[None, :] * K_STRIDES[-1],
                mask=keep[:, None] & (dk[None, :] >= 0) & (dk[None, :] < DK),
                other=0.0,
            ).to(tl.float32)
            s = tl.where(keep, tl.sum(keys * q[None, :], 1) * SCALE, -float("inf"))
            new_peak = tl.maximum(peak, tl.max(s, 0))
            alpha = tl.exp(peak - new_peak)
            p = tl.exp(s - new_peak)
            mass = mass * alpha + tl.sum(p, 0)
            if V is None:
                values = keys
            else:
                v_base = batch * V_STRIDES[0] + safe * V_STRIDES[1] + kv_head * V_STRIDES[2]
                values = tl.load(
                    V + v_base[:, None] + dv[None, :] * V_STRIDES[3],
                    mask=keep[:, None] & (dv[None, :] >= 0) & (dv[None, :] < DV),
                    other=0.0,
                ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * values, 0)
            peak = new_peak

        result = (acc / mass).to(Attended.dtype.element_ty).to(tl.float32)
        if ROT > 0:
            rotated = _rotate_tail_tile(
                tl.reshape(result, (1, BDV)), pos[None], Table, -(DV % 2), DV, ROT, LIMIT, -1, 1, BDV
            )
            result = tl.reshape(rotated, (BDV,))
        tl.store(out, result, mask=(dv >= 0) & (dv < DV))

    def _project_output(
        low: Tensor,
        weight: Tensor,
        pos: Tensor,
        residual: Tensor | None,
        norm: Tensor | None,
        out: Tensor,
        eps: float,
    ) -> None:
        rows, rank = low.shape
        d = weight.size(0)
        bm = 16 if rows <= 32 else 32
        bn = 32 if rows <= 16 else 64
        tiles = triton.cdiv(d, bn)
        ss = None if norm is None else low.new_empty((rows, tiles), dtype=torch.float32)
        _fused_o_up_residual_tc_kernel[(tiles, triton.cdiv(rows, bm))](
            low,
            weight,
            pos,
            residual,
            out,
            ss,
            ROWS=rows,
            D=d,
            R=rank,
            BM=bm,
            BN=bn,
            BK=64,
            num_warps=4,
            num_stages=2,
        )
        if norm is not None:
            _final_rmsnorm_kernel[(rows,)](
                out,
                ss,
                norm,
                pos,
                D=d,
                EPS=eps,
                TILES=tiles,
                BD=triton.next_power_of_2(d),
                BT=triton.next_power_of_2(tiles),
                num_warps=8,
            )

    @triton.jit
    def _fused_o_up_residual_tc_kernel(
        Low,
        W,
        Pos,
        Residual,
        Out,
        SS,
        ROWS: tl.constexpr,
        D: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        d = tile * BN + tl.arange(0, BN)
        row = tl.program_id(1) * BM + tl.arange(0, BM)
        acc = _linear_tile(Low, W, row, d, 0, ROWS, D, R, BM, BN, BK, 1)
        result = acc.to(Out.dtype.element_ty).to(tl.float32)
        live = tl.load(Pos + row, mask=row < ROWS, other=-1) >= 0
        offsets = row[:, None] * D + d[None, :]
        active = live[:, None] & (d[None, :] < D)
        if Residual is not None:
            res = tl.load(Residual + offsets, mask=active, other=0.0).to(tl.float32)
            result = (res + result).to(Out.dtype.element_ty).to(tl.float32)
        result = tl.where(active, result, 0.0)
        tl.store(Out + offsets, result, mask=(row[:, None] < ROWS) & (d[None, :] < D))
        if SS is not None:
            tl.store(SS + row * tl.cdiv(D, BN) + tile, tl.sum(result * result, 1), mask=row < ROWS)

    @triton.jit
    def _final_rmsnorm_kernel(
        Out,
        SS,
        Norm,
        Pos,
        D: tl.constexpr,
        EPS: tl.constexpr,
        TILES: tl.constexpr,
        BD: tl.constexpr,
        BT: tl.constexpr,
    ):
        row = tl.program_id(0)
        if tl.load(Pos + row) < 0:
            return
        t = tl.arange(0, BT)
        sums = tl.load(SS + row * TILES + t, mask=t < TILES, other=0.0)
        inv = tl.rsqrt(tl.sum(sums, 0) / D + EPS)
        d = tl.arange(0, BD)
        x = tl.load(Out + row * D + d, mask=d < D, other=0.0).to(tl.float32)
        w = tl.load(Norm + d, mask=d < D, other=0.0).to(tl.float32)
        tl.store(Out + row * D + d, x * inv * w, mask=d < D)

    @triton.jit
    def _fused_o_down_o_up_residual_epilogue_kernel(
        Attended,
        Down,
        UpT,
        Pos,
        Residual,
        Norm,
        Out,
        WIDTH: tl.constexpr,
        D: tl.constexpr,
        R: tl.constexpr,
        EPS: tl.constexpr,
        BD: tl.constexpr,
        BR: tl.constexpr,
        BK: tl.constexpr,
    ):
        row = tl.program_id(0)
        d = tl.arange(0, BD)
        dst = Out + row * D + d
        if tl.load(Pos + row) < 0:
            tl.store(dst, 0.0, mask=d < D)
            return

        r = tl.arange(0, BR)
        partial = tl.zeros((BR, BK), tl.float32)
        for start in range(0, WIDTH, BK):
            col = start + tl.arange(0, BK)
            a = tl.load(Attended + row * WIDTH + col, mask=col < WIDTH, other=0.0).to(tl.float32)
            w = tl.load(
                Down + r[:, None] * WIDTH + col[None, :], mask=(r[:, None] < R) & (col[None, :] < WIDTH), other=0.0
            )
            partial += w.to(Out.dtype.element_ty).to(tl.float32) * a[None, :]
        low = tl.sum(partial, 1).to(Out.dtype.element_ty).to(tl.float32)

        # Stream four rank channels at a time to keep the complete output row local for RMSNorm.
        result = tl.zeros((BD,), tl.float32)
        for start in range(0, R, 4):
            ranks = start + tl.arange(0, 4)
            part = tl.gather(low, ranks, axis=0)
            up = tl.load(UpT + ranks[:, None] * D + d[None, :], mask=(ranks[:, None] < R) & (d[None, :] < D), other=0.0)
            result += tl.sum(up.to(Out.dtype.element_ty).to(tl.float32) * part[:, None], 0)
        result = result.to(Out.dtype.element_ty).to(tl.float32)
        if Residual is not None:
            res = tl.load(Residual + row * D + d, mask=d < D, other=0.0).to(tl.float32)
            result = (res + result).to(Out.dtype.element_ty).to(tl.float32)
        if Norm is not None:
            inv = tl.rsqrt(tl.sum(result * result, 0) / D + EPS)
            result = result * inv * tl.load(Norm + d, mask=d < D, other=0.0).to(tl.float32)
        tl.store(dst, result, mask=d < D)


@dataclass(frozen=True)
class TapLaunchProfile:
    """Logical global-memory I/O at kernel boundaries, not hardware counter readings."""

    kernel_launches: int
    aux_stream_syncs: int
    hbm_read_bytes: int
    hbm_write_bytes: int
    intermediate_bytes: dict[str, int]

    @property
    def total_hbm_bytes(self) -> int:
        return self.hbm_read_bytes + self.hbm_write_bytes


def analyze_tap_launch_profile(
    batch: int, m_len: int, k_sel: int, config: FusedGlobalKVTapConfig
) -> dict[str, TapLaunchProfile]:
    """Count logical bytes for a live delta-only round, assuming reuse within each kernel.

    The four-launch profile models the original row kernels, not the split-K CUDA dispatch.
    BF16 inputs, activations and weights; FP32 sinks, scores, probabilities, rotary pairs
    and split partials. Each named intermediate is written once and consumed once. The
    prepared path counts MLA as one opaque operation and uses 288-byte packed records
    for the legacy shared 512-wide layout. Other geometries extrapolate with unpacked KV.
    See FLARE_V077_AUDIT.md for the launch boundaries and metadata conventions.
    """
    if batch < 1 or m_len < 1 or k_sel < 0:
        raise ValueError("expected positive batch and m_len and nonnegative k_sel")
    c = config
    rows, slots = batch * m_len, batch * k_sel
    h, dk, dv = c.num_heads, c.head_dim, c.resolved_value_head_dim
    x, q_low, o_low = (2 * rows * dim for dim in (c.hidden_dim, c.q_rank, c.o_rank))
    q, attended = 2 * rows * h * dk, 2 * rows * h * dv
    scores = 4 * rows * h * k_sel
    pos, rotation = 8 * rows, 4 * rows * c.rope_head_dim
    inverse = rotation if c.resolved_inverse_rope else 0
    shared = c.kv_mode == "compressed_latent"
    kv = 2 * slots * c.num_kv_heads * (dk + dv)
    fused_kv = kv // 2 if shared else kv
    weights = 2 * c.parameter_count() + 2 * h

    def profile(launches: int, waits: int, inputs: int, **edges: int) -> TapLaunchProfile:
        intermediate = sum(edges.values())
        return TapLaunchProfile(launches, waits, weights + x + inputs + intermediate, x + intermediate, edges)

    unfused = {"x_norm": x, "masked_x": x, "q_raw": q_low, "q_low": q_low, "q": q}
    if rotation:
        unfused["q_rot"] = q
    unfused.update(scores=scores, masked_scores=scores, probs=scores, attended=attended)
    if inverse:
        unfused["attended_irope"] = attended
    unfused.update(o_low=o_low, delta=x)
    mask_and_rope = slots + rotation + inverse
    ref_pos = pos * (3 + bool(rotation) + bool(inverse))

    splits = next((s for s in (20, 16, 10, 8, 4) if c.hidden_dim % (128 * s) == 0), 1)
    # Selected int32 slot and page per key, int64 prefix per batch, two frequency reads.
    mapping = 8 * slots + 8 * batch + 4 * c.rope_head_dim
    packed_kv = 288 * slots if shared and dk == 512 else fused_kv
    return {
        "unfused_reference": profile(len(unfused) + 1, 0, kv + mask_and_rope + ref_pos, **unfused),
        "splitk_prepared_v075": profile(
            9,
            2,
            packed_kv + mapping + 3 * pos,
            x_norm=x,
            phys_slots=4 * rows * k_sel,
            idx_lens=4 * rows,
            angles=rotation,
            q_part=2 * splits * q_low,
            q_low=q_low,
            q=q,
            attended=attended,
            o_part=2 * (2 * h) * o_low,
            o_low=o_low,
        ),
        "fused_c1_fastpath": profile(
            4,
            0,
            fused_kv + mask_and_rope + 4 * pos,
            q_low=q_low,
            q=q,
            attended=attended,
        ),
    }


def estimate_litetree_c1_overhead(
    batch: int, depth: int = 7, top_k: int = 20, nodes: int = 8
) -> dict[str, int | float]:
    """Compare the Markov scorer's depth waves with same-stream, depth-batched scoring.

    Each wave launches gather/norm/prior, projection and post-projection, folding the
    previous depth's epilogue into the last launch. One epilogue drains the pipeline.
    At B=1 batching can save launch and event latency, but gives up overlap with VP
    shortlists. Device-dependent microseconds are not inferred from operation counts.
    Root/hidden preparation, VP selection, collectives and tree building are excluded.
    """
    if min(batch, depth, top_k) < 1 or nodes < 2:
        raise ValueError("expected positive batch, depth, top_k and at least two nodes")
    waves = min(depth, nodes - 1)
    pipelined = 3 * waves + 1
    # Gather, Wu/Wv, optional parent LN, bilinear, Markov bias, MLP, log-softmax/Hedge.
    batched = 6 + int(waves > 1)
    return {
        "depth_waves": waves,
        "candidate_rows": batch * waves * top_k,
        "score_elements": batch * waves * (top_k + 1) * top_k,
        "launches_per_depth": 3,
        "pipelined_launches": pipelined,
        "aux_stream_syncs": waves + 1,
        "batched_launches": batched,
        "batched_aux_stream_syncs": 0,
        "launches_saved": pipelined - batched,
    }
