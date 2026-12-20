# SPDX-License-Identifier: Apache-2.0
"""Optional GlobalKVTap dispatch without serving framework imports."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch


@dataclass(frozen=True)
class SoloDSparkTapRuntimeConfig:
    use_fused_global_kv_tap: bool = False
    fallback_to_reference: bool = True
    steering_scale: float | None = None
    enable_suffix_drafter: bool = False
    suffix_boost_logprob: float = 2.5
    suffix_min_match_len: int = 3


def _native_steering(runner):
    params = inspect.signature(getattr(runner, "forward", runner)).parameters
    return {"steering_scale", "steering_delta", "pre_norm_residual_hook"} <= params.keys()


@dataclass(frozen=True)
class ResolvedTap:
    runner: Any
    backend: str
    native_steering: bool

    def __call__(self, x, block_positions, donor_k, **kwargs):
        return run_global_kv_tap_with_steering(self, x, block_positions, donor_k, **kwargs)


def resolve_global_kv_tap_runner(
    tap_or_weights,
    *,
    use_fused: bool = False,
    fallback_to_reference: bool = True,
    config: Any = None,
) -> ResolvedTap:
    """Resolve once at preparation. CPU weights explicitly request the portable fused path."""
    tap = tap_or_weights
    if isinstance(tap, ResolvedTap):
        return tap
    if not callable(tap) and not isinstance(tap, Mapping):
        if config is None:
            config = SimpleNamespace(
                hidden_dim=tap.dim,
                num_heads=tap.num_heads,
                head_dim=tap.head_dim,
                q_rank=tap.q_rank,
                o_rank=tap.o_rank,
                donor_kv_layer=tap.kv_source_layer,
                donor_index_layer=tap.index_source_layer,
            )
        tap = {
            f"{name}.weight": getattr(tap, name)
            for name in ("in_norm", "q_down", "q_norm", "q_up", "o_down", "o_up")
        } | {"attn_sink": tap.attn_sink}
    if isinstance(config, Mapping):
        config = SimpleNamespace(**config)
    state = isinstance(tap, Mapping)
    if state and config is None:
        raise ValueError("tap weights require a geometry config")
    prefix = "mtp.2.global_kv_tap" if state and "attn_sink" not in tap else ""
    if use_fused:
        try:
            from .fused_global_kv_tap import _TRITON_AVAILABLE, FusedGlobalKVTap
        except ImportError:
            if not fallback_to_reference:
                raise
        else:
            if isinstance(tap, FusedGlobalKVTap):
                fused = tap
            elif state:
                fused = FusedGlobalKVTap.from_flat_state_dict(config, tap, prefix=prefix)
            elif hasattr(tap, "config") and hasattr(tap, "state_dict"):
                fused = FusedGlobalKVTap.from_reference_bridge(tap)
            else:
                fused = None
            if fused is not None and (not fused.in_norm.is_cuda or _TRITON_AVAILABLE):
                return ResolvedTap(fused, "fused_triton" if fused.in_norm.is_cuda else "fused_cpu", True)
            if not fallback_to_reference:
                raise RuntimeError("fused tap requires compatible weights and Triton for CUDA")
    if state:
        from training.global_kv_tap_reference import (
            GlobalKVTapBridge,
            GlobalKVTapConfig,
        )

        bridge = GlobalKVTapBridge(GlobalKVTapConfig(**vars(config))).to(next(iter(tap.values())).device)
        bridge.load_flat_state_dict(tap, prefix=prefix)
        tap = bridge
    return ResolvedTap(tap, "reference_fallback" if use_fused or state else "passthrough", _native_steering(tap))


def run_global_kv_tap_with_steering(
    runner,
    x,
    block_positions,
    donor_k,
    *,
    donor_v=None,
    kv_valid=None,
    sparse_indices=None,
    committed_lengths=None,
    steering_scale=None,
    steering_delta=None,
    pre_norm_residual_hook=None,
):
    """Steer only the tap input, never the residual to which the returned delta is added."""
    if isinstance(runner, ResolvedTap):
        native = runner.native_steering
        runner = runner.runner
    else:
        native = _native_steering(runner)
    kwargs = {}
    if donor_v is not None:
        kwargs["donor_v"] = donor_v
    if sparse_indices is not None:
        kwargs["sparse_indices"] = sparse_indices
    if committed_lengths is not None:
        kwargs["committed_lengths"] = committed_lengths
        if not native and sparse_indices is None:
            # The reference bridge only enforces lengths during sparse gathers.
            ratio = getattr(getattr(runner, "config", None), "kv_compress_ratio", 1)
            valid = torch.arange(donor_k.size(1), device=x.device) < committed_lengths[:, None] // ratio
            kv_valid = valid if kv_valid is None else valid & kv_valid.bool()
    if kv_valid is not None:
        kwargs["kv_valid"] = kv_valid

    scale = steering_scale
    if isinstance(scale, torch.Tensor):
        enabled = scale.device.type != "cpu" or bool(scale.any())
    else:
        enabled = scale is not None and scale != 0
    if enabled and (steering_delta is not None or pre_norm_residual_hook is not None):
        if native:
            kwargs.update(
                steering_scale=scale, steering_delta=steering_delta, pre_norm_residual_hook=pre_norm_residual_hook
            )
        else:
            live = block_positions >= 0
            steered = x
            if pre_norm_residual_hook is not None:
                if isinstance(scale, torch.Tensor) and scale.device.type != "cpu":
                    steered = torch.cond(scale.any(), pre_norm_residual_hook, lambda t, s: t.clone(), (x, scale))
                else:
                    steered = pre_norm_residual_hook(x, scale)
                if steered.shape != x.shape or steered.dtype != x.dtype or steered.device != x.device:
                    raise ValueError("pre-norm hook must preserve shape, dtype and device")
            if isinstance(scale, torch.Tensor):
                if scale.ndim == 1 and scale.numel() == x.size(0):
                    scale = scale[:, None]
                elif scale.ndim == 3 and scale.size(-1) == 1:
                    scale = scale.squeeze(-1)
                scale = scale.to(device=x.device, dtype=torch.float32).expand_as(live)
                live = live & (scale != 0)
                scale = scale[..., None]
            if steering_delta is not None:
                if steering_delta.shape != x.shape or steering_delta.device != x.device:
                    raise ValueError("steering_delta must match the hidden shape and device")
                steered = (steered.float() + scale * steering_delta.float()).to(x.dtype)
            x = torch.where(live[..., None], steered, x)
    return runner(x, block_positions, donor_k, **kwargs)
