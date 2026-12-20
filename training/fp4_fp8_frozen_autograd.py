#!/usr/bin/env python3
"""Frozen FP8 (E4M3 + UE8M0) and MXFP4 (E2M1 + UE8M0) autograd wrappers for DeepSeek-V4.1.

This module implements memory-efficient frozen-base linear layers for DeepSeek-V4.1-Flash-1214
on SM100 (B200) and CPU test environments:

- Dense / MLA / shared-expert / MTP main-projection weights are stored in FP8
  (`torch.float8_e4m3fn`, shape `[N, K]`) with 2D block scales
  (`torch.float8_e8m0fnu`, shape `[ceil(N / 32), ceil(K / 32)]`).
- Routed MoE expert weights are stored in packed MXFP4 (`torch.float4_e2m1fn_x2` or `int8`/`uint8`,
  shape `[N, K // 2]`, low nibble = even K index, high nibble = odd K index) with per-row 1x32
  block scales (`torch.float8_e8m0fnu`, shape `[N, K // 32]`).
- Forward optionally dispatches to DeepSeek-V4.1's native TileLang kernels (`act_quant`, `fp8_gemm`,
  `fp4_gemm`) on CUDA, falling back to chunked on-the-fly dequantization GEMM when TileLang is
  unavailable, when running on CPU, or when tensor shapes/dtypes are outside kernel constraints.
- Backward computes ONLY `dX = dY @ W_dequant` (zero `dW` since base weights are frozen), never
  stores input activations `x` for backward, chunks `W_dequant` along `N` to avoid persistent
  full-matrix BF16/FP32 copies in HBM, and optionally restricts backward matmuls to active draft
  rows via `active_row_mask`.
- `RowSelectiveLoRALinear` adds trainable FP32 LoRA factors `(lora_A, lora_B)` with per-row
  enablement (for packed `[V | P' | D]` one-pass training) and exact TP4 column/row-parallel
  autograd collectives.
"""

from __future__ import annotations

import importlib.util
import math
import os
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except (ImportError, OSError):
    triton = None  # type: ignore
    tl = None  # type: ignore
    _TRITON_AVAILABLE = False

FP8_BLOCK_SIZE = 32
FP4_BLOCK_SIZE = 32
FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0

# Exact E2M1 nibble decode table matching dsv41_meta/inference/convert.py:13-15.
_FP4_LUT_CPU = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)
_FP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_CHUNK_OUT_CACHE: dict[str, int] = {}
_MOE_DEQUANT_BYTES_CACHE: dict[str, int] = {}

# Optional native TileLang kernel bindings loaded lazily from dsv41_meta/inference/kernel.py.
_NATIVE_KERNELS: dict | None = None
_NATIVE_KERNELS_TRIED = False
_NATIVE_FP8_FAILED = False
_NATIVE_FP4_FAILED = False


def default_moe_dequant_bytes(device: torch.device | str | None = None) -> int:
    """Auto-size transient 3D expert dequantization cap from GPU HBM capacity (`DSV41_MOE_MAX_DEQUANT_MB`).

    On 180 GiB B200 / 268.6 GiB B300 GPUs, `10 GiB` allows all 192 TP2 routed experts
    (`192 x 4608 x 5120 x 2 B = 8.44 GiB`) to dequantize and execute in a single 3D Triton
    launch + single `F.grouped_mm` call without chunking or host synchronization.
    """
    env_mb = os.environ.get("DSV41_MOE_MAX_DEQUANT_MB")
    if env_mb:
        return max(64, int(env_mb)) * (1024 * 1024)

    dev = torch.device(device) if device is not None else None
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return 512 * 1024 * 1024
    key = str(dev)
    cached = _MOE_DEQUANT_BYTES_CACHE.get(key)
    if cached is not None:
        return cached
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    total_gib = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
    if total_gib >= 160.0:
        cap = 10 * (1024**3)
    elif total_gib >= 70.0:
        cap = 5 * (1024**3)
    else:
        cap = 2 * (1024**3)
    _MOE_DEQUANT_BYTES_CACHE[key] = cap
    return cap


def default_dequant_chunk_n(device: torch.device | str | None = None) -> int:
    """Auto-size dequantization chunk along `N` from GPU HBM capacity (overridable via `DSV41_DEQUANT_CHUNK_N`).

    On 268.6 GiB B300 / 180 GiB B200 GPUs, `16384` keeps every attention, MoE expert, shared
    expert, and MTP projection in a single fused dequant + cuBLAS GEMM without Python chunk loops.
    """
    env_override = os.environ.get("DSV41_DEQUANT_CHUNK_N")
    if env_override:
        return max(FP8_BLOCK_SIZE, int(env_override))

    dev = torch.device(device) if device is not None else None
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return 2048
    key = str(dev)
    cached = _CHUNK_OUT_CACHE.get(key)
    if cached is not None:
        return cached
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    total_gib = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
    if total_gib >= 160.0:
        chunk = 16384
    elif total_gib >= 70.0:
        chunk = 8192
    else:
        chunk = 4096
    _CHUNK_OUT_CACHE[key] = chunk
    return chunk


def _triton_dequant_enabled(tensor: torch.Tensor, out_dtype: torch.dtype) -> bool:
    return (
        _TRITON_AVAILABLE
        and tensor.is_cuda
        and out_dtype in (torch.bfloat16, torch.float32)
        and os.environ.get("DSV41_DISABLE_TRITON_DEQUANT", "0") != "1"
    )


if _TRITON_AVAILABLE:

    @triton.jit
    def _decode_e2m1_nibble_triton(nib):
        """Register-only IEEE-754 E2M1 nibble decode (zero LUT loads, bit-exact for codes 0..15)."""
        c = nib & 7
        sign = tl.where(c != 0, (nib & 8) << 28, tl.cast(0, tl.uint32))
        mag_bits = tl.where(
            c >= 2,
            (((c >> 1) + 126) << 23) | ((c & 1) << 22),
            tl.where(c == 1, tl.cast(0x3F000000, tl.uint32), tl.cast(0, tl.uint32)),
        )
        return (mag_bits | sign).to(tl.float32, bitcast=True)

    @triton.jit
    def _dequant_fp8_e8m0_triton_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        N,
        K,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_on,
        stride_ok,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SCALE_IS_E8M0: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        sn = offs_n // BLOCK_SIZE
        sk = offs_k // BLOCK_SIZE
        s_raw = tl.load(
            s_ptr + sn[:, None] * stride_sn + sk[None, :] * stride_sk,
            mask=mask,
            other=0,
        )
        if SCALE_IS_E8M0:
            bits = s_raw.to(tl.uint32)
            f32_bits = tl.where(
                bits == 0,
                tl.cast(0x00400000, tl.uint32),
                tl.where(bits == 255, tl.cast(0x7FC00000, tl.uint32), bits << 23),
            )
            s = f32_bits.to(tl.float32, bitcast=True)
        else:
            s = s_raw.to(tl.float32)
        out = (w * s).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs_n[:, None] * stride_on + offs_k[None, :] * stride_ok, out, mask=mask)

    @triton.jit
    def _dequant_mxfp4_e8m0_triton_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        N,
        K_half,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_on,
        stride_ok,
        HALF_BLOCK_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_HALF: tl.constexpr,
        SCALE_IS_E8M0: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kh = pid_k * BLOCK_K_HALF + tl.arange(0, BLOCK_K_HALF)
        mask_h = (offs_n[:, None] < N) & (offs_kh[None, :] < K_half)
        raw = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_kh[None, :] * stride_wk,
            mask=mask_h,
            other=0,
        ).to(tl.uint32)
        sk = offs_kh // HALF_BLOCK_SIZE
        s_raw = tl.load(
            s_ptr + offs_n[:, None] * stride_sn + sk[None, :] * stride_sk,
            mask=mask_h,
            other=0,
        )
        if SCALE_IS_E8M0:
            bits = s_raw.to(tl.uint32)
            f32_bits = tl.where(
                bits == 0,
                tl.cast(0x00400000, tl.uint32),
                tl.where(bits == 255, tl.cast(0x7FC00000, tl.uint32), bits << 23),
            )
            s = f32_bits.to(tl.float32, bitcast=True)
        else:
            s = s_raw.to(tl.float32)

        lo = _decode_e2m1_nibble_triton(raw & 0x0F) * s
        hi = _decode_e2m1_nibble_triton((raw >> 4) & 0x0F) * s
        paired = tl.interleave(lo, hi).to(out_ptr.dtype.element_ty)

        offs_k = pid_k * (2 * BLOCK_K_HALF) + tl.arange(0, 2 * BLOCK_K_HALF)
        mask_o = (offs_n[:, None] < N) & (offs_k[None, :] < (2 * K_half))
        tl.store(
            out_ptr + offs_n[:, None] * stride_on + offs_k[None, :] * stride_ok,
            paired,
            mask=mask_o,
        )

    @triton.jit
    def _dequant_fp8_experts_3d_triton_kernel(
        w_ptr,
        s_ptr,
        eids_ptr,
        out_ptr,
        N,
        K,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_oe,
        stride_on,
        stride_ok,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SCALE_IS_E8M0: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_e = tl.program_id(2)

        # 64-bit offsets are mandatory: 192 x 4608 x 5120 = 4.53e9 elements > INT32_MAX.
        e_src = tl.load(eids_ptr + pid_e).to(tl.int64)
        e_dst = pid_e.to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)

        w_base = w_ptr + e_src * tl.cast(stride_we, tl.int64)
        w = tl.load(
            w_base + offs_n[:, None] * tl.cast(stride_wn, tl.int64) + offs_k[None, :] * tl.cast(stride_wk, tl.int64),
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        sn = offs_n // BLOCK_SIZE
        sk = offs_k // BLOCK_SIZE
        s_base = s_ptr + e_src * tl.cast(stride_se, tl.int64)
        s_raw = tl.load(
            s_base + sn[:, None] * tl.cast(stride_sn, tl.int64) + sk[None, :] * tl.cast(stride_sk, tl.int64),
            mask=mask,
            other=0,
        )
        if SCALE_IS_E8M0:
            bits = s_raw.to(tl.uint32)
            f32_bits = tl.where(
                bits == 0,
                tl.cast(0x00400000, tl.uint32),
                tl.where(bits == 255, tl.cast(0x7FC00000, tl.uint32), bits << 23),
            )
            s = f32_bits.to(tl.float32, bitcast=True)
        else:
            s = s_raw.to(tl.float32)

        out = (w * s).to(out_ptr.dtype.element_ty)
        out_base = out_ptr + e_dst * tl.cast(stride_oe, tl.int64)
        tl.store(
            out_base + offs_n[:, None] * tl.cast(stride_on, tl.int64) + offs_k[None, :] * tl.cast(stride_ok, tl.int64),
            out,
            mask=mask,
        )

    @triton.jit
    def _dequant_mxfp4_experts_3d_triton_kernel(
        w_ptr,
        s_ptr,
        eids_ptr,
        out_ptr,
        N,
        K_half,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_oe,
        stride_on,
        stride_ok,
        HALF_BLOCK_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_HALF: tl.constexpr,
        SCALE_IS_E8M0: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_e = tl.program_id(2)

        # 64-bit offsets are mandatory: both packed input (2.26e9) and BF16 output (4.53e9) exceed INT32_MAX at E=192.
        e_src = tl.load(eids_ptr + pid_e).to(tl.int64)
        e_dst = pid_e.to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_kh = (pid_k * BLOCK_K_HALF + tl.arange(0, BLOCK_K_HALF)).to(tl.int64)
        mask_h = (offs_n[:, None] < N) & (offs_kh[None, :] < K_half)

        w_base = w_ptr + e_src * tl.cast(stride_we, tl.int64)
        raw = tl.load(
            w_base + offs_n[:, None] * tl.cast(stride_wn, tl.int64) + offs_kh[None, :] * tl.cast(stride_wk, tl.int64),
            mask=mask_h,
            other=0,
        ).to(tl.uint32)

        sk = offs_kh // HALF_BLOCK_SIZE
        s_base = s_ptr + e_src * tl.cast(stride_se, tl.int64)
        s_raw = tl.load(
            s_base + offs_n[:, None] * tl.cast(stride_sn, tl.int64) + sk[None, :] * tl.cast(stride_sk, tl.int64),
            mask=mask_h,
            other=0,
        )
        if SCALE_IS_E8M0:
            bits = s_raw.to(tl.uint32)
            f32_bits = tl.where(
                bits == 0,
                tl.cast(0x00400000, tl.uint32),
                tl.where(bits == 255, tl.cast(0x7FC00000, tl.uint32), bits << 23),
            )
            s = f32_bits.to(tl.float32, bitcast=True)
        else:
            s = s_raw.to(tl.float32)

        lo = _decode_e2m1_nibble_triton(raw & 0x0F) * s
        hi = _decode_e2m1_nibble_triton((raw >> 4) & 0x0F) * s
        paired = tl.interleave(lo, hi).to(out_ptr.dtype.element_ty)

        offs_k = (pid_k * (2 * BLOCK_K_HALF) + tl.arange(0, 2 * BLOCK_K_HALF)).to(tl.int64)
        mask_o = (offs_n[:, None] < N) & (offs_k[None, :] < (2 * K_half))
        out_base = out_ptr + e_dst * tl.cast(stride_oe, tl.int64)
        tl.store(
            out_base + offs_n[:, None] * tl.cast(stride_on, tl.int64) + offs_k[None, :] * tl.cast(stride_ok, tl.int64),
            paired,
            mask=mask_o,
        )

    @triton.jit
    def _fused_weighted_swiglu_fwd_triton_kernel(
        h13_ptr,
        w_ptr,
        out_ptr,
        I,
        stride_hm,
        stride_hk,
        stride_om,
        stride_ok,
        limit,
        BLOCK_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_LIMIT: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask = offs_k < I

        h_row = h13_ptr + row * tl.cast(stride_hm, tl.int64)
        gate = tl.load(h_row + offs_k * tl.cast(stride_hk, tl.int64), mask=mask, other=0.0).to(tl.float32)
        up = tl.load(h_row + (offs_k + I) * tl.cast(stride_hk, tl.int64), mask=mask, other=0.0).to(tl.float32)
        if HAS_LIMIT:
            gate = tl.where(gate < limit, gate, limit)
            up = tl.where(up < limit, up, limit)
            up = tl.where(up > -limit, up, -limit)
        act = (gate * tl.sigmoid(gate)) * up
        if HAS_WEIGHT:
            rw = tl.load(w_ptr + row).to(tl.float32)
            act = act * rw
        out_row = out_ptr + row * tl.cast(stride_om, tl.int64)
        tl.store(out_row + offs_k * tl.cast(stride_ok, tl.int64), act.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_weighted_swiglu_bwd_triton_kernel(
        dh_mid_ptr,
        h13_ptr,
        w_ptr,
        dh13_ptr,
        I,
        stride_dhm,
        stride_dhk,
        stride_hm,
        stride_hk,
        stride_om,
        stride_ok,
        limit,
        BLOCK_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_LIMIT: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask = offs_k < I

        dh_row = dh_mid_ptr + row * tl.cast(stride_dhm, tl.int64)
        dh = tl.load(dh_row + offs_k * tl.cast(stride_dhk, tl.int64), mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            rw = tl.load(w_ptr + row).to(tl.float32)
            dh = dh * rw

        h_row = h13_ptr + row * tl.cast(stride_hm, tl.int64)
        gate_raw = tl.load(h_row + offs_k * tl.cast(stride_hk, tl.int64), mask=mask, other=0.0).to(tl.float32)
        up_raw = tl.load(h_row + (offs_k + I) * tl.cast(stride_hk, tl.int64), mask=mask, other=0.0).to(tl.float32)

        if HAS_LIMIT:
            gate_c = tl.where(gate_raw < limit, gate_raw, limit)
            up_c = tl.where(up_raw < limit, up_raw, limit)
            up_c = tl.where(up_c > -limit, up_c, -limit)
        else:
            gate_c = gate_raw
            up_c = up_raw

        sig = tl.sigmoid(gate_c)
        silu_g = gate_c * sig
        dsilu_dg = sig * (1.0 + gate_c * (1.0 - sig))
        d_gate = dh * up_c * dsilu_dg
        d_up = dh * silu_g

        if HAS_LIMIT:
            # Strict boundary mask matches PyTorch `torch.clamp` autograd on CPU and CUDA.
            d_gate = tl.where(gate_raw < limit, d_gate, 0.0)
            d_up = tl.where((up_raw > -limit) & (up_raw < limit), d_up, 0.0)

        out_row = dh13_ptr + row * tl.cast(stride_om, tl.int64)
        tl.store(out_row + offs_k * tl.cast(stride_ok, tl.int64), d_gate.to(dh13_ptr.dtype.element_ty), mask=mask)
        tl.store(out_row + (offs_k + I) * tl.cast(stride_ok, tl.int64), d_up.to(dh13_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mxfp4_grouped_mm_tn_triton_kernel(
        a_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        tile_e_ptr,
        tile_m0_ptr,
        tile_m1_ptr,
        N,
        K_half,
        stride_am,
        stride_ak,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        HALF_BS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KH: tl.constexpr,
        SCALE_IS_E8M0: tl.constexpr,
    ):
        """Fused in-register MXFP4 dequant + grouped TN GEMM (`A [M, K] @ W[e]^T -> [M, N]`)."""
        pid_n = tl.program_id(0)
        pid_t = tl.program_id(1)
        e_src = tl.load(tile_e_ptr + pid_t).to(tl.int64)
        m0 = tl.load(tile_m0_ptr + pid_t)
        m1 = tl.load(tile_m1_ptr + pid_t)

        offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < m1
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_n = offs_n < N

        w_base = w_ptr + e_src * tl.cast(stride_we, tl.int64)
        s_base = s_ptr + e_src * tl.cast(stride_se, tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        K_full = 2 * K_half
        BLOCK_K: tl.constexpr = 2 * BLOCK_KH

        for k0 in range(0, K_half, BLOCK_KH):
            offs_kh = (k0 + tl.arange(0, BLOCK_KH)).to(tl.int64)
            offs_k = (2 * k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            mask_a = mask_m[:, None] & (offs_k[None, :] < K_full)
            a = tl.load(
                a_ptr
                + offs_m[:, None] * tl.cast(stride_am, tl.int64)
                + offs_k[None, :] * tl.cast(stride_ak, tl.int64),
                mask=mask_a,
                other=0.0,
            ).to(tl.bfloat16)

            mask_w = mask_n[:, None] & (offs_kh[None, :] < K_half)
            raw = tl.load(
                w_base
                + offs_n[:, None] * tl.cast(stride_wn, tl.int64)
                + offs_kh[None, :] * tl.cast(stride_wk, tl.int64),
                mask=mask_w,
                other=0,
            ).to(tl.uint32)
            sk = offs_kh // HALF_BS
            s_raw = tl.load(
                s_base
                + offs_n[:, None] * tl.cast(stride_sn, tl.int64)
                + sk[None, :] * tl.cast(stride_sk, tl.int64),
                mask=mask_w,
                other=0,
            )
            if SCALE_IS_E8M0:
                bits = s_raw.to(tl.uint32)
                f32_bits = tl.where(
                    bits == 0,
                    tl.cast(0x00400000, tl.uint32),
                    tl.where(bits == 255, tl.cast(0x7FC00000, tl.uint32), bits << 23),
                )
                s = f32_bits.to(tl.float32, bitcast=True)
            else:
                s = s_raw.to(tl.float32)

            lo = _decode_e2m1_nibble_triton(raw & 0x0F) * s
            hi = _decode_e2m1_nibble_triton((raw >> 4) & 0x0F) * s
            w_bf16 = tl.interleave(lo, hi).to(tl.bfloat16)
            acc = tl.dot(a, tl.trans(w_bf16), acc)

        mask_o = mask_m[:, None] & mask_n[None, :]
        tl.store(
            out_ptr
            + offs_m[:, None] * tl.cast(stride_om, tl.int64)
            + offs_n[None, :] * tl.cast(stride_on, tl.int64),
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_o,
        )

    @triton.jit
    def _mxfp4_grouped_mm_nn_triton_kernel(
        a_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        tile_e_ptr,
        tile_m0_ptr,
        tile_m1_ptr,
        N_w,
        K_half,
        stride_am,
        stride_an,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_om,
        stride_ok,
        HALF_BS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KH: tl.constexpr,
        SCALE_IS_E8M0: tl.constexpr,
    ):
        """Fused in-register MXFP4 dequant + grouped NN GEMM (`dY [M, N] @ W[e] -> [M, K]`)."""
        pid_k = tl.program_id(0)
        pid_t = tl.program_id(1)
        e_src = tl.load(tile_e_ptr + pid_t).to(tl.int64)
        m0 = tl.load(tile_m0_ptr + pid_t)
        m1 = tl.load(tile_m1_ptr + pid_t)

        offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < m1
        offs_kh = (pid_k * BLOCK_KH + tl.arange(0, BLOCK_KH)).to(tl.int64)
        mask_kh = offs_kh < K_half
        sk = offs_kh // HALF_BS

        w_base = w_ptr + e_src * tl.cast(stride_we, tl.int64)
        s_base = s_ptr + e_src * tl.cast(stride_se, tl.int64)
        BLOCK_K: tl.constexpr = 2 * BLOCK_KH
        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

        for n0 in range(0, N_w, BLOCK_N):
            offs_n = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            mask_n = offs_n < N_w
            a = tl.load(
                a_ptr
                + offs_m[:, None] * tl.cast(stride_am, tl.int64)
                + offs_n[None, :] * tl.cast(stride_an, tl.int64),
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            mask_w = mask_n[:, None] & mask_kh[None, :]
            raw = tl.load(
                w_base
                + offs_n[:, None] * tl.cast(stride_wn, tl.int64)
                + offs_kh[None, :] * tl.cast(stride_wk, tl.int64),
                mask=mask_w,
                other=0,
            ).to(tl.uint32)
            s_raw = tl.load(
                s_base
                + offs_n[:, None] * tl.cast(stride_sn, tl.int64)
                + sk[None, :] * tl.cast(stride_sk, tl.int64),
                mask=mask_w,
                other=0,
            )
            if SCALE_IS_E8M0:
                bits = s_raw.to(tl.uint32)
                f32_bits = tl.where(
                    bits == 0,
                    tl.cast(0x00400000, tl.uint32),
                    tl.where(bits == 255, tl.cast(0x7FC00000, tl.uint32), bits << 23),
                )
                s = f32_bits.to(tl.float32, bitcast=True)
            else:
                s = s_raw.to(tl.float32)

            lo = _decode_e2m1_nibble_triton(raw & 0x0F) * s
            hi = _decode_e2m1_nibble_triton((raw >> 4) & 0x0F) * s
            w_bf16 = tl.interleave(lo, hi).to(tl.bfloat16)
            acc = tl.dot(a, w_bf16, acc)

        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_o = mask_m[:, None] & (offs_k[None, :] < (2 * K_half))
        tl.store(
            out_ptr
            + offs_m[:, None] * tl.cast(stride_om, tl.int64)
            + offs_k[None, :] * tl.cast(stride_ok, tl.int64),
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_o,
        )

    @triton.jit
    def _hc_split_sinkhorn_fwd_triton_kernel(
        mix_ptr,
        scale_ptr,
        base_ptr,
        pre_ptr,
        post_ptr,
        comb_ptr,
        c0_ptr,
        y_hist_ptr,
        inv_hist_ptr,
        N,
        ITERS: tl.constexpr,
        EPS: tl.constexpr,
        SAVE_HIST: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return

        s0 = tl.load(scale_ptr + 0).to(tl.float32)
        s1 = tl.load(scale_ptr + 1).to(tl.float32)
        s2 = tl.load(scale_ptr + 2).to(tl.float32)

        i4 = tl.arange(0, 4)
        mix_row = mix_ptr + row * 24

        pre_m = tl.load(mix_row + i4).to(tl.float32)
        pre_b = tl.load(base_ptr + i4).to(tl.float32)
        pre_sig = tl.sigmoid(pre_m * s0 + pre_b)
        tl.store(pre_ptr + row * 4 + i4, pre_sig + EPS)

        post_m = tl.load(mix_row + 4 + i4).to(tl.float32)
        post_b = tl.load(base_ptr + 4 + i4).to(tl.float32)
        post_sig = tl.sigmoid(post_m * s1 + post_b)
        tl.store(post_ptr + row * 4 + i4, 2.0 * post_sig)

        r_idx = tl.arange(0, 4)[:, None]
        c_idx = tl.arange(0, 4)[None, :]
        flat16 = r_idx * 4 + c_idx
        cb_m = tl.load(mix_row + 8 + flat16).to(tl.float32)
        cb_b = tl.load(base_ptr + 8 + flat16).to(tl.float32)
        raw = cb_m * s2 + cb_b

        rmax = tl.max(raw, axis=1)[:, None]
        ex = tl.exp(raw - rmax)
        c0 = ex / tl.sum(ex, axis=1)[:, None]
        if SAVE_HIST:
            tl.store(c0_ptr + row * 16 + flat16, c0)

        c = c0 + EPS
        n_steps: tl.constexpr = 2 * ITERS - 1

        inv_d = 1.0 / (tl.sum(c, axis=0) + EPS)
        c = c * inv_d[None, :]
        if SAVE_HIST:
            tl.store(inv_hist_ptr + (row * n_steps + 0) * 4 + i4, inv_d)
            tl.store(y_hist_ptr + (row * n_steps + 0) * 16 + flat16, c)

        for it in range(1, ITERS):
            step_r = 2 * it - 1
            inv_r = 1.0 / (tl.sum(c, axis=1) + EPS)
            c = c * inv_r[:, None]
            if SAVE_HIST:
                tl.store(inv_hist_ptr + (row * n_steps + step_r) * 4 + i4, inv_r)
                tl.store(y_hist_ptr + (row * n_steps + step_r) * 16 + flat16, c)

            step_c = 2 * it
            inv_c = 1.0 / (tl.sum(c, axis=0) + EPS)
            c = c * inv_c[None, :]
            if SAVE_HIST:
                tl.store(inv_hist_ptr + (row * n_steps + step_c) * 4 + i4, inv_c)
                tl.store(y_hist_ptr + (row * n_steps + step_c) * 16 + flat16, c)

        tl.store(comb_ptr + row * 16 + flat16, c)

    @triton.jit
    def _hc_split_sinkhorn_bwd_triton_kernel(
        dpre_ptr,
        dpost_ptr,
        dcomb_ptr,
        pre_ptr,
        post_ptr,
        c0_ptr,
        y_hist_ptr,
        inv_hist_ptr,
        scale_ptr,
        dmix_ptr,
        N,
        ITERS: tl.constexpr,
        EPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return

        s0 = tl.load(scale_ptr + 0).to(tl.float32)
        s1 = tl.load(scale_ptr + 1).to(tl.float32)
        s2 = tl.load(scale_ptr + 2).to(tl.float32)

        i4 = tl.arange(0, 4)
        dmix_row = dmix_ptr + row * 24

        pre_sig = tl.load(pre_ptr + row * 4 + i4).to(tl.float32) - EPS
        dpre = tl.load(dpre_ptr + row * 4 + i4).to(tl.float32)
        tl.store(dmix_row + i4, dpre * pre_sig * (1.0 - pre_sig) * s0)

        post_sig = 0.5 * tl.load(post_ptr + row * 4 + i4).to(tl.float32)
        dpost = tl.load(dpost_ptr + row * 4 + i4).to(tl.float32)
        tl.store(dmix_row + 4 + i4, dpost * 2.0 * post_sig * (1.0 - post_sig) * s1)

        r_idx = tl.arange(0, 4)[:, None]
        c_idx = tl.arange(0, 4)[None, :]
        flat16 = r_idx * 4 + c_idx

        g = tl.load(dcomb_ptr + row * 16 + flat16).to(tl.float32)
        n_steps: tl.constexpr = 2 * ITERS - 1

        for k in range(ITERS - 1):
            it = ITERS - 1 - k
            step_c = 2 * it
            yk = tl.load(y_hist_ptr + (row * n_steps + step_c) * 16 + flat16).to(tl.float32)
            inv_c = tl.load(inv_hist_ptr + (row * n_steps + step_c) * 4 + i4).to(tl.float32)
            dot_c = tl.sum(g * yk, axis=0)
            g = (g - dot_c[None, :]) * inv_c[None, :]

            step_r = 2 * it - 1
            yr = tl.load(y_hist_ptr + (row * n_steps + step_r) * 16 + flat16).to(tl.float32)
            inv_r = tl.load(inv_hist_ptr + (row * n_steps + step_r) * 4 + i4).to(tl.float32)
            dot_r = tl.sum(g * yr, axis=1)
            g = (g - dot_r[:, None]) * inv_r[:, None]

        y0 = tl.load(y_hist_ptr + (row * n_steps + 0) * 16 + flat16).to(tl.float32)
        inv0 = tl.load(inv_hist_ptr + (row * n_steps + 0) * 4 + i4).to(tl.float32)
        dot0 = tl.sum(g * y0, axis=0)
        g = (g - dot0[None, :]) * inv0[None, :]

        c0 = tl.load(c0_ptr + row * 16 + flat16).to(tl.float32)
        dot_sm = tl.sum(g * c0, axis=1)[:, None]
        d_raw = c0 * (g - dot_sm)
        tl.store(dmix_row + 8 + flat16, d_raw * s2)


def _fp4_lut(device: torch.device) -> torch.Tensor:
    lut = _FP4_LUT_CACHE.get(device)
    if lut is None:
        lut = _FP4_LUT_CPU.to(device)
        _FP4_LUT_CACHE[device] = lut
    return lut


@contextmanager
def _bf16_default_dtype():
    """Temporarily set PyTorch default dtype to bfloat16 for DeepSeek-V4.1 TileLang kernels.

    `inference/kernel.py` (`fp8_gemm` / `fp4_gemm`) allocates its output tensor `c` using
    `torch.get_default_dtype()` while the compiled TileLang kernel asserts `bfloat16` output.
    Restoring the previous default dtype in `finally:` guarantees FP32 LoRA/AdamW stay untouched.
    """
    prev_dtype = torch.get_default_dtype()
    if prev_dtype == torch.bfloat16:
        yield
        return
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(prev_dtype)


def _try_load_native_kernels() -> dict | None:
    """Attempt to import DeepSeek-V4.1 TileLang kernels from inference/kernel.py on CUDA hosts."""
    global _NATIVE_KERNELS, _NATIVE_KERNELS_TRIED
    if _NATIVE_KERNELS_TRIED:
        return _NATIVE_KERNELS
    _NATIVE_KERNELS_TRIED = True
    if not torch.cuda.is_available():
        return None
    if os.environ.get("DSV41_DISABLE_TILELANG", "0") == "1":
        return None

    candidates = []
    env_dir = os.environ.get("DSV41_INFERENCE_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    model_dir = os.environ.get("MODEL_DIR")
    if model_dir:
        candidates.append(Path(model_dir) / "inference")
    here = Path(__file__).resolve().parent
    candidates.append(here.parent / "dsv41_meta" / "inference")
    for cand in candidates:
        kernel_file = cand / "kernel.py"
        if kernel_file.is_file():
            try:
                spec = importlib.util.spec_from_file_location("dsv41_native_kernel", str(kernel_file))
                if spec is None or spec.loader is None:
                    continue
                dsv41_kernel = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(dsv41_kernel)
                _NATIVE_KERNELS = {
                    "act_quant": dsv41_kernel.act_quant,
                    "fp8_gemm": dsv41_kernel.fp8_gemm,
                    "fp4_gemm": dsv41_kernel.fp4_gemm,
                    "sparse_attn": getattr(dsv41_kernel, "sparse_attn", None),
                }
                return _NATIVE_KERNELS
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                warnings.warn(f"Cannot load optional TileLang kernels: {exc}", RuntimeWarning, stacklevel=2)
    return None


def e8m0_to_float32(scale: torch.Tensor) -> torch.Tensor:
    """Convert UE8M0 (`float8_e8m0fnu`) or float scale tensors to float32 cleanly on CPU/CUDA."""
    if scale.dtype == torch.float32:
        return scale
    if hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu:
        return scale.float()
    if scale.dtype == torch.uint8:
        # Exact IEEE-754 E8M0: code 0 -> 2^-127 (0x00400000 subnormal), 1..254 -> 2^(code-127), 255 -> qNaN.
        bits = scale.to(torch.int32)
        f32_bits = bits << 23
        f32_bits = torch.where(bits == 0, torch.full_like(f32_bits, 0x00400000), f32_bits)
        f32_bits = torch.where(bits == 255, torch.full_like(f32_bits, 0x7FC00000), f32_bits)
        return f32_bits.contiguous().view(torch.float32)
    return scale.float()


def float32_to_e8m0_ceil(amax: torch.Tensor, max_val: float, eps: float = 1e-12) -> torch.Tensor:
    """Compute exact smallest power-of-2 E8M0 scale `s >= max(amax, eps) / max_val` via `frexp`.

    Exact IEEE-754 exponent calculation avoids `log2` rounding jumps on exact power-of-2 boundaries
    and matches `fast_round_scale` in `dsv41_meta/inference/kernel.py:22-37`.
    """
    a = amax.float()
    a_safe = a.clamp_min(eps)
    mant, exp = torch.frexp(a_safe)
    rm, re = math.frexp(float(max_val))
    e = exp - re + (mant > rm).to(torch.int32)
    # All-zero blocks receive scale 1.0 (code 127) to avoid dividing 0 by subnormal.
    e = torch.where(a == 0, torch.zeros_like(e), e).clamp(-127, 127)
    codes = (e + 127).to(torch.uint8).contiguous()
    if hasattr(torch, "float8_e8m0fnu"):
        return codes.view(torch.float8_e8m0fnu)
    return e8m0_to_float32(codes)


def _fp8_blocks(w: torch.Tensor, size: int) -> torch.Tensor:
    """View as [block rows, within row, block columns, within column], padding only the edges."""
    n, k = w.shape
    if n % size or k % size:
        w = F.pad(w, (0, -k % size, 0, -n % size))
    return w.view(w.shape[0] // size, size, w.shape[1] // size, size)


def quantize_fp8_e8m0(
    weight: torch.Tensor, block_size: int = FP8_BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D `[N, K]` tensor to FP8 E4M3 with 2D `[ceil(N/bs), ceil(K/bs)]` UE8M0 scales."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    n, k = weight.shape
    blocks = _fp8_blocks(weight.float(), block_size)
    nb, _, kb, _ = blocks.shape
    amax = blocks.abs().amax(dim=(1, 3))
    scale_e8m0 = float32_to_e8m0_ceil(amax, FP8_E4M3_MAX, eps=1e-12)
    scale_f32 = e8m0_to_float32(scale_e8m0)
    q = (blocks / scale_f32[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q = q.reshape(nb * block_size, kb * block_size)[:n, :k].to(torch.float8_e4m3fn).contiguous()
    return q, scale_e8m0.contiguous()


def _delta_norm_loss(norm: torch.Tensor, target: torch.Tensor, delta_weight: float, norm_weight: float) -> torch.Tensor:
    # Penalize collapse more strongly than overshoot. Both terms have the same units as squared error.
    gap = target - norm
    return norm_weight * gap.square() + delta_weight * gap.clamp_min(0).square()


def _polish_fp8_codes(
    bits: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    delta: torch.Tensor,
    ref: torch.Tensor,
    target: torch.Tensor,
    delta_weight: float,
    norm_weight: float,
    steps: int,
) -> torch.Tensor:
    """Choose an aligned prefix of adjacent-code swaps independently for each flattened block."""
    v0 = bits.view(torch.float8_e4m3fn).float() * scale
    # E4M3FN is sign-magnitude. Incrementing the magnitude of either signed zero gives
    # the first subnormal. Never step past magnitude 0x7e (448) into the NaN code.
    distance = ref.abs() - v0.abs()
    outward = (distance > 0) & ((bits & 0x7F) < 0x7E)
    inward = distance < 0
    other = bits + outward.byte() - inward.byte()
    jump = other.view(torch.float8_e4m3fn).float() * scale - v0
    dq = v0 - base
    norm_sq = dq.square().sum(1, keepdim=True)
    dot = (dq * delta).sum(1, keepdim=True)
    # Differences of squares, not a linearized estimate. Since gain - cost = 2 * jump * delta,
    # sorting by cost/gain also ranks by projection gain per unit of added squared error.
    gain = jump * (2 * dq + jump)
    cost = (jump * (2 * (v0 - ref) + jump)).clamp_min_(0)
    eligible = (jump * delta > 0) & (gain > 0)
    order = (cost / gain).masked_fill_(~eligible, torch.inf).argsort(dim=1, stable=True)
    gain.masked_fill_(~eligible, 0)
    cost.masked_fill_(~eligible, torch.inf)
    prefix_gain = gain.gather(1, order).cumsum(1)
    prefix_cost = cost.gather(1, order).cumsum(1)
    norm = norm_sq.sqrt()
    prefix_norm = (norm_sq + prefix_gain).sqrt()
    loss = prefix_cost + _delta_norm_loss(prefix_norm, target, delta_weight, norm_weight)
    # Compare cosines without dividing by a possibly zero delta norm. Include the empty prefix.
    prefix_dot = dot + 0.5 * (prefix_gain - prefix_cost)
    loss.masked_fill_(prefix_dot * norm < dot * prefix_norm, torch.inf)
    best, idx = loss.min(1, keepdim=True)
    take = best < _delta_norm_loss(norm, target, delta_weight, norm_weight)
    prefix = (torch.arange(bits.shape[1], device=bits.device) <= idx) & take
    swap = torch.empty_like(prefix).scatter_(1, order, prefix)

    # A large code jump can block smaller profitable swaps later in the ordering.
    # Optional extra steps each optimize one remaining coordinate against the updated norm.
    for _ in range(1, steps):
        current = norm_sq + gain.masked_fill(~swap, 0).sum(1, keepdim=True)
        current_dot = dot + (jump * delta).masked_fill(~swap, 0).sum(1, keepdim=True)
        next_norm = (current + gain).sqrt()
        loss = cost + _delta_norm_loss(next_norm, target, delta_weight, norm_weight)
        loss.masked_fill_(swap | ((current_dot + jump * delta) * current.sqrt() < current_dot * next_norm), torch.inf)
        best, idx = loss.min(1, keepdim=True)
        take = best < _delta_norm_loss(current.sqrt(), target, delta_weight, norm_weight)
        swap.scatter_(1, idx, take | swap.gather(1, idx))
    return torch.where(swap, other, bits)


def _quantize_delta_blocks(
    base: torch.Tensor, delta: torch.Tensor, delta_weight: float, norm_weight: float, polish_steps: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized scale search on [blocks, elements], keeping only the best codes and scales."""
    ref = torch.where(delta == 0, base, base + delta)  # Preserve signed zeros on untouched entries.
    target = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
    amax = ref.abs().amax(1, keepdim=True)
    # A no-op must also round-trip representable weights below the usual RTN scale floor.
    amax = torch.where((target > 0) & (amax > 0), amax.clamp_min(1e-12), amax)
    ceil = float32_to_e8m0_ceil(amax, FP8_E4M3_MAX, eps=0.0)
    # frexp(2**e) returns (0.5, e+1); code 127 represents exponent zero.
    ceil_code = torch.frexp(e8m0_to_float32(ceil))[1] + 126
    for shift in (0, -1, 1):
        code = (ceil_code + shift).clamp_(0, 254).byte()
        scale = e8m0_to_float32(code)
        q = (ref / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        value = q.float() * scale
        norm = torch.linalg.vector_norm(value - base, dim=1, keepdim=True)
        loss = (value - ref).square().sum(1, keepdim=True) + _delta_norm_loss(norm, target, delta_weight, norm_weight)
        if shift == 0:
            best_loss, best_code, bits = loss, code, q.view(torch.uint8)
        else:
            better = loss < best_loss
            best_loss = torch.where(better, loss, best_loss)
            best_code = torch.where(better, code, best_code)
            bits = torch.where(better, q.view(torch.uint8), bits)
    if polish_steps:
        bits = _polish_fp8_codes(
            bits, e8m0_to_float32(best_code), base, delta, ref, target, delta_weight, norm_weight, polish_steps
        )
    return bits, best_code, best_code - ceil_code


@torch.no_grad()
def _quantize_fp8_delta(
    base_w: torch.Tensor,
    delta_w: torch.Tensor,
    block_size: int,
    delta_weight: float = 4.0,
    norm_weight: float = 1.0,
    polish_steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if base_w.ndim != 2 or base_w.shape != delta_w.shape:
        raise ValueError("Expected matching 2D base and delta weights")
    if block_size <= 0 or polish_steps < 0 or delta_weight < 0 or norm_weight < 0:
        raise ValueError("Expected positive block_size and nonnegative polish_steps and loss weights")
    n, k = base_w.shape
    bs = block_size
    nb, kb = (n + bs - 1) // bs, (k + bs - 1) // bs
    bits = torch.empty((n, k), dtype=torch.uint8, device=base_w.device)
    scales = bits.new_empty((nb, kb))
    shifts = bits.new_empty((nb, kb), dtype=torch.int8)
    # Bound sort and prefix-scan scratch for large MTP projections. No per-block Python loop.
    slab = max(1, (1 << 21) // max(1, kb * bs * bs))
    for row in range(0, nb, slab):
        end = min(row + slab, nb)
        rows = slice(row * bs, end * bs)
        base = _fp8_blocks(base_w[rows].float(), bs).transpose(1, 2).reshape(-1, bs * bs)
        delta = _fp8_blocks(delta_w[rows].float(), bs).transpose(1, 2).reshape(-1, bs * bs)
        q, code, shift = _quantize_delta_blocks(base, delta, delta_weight, norm_weight, polish_steps)
        unpacked = q.view(end - row, kb, bs, bs).transpose(1, 2).reshape((end - row) * bs, kb * bs)
        bits[rows] = unpacked[: n - row * bs, :k]
        scales[row:end] = code.view(end - row, kb)
        shifts[row:end] = shift.view(end - row, kb)
    scale = scales.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else e8m0_to_float32(scales)
    return bits.view(torch.float8_e4m3fn), scale, shifts


def quantize_fp8_e8m0_optimal_delta(
    base_w: torch.Tensor,
    delta_w: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    delta_weight: float = 4.0,
    norm_weight: float = 1.0,
    polish_steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Merge an FP32 LoRA update into a dequantized FP8 base, preserving small updates.

    When ||dW|| << ||W0||, good weight parity alone can hide a lost update. A single
    outlier above 448 * 2**e doubles the shared UE8M0 scale for all 32x32 entries.
    This doubles the absolute subnormal spacing and changes the clipping range, not
    the precision of normal values common to both grids. E4M3's three fraction bits
    give up to 12.5% relative spacing: updates below half an ULP round back to W0,
    erasing both delta energy and direction.

    Search the ceiling exponent and both neighbors, preferring the ceiling on ties.
    Minimize squared reconstruction error plus a squared delta-norm gap (norm_weight)
    and extra squared shortfall (delta_weight). Polish only with aligned adjacent
    codes that improve this objective without decreasing block cosine. A zero update
    to a representable base stays exact. Counts are relative to the ceiling exponent.
    """
    q, scale, shifts = _quantize_fp8_delta(base_w, delta_w, block_size, delta_weight, norm_weight, polish_steps)
    counts = torch.stack([(shifts == i).sum() for i in (-1, 0, 1)]).tolist()
    return q, scale, {"exponent_shift_counts": dict(zip(("-1", "0", "+1"), counts, strict=True))}


def dequant_fp8_e8m0(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = FP8_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize 2D FP8 `[N, K]` weights with 2D `[ceil(N/bs), ceil(K/bs)]` UE8M0/FP32 scales."""
    n, k = weight.shape
    if _triton_dequant_enabled(weight, out_dtype) and weight.dtype == torch.float8_e4m3fn and n > 0 and k > 0:
        is_e8m0 = (hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu) or (
            scale.dtype == torch.uint8
        )
        s_arg = scale.view(torch.uint8) if is_e8m0 else scale.float()
        out = torch.empty((n, k), dtype=out_dtype, device=weight.device)
        block_n, block_k = 32, 128
        grid = (triton.cdiv(n, block_n), triton.cdiv(k, block_k))
        _dequant_fp8_e8m0_triton_kernel[grid](
            weight,
            s_arg,
            out,
            n,
            k,
            weight.stride(0),
            weight.stride(1),
            s_arg.stride(0),
            s_arg.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE=block_size,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SCALE_IS_E8M0=is_e8m0,
            num_warps=4,
        )
        return out

    scale_f32 = e8m0_to_float32(scale)
    if n % block_size == 0 and k % block_size == 0:
        nb, kb = n // block_size, k // block_size
        w = weight.float().view(nb, block_size, kb, block_size)
        w = w * scale_f32[:, None, :, None]
        return w.reshape(n, k).to(out_dtype)
    expanded = scale_f32.repeat_interleave(block_size, dim=0)[:n]
    expanded = expanded.repeat_interleave(block_size, dim=1)[:, :k]
    return (weight.float() * expanded).to(out_dtype)


@torch.no_grad()
def compute_fp8_merge_delta_diagnostics(
    w0: torch.Tensor,
    delta: torch.Tensor,
    w_check: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Measure weight and update fidelity on identical probes. Empty updates score zero, not NaN."""
    if w0.ndim != 2 or w0.shape != delta.shape or w0.shape != w_check.shape or block_size <= 0:
        raise ValueError("Expected matching 2D weights and delta, and a positive block_size")
    w0, delta, w_check = w0.float(), delta.float(), w_check.float()
    ref = w0 + delta
    if generator is None:
        generator = torch.Generator(device=w0.device).manual_seed(0)
    x = torch.randn(8, w0.shape[1], generator=generator, device=w0.device, dtype=torch.float32)
    y_base, y_ref, y_check = F.linear(x, w0), F.linear(x, ref), F.linear(x, w_check)
    y_err = y_check - y_ref
    dy, dy_check = y_ref - y_base, y_check - y_base

    def block_norms(t: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(_fp8_blocks(t, block_size), dim=(1, 3))

    def cosine(a: torch.Tensor, b: torch.Tensor, na: torch.Tensor, nb: torch.Tensor) -> torch.Tensor:
        dot = torch.dot(a.flatten(), b.flatten())
        return (dot / (na.clamp_min(1e-12) * nb.clamp_min(1e-12))).clamp(-1, 1)

    # Reducing within blocks first avoids accumulating millions of squares in one FP32 norm.
    ref_blocks = block_norms(ref)
    err_blocks = block_norms(w_check - ref)
    dq = w_check - w0
    dn, qn = block_norms(delta).norm(), block_norms(dq).norm()
    yn, yqn = dy.norm(), dy_check.norm()
    active = delta.abs() > 1e-8
    survived = active & (((delta > 0) & (dq > 0)) | ((delta < 0) & (dq < 0)))
    metrics = {
        "rel_weight_err": err_blocks.norm() / ref_blocks.norm().clamp_min(1e-12),
        "rel_fwd_err": y_err.norm() / y_ref.norm().clamp_min(1e-12),
        "max_abs_fwd_err": y_err.abs().max(),
        "delta_l2_ratio": qn / dn.clamp_min(1e-12),
        "delta_cosine_sim": cosine(dq, delta, qn, dn),
        "delta_survival_rate": survived.sum() / active.sum().clamp_min(1),
        "max_block_rel_err": (err_blocks / ref_blocks.clamp_min(1e-12)).max(),
        "activation_delta_l2_ratio": yqn / yn.clamp_min(1e-12),
        "activation_delta_cosine_sim": cosine(dy_check, dy, yqn, yn),
        "delta_to_base_norm_ratio": dn / block_norms(w0).norm().clamp_min(1e-12),
    }
    return dict(zip(metrics, torch.stack(list(metrics.values())).tolist(), strict=True))


def _encode_e2m1_nibbles(vals: torch.Tensor) -> torch.Tensor:
    """Round float values in `[-6, 6]` to nearest E2M1 4-bit code `[0..15]` (ties to even)."""
    # Positive representable magnitudes: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    # Exact round-to-nearest-even midpoints: [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    sign = (vals < 0).to(torch.uint8)
    mag = vals.abs().clamp_max(FP4_E2M1_MAX)
    code = torch.zeros_like(sign)
    code = torch.where(mag > 0.25, torch.full_like(code, 1), code)
    code = torch.where(mag >= 0.75, torch.full_like(code, 2), code)
    code = torch.where(mag > 1.25, torch.full_like(code, 3), code)
    code = torch.where(mag >= 1.75, torch.full_like(code, 4), code)
    code = torch.where(mag > 2.50, torch.full_like(code, 5), code)
    code = torch.where(mag >= 3.50, torch.full_like(code, 6), code)
    code = torch.where(mag > 5.00, torch.full_like(code, 7), code)
    return code | (sign << 3)


def quantize_mxfp4_e8m0(
    weight: torch.Tensor,
    block_size: int = FP4_BLOCK_SIZE,
    as_fp4_dtype: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D `[N, K]` tensor to packed MXFP4 (`[N, K//2]`) with per-row 1x32 UE8M0 scales."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    n, k = weight.shape
    if k % block_size != 0 or k % 2 != 0:
        raise ValueError(f"MXFP4 requires K divisible by {block_size} and 2, got K={k}")
    w = weight.float().view(n, k // block_size, block_size)
    amax = w.abs().amax(dim=-1)
    scale_e8m0 = float32_to_e8m0_ceil(amax, FP4_E2M1_MAX, eps=6.0 * (2.0**-126))
    scale_f32 = e8m0_to_float32(scale_e8m0)
    q_scaled = (w / scale_f32.unsqueeze(-1)).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX).reshape(n, k)
    nibbles = _encode_e2m1_nibbles(q_scaled).view(n, k // 2, 2)
    packed_u8 = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    if as_fp4_dtype and hasattr(torch, "float4_e2m1fn_x2"):
        packed = packed_u8.view(torch.float4_e2m1fn_x2)
    else:
        packed = packed_u8.view(torch.int8)
    return packed, scale_e8m0.contiguous()


def dequant_mxfp4_e8m0(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = FP4_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed MXFP4 `[N, K//2]` weights with per-row `[N, K//32]` UE8M0/FP32 scales."""
    n, k_half = weight.shape
    k = k_half * 2
    if k % block_size != 0:
        raise ValueError(f"MXFP4 logical K={k} must be divisible by block_size={block_size}")
    if _triton_dequant_enabled(weight, out_dtype) and block_size % 2 == 0 and n > 0 and k_half > 0:
        raw = weight.view(torch.uint8)
        is_e8m0 = (hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu) or (
            scale.dtype == torch.uint8
        )
        s_arg = scale.view(torch.uint8) if is_e8m0 else scale.float()
        out = torch.empty((n, k), dtype=out_dtype, device=weight.device)
        block_n, block_kh = 32, 128
        grid = (triton.cdiv(n, block_n), triton.cdiv(k_half, block_kh))
        _dequant_mxfp4_e8m0_triton_kernel[grid](
            raw,
            s_arg,
            out,
            n,
            k_half,
            raw.stride(0),
            raw.stride(1),
            s_arg.stride(0),
            s_arg.stride(1),
            out.stride(0),
            out.stride(1),
            HALF_BLOCK_SIZE=block_size // 2,
            BLOCK_N=block_n,
            BLOCK_K_HALF=block_kh,
            SCALE_IS_E8M0=is_e8m0,
            num_warps=4,
        )
        return out

    raw = weight.view(torch.uint8)
    low = (raw & 0x0F).long()
    high = ((raw >> 4) & 0x0F).long()
    lut = _fp4_lut(weight.device)
    vals = torch.stack((lut[low], lut[high]), dim=-1).reshape(n, k // block_size, block_size)
    scale_f32 = e8m0_to_float32(scale)
    return (vals * scale_f32.unsqueeze(-1)).reshape(n, k).to(out_dtype)


def dequant_mxfp4_experts_3d(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    active_expert_ids: torch.Tensor,
    block_size: int = FP4_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize selected 3D packed MXFP4 experts `[E_local, N, K//2]` -> `[E_act, N, K]`."""
    if w_packed.ndim != 3:
        raise ValueError(f"Expected 3D packed MXFP4 expert tensor, got shape {tuple(w_packed.shape)}")
    _, n, k_half = w_packed.shape
    k = k_half * 2
    if k % block_size != 0:
        raise ValueError(f"MXFP4 logical K={k} must be divisible by block_size={block_size}")
    e_act = int(active_expert_ids.numel())
    if e_act == 0 or n == 0 or k_half == 0:
        return torch.empty((e_act, n, k), dtype=out_dtype, device=w_packed.device)

    if _triton_dequant_enabled(w_packed, out_dtype) and block_size % 2 == 0:
        raw = w_packed.view(torch.uint8)
        is_e8m0 = (hasattr(torch, "float8_e8m0fnu") and w_scale.dtype == torch.float8_e8m0fnu) or (
            w_scale.dtype == torch.uint8
        )
        s_arg = w_scale.view(torch.uint8) if is_e8m0 else w_scale.float()
        eids = active_expert_ids.to(device=w_packed.device, dtype=torch.int32).contiguous()
        out = torch.empty((e_act, n, k), dtype=out_dtype, device=w_packed.device)
        block_n, block_kh = 32, 128
        grid = (triton.cdiv(n, block_n), triton.cdiv(k_half, block_kh), e_act)
        _dequant_mxfp4_experts_3d_triton_kernel[grid](
            raw,
            s_arg,
            eids,
            out,
            n,
            k_half,
            raw.stride(0),
            raw.stride(1),
            raw.stride(2),
            s_arg.stride(0),
            s_arg.stride(1),
            s_arg.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HALF_BLOCK_SIZE=block_size // 2,
            BLOCK_N=block_n,
            BLOCK_K_HALF=block_kh,
            SCALE_IS_E8M0=is_e8m0,
            num_warps=4,
        )
        return out

    idx = active_expert_ids.to(device=w_packed.device, dtype=torch.long)
    raw = w_packed.view(torch.uint8).index_select(0, idx)
    scale_sel = w_scale.index_select(0, idx)
    low = (raw & 0x0F).long()
    high = ((raw >> 4) & 0x0F).long()
    lut = _fp4_lut(w_packed.device)
    vals = torch.stack((lut[low], lut[high]), dim=-1).reshape(e_act, n, k // block_size, block_size)
    scale_f32 = e8m0_to_float32(scale_sel)
    return (vals * scale_f32.unsqueeze(-1)).reshape(e_act, n, k).to(out_dtype)


def dequant_fp8_experts_3d(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    active_expert_ids: torch.Tensor,
    block_size: int = FP8_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize selected 3D FP8 experts `[E_local, N, K]` -> `[E_act, N, K]`."""
    if w_fp8.ndim != 3:
        raise ValueError(f"Expected 3D FP8 expert tensor, got shape {tuple(w_fp8.shape)}")
    _, n, k = w_fp8.shape
    e_act = int(active_expert_ids.numel())
    if e_act == 0 or n == 0 or k == 0:
        return torch.empty((e_act, n, k), dtype=out_dtype, device=w_fp8.device)

    if _triton_dequant_enabled(w_fp8, out_dtype) and w_fp8.dtype == torch.float8_e4m3fn:
        is_e8m0 = (hasattr(torch, "float8_e8m0fnu") and w_scale.dtype == torch.float8_e8m0fnu) or (
            w_scale.dtype == torch.uint8
        )
        s_arg = w_scale.view(torch.uint8) if is_e8m0 else w_scale.float()
        eids = active_expert_ids.to(device=w_fp8.device, dtype=torch.int32).contiguous()
        out = torch.empty((e_act, n, k), dtype=out_dtype, device=w_fp8.device)
        block_n, block_k = 32, 128
        grid = (triton.cdiv(n, block_n), triton.cdiv(k, block_k), e_act)
        _dequant_fp8_experts_3d_triton_kernel[grid](
            w_fp8,
            s_arg,
            eids,
            out,
            n,
            k,
            w_fp8.stride(0),
            w_fp8.stride(1),
            w_fp8.stride(2),
            s_arg.stride(0),
            s_arg.stride(1),
            s_arg.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BLOCK_SIZE=block_size,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SCALE_IS_E8M0=is_e8m0,
            num_warps=4,
        )
        return out

    idx = active_expert_ids.to(device=w_fp8.device, dtype=torch.long)
    w_sel = w_fp8.index_select(0, idx).float()
    scale_f32 = e8m0_to_float32(w_scale.index_select(0, idx))
    if n % block_size == 0 and k % block_size == 0:
        nb, kb = n // block_size, k // block_size
        w_blk = w_sel.view(e_act, nb, block_size, kb, block_size)
        return (w_blk * scale_f32[:, :, None, :, None]).reshape(e_act, n, k).to(out_dtype)
    expanded = scale_f32.repeat_interleave(block_size, dim=1)[:, :n, :]
    expanded = expanded.repeat_interleave(block_size, dim=2)[:, :, :k]
    return (w_sel * expanded).to(out_dtype)


def dequant_experts_3d(
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    active_expert_ids: torch.Tensor,
    quant_type: Literal["fp4", "fp8", "bf16", "fp32"],
    *,
    block_size: int = FP4_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unified 3D active-expert dequantization supporting MXFP4, FP8, BF16, and FP32 buffers."""
    if quant_type == "fp4":
        assert scale is not None
        return dequant_mxfp4_experts_3d(weight, scale, active_expert_ids, block_size=block_size, out_dtype=out_dtype)
    if quant_type == "fp8":
        assert scale is not None
        return dequant_fp8_experts_3d(weight, scale, active_expert_ids, block_size=block_size, out_dtype=out_dtype)
    idx = active_expert_ids.to(device=weight.device, dtype=torch.long)
    return weight.index_select(0, idx).to(out_dtype)


def grouped_mm_with_fallback(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Execute 2D x 3D grouped GEMM (`[M, K] x [E, K, N] -> [M, N]`) using `F.grouped_mm` with exact fallback."""
    m = mat_a.shape[0]
    n = mat_b.shape[2]
    if m == 0 or offs.numel() == 0:
        return mat_a.new_empty((m, n))

    if (
        hasattr(F, "grouped_mm")
        and mat_a.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and mat_b.dtype == mat_a.dtype
    ):
        a_arg = mat_a.contiguous()
        offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
        return F.grouped_mm(a_arg, mat_b, offs=offs_i32, out_dtype=a_arg.dtype)

    # Exact fallback for float64 gradcheck or PyTorch builds lacking `F.grouped_mm`.
    out = mat_a.new_empty((m, n))
    ends = offs.tolist()
    start = 0
    for e, end in enumerate(ends):
        if end > start:
            out[start:end] = torch.matmul(mat_a[start:end], mat_b[e])
        start = end
    return out


def _select_mxfp4_tile_m(m: int, e_act: int) -> int:
    avg_m = float(m) / float(max(e_act, 1))
    if avg_m <= 20.0:
        return 16
    if avg_m <= 48.0:
        return 32
    return 64


def _build_grouped_m_tiles(
    active_ids: torch.Tensor,
    offs: torch.Tensor,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build flat `(tile_expert_src, tile_m0, tile_m1)` schedule across all active experts."""
    e_act = int(offs.numel())
    prev = F.pad(offs[:-1], (1, 0), value=0)
    counts = offs - prev
    n_tiles = (counts + block_m - 1) // block_m
    tile_e_local = torch.repeat_interleave(
        torch.arange(e_act, device=offs.device, dtype=torch.int32), n_tiles
    )
    tile_starts = F.pad(n_tiles.cumsum(0, dtype=torch.int32)[:-1], (1, 0), value=0)
    local_tid = torch.arange(tile_e_local.numel(), device=offs.device, dtype=torch.int32) - tile_starts.index_select(
        0, tile_e_local.long()
    )
    tile_m0 = prev.index_select(0, tile_e_local.long()) + local_tid * block_m
    tile_m1 = offs.index_select(0, tile_e_local.long())
    tile_e = active_ids.index_select(0, tile_e_local.long()).to(torch.int32).contiguous()
    return tile_e, tile_m0.to(torch.int32).contiguous(), tile_m1.to(torch.int32).contiguous()


def mxfp4_grouped_mm_triton(
    a: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    active_expert_ids: torch.Tensor,
    offs: torch.Tensor,
    *,
    block_size: int = FP4_BLOCK_SIZE,
    transpose_w: bool = True,
    tile_plan: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Zero-HBM-materialization fused Triton MXFP4 grouped GEMM (`A @ W^T` or `dY @ W`)."""
    m = int(a.shape[0])
    e_act = int(active_expert_ids.numel())
    n_w = int(w_packed.shape[1])
    k_half = int(w_packed.shape[2])
    k_w = k_half * 2
    out_cols = n_w if transpose_w else k_w
    if m == 0 or e_act == 0:
        return a.new_empty((m, out_cols))

    a_c = a.contiguous()
    raw = w_packed.view(torch.uint8)
    is_e8m0 = (hasattr(torch, "float8_e8m0fnu") and w_scale.dtype == torch.float8_e8m0fnu) or (
        w_scale.dtype == torch.uint8
    )
    s_arg = w_scale.view(torch.uint8) if is_e8m0 else w_scale.float()

    if tile_plan is not None:
        block_m, tile_e, tile_m0, tile_m1 = tile_plan
    else:
        block_m = _select_mxfp4_tile_m(m, e_act)
        tile_e, tile_m0, tile_m1 = _build_grouped_m_tiles(active_expert_ids, offs, block_m)

    n_tiles = int(tile_e.numel())
    out = torch.empty((m, out_cols), dtype=a_c.dtype, device=a_c.device)
    if n_tiles == 0:
        return out

    block_kh = 64 if k_half >= 64 else 32
    num_warps = 8 if block_kh == 64 else 4
    if transpose_w:
        block_n = 128 if n_w >= 128 else 64
        grid = (triton.cdiv(n_w, block_n), n_tiles)
        _mxfp4_grouped_mm_tn_triton_kernel[grid](
            a_c,
            raw,
            s_arg,
            out,
            tile_e,
            tile_m0,
            tile_m1,
            n_w,
            k_half,
            a_c.stride(0),
            a_c.stride(1),
            raw.stride(0),
            raw.stride(1),
            raw.stride(2),
            s_arg.stride(0),
            s_arg.stride(1),
            s_arg.stride(2),
            out.stride(0),
            out.stride(1),
            HALF_BS=block_size // 2,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_KH=block_kh,
            SCALE_IS_E8M0=is_e8m0,
            num_warps=num_warps,
            num_stages=3,
        )
    else:
        block_n = 64
        grid = (triton.cdiv(k_half, block_kh), n_tiles)
        _mxfp4_grouped_mm_nn_triton_kernel[grid](
            a_c,
            raw,
            s_arg,
            out,
            tile_e,
            tile_m0,
            tile_m1,
            n_w,
            k_half,
            a_c.stride(0),
            a_c.stride(1),
            raw.stride(0),
            raw.stride(1),
            raw.stride(2),
            s_arg.stride(0),
            s_arg.stride(1),
            s_arg.stride(2),
            out.stride(0),
            out.stride(1),
            HALF_BS=block_size // 2,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_KH=block_kh,
            SCALE_IS_E8M0=is_e8m0,
            num_warps=num_warps,
            num_stages=3,
        )
    return out


def _fused_mxfp4_gmm_enabled(a: torch.Tensor, weight: torch.Tensor, quant_type: str, block_size: int) -> bool:
    return (
        quant_type == "fp4"
        and _triton_dequant_enabled(weight, a.dtype)
        and a.is_cuda
        and a.dtype == torch.bfloat16
        and block_size % 2 == 0
        and os.environ.get("DSV41_DISABLE_FUSED_MXFP4_GMM", "0") != "1"
    )


def grouped_dequant_mm(
    a: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    active_expert_ids: torch.Tensor,
    offs: torch.Tensor,
    *,
    quant_type: Literal["fp4", "fp8", "bf16", "fp32"],
    block_size: int = FP4_BLOCK_SIZE,
    transpose_w: bool = True,
    max_dequant_bytes: int | None = None,
    tile_plan: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Fused 3D active-expert dequantization + grouped GEMM with HBM-safe automatic chunking.

    For BF16 CUDA MXFP4 weights, dispatches to zero-HBM-materialization in-register Triton
    grouped GEMM (`mxfp4_grouped_mm_triton`), eliminating 8.44 GiB of intermediate BF16 weight
    writes/reads per layer. Falls back cleanly to 3D dequant + `F.grouped_mm` for FP8/BF16/FP32,
    CPU, float64 gradcheck, or when `DSV41_DISABLE_FUSED_MXFP4_GMM=1`.
    """
    e_act = int(active_expert_ids.numel())
    n_w = int(weight.shape[1])
    k_w = int(weight.shape[2]) * (2 if quant_type == "fp4" else 1)
    out_cols = n_w if transpose_w else k_w
    m = int(a.shape[0])
    if m == 0 or e_act == 0:
        return a.new_empty((m, out_cols))

    if _fused_mxfp4_gmm_enabled(a, weight, quant_type, block_size):
        assert scale is not None
        return mxfp4_grouped_mm_triton(
            a,
            weight,
            scale,
            active_expert_ids,
            offs,
            block_size=block_size,
            transpose_w=transpose_w,
            tile_plan=tile_plan,
        )

    compute_dtype = a.dtype
    cap = default_moe_dequant_bytes(a.device) if max_dequant_bytes is None else int(max_dequant_bytes)
    bytes_per_expert = n_w * k_w * compute_dtype.itemsize
    if e_act * bytes_per_expert <= cap:
        w_act = dequant_experts_3d(
            weight,
            scale,
            active_expert_ids,
            quant_type,
            block_size=block_size,
            out_dtype=compute_dtype,
        )
        b_arg = w_act.transpose(1, 2) if transpose_w else w_act
        out = grouped_mm_with_fallback(a, b_arg, offs)
        del b_arg, w_act
        return out

    chunk_e = max(1, cap // max(bytes_per_expert, 1))
    offs_cpu = offs.to(device="cpu", dtype=torch.int64).tolist()
    out = a.new_empty((m, out_cols))
    for e0 in range(0, e_act, chunk_e):
        e1 = min(e0 + chunk_e, e_act)
        tok_start = offs_cpu[e0 - 1] if e0 > 0 else 0
        tok_end = offs_cpu[e1 - 1]
        if tok_end <= tok_start:
            continue
        sub_eids = active_expert_ids[e0:e1]
        sub_offs = (offs[e0:e1] - tok_start).to(torch.int32).contiguous()
        w_chunk = dequant_experts_3d(
            weight,
            scale,
            sub_eids,
            quant_type,
            block_size=block_size,
            out_dtype=compute_dtype,
        )
        b_arg = w_chunk.transpose(1, 2) if transpose_w else w_chunk
        out[tok_start:tok_end] = grouped_mm_with_fallback(a[tok_start:tok_end], b_arg, sub_offs)
        del b_arg, w_chunk
    return out


def fused_weighted_swiglu_fwd(
    h13: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Compute `(weights * silu(clamp(h1, max=L)) * clamp(h3, -L, L)).to(h13.dtype)` matching `DSV41Expert`."""
    m, two_i = h13.shape
    inter = two_i // 2
    if m == 0 or inter == 0:
        return h13.new_empty((m, inter))

    if _triton_dequant_enabled(h13, h13.dtype) and h13.dtype in (torch.bfloat16, torch.float32):
        h13_c = h13.contiguous()
        out = torch.empty((m, inter), dtype=h13.dtype, device=h13.device)
        has_w = weights is not None
        w_arg = weights.reshape(-1).float().contiguous() if has_w else out
        block_k = 256
        grid = (m, triton.cdiv(inter, block_k))
        _fused_weighted_swiglu_fwd_triton_kernel[grid](
            h13_c,
            w_arg,
            out,
            inter,
            h13_c.stride(0),
            h13_c.stride(1),
            out.stride(0),
            out.stride(1),
            float(swiglu_limit),
            BLOCK_K=block_k,
            HAS_WEIGHT=has_w,
            HAS_LIMIT=(swiglu_limit > 0.0),
            num_warps=4,
        )
        return out

    gate, up = h13.chunk(2, dim=-1)
    acc_dtype = torch.float64 if h13.dtype == torch.float64 else torch.float32
    gate_f = gate.to(acc_dtype)
    up_f = up.to(acc_dtype)
    if swiglu_limit > 0.0:
        up_f = torch.clamp(up_f, min=-swiglu_limit, max=swiglu_limit)
        gate_f = torch.clamp(gate_f, max=swiglu_limit)
    act = F.silu(gate_f) * up_f
    if weights is not None:
        act = weights.reshape(-1, 1).to(acc_dtype) * act
    return act.to(h13.dtype)


def fused_weighted_swiglu_bwd(
    dh_mid: torch.Tensor,
    h13: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Exact backward of `fused_weighted_swiglu_fwd` returning `dh13 [M, 2*I]` in `dh_mid.dtype`."""
    m, inter = dh_mid.shape
    if m == 0 or inter == 0:
        return dh_mid.new_empty((m, 2 * inter))

    if _triton_dequant_enabled(dh_mid, dh_mid.dtype) and dh_mid.dtype in (torch.bfloat16, torch.float32):
        dh_c = dh_mid.contiguous()
        h13_c = h13.contiguous()
        dh13 = torch.empty((m, 2 * inter), dtype=dh_mid.dtype, device=dh_mid.device)
        has_w = weights is not None
        w_arg = weights.reshape(-1).float().contiguous() if has_w else dh13
        block_k = 256
        grid = (m, triton.cdiv(inter, block_k))
        _fused_weighted_swiglu_bwd_triton_kernel[grid](
            dh_c,
            h13_c,
            w_arg,
            dh13,
            inter,
            dh_c.stride(0),
            dh_c.stride(1),
            h13_c.stride(0),
            h13_c.stride(1),
            dh13.stride(0),
            dh13.stride(1),
            float(swiglu_limit),
            BLOCK_K=block_k,
            HAS_WEIGHT=has_w,
            HAS_LIMIT=(swiglu_limit > 0.0),
            num_warps=4,
        )
        return dh13

    acc_dtype = torch.float64 if dh_mid.dtype == torch.float64 else torch.float32
    dh = dh_mid.to(acc_dtype)
    if weights is not None:
        dh = dh * weights.reshape(-1, 1).to(acc_dtype)
    gate_raw, up_raw = h13.chunk(2, dim=-1)
    gate_raw = gate_raw.to(acc_dtype)
    up_raw = up_raw.to(acc_dtype)
    if swiglu_limit > 0.0:
        gate_c = torch.clamp(gate_raw, max=swiglu_limit)
        up_c = torch.clamp(up_raw, min=-swiglu_limit, max=swiglu_limit)
    else:
        gate_c = gate_raw
        up_c = up_raw
    sig = torch.sigmoid(gate_c)
    silu_g = gate_c * sig
    dsilu_dg = sig * (1.0 + gate_c * (1.0 - sig))
    d_gate = dh * up_c * dsilu_dg
    d_up = dh * silu_g
    if swiglu_limit > 0.0:
        d_gate = torch.where(gate_raw < swiglu_limit, d_gate, torch.zeros_like(d_gate))
        d_up = torch.where((up_raw > -swiglu_limit) & (up_raw < swiglu_limit), d_up, torch.zeros_like(d_up))
    return torch.cat((d_gate, d_up), dim=-1).to(dh_mid.dtype)


def fake_act_quant_fp8_e8m0(x: torch.Tensor, block_size: int = FP8_BLOCK_SIZE) -> torch.Tensor:
    """Pure-PyTorch FP8 E4M3 + UE8M0 activation quant+dequant matching `kernel.py:act_quant`."""
    n = x.shape[-1]
    if n % block_size != 0:
        return x
    xf = x.float().view(*x.shape[:-1], n // block_size, block_size)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-4)
    scale = e8m0_to_float32(float32_to_e8m0_ceil(amax, FP8_E4M3_MAX, eps=1e-4)).unsqueeze(-1)
    q = (xf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * scale
    return q.reshape_as(x).to(x.dtype)


def _backward_dx_chunked_fp8(
    grad_y: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int,
    active_row_mask: torch.Tensor | slice | None,
    chunk_out: int | None = None,
) -> torch.Tensor:
    """Compute `dX = dY @ W_dequant` strictly on active rows, single-shot when `N <= chunk_out`."""
    orig_shape = grad_y.shape
    n, k = weight.shape
    if chunk_out is None:
        chunk_out = default_dequant_chunk_n(grad_y.device)

    # Zero-sync contiguous tail slice fast path (used by One-Pass [V | P' | D] attention & shared FFN).
    if isinstance(active_row_mask, slice):
        dy_act = grad_y[..., active_row_mask, :]
        if dy_act.numel() == 0:
            return grad_y.new_zeros(*orig_shape[:-1], k)
        dx_act = _backward_dx_chunked_fp8(
            dy_act, weight, scale, block_size, None, chunk_out=chunk_out
        )
        dx_full = grad_y.new_zeros(*orig_shape[:-1], k)
        dx_full[..., active_row_mask, :] = dx_act
        return dx_full

    dy_flat = grad_y.reshape(-1, n)
    m = dy_flat.shape[0]
    compute_dtype = grad_y.dtype
    zero_sync_mask: torch.Tensor | None = None
    mask_flat: torch.Tensor | None = None

    if active_row_mask is not None:
        mask_flat = active_row_mask.reshape(-1).to(dtype=torch.bool, device=grad_y.device)
        if grad_y.is_cuda:
            # Avoid CPU-GPU sync from `mask_flat.any()` / `nonzero()` on CUDA.
            dy_work = torch.where(mask_flat.unsqueeze(-1), dy_flat, dy_flat.new_zeros(()))
            zero_sync_mask = mask_flat
        else:
            if not bool(mask_flat.any()):
                return grad_y.new_zeros(*orig_shape[:-1], k)
            dy_work = dy_flat[mask_flat]
    else:
        dy_work = dy_flat

    # Align chunk size to block_size so scale slicing stays exact.
    step = max(block_size, (chunk_out // block_size) * block_size)
    if n <= step:
        w_full = dequant_fp8_e8m0(weight, scale, block_size=block_size, out_dtype=compute_dtype)
        dx_work = torch.matmul(dy_work, w_full)
    else:
        dx_acc = dy_work.new_zeros(dy_work.shape[0], k, dtype=torch.float32)
        for n0 in range(0, n, step):
            n1 = min(n0 + step, n)
            sb0 = n0 // block_size
            sb1 = (n1 + block_size - 1) // block_size
            w_chunk = dequant_fp8_e8m0(
                weight[n0:n1], scale[sb0:sb1], block_size=block_size, out_dtype=compute_dtype
            )
            dx_acc.add_(torch.matmul(dy_work[:, n0:n1], w_chunk).float())
        dx_work = dx_acc.to(compute_dtype)

    if zero_sync_mask is not None:
        dx_work = torch.where(zero_sync_mask.unsqueeze(-1), dx_work, dx_work.new_zeros(()))
        return dx_work.reshape(*orig_shape[:-1], k)
    if mask_flat is None:
        return dx_work.reshape(*orig_shape[:-1], k)
    dx_full = grad_y.new_zeros(m, k)
    dx_full[mask_flat] = dx_work
    return dx_full.reshape(*orig_shape[:-1], k)


def _backward_dx_chunked_mxfp4(
    grad_y: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int,
    active_row_mask: torch.Tensor | slice | None,
    chunk_out: int | None = None,
) -> torch.Tensor:
    """Compute `dX = dY @ W_dequant` for MXFP4 weights strictly on active rows, single-shot when `N <= chunk_out`."""
    orig_shape = grad_y.shape
    n, k_half = weight.shape
    k = k_half * 2
    if chunk_out is None:
        chunk_out = default_dequant_chunk_n(grad_y.device)

    if isinstance(active_row_mask, slice):
        dy_act = grad_y[..., active_row_mask, :]
        if dy_act.numel() == 0:
            return grad_y.new_zeros(*orig_shape[:-1], k)
        dx_act = _backward_dx_chunked_mxfp4(
            dy_act, weight, scale, block_size, None, chunk_out=chunk_out
        )
        dx_full = grad_y.new_zeros(*orig_shape[:-1], k)
        dx_full[..., active_row_mask, :] = dx_act
        return dx_full

    dy_flat = grad_y.reshape(-1, n)
    m = dy_flat.shape[0]
    compute_dtype = grad_y.dtype
    zero_sync_mask: torch.Tensor | None = None
    mask_flat: torch.Tensor | None = None

    if active_row_mask is not None:
        mask_flat = active_row_mask.reshape(-1).to(dtype=torch.bool, device=grad_y.device)
        if grad_y.is_cuda:
            dy_work = torch.where(mask_flat.unsqueeze(-1), dy_flat, dy_flat.new_zeros(()))
            zero_sync_mask = mask_flat
        else:
            if not bool(mask_flat.any()):
                return grad_y.new_zeros(*orig_shape[:-1], k)
            dy_work = dy_flat[mask_flat]
    else:
        dy_work = dy_flat

    if n <= chunk_out:
        w_full = dequant_mxfp4_e8m0(weight, scale, block_size=block_size, out_dtype=compute_dtype)
        dx_work = torch.matmul(dy_work, w_full)
    else:
        dx_acc = dy_work.new_zeros(dy_work.shape[0], k, dtype=torch.float32)
        for n0 in range(0, n, chunk_out):
            n1 = min(n0 + chunk_out, n)
            w_chunk = dequant_mxfp4_e8m0(
                weight[n0:n1], scale[n0:n1], block_size=block_size, out_dtype=compute_dtype
            )
            dx_acc.add_(torch.matmul(dy_work[:, n0:n1], w_chunk).float())
        dx_work = dx_acc.to(compute_dtype)

    if zero_sync_mask is not None:
        dx_work = torch.where(zero_sync_mask.unsqueeze(-1), dx_work, dx_work.new_zeros(()))
        return dx_work.reshape(*orig_shape[:-1], k)
    if mask_flat is None:
        return dx_work.reshape(*orig_shape[:-1], k)
    dx_full = grad_y.new_zeros(m, k)
    dx_full[mask_flat] = dx_work
    return dx_full.reshape(*orig_shape[:-1], k)


class FrozenFP8LinearFn(torch.autograd.Function):
    """Frozen FP8-E4M3 + UE8M0 linear op: native/Triton-dequant forward, active-row `dX`-only backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        active_row_mask: torch.Tensor | slice | None,
        use_native_kernels: bool,
        chunk_out: int,
    ) -> torch.Tensor:
        global _NATIVE_FP8_FAILED
        ctx.block_size = block_size
        ctx.chunk_out = chunk_out
        if isinstance(active_row_mask, slice):
            ctx.active_row_slice = active_row_mask
            mask_tensor = None
        else:
            ctx.active_row_slice = None
            mask_tensor = active_row_mask
        # Frozen weights need no dW, so input activations `x` are never saved for backward.
        ctx.save_for_backward(weight, scale, mask_tensor)

        n, k = weight.shape
        if (
            use_native_kernels
            and not _NATIVE_FP8_FAILED
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and block_size in (32, 128)
            and k % block_size == 0
            and x.numel() > 0
            and weight.is_contiguous()
            and scale.is_contiguous()
            and hasattr(torch, "float8_e8m0fnu")
            and scale.dtype == torch.float8_e8m0fnu
        ):
            kernels = _try_load_native_kernels()
            if kernels is not None:
                try:
                    with _bf16_default_dtype():
                        qx, sx = kernels["act_quant"](
                            x, block_size, "ue8m0", torch.float8_e8m0fnu
                        )
                        return kernels["fp8_gemm"](
                            qx, sx, weight, scale, torch.float8_e8m0fnu, block_size=block_size
                        )
                except (RuntimeError, OSError, AssertionError, TypeError, ValueError) as exc:
                    _NATIVE_FP8_FAILED = True
                    warnings.warn(
                        f"TileLang fp8_gemm failed ({type(exc).__name__}: {exc}); "
                        "falling back to fused Triton E8M0 dequant + cuBLAS BF16 GEMM.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

        compute_dtype = x.dtype
        x_flat = x.reshape(-1, k)
        step = max(block_size, (chunk_out // block_size) * block_size)
        if n <= step:
            w_full = dequant_fp8_e8m0(weight, scale, block_size=block_size, out_dtype=compute_dtype)
            return F.linear(x_flat, w_full).reshape(*x.shape[:-1], n)
        out = x.new_empty(x_flat.shape[0], n, dtype=compute_dtype)
        for n0 in range(0, n, step):
            n1 = min(n0 + step, n)
            sb0 = n0 // block_size
            sb1 = (n1 + block_size - 1) // block_size
            w_chunk = dequant_fp8_e8m0(
                weight[n0:n1], scale[sb0:sb1], block_size=block_size, out_dtype=compute_dtype
            )
            out[:, n0:n1] = F.linear(x_flat, w_chunk)
        return out.reshape(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        weight, scale, mask_tensor = ctx.saved_tensors
        active_mask = ctx.active_row_slice if ctx.active_row_slice is not None else mask_tensor
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _backward_dx_chunked_fp8(
                grad_y,
                weight,
                scale,
                ctx.block_size,
                active_mask,
                chunk_out=ctx.chunk_out,
            )
        return grad_x, None, None, None, None, None, None


class FrozenMXFP4LinearFn(torch.autograd.Function):
    """Frozen MXFP4-E2M1 + UE8M0 linear op: native/Triton-dequant forward, active-row `dX`-only backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        active_row_mask: torch.Tensor | slice | None,
        use_native_kernels: bool,
        chunk_out: int,
    ) -> torch.Tensor:
        global _NATIVE_FP4_FAILED
        ctx.block_size = block_size
        ctx.chunk_out = chunk_out
        if isinstance(active_row_mask, slice):
            ctx.active_row_slice = active_row_mask
            mask_tensor = None
        else:
            ctx.active_row_slice = None
            mask_tensor = active_row_mask
        ctx.save_for_backward(weight, scale, mask_tensor)

        n, k_half = weight.shape
        k = k_half * 2
        if (
            use_native_kernels
            and not _NATIVE_FP4_FAILED
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and block_size == FP4_BLOCK_SIZE
            and k % block_size == 0
            and x.numel() > 0
            and hasattr(torch, "float4_e2m1fn_x2")
            and hasattr(torch, "float8_e8m0fnu")
            and scale.dtype == torch.float8_e8m0fnu
            and weight.is_contiguous()
            and scale.is_contiguous()
        ):
            kernels = _try_load_native_kernels()
            if kernels is not None:
                try:
                    with _bf16_default_dtype():
                        w_fp4 = (
                            weight
                            if weight.dtype == torch.float4_e2m1fn_x2
                            else weight.view(torch.float4_e2m1fn_x2)
                        )
                        qx, sx = kernels["act_quant"](
                            x, FP8_BLOCK_SIZE, "ue8m0", torch.float8_e8m0fnu
                        )
                        return kernels["fp4_gemm"](
                            qx,
                            sx,
                            w_fp4,
                            scale,
                            torch.float8_e8m0fnu,
                            act_block_size=FP8_BLOCK_SIZE,
                        )
                except (RuntimeError, OSError, AssertionError, TypeError, ValueError) as exc:
                    _NATIVE_FP4_FAILED = True
                    warnings.warn(
                        f"TileLang fp4_gemm failed ({type(exc).__name__}: {exc}); "
                        "falling back to fused Triton MXFP4 dequant + cuBLAS BF16 GEMM.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

        compute_dtype = x.dtype
        x_flat = x.reshape(-1, k)
        if n <= chunk_out:
            w_full = dequant_mxfp4_e8m0(weight, scale, block_size=block_size, out_dtype=compute_dtype)
            return F.linear(x_flat, w_full).reshape(*x.shape[:-1], n)
        out = x.new_empty(x_flat.shape[0], n, dtype=compute_dtype)
        for n0 in range(0, n, chunk_out):
            n1 = min(n0 + chunk_out, n)
            w_chunk = dequant_mxfp4_e8m0(
                weight[n0:n1], scale[n0:n1], block_size=block_size, out_dtype=compute_dtype
            )
            out[:, n0:n1] = F.linear(x_flat, w_chunk)
        return out.reshape(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        weight, scale, mask_tensor = ctx.saved_tensors
        active_mask = ctx.active_row_slice if ctx.active_row_slice is not None else mask_tensor
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _backward_dx_chunked_mxfp4(
                grad_y,
                weight,
                scale,
                ctx.block_size,
                active_mask,
                chunk_out=ctx.chunk_out,
            )
        return grad_x, None, None, None, None, None, None


class FrozenDenseLinearFn(torch.autograd.Function):
    """Frozen BF16/FP32 linear op with active-row backward masking and zero `dW`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        active_row_mask: torch.Tensor | slice | None,
    ) -> torch.Tensor:
        if isinstance(active_row_mask, slice):
            ctx.active_row_slice = active_row_mask
            mask_tensor = None
        else:
            ctx.active_row_slice = None
            mask_tensor = active_row_mask
        ctx.save_for_backward(weight, mask_tensor)
        return F.linear(x, weight.to(x.dtype))

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        weight, mask_tensor = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            n, k = weight.shape
            orig_shape = grad_y.shape
            if ctx.active_row_slice is not None:
                dy_act = grad_y[..., ctx.active_row_slice, :]
                dx_full = grad_y.new_zeros(*orig_shape[:-1], k)
                if dy_act.numel() > 0:
                    dx_act = torch.matmul(dy_act.reshape(-1, n), weight.to(grad_y.dtype))
                    dx_full[..., ctx.active_row_slice, :] = dx_act.reshape(*dy_act.shape[:-1], k)
                return dx_full, None, None

            dy_flat = grad_y.reshape(-1, n)
            if mask_tensor is not None:
                mask_flat = mask_tensor.reshape(-1).to(dtype=torch.bool, device=grad_y.device)
                if grad_y.is_cuda:
                    dy_work = torch.where(mask_flat.unsqueeze(-1), dy_flat, dy_flat.new_zeros(()))
                    dx_work = torch.matmul(dy_work, weight.to(grad_y.dtype))
                    dx_work = torch.where(mask_flat.unsqueeze(-1), dx_work, dx_work.new_zeros(()))
                    grad_x = dx_work.reshape(*orig_shape[:-1], k)
                else:
                    if not bool(mask_flat.any()):
                        return grad_y.new_zeros(*orig_shape[:-1], k), None, None
                    dx_work = torch.matmul(dy_flat[mask_flat], weight.to(grad_y.dtype))
                    dx_full = grad_y.new_zeros(dy_flat.shape[0], k)
                    dx_full[mask_flat] = dx_work
                    grad_x = dx_full.reshape(*orig_shape[:-1], k)
            else:
                grad_x = torch.matmul(dy_flat, weight.to(grad_y.dtype)).reshape(*orig_shape[:-1], k)
        return grad_x, None, None


def grouped_moe_forward_no_grad(
    x_sorted: torch.Tensor,
    sorted_w: torch.Tensor | None,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor | None,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor | None,
    active_ids: torch.Tensor,
    offs: torch.Tensor,
    *,
    quant_type: Literal["fp4", "fp8", "bf16", "fp32"] = "fp4",
    block_size: int = FP4_BLOCK_SIZE,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Zero-autograd grouped SwiGLU MoE forward across all active local experts."""
    tile_plan = None
    if _fused_mxfp4_gmm_enabled(x_sorted, w13_weight, quant_type, block_size) and x_sorted.shape[0] > 0:
        bm = _select_mxfp4_tile_m(int(x_sorted.shape[0]), int(active_ids.numel()))
        tile_plan = (bm, *_build_grouped_m_tiles(active_ids, offs, bm))
    h13 = grouped_dequant_mm(
        x_sorted,
        w13_weight,
        w13_scale,
        active_ids,
        offs,
        quant_type=quant_type,
        block_size=block_size,
        transpose_w=True,
        tile_plan=tile_plan,
    )
    h_mid = fused_weighted_swiglu_fwd(h13, sorted_w, swiglu_limit=swiglu_limit)
    del h13
    return grouped_dequant_mm(
        h_mid,
        w2_weight,
        w2_scale,
        active_ids,
        offs,
        quant_type=quant_type,
        block_size=block_size,
        transpose_w=True,
        tile_plan=tile_plan,
    )


class FrozenGroupedMXFP4MoEFn(torch.autograd.Function):
    """Fused 3D grouped SwiGLU MoE autograd op with active-row `dX`-only backward and zero Python loops.

    Executes all active local experts via fused 3D Triton dequantization + `F.grouped_mm`:
    - Forward computes `h13 = grouped_mm(x_sorted, w13_act^T)`, DeepSeek-V4.1 `swiglu_limit`
      weighted activation `h_mid`, and `y_sorted = grouped_mm(h_mid, w2_act^T)`.
    - Saves only the `M_grad` rows of `h13` requiring gradients (never saves `x_sorted` or
      dequantized weights, and omits verifier-only rows and verifier-only experts completely).
    - Backward runs strictly on `M_grad` rows and their active experts (`E_grad <= E_act`),
      scattering exact zero gradients to all inactive rows.
    """

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        sorted_w: torch.Tensor | None,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor | None,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor | None,
        active_ids: torch.Tensor,
        offs: torch.Tensor,
        sorted_e: torch.Tensor | None,
        grad_mask_sorted: torch.Tensor | None,
        quant_type: Literal["fp4", "fp8", "bf16", "fp32"],
        block_size: int,
        swiglu_limit: float,
    ) -> torch.Tensor:
        m_local, dim = x_sorted.shape
        tile_plan = None
        if _fused_mxfp4_gmm_enabled(x_sorted, w13_weight, quant_type, block_size) and m_local > 0:
            bm = _select_mxfp4_tile_m(int(m_local), int(active_ids.numel()))
            tile_plan = (bm, *_build_grouped_m_tiles(active_ids, offs, bm))
        h13 = grouped_dequant_mm(
            x_sorted,
            w13_weight,
            w13_scale,
            active_ids,
            offs,
            quant_type=quant_type,
            block_size=block_size,
            transpose_w=True,
            tile_plan=tile_plan,
        )
        h_mid = fused_weighted_swiglu_fwd(h13, sorted_w, swiglu_limit=swiglu_limit)
        y_sorted = grouped_dequant_mm(
            h_mid,
            w2_weight,
            w2_scale,
            active_ids,
            offs,
            quant_type=quant_type,
            block_size=block_size,
            transpose_w=True,
            tile_plan=tile_plan,
        )
        del h_mid, tile_plan

        ctx.quant_type = quant_type
        ctx.block_size = int(block_size)
        ctx.swiglu_limit = float(swiglu_limit)
        ctx.m_local = int(m_local)
        ctx.dim = int(dim)

        if not ctx.needs_input_grad[0]:
            ctx.empty_grad = True
            ctx.save_for_backward()
            return y_sorted

        if grad_mask_sorted is None:
            ctx.empty_grad = False
            ctx.save_for_backward(
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
                h13,
                sorted_w,
                active_ids,
                offs,
                None,
            )
            return y_sorted

        mask_bool = grad_mask_sorted.reshape(-1).to(device=x_sorted.device, dtype=torch.bool)
        grad_pos = torch.nonzero(mask_bool, as_tuple=False).squeeze(-1)
        if grad_pos.numel() == 0:
            ctx.empty_grad = True
            ctx.save_for_backward()
            return y_sorted

        if sorted_e is None:
            raise ValueError("sorted_e must be provided when grad_mask_sorted is set")
        # `grad_pos` is strictly increasing, so `e_grad = sorted_e[grad_pos]` remains sorted by expert ID.
        h13_grad = h13.index_select(0, grad_pos).contiguous()
        w_grad = sorted_w.index_select(0, grad_pos).contiguous() if sorted_w is not None else None
        e_grad = sorted_e.index_select(0, grad_pos)
        g_counts = torch.bincount(e_grad, minlength=w13_weight.shape[0])
        grad_active_ids = torch.nonzero(g_counts > 0, as_tuple=False).squeeze(-1).to(torch.int32)
        grad_offs = g_counts.index_select(0, grad_active_ids.long()).cumsum(0, dtype=torch.int32)
        ctx.empty_grad = False
        ctx.save_for_backward(
            w13_weight,
            w13_scale,
            w2_weight,
            w2_scale,
            h13_grad,
            w_grad,
            grad_active_ids,
            grad_offs,
            grad_pos,
        )
        return y_sorted

    @staticmethod
    def backward(ctx, grad_y_sorted: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,) * 13
        if ctx.empty_grad:
            return (grad_y_sorted.new_zeros((ctx.m_local, ctx.dim)),) + (None,) * 12

        (
            w13_weight,
            w13_scale,
            w2_weight,
            w2_scale,
            h13_grad,
            w_grad,
            grad_active_ids,
            grad_offs,
            grad_pos,
        ) = ctx.saved_tensors

        dy_grad = (
            grad_y_sorted.index_select(0, grad_pos).contiguous()
            if grad_pos is not None
            else grad_y_sorted.contiguous()
        )
        bwd_tile_plan = None
        if _fused_mxfp4_gmm_enabled(dy_grad, w2_weight, ctx.quant_type, ctx.block_size) and dy_grad.shape[0] > 0:
            bm = _select_mxfp4_tile_m(int(dy_grad.shape[0]), int(grad_active_ids.numel()))
            bwd_tile_plan = (bm, *_build_grouped_m_tiles(grad_active_ids, grad_offs, bm))
        dh_mid = grouped_dequant_mm(
            dy_grad,
            w2_weight,
            w2_scale,
            grad_active_ids,
            grad_offs,
            quant_type=ctx.quant_type,
            block_size=ctx.block_size,
            transpose_w=False,
            tile_plan=bwd_tile_plan,
        )
        dh13 = fused_weighted_swiglu_bwd(dh_mid, h13_grad, w_grad, swiglu_limit=ctx.swiglu_limit)
        del dh_mid
        dx_grad = grouped_dequant_mm(
            dh13,
            w13_weight,
            w13_scale,
            grad_active_ids,
            grad_offs,
            quant_type=ctx.quant_type,
            block_size=ctx.block_size,
            transpose_w=False,
            tile_plan=bwd_tile_plan,
        )
        del dh13, bwd_tile_plan

        if grad_pos is None:
            grad_x = dx_grad
        else:
            grad_x = grad_y_sorted.new_zeros((ctx.m_local, ctx.dim))
            grad_x.index_copy_(0, grad_pos, dx_grad)
        return (grad_x,) + (None,) * 12


FrozenGroupedMoEFn = FrozenGroupedMXFP4MoEFn


class _FusedHCSplitSinkhornFn(torch.autograd.Function):
    """Single-launch Triton mHC Sinkhorn (`hc_mult=4`) eliminating 160 eager kernels per call."""

    @staticmethod
    def forward(
        ctx,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        sinkhorn_iters: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = mixes.shape[:-1]
        m_flat = mixes.reshape(-1, 24).float().contiguous()
        n = int(m_flat.shape[0])
        s_c = hc_scale.float().contiguous()
        b_c = hc_base.float().contiguous()
        pre = torch.empty((n, 4), dtype=torch.float32, device=m_flat.device)
        post = torch.empty((n, 4), dtype=torch.float32, device=m_flat.device)
        comb = torch.empty((n, 4, 4), dtype=torch.float32, device=m_flat.device)
        need_grad = ctx.needs_input_grad[0]
        n_steps = 2 * sinkhorn_iters - 1
        if need_grad and n > 0:
            c0 = torch.empty((n, 4, 4), dtype=torch.float32, device=m_flat.device)
            y_hist = torch.empty((n, n_steps, 4, 4), dtype=torch.float32, device=m_flat.device)
            inv_hist = torch.empty((n, n_steps, 4), dtype=torch.float32, device=m_flat.device)
        else:
            c0 = y_hist = inv_hist = pre

        if n > 0:
            _hc_split_sinkhorn_fwd_triton_kernel[(n,)](
                m_flat,
                s_c,
                b_c,
                pre,
                post,
                comb,
                c0,
                y_hist,
                inv_hist,
                n,
                ITERS=sinkhorn_iters,
                EPS=eps,
                SAVE_HIST=need_grad,
                num_warps=1,
            )
        ctx.sinkhorn_iters = int(sinkhorn_iters)
        ctx.eps = float(eps)
        ctx.orig_dtype = mixes.dtype
        ctx.orig_shape = orig_shape
        if need_grad:
            ctx.save_for_backward(pre, post, c0, y_hist, inv_hist, s_c)
        return pre.view(*orig_shape, 4), post.view(*orig_shape, 4), comb.view(*orig_shape, 4, 4)

    @staticmethod
    def backward(ctx, dpre: torch.Tensor | None, dpost: torch.Tensor | None, dcomb: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        pre, post, c0, y_hist, inv_hist, s_c = ctx.saved_tensors
        n = int(pre.shape[0])
        dmix = torch.empty((n, 24), dtype=torch.float32, device=pre.device)
        if n > 0:
            dp = dpre.reshape(n, 4).float().contiguous() if dpre is not None else torch.zeros_like(pre)
            dpo = dpost.reshape(n, 4).float().contiguous() if dpost is not None else torch.zeros_like(post)
            dc = dcomb.reshape(n, 4, 4).float().contiguous() if dcomb is not None else torch.zeros_like(c0)
            _hc_split_sinkhorn_bwd_triton_kernel[(n,)](
                dp,
                dpo,
                dc,
                pre,
                post,
                c0,
                y_hist,
                inv_hist,
                s_c,
                dmix,
                n,
                ITERS=ctx.sinkhorn_iters,
                EPS=ctx.eps,
                num_warps=1,
            )
        return dmix.view(*ctx.orig_shape, 24).to(ctx.orig_dtype), None, None, None, None


def fused_hc_split_sinkhorn_triton(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run fused Triton `hc_split_sinkhorn` when eligible on CUDA (`hc_mult=4`), else return `None`."""
    if not (
        _TRITON_AVAILABLE
        and mixes.is_cuda
        and mixes.dtype in (torch.float32, torch.bfloat16)
        and mixes.shape[-1] == 24
        and sinkhorn_iters >= 1
        and not hc_scale.requires_grad
        and not hc_base.requires_grad
        and os.environ.get("DSV41_DISABLE_TRITON_DEQUANT", "0") != "1"
    ):
        return None
    if torch.is_grad_enabled() and mixes.requires_grad:
        return _FusedHCSplitSinkhornFn.apply(mixes, hc_scale, hc_base, int(sinkhorn_iters), float(eps))
    orig_shape = mixes.shape[:-1]
    m_flat = mixes.reshape(-1, 24).float().contiguous()
    n = int(m_flat.shape[0])
    s_c = hc_scale.float().contiguous()
    b_c = hc_base.float().contiguous()
    pre = torch.empty((n, 4), dtype=torch.float32, device=m_flat.device)
    post = torch.empty((n, 4), dtype=torch.float32, device=m_flat.device)
    comb = torch.empty((n, 4, 4), dtype=torch.float32, device=m_flat.device)
    if n > 0:
        _hc_split_sinkhorn_fwd_triton_kernel[(n,)](
            m_flat,
            s_c,
            b_c,
            pre,
            post,
            comb,
            pre,
            pre,
            pre,
            n,
            ITERS=int(sinkhorn_iters),
            EPS=float(eps),
            SAVE_HIST=False,
            num_warps=1,
        )
    return pre.view(*orig_shape, 4), post.view(*orig_shape, 4), comb.view(*orig_shape, 4, 4)


# ---------------------------------------------------------------------------
# Differentiable Tensor-Parallel Autograd Primitives (Exact TP4 Gradients)
# ---------------------------------------------------------------------------


class _CopyToTPRegionFn(torch.autograd.Function):
    """Identity in forward; TP all-reduce in backward (Megatron `f` operator)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group):
        ctx.tp_group = tp_group
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.tp_group is not None and dist.is_initialized() and dist.get_world_size(ctx.tp_group) > 1:
            grad_output = grad_output.contiguous()
            dist.all_reduce(grad_output, group=ctx.tp_group)
        return grad_output, None


class _ReduceFromTPRegionFn(torch.autograd.Function):
    """TP all-reduce in forward; identity in backward (Megatron `g` operator)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group):
        if tp_group is not None and dist.is_initialized() and dist.get_world_size(tp_group) > 1:
            out = x.float().contiguous()
            dist.all_reduce(out, group=tp_group)
            return out.to(x.dtype)
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class _GatherFromTPRegionFn(torch.autograd.Function):
    """TP all-gather along `dim` in forward; rank-slice in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group, dim: int):
        ctx.tp_group = tp_group
        ctx.dim = dim
        if tp_group is None or not dist.is_initialized() or dist.get_world_size(tp_group) <= 1:
            return x
        ws = dist.get_world_size(tp_group)
        parts = [torch.empty_like(x) for _ in range(ws)]
        dist.all_gather(parts, x.contiguous(), group=tp_group)
        return torch.cat(parts, dim=dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        tp_group = ctx.tp_group
        if tp_group is None or not dist.is_initialized() or dist.get_world_size(tp_group) <= 1:
            return grad_output, None, None
        ws = dist.get_world_size(tp_group)
        rank = dist.get_rank(tp_group)
        chunk = grad_output.size(ctx.dim) // ws
        return grad_output.narrow(ctx.dim, rank * chunk, chunk).contiguous(), None, None


def tp_copy_to_region(x: torch.Tensor, tp_group=None) -> torch.Tensor:
    if tp_group is None or not dist.is_initialized() or dist.get_world_size(tp_group) <= 1:
        return x
    return _CopyToTPRegionFn.apply(x, tp_group)


def tp_reduce_from_region(x: torch.Tensor, tp_group=None) -> torch.Tensor:
    if tp_group is None or not dist.is_initialized() or dist.get_world_size(tp_group) <= 1:
        return x
    return _ReduceFromTPRegionFn.apply(x, tp_group)


def tp_gather_from_region(x: torch.Tensor, tp_group=None, dim: int = -1) -> torch.Tensor:
    if tp_group is None or not dist.is_initialized() or dist.get_world_size(tp_group) <= 1:
        return x
    return _GatherFromTPRegionFn.apply(x, tp_group, dim)


# ---------------------------------------------------------------------------
# FrozenQuantLinear & RowSelectiveLoRALinear Modules
# ---------------------------------------------------------------------------


class FrozenQuantLinear(nn.Module):
    """Frozen linear projection supporting FP8-E8M0, MXFP4-E8M0, BF16, and FP32 weights.

    Parameters are registered with `requires_grad=False`. Optional TP4 sharding is applied
    via `parallel_mode` (`"none"`, `"column"`, or `"row"`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        quant_type: Literal["fp8", "fp4", "bf16", "fp32"] = "fp8",
        parallel_mode: Literal["none", "column", "row"] = "none",
        tp_group=None,
        tp_size: int = 1,
        block_size: int = FP8_BLOCK_SIZE,
        use_native_kernels: bool = True,
        chunk_out: int | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.global_in_features = in_features
        self.global_out_features = out_features
        self.quant_type = quant_type
        self.parallel_mode = parallel_mode
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.block_size = block_size
        self.use_native_kernels = use_native_kernels
        self.chunk_out = default_dequant_chunk_n(device) if chunk_out is None else int(chunk_out)

        if parallel_mode == "column":
            if out_features % tp_size != 0:
                raise ValueError(f"out_features={out_features} not divisible by tp_size={tp_size}")
            local_in, local_out = in_features, out_features // tp_size
        elif parallel_mode == "row":
            if in_features % tp_size != 0:
                raise ValueError(f"in_features={in_features} not divisible by tp_size={tp_size}")
            local_in, local_out = in_features // tp_size, out_features
        else:
            local_in, local_out = in_features, out_features

        self.in_features = local_in
        self.out_features = local_out
        scale_dtype = torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.float32

        if quant_type == "fp4":
            fp4_dt = torch.float4_e2m1fn_x2 if hasattr(torch, "float4_e2m1fn_x2") else torch.int8
            self.weight = nn.Parameter(
                torch.empty(local_out, local_in // 2, dtype=fp4_dt, device=device),
                requires_grad=False,
            )
            self.scale = nn.Parameter(
                torch.empty(local_out, local_in // block_size, dtype=scale_dtype, device=device),
                requires_grad=False,
            )
        elif quant_type == "fp8":
            self.weight = nn.Parameter(
                torch.empty(local_out, local_in, dtype=torch.float8_e4m3fn, device=device),
                requires_grad=False,
            )
            self.scale = nn.Parameter(
                torch.empty(
                    (local_out + block_size - 1) // block_size,
                    (local_in + block_size - 1) // block_size,
                    dtype=scale_dtype,
                    device=device,
                ),
                requires_grad=False,
            )
        elif quant_type == "bf16":
            self.weight = nn.Parameter(
                torch.empty(local_out, local_in, dtype=torch.bfloat16, device=device),
                requires_grad=False,
            )
            self.register_parameter("scale", None)
        elif quant_type == "fp32":
            self.weight = nn.Parameter(
                torch.empty(local_out, local_in, dtype=torch.float32, device=device),
                requires_grad=False,
            )
            self.register_parameter("scale", None)
        else:
            raise ValueError(f"Unsupported quant_type={quant_type!r}")

    @torch.no_grad()
    def load_float_weight(self, w_float: torch.Tensor) -> None:
        """Quantize and load an unquantized `[local_out, local_in]` weight tensor."""
        w_float = w_float.to(self.weight.device)
        if self.quant_type == "fp8":
            q, s = quantize_fp8_e8m0(w_float, block_size=self.block_size)
            self.weight.data.copy_(q)
            self.scale.data.copy_(s.to(self.scale.dtype))
        elif self.quant_type == "fp4":
            q, s = quantize_mxfp4_e8m0(
                w_float,
                block_size=self.block_size,
                as_fp4_dtype=hasattr(torch, "float4_e2m1fn_x2")
                and self.weight.dtype == torch.float4_e2m1fn_x2,
            )
            self.weight.data.view(torch.uint8).copy_(q.view(torch.uint8))
            self.scale.data.copy_(s.to(self.scale.dtype))
        else:
            self.weight.data.copy_(w_float.to(self.weight.dtype))

    @torch.no_grad()
    def dequantize(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Return dequantized local `[local_out, local_in]` weight tensor."""
        if self.quant_type == "fp8":
            return dequant_fp8_e8m0(
                self.weight, self.scale, block_size=self.block_size, out_dtype=out_dtype
            )
        if self.quant_type == "fp4":
            return dequant_mxfp4_e8m0(
                self.weight, self.scale, block_size=self.block_size, out_dtype=out_dtype
            )
        return self.weight.to(out_dtype)

    def _raw_linear(
        self, x: torch.Tensor, active_row_mask: torch.Tensor | slice | None = None
    ) -> torch.Tensor:
        if self.quant_type == "fp8":
            return FrozenFP8LinearFn.apply(
                x,
                self.weight,
                self.scale,
                self.block_size,
                active_row_mask,
                self.use_native_kernels,
                self.chunk_out,
            )
        if self.quant_type == "fp4":
            return FrozenMXFP4LinearFn.apply(
                x,
                self.weight,
                self.scale,
                self.block_size,
                active_row_mask,
                self.use_native_kernels,
                self.chunk_out,
            )
        return FrozenDenseLinearFn.apply(x, self.weight, active_row_mask)

    def forward(
        self, x: torch.Tensor, active_row_mask: torch.Tensor | slice | None = None
    ) -> torch.Tensor:
        if self.parallel_mode == "column":
            x = tp_copy_to_region(x, self.tp_group)
            return self._raw_linear(x, active_row_mask)
        if self.parallel_mode == "row":
            y = self._raw_linear(x, active_row_mask)
            return tp_reduce_from_region(y, self.tp_group)
        return self._raw_linear(x, active_row_mask)


class RowSelectiveLoRALinear(nn.Module):
    """FrozenQuantLinear with trainable FP32 LoRA factors and row-selective activation.

    Matches PEFT / Hyperflare PR #432 LoRA scaling (`alpha / r`) and TP4 sharding:
    - `parallel_mode="none"`: `lora_A [r, in]`, `lora_B [out, r]` (both replicated).
    - `parallel_mode="column"`: `lora_A [r, in]` (replicated), `lora_B [out_local, r]` (sharded).
    - `parallel_mode="row"`: `lora_A [r, in_local]` (sharded), `lora_B [out, r]` (replicated).

    During packed One-Pass `[V | P' | D]` execution, `lora_row_mask` selects strictly the noisy
    draft rows `D`, leaving verifier rows `V` and pending anchor `P'` bit-identical to the frozen
    base projection.
    """

    def __init__(
        self,
        base: FrozenQuantLinear,
        *,
        rank: int = 256,
        alpha: float = 512.0,
        adapter_name: str = "",
    ):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.adapter_name = adapter_name
        self.lora_enabled = True

        device = base.weight.device
        if base.parallel_mode == "column":
            a_in, b_out = base.global_in_features, base.out_features
        elif base.parallel_mode == "row":
            a_in, b_out = base.in_features, base.global_out_features
        else:
            a_in, b_out = base.in_features, base.out_features

        # Train strictly in FP32 (SoloSpec specification).
        self.lora_A = nn.Parameter(torch.empty(self.rank, a_in, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(b_out, self.rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def _lora_delta(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mode = self.base.parallel_mode
        tp_group = self.base.tp_group
        if mode == "column":
            h = F.linear(xf, self.lora_A)
            h = tp_copy_to_region(h, tp_group)
            return F.linear(h, self.lora_B)
        if mode == "row":
            h_local = F.linear(xf, self.lora_A)
            h = tp_reduce_from_region(h_local, tp_group)
            return F.linear(h, self.lora_B)
        return F.linear(F.linear(xf, self.lora_A), self.lora_B)

    def forward(
        self,
        x: torch.Tensor,
        *,
        lora_row_mask: torch.Tensor | slice | None = None,
        grad_row_mask: torch.Tensor | slice | None = None,
    ) -> torch.Tensor:
        base_out = self.base(x, active_row_mask=grad_row_mask)
        if not self.lora_enabled:
            return base_out

        if lora_row_mask is None:
            delta = self._lora_delta(x)
            return (base_out.float() + self.scaling * delta).to(base_out.dtype)

        # Zero-sync contiguous tail slice fast path for One-Pass [V | P' | D] rows.
        if isinstance(lora_row_mask, slice):
            start = lora_row_mask.start or 0
            stop = lora_row_mask.stop
            m_len = x.shape[-2]
            end = m_len if stop is None else stop
            if end <= start:
                return base_out
            x_act = x[..., start:end, :]
            delta_act = self._lora_delta(x_act)
            mid = (base_out[..., start:end, :].float() + self.scaling * delta_act).to(base_out.dtype)
            parts = []
            if start > 0:
                parts.append(base_out[..., :start, :])
            parts.append(mid)
            if end < m_len:
                parts.append(base_out[..., end:, :])
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)

        mask_flat = lora_row_mask.reshape(-1).to(dtype=torch.bool, device=x.device)
        if not bool(mask_flat.any()):
            return base_out

        x_flat = x.reshape(-1, x.shape[-1])
        delta_active = self._lora_delta(x_flat[mask_flat])
        out_f32 = base_out.float().reshape(-1, base_out.shape[-1]).clone()
        out_f32[mask_flat] = out_f32[mask_flat] + self.scaling * delta_active
        return out_f32.reshape_as(base_out).to(base_out.dtype)

    @torch.no_grad()
    def full_lora_ab(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather full unsharded FP32 `(A, B)` across the TP group for export, SVD, or merge."""
        a = self.lora_A.detach().float()
        b = self.lora_B.detach().float()
        tp_group = self.base.tp_group
        if tp_group is not None and dist.is_initialized() and dist.get_world_size(tp_group) > 1:
            if self.base.parallel_mode == "column":
                b = tp_gather_from_region(b, tp_group, dim=0)
            elif self.base.parallel_mode == "row":
                a = tp_gather_from_region(a, tp_group, dim=1)
        return a.contiguous(), b.contiguous()

    @torch.no_grad()
    def load_full_lora_ab(self, full_a: torch.Tensor, full_b: torch.Tensor) -> None:
        """Load unsharded FP32 `(A, B)`, slicing cleanly for the local TP rank."""
        tp_group = self.base.tp_group
        tp_rank = (
            dist.get_rank(tp_group)
            if (tp_group is not None and dist.is_initialized())
            else 0
        )
        tp_size = self.base.tp_size
        if self.base.parallel_mode == "column" and tp_size > 1:
            chunk = full_b.shape[0] // tp_size
            local_b = full_b.narrow(0, tp_rank * chunk, chunk)
            local_a = full_a
        elif self.base.parallel_mode == "row" and tp_size > 1:
            chunk = full_a.shape[1] // tp_size
            local_a = full_a.narrow(1, tp_rank * chunk, chunk)
            local_b = full_b
        else:
            local_a, local_b = full_a, full_b
        self.lora_A.data.copy_(local_a.to(device=self.lora_A.device, dtype=torch.float32))
        self.lora_B.data.copy_(local_b.to(device=self.lora_B.device, dtype=torch.float32))


def fake_quantize_fp8_e8m0_ste(
    w_eff: torch.Tensor,
    *,
    base_w: torch.Tensor | None = None,
    block_size: int = FP8_BLOCK_SIZE,
    mode: Literal["rtn", "optimal_delta"] = "rtn",
) -> torch.Tensor:
    """Use the exported FP8 weight in forward and the identity Jacobian in backward."""
    with torch.no_grad():
        if mode == "optimal_delta" and base_w is not None:
            # Keep exponent counts on device: training needs no host-side merge report.
            q, scale, _ = _quantize_fp8_delta(base_w, w_eff - base_w, block_size)
        elif mode in ("rtn", "optimal_delta"):
            q, scale = quantize_fp8_e8m0(w_eff, block_size)
        else:
            raise ValueError(f"Unknown FP8 QAT mode: {mode}")
        w_q = dequant_fp8_e8m0(q, scale, block_size, out_dtype=torch.float32)
    return w_eff + (w_q - w_eff).detach()


class FP8MergedLoRALinearSTE(RowSelectiveLoRALinear):
    """Train the local FP8 merge on adapter rows, leaving all frozen rows on the original kernel."""

    def __init__(
        self,
        base: FrozenQuantLinear,
        *,
        rank: int = 256,
        alpha: float = 512.0,
        adapter_name: str = "",
        qat_enabled: bool = True,
        qat_mode: Literal["rtn", "optimal_delta"] = "rtn",
        qat_block_size: int = FP8_BLOCK_SIZE,
    ):
        super().__init__(base, rank=rank, alpha=alpha, adapter_name=adapter_name)
        self.qat_enabled = qat_enabled
        self.qat_mode = qat_mode
        self.qat_block_size = qat_block_size

    @classmethod
    def from_row_selective_lora(
        cls,
        mod: RowSelectiveLoRALinear,
        *,
        qat_enabled: bool = True,
        qat_mode: Literal["rtn", "optimal_delta"] = "rtn",
        qat_block_size: int = FP8_BLOCK_SIZE,
    ) -> FP8MergedLoRALinearSTE:
        """Share the actual parameters without allocating random replacements or advancing the RNG."""
        wrapped = cls.__new__(cls)
        nn.Module.__init__(wrapped)
        wrapped.base = mod.base
        wrapped.lora_A, wrapped.lora_B = mod.lora_A, mod.lora_B
        wrapped.rank, wrapped.alpha, wrapped.scaling = mod.rank, mod.alpha, mod.scaling
        wrapped.adapter_name, wrapped.lora_enabled = mod.adapter_name, mod.lora_enabled
        wrapped.training = mod.training
        wrapped.qat_enabled, wrapped.qat_mode, wrapped.qat_block_size = qat_enabled, qat_mode, qat_block_size
        return wrapped

    def _merged_linear(self, x: torch.Tensor) -> torch.Tensor:
        mode, group = self.base.parallel_mode, self.base.tp_group
        a, b = self.lora_A, self.lora_B
        # The local product has exactly the base shard's shape. Sum the replicated
        # factor's gradient across shards before the trainer averages replicas.
        if mode == "column":
            x = tp_copy_to_region(x, group)
            a = tp_copy_to_region(a, group)
        elif mode == "row":
            b = tp_copy_to_region(b, group)
        w0 = self.base.dequantize(out_dtype=torch.float32)
        w_eff = w0 + self.scaling * (b @ a)
        w_ste = fake_quantize_fp8_e8m0_ste(w_eff, base_w=w0, block_size=self.qat_block_size, mode=self.qat_mode)
        y = F.linear(x.float(), w_ste)
        if mode == "row":
            y = tp_reduce_from_region(y, group)
        return y.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        lora_row_mask: torch.Tensor | slice | None = None,
        grad_row_mask: torch.Tensor | slice | None = None,
    ) -> torch.Tensor:
        if not self.lora_enabled:
            return self.base(x, active_row_mask=grad_row_mask)
        if not self.qat_enabled or self.base.quant_type != "fp8":
            return super().forward(x, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask)
        if lora_row_mask is None:
            return self._merged_linear(x)

        base_out = self.base(x, active_row_mask=grad_row_mask)
        if isinstance(lora_row_mask, slice):
            index = (..., lora_row_mask, slice(None))
        else:
            mask = lora_row_mask.to(device=x.device, dtype=torch.bool)
            if mask.numel() == x.shape[-2]:
                index = (..., mask.reshape(-1), slice(None))
            else:
                index = (mask.reshape(x.shape[:-1]),)
        x_act = x[index]
        if x_act.numel() == 0:
            return base_out
        out = base_out.clone()
        out[index] = self._merged_linear(x_act)
        return out


def convert_lora_modules_to_fp8_qat(
    module: nn.Module,
    *,
    qat_enabled: bool = True,
    qat_mode: Literal["rtn", "optimal_delta"] = "rtn",
) -> int:
    """Wrap FP8 LoRA children once, retaining tied modules and optimizer parameter identities."""
    converted: dict[RowSelectiveLoRALinear, FP8MergedLoRALinearSTE] = {}
    for name, child in module.named_modules(remove_duplicate=False):
        if isinstance(child, FP8MergedLoRALinearSTE):
            child.qat_enabled, child.qat_mode = qat_enabled, qat_mode
        elif name and isinstance(child, RowSelectiveLoRALinear) and child.base.quant_type == "fp8":
            if child not in converted:
                converted[child] = FP8MergedLoRALinearSTE.from_row_selective_lora(
                    child, qat_enabled=qat_enabled, qat_mode=qat_mode, qat_block_size=child.base.block_size
                )
            module.set_submodule(name, converted[child])
    return len(converted)


def set_module_fp8_qat_enabled(module: nn.Module, enabled: bool) -> int:
    """Toggle fake quantization independently of LoRA enablement and return the wrapper count."""
    count = 0
    for child in module.modules():
        if isinstance(child, FP8MergedLoRALinearSTE):
            child.qat_enabled = enabled
            count += 1
    return count


def set_module_lora_enabled(module: nn.Module, enabled: bool) -> None:
    """Toggle LoRA across all `RowSelectiveLoRALinear` submodules without freezing parameters."""
    for m in module.modules():
        if isinstance(m, RowSelectiveLoRALinear):
            m.lora_enabled = enabled


# ---------------------------------------------------------------------------
# Built-in Finite-Difference & BF16-Reference Gradient Verification Suite
# ---------------------------------------------------------------------------


def run_self_tests(device: str = "cpu") -> dict[str, float]:
    """Verify FP8/MXFP4 quant/dequant accuracy, exact `dX` gradients, and row-selective LoRA."""
    torch.manual_seed(42)
    dev = torch.device(device)
    metrics: dict[str, float] = {}

    # 1. FP8 E4M3 + UE8M0 finite-difference gradcheck + exact reference comparison
    w_ref_fp8 = torch.randn(64, 96, device=dev, dtype=torch.float32) * 0.25
    w_fp8, s_fp8 = quantize_fp8_e8m0(w_ref_fp8, block_size=32)
    w_fp8_deq = dequant_fp8_e8m0(w_fp8, s_fp8, block_size=32, out_dtype=torch.float64)

    x_gc = torch.randn(3, 4, 96, device=dev, dtype=torch.float64, requires_grad=True)
    ok_fp8 = torch.autograd.gradcheck(
        lambda inp: FrozenFP8LinearFn.apply(inp, w_fp8, s_fp8, 32, None, False, 32),
        (x_gc,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert ok_fp8, "FP8 gradcheck failed"

    # Compare FP32 exact & BF16 forward/dX against explicit dequantized reference
    x_fp32 = torch.randn(2, 6, 96, device=dev, dtype=torch.float32, requires_grad=True)
    x_fp32_ref = x_fp32.detach().clone().requires_grad_(True)
    y_fp8_f32 = FrozenFP8LinearFn.apply(x_fp32, w_fp8, s_fp8, 32, None, False, 32)
    y_ref_f32 = F.linear(x_fp32_ref, w_fp8_deq.float())
    dy_f32 = torch.randn_like(y_fp8_f32)
    y_fp8_f32.backward(dy_f32)
    y_ref_f32.backward(dy_f32)
    fp8_f32_err = float((x_fp32.grad - x_fp32_ref.grad).abs().max().item())
    assert fp8_f32_err < 1e-5, f"FP8 FP32 dX mismatch: {fp8_f32_err}"
    metrics["fp8_fp32_dx_max_err"] = fp8_f32_err

    x_bf16 = torch.randn(2, 6, 96, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_bf16_ref = x_bf16.detach().clone().requires_grad_(True)
    y_fp8 = FrozenFP8LinearFn.apply(x_bf16, w_fp8, s_fp8, 32, None, False, 32)
    y_ref = F.linear(x_bf16_ref, w_fp8_deq.to(torch.bfloat16))
    dy = torch.randn_like(y_fp8)
    y_fp8.backward(dy)
    y_ref.backward(dy)
    fp8_dx_rel = float(
        ((x_bf16.grad - x_bf16_ref.grad).float().norm() / x_bf16_ref.grad.float().norm().clamp_min(1e-6)).item()
    )
    assert fp8_dx_rel < 1e-2, f"FP8 BF16 dX relative mismatch: {fp8_dx_rel}"
    metrics["fp8_bf16_dx_rel_err"] = fp8_dx_rel

    # 2. MXFP4 E2M1 + UE8M0 finite-difference gradcheck + active-row masking test
    w_ref_fp4 = torch.randn(64, 96, device=dev, dtype=torch.float32) * 0.25
    w_fp4, s_fp4 = quantize_mxfp4_e8m0(w_ref_fp4, block_size=32)
    w_fp4_deq = dequant_mxfp4_e8m0(w_fp4, s_fp4, block_size=32, out_dtype=torch.float64)

    x_gc4 = torch.randn(2, 4, 96, device=dev, dtype=torch.float64, requires_grad=True)
    mask4 = torch.tensor([[False, False, True, True], [False, True, True, False]], device=dev)
    ok_fp4_full = torch.autograd.gradcheck(
        lambda inp: FrozenMXFP4LinearFn.apply(inp, w_fp4, s_fp4, 32, None, False, 32),
        (x_gc4,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert ok_fp4_full, "MXFP4 full gradcheck failed"
    ok_fp4_masked = torch.autograd.gradcheck(
        lambda inp: FrozenMXFP4LinearFn.apply(inp, w_fp4, s_fp4, 32, mask4, False, 32)[mask4],
        (x_gc4,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert ok_fp4_masked, "MXFP4 masked gradcheck failed"

    # Verify inactive rows get exact zero gradient, active rows match exact W_dequant reference
    x4 = torch.randn(2, 4, 96, device=dev, dtype=torch.float32, requires_grad=True)
    x4_ref = x4.detach().clone().requires_grad_(True)
    y4 = FrozenMXFP4LinearFn.apply(x4, w_fp4, s_fp4, 32, mask4, False, 32)
    y4_ref = F.linear(x4_ref, w_fp4_deq.float())
    dy4 = torch.randn_like(y4)
    y4.backward(dy4)
    y4_ref.backward(dy4 * mask4.unsqueeze(-1).float())
    assert torch.equal(x4.grad[~mask4], torch.zeros_like(x4.grad[~mask4])), "Inactive row leaked grad"
    fp4_dx_err = float((x4.grad - x4_ref.grad).abs().max().item())
    assert fp4_dx_err < 1e-5, f"MXFP4 dX mismatch: {fp4_dx_err}"
    metrics["mxfp4_fp32_dx_max_err"] = fp4_dx_err

    # 3. RowSelectiveLoRALinear: verifier rows untouched, draft rows get LoRA + exact grads, base frozen
    base_mod = FrozenQuantLinear(96, 64, quant_type="fp8", use_native_kernels=False, device=dev)
    base_mod.load_float_weight(w_ref_fp8)
    lora_mod = RowSelectiveLoRALinear(base_mod, rank=8, alpha=16.0)
    with torch.no_grad():
        lora_mod.lora_B.normal_(std=0.05)

    x_pvd = torch.randn(2, 6, 96, device=dev, dtype=torch.float32, requires_grad=True)
    draft_mask = torch.tensor(
        [[False, False, False, True, True, True], [False, False, False, True, True, True]],
        device=dev,
    )
    out_pvd = lora_mod(x_pvd, lora_row_mask=draft_mask, grad_row_mask=draft_mask)
    with torch.no_grad():
        out_base = base_mod(x_pvd)
    verify_diff = float((out_pvd[~draft_mask] - out_base[~draft_mask]).abs().max().item())
    draft_diff = float((out_pvd[draft_mask] - out_base[draft_mask]).abs().max().item())
    assert verify_diff == 0.0, f"Verifier rows modified by LoRA: {verify_diff}"
    assert draft_diff > 1e-3, f"Draft rows did not receive LoRA delta: {draft_diff}"
    out_pvd.sum().backward()
    assert torch.equal(x_pvd.grad[~draft_mask], torch.zeros_like(x_pvd.grad[~draft_mask]))
    assert base_mod.weight.grad is None and base_mod.scale.grad is None
    assert lora_mod.lora_A.grad is not None and lora_mod.lora_B.grad is not None
    metrics["pvd_verify_diff"] = verify_diff
    metrics["pvd_draft_diff"] = draft_diff

    # 4. Zero-sync slice mask parity with boolean mask (forward + dX + LoRA grads).
    x_sl = x_pvd.detach().clone().requires_grad_(True)
    lora_mod.zero_grad(set_to_none=True)
    out_bool = lora_mod(x_pvd.detach().clone().requires_grad_(True), lora_row_mask=draft_mask, grad_row_mask=draft_mask)
    out_bool.sum().backward()
    gA_bool = lora_mod.lora_A.grad.detach().clone()
    gB_bool = lora_mod.lora_B.grad.detach().clone()

    lora_mod.zero_grad(set_to_none=True)
    out_sl = lora_mod(x_sl, lora_row_mask=slice(3, None), grad_row_mask=slice(3, None))
    out_sl.sum().backward()
    assert torch.allclose(out_sl, out_bool, atol=1e-6), "Slice vs bool LoRA forward mismatch"
    assert torch.equal(x_sl.grad[:, :3], torch.zeros_like(x_sl.grad[:, :3])), "Slice inactive row leaked grad"
    assert torch.allclose(lora_mod.lora_A.grad, gA_bool, atol=1e-5), "Slice vs bool lora_A grad mismatch"
    assert torch.allclose(lora_mod.lora_B.grad, gB_bool, atol=1e-5), "Slice vs bool lora_B grad mismatch"

    # 5. On CUDA, verify fused Triton FP8 and MXFP4 dequant kernels match PyTorch reference bit-for-bit.
    if dev.type == "cuda" and _TRITON_AVAILABLE:
        prev_env = os.environ.get("DSV41_DISABLE_TRITON_DEQUANT")
        try:
            os.environ["DSV41_DISABLE_TRITON_DEQUANT"] = "0"
            fp8_tri = dequant_fp8_e8m0(w_fp8, s_fp8, block_size=32, out_dtype=torch.bfloat16)
            fp4_tri = dequant_mxfp4_e8m0(w_fp4, s_fp4, block_size=32, out_dtype=torch.bfloat16)
            os.environ["DSV41_DISABLE_TRITON_DEQUANT"] = "1"
            fp8_ref = dequant_fp8_e8m0(w_fp8, s_fp8, block_size=32, out_dtype=torch.bfloat16)
            fp4_ref = dequant_mxfp4_e8m0(w_fp4, s_fp4, block_size=32, out_dtype=torch.bfloat16)
        finally:
            if prev_env is None:
                os.environ.pop("DSV41_DISABLE_TRITON_DEQUANT", None)
            else:
                os.environ["DSV41_DISABLE_TRITON_DEQUANT"] = prev_env
        tri_fp8_err = float((fp8_tri.float() - fp8_ref.float()).abs().max().item())
        tri_fp4_err = float((fp4_tri.float() - fp4_ref.float()).abs().max().item())
        assert tri_fp8_err == 0.0, f"Triton FP8 dequant mismatch: {tri_fp8_err}"
        assert tri_fp4_err == 0.0, f"Triton MXFP4 dequant mismatch: {tri_fp4_err}"
        metrics["triton_fp8_dequant_max_err"] = tri_fp8_err
        metrics["triton_mxfp4_dequant_max_err"] = tri_fp4_err

    # 6. Packed 3D MXFP4/FP8 active-expert dequant + FrozenGroupedMXFP4MoEFn gradcheck & exact parity.
    e_local, dim_g, inter_g = 6, 64, 32
    w1_list, w2_list, w3_list = [], [], []
    w13_q_list, w13_s_list, w2_q_list, w2_s_list = [], [], [], []
    for _ in range(e_local):
        w1_f = torch.randn(inter_g, dim_g, device=dev, dtype=torch.float32) * 0.25
        w2_f = torch.randn(dim_g, inter_g, device=dev, dtype=torch.float32) * 0.25
        w3_f = torch.randn(inter_g, dim_g, device=dev, dtype=torch.float32) * 0.25
        q13, s13 = quantize_mxfp4_e8m0(torch.cat((w1_f, w3_f), dim=0), block_size=32)
        q2, s2 = quantize_mxfp4_e8m0(w2_f, block_size=32)
        w13_q_list.append(q13)
        w13_s_list.append(s13)
        w2_q_list.append(q2)
        w2_s_list.append(s2)
        w1_list.append(dequant_mxfp4_e8m0(q13[:inter_g], s13[:inter_g], block_size=32, out_dtype=torch.float64))
        w3_list.append(dequant_mxfp4_e8m0(q13[inter_g:], s13[inter_g:], block_size=32, out_dtype=torch.float64))
        w2_list.append(dequant_mxfp4_e8m0(q2, s2, block_size=32, out_dtype=torch.float64))

    w13_3d = torch.stack(w13_q_list, dim=0).contiguous()
    s13_3d = torch.stack(w13_s_list, dim=0).contiguous()
    w2_3d = torch.stack(w2_q_list, dim=0).contiguous()
    s2_3d = torch.stack(w2_s_list, dim=0).contiguous()

    # Active subset with odd token counts [1, 3, 7, 2] over experts [0, 2, 3, 5] (experts 1, 4 inactive).
    act_e = torch.tensor([0, 2, 3, 5], device=dev, dtype=torch.int32)
    counts_g = [1, 3, 7, 2]
    offs_g = torch.tensor(counts_g, device=dev, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    sorted_e_g = torch.repeat_interleave(act_e.long(), torch.tensor(counts_g, device=dev, dtype=torch.long))
    m_g = sum(counts_g)
    rw_g = torch.rand(m_g, device=dev, dtype=torch.float32) * 1.5
    # Expert 2 (rows 1..4) is strictly verifier-only (False) to prove skipped experts do zero backward compute.
    gmask_g = torch.tensor(
        [True, False, False, False, True, False, True, False, True, True, False, True, False],
        device=dev,
        dtype=torch.bool,
    )

    # Verify 3D dequant matches 2D reference bit-for-bit.
    d13_3d = dequant_mxfp4_experts_3d(w13_3d, s13_3d, act_e, block_size=32, out_dtype=torch.float32)
    for k_i, eid in enumerate(act_e.tolist()):
        ref_k = torch.cat((w1_list[eid], w3_list[eid]), dim=0).float()
        assert float((d13_3d[k_i] - ref_k).abs().max().item()) == 0.0, f"3D MXFP4 dequant mismatch for expert {eid}"

    # Float64 finite-difference gradcheck (full & masked) including swiglu_limit clamping.
    x_g64 = (torch.randn(m_g, dim_g, device=dev, dtype=torch.float64) * 3.0).requires_grad_(True)
    ok_g_full = torch.autograd.gradcheck(
        lambda inp: FrozenGroupedMXFP4MoEFn.apply(
            inp, rw_g, w13_3d, s13_3d, w2_3d, s2_3d, act_e, offs_g, sorted_e_g, None, "fp4", 32, 1.5
        ),
        (x_g64,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    assert ok_g_full, "FrozenGroupedMXFP4MoEFn full gradcheck failed"
    ok_g_mask = torch.autograd.gradcheck(
        lambda inp: FrozenGroupedMXFP4MoEFn.apply(
            inp, rw_g, w13_3d, s13_3d, w2_3d, s2_3d, act_e, offs_g, sorted_e_g, gmask_g, "fp4", 32, 1.5
        )[gmask_g],
        (x_g64,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    assert ok_g_mask, "FrozenGroupedMXFP4MoEFn masked gradcheck failed"

    # FP32 & BF16 exact forward + backward parity against per-expert reference loop.
    x_g32 = (torch.randn(m_g, dim_g, device=dev, dtype=torch.float32) * 3.0).requires_grad_(True)
    x_g32_ref = x_g32.detach().clone().requires_grad_(True)
    y_g32 = FrozenGroupedMXFP4MoEFn.apply(
        x_g32, rw_g, w13_3d, s13_3d, w2_3d, s2_3d, act_e, offs_g, sorted_e_g, gmask_g, "fp4", 32, 1.5
    )
    ref_chunks = []
    pos = 0
    for eid, cnt in zip(act_e.tolist(), counts_g):
        xs = x_g32_ref[pos : pos + cnt]
        ws = rw_g[pos : pos + cnt].unsqueeze(-1)
        g = F.linear(xs, w1_list[eid].float()).clamp(max=1.5)
        u = F.linear(xs, w3_list[eid].float()).clamp(min=-1.5, max=1.5)
        ref_chunks.append(F.linear(ws * F.silu(g) * u, w2_list[eid].float()))
        pos += cnt
    y_g32_ref = torch.cat(ref_chunks, dim=0)
    dy_g32 = torch.randn_like(y_g32)
    y_g32.backward(dy_g32)
    y_g32_ref.backward(dy_g32 * gmask_g.unsqueeze(-1).float())
    g_fwd_err = float((y_g32 - y_g32_ref).abs().max().item())
    g_bwd_err = float((x_g32.grad - x_g32_ref.grad).abs().max().item())
    assert torch.equal(x_g32.grad[~gmask_g], torch.zeros_like(x_g32.grad[~gmask_g])), "Grouped MoE leaked inactive grad"
    assert g_fwd_err < 1e-4 and g_bwd_err < 1e-4, f"Grouped MoE FP32 mismatch: fwd={g_fwd_err} bwd={g_bwd_err}"
    metrics["grouped_moe_fp32_fwd_max_err"] = g_fwd_err
    metrics["grouped_moe_fp32_bwd_max_err"] = g_bwd_err

    return metrics


if __name__ == "__main__":
    res = run_self_tests("cpu")
    print("fp4_fp8_frozen_autograd self-tests PASSED:", res)
