#!/usr/bin/env python3
"""Merge trained Stage 1 (`SoloDSpark`) MTP weights into Flare `v0.7.5` `mtp_merged.safetensors`.

Supports two checkpoint formats (auto-detected or selected via `--merge-mode auto|lora|full`):
  - `lora`: merges `W_0 + (alpha / r) * (B @ A)` in FP32 for LoRA-adapted MTP projections and
    copies trained `mtp.2.markov_head.{embed,head}`, `mtp.2.confidence_head.proj`, and optional
    `GlobalKVTap` weights.
  - `full`: exports full-parameter non-expert MTP checkpoints (`642.64M` active parameters): all
    25 dense MTP linears (`mtp.0.main_proj`, `mtp.{0..2}.attn.{wq_a,wq_b,wkv,wo_a,wo_b}`,
    `mtp.{0..2}.ffn.shared_experts.{w1,w2,w3}`), all trained non-linear non-expert MTP tensors
    (14 RMSNorms, 18 `hc_{attn,ffn}_{fn,base,scale}`, 6 `ffn.gate.{weight,bias}`, 3 `attn_sink`,
    `mtp.2.confidence_head.proj`, `mtp.2.markov_head.{embed,head}`), and optional 7-tensor
    `GlobalKVTap` weights, while strictly preserving frozen `mtp.{0..2}.ffn.gate.bias_vl` and all
    1,152 MXFP4 routed expert weights from the base checkpoint.

Dense MTP linears are quantized by default to native `1x32` row-wise MXFP8 (`float8_e4m3fn` with
`[N, ceil(K/32)]` `float8_e8m0fnu` UE8M0 scales matching `b12x.quantization.mxfp8.quantize_mxfp8_rows_torch`
to 0 ULP) and ingested directly by Flare's `BlockFP8WeightLoader` (`output_dtype: "fp8"`) with zero
extra serving VRAM and zero runtime changes. Legacy `32x32` block-scale export remains available via
`--scale-granularity 32x32`.

Any foldable Flamingo `GlobalKVTap` gate scalar (`*.global_kv_tap.{tap_gate_alpha,res_gate,gate_alpha,alpha}`)
is folded algebraically in FP32 as `o_up_export = o_up * tanh(alpha)` before BF16 conversion and
omitted from `mtp_merged.safetensors`, keeping the exported key set strictly compatible with
Hyperflare `v0.7.5` (`weights.py:497-516`).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Literal, Mapping

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open, save_file

from dsv41_core import (
    GLOBAL_KV_TAP_INDEX_POLICIES,
    GLOBAL_KV_TAP_PLACEMENTS,
    file_sha256,
    parse_global_kv_index_policy,
)
from fp4_fp8_frozen_autograd import (
    FP8_BLOCK_SIZE,
    FP8_E4M3_MAX,
    dequant_fp8_e8m0,
    e8m0_to_float32,
    quantize_fp8_e8m0,
)

MXFP8_GROUP_SIZE = 32

# Exact 25 dense MTP linear modules in 3-layer DeepSeek-V4.1 DSpark.
FULL_MTP_DENSE_LINEARS_3L: tuple[str, ...] = (
    "mtp.0.main_proj",
    "mtp.0.attn.wq_a",
    "mtp.0.attn.wq_b",
    "mtp.0.attn.wkv",
    "mtp.0.attn.wo_a",
    "mtp.0.attn.wo_b",
    "mtp.0.ffn.shared_experts.w1",
    "mtp.0.ffn.shared_experts.w2",
    "mtp.0.ffn.shared_experts.w3",
    "mtp.1.attn.wq_a",
    "mtp.1.attn.wq_b",
    "mtp.1.attn.wkv",
    "mtp.1.attn.wo_a",
    "mtp.1.attn.wo_b",
    "mtp.1.ffn.shared_experts.w1",
    "mtp.1.ffn.shared_experts.w2",
    "mtp.1.ffn.shared_experts.w3",
    "mtp.2.attn.wq_a",
    "mtp.2.attn.wq_b",
    "mtp.2.attn.wkv",
    "mtp.2.attn.wo_a",
    "mtp.2.attn.wo_b",
    "mtp.2.ffn.shared_experts.w1",
    "mtp.2.ffn.shared_experts.w2",
    "mtp.2.ffn.shared_experts.w3",
)

DENSE_LINEAR_SUFFIXES: frozenset[str] = frozenset(
    {
        "main_proj",
        "attn.wq_a",
        "attn.wq_b",
        "attn.wkv",
        "attn.wo_a",
        "attn.wo_b",
        "ffn.shared_experts.w1",
        "ffn.shared_experts.w2",
        "ffn.shared_experts.w3",
    }
)

# Exact 7 GlobalKVTap tensor suffixes accepted by Hyperflare v0.7.5 GlobalKVTapWeights.
REQUIRED_GLOBAL_KV_TAP_SUFFIXES: tuple[str, ...] = (
    "in_norm.weight",
    "q_down.weight",
    "q_norm.weight",
    "q_up.weight",
    "attn_sink",
    "o_down.weight",
    "o_up.weight",
)

# Training-only Flamingo gate scalar suffixes folded into `{prefix}.o_up.weight` during export.
FOLDABLE_TAP_GATE_SUFFIXES: tuple[str, ...] = (
    "tap_gate_alpha",
    "res_gate",
    "gate_alpha",
    "alpha",
)

# Training-only per-head gate vector folded into `{prefix}.o_down.weight` during export.
FOLDABLE_HEAD_GATE_SUFFIXES: tuple[str, ...] = ("head_gate",)

# Candidate checkpoint filenames for full-parameter non-expert MTP exports (checked in order).
FULL_WEIGHTS_CANDIDATES: tuple[str, ...] = (
    "mtp_full_non_expert.safetensors",
    "full_mtp_weights.safetensors",
    "stage1_full.safetensors",
    "mtp_full.safetensors",
    "mtp_non_expert.safetensors",
)
EMA_FULL_WEIGHTS_CANDIDATES: tuple[str, ...] = (
    "ema_full_non_expert.safetensors",
    "ema_mtp_full_non_expert.safetensors",
    "ema_full_mtp_weights.safetensors",
    "ema_mtp_full.safetensors",
)
EMA_LORA_CANDIDATES: tuple[str, ...] = (
    "ema_adapter_model.safetensors",
    "adapter_model_ema.safetensors",
)
EMA_HEADS_CANDIDATES: tuple[str, ...] = (
    "ema_stage1_heads.safetensors",
    "stage1_heads_ema.safetensors",
)


def _normalize_mtp_key(raw_key: str) -> str:
    """Normalize HF/PEFT/wrapper key names to canonical Flare `mtp.*` names."""
    key = raw_key
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    if key.startswith("model."):
        key = key[len("model.") :]
    key = key.replace(".base.", ".")
    key = key.replace("self_attn", "attn").replace("mlp", "ffn")
    key = key.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
    return key


def _is_dense_mtp_linear_module(mod: str, base_tensors: Mapping[str, torch.Tensor]) -> bool:
    """Return True if `mod` identifies one of the dense (non-expert) MTP linear projections."""
    if not mod.startswith("mtp.") or ".experts." in mod or ".global_kv_tap." in mod:
        return False
    w_key = f"{mod}.weight"
    if w_key not in base_tensors or base_tensors[w_key].ndim != 2:
        return False
    if f"{mod}.scale" in base_tensors:
        return True
    parts = mod.split(".", 2)
    return len(parts) == 3 and parts[2] in DENSE_LINEAR_SUFFIXES


def _is_frozen_bias_vl_key(key: str) -> bool:
    return key.endswith(".ffn.gate.bias_vl")


def quantize_mxfp8_1x32(
    weight: torch.Tensor,
    *,
    group_size: int = MXFP8_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `[N, K]` weights to `1x32` row-wise MXFP8 (`float8_e4m3fn` + `float8_e8m0fnu`).

    Matches `b12x.quantization.mxfp8.quantize_mxfp8_rows_torch` to 0 ULP across both values and
    UE8M0 scales: for each 32-element row block, computes `ceil(log2(amax / 448.0))` clamped to
    `[-127, 127]` (with all-zero blocks assigned exponent `0` / UE8M0 byte `127`, scale `1.0`),
    stores UE8M0 bytes as `torch.float8_e8m0fnu` of shape `[N, ceil(K / 32)]`, divides by the
    exact UE8M0 power-of-two scale in FP32, clamps to `[-448.0, 448.0]`, and casts to
    `torch.float8_e4m3fn`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if group_size != MXFP8_GROUP_SIZE:
        raise ValueError(f"Native MXFP8 1x32 requires group_size=32, got {group_size}")

    n, k = int(weight.shape[0]), int(weight.shape[1])
    dev_type = weight.device.type if weight.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        w = weight.detach().to(torch.float32)
        pad_k = (-k) % group_size
        w_pad = F.pad(w, (0, pad_k), value=0.0) if pad_k else w
        chunks = w_pad.shape[1] // group_size
        blocked = w_pad.reshape(n, chunks, group_size)
        max_abs = blocked.abs().amax(dim=-1)

        safe = torch.where(
            max_abs > 0,
            max_abs / FP8_E4M3_MAX,
            torch.ones_like(max_abs, dtype=torch.float32),
        )
        exponent = torch.ceil(torch.log2(safe)).clamp(-127.0, 127.0)
        scale_u8 = (exponent + 127.0).to(torch.uint8).contiguous()
        if hasattr(torch, "float8_e8m0fnu"):
            scale_e8m0 = scale_u8.view(torch.float8_e8m0fnu)
            scale_f32 = scale_e8m0.to(torch.float32)
        else:
            scale_e8m0 = scale_u8
            scale_f32 = e8m0_to_float32(scale_u8)

        quant = (blocked / scale_f32.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        q_fp8 = quant.to(torch.float8_e4m3fn).reshape(n, chunks * group_size)[:, :k].contiguous()
    return q_fp8, scale_e8m0.contiguous()


def dequant_mxfp8_1x32(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    group_size: int = MXFP8_GROUP_SIZE,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize 2D `[N, K]` FP8 weights with `[N, ceil(K / 32)]` `1x32` UE8M0 scales."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D FP8 weight tensor, got shape {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    expected_chunks = (k + group_size - 1) // group_size
    if tuple(scale.shape) != (n, expected_chunks):
        raise ValueError(
            f"Expected 1x32 scale shape {(n, expected_chunks)} for weight {(n, k)}, got {tuple(scale.shape)}"
        )
    if hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu:
        scale_f32 = scale.to(torch.float32)
    elif scale.dtype == torch.uint8:
        scale_f32 = (
            scale.view(torch.float8_e8m0fnu).to(torch.float32)
            if hasattr(torch, "float8_e8m0fnu")
            else e8m0_to_float32(scale)
        )
    else:
        scale_f32 = scale.float()

    w_f32 = weight.float()
    if k % group_size == 0:
        return (w_f32.reshape(n, expected_chunks, group_size) * scale_f32.unsqueeze(-1)).reshape(n, k).to(out_dtype)
    expanded = scale_f32.repeat_interleave(group_size, dim=1)[:, :k]
    return (w_f32 * expanded).to(out_dtype)


def dequant_fp8_any_scale(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize 2D FP8 `[N, K]` weight with either `1x32` or `block_size x block_size` UE8M0 scales."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    shape_1x32 = (n, (k + MXFP8_GROUP_SIZE - 1) // MXFP8_GROUP_SIZE)
    shape_2d = ((n + block_size - 1) // block_size, (k + block_size - 1) // block_size)
    if tuple(scale.shape) == shape_1x32:
        return dequant_mxfp8_1x32(weight, scale, group_size=MXFP8_GROUP_SIZE, out_dtype=out_dtype)
    if tuple(scale.shape) == shape_2d:
        return dequant_fp8_e8m0(weight, scale, block_size=block_size, out_dtype=out_dtype)
    raise ValueError(
        f"Unsupported FP8 scale shape {tuple(scale.shape)} for weight {(n, k)}; "
        f"expected 1x32 {shape_1x32} or {block_size}x{block_size} {shape_2d}"
    )


def _extract_lora_pairs(adapter_state: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Group `base_model.model.<module>.lora_{A,B}.weight` into `{module: (A, B)}`."""
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in adapter_state.items():
        clean = _normalize_mtp_key(k)
        if clean.endswith(".lora_A.weight"):
            mod = clean[: -len(".lora_A.weight")]
            grouped.setdefault(mod, {})["A"] = v.float()
        elif clean.endswith(".lora_B.weight"):
            mod = clean[: -len(".lora_B.weight")]
            grouped.setdefault(mod, {})["B"] = v.float()
        else:
            raise ValueError(f"Unexpected adapter key in Stage 1 checkpoint: {k!r}")
    pairs = {}
    for mod, slot in grouped.items():
        if "A" not in slot or "B" not in slot:
            raise ValueError(f"Incomplete LoRA pair for {mod!r}: keys={list(slot)}")
        pairs[mod] = (slot["A"], slot["B"])
    return pairs


def _load_base_mtp_tensors(base_dir: Path) -> dict[str, torch.Tensor]:
    """Read all `mtp.*` tensors directly from raw HF safetensors shards (zero duplication)."""
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[Path, list[str]] = {}
        for k, fname in wm.items():
            norm = _normalize_mtp_key(k)
            if norm.startswith("mtp."):
                shard_to_keys.setdefault(base_dir / fname, []).append(k)
        out: dict[str, torch.Tensor] = {}
        for spath, keys in shard_to_keys.items():
            with safe_open(str(spath), framework="pt", device="cpu") as f:
                for raw_k in keys:
                    out[_normalize_mtp_key(raw_k)] = f.get_tensor(raw_k)
        return out

    out = {}
    for spath in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            for raw_k in f.keys():
                norm = _normalize_mtp_key(raw_k)
                if not norm.startswith("mtp."):
                    continue
                out[norm] = f.get_tensor(raw_k)
    return out


def _load_mtp_merged_tensors(path_or_dir: Path) -> dict[str, torch.Tensor]:
    """Read all `mtp.*` tensors from an existing `mtp_merged.safetensors` file or directory."""
    st_path = path_or_dir if path_or_dir.is_file() else (path_or_dir / "mtp_merged.safetensors")
    if not st_path.is_file():
        raise FileNotFoundError(f"Could not find mtp_merged.safetensors at {path_or_dir}")
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for raw_k in f.keys():
            norm = _normalize_mtp_key(raw_k)
            if not norm.startswith("mtp."):
                continue
            out[norm] = f.get_tensor(raw_k)
    return out


def load_base_mtp_tensors(
    base_model_dir: str | Path | None = None,
    base_mtp_merged: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Load base `mtp.*` tensors from raw HF checkpoint and/or an existing `mtp_merged.safetensors`."""
    if base_model_dir is None and base_mtp_merged is None:
        raise ValueError("Must provide at least one of --base-model-dir or --base-mtp-merged.")
    out: dict[str, torch.Tensor] = {}
    if base_model_dir is not None:
        out.update(_load_base_mtp_tensors(Path(base_model_dir)))
    if base_mtp_merged is not None:
        out.update(_load_mtp_merged_tensors(Path(base_mtp_merged)))
    if not out:
        raise RuntimeError(
            f"Loaded 0 base mtp.* tensors (base_model_dir={base_model_dir}, base_mtp_merged={base_mtp_merged})"
        )
    return out


def _resolve_tap_only_heads_path(stage1_dir: Path, *, use_ema: bool = False) -> Path | None:
    if stage1_dir.is_file() and stage1_dir.suffix == ".safetensors":
        return stage1_dir
    if use_ema:
        for name in EMA_HEADS_CANDIDATES:
            cand = stage1_dir / name
            if cand.is_file():
                return cand
        return None
    cand = stage1_dir / "stage1_heads.safetensors"
    return cand if cand.is_file() else None


def _safetensors_has_dense_mtp_linears(path: Path) -> bool:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for raw_k in f.keys():
            nk = _normalize_mtp_key(raw_k)
            if nk.endswith(".weight") and ".global_kv_tap." not in nk and ".experts." not in nk:
                mod = nk[: -len(".weight")]
                parts = mod.split(".", 2)
                if len(parts) == 3 and parts[0] == "mtp" and parts[2] in DENSE_LINEAR_SUFFIXES:
                    return True
    return False


def _resolve_full_weights_path(
    stage1_dir: Path,
    *,
    full_weights_file: str | Path | None = None,
    use_ema: bool = False,
) -> Path | None:
    if full_weights_file is not None:
        p = Path(full_weights_file)
        if not p.is_file():
            raise FileNotFoundError(f"Specified --full-weights-file does not exist: {p}")
        return p
    if stage1_dir.is_file() and stage1_dir.suffix == ".safetensors":
        return stage1_dir
    search_order = EMA_FULL_WEIGHTS_CANDIDATES if use_ema else FULL_WEIGHTS_CANDIDATES
    for name in search_order:
        cand = stage1_dir / name
        if cand.is_file():
            return cand
    return None


def _resolve_lora_weights_path(stage1_dir: Path, *, use_ema: bool = False) -> Path | None:
    if use_ema:
        for name in EMA_LORA_CANDIDATES:
            cand = stage1_dir / name
            if cand.is_file():
                return cand
        return None
    cand = stage1_dir / "adapter_model.safetensors"
    return cand if cand.is_file() else None


def _canonicalize_head_key(raw_key: str) -> str:
    nk = _normalize_mtp_key(raw_key)
    if nk.endswith(".tap_gate_alpha") and ".global_kv_tap." not in nk:
        layer_prefix = nk[: -len(".tap_gate_alpha")]
        return f"{layer_prefix}.global_kv_tap.tap_gate_alpha"
    return nk


def _state_has_embedded_heads(state: Mapping[str, torch.Tensor]) -> bool:
    for k in state:
        if ".confidence_head." in k or ".markov_head." in k or ".global_kv_tap." in k or k.endswith(".tap_gate_alpha"):
            return True
    return False


def _resolve_heads_source(
    heads_dir: Path,
    *,
    mode: Literal["lora", "full"],
    use_ema: bool,
    weights_path: Path | None,
    full_state: Mapping[str, torch.Tensor] | None = None,
) -> tuple[Path | None, str | None]:
    """Resolve auxiliary Stage 1 heads/tap safetensors path without ever silently mixing raw heads into EMA merges."""
    weights_resolved = weights_path.resolve() if weights_path is not None else None
    raw_heads = heads_dir / "stage1_heads.safetensors"
    raw_heads_distinct = raw_heads.is_file() and (
        weights_resolved is None or raw_heads.resolve() != weights_resolved
    )

    if use_ema:
        for name in EMA_HEADS_CANDIDATES:
            cand = heads_dir / name
            if cand.is_file() and (weights_resolved is None or cand.resolve() != weights_resolved):
                return cand, cand.name

        if mode == "lora":
            if raw_heads_distinct:
                raise FileNotFoundError(
                    f"--use-ema was requested in lora mode under {heads_dir}, found non-EMA "
                    f"{raw_heads.name!r}, but none of {EMA_HEADS_CANDIDATES} exist; "
                    f"refusing to silently fall back to non-EMA heads."
                )
            return None, None

        # Full mode with --use-ema and no separate ema_stage1_heads.safetensors:
        # allow embedded EMA heads inside ema_full_non_expert.safetensors only when every non-frozen
        # key present in raw stage1_heads.safetensors is already covered by full_state.
        embedded_keys = {_canonicalize_head_key(k) for k in (full_state or ())}
        if raw_heads_distinct:
            with safe_open(str(raw_heads), framework="pt", device="cpu") as handle:
                raw_keys = [_canonicalize_head_key(k) for k in handle.keys()]
            missing = sorted(
                k for k in raw_keys if k not in embedded_keys and not _is_frozen_bias_vl_key(k)
            )
            if missing:
                src_label = weights_path.name if weights_path is not None else "full weights"
                raise FileNotFoundError(
                    f"--use-ema was requested in full mode under {heads_dir}: {src_label!r} is missing "
                    f"head/tap keys {missing[:5]} present in non-EMA {raw_heads.name!r}, and none of "
                    f"{EMA_HEADS_CANDIDATES} exist; refusing to fall back to non-EMA heads."
                )
            return None, (f"{weights_path.name} (embedded)" if weights_path is not None else "embedded")

        if full_state is not None and _state_has_embedded_heads(full_state):
            return None, (f"{weights_path.name} (embedded)" if weights_path is not None else "embedded")
        return None, None

    if raw_heads_distinct:
        return raw_heads, raw_heads.name
    if mode == "full" and full_state is not None and _state_has_embedded_heads(full_state):
        return None, (f"{weights_path.name} (embedded)" if weights_path is not None else "embedded")
    return None, None


def _detect_merge_mode(
    stage1_dir: Path,
    requested_mode: Literal["auto", "lora", "full", "tap_only"],
    *,
    full_weights_file: str | Path | None = None,
    use_ema: bool = False,
) -> Literal["lora", "full", "tap_only"]:
    if requested_mode in ("lora", "full", "tap_only"):
        return requested_mode
    if full_weights_file is not None:
        return "full"
    if stage1_dir.is_file() and stage1_dir.suffix == ".safetensors":
        return "full" if _safetensors_has_dense_mtp_linears(stage1_dir) else "tap_only"
    full_path = _resolve_full_weights_path(stage1_dir, use_ema=use_ema)
    lora_path = _resolve_lora_weights_path(stage1_dir, use_ema=use_ema)
    tap_only_path = _resolve_tap_only_heads_path(stage1_dir, use_ema=use_ema)
    state_path = stage1_dir / "train_state.json"
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            cfg_mode = st.get("train_mode") or (st.get("config") or {}).get("train_mode")
            if cfg_mode == "tap_only" and tap_only_path is not None:
                return "tap_only"
            if cfg_mode in ("full", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn") and full_path is not None:
                return "full"
            if cfg_mode == "lora" and lora_path is not None:
                return "lora"
        except Exception:
            pass
    if full_path is not None:
        return "full"
    if lora_path is not None:
        return "lora"
    if tap_only_path is not None:
        return "tap_only"
    if use_ema:
        raise FileNotFoundError(
            f"--use-ema was requested, but no EMA Stage 1 weights were found under {stage1_dir} "
            f"(expected full: {EMA_FULL_WEIGHTS_CANDIDATES}, lora: {EMA_LORA_CANDIDATES}, "
            f"or tap_only: {EMA_HEADS_CANDIDATES}); refusing to silently fall back to non-EMA weights."
        )
    raise FileNotFoundError(
        f"Cannot auto-detect Stage 1 checkpoint mode under {stage1_dir}: neither full-parameter "
        f"weights ({FULL_WEIGHTS_CANDIDATES}), LoRA adapter_model.safetensors, nor stage1_heads.safetensors found."
    )


def _check_tensor_finite(name: str, tensor: torch.Tensor) -> None:
    if hasattr(torch, "float8_e8m0fnu") and tensor.dtype == torch.float8_e8m0fnu:
        if bool((tensor.view(torch.uint8) == 255).any()):
            raise ValueError(f"UE8M0 NaN byte (255) detected in scale tensor {name!r}")
        return
    if hasattr(torch, "float4_e2m1fn_x2") and tensor.dtype == torch.float4_e2m1fn_x2:
        return
    if tensor.is_floating_point():
        if not bool(torch.isfinite(tensor.float()).all()):
            raise ValueError(f"Non-finite (NaN/Inf) values detected in tensor {name!r}")


def _apply_global_kv_tap_with_gate_folding(
    tap_raw: Mapping[str, torch.Tensor],
    merged: dict[str, torch.Tensor],
    *,
    hd_dt: torch.dtype,
    tap_placement: str | None = None,
    global_kv_index_policy: str | None = None,
) -> tuple[dict[str, object] | None, float | None, float | None]:
    """Validate, fold `head_gate` into `o_down.weight` and Flamingo `tanh(alpha)` into `o_up.weight`, and insert exact 7 keys."""
    if not tap_raw:
        return None, None, None

    by_prefix: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in tap_raw.items():
        if ".global_kv_tap." not in k:
            raise ValueError(f"Expected .global_kv_tap. key, got {k!r}")
        prefix_head, suffix = k.split(".global_kv_tap.", 1)
        prefix = f"{prefix_head}.global_kv_tap"
        _check_tensor_finite(k, v)
        by_prefix.setdefault(prefix, {})[suffix] = v

    if len(by_prefix) != 1:
        raise ValueError(f"Expected a single GlobalKVTap prefix, found {sorted(by_prefix)}")

    prefix, entries = next(iter(by_prefix.items()))
    required_set = set(REQUIRED_GLOBAL_KV_TAP_SUFFIXES)
    foldable_set = set(FOLDABLE_TAP_GATE_SUFFIXES) | set(FOLDABLE_HEAD_GATE_SUFFIXES)

    unknown = sorted(set(entries) - required_set - foldable_set)
    if unknown:
        raise ValueError(
            f"Unrecognized GlobalKVTap keys under {prefix!r}: {unknown}; "
            f"allowed tensor suffixes={sorted(required_set)}, foldable gate suffixes={sorted(foldable_set)}"
        )

    missing = [s for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if s not in entries]
    if missing:
        raise KeyError(f"Incomplete GlobalKVTap tensor set under {prefix!r}; missing: {missing}")

    gate_suffixes_present = [s for s in FOLDABLE_TAP_GATE_SUFFIXES if s in entries]
    if len(gate_suffixes_present) > 1:
        raise ValueError(
            f"Conflicting foldable GlobalKVTap gate scalars under {prefix!r}: {gate_suffixes_present}"
        )

    q_down = entries["q_down.weight"]
    q_up = entries["q_up.weight"]
    o_down_raw = entries["o_down.weight"]
    sink = entries["attn_sink"]
    if sink.ndim != 1 or int(sink.shape[0]) <= 0:
        raise ValueError(f"{prefix}.attn_sink must be 1D [num_heads], got shape {tuple(sink.shape)}")
    num_heads = int(sink.shape[0])
    if q_up.ndim != 2 or int(q_up.shape[0]) % num_heads != 0:
        raise ValueError(
            f"{prefix}.q_up.weight shape {tuple(q_up.shape)} incompatible with num_heads={num_heads}"
        )
    head_dim = int(q_up.shape[0] // num_heads)

    o_down_f32 = o_down_raw.float()
    if o_down_f32.ndim != 2 or int(o_down_f32.shape[1]) != num_heads * head_dim:
        raise ValueError(
            f"{prefix}.o_down.weight shape {tuple(o_down_f32.shape)} incompatible with num_heads*head_dim={num_heads * head_dim}"
        )

    head_gate_folded: list[float] | None = None
    if "head_gate" in entries:
        hg = entries["head_gate"].float()
        if hg.ndim != 1 or int(hg.shape[0]) != num_heads:
            raise ValueError(
                f"{prefix}.head_gate must be 1D ({num_heads},), got shape {tuple(hg.shape)}"
            )
        o_rank = int(o_down_f32.shape[0])
        o_down_f32 = (o_down_f32.view(o_rank, num_heads, head_dim) * hg.view(1, num_heads, 1)).reshape_as(
            o_down_f32
        )
        _check_tensor_finite(f"{prefix}.o_down.weight", o_down_f32)
        head_gate_folded = [float(x) for x in hg.tolist()]

    alpha_folded: float | None = None
    tanh_folded: float | None = None
    gate_source_key: str | None = None

    o_up_f32 = entries["o_up.weight"].float()
    if gate_suffixes_present:
        gate_suffix = gate_suffixes_present[0]
        gate_source_key = f"{prefix}.{gate_suffix}"
        gate_tensor = entries[gate_suffix].float()
        if gate_tensor.numel() != 1:
            raise ValueError(
                f"Foldable GlobalKVTap gate {gate_source_key!r} must be scalar (numel=1), "
                f"got shape {tuple(gate_tensor.shape)}"
            )
        gate_scalar = gate_tensor.reshape(())
        gate_tanh = torch.tanh(gate_scalar)
        alpha_folded = float(gate_scalar.item())
        tanh_folded = float(gate_tanh.item())
        o_up_f32 = o_up_f32 * gate_tanh
        _check_tensor_finite(f"{prefix}.o_up.weight", o_up_f32)

    exported_tap_keys: list[str] = []
    for suffix in REQUIRED_GLOBAL_KV_TAP_SUFFIXES:
        full_key = f"{prefix}.{suffix}"
        if suffix == "attn_sink":
            merged[full_key] = entries[suffix].to(dtype=torch.float32).contiguous()
        elif suffix == "o_down.weight":
            merged[full_key] = o_down_f32.to(dtype=hd_dt).contiguous()
        elif suffix == "o_up.weight":
            merged[full_key] = o_up_f32.to(dtype=hd_dt).contiguous()
        else:
            merged[full_key] = entries[suffix].to(dtype=hd_dt).contiguous()
        exported_tap_keys.append(full_key)

    eff_placement = tap_placement
    if eff_placement is None:
        if prefix == "mtp.1.global_kv_tap":
            eff_placement = "pre_mtp1_ffn"
        else:
            eff_placement = "post_mtp2"
    if eff_placement not in GLOBAL_KV_TAP_PLACEMENTS:
        raise ValueError(
            f"Unsupported GlobalKVTap placement={eff_placement!r}; expected one of {GLOBAL_KV_TAP_PLACEMENTS}"
        )
    if eff_placement == "pre_mtp1_ffn" and prefix != "mtp.1.global_kv_tap":
        raise ValueError(
            f"placement='pre_mtp1_ffn' requires prefix 'mtp.1.global_kv_tap', got {prefix!r}"
        )
    if eff_placement in ("post_mtp2", "pre_mtp2_ffn") and prefix == "mtp.1.global_kv_tap":
        raise ValueError(
            f"placement={eff_placement!r} is incompatible with prefix {prefix!r}"
        )

    eff_index_policy = global_kv_index_policy or "L36_step0"
    if eff_index_policy not in GLOBAL_KV_TAP_INDEX_POLICIES:
        raise ValueError(
            f"Unsupported global_kv_index_policy={eff_index_policy!r}; expected one of {GLOBAL_KV_TAP_INDEX_POLICIES}"
        )
    _, eff_widen_width = parse_global_kv_index_policy(eff_index_policy)

    meta: dict[str, object] = {
        "enabled": True,
        "prefix": prefix,
        "placement": eff_placement,
        "index_policy": eff_index_policy,
        "index_widen_width": int(eff_widen_width),
        "num_heads": num_heads,
        "head_dim": head_dim,
        "q_rank": int(q_down.shape[0]),
        "o_rank": int(o_down_f32.shape[0]),
        "dim": int(q_down.shape[1]),
        "tensors": sorted(exported_tap_keys),
    }
    if head_gate_folded is not None:
        meta["head_gate_folded"] = head_gate_folded
        meta["head_gate_abs_mean"] = float(sum(abs(x) for x in head_gate_folded) / max(len(head_gate_folded), 1))
    if alpha_folded is not None and tanh_folded is not None:
        meta["tap_gate_alpha_folded"] = alpha_folded
        meta["tap_gate_tanh"] = tanh_folded
        meta["tap_gate_source_key"] = gate_source_key
    return meta, alpha_folded, tanh_folded


def _compute_linear_quant_metrics(
    w0: torch.Tensor,
    w_ref: torch.Tensor,
    w_check: torch.Tensor,
    gen: torch.Generator,
) -> tuple[dict[str, float], float, float]:
    """Compute weight/forward/delta QAT parity metrics and return `(report, err_sq, dw_sq)`."""
    diff = w_check - w_ref
    err_sq = float((diff * diff).sum().item())
    w_ref_norm = float(w_ref.norm().clamp_min(1e-12).item())
    rel_w = float((err_sq**0.5) / w_ref_norm)

    dw_ref = w_ref - w0
    dw_q = w_check - w0
    dw_ref_sq = float((dw_ref * dw_ref).sum().item())
    dw_ref_norm = dw_ref_sq**0.5
    dw_q_norm = float(dw_q.norm().item())
    w0_norm = float(w0.norm().clamp_min(1e-12).item())

    if dw_ref_norm > 1e-12:
        delta_l2_rel_err = float((err_sq**0.5) / dw_ref_norm)
        if dw_q_norm > 1e-12:
            delta_cosine = float((dw_q * dw_ref).sum().item() / (dw_q_norm * dw_ref_norm))
        else:
            delta_cosine = 0.0
    else:
        delta_l2_rel_err = 0.0
        delta_cosine = 1.0 if dw_q_norm <= 1e-12 else 0.0

    frac_moved = float((w_check != w0).float().mean().item())
    dw_rel_norm = float(dw_ref_norm / w0_norm)

    x_probe = torch.randn(8, w0.shape[1], generator=gen, dtype=torch.float32)
    y_ref = F.linear(x_probe, w_ref)
    y_mrg = F.linear(x_probe, w_check)
    rel_y = float(((y_mrg - y_ref).norm() / y_ref.norm().clamp_min(1e-12)).item())
    max_abs_y = float((y_mrg - y_ref).abs().max().item())

    report = {
        "rel_weight_err": rel_w,
        "rel_fwd_err": rel_y,
        "max_abs_fwd_err": max_abs_y,
        "delta_l2_rel_err": delta_l2_rel_err,
        "delta_cosine": delta_cosine,
        "frac_moved": frac_moved,
        "dw_rel_norm": dw_rel_norm,
    }
    return report, err_sq, dw_ref_sq


def validate_flare_export_tensors(
    merged: Mapping[str, torch.Tensor],
    base_tensors: Mapping[str, torch.Tensor],
    *,
    merged_modules: list[str],
    output_dtype: Literal["fp8", "bf16"],
    scale_granularity: Literal["1x32", "32x32"],
    block_size: int = FP8_BLOCK_SIZE,
) -> None:
    """Enforce Hyperflare `v0.7.5` `DeepSeekWeightLoader` and `BlockFP8WeightLoader` invariants."""
    base_keys = set(base_tensors.keys())
    merged_mod_set = set(merged_modules)
    tap_prefixes: set[str] = set()
    tap_keys_by_prefix: dict[str, set[str]] = {}

    for k, v in merged.items():
        if not k.startswith("mtp."):
            raise ValueError(f"Non-MTP key cannot be exported in mtp_merged.safetensors: {k!r}")
        _check_tensor_finite(k, v)
        if ".lora_A." in k or ".lora_B." in k:
            raise ValueError(f"Unmerged LoRA tensor leaked into export: {k!r}")
        if ".global_kv_tap." in k:
            prefix_head, suffix = k.split(".global_kv_tap.", 1)
            if suffix not in REQUIRED_GLOBAL_KV_TAP_SUFFIXES:
                raise ValueError(
                    f"Unexpected GlobalKVTap tensor {k!r}; Flare v0.7.5 allows only "
                    f"{REQUIRED_GLOBAL_KV_TAP_SUFFIXES}"
                )
            prefix = f"{prefix_head}.global_kv_tap"
            tap_prefixes.add(prefix)
            tap_keys_by_prefix.setdefault(prefix, set()).add(suffix)
            continue

        if k not in base_keys:
            # Allow synthesized `.scale` only when the base weight is non-FP8 (e.g. synthetic BF16 test fixture).
            mod_name = k[: -len(".scale")] if k.endswith(".scale") else ""
            base_w_key = f"{mod_name}.weight"
            is_synth_scale = (
                output_dtype == "fp8"
                and k.endswith(".scale")
                and mod_name in merged_mod_set
                and base_w_key in base_keys
                and base_tensors[base_w_key].dtype != torch.float8_e4m3fn
            )
            if not is_synth_scale:
                raise ValueError(
                    f"Export contains unrecognized MTP key not present in base checkpoint: {k!r}"
                )

    if len(tap_prefixes) > 1:
        raise ValueError(
            f"Export must contain at most one GlobalKVTap prefix, found multiple: {sorted(tap_prefixes)}"
        )

    for prefix in sorted(tap_prefixes):
        missing = sorted(set(REQUIRED_GLOBAL_KV_TAP_SUFFIXES) - tap_keys_by_prefix[prefix])
        if missing:
            raise ValueError(f"Incomplete GlobalKVTap export under {prefix!r}; missing {missing}")
        sink_t = merged[f"{prefix}.attn_sink"]
        if sink_t.dtype != torch.float32:
            raise ValueError(f"{prefix}.attn_sink must be FP32, got {sink_t.dtype}")
        in_norm = merged[f"{prefix}.in_norm.weight"]
        q_down = merged[f"{prefix}.q_down.weight"]
        q_norm = merged[f"{prefix}.q_norm.weight"]
        q_up = merged[f"{prefix}.q_up.weight"]
        o_down = merged[f"{prefix}.o_down.weight"]
        o_up = merged[f"{prefix}.o_up.weight"]
        if in_norm.ndim != 1 or q_down.ndim != 2 or q_norm.ndim != 1 or q_up.ndim != 2 or o_down.ndim != 2 or o_up.ndim != 2:
            raise ValueError(f"Invalid GlobalKVTap tensor ranks under {prefix!r}")
        dim = int(in_norm.shape[0])
        q_rank = int(q_down.shape[0])
        o_rank = int(o_down.shape[0])
        h_dim_total = int(q_up.shape[0])
        if (
            int(q_down.shape[1]) != dim
            or int(q_norm.shape[0]) != q_rank
            or int(q_up.shape[1]) != q_rank
            or int(o_down.shape[1]) != h_dim_total
            or tuple(o_up.shape) != (dim, o_rank)
            or sink_t.ndim != 1
            or h_dim_total % int(sink_t.shape[0]) != 0
        ):
            raise ValueError(
                f"Inconsistent GlobalKVTap tensor shapes under {prefix!r}: "
                f"in_norm={tuple(in_norm.shape)}, q_down={tuple(q_down.shape)}, q_norm={tuple(q_norm.shape)}, "
                f"q_up={tuple(q_up.shape)}, sink={tuple(sink_t.shape)}, o_down={tuple(o_down.shape)}, o_up={tuple(o_up.shape)}"
            )

    # Verify frozen bias_vl tensors remain bit-identical to base_tensors.
    for k, base_v in base_tensors.items():
        if _is_frozen_bias_vl_key(k) and k in merged:
            if not torch.equal(merged[k], base_v):
                raise ValueError(f"Frozen vision bias tensor {k!r} was modified during export")

    # Verify every merged dense linear matches Flare BlockFP8WeightLoader contracts.
    for mod in merged_modules:
        w_key = f"{mod}.weight"
        s_key = f"{mod}.scale"
        if w_key not in merged:
            raise ValueError(f"Merged module {mod!r} missing weight tensor {w_key!r}")
        w = merged[w_key]
        if w.ndim != 2:
            raise ValueError(f"Merged linear {w_key!r} must be 2D, got shape {tuple(w.shape)}")
        n, k_dim = int(w.shape[0]), int(w.shape[1])
        if output_dtype == "fp8":
            if w.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{w_key!r}: expected torch.float8_e4m3fn, got {w.dtype}")
            if s_key not in merged:
                raise ValueError(f"FP8 merged module {mod!r} missing scale tensor {s_key!r}")
            s = merged[s_key]
            if hasattr(torch, "float8_e8m0fnu") and s.dtype != torch.float8_e8m0fnu:
                raise ValueError(f"{s_key!r}: expected torch.float8_e8m0fnu (UE8M0), got {s.dtype}")
            expected_shape = (
                (n, (k_dim + MXFP8_GROUP_SIZE - 1) // MXFP8_GROUP_SIZE)
                if scale_granularity == "1x32"
                else ((n + block_size - 1) // block_size, (k_dim + block_size - 1) // block_size)
            )
            if tuple(s.shape) != expected_shape:
                raise ValueError(
                    f"{s_key!r}: expected {scale_granularity} scale shape {expected_shape} "
                    f"for weight {(n, k_dim)}, got {tuple(s.shape)}"
                )
        else:
            if w.dtype != torch.bfloat16:
                raise ValueError(f"{w_key!r}: expected torch.bfloat16, got {w.dtype}")
            if s_key in merged:
                raise ValueError(f"BF16 merged module {mod!r} must not retain stale scale tensor {s_key!r}")


def _read_train_state_runtime_hints(stage1_dir: Path) -> dict[str, object]:
    """Read optional `block_len`, `passes`, `carry_enabled` hints from `train_state.json`."""
    state_path = stage1_dir / "train_state.json"
    if not state_path.is_file():
        return {}
    try:
        st = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cfg = st.get("config") if isinstance(st.get("config"), Mapping) else {}
    hints: dict[str, object] = {}
    if isinstance(cfg.get("block_len"), int):
        hints["block_len"] = int(cfg["block_len"])
    if isinstance(cfg.get("passes"), int):
        hints["passes"] = int(cfg["passes"])
    if isinstance(cfg.get("carry_enabled"), bool):
        hints["carry_enabled"] = bool(cfg["carry_enabled"])
    if isinstance(st.get("step"), int):
        hints["source_step"] = int(st["step"])
    tap_placement = st.get("tap_placement") or cfg.get("tap_placement")
    if isinstance(tap_placement, str) and tap_placement in GLOBAL_KV_TAP_PLACEMENTS:
        hints["tap_placement"] = tap_placement
    idx_policy = st.get("global_kv_index_policy") or cfg.get("global_kv_index_policy")
    if isinstance(idx_policy, str) and idx_policy in GLOBAL_KV_TAP_INDEX_POLICIES:
        hints["global_kv_index_policy"] = idx_policy
    return hints


def merge_stage1_mtp(
    base_tensors: dict[str, torch.Tensor],
    adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    output_dtype: Literal["fp8", "bf16"] = "fp8",
    heads_dtype: Literal["bf16", "fp32"] = "bf16",
    block_size: int = FP8_BLOCK_SIZE,
    merge_mode: Literal["auto", "lora", "full", "tap_only"] = "auto",
    scale_granularity: Literal["1x32", "32x32"] = "1x32",
    full_weights_file: str | Path | None = None,
    use_ema: bool = False,
    include_experts: bool = True,
    block_len: int | None = None,
    passes: int | None = None,
    carry_enabled: bool | None = None,
    tap_placement: str | None = None,
    global_kv_index_policy: str | None = None,
) -> dict:
    """Merge Stage 1 LoRA or full-parameter non-expert MTP weights into `mtp_merged.safetensors`."""
    if output_dtype not in ("fp8", "bf16"):
        raise ValueError(f"Unsupported output_dtype={output_dtype!r}")
    if heads_dtype not in ("bf16", "fp32"):
        raise ValueError(f"Unsupported heads_dtype={heads_dtype!r}")
    if scale_granularity not in ("1x32", "32x32"):
        raise ValueError(f"Unsupported scale_granularity={scale_granularity!r}")
    if output_dtype == "bf16":
        warnings.warn(
            "output_dtype='bf16' is NOT executed as BF16 GEMMs by Hyperflare v0.7.5; "
            "DeepSeekWeightLoader re-quantizes BF16 overrides on load via quantize_mxfp8_rows_torch. "
            "Use output_dtype='fp8' with scale_granularity='1x32' for production serving parity.",
            UserWarning,
            stacklevel=2,
        )

    ad_dir = Path(adapter_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_mode = _detect_merge_mode(
        ad_dir, merge_mode, full_weights_file=full_weights_file, use_ema=use_ema
    )
    norm_base: dict[str, torch.Tensor] = {_normalize_mtp_key(k): v for k, v in base_tensors.items()}
    merged: dict[str, torch.Tensor] = {
        k: v.clone() for k, v in norm_base.items() if include_experts or ".experts." not in k
    }

    hd_dt = torch.bfloat16 if heads_dtype == "bf16" else torch.float32
    gen = torch.Generator().manual_seed(0)

    parity_report: dict[str, dict[str, float]] = {}
    total_err_sq = 0.0
    total_dw_sq = 0.0
    merged_modules: list[str] = []
    updated_non_linear_keys: list[str] = []
    preserved_frozen_keys: list[str] = []
    tap_raw: dict[str, torch.Tensor] = {}

    rank: int | None = None
    alpha: float | None = None
    scale_lora: float | None = None
    source_weights_name: str = ""
    resolved_heads_name: str | None = None

    def _quantize_and_store_linear(mod: str, w0: torch.Tensor, w_ref: torch.Tensor) -> None:
        nonlocal total_err_sq, total_dw_sq
        w_key = f"{mod}.weight"
        s_key = f"{mod}.scale"
        _check_tensor_finite(w_key, w_ref)
        if output_dtype == "fp8":
            if scale_granularity == "1x32":
                q_new, s_new = quantize_mxfp8_1x32(w_ref)
                w_check = dequant_mxfp8_1x32(q_new, s_new, out_dtype=torch.float32)
            else:
                q_new, s_new = quantize_fp8_e8m0(w_ref, block_size=block_size)
                w_check = dequant_fp8_e8m0(q_new, s_new, block_size=block_size, out_dtype=torch.float32)
            merged[w_key] = q_new.contiguous()
            merged[s_key] = s_new.contiguous()
        else:
            w_bf16 = w_ref.to(torch.bfloat16).contiguous()
            merged[w_key] = w_bf16
            merged.pop(s_key, None)
            w_check = w_bf16.float()

        mod_report, err_sq, dw_sq = _compute_linear_quant_metrics(w0, w_ref, w_check, gen)
        parity_report[mod] = mod_report
        total_err_sq += err_sq
        total_dw_sq += dw_sq
        merged_modules.append(mod)

    def _dequant_base_linear(mod: str) -> torch.Tensor:
        w_key = f"{mod}.weight"
        s_key = f"{mod}.scale"
        if w_key not in norm_base:
            raise KeyError(f"Base checkpoint missing adapted MTP weight {w_key!r}")
        base_w = norm_base[w_key]
        if base_w.dtype == torch.float8_e4m3fn and s_key in norm_base:
            return dequant_fp8_any_scale(base_w, norm_base[s_key], block_size=block_size, out_dtype=torch.float32)
        return base_w.float()

    def _store_non_linear_key(k: str, v: torch.Tensor) -> None:
        if _is_frozen_bias_vl_key(k):
            if k in norm_base:
                merged[k] = norm_base[k].clone()
                preserved_frozen_keys.append(k)
            return
        if ".experts." in k:
            raise ValueError(f"Trained checkpoint must not overwrite frozen MXFP4 expert tensor {k!r}")
        if ".global_kv_tap." in k:
            tap_raw[k] = v
            return
        if k.endswith(".tap_gate_alpha"):
            layer_prefix = k[: -len(".tap_gate_alpha")]
            tap_raw[f"{layer_prefix}.global_kv_tap.tap_gate_alpha"] = v
            return
        if k not in norm_base:
            raise ValueError(f"Unexpected non-base MTP tensor in checkpoint: {k!r}")
        _check_tensor_finite(k, v)
        base_t = norm_base[k]
        if tuple(v.shape) != tuple(base_t.shape):
            raise ValueError(f"Shape mismatch on {k!r}: base={tuple(base_t.shape)} vs ckpt={tuple(v.shape)}")
        if ".markov_head." in k or ".confidence_head." in k:
            target_dtype = hd_dt
        elif base_t.dtype == torch.float32:
            target_dtype = torch.float32
        else:
            target_dtype = base_t.dtype
        merged[k] = v.to(dtype=target_dtype).contiguous()
        updated_non_linear_keys.append(k)

    if resolved_mode == "tap_only":
        heads_path = _resolve_tap_only_heads_path(ad_dir, use_ema=use_ema)
        if heads_path is None:
            if use_ema:
                raise FileNotFoundError(
                    f"--use-ema was requested in tap_only mode under {ad_dir}, but none of "
                    f"{EMA_HEADS_CANDIDATES} exist; refusing to silently fall back to non-EMA heads."
                )
            raise FileNotFoundError(f"Missing stage1_heads.safetensors under {ad_dir} for tap_only merge.")
        source_weights_name = heads_path.name
        resolved_heads_name = heads_path.name
        raw_heads = load_file(str(heads_path), device="cpu")
        for raw_k, v in sorted(raw_heads.items()):
            nk = _canonicalize_head_key(raw_k)
            if ".global_kv_tap." in nk:
                tap_raw[nk] = v
        if not tap_raw:
            raise ValueError(
                f"tap_only merge found 0 .global_kv_tap.* tensors in {heads_path}; keys={sorted(raw_heads)[:10]}"
            )
    elif resolved_mode == "lora":
        ad_cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
        if ad_cfg.get("use_rslora", False):
            raise ValueError("merge_stage1_mtp expects standard LoRA (`use_rslora=False`).")
        rank = int(ad_cfg["r"])
        alpha = float(ad_cfg["lora_alpha"])
        scale_lora = alpha / float(rank)

        lora_path = _resolve_lora_weights_path(ad_dir, use_ema=use_ema)
        if lora_path is None:
            if use_ema:
                raise FileNotFoundError(
                    f"--use-ema was requested in lora mode under {ad_dir}, but none of "
                    f"{EMA_LORA_CANDIDATES} exist; refusing to fall back to non-EMA adapter_model.safetensors."
                )
            raise FileNotFoundError(f"Missing adapter_model.safetensors under {ad_dir}")
        source_weights_name = lora_path.name
        adapter_state = load_file(str(lora_path), device="cpu")
        pairs = _extract_lora_pairs(adapter_state)

        for mod, (a, b) in sorted(pairs.items()):
            w0 = _dequant_base_linear(mod)
            delta = scale_lora * (b @ a)
            if delta.shape != w0.shape:
                raise ValueError(f"Shape mismatch on {mod}: base={tuple(w0.shape)} vs delta={tuple(delta.shape)}")
            _quantize_and_store_linear(mod, w0, w0 + delta)

        heads_path, resolved_heads_name = _resolve_heads_source(
            ad_dir, mode="lora", use_ema=use_ema, weights_path=lora_path
        )
        if heads_path is not None:
            heads = load_file(str(heads_path), device="cpu")
            for raw_k, v in sorted(heads.items()):
                _store_non_linear_key(_normalize_mtp_key(raw_k), v)
    else:
        full_path = _resolve_full_weights_path(ad_dir, full_weights_file=full_weights_file, use_ema=use_ema)
        if full_path is None:
            if use_ema:
                raise FileNotFoundError(
                    f"--use-ema was requested in full mode under {ad_dir}, but none of "
                    f"{EMA_FULL_WEIGHTS_CANDIDATES} exist; refusing to fall back to non-EMA weights."
                )
            raise FileNotFoundError(
                f"Missing full-parameter MTP weights under {ad_dir}; expected one of {FULL_WEIGHTS_CANDIDATES}"
            )
        source_weights_name = full_path.name
        raw_full = load_file(str(full_path), device="cpu")
        full_state: dict[str, torch.Tensor] = {_normalize_mtp_key(k): v for k, v in raw_full.items()}

        # Merge optional EMA or raw Stage 1 heads/tap file when stored alongside full weights.
        heads_dir = full_path.parent if ad_dir.is_file() else ad_dir
        heads_path, resolved_heads_name = _resolve_heads_source(
            heads_dir,
            mode="full",
            use_ema=use_ema,
            weights_path=full_path,
            full_state=full_state,
        )
        if heads_path is not None:
            raw_heads = load_file(str(heads_path), device="cpu")
            for raw_k, v in raw_heads.items():
                nk = _normalize_mtp_key(raw_k)
                full_state.setdefault(nk, v)

        # Partition dense MTP linears vs non-linear buffers/heads/tap.
        dense_mods: list[str] = []
        dense_scale_keys: set[str] = set()
        for k in sorted(full_state):
            if k.endswith(".weight"):
                mod = k[: -len(".weight")]
                if _is_dense_mtp_linear_module(mod, norm_base):
                    dense_mods.append(mod)
                    dense_scale_keys.add(f"{mod}.scale")

        if not dense_mods:
            raise ValueError(
                f"Full-parameter checkpoint {full_path} contains no dense MTP linear weights matching base checkpoint."
            )

        for mod in sorted(dense_mods):
            w_key = f"{mod}.weight"
            s_key = f"{mod}.scale"
            w0 = _dequant_base_linear(mod)
            w_trained = full_state[w_key]
            if w_trained.dtype == torch.float8_e4m3fn and s_key in full_state:
                w_ref = dequant_fp8_any_scale(w_trained, full_state[s_key], block_size=block_size, out_dtype=torch.float32)
            else:
                w_ref = w_trained.float()
            if w_ref.shape != w0.shape:
                raise ValueError(f"Shape mismatch on {mod}: base={tuple(w0.shape)} vs full={tuple(w_ref.shape)}")
            _quantize_and_store_linear(mod, w0, w_ref)

        handled_dense_weights = {f"{m}.weight" for m in dense_mods}
        for k in sorted(full_state):
            if k in handled_dense_weights or k in dense_scale_keys:
                continue
            _store_non_linear_key(k, full_state[k])

    # Strip ALL stale `*.global_kv_tap.*` tensors inherited from `--base-mtp-merged` before inserting the new tap.
    stripped_stale_tap_keys = sorted(k for k in list(merged.keys()) if ".global_kv_tap." in k)
    for k in stripped_stale_tap_keys:
        merged.pop(k, None)

    runtime_hints = _read_train_state_runtime_hints(ad_dir if ad_dir.is_dir() else ad_dir.parent)
    eff_tap_placement = tap_placement if tap_placement is not None else runtime_hints.get("tap_placement")
    eff_index_policy = (
        global_kv_index_policy
        if global_kv_index_policy is not None
        else runtime_hints.get("global_kv_index_policy")
    )

    global_kv_tap_meta, tap_gate_alpha_folded, tap_gate_tanh = _apply_global_kv_tap_with_gate_folding(
        tap_raw,
        merged,
        hd_dt=hd_dt,
        tap_placement=str(eff_tap_placement) if eff_tap_placement is not None else None,
        global_kv_index_policy=str(eff_index_policy) if eff_index_policy is not None else None,
    )

    merged_modules = sorted(merged_modules)
    validate_flare_export_tensors(
        merged,
        norm_base,
        merged_modules=merged_modules,
        output_dtype=output_dtype,
        scale_granularity=scale_granularity,
        block_size=block_size,
    )

    # Convert float4_e2m1fn_x2 buffers to int8 for standard safetensors serialization.
    save_dict: dict[str, torch.Tensor] = {}
    for k, v in merged.items():
        if hasattr(torch, "float4_e2m1fn_x2") and v.dtype == torch.float4_e2m1fn_x2:
            save_dict[k] = v.view(torch.int8).contiguous()
        else:
            save_dict[k] = v.contiguous()

    out_st = out_dir / "mtp_merged.safetensors"
    save_file(save_dict, str(out_st))

    num_mods = max(len(parity_report), 1)
    mean_rel_fwd_err = sum(v["rel_fwd_err"] for v in parity_report.values()) / num_mods
    max_rel_fwd_err = max((v["rel_fwd_err"] for v in parity_report.values()), default=0.0)
    mean_rel_weight_err = sum(v["rel_weight_err"] for v in parity_report.values()) / num_mods
    mean_delta_l2_rel_err = sum(v["delta_l2_rel_err"] for v in parity_report.values()) / num_mods
    global_delta_l2_rel_err = float((total_err_sq**0.5) / (total_dw_sq**0.5)) if total_dw_sq > 1e-24 else 0.0
    mean_delta_cosine = sum(v["delta_cosine"] for v in parity_report.values()) / num_mods
    mean_frac_moved = sum(v["frac_moved"] for v in parity_report.values()) / num_mods

    quant_diag = {
        "mean_rel_fwd_err": float(mean_rel_fwd_err),
        "max_rel_fwd_err": float(max_rel_fwd_err),
        "mean_rel_weight_err": float(mean_rel_weight_err),
        "delta_l2_rel_err": float(mean_delta_l2_rel_err),
        "global_delta_l2_rel_err": float(global_delta_l2_rel_err),
        "delta_cosine": float(mean_delta_cosine),
        "frac_moved": float(mean_frac_moved),
    }

    eff_block_len = block_len if block_len is not None else runtime_hints.get("block_len")
    eff_passes = passes if passes is not None else runtime_hints.get("passes")
    eff_carry = carry_enabled if carry_enabled is not None else runtime_hints.get("carry_enabled")

    manifest: dict[str, object] = {
        "format": "DeepSeek-V4.1 SoloDSpark Merged MTP",
        "merge_mode": resolved_mode,
        "used_ema": bool(use_ema),
        "source_weights_file": source_weights_name,
        "resolved_weights_file": source_weights_name,
        "resolved_heads_file": resolved_heads_name,
        "output_dtype": output_dtype,
        "scale_granularity": scale_granularity if output_dtype == "fp8" else "none",
        "heads_dtype": heads_dtype,
        "include_experts": bool(include_experts),
        "merged_modules": merged_modules,
        "updated_non_linear_keys": sorted(set(updated_non_linear_keys)),
        "preserved_frozen_keys": sorted(set(preserved_frozen_keys)),
        "stripped_stale_global_kv_tap_keys": stripped_stale_tap_keys,
        "global_kv_tap": global_kv_tap_meta,
        "quantization_diagnostics": quant_diag,
        "mean_rel_fwd_err": quant_diag["mean_rel_fwd_err"],
        "delta_l2_rel_err": quant_diag["delta_l2_rel_err"],
        "delta_cosine": quant_diag["delta_cosine"],
        "frac_moved": quant_diag["frac_moved"],
        "parity": parity_report,
        "files_sha256": {"mtp_merged.safetensors": file_sha256(out_st)},
    }
    if resolved_mode == "lora":
        manifest["source_lora_rank"] = rank
        manifest["source_lora_alpha"] = alpha
        manifest["alpha_over_r"] = scale_lora
    if tap_gate_alpha_folded is not None and tap_gate_tanh is not None:
        manifest["tap_gate_alpha_folded"] = tap_gate_alpha_folded
        manifest["tap_gate_tanh"] = tap_gate_tanh
    if eff_block_len is not None:
        manifest["block_len"] = int(eff_block_len)
    if eff_passes is not None:
        manifest["passes"] = int(eff_passes)
    if eff_carry is not None:
        manifest["carry_enabled"] = bool(eff_carry)
    if "source_step" in runtime_hints:
        manifest["source_step"] = int(runtime_hints["source_step"])

    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--base-model-dir",
        default=None,
        help="Raw HF DeepSeek-V4.1 checkpoint directory (optional when --base-mtp-merged is given).",
    )
    ap.add_argument(
        "--base-mtp-merged",
        default=None,
        help="Existing mtp_merged.safetensors (file or dir) to use as base MTP overlay before applying Stage 1 weights.",
    )
    ap.add_argument("--stage1-dir", required=True, help="Trained Stage 1 checkpoint directory (or safetensors file).")
    ap.add_argument("--output-dir", required=True, help="Destination directory for merged MTP checkpoint.")
    ap.add_argument(
        "--merge-mode",
        "--train-mode",
        dest="merge_mode",
        choices=["auto", "lora", "full", "tap_only"],
        default="auto",
        help="Checkpoint merge mode (default: auto).",
    )
    ap.add_argument(
        "--scale-granularity",
        "--fp8-granularity",
        dest="scale_granularity",
        choices=["1x32", "32x32"],
        default="1x32",
        help="UE8M0 FP8 scale granularity for dense MTP linears (default: 1x32).",
    )
    ap.add_argument("--output-dtype", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--heads-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument(
        "--full-weights-file",
        default=None,
        help="Explicit safetensors path for full-parameter non-expert MTP weights (overrides auto-discovery).",
    )
    ap.add_argument(
        "--use-ema",
        action="store_true",
        help=(
            "Require and merge EMA weights and EMA heads (`ema_full_non_expert.safetensors` / "
            "`ema_adapter_model.safetensors` + `ema_stage1_heads.safetensors`); fails fast if missing."
        ),
    )
    ap.add_argument(
        "--non-expert-only",
        action="store_true",
        help="Omit untouched base MXFP4 `.experts.*` tensors from mtp_merged.safetensors (overlay-only export).",
    )
    ap.add_argument(
        "--tap-placement",
        choices=list(GLOBAL_KV_TAP_PLACEMENTS),
        default=None,
        help="Optional override for GlobalKVTap placement metadata recorded in merge_manifest.json.",
    )
    ap.add_argument(
        "--global-kv-index-policy",
        choices=list(GLOBAL_KV_TAP_INDEX_POLICIES),
        default=None,
        help="Optional override for GlobalKVTap index policy metadata recorded in merge_manifest.json.",
    )
    ap.add_argument("--block-len", type=int, default=None, help="Optional block_len metadata recorded in merge_manifest.json.")
    ap.add_argument("--passes", type=int, default=None, help="Optional passes metadata recorded in merge_manifest.json.")
    args = ap.parse_args(argv)

    base_tensors = load_base_mtp_tensors(args.base_model_dir, args.base_mtp_merged)
    manifest = merge_stage1_mtp(
        base_tensors,
        args.stage1_dir,
        args.output_dir,
        output_dtype=args.output_dtype,
        heads_dtype=args.heads_dtype,
        merge_mode=args.merge_mode,
        scale_granularity=args.scale_granularity,
        full_weights_file=args.full_weights_file,
        use_ema=args.use_ema,
        include_experts=not args.non_expert_only,
        block_len=args.block_len,
        passes=args.passes,
        tap_placement=args.tap_placement,
        global_kv_index_policy=args.global_kv_index_policy,
    )
    qd = manifest["quantization_diagnostics"]
    print(
        f"Merged {len(manifest['merged_modules'])} MTP modules "
        f"(mode={manifest['merge_mode']}, dtype={manifest['output_dtype']}, scale={manifest['scale_granularity']}); "
        f"mean_rel_fwd_err={qd['mean_rel_fwd_err']:.5f}, delta_l2_rel_err={qd['delta_l2_rel_err']:.4f}, "
        f"delta_cosine={qd['delta_cosine']:.4f}, frac_moved={qd['frac_moved']:.4f}; "
        f"sha256={manifest['files_sha256']['mtp_merged.safetensors'][:16]}",
        file=sys.stdout,
    )


if __name__ == "__main__":
    main()
