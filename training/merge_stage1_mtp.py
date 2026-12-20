#!/usr/bin/env python3
"""Merge trained Stage 1 (`SoloDSpark`) `r=256` LoRA deltas back into `mtp.0..2` weights.

Produces a zero-extra-serving-VRAM DSpark MTP checkpoint by merging:
  - `mtp.{0..2}.attn.{wq_a, wq_b, wkv, wo_b}` LoRA deltas (`(alpha / r) * B @ A`)
  - `mtp.0.main_proj` LoRA delta (`(alpha / r) * B @ A`)
directly into the base FP8-E4M3 + UE8M0 (`block_size=32`) weights (recomputing per-block UE8M0
scales after FP32 addition, or exporting exact BF16 with `--output-dtype bf16`), and copying the
trained non-LoRA `mtp.2.markov_head.{embed, head}` and `mtp.2.confidence_head.proj` tensors.

Verifies per-layer Frobenius parity and forward linear activation parity against the exact
unmerged FP32 LoRA reference and writes `mtp_merged.safetensors` + `merge_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import torch
from dsv41_core import file_sha256
from fp4_fp8_frozen_autograd import (
    FP8_BLOCK_SIZE,
    compute_fp8_merge_delta_diagnostics,
    dequant_fp8_e8m0,
    quantize_fp8_e8m0,
    quantize_fp8_e8m0_optimal_delta,
)
from safetensors.torch import load_file, safe_open, save_file


def _extract_lora_pairs(adapter_state: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Group `base_model.model.<module>.lora_{A,B}.weight` into `{module: (A, B)}`."""
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in adapter_state.items():
        clean = k.removeprefix("base_model.model.")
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
            norm = k.removeprefix("model.")
            if norm.startswith("mtp."):
                shard_to_keys.setdefault(base_dir / fname, []).append(k)
        out: dict[str, torch.Tensor] = {}
        for spath, keys in shard_to_keys.items():
            with safe_open(str(spath), framework="pt", device="cpu") as f:
                for raw_k in keys:
                    norm = raw_k.removeprefix("model.")
                    norm = norm.replace("self_attn", "attn").replace("mlp", "ffn")
                    norm = norm.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
                    out[norm] = f.get_tensor(raw_k)
        return out

    out = {}
    for spath in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            raw_keys = f.keys()
            for raw_k in raw_keys:
                norm = raw_k.removeprefix("model.")
                if not norm.startswith("mtp."):
                    continue
                norm = norm.replace("self_attn", "attn").replace("mlp", "ffn")
                norm = norm.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
                out[norm] = f.get_tensor(raw_k)
    return out


def _delta_summary(parity: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Module means, worst-case maxima and total block counts across all adapted projections."""
    summary: dict[str, Any] = {"num_modules": len(parity)}
    if not parity:
        return summary
    for key, value in next(iter(parity.values())).items():
        if key == "exponent_shift_counts":
            summary[key] = {shift: sum(report[key][shift] for report in parity.values()) for shift in value}
        else:
            values = (report[key] for report in parity.values())
            summary[key] = max(values) if key.startswith("max_") else sum(values) / len(parity)
    return summary


def merge_stage1_mtp(
    base_tensors: dict[str, torch.Tensor],
    adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    output_dtype: Literal["fp8", "bf16"] = "fp8",
    heads_dtype: Literal["bf16", "fp32"] = "bf16",
    block_size: int = FP8_BLOCK_SIZE,
    merge_mode: Literal["rtn", "optimal_delta"] = "rtn",
    polish_steps: int = 1,
) -> dict:
    """Merge Stage 1 LoRA + trained Markov/Confidence heads into `mtp.*` weights and verify parity."""
    if merge_mode not in ("rtn", "optimal_delta"):
        raise ValueError(f"Unknown merge mode: {merge_mode}")
    if merge_mode == "optimal_delta" and output_dtype != "fp8":
        raise ValueError("optimal_delta requires FP8 output")
    ad_dir = Path(adapter_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ad_cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if ad_cfg.get("use_rslora", False):
        raise ValueError("merge_stage1_mtp expects standard LoRA (`use_rslora=False`).")
    rank = int(ad_cfg["r"])
    alpha = float(ad_cfg["lora_alpha"])
    scale_lora = alpha / float(rank)

    adapter_state = load_file(str(ad_dir / "adapter_model.safetensors"), device="cpu")
    pairs = _extract_lora_pairs(adapter_state)

    merged = base_tensors.copy()
    parity_report: dict[str, dict[str, Any]] = {}

    gen = torch.Generator().manual_seed(0)

    for mod, (a, b) in sorted(pairs.items()):
        w_key = f"{mod}.weight"
        s_key = f"{mod}.scale"
        if w_key not in merged:
            raise KeyError(f"Base checkpoint missing adapted MTP weight {w_key!r}")

        base_w = merged[w_key]
        if base_w.dtype == torch.float8_e4m3fn and s_key in merged:
            w0 = dequant_fp8_e8m0(base_w, merged[s_key], block_size=block_size, out_dtype=torch.float32)
        else:
            w0 = base_w.float()

        delta = scale_lora * (b @ a)
        if delta.shape != w0.shape:
            raise ValueError(f"Shape mismatch on {mod}: base={tuple(w0.shape)} vs delta={tuple(delta.shape)}")
        stats = {}
        if output_dtype == "fp8":
            if merge_mode == "optimal_delta":
                q_new, s_new, stats = quantize_fp8_e8m0_optimal_delta(
                    w0, delta, block_size=block_size, polish_steps=polish_steps
                )
            else:
                q_new, s_new = quantize_fp8_e8m0(w0 + delta, block_size=block_size)
            merged[w_key] = q_new.contiguous()
            merged[s_key] = s_new.contiguous()
            w_check = dequant_fp8_e8m0(q_new, s_new, block_size=block_size, out_dtype=torch.float32)
        else:
            w_bf16 = (w0 + delta).to(torch.bfloat16).contiguous()
            merged[w_key] = w_bf16
            merged.pop(s_key, None)
            w_check = w_bf16.float()

        parity_report[mod] = {
            **compute_fp8_merge_delta_diagnostics(w0, delta, w_check, block_size=block_size, generator=gen),
            **stats,
        }

    # Copy trained non-LoRA Markov, Confidence, and optional GlobalKVTap tensors directly (never merged as B @ A).
    heads_path = ad_dir / "stage1_heads.safetensors"
    global_kv_tap_meta: dict[str, object] | None = None
    if heads_path.is_file():
        heads = load_file(str(heads_path), device="cpu")
        hd_dt = torch.bfloat16 if heads_dtype == "bf16" else torch.float32
        tap_keys: list[str] = []
        for k, v in heads.items():
            if not torch.isfinite(v).all():
                raise ValueError(f"Non-finite values in trained head tensor {k!r}")
            # Preserve FP32 precision for GlobalKVTap attn_sink (matching DeepSeek-V4.1 attn_sink contract).
            if k.endswith(".global_kv_tap.attn_sink"):
                merged[k] = v.to(dtype=torch.float32).contiguous()
            else:
                merged[k] = v.to(dtype=hd_dt).contiguous()
            if ".global_kv_tap." in k:
                tap_keys.append(k)
        if tap_keys:
            prefix = tap_keys[0].rsplit(".", 2)[0]
            if prefix.endswith(".global_kv_tap") is False:
                prefix = tap_keys[0].split(".global_kv_tap.")[0] + ".global_kv_tap"
            q_down = heads.get(f"{prefix}.q_down.weight")
            q_up = heads.get(f"{prefix}.q_up.weight")
            o_down = heads.get(f"{prefix}.o_down.weight")
            sink = heads.get(f"{prefix}.attn_sink")
            num_heads = int(sink.shape[0]) if sink is not None else 0
            head_dim = int(q_up.shape[0] // num_heads) if (q_up is not None and num_heads > 0) else 0
            global_kv_tap_meta = {
                "enabled": True,
                "prefix": prefix,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "q_rank": int(q_down.shape[0]) if q_down is not None else 0,
                "o_rank": int(o_down.shape[0]) if o_down is not None else 0,
                "dim": int(q_down.shape[1]) if q_down is not None else 0,
                "tensors": sorted(tap_keys),
            }

    # Convert any float4_e2m1fn_x2 buffers to int8 for standard safetensors serialization.
    save_dict: dict[str, torch.Tensor] = {}
    for k, v in merged.items():
        if hasattr(torch, "float4_e2m1fn_x2") and v.dtype == torch.float4_e2m1fn_x2:
            save_dict[k] = v.view(torch.int8).contiguous()
        else:
            save_dict[k] = v.contiguous()

    out_st = out_dir / "mtp_merged.safetensors"
    save_file(save_dict, str(out_st))
    manifest = {
        "format": "DeepSeek-V4.1 SoloDSpark Merged MTP",
        "output_dtype": output_dtype,
        "merge_mode": merge_mode,
        "polish_steps": polish_steps if merge_mode == "optimal_delta" else 0,
        "heads_dtype": heads_dtype,
        "source_lora_rank": rank,
        "source_lora_alpha": alpha,
        "alpha_over_r": scale_lora,
        "merged_modules": sorted(pairs.keys()),
        "global_kv_tap": global_kv_tap_meta,
        "parity": parity_report,
        "delta_summary": _delta_summary(parity_report),
        "files_sha256": {"mtp_merged.safetensors": file_sha256(out_st)},
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model-dir", required=True, help="Raw HF DeepSeek-V4.1 checkpoint directory.")
    ap.add_argument("--stage1-dir", required=True, help="Trained Stage 1 checkpoint directory.")
    ap.add_argument("--output-dir", required=True, help="Destination directory for merged MTP checkpoint.")
    ap.add_argument("--output-dtype", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--heads-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--merge-mode", choices=["rtn", "optimal_delta"], default="rtn")
    ap.add_argument("--polish-steps", type=int, default=1, help="Adjacent-code rounding passes for optimal_delta.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    base_tensors = _load_base_mtp_tensors(Path(args.base_model_dir))
    manifest = merge_stage1_mtp(
        base_tensors,
        args.stage1_dir,
        args.output_dir,
        output_dtype=args.output_dtype,
        heads_dtype=args.heads_dtype,
        merge_mode=args.merge_mode,
        polish_steps=args.polish_steps,
    )
    max_rel = max(v["rel_fwd_err"] for v in manifest["parity"].values())
    print(
        f"Merged {len(manifest['merged_modules'])} MTP modules ({args.output_dtype}); "
        f"max forward rel err = {max_rel:.5f}; sha256={manifest['files_sha256']['mtp_merged.safetensors'][:16]}"
    )


if __name__ == "__main__":
    main()
