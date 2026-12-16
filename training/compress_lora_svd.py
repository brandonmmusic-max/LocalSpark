#!/usr/bin/env python3
"""Exact QR-SVD LoRA rank compressor (`r=256, alpha=512 -> r=128, alpha=256`) and PR #432 exporter.

For every adapted linear module with FP32 factors `A [r_src, d_in]` and `B [d_out, r_src]`
(effective update `Delta W = (alpha_src / r_src) * B @ A`), computes the exact best rank-`r_dst`
Frobenius approximation WITHOUT ever materializing the `[d_out, d_in]` product:

  1. Reduced QR factorizations: `B = Q_B R_B` (`[d_out, r_src]`, `[r_src, r_src]`) and
     `A^T = Q_A R_A` (`[d_in, r_src]`, `[r_src, r_src]`).
  2. Deterministic FP64 core SVD: `R_B R_A^T = U diag(S) V^T` with canonicalized singular-vector signs.
  3. Balanced truncation to `k = min(r_dst, rank)`:
     `B_dst = Q_B U[:, :k] diag(sqrt(S[:k])) * sqrt(scale_ratio)`,
     `A_dst = diag(sqrt(S[:k])) V^T[:k, :] Q_A^T * sqrt(scale_ratio)`,
     zero-padded to exact `r_dst` if rank-deficient.
  4. Probe verification in FP64 checking `||(alpha_dst/r_dst) B_dst A_dst v - (alpha_src/r_src) B A v||`.

Exports Hyperflare PR `#432`-compatible `adapter_config.json`, FP32 `adapter_model.safetensors`,
and `manifest.json` with SHA-256 digests and per-module reconstruction energy statistics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from dsv41_core import embedding_raw_sha256, file_sha256


def compress_lora_pair_qr_svd(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    r_dst: int = 128,
    alpha_src: float = 512.0,
    alpha_dst: float = 256.0,
    rel_tol: float = 1e-12,
    verify_probes: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compress FP32 `(A [r_src, in], B [out, r_src])` to exact best rank-`r_dst` `(A_dst, B_dst)`."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D LoRA tensors, got A={tuple(a.shape)}, B={tuple(b.shape)}")
    r_src, d_in = a.shape
    d_out, r_src_b = b.shape
    if r_src != r_src_b:
        raise ValueError(f"Mismatched source rank: A={tuple(a.shape)}, B={tuple(b.shape)}")
    if r_dst <= 0 or r_dst > r_src:
        raise ValueError(f"r_dst={r_dst} must lie in [1, r_src={r_src}]")

    scale_src = float(alpha_src) / float(r_src)
    scale_dst = float(alpha_dst) / float(r_dst)
    if scale_dst <= 0.0:
        raise ValueError("alpha_dst must be positive")
    scale_half = math.sqrt(scale_src / scale_dst)

    a_f64 = a.detach().to(device="cpu", dtype=torch.float64)
    b_f64 = b.detach().to(device="cpu", dtype=torch.float64)

    if float(a_f64.abs().max().item()) == 0.0 or float(b_f64.abs().max().item()) == 0.0:
        a_out = torch.zeros(r_dst, d_in, dtype=torch.float32)
        b_out = torch.zeros(d_out, r_dst, dtype=torch.float32)
        return a_out, b_out, {
            "effective_rank": 0,
            "energy_retained": 1.0,
            "rel_frob_err": 0.0,
            "probe_rel_err": 0.0,
            "zero_adapter": True,
        }

    # Economy QR factorizations (never materializing [d_out, d_in]).
    q_b, r_b = torch.linalg.qr(b_f64, mode="reduced")        # [d_out, m_b], [m_b, r_src]
    q_a, r_a = torch.linalg.qr(a_f64.t(), mode="reduced")    # [d_in, m_a],  [m_a, r_src]
    core = r_b @ r_a.t()                                     # [m_b, m_a] FP64

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        u, s, vh = torch.linalg.svd(core, full_matrices=False)
    finally:
        torch.set_num_threads(prev_threads)

    # Deterministic sign canonicalization: largest-magnitude entry in each Vh row is positive.
    if vh.shape[0] > 0:
        idx = vh.abs().argmax(dim=1)
        signs = vh[torch.arange(vh.shape[0]), idx].sign()
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        u = u * signs.unsqueeze(0)
        vh = vh * signs.unsqueeze(1)

    k = min(r_dst, s.numel())
    s0 = float(s[0].item()) if s.numel() > 0 else 0.0
    eps64 = torch.finfo(torch.float64).eps
    thresh = max(s0 * max(core.shape) * eps64, rel_tol * max(s0, 1e-30))
    s_keep = torch.where(s[:k] > thresh, s[:k], torch.zeros_like(s[:k]))
    eff_rank = int((s_keep > 0).sum().item())

    sqrt_s = torch.sqrt(s_keep.clamp_min(0.0)) * scale_half
    b_k = (q_b @ (u[:, :k] * sqrt_s.unsqueeze(0))).to(torch.float32)
    a_k = ((sqrt_s.unsqueeze(1) * vh[:k, :]) @ q_a.t()).to(torch.float32)

    if k < r_dst:
        b_out = torch.cat((b_k, torch.zeros(d_out, r_dst - k, dtype=torch.float32)), dim=1).contiguous()
        a_out = torch.cat((a_k, torch.zeros(r_dst - k, d_in, dtype=torch.float32)), dim=0).contiguous()
    else:
        b_out = b_k.contiguous()
        a_out = a_k.contiguous()

    tot_e = float(s.pow(2).sum().item())
    kept_e = float(s_keep.pow(2).sum().item())
    energy_retained = kept_e / tot_e if tot_e > 0 else 1.0
    rel_frob_err = math.sqrt(max(0.0, 1.0 - energy_retained))

    probe_rel_err = 0.0
    if verify_probes:
        gen = torch.Generator().manual_seed(0)
        v = torch.randn(d_in, 16, generator=gen, dtype=torch.float64)
        y_ref = scale_src * (b_f64 @ (a_f64 @ v))
        y_new = scale_dst * (b_out.double() @ (a_out.double() @ v))
        probe_rel_err = float(((y_ref - y_new).norm() / y_ref.norm().clamp_min(1e-30)).item())

    return a_out, b_out, {
        "effective_rank": eff_rank,
        "energy_retained": energy_retained,
        "rel_frob_err": rel_frob_err,
        "probe_rel_err": probe_rel_err,
        "s_max": s0,
        "s_min_kept": float(s_keep[-1].item()) if k > 0 else 0.0,
        "zero_adapter": False,
    }


def _group_adapter_keys(state: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in state.items():
        if not torch.isfinite(v).all():
            raise ValueError(f"Non-finite values in source adapter tensor {k!r}")
        if ".lora_A." in k:
            prefix = k.split(".lora_A.", 1)[0]
            grouped.setdefault(prefix, {})["A"] = v
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.", 1)[0]
            grouped.setdefault(prefix, {})["B"] = v
        else:
            raise ValueError(f"Unexpected non-LoRA tensor key in adapter: {k!r}")
    out = {}
    for prefix, slot in grouped.items():
        if "A" not in slot or "B" not in slot:
            raise ValueError(f"Incomplete LoRA pair for {prefix!r}")
        out[prefix] = (slot["A"], slot["B"])
    return out


def compress_adapter_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    r_dst: int = 128,
    alpha_dst: float | None = None,
    base_repository: str | None = None,
    base_revision: str = "1589ebaad349c28fa53ee02584ff0b48c1728522",
    base_precision: str = "FP8-MXFP4",
    target_embedding: torch.Tensor | None = None,
    litetree_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compress all LoRA pairs in `input_dir` and emit Hyperflare PR `#432` export files."""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_cfg = json.loads((in_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if src_cfg.get("use_rslora", False):
        raise ValueError("QR-SVD compression requires standard LoRA (`use_rslora=False`).")
    r_src = int(src_cfg["r"])
    alpha_src = float(src_cfg["lora_alpha"])
    if alpha_dst is None:
        # Preserve alpha / r scale invariant cleanly.
        alpha_dst = alpha_src * (float(r_dst) / float(r_src))

    src_state = load_file(str(in_dir / "adapter_model.safetensors"), device="cpu")
    pairs = _group_adapter_keys(src_state)

    out_tensors: dict[str, torch.Tensor] = {}
    module_stats: dict[str, dict[str, Any]] = {}
    energies: list[float] = []
    total_params = 0

    for prefix, (a, b) in sorted(pairs.items()):
        a_new, b_new, meta = compress_lora_pair_qr_svd(
            a, b, r_dst=r_dst, alpha_src=alpha_src, alpha_dst=alpha_dst
        )
        # Canonical PEFT / Hyperflare PR #432 key format.
        canon = prefix if prefix.startswith("base_model.model.") else f"base_model.model.{prefix}"
        out_tensors[f"{canon}.lora_A.weight"] = a_new
        out_tensors[f"{canon}.lora_B.weight"] = b_new
        module_stats[canon] = meta
        energies.append(meta["energy_retained"])
        total_params += a_new.numel() + b_new.numel()

    st_path = out_dir / "adapter_model.safetensors"
    save_file(out_tensors, str(st_path))

    repo_name = base_repository or src_cfg.get("base_model_name_or_path", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
    dst_cfg = {
        "base_model_name_or_path": repo_name,
        "revision": base_revision,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": r_dst,
        "lora_alpha": int(alpha_dst) if float(alpha_dst).is_integer() else alpha_dst,
        "target_modules": src_cfg.get("target_modules", ["wq_a", "wq_b", "wkv", "wo_b"]),
        "inference_mode": True,
        "bias": "none",
        "use_dora": False,
        "use_rslora": False,
        "fan_in_fan_out": False,
        "lora_bias": False,
        "lora_dropout": 0.0,
        "rank_pattern": {},
        "alpha_pattern": {},
        "modules_to_save": None,
        "layers_to_transform": None,
        "layer_replication": None,
        "exclude_modules": None,
    }
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(dst_cfg, indent=2), encoding="utf-8")

    files_sha = {
        "adapter_config.json": file_sha256(cfg_path),
        "adapter_model.safetensors": file_sha256(st_path),
    }

    litetree_block = None
    lt_root = Path(litetree_dir) if litetree_dir is not None else (out_dir / "litetree")
    if (lt_root / "config.json").is_file() and (lt_root / "head.safetensors").is_file():
        lt_tensors = load_file(str(lt_root / "head.safetensors"), device="cpu")
        litetree_block = {
            "config": "litetree/config.json",
            "weights": "litetree/head.safetensors",
            "dtype": "float32",
            "tensors": len(lt_tensors),
            "parameters": sum(t.numel() for t in lt_tensors.values()),
            "state_dict": "named parameters, strict loading",
        }
        files_sha["litetree/config.json"] = file_sha256(lt_root / "config.json")
        files_sha["litetree/head.safetensors"] = file_sha256(lt_root / "head.safetensors")

    manifest: dict[str, Any] = {
        "format": "SoloSpec one-pass LoRA and LiteTree",
        "base_model": {
            "repository": repo_name,
            "revision": base_revision,
            "precision": base_precision,
        },
        "adapter": {
            "config": "adapter_config.json",
            "weights": "adapter_model.safetensors",
            "dtype": "float32",
            "rank": r_dst,
            "alpha": dst_cfg["lora_alpha"],
            "tensors": len(out_tensors),
            "parameters": total_params,
            "source_rank": r_src,
            "source_alpha": alpha_src,
            "mean_energy_retained": sum(energies) / max(len(energies), 1),
            "min_energy_retained": min(energies) if energies else 1.0,
        },
        "files_sha256": files_sha,
    }
    if litetree_block is not None:
        manifest["litetree"] = litetree_block
    if target_embedding is not None:
        manifest["embedding"] = {
            "source": "base_model",
            "safetensors_key": "embed.weight",
            "dtype": "BF16",
            "shape": list(target_embedding.shape),
            "raw_tensor_sha256": embedding_raw_sha256(target_embedding),
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "svd_report.json").write_text(json.dumps(module_stats, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True, help="Source r=256 PEFT adapter directory.")
    ap.add_argument("--output-dir", required=True, help="Destination directory for compressed r=128 export.")
    ap.add_argument("--r-dst", type=int, default=128)
    ap.add_argument("--alpha-dst", type=float, default=None, help="Defaults to alpha_src * (r_dst / r_src).")
    ap.add_argument("--base-repository", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--base-revision", default="1589ebaad349c28fa53ee02584ff0b48c1728522")
    ap.add_argument("--litetree-dir", default=None, help="Optional litetree/ dir to hash into manifest.json.")
    args = ap.parse_args(argv)

    manifest = compress_adapter_dir(
        args.input_dir,
        args.output_dir,
        r_dst=args.r_dst,
        alpha_dst=args.alpha_dst,
        base_repository=args.base_repository,
        base_revision=args.base_revision,
        litetree_dir=args.litetree_dir,
    )
    ad = manifest["adapter"]
    print(
        f"Compressed {ad['tensors']//2} LoRA modules r={ad['source_rank']}->{ad['rank']} "
        f"(alpha={ad['alpha']}, params={ad['parameters']:,}): "
        f"mean_energy={ad['mean_energy_retained']:.6f}, min_energy={ad['min_energy_retained']:.6f}"
    )


if __name__ == "__main__":
    main()
