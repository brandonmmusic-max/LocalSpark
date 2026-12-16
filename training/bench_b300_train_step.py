#!/usr/bin/env python3
"""30-second 8x NVIDIA B300 (SM103) kernel & step-throughput benchmark for DeepSeek-V4.1 SoloSpec.

Compares:
  1. SM103 FP8 & MXFP4 forward/backward microkernels (fused Triton E8M0 dequant + single-shot
     cuBLAS GEMM vs eager PyTorch chunked dequant vs native TileLang if available).
  2. Full Stage 2A (`W=16`: `V=8, P'=1, D=7`, `verifier_pool` / `pvd_pool_k6`) and Stage 1
     (`SoloDSpark`) training step latency, peak HBM3e usage, `blocks/s`, and projected run hours
     across `DP4 x TP2` (`checkpoint_every=0/2`) vs `DP2 x TP4` (`checkpoint_every=0/4`).

Usage:
  # 1. Single-command 8x B300 sweep (kernels + DP4xTP2 vs DP2xTP4 with real DSV4.1 widths):
  python bench_b300_train_step.py --sweep-driver

  # 2. Direct torchrun run on 8x B300 (e.g. full 40-layer synthetic or real --model-dir):
  torchrun --standalone --nproc_per_node=8 bench_b300_train_step.py \
      --mode step --tp-size 2 --n-layers 40 --checkpoint-every 0,2 --seqs-per-microbatch 2,4

  # 3. Single-GPU local check (e.g. locked GPU 3):
  CUDA_VISIBLE_DEVICES=3 python bench_b300_train_step.py --mode all --tp-size 1 --n-layers 2 --tiny
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import dsv41_core
import fp4_fp8_frozen_autograd as qauto
import train_stage1_solodspark as st1
import train_stage2_onepass_solospec as st2


def _make_benchmark_config(
    *,
    n_layers: int,
    n_mtp_layers: int,
    max_seq_len: int,
    tiny: bool = False,
    with_engram: bool = False,
    model_dir: str | None = None,
) -> dsv41_core.DSV41Config:
    if model_dir:
        return dsv41_core.DSV41Config.from_checkpoint_dir(model_dir, max_seq_len=max_seq_len)
    if tiny:
        return dsv41_core.DSV41Config.tiny_synthetic(
            n_layers=max(2, n_layers),
            n_mtp_layers=n_mtp_layers,
            vocab_size=256,
            dim=64,
            with_engram=with_engram,
        )
    if n_layers == 40:
        cfg = dsv41_core.DSV41Config(max_seq_len=max_seq_len, n_mtp_layers=n_mtp_layers)
        if not with_engram:
            cfg.engram_layer_ids = ()
            cfg.engram_num_embeddings = ()
        return cfg

    # Exact DeepSeek-V4.1-Flash-1214 widths scaled cleanly to `n_layers` (for <15s benchmark init).
    n_comp2 = max(0, (n_layers - 2) // 2)
    n_comp1 = max(0, n_layers - 2 - n_comp2)
    compress_ratios = (0,) * min(2, n_layers) + (2,) * n_comp2 + (1,) * n_comp1 + (0,) * n_mtp_layers
    kv_sources = tuple(sorted({i for i in (2, max(2, n_layers // 2)) if i < n_layers and compress_ratios[i] > 0}))
    engram_ids = (1,) if (with_engram and n_layers > 1) else ()
    engram_rows = (1024,) if engram_ids else ()
    target_taps = tuple(range(max(0, n_layers - 3), n_layers))
    return dsv41_core.DSV41Config(
        n_layers=n_layers,
        n_mtp_layers=n_mtp_layers,
        max_seq_len=max_seq_len,
        compress_ratios=compress_ratios,
        kv_source_layers=kv_sources,
        index_source_layers=kv_sources,
        candidate_source_layer=-1,
        engram_layer_ids=engram_ids,
        engram_num_embeddings=engram_rows,
        dspark_target_layer_ids=target_taps,
    )


@torch.no_grad()
def fast_gpu_init_for_bench(model: dsv41_core.DSV41Model, seed: int = 123) -> None:
    """Initialize all frozen FP8/MXFP4/BF16 weights directly on GPU in ~1s (even for 40L x 384E)."""
    torch.manual_seed(seed)
    model.embed.weight.normal_(std=0.02)
    model.head.weight.normal_(std=0.02)
    for mod in model.modules():
        if isinstance(mod, qauto.FrozenQuantLinear):
            if mod.quant_type == "fp4":
                mod.weight.view(torch.uint8).random_(0, 256)
                if hasattr(torch, "float8_e8m0fnu") and mod.scale.dtype == torch.float8_e8m0fnu:
                    # E8M0 code 121 = 2^-6 (~0.0156) keeps SwiGLU activations bounded and finite.
                    mod.scale.view(torch.uint8).fill_(121)
                else:
                    mod.scale.fill_(2.0**-6)
            elif mod.quant_type == "fp8":
                # Keep random FP8 bytes in safe finite range (exponent <= 12, small magnitude).
                raw = torch.randn(mod.weight.shape, device=mod.weight.device, dtype=torch.bfloat16) * 0.5
                mod.weight.copy_(raw.to(torch.float8_e4m3fn))
                if hasattr(torch, "float8_e8m0fnu") and mod.scale.dtype == torch.float8_e8m0fnu:
                    mod.scale.view(torch.uint8).fill_(122)
                else:
                    mod.scale.fill_(2.0**-5)
            else:
                mod.weight.normal_(std=0.02)
        elif isinstance(mod, dsv41_core.DSV41MoE):
            mod.fast_gpu_init_weights()
        elif isinstance(mod, dsv41_core.DSV41Gate):
            mod.weight.normal_(std=0.02)
            mod.bias.zero_()
        elif isinstance(mod, dsv41_core.DSV41Block):
            mod.hc_attn_fn.normal_(std=0.01)
            mod.hc_ffn_fn.normal_(std=0.01)
            mod.hc_attn_base.zero_()
            mod.hc_ffn_base.zero_()
            mod.hc_attn_scale.fill_(0.1)
            mod.hc_ffn_scale.fill_(0.1)
        elif isinstance(mod, dsv41_core.DSparkMarkovHead):
            mod.embed.weight.normal_(std=0.02)
            mod.head.weight.normal_(std=0.02)
        elif isinstance(mod, dsv41_core.DSparkConfidenceHead):
            mod.proj.weight.normal_(std=0.02)
        elif isinstance(mod, qauto.RowSelectiveLoRALinear):
            mod.lora_B.normal_(std=0.01)


def run_kernel_microbench(device: torch.device) -> list[dict[str, Any]]:
    """Benchmark fused Triton vs eager FP8/MXFP4 dequant + forward/backward dX on representative DSV4.1 shapes."""
    if device.type != "cuda":
        return []
    rows: list[dict[str, Any]] = []
    shapes = [
        ("fp8_wo_b_tp2", "fp8", 5120, 4096, 256),
        ("fp8_wq_b_tp2", "fp8", 16384, 1280, 256),
        ("fp4_expert_w1", "fp4", 2304, 5120, 32),
        ("fp4_expert_w2", "fp4", 5120, 2304, 32),
    ]
    prev_triton = os.environ.get("DSV41_DISABLE_TRITON_DEQUANT")
    prev_chunk = os.environ.get("DSV41_DEQUANT_CHUNK_N")
    try:
        for name, kind, n, k, m in shapes:
            w_ref = torch.randn(n, k, device=device, dtype=torch.float32) * 0.1
            if kind == "fp8":
                q, s = qauto.quantize_fp8_e8m0(w_ref, block_size=32)
                fn_cls = qauto.FrozenFP8LinearFn
            else:
                q, s = qauto.quantize_mxfp4_e8m0(w_ref, block_size=32)
                fn_cls = qauto.FrozenMXFP4LinearFn
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(m, n, device=device, dtype=torch.bfloat16)

            def _time_pair(use_triton: bool, use_native: bool, chunk_out: int) -> tuple[float, float, str]:
                os.environ["DSV41_DISABLE_TRITON_DEQUANT"] = "0" if use_triton else "1"
                try:
                    for _ in range(5):
                        x.grad = None
                        y = fn_cls.apply(x, q, s, 32, None, use_native, chunk_out)
                        y.backward(dy)
                    torch.cuda.synchronize(device)
                    reps = 40
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        with torch.no_grad():
                            fn_cls.apply(x, q, s, 32, None, use_native, chunk_out)
                    torch.cuda.synchronize(device)
                    fwd_us = (time.perf_counter() - t0) * 1e6 / reps

                    t1 = time.perf_counter()
                    for _ in range(reps):
                        x.grad = None
                        y = fn_cls.apply(x, q, s, 32, None, use_native, chunk_out)
                        y.backward(dy)
                    torch.cuda.synchronize(device)
                    fb_us = (time.perf_counter() - t1) * 1e6 / reps
                    return fwd_us, max(0.0, fb_us - fwd_us), "ok"
                except Exception as exc:
                    return -1.0, -1.0, f"err:{type(exc).__name__}"

            f_tri, b_tri, st_tri = _time_pair(True, False, 16384)
            f_eag, b_eag, st_eag = _time_pair(False, False, 2048)
            f_nat, b_nat, st_nat = _time_pair(True, True, 16384)

            bytes_w = q.numel() * q.element_size() + s.numel() * s.element_size()
            bytes_bf16 = n * k * 2
            bw_tb_s = ((bytes_w + bytes_bf16) / (b_tri * 1e-6)) / 1e12 if b_tri > 0 else 0.0
            rows.append(
                {
                    "kernel": name,
                    "shape": f"M={m},N={n},K={k}",
                    "triton_fwd_us": round(f_tri, 1),
                    "triton_bwd_us": round(b_tri, 1),
                    "eager_bwd_us": round(b_eag, 1),
                    "bwd_speedup": round(b_eag / b_tri, 2) if (b_tri > 0 and b_eag > 0) else 0.0,
                    "native_fwd_us": round(f_nat, 1),
                    "eff_bwd_tb_s": round(bw_tb_s, 2),
                    "status": f"tri={st_tri},nat={st_nat}",
                }
            )
    finally:
        if prev_triton is None:
            os.environ.pop("DSV41_DISABLE_TRITON_DEQUANT", None)
        else:
            os.environ["DSV41_DISABLE_TRITON_DEQUANT"] = prev_triton
        if prev_chunk is None:
            os.environ.pop("DSV41_DEQUANT_CHUNK_N", None)
        else:
            os.environ["DSV41_DEQUANT_CHUNK_N"] = prev_chunk
    return rows


def _make_synthetic_batch(
    seqs_per_mb: int,
    seq_len: int,
    windows_per_seq: int,
    vocab_size: int,
    reach: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(3, vocab_size - 4, (seqs_per_mb, seq_len), generator=g, dtype=torch.long)
    lo = max(16, seq_len // 4)
    hi = max(lo + 1, seq_len - reach - 2)
    step = max(1, (hi - lo) // max(1, windows_per_seq))
    anc = torch.arange(lo, lo + windows_per_seq * step, step, dtype=torch.long)[:windows_per_seq]
    anc = anc.clamp_max(seq_len - reach - 1)
    anchors = anc.unsqueeze(0).expand(seqs_per_mb, -1).contiguous()
    lengths = torch.full((seqs_per_mb,), seq_len, dtype=torch.long)
    return {"input_ids": input_ids, "anchors": anchors, "lengths": lengths}


def run_step_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    if torch.cuda.is_available() and args.device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if args.compile:
        dsv41_core.enable_compiled_hot_ops()

    mesh = dsv41_core.ProcessMesh.setup(args.tp_size, args.device)
    use_stage1 = args.stage == "stage1"
    cfg = _make_benchmark_config(
        n_layers=args.n_layers,
        n_mtp_layers=3 if use_stage1 else 0,
        max_seq_len=max(args.seq_len + 64, 512),
        tiny=args.tiny,
        with_engram=args.with_engram,
        model_dir=args.model_dir,
    )
    model = dsv41_core.DSV41Model(
        cfg,
        mesh,
        build_backbone=True,
        build_mtp=use_stage1,
        backbone_lora_targets=None if use_stage1 else st2.LORA_TARGET_PRESETS[args.lora_target_set],
        mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS if use_stage1 else None,
        lora_rank=args.lora_rank,
        lora_alpha=float(args.lora_rank * 2),
        train_mtp_heads=use_stage1,
        enable_global_kv_tap=(use_stage1 and args.enable_global_kv_tap),
        use_native_kernels=not args.no_native_kernels,
    )
    t_init = time.perf_counter()
    if args.model_dir:
        dsv41_core.load_dsv41_hf_checkpoint(model, args.model_dir, mtp_only=False)
    else:
        fast_gpu_init_for_bench(model, seed=123 + mesh.global_rank)
    init_s = time.perf_counter() - t_init

    all_params, rep_params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(all_params, lr=1e-4, fused=(mesh.device.type == "cuda"))

    ckpt_list = [int(x) for x in str(args.checkpoint_every).split(",") if x.strip() != ""]
    mb_list = [int(x) for x in str(args.seqs_per_microbatch).split(",") if x.strip() != ""]

    layer_scale = 1.0 if (args.tiny or args.model_dir or cfg.n_layers == 40) else (40.0 / float(cfg.n_layers))
    target_blocks_per_step = 512 if use_stage1 else 1024
    target_steps = 15000 if use_stage1 else 25000

    results: list[dict[str, Any]] = []
    if mesh.is_main:
        dev_name = torch.cuda.get_device_name(mesh.device) if mesh.device.type == "cuda" else "CPU"
        tot_gib = (
            torch.cuda.get_device_properties(mesh.device).total_memory / (1024**3)
            if mesh.device.type == "cuda"
            else 0.0
        )
        print(
            f"[BENCH] stage={args.stage} mesh=DP{mesh.dp_size}xTP{mesh.tp_size} "
            f"device={dev_name} ({tot_gib:.1f} GiB) layers={cfg.n_layers} "
            f"(scale_to_40L={layer_scale:.2f}x) block_len={args.block_len} "
            f"routing={args.draft_routing_mode} init={init_s:.2f}s",
            flush=True,
        )

    for ckpt_every in ckpt_list:
        for seqs_mb in mb_list:
            if mesh.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(mesh.device)
                torch.cuda.synchronize(mesh.device)

            batch = _make_synthetic_batch(
                seqs_per_mb=seqs_mb,
                seq_len=args.seq_len,
                windows_per_seq=args.windows_per_seq,
                vocab_size=cfg.vocab_size,
                reach=args.passes * args.block_len + 2,
                seed=777 + mesh.dp_rank,
            )

            try:
                if use_stage1:
                    s1_cfg = st1.Stage1TrainConfig(
                        tp_size=mesh.tp_size,
                        block_len=args.block_len,
                        passes=args.passes,
                        windows_per_seq=args.windows_per_seq,
                        seqs_per_microbatch=seqs_mb,
                        enable_global_kv_tap=args.enable_global_kv_tap,
                        use_checkpointing=(ckpt_every > 0),
                        use_native_kernels=not args.no_native_kernels,
                    )

                    def _one_micro():
                        _, m = st1.stage1_live_forward_step(model, batch, s1_cfg, backward_per_pass=True)
                        return m["units"]

                else:
                    s2_cfg = st2.Stage2TrainConfig(
                        tp_size=mesh.tp_size,
                        block_len=args.block_len,
                        passes=args.passes,
                        windows_per_seq=args.windows_per_seq,
                        draft_routing_mode=args.draft_routing_mode,
                        draft_topk=args.draft_topk,
                        seqs_per_microbatch=seqs_mb,
                        checkpoint_every=ckpt_every,
                        use_checkpointing=(ckpt_every > 0),
                        use_native_kernels=not args.no_native_kernels,
                    )

                    def _one_micro():
                        _, m = st2.stage2_onepass_forward_step(model, batch, s2_cfg, backward_per_pass=True)
                        return m["units"]

                # Warmup microbatch
                optimizer.zero_grad(set_to_none=True)
                _one_micro()
                optimizer.zero_grad(set_to_none=True)
                if mesh.device.type == "cuda":
                    torch.cuda.synchronize(mesh.device)
                if dist.is_initialized():
                    dist.barrier()

                # Timed iterations
                t0 = time.perf_counter()
                units_acc = 0.0
                for _ in range(args.iters):
                    units_acc += _one_micro()
                global_units = mesh.sync_dp_grads_and_scale(all_params, units_acc)
                mesh.sync_replicated_grads_tp(rep_params)
                mesh.clip_grad_norm_tp(all_params, rep_params, 1.0)
                optimizer.step()
                if mesh.device.type == "cuda":
                    torch.cuda.synchronize(mesh.device)
                if dist.is_initialized():
                    dist.barrier()
                elapsed = time.perf_counter() - t0

                micro_s = (elapsed / args.iters) * layer_scale
                blocks_per_micro_global = mesh.dp_size * seqs_mb * args.windows_per_seq
                grad_accum_eq = max(1, target_blocks_per_step // blocks_per_micro_global)
                step_s = micro_s * grad_accum_eq
                blocks_per_s = target_blocks_per_step / max(step_s, 1e-6)
                est_hours = (step_s * target_steps) / 3600.0
                peak_gib = (
                    torch.cuda.max_memory_allocated(mesh.device) / (1024**3)
                    if mesh.device.type == "cuda"
                    else 0.0
                )
                total_gib = (
                    torch.cuda.get_device_properties(mesh.device).total_memory / (1024**3)
                    if mesh.device.type == "cuda"
                    else 0.0
                )
                row = {
                    "stage": args.stage,
                    "topology": f"DP{mesh.dp_size}xTP{mesh.tp_size}",
                    "block_len": args.block_len,
                    "routing": args.draft_routing_mode if not use_stage1 else "dspark_mtp",
                    "ckpt_every": ckpt_every,
                    "seqs_per_mb": seqs_mb,
                    "grad_accum_eq": grad_accum_eq,
                    "micro_s_40L": round(micro_s, 3),
                    "step_s_40L": round(step_s, 2),
                    "blocks_per_s": round(blocks_per_s, 1),
                    "peak_hbm_gib": round(peak_gib, 2),
                    "free_hbm_gib": round(max(0.0, total_gib - peak_gib), 2),
                    "est_run_hours": round(est_hours, 2),
                    "status": "OK",
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row = {
                    "stage": args.stage,
                    "topology": f"DP{mesh.dp_size}xTP{mesh.tp_size}",
                    "block_len": args.block_len,
                    "routing": args.draft_routing_mode if not use_stage1 else "dspark_mtp",
                    "ckpt_every": ckpt_every,
                    "seqs_per_mb": seqs_mb,
                    "status": "OOM",
                }
            results.append(row)
            if mesh.is_main:
                print(json.dumps(row), flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()
    return results


def run_sweep_driver(args: argparse.Namespace) -> None:
    """Run kernel microbench + back-to-back 8x B300 DP4xTP2 vs DP2xTP4 comparison in ~30s."""
    nproc = args.nproc if args.nproc > 0 else max(1, torch.cuda.device_count())
    torchrun = args.torchrun or shutil.which("torchrun") or "torchrun"

    if torch.cuda.is_available() and args.device != "cpu":
        print("=== [1/3] SM103 FP8 & MXFP4 Autograd Kernel Microbenchmark ===", flush=True)
        k_rows = run_kernel_microbench(torch.device("cuda:0"))
        for r in k_rows:
            print(json.dumps(r), flush=True)

    configs = []
    if nproc >= 4 and nproc % 4 == 0:
        configs.append(("DP4xTP2", 2, "0,2", "2,4"))
        configs.append(("DP2xTP4", 4, "0,4", "4,8"))
    elif nproc >= 2 and nproc % 2 == 0:
        configs.append((f"DP{nproc // 2}xTP2", 2, "0,2", "2"))
    else:
        configs.append(("DP1xTP1", 1, "0,1", "1,2"))

    for idx, (label, tp, ckpts, mbs) in enumerate(configs, start=2):
        print(f"\n=== [{idx}/{len(configs) + 1}] {label} ({nproc} GPUs, stage={args.stage}) ===", flush=True)
        cmd = [
            torchrun,
            "--standalone",
            f"--nproc_per_node={nproc}",
            str(Path(__file__).resolve()),
            "--mode",
            "step",
            "--stage",
            args.stage,
            "--tp-size",
            str(tp),
            "--n-layers",
            str(args.n_layers),
            "--seq-len",
            str(args.seq_len),
            "--block-len",
            str(args.block_len),
            "--windows-per-seq",
            str(args.windows_per_seq),
            "--passes",
            str(args.passes),
            "--draft-routing-mode",
            args.draft_routing_mode,
            "--draft-topk",
            str(args.draft_topk),
            "--checkpoint-every",
            ckpts,
            "--seqs-per-microbatch",
            mbs,
            "--iters",
            str(args.iters),
        ]
        if args.tiny:
            cmd.append("--tiny")
        if args.model_dir:
            cmd.extend(["--model-dir", args.model_dir])
        if args.no_native_kernels:
            cmd.append("--no-native-kernels")
        if args.compile:
            cmd.append("--compile")
        if args.enable_global_kv_tap:
            cmd.append("--enable-global-kv-tap")
        subprocess.run(cmd, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["kernels", "step", "all"], default="all")
    ap.add_argument("--sweep-driver", action="store_true", help="Launch kernel bench + DP4xTP2 vs DP2xTP4 torchrun sweep.")
    ap.add_argument("--torchrun", default=None)
    ap.add_argument("--nproc", type=int, default=0, help="GPUs for --sweep-driver (0 = auto all visible GPUs).")
    ap.add_argument("--stage", choices=["stage2", "stage1"], default="stage2")
    ap.add_argument("--model-dir", default=None, help="Optional real DeepSeek-V4.1 checkpoint dir (default: fast GPU synthetic).")
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--n-layers", type=int, default=4, help="Layers for synthetic bench (4 -> ~10s init, linearly scaled to 40L; set 40 for full HBM).")
    ap.add_argument("--tiny", action="store_true", help="Use tiny synthetic dim=64 config for quick smoke verification.")
    ap.add_argument("--with-engram", action="store_true")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--block-len", type=int, default=8)
    ap.add_argument("--windows-per-seq", type=int, default=8)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument(
        "--draft-routing-mode",
        choices=["verifier_pool", "shared_topk", "pvd_truncated", "none"],
        default="verifier_pool",
    )
    ap.add_argument("--draft-topk", type=int, default=6)
    ap.add_argument("--lora-target-set", choices=list(st2.LORA_TARGET_PRESETS), default="full_mla")
    ap.add_argument("--lora-rank", type=int, default=256)
    ap.add_argument("--enable-global-kv-tap", action="store_true")
    ap.add_argument("--checkpoint-every", default="0,2", help="Comma-separated checkpoint_every values to time (e.g. 0,2,4).")
    ap.add_argument("--seqs-per-microbatch", default="2,4", help="Comma-separated microbatch sizes to time.")
    ap.add_argument("--iters", type=int, default=2, help="Timed microbatch iterations per point.")
    ap.add_argument("--no-native-kernels", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.sweep_driver:
        run_sweep_driver(args)
        return
    if args.mode in ("kernels", "all"):
        dev = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if int(os.environ.get("RANK", "0")) == 0 and dev.type == "cuda":
            for r in run_kernel_microbench(dev):
                print(json.dumps(r), flush=True)
    if args.mode in ("step", "all"):
        run_step_benchmark(args)


if __name__ == "__main__":
    main()
