# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA verification and microbenchmarks for DeepSeek-V4.1 DSpark optimizations.

Covers:
1. ``PreparedGlobalKVTap`` pre-slice invariance, vectorized BF16x2 gather-dequantization,
   ``b12x`` BF16 ``compressed_sparse_mla`` (``decode`` and ``extend`` + ``q_angles``) parity,
   edge cases, CUDA graph replay, and Heliopause AOT compile/serialize/reload.
2. ``PreparedDraft`` final-layer (``mtp.2``) FFN + AllReduce row slicing to ``logit_slice``,
   ``backbone`` reuse, ``use_global_kv_tap`` toggle, and shared-weight ``block_size=7`` vs ``8``.
3. ``PreparedContext.start_prepare`` + ``commit_prepared(..., accepted_path=...)`` 0-ULP
   bit-exact parity against serial tree commits under eager execution and CUDA graph replay.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.dspark import PreparedContext
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.rotary import CompressedRotary as Rotary
from hyperflare_recipes.recipes.deepseek41.decoder import DraftScratch
from hyperflare_recipes.recipes.deepseek41.dspark import (
    GlobalKVIndexState,
    PreparedDraft,
    PreparedGlobalKVTap,
    dequantize_dsv41_global_kv_cpu,
)
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool, PAGE_TOKENS
from hyperflare_recipes.recipes.deepseek41.solospec_weights import GlobalKVTapWeights
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    DeepSeekWeightLoader,
    ModelConfig,
)
from ignition.preparation.aot import aot_forward
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
SKIP_BENCH = os.environ.get("FLARE_OPT_SKIP_BENCH") == "1"
REAL_CKPT = Path(os.environ.get("LOCALSPARK_BASE_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))

pytestmark = pytest.mark.skipif(
    not RUN_CUDA, reason="set FLARE_RUN_CUDA_TESTS=1 with an explicitly assigned CUDA device"
)


def _require_real_ckpt() -> Path:
    if not (REAL_CKPT / "model.safetensors.index.json").is_file():
        pytest.skip(f"DeepSeek-V4.1 checkpoint not found at {REAL_CKPT}")
    return REAL_CKPT


def _build_metadata(
    *,
    token_ids: torch.Tensor,
    positions: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    page_table: torch.Tensor,
    max_query_tokens: int,
    sample_indices: torch.Tensor | None = None,
    live_counts: torch.Tensor | None = None,
) -> Metadata:
    device = token_ids.device
    batch = int(starts.numel())
    total = int(positions.numel())
    width = total // batch
    qsl = torch.arange(0, total + 1, width, dtype=torch.int32, device=device)
    requests = (
        torch.arange(batch, dtype=torch.int32, device=device)[:, None]
        .expand(batch, width)
        .reshape(-1)
        .contiguous()
    )
    token_page_table = (
        page_table.unsqueeze(1).expand(batch, width, page_table.shape[1]).reshape(total, -1).contiguous()
    )
    if live_counts is None:
        live_counts = torch.tensor([total, batch], dtype=torch.int32, device=device)
    if sample_indices is None:
        sample_indices = torch.arange(total, dtype=torch.int64, device=device)
    return Metadata(
        token_ids=token_ids,
        positions=positions,
        requests=requests,
        query_start_loc=qsl,
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        page_table=page_table,
        token_page_table=token_page_table,
        live_counts=live_counts,
        sample_indices=sample_indices,
        max_query_tokens=max_query_tokens,
    )


def _make_tap_weights(
    device: torch.device,
    *,
    dim: int = 5120,
    num_heads: int = 16,
    head_dim: int = 512,
    q_rank: int = 256,
    o_rank: int = 256,
    seed: int = 1234,
) -> GlobalKVTapWeights:
    gen = torch.Generator(device=device).manual_seed(seed)
    tensors = {
        "mtp.2.global_kv_tap.in_norm.weight": torch.ones((dim,), dtype=torch.bfloat16, device=device),
        "mtp.2.global_kv_tap.q_down.weight": (
            torch.randn((q_rank, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
        ),
        "mtp.2.global_kv_tap.q_norm.weight": torch.ones((q_rank,), dtype=torch.bfloat16, device=device),
        "mtp.2.global_kv_tap.q_up.weight": (
            torch.randn((num_heads * head_dim, q_rank), dtype=torch.bfloat16, device=device, generator=gen) * 0.03
        ),
        "mtp.2.global_kv_tap.attn_sink": (
            torch.randn((num_heads,), dtype=torch.float32, device=device, generator=gen) * 0.4
        ),
        "mtp.2.global_kv_tap.o_down.weight": (
            torch.randn((o_rank, num_heads * head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
        ),
        "mtp.2.global_kv_tap.o_up.weight": (
            torch.randn((dim, o_rank), dtype=torch.bfloat16, device=device, generator=gen) * 0.03
        ),
    }
    return GlobalKVTapWeights.from_tensors(tensors, device=device)


def _seed_nvfp4_latent_pages(
    num_pages: int,
    device: torch.device,
    *,
    page_size: int = PAGE_TOKENS,
    seed: int = 2026,
) -> torch.Tensor:
    """Create finite packed 288-byte DeepSeek-V4.1 NVFP4 latent pages."""
    from b12x.attention._shared.mla.compressed_reference import pack_deepseek_v41_cache_reference

    gen = torch.Generator(device=device).manual_seed(seed)
    vals = torch.randn((num_pages * page_size, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.3
    return pack_deepseek_v41_cache_reference(vals, page_size=page_size, cache_kind="indexed").contiguous()


def _tap_fp32_reference(
    weights: GlobalKVTapWeights,
    rotary: Rotary,
    hidden: torch.Tensor,
    *,
    positions: torch.Tensor,
    kv: torch.Tensor,
    kv_valid: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """FP32 reference implementation of GlobalKVTap cross-attention."""
    batch, k_sel = int(kv.shape[0]), int(kv.shape[1])
    total_rows = int(hidden.shape[0])
    m_len = total_rows // batch
    h = weights.num_heads
    d = weights.head_dim

    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()

    def _rope(t: torch.Tensor, pos: torch.Tensor, inv: bool) -> torch.Tensor:
        out = t.clone()
        ang = pos.clamp_min(0).float()[:, None] * rotary.frequencies[True].float()[None, :]
        cos = torch.cos(ang)[:, None, :]
        sin = torch.sin(ang)[:, None, :] * (-1.0 if inv else 1.0)
        r = out[..., -64:]
        a, b = r[..., 0::2], r[..., 1::2]
        out[..., -64:] = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
        return out

    x_norm = _rms(hidden, weights.in_norm)
    q_low = _rms(F.linear(x_norm, weights.q_down.float()), weights.q_norm)
    q = F.linear(q_low, weights.q_up.float()).view(total_rows, h, d)
    q = _rope(q, positions, inv=False).view(batch, m_len, h, d)

    kv_f = kv.float()
    scores = torch.einsum("bmhd,bkd->bmhk", q, kv_f) * (d ** -0.5)
    live_q = positions.view(batch, m_len) >= 0
    vk = kv_valid.bool()[:, None, :] & live_q[:, :, None]
    scores = scores.masked_fill(~vk.unsqueeze(2), -float("inf"))
    sink = weights.attn_sink.float().view(1, 1, h, 1).expand(batch, m_len, h, 1)
    probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :k_sel]
    attended = torch.einsum("bmhk,bkd->bmhd", probs, kv_f).reshape(total_rows, h, d)
    attended = _rope(attended, positions, inv=True)
    o_low = F.linear(attended.reshape(total_rows, h * d), weights.o_down.float())
    delta = F.linear(o_low, weights.o_up.float())
    live_flat = (positions >= 0).unsqueeze(-1)
    return torch.where(live_flat, delta, torch.zeros_like(delta))


def _bench_cuda_graph_us(
    fn,
    *,
    warmup: int = 15,
    iters: int = 120,
    cold_l2: bool = False,
    session=None,
) -> float:
    """Measure median per-replay CUDA graph latency in microseconds (warm or flushed L2)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    if session is not None:
        with session.capture(), torch.cuda.graph(g):
            fn()
    else:
        with torch.cuda.graph(g):
            fn()
    torch.cuda.synchronize()

    l2_flush = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device="cuda:0") if cold_l2 else None
    times_us = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    try:
        for _ in range(iters):
            if l2_flush is not None:
                l2_flush.zero_()
            start_ev.record()
            g.replay()
            end_ev.record()
            end_ev.synchronize()
            times_us.append(start_ev.elapsed_time(end_ev) * 1000.0)
    finally:
        g.reset()
        del l2_flush
    times_us.sort()
    return times_us[len(times_us) // 2]


class _AOTTapModule:
    def __init__(self, tap, hidden, positions, starts, page_table, selected_indices, out):
        self.tap = tap
        self.hidden = hidden
        self.positions = positions
        self.starts = starts
        self.page_table = page_table
        self.selected_indices = selected_indices
        self.out = out

    def __call__(self):
        self.out.copy_(
            self.tap(
                self.hidden,
                positions=self.positions,
                starts=self.starts,
                page_table=self.page_table,
                selected_indices=self.selected_indices,
            )
        )


# ---------------------------------------------------------------------------
# 1. GlobalKVTap: Pre-Slice + b12x BF16 MLA (decode & extend+q_angles) + AOT
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_global_kv_tap_b12x_parity_edge_cases_aot_and_bench(tmp_path):
    ckpt = _require_real_ckpt()
    device = torch.device("cuda:0")
    cfg = ModelConfig.load(inspect_indexed_checkpoint(ckpt).metadata_path)
    rotary = Rotary(cfg, device)
    eps = float(cfg.text["rms_norm_eps"])
    weights = _make_tap_weights(device)
    latent_page = _seed_nvfp4_latent_pages(num_pages=16, device=device)

    # 1A. Verify vectorized BF16x2 Triton gather-dequantization matches CPU reference to 0.0 ULP,
    #     and verify pre-slice is 0.0 ULP bit-identical on retained rows.
    tap_triton = PreparedGlobalKVTap(weights, latent_page, rotary, eps=eps)
    batch_ps, block_ps = 2, 8
    gen = torch.Generator(device=device).manual_seed(91)
    hidden_ps = torch.randn((batch_ps * block_ps, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
    pos_ps = torch.arange(300, 300 + block_ps, dtype=torch.int64, device=device)[None, :].expand(batch_ps, block_ps).reshape(-1).contiguous()
    starts_ps = torch.tensor([600, 512], dtype=torch.int64, device=device)
    pt_ps = torch.arange(8, dtype=torch.int32, device=device)[None, :].expand(batch_ps, 8).contiguous()
    sel_ps = torch.full((batch_ps, 512), -1, dtype=torch.int32, device=device)
    sel_ps[0, :300] = torch.arange(0, 600, 2, dtype=torch.int32, device=device)
    sel_ps[0, 100:110] = -1  # mid-array -1 sentinel gap
    sel_ps[1, :256] = torch.arange(0, 512, 2, dtype=torch.int32, device=device)
    sel_ps[1, 256:280] = 999  # >= committed -> masked

    out_full_triton = tap_triton(
        hidden_ps, positions=pos_ps, starts=starts_ps, page_table=pt_ps, selected_indices=sel_ps
    )
    cpu_kv, cpu_valid = dequantize_dsv41_global_kv_cpu(
        latent_page.cpu(), pt_ps.cpu(), sel_ps.cpu(), starts_ps.cpu()
    )
    out_deq_ref = tap_triton.forward_with_dequantized_kv(
        hidden_ps, positions=pos_ps, kv=cpu_kv.to(device), kv_valid=cpu_valid.to(device)
    )
    assert float((out_full_triton - out_deq_ref).abs().max().item()) == 0.0, (
        "Vectorized BF16x2 gather-dequant diverged from CPU reference!"
    )

    # Pre-slice rows [:, 1:5] before GlobalKVTap:
    # - Mathematically row-independent: 0.0 ULP bit-exact on CPU, and <= 1 BF16 ULP on CUDA cuBLAS
    #   (cuBLAS GEMM tile/split-K selection depends on M=8 vs M=16).
    h_slice = hidden_ps.view(batch_ps, block_ps, 5120)[:, 1:5].reshape(-1, 5120).contiguous()
    p_slice = pos_ps.view(batch_ps, block_ps)[:, 1:5].reshape(-1).contiguous()
    out_slice_triton = tap_triton(
        h_slice, positions=p_slice, starts=starts_ps, page_table=pt_ps, selected_indices=sel_ps
    )
    expected_slice = out_full_triton.view(batch_ps, block_ps, 5120)[:, 1:5].reshape(-1, 5120)
    preslice_max = float((out_slice_triton - expected_slice).abs().max().item())
    preslice_rel = float(
        ((out_slice_triton - expected_slice).float().norm() / expected_slice.float().norm().clamp_min(1e-6)).item()
    )
    print(f"[PARITY] GlobalKVTap pre-slice CUDA (M=16 -> M=8): max_abs={preslice_max:.6f}, rel_err={preslice_rel:.6f}")
    assert preslice_max <= 1e-3 and preslice_rel <= 1e-3

    # Verify exact 0.0 ULP bit-identity on CPU (deterministic row-by-row matmul).
    tap_cpu = PreparedGlobalKVTap(
        GlobalKVTapWeights.from_tensors(
            {
                "mtp.2.global_kv_tap.in_norm.weight": weights.in_norm.cpu(),
                "mtp.2.global_kv_tap.q_down.weight": weights.q_down.cpu(),
                "mtp.2.global_kv_tap.q_norm.weight": weights.q_norm.cpu(),
                "mtp.2.global_kv_tap.q_up.weight": weights.q_up.cpu(),
                "mtp.2.global_kv_tap.attn_sink": weights.attn_sink.cpu(),
                "mtp.2.global_kv_tap.o_down.weight": weights.o_down.cpu(),
                "mtp.2.global_kv_tap.o_up.weight": weights.o_up.cpu(),
            },
            device="cpu",
        ),
        latent_page.cpu(),
        Rotary(cfg, torch.device("cpu")),
        eps=eps,
    )
    cpu_full = tap_cpu(
        hidden_ps.cpu(), positions=pos_ps.cpu(), starts=starts_ps.cpu(), page_table=pt_ps.cpu(), selected_indices=sel_ps.cpu()
    )
    cpu_slice = tap_cpu(
        h_slice.cpu(), positions=p_slice.cpu(), starts=starts_ps.cpu(), page_table=pt_ps.cpu(), selected_indices=sel_ps.cpu()
    )
    assert torch.equal(cpu_slice, cpu_full.view(batch_ps, block_ps, 5120)[:, 1:5].reshape(-1, 5120))

    # 1B. Prepare b12x BF16 compressed_sparse_mla across decode (T < 48) and extend+q_angles (T >= 48) shapes!
    arena = ScratchArena(device, overlap=False)
    shapes = [
        (1, 4, False),   # B=1 W=5 pre-sliced (decode, swa_width=0)
        (1, 8, False),   # B=1 W=8 full (decode, swa_width=0)
        (2, 4, False),   # B=2 slice=(1,5) (decode, swa_width=0)
        (64, 3, True),   # B=64 eff_drafts=3 pre-sliced (extend, swa_width=1, q_angles)
        (64, 7, True),   # B=64 block=7 full (extend, swa_width=1, q_angles)
    ]
    taps_b12x: dict[tuple[int, int], PreparedGlobalKVTap] = {}
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-global-kv-tap-opt",
        workload_schema="deepseek41-global-kv-tap-opt",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        for batch, m_len, expect_extend in shapes:
            tap = PreparedGlobalKVTap(
                weights,
                latent_page,
                rotary,
                eps=eps,
                session=session,
                name=f"tap_b{batch}_m{m_len}",
                workspace=arena,
                max_rows=batch * m_len,
                k_sel=512,
                mla_compute_mode="bf16",
            )
            assert tap._mla is not None
            assert tap._mla_fused_q_rope is expect_extend
            taps_b12x[(batch, m_len)] = tap
        session.tune(show_progress=False)

    # Numerical parity + edge cases on every shape!
    for batch, m_len, _ in shapes:
        total = batch * m_len
        h_in = torch.randn((total, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
        pos_in = (
            torch.arange(400, 400 + m_len, dtype=torch.int64, device=device)[None, :]
            .expand(batch, m_len)
            .reshape(-1)
            .clone()
        )
        starts_in = torch.full((batch,), 800, dtype=torch.int64, device=device)
        pt_in = torch.arange(16, dtype=torch.int32, device=device)[None, :].expand(batch, 16).clone()
        sel_in = torch.arange(512, dtype=torch.int32, device=device)[None, :].expand(batch, 512).clone()
        # Inject realistic edge cases on request 0 (and last request when batch > 1):
        sel_in[0, 50:64] = -1          # mid-array -1 sentinels
        sel_in[0, 480:500] = 1500      # >= committed
        pt_in[0, 15] = -1              # unmapped page table slot
        pos_in[m_len - 1] = -1         # inactive query row
        if batch > 1:
            starts_in[-1] = 0          # completely empty sequence (zero valid KV)

        tap = taps_b12x[(batch, m_len)]
        out_b12x = tap(h_in, positions=pos_in, starts=starts_in, page_table=pt_in, selected_indices=sel_in)
        out_tri = tap_triton(h_in, positions=pos_in, starts=starts_in, page_table=pt_in, selected_indices=sel_in)

        assert bool(torch.isfinite(out_b12x).all()), f"Non-finite output for B={batch} M={m_len}"
        # Inactive row & empty-sequence rows MUST be exact 0.0!
        assert float(out_b12x[m_len - 1].abs().max().item()) == 0.0
        if batch > 1:
            assert float(out_b12x[-m_len:].abs().max().item()) == 0.0

        max_abs = float((out_b12x - out_tri).abs().max().item())
        rel_err = float(
            ((out_b12x - out_tri).float().norm() / out_tri.float().norm().clamp_min(1e-6)).item()
        )
        print(
            f"[PARITY] GlobalKVTap b12x vs Triton (B={batch}, M={m_len}, extend={tap._mla_fused_q_rope}): "
            f"max_abs={max_abs:.6f}, rel_err={rel_err:.6f}"
        )
        assert max_abs < 5e-3, f"max_abs={max_abs} >= 5e-3 for B={batch}, M={m_len}"
        # Both paths round BF16 outputs (~2^-8 = 3.9e-3 per-ULP); b12x keeps QK^T & softmax in FP32
        # whereas Triton rounds scores/probs to BF16, so pair difference is <= ~1.5 BF16 ULPs.
        assert rel_err < 6e-3, f"rel_err={rel_err} >= 6e-3 for B={batch}, M={m_len}"

        # Also compare directly against FP32 reference for small batch shapes (avoid slow CPU loop at B=64).
        if batch <= 2:
            c_kv, c_val = dequantize_dsv41_global_kv_cpu(
                latent_page.cpu(), pt_in.cpu(), sel_in.cpu(), starts_in.cpu()
            )
            ref_fp32 = _tap_fp32_reference(
                weights, rotary, h_in, positions=pos_in, kv=c_kv.to(device), kv_valid=c_val.to(device), eps=eps
            )
            fp32_max_b12x = float((out_b12x.float() - ref_fp32).abs().max().item())
            fp32_rel_b12x = float(
                ((out_b12x.float() - ref_fp32).norm() / ref_fp32.norm().clamp_min(1e-6)).item()
            )
            fp32_rel_tri = float(
                ((out_tri.float() - ref_fp32).norm() / ref_fp32.norm().clamp_min(1e-6)).item()
            )
            print(
                f"[PARITY] vs FP32 ref (B={batch}, M={m_len}): b12x_max={fp32_max_b12x:.6f}, "
                f"b12x_rel={fp32_rel_b12x:.6f}, triton_rel={fp32_rel_tri:.6f}"
            )
            assert fp32_max_b12x < 5e-3
            assert fp32_rel_b12x <= max(2e-3, fp32_rel_tri * 1.25)

    # 1C. Verify Heliopause AOT compile -> serialize -> reload -> CUDA graph replay for BOTH
    #     decode (swa_width=0, B=1 M=4) and extend+q_angles (swa_width=1, B=64 M=3)!
    for batch, m_len in ((1, 4), (64, 3)):
        tap = taps_b12x[(batch, m_len)]
        total = batch * m_len
        h_in = torch.randn((total, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
        pos_in = (
            torch.arange(500, 500 + m_len, dtype=torch.int64, device=device)[None, :]
            .expand(batch, m_len)
            .reshape(-1)
            .contiguous()
        )
        starts_in = torch.full((batch,), 800, dtype=torch.int64, device=device)
        pt_in = torch.arange(16, dtype=torch.int32, device=device)[None, :].expand(batch, 16).contiguous()
        sel_in = torch.arange(512, dtype=torch.int32, device=device)[None, :].expand(batch, 512).contiguous()
        out_buf = torch.empty_like(h_in)

        mod = _AOTTapModule(tap, h_in, pos_in, starts_in, pt_in, sel_in, out_buf)
        mod()
        torch.cuda.synchronize()
        eager_ref = out_buf.clone()

        art = tmp_path / f"tap_b{batch}_m{m_len}.bin"
        aot_forward(mod).save_compiled_function(str(art))
        assert art.is_file() and art.stat().st_size > 0
        with art.open("rb") as fh:
            reloaded = torch.compiler.load_compiled_function(fh)
        out_buf.zero_()
        reloaded(mod)
        torch.cuda.synchronize()
        aot_out = out_buf.clone()
        aot_diff = float((aot_out - eager_ref).abs().max().item())
        assert aot_diff <= 2e-3, f"AOT reload diverged for B={batch} M={m_len}: max_abs={aot_diff}"

        # Replay reloaded AOT inside a CUDA graph and assert bit-exact repeatability!
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            reloaded(mod)
        out_buf.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_buf, aot_out), f"AOT CUDA graph replay not bit-exact for B={batch} M={m_len}"
        g.reset()

    # 1D. Benchmark warm-L2 and cold-L2 latency on GPU 3!
    if not SKIP_BENCH:
        print("\n=== GPU 3 GlobalKVTap Benchmarks (Full Tap: Norm + Q + MLA/Attn + O) ===")
        for label, batch, m_len, tap_op in (
            ("B=1  M=8 Triton (baseline W=8)", 1, 8, tap_triton),
            ("B=1  M=8 b12x decode", 1, 8, taps_b12x[(1, 8)]),
            ("B=1  M=4 Triton (pre-slice W=5)", 1, 4, tap_triton),
            ("B=1  M=4 b12x decode (pre-slice W=5)", 1, 4, taps_b12x[(1, 4)]),
            ("B=64 M=7 Triton (baseline block=7)", 64, 7, tap_triton),
            ("B=64 M=7 b12x extend+q_angles", 64, 7, taps_b12x[(64, 7)]),
            ("B=64 M=3 Triton (pre-slice eff_drafts=3)", 64, 3, tap_triton),
            ("B=64 M=3 b12x extend+q_angles (pre-slice)", 64, 3, taps_b12x[(64, 3)]),
        ):
            total = batch * m_len
            h_in = torch.randn((total, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
            pos_in = (
                torch.arange(500, 500 + m_len, dtype=torch.int64, device=device)[None, :]
                .expand(batch, m_len)
                .reshape(-1)
                .contiguous()
            )
            starts_in = torch.full((batch,), 800, dtype=torch.int64, device=device)
            pt_in = torch.arange(16, dtype=torch.int32, device=device)[None, :].expand(batch, 16).contiguous()
            sel_in = torch.arange(512, dtype=torch.int32, device=device)[None, :].expand(batch, 512).contiguous()
            warm_us = _bench_cuda_graph_us(
                lambda: tap_op(h_in, positions=pos_in, starts=starts_in, page_table=pt_in, selected_indices=sel_in),
                cold_l2=False,
            )
            cold_us = _bench_cuda_graph_us(
                lambda: tap_op(h_in, positions=pos_in, starts=starts_in, page_table=pt_in, selected_indices=sel_in),
                cold_l2=True,
                iters=60,
            )
            print(f"  {label:44s}: warm={warm_us:6.2f} us | cold-L2={cold_us:6.2f} us")


# ---------------------------------------------------------------------------
# 2. PreparedDraft: mtp.2 FFN Row-Slicing, Backbone Reuse, Toggle & block_size=7
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_prepared_draft_mtp2_ffn_slice_preslice_tap_and_block7_cuda():
    ckpt = _require_real_ckpt()
    device = torch.device("cuda:0")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    manifest = inspect_indexed_checkpoint(ckpt)
    # Use TP4 rank-0 shard (exact production per-GPU weight shapes) to keep test VRAM < 4 GiB.
    shard = TensorParallelShard(rank=0, world_size=4)
    head_start, head_stop = shard.padded_partition(129280, alignment=64)
    prefixes = ("embed", "mtp.")
    with DeepSeekWeightLoader(manifest, device, shard=shard, prefixes=prefixes, dspark=True) as loader:
        cfg = loader.config
        embed_w = loader.load_tensor("embed.weight")
        # Share embed_w's rank-0 vocabulary slice as BF16 head weight (zero extra VRAM, exact TP4 shape).
        head_w = embed_w[: head_stop - head_start]
        draft_layers = tuple(loader.load_layer(i, draft=True) for i in range(cfg.draft.layers))
        draft_norm = loader.load_tensor(f"mtp.{cfg.draft.layers - 1}.norm.weight")

    tap_weights = _make_tap_weights(device, seed=4242)
    draft_weights = SimpleNamespace(
        layers=draft_layers,
        norm=draft_norm,
        draft_head=None,
        global_kv_tap=tap_weights,
    )
    weights = SimpleNamespace(
        config=cfg,
        shard=shard,
        embedding=embed_w,
        head=head_w,
        draft=draft_weights,
    )

    pool = ContinuationPool.allocate(cfg, slots=66, pages=8, device=device, dspark=True)
    pool.backing.zero_()
    # Seed layer20.latent_page with valid finite NVFP4 records.
    pool.pages["layer20.latent_page"].copy_(_seed_nvfp4_latent_pages(8, device, seed=314))
    idx_state = GlobalKVIndexState.allocate(slots=66, device=device, topk=512)
    idx_state.indices.copy_(torch.arange(512, dtype=torch.int32, device=device)[None, :].expand(66, 512))

    # Helper to build a Metadata + DraftScratch for any (batch, block) shape.
    def _make_draft_inputs(batch: int, block: int):
        tokens = batch * block
        scratch = DraftScratch.allocate(
            tokens, tokens, shard.world_size, device, experts=cfg.draft.experts, top_k=cfg.draft.top_k
        )
        toks = torch.arange(100, 100 + tokens, dtype=torch.int64, device=device) % 10000
        # Draft block queries sit at positions [starts, starts + block).
        pos = (
            torch.arange(400, 400 + block, dtype=torch.int64, device=device)[None, :]
            .expand(batch, block)
            .reshape(-1)
            .contiguous()
        )
        starts = torch.full((batch,), 400, dtype=torch.int64, device=device)
        lengths = torch.full((batch,), block, dtype=torch.int32, device=device)
        srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        pt = torch.arange(8, dtype=torch.int32, device=device)[None, :].expand(batch, 8).contiguous()
        meta = _build_metadata(
            token_ids=toks,
            positions=pos,
            starts=starts,
            lengths=lengths,
            state_rows=srows,
            page_table=pt,
            max_query_tokens=block,
        )
        return scratch, meta

    arena = ScratchArena(device, overlap=False)
    sc_b1_8, meta_b1_8 = _make_draft_inputs(1, 8)
    sc_b2_8, meta_b2_8 = _make_draft_inputs(2, 8)
    sc_b4_8, meta_b4_8 = _make_draft_inputs(4, 8)
    sc_b4_7, meta_b4_7 = _make_draft_inputs(4, 7)
    sc_b64_7, meta_b64_7 = _make_draft_inputs(64, 7)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-draft-opt",
        workload_schema="deepseek41-draft-opt",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        # B=1, block=8: unsliced baseline vs sliced (0, 4) vs backbone-reusing sliced (0, 4) vs no-tap!
        draft_b1_full = PreparedDraft(
            weights, sc_b1_8, meta_b1_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b1_full", workspace=arena,
            vocabulary_parallel=True,
            global_kv_index_state=idx_state,
            slice_final_ffn=False,
            block_size=8,
        )
        draft_b1_backbone = PreparedDraft(
            weights, sc_b1_8, meta_b1_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b1_bb", workspace=arena,
            vocabulary_parallel=True,
            global_kv_index_state=idx_state,
            slice_final_ffn=True,
            block_size=8,
        )
        draft_b1_sliced_w5 = PreparedDraft(
            weights, sc_b1_8, meta_b1_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b1_w5", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 4),
            backbone=draft_b1_backbone,
            global_kv_index_state=idx_state,
            slice_final_ffn=True,
            block_size=8,
        )
        draft_b1_unsliced_ffn_w5 = PreparedDraft(
            weights, sc_b1_8, meta_b1_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b1_unsliced_ffn_w5", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 4),
            backbone=draft_b1_full,
            global_kv_index_state=idx_state,
            slice_final_ffn=False,
            block_size=8,
        )
        draft_b1_notap = PreparedDraft(
            weights, sc_b1_8, meta_b1_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b1_notap", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 4),
            backbone=draft_b1_backbone,
            use_global_kv_tap=False,
            block_size=8,
        )

        # B=2, block=8 with non-zero start slice (1, 5) to verify general slice indexing!
        draft_b2_full = PreparedDraft(
            weights, sc_b2_8, meta_b2_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b2_full", workspace=arena,
            vocabulary_parallel=True,
            global_kv_index_state=idx_state,
            slice_final_ffn=False,
            block_size=8,
        )
        draft_b2_slice15 = PreparedDraft(
            weights, sc_b2_8, meta_b2_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b2_s15", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(1, 5),
            global_kv_index_state=idx_state,
            slice_final_ffn=True,
            block_size=8,
        )

        # B=4 block=8 vs block=7 and B=64 block=7 sharing the EXACT SAME draft weights (zero weight duplication)!
        draft_b4_b8 = PreparedDraft(
            weights, sc_b4_8, meta_b4_8, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b4_b8", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 6),
            global_kv_index_state=idx_state,
            slice_final_ffn=True,
            block_size=8,
        )
        draft_b4_b7 = PreparedDraft(
            weights, sc_b4_7, meta_b4_7, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b4_b7", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 6),
            global_kv_index_state=idx_state,
            slice_final_ffn=True,
            block_size=7,
        )
        draft_b64_b7_full = PreparedDraft(
            weights, sc_b64_7, meta_b64_7, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b64_b7_full", workspace=arena,
            vocabulary_parallel=True,
            global_kv_index_state=idx_state,
            slice_final_ffn=False,
            block_size=7,
        )
        draft_b64_b7_bb = PreparedDraft(
            weights, sc_b64_7, meta_b64_7, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b64_b7_bb", workspace=arena,
            vocabulary_parallel=True,
            global_kv_index_state=idx_state,
            slice_final_ffn=True,
            block_size=7,
        )
        draft_b64_b7_m3 = PreparedDraft(
            weights, sc_b64_7, meta_b64_7, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b64_b7_m3", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 3),
            backbone=draft_b64_b7_bb,
            global_kv_index_state=idx_state,
            slice_final_ffn=True,
            block_size=7,
        )
        draft_b64_b7_unsliced_ffn_m3 = PreparedDraft(
            weights, sc_b64_7, meta_b64_7, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b64_b7_unsliced_ffn_m3", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 3),
            backbone=draft_b64_b7_full,
            global_kv_index_state=idx_state,
            slice_final_ffn=False,
            block_size=7,
        )
        draft_b64_b7_m3_notap = PreparedDraft(
            weights, sc_b64_7, meta_b64_7, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="b64_b7_m3_notap", workspace=arena,
            vocabulary_parallel=True,
            logit_slice=(0, 3),
            backbone=draft_b64_b7_bb,
            use_global_kv_tap=False,
            block_size=7,
        )
        session.tune(show_progress=False)

    # Check peak VRAM stays strictly below 4 GiB!
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"\n[VRAM] Peak allocated on GPU 3: {peak_gib:.2f} GiB")
    assert peak_gib < 4.0, f"Test VRAM exceeded 4 GiB limit: {peak_gib:.2f} GiB"

    # Structural assertions: backbone reuse, exact head_rows slicing, toggle, and block_size validation.
    assert draft_b1_sliced_w5.layers is draft_b1_backbone.layers
    assert draft_b1_sliced_w5.final_attention is draft_b1_backbone.final_attention
    assert draft_b1_sliced_w5.final_ffn.head_rows == 4
    assert draft_b1_sliced_w5.global_kv_tap._mla_rows == 4
    assert draft_b1_sliced_w5.head_hidden_pre_sliced is True
    assert draft_b1_notap.global_kv_tap is None
    assert draft_b1_notap.final_attention is draft_b1_backbone.final_attention
    assert draft_b4_b7.block_size == 7 and draft_b4_b7.final_ffn.head_rows == 24
    assert draft_b64_b7_m3.block_size == 7 and draft_b64_b7_m3.final_ffn.head_rows == 192
    assert draft_b64_b7_m3.global_kv_tap._mla_rows == 192
    assert draft_b64_b7_m3.global_kv_tap._mla_fused_q_rope is True
    assert draft_b64_b7_m3_notap.global_kv_tap is None

    with pytest.raises(ValueError, match="block_size"):
        PreparedDraft(
            weights, sc_b4_7, meta_b4_7, pool,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="bad_bsize", workspace=arena,
            vocabulary_parallel=True,
            block_size=8,
        )

    # Parity check 1: B=1, block=8, logit_slice=(0, 4) vs unsliced full block=8!
    logits_full, _, feat_full = draft_b1_full(meta_b1_8)
    logits_w5, _, feat_w5 = draft_b1_sliced_w5(meta_b1_8)
    logits_notap, _, feat_notap = draft_b1_notap(meta_b1_8)
    assert feat_w5["head_hidden"].shape == (1, 4, 5120)
    assert feat_w5["normed_hidden"].shape == (1, 4, 5120)
    assert logits_w5.shape == (4, head_w.shape[0])
    assert bool(torch.isfinite(logits_w5).all()) and bool(torch.isfinite(logits_notap).all())

    hh_ref = feat_full["head_hidden"][:, 0:4]
    hh_rel = float(((feat_w5["head_hidden"] - hh_ref).float().norm() / hh_ref.float().norm().clamp_min(1e-6)).item())
    lg_ref = logits_full.view(1, 8, -1)[:, 0:4].reshape_as(logits_w5)
    lg_rel = float(((logits_w5 - lg_ref).float().norm() / lg_ref.float().norm().clamp_min(1e-6)).item())
    print(f"[PARITY] B=1 block=8 slice=(0,4) sliced mtp.2+b12x vs full: hh_rel={hh_rel:.6f}, logits_rel={lg_rel:.6f}")
    assert hh_rel < 2e-2 and lg_rel < 2e-2
    # Confirm GlobalKVTap actually contributed non-zero delta vs use_global_kv_tap=False!
    tap_delta = float((feat_w5["head_hidden"] - feat_notap["head_hidden"]).abs().max().item())
    assert tap_delta > 1e-3, f"Expected non-zero GlobalKVTap contribution, got {tap_delta}"

    # Parity check 2: B=2, block=8, non-zero start logit_slice=(1, 5) vs unsliced full!
    logits_b2_full, _, feat_b2_full = draft_b2_full(meta_b2_8)
    logits_b2_s15, _, feat_b2_s15 = draft_b2_slice15(meta_b2_8)
    assert feat_b2_s15["head_hidden"].shape == (2, 4, 5120)
    hh2_ref = feat_b2_full["head_hidden"][:, 1:5]
    hh2_rel = float(((feat_b2_s15["head_hidden"] - hh2_ref).float().norm() / hh2_ref.float().norm().clamp_min(1e-6)).item())
    lg2_ref = logits_b2_full.view(2, 8, -1)[:, 1:5].reshape_as(logits_b2_s15)
    lg2_rel = float(((logits_b2_s15 - lg2_ref).float().norm() / lg2_ref.float().norm().clamp_min(1e-6)).item())
    print(f"[PARITY] B=2 block=8 slice=(1,5) sliced mtp.2+b12x vs full: hh_rel={hh2_rel:.6f}, logits_rel={lg2_rel:.6f}")
    assert hh2_rel < 2e-2 and lg2_rel < 2e-2

    # Parity check 3: B=4 block=7 and B=64 block=7 slice=(0, 3) vs B=64 block=7 full!
    # At B=64 under single-GPU TP4 partial shards (without cross-rank AllReduce), layer-0/1 MoE
    # atomicAdd 1-ULP variance can flip a near-tie router decision across layers, so isolate
    # mtp.2's FFN slice parity directly on identical post-attention tensors from final_attention.
    from hyperflare_recipes.recipes.deepseek41.dspark import _slice_draft_tail_inputs

    logits_b4, _, feat_b4 = draft_b4_b7(meta_b4_7)
    assert logits_b4.shape == (24, head_w.shape[0]) and bool(torch.isfinite(logits_b4).all())
    assert feat_b4["head_hidden"].shape == (4, 6, 5120)

    logits_b64_m3, _, feat_b64_m3 = draft_b64_b7_m3(meta_b64_7)
    assert logits_b64_m3.shape == (192, head_w.shape[0]) and bool(torch.isfinite(logits_b64_m3).all())
    assert feat_b64_m3["head_hidden"].shape == (64, 3, 5120)

    # Direct B=64 mtp.2 FFN slice parity on identical post-attention inputs:
    emb64 = draft_b64_b7_bb.embedding(token_ids=meta_b64_7.token_ids, num_rows=meta_b64_7.live_counts[:1])
    inc64 = (emb64[:, None, :].expand(-1, 4, -1).contiguous(),)
    pm64 = torch.zeros((emb64.shape[0], 4), dtype=torch.float32, device=device)
    pm64[:, 0].fill_(1)
    idx64 = draft_b64_b7_bb.window_metadata(meta_b64_7)
    sel64 = (torch.full((emb64.shape[0], 512), -1, dtype=torch.int32, device=device), None, None)
    for layer in draft_b64_b7_bb.layers:
        inc64, pm64, _, sel64 = layer(inc64, pm64, meta_b64_7, idx64, sel64)
    att64, res64, post64, comb64, amix64, _, _ = draft_b64_b7_bb.final_attention(
        inc64, pm64, meta_b64_7, idx64, sel64
    )
    res_full64, nm_full64 = draft_b64_b7_bb.final_ffn(att64, res64, post64, comb64, amix64, meta_b64_7)
    hh_full64 = (res_full64.float() * nm_full64[:, :, None]).sum(1).bfloat16().view(64, 7, 5120)

    slice_idx64 = meta_b64_7.sample_indices.view(64, 7)[:, 0:3].reshape(-1)
    s_att, s_res, s_post, s_comb, s_amix = _slice_draft_tail_inputs(
        slice_idx64, att64, res64, post64, comb64, amix64
    )
    res_s64, nm_s64 = draft_b64_b7_m3.final_ffn(s_att, s_res, s_post, s_comb, s_amix, meta_b64_7)
    hh_s64 = (res_s64.float() * nm_s64[:, :, None]).sum(1).bfloat16().view(64, 3, 5120)
    hh64_ref = hh_full64[:, 0:3]
    hh64_rel = float(((hh_s64 - hh64_ref).float().norm() / hh64_ref.float().norm().clamp_min(1e-6)).item())
    print(f"[PARITY] B=64 block=7 slice=(0,3) mtp.2 FFN direct parity vs full: hh_rel={hh64_rel:.6f}")
    assert hh64_rel < 5e-3, f"B=64 mtp.2 sliced FFN diverged from full: hh_rel={hh64_rel}"

    # CUDA graph capture & replay verification for sliced block=8 and block=7!
    for label, op, meta in (
        ("B=1 block=8 W=5", draft_b1_sliced_w5, meta_b1_8),
        ("B=4 block=7", draft_b4_b7, meta_b4_7),
        ("B=64 block=7 M=3", draft_b64_b7_m3, meta_b64_7),
    ):
        g = torch.cuda.CUDAGraph()
        out_l, _, _ = op(meta)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            g_l, _, _ = op(meta)
        g.replay()
        torch.cuda.synchronize()
        assert bool(torch.isfinite(g_l).all()), f"Non-finite graph replay for {label}"
        g.reset()

    if not SKIP_BENCH:
        print("\n=== GPU 3 PreparedDraft End-to-End Benchmarks (TP4 rank-0 shard, 3 MTP layers + Tap + Head) ===")
        for label, op, meta in (
            ("B=1  block=8 full (unsliced mtp.2, M=8)", draft_b1_full, meta_b1_8),
            ("B=1  block=8 W=5 unsliced mtp.2 (head+tap M=4)", draft_b1_unsliced_ffn_w5, meta_b1_8),
            ("B=1  block=8 W=5 sliced mtp.2+tap (M=4)", draft_b1_sliced_w5, meta_b1_8),
            ("B=1  block=8 W=5 sliced mtp.2, no tap", draft_b1_notap, meta_b1_8),
            ("B=4  block=8 slice=(0,6) sliced mtp.2+b12x", draft_b4_b8, meta_b4_8),
            ("B=4  block=7 slice=(0,6) sliced mtp.2+b12x", draft_b4_b7, meta_b4_7),
            ("B=64 block=7 full (unsliced mtp.2, M=7)", draft_b64_b7_full, meta_b64_7),
            ("B=64 block=7 M=3 unsliced mtp.2 (head+tap M=3)", draft_b64_b7_unsliced_ffn_m3, meta_b64_7),
            ("B=64 block=7 M=3 sliced mtp.2+b12x tap", draft_b64_b7_m3, meta_b64_7),
            ("B=64 block=7 M=3 sliced mtp.2, no tap", draft_b64_b7_m3_notap, meta_b64_7),
        ):
            warm_us = _bench_cuda_graph_us(lambda: op(meta), warmup=10, iters=80, cold_l2=False)
            cold_us = _bench_cuda_graph_us(lambda: op(meta), warmup=5, iters=40, cold_l2=True)
            print(f"  {label:48s}: warm={warm_us:7.1f} us | cold-L2={cold_us:7.1f} us")

    del weights, draft_weights, draft_layers, embed_w, head_w, pool, arena
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3. PreparedContext: Tree accepted_path Overlap (0-ULP Bit-Exact + CUDA Graph)
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_prepared_context_tree_overlap_bit_exact_and_cuda_graph():
    ckpt = _require_real_ckpt()
    device = torch.device("cuda:0")
    manifest = inspect_indexed_checkpoint(ckpt)
    prefixes = (
        "mtp.0.main_proj",
        "mtp.0.main_norm",
        *(f"mtp.{i}.attn.{part}" for i in range(3) for part in ("wkv", "kv_norm")),
    )
    # Use TP1 shard for main_proj so local_hidden == hidden and full aux-stream overlap is active on 1 GPU.
    with DeepSeekWeightLoader(
        manifest, device, shard=TensorParallelShard(0, 1), prefixes=prefixes, dspark=True
    ) as loader:
        cfg = loader.config
        draft = SimpleNamespace(
            main_projection=loader.load_linear("mtp.0.main_proj"),
            context_kv=loader.load_linear_group(tuple(f"mtp.{i}.attn.wkv" for i in range(3))),
            main_norm=loader.load_tensor("mtp.0.main_norm.weight"),
            layers=tuple(
                SimpleNamespace(attention={"kv_norm": loader.load_tensor(f"mtp.{i}.attn.kv_norm.weight")})
                for i in range(3)
            ),
        )
    weights = SimpleNamespace(config=cfg, shard=TensorParallelShard(0, 1), draft=draft)
    hidden = int(cfg.text["hidden_size"])
    pool = ContinuationPool.allocate(cfg, slots=6, pages=4, device=device, dspark=True)
    arena = ScratchArena(device, overlap=True)

    batch, width = 2, 8
    tokens = batch * width
    gen = torch.Generator(device=device).manual_seed(777)
    aux_buf = torch.randn((tokens, 3 * hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    meta = Metadata.allocate(tokens, batch, 4, device, samples=tokens)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-context-tree-overlap",
        workload_schema="deepseek41-context-tree-overlap",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        ctx = PreparedContext(
            weights, aux_buf, meta, pool, session=session, name="ctx_tree", workspace=arena
        )
        session.tune(show_progress=False)

        assert ctx._overlap_supported is True
        assert ctx.fused_commit is True

        # Verify can_overlap_with for distinct vs shared collective channels (e.g., o.sampling_runtime).
        sampling_rt = object()
        logprob_rt = object()
        result_rt = object()
        assert ctx.can_overlap_with(sampling_rt, logprob_rt, result_rt) is True
        ctx_rt = object()
        ctx._gather_runtime = ctx_rt
        try:
            assert ctx.can_overlap_with(sampling_rt, logprob_rt, result_rt) is True
            assert ctx.can_overlap_with(ctx_rt, logprob_rt, result_rt) is False
        finally:
            ctx._gather_runtime = None

        counts = torch.zeros((batch,), dtype=torch.int32, device=device)
        accepted_path = torch.zeros((batch, width), dtype=torch.int32, device=device)
        anchor = torch.zeros((1,), dtype=torch.int32, device=device)
        dummy_work = torch.randn((16, 512), dtype=torch.bfloat16, device=device, generator=gen)

        def _set_tree_case(starts_list, srows_list, depths_per_req, counts_list, paths_list):
            meta.starts.copy_(torch.tensor(starts_list, dtype=torch.int64, device=device))
            meta.state_rows.copy_(torch.tensor(srows_list, dtype=torch.int64, device=device))
            meta.lengths.fill_(width)
            meta.query_start_loc.copy_(torch.arange(0, tokens + 1, width, dtype=torch.int32, device=device))
            meta.requests.copy_(
                torch.arange(batch, dtype=torch.int32, device=device)[:, None].expand(batch, width).reshape(-1)
            )
            pos_list = []
            for st, depths in zip(starts_list, depths_per_req, strict=True):
                for d in depths:
                    pos_list.append(-1 if d < 0 else st + d)
            meta.positions.copy_(torch.tensor(pos_list, dtype=torch.int64, device=device))
            counts.copy_(torch.tensor(counts_list, dtype=torch.int32, device=device))
            accepted_path.copy_(torch.tensor(paths_list, dtype=torch.int32, device=device))

        # Test cases covering: branching non-contiguous paths, 128-token ring wrap (start=127),
        # count=0 inactive request, full-depth path, and padded nodes (depth=-1).
        cases = [
            (
                [127, 40],
                [1, 3],
                [[0, 1, 1, 2, 2, 3, -1, -1], [0, 1, 1, 2, 3, 4, 2, -1]],
                [4, 5],
                [[0, 2, 4, 5, 0, 0, 0, 0], [0, 1, 3, 4, 5, 0, 0, 0]],
            ),
            (
                [255, 12],
                [2, 4],
                [[0, 1, 2, 1, 2, 3, 4, 5], [0, 1, -1, -1, -1, -1, -1, -1]],
                [0, 1],
                [[0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]],
            ),
            (
                [10, 126],
                [1, 5],
                [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 1, 2, 2, 3, 3, 4]],
                [8, 4],
                [[0, 1, 2, 3, 4, 5, 6, 7], [0, 2, 4, 6, 0, 0, 0, 0]],
            ),
        ]

        # Eager 0-ULP bit-exact verification across all cases!
        for case in cases:
            _set_tree_case(*case)
            pool.backing.fill_(0x5A)
            ctx(aux_buf, counts, meta, accepted_path=accepted_path)
            expected = pool.backing.clone()

            pool.backing.fill_(0x5A)
            pending = ctx.start_prepare(aux_buf, meta, anchors=(anchor,))
            _ = dummy_work @ dummy_work.T
            ctx.commit_prepared(pending, counts, meta, accepted_path=accepted_path)
            torch.cuda.synchronize()
            assert torch.equal(pool.backing, expected), (
                f"Overlapped tree commit_prepared diverged from serial on case {case[3]}!"
            )

        # Verify backwards-compatible linear mode (accepted_path=None) is also 0-ULP bit-exact!
        _set_tree_case(
            [126, 20],
            [1, 2],
            [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]],
            [5, 3],
            [[0] * 8, [0] * 8],
        )
        pool.backing.fill_(0x3C)
        ctx(aux_buf, counts, meta)
        expected_lin = pool.backing.clone()
        pool.backing.fill_(0x3C)
        pending = ctx.start_prepare(aux_buf, meta, anchors=(anchor,))
        ctx.commit_prepared(pending, counts, meta)
        torch.cuda.synchronize()
        assert torch.equal(pool.backing, expected_lin), "Linear commit_prepared regressed!"

        # Capture BOTH serial and overlapped tree commit into CUDA graphs and verify 0-ULP across replays!
        def _run_serial():
            ctx(aux_buf, counts, meta, accepted_path=accepted_path)

        def _run_overlapped():
            pending = ctx.start_prepare(aux_buf, meta, anchors=(anchor,))
            _ = dummy_work @ dummy_work.T
            ctx.commit_prepared(pending, counts, meta, accepted_path=accepted_path)

        _set_tree_case(*cases[0])
        _run_serial()
        _run_overlapped()
        torch.cuda.synchronize()

        g_serial = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_serial):
            _run_serial()
        g_overlap = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_overlap):
            _run_overlapped()

        try:
            for case in cases:
                _set_tree_case(*case)
                pool.backing.fill_(0xA5)
                g_serial.replay()
                torch.cuda.synchronize()
                expected = pool.backing.clone()

                pool.backing.fill_(0xA5)
                g_overlap.replay()
                torch.cuda.synchronize()
                assert torch.equal(pool.backing, expected), (
                    f"CUDA-graph overlapped tree commit diverged from serial on case {case[3]}!"
                )
        finally:
            g_serial.reset()
            g_overlap.reset()

        if not SKIP_BENCH:
            _set_tree_case(*cases[0])
            # Measure serial context time vs overlapped commit tail when start_prepare hides
            # behind a 1-CTA verifier-latency kernel (simulating PCIe AllGather + VP tree sampling).
            serial_us = _bench_cuda_graph_us(_run_serial, warmup=10, iters=100, cold_l2=False, session=session)
            serial_cold_us = _bench_cuda_graph_us(_run_serial, warmup=5, iters=50, cold_l2=True, session=session)

            # 1-CTA spin kernel simulating ~75 us of collective-wait / VP sampling latency on main
            # stream (1 SM occupied, 187 SMs free for start_prepare on the auxiliary stream).
            wait_buf = torch.zeros((1,), dtype=torch.int64, device=device)

            def _sim_vp_verifier():
                torch.cuda._sleep(180_000)
                return wait_buf

            ver_only_us = _bench_cuda_graph_us(
                _sim_vp_verifier, warmup=10, iters=100, cold_l2=False, session=session
            )
            serial_plus_ver_us = _bench_cuda_graph_us(
                lambda: (_sim_vp_verifier(), ctx(aux_buf, counts, meta, accepted_path=accepted_path)),
                warmup=10,
                iters=100,
                cold_l2=False,
                session=session,
            )

            def _ver_plus_overlapped():
                pending = ctx.start_prepare(aux_buf, meta, anchors=(wait_buf,))
                _sim_vp_verifier()
                ctx.commit_prepared(pending, counts, meta, accepted_path=accepted_path)

            overlapped_plus_ver_us = _bench_cuda_graph_us(
                _ver_plus_overlapped, warmup=10, iters=100, cold_l2=False, session=session
            )
            print("\n=== GPU 3 PreparedContext Tree accepted_path Overlap Benchmark (B=2, W=8) ===")
            print(f"  Context serial only          : warm={serial_us:6.2f} us | cold-L2={serial_cold_us:6.2f} us")
            print(f"  Simulated verifier (1-SM)    : warm={ver_only_us:6.2f} us")
            print(f"  Verifier + serial context    : warm={serial_plus_ver_us:6.2f} us")
            print(f"  Verifier + overlap context   : warm={overlapped_plus_ver_us:6.2f} us")
            print(f"  Net overlap saving           : {serial_plus_ver_us - overlapped_plus_ver_us:+.2f} us")
