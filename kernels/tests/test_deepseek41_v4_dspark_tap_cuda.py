# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA verification for fused GlobalKVTap, draft tail RMSNorm, and GlobalKVIndexState broadcast."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.rotary import CompressedRotary as Rotary
from hyperflare_recipes.recipes.deepseek41.attention import normalize
from hyperflare_recipes.recipes.deepseek41.dspark import (
    GlobalKVIndexState,
    PreparedGlobalKVIndexBroadcast,
    PreparedGlobalKVTap,
    _draft_collapse_and_rmsnorm,
    _fast_rmsnorm_cuda,
    dequantize_dsv41_global_kv_cpu,
)
from hyperflare_recipes.recipes.deepseek41.solospec_weights import GlobalKVTapWeights
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader, ModelConfig
from ignition.preparation.aot import aot_forward
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
BASE_CKPT = Path(os.environ.get("LOCALSPARK_BASE_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))
SD_CKPT = Path(
    os.environ.get("LOCALSPARK_MERGED_CKPT", "./artifacts/localspark_mtp_merged")
)

pytestmark = pytest.mark.skipif(
    not RUN_CUDA, reason="set FLARE_RUN_CUDA_TESTS=1 with an explicitly assigned CUDA device"
)


def _require_ckpts() -> tuple[Path, Path]:
    if not (BASE_CKPT / "model.safetensors.index.json").is_file():
        pytest.skip(f"Base checkpoint not found at {BASE_CKPT}")
    if not (SD_CKPT / "mtp_merged.safetensors").is_file():
        pytest.skip(f"Merged MTP checkpoint not found at {SD_CKPT}")
    return BASE_CKPT, SD_CKPT


def _seed_nvfp4_pages(num_pages: int, device: torch.device, seed: int = 2026) -> torch.Tensor:
    from b12x.attention._shared.mla.compressed_reference import pack_deepseek_v41_cache_reference

    gen = torch.Generator(device=device).manual_seed(seed)
    vals = torch.randn((num_pages * 128, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.3
    return pack_deepseek_v41_cache_reference(vals, page_size=128, cache_kind="indexed").contiguous()


def _make_high_signal_tap_weights(device: torch.device, seed: int = 1234) -> GlobalKVTapWeights:
    gen = torch.Generator(device=device).manual_seed(seed)
    dim, q_rank, o_rank, heads, head_dim = 5120, 256, 256, 16, 512
    return GlobalKVTapWeights.from_tensors(
        {
            "mtp.2.global_kv_tap.in_norm.weight": (
                0.8 + 0.4 * torch.rand((dim,), dtype=torch.bfloat16, device=device, generator=gen)
            ),
            "mtp.2.global_kv_tap.q_down.weight": (
                torch.randn((q_rank, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.03
            ),
            "mtp.2.global_kv_tap.q_norm.weight": (
                0.8 + 0.4 * torch.rand((q_rank,), dtype=torch.bfloat16, device=device, generator=gen)
            ),
            "mtp.2.global_kv_tap.q_up.weight": (
                torch.randn((heads * head_dim, q_rank), dtype=torch.bfloat16, device=device, generator=gen) * 0.03
            ),
            "mtp.2.global_kv_tap.attn_sink": (
                torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.25
            ),
            "mtp.2.global_kv_tap.o_down.weight": (
                torch.randn((o_rank, heads * head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.03
            ),
            "mtp.2.global_kv_tap.o_up.weight": (
                torch.randn((dim, o_rank), dtype=torch.bfloat16, device=device, generator=gen) * 0.04
            ),
        },
        device=device,
    )


def _fp32_draft_tail_reference(
    weights: GlobalKVTapWeights,
    rotary: Rotary,
    residual: torch.Tensor,
    mix: torch.Tensor,
    draft_norm_w: torch.Tensor,
    *,
    positions: torch.Tensor,
    kv: torch.Tensor,
    kv_valid: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_in = (residual.float() * mix[:, :, None]).sum(dim=1).to(torch.bfloat16)
    batch, k_sel = int(kv.shape[0]), int(kv.shape[1])
    total_rows = int(head_in.shape[0])
    m_len = total_rows // batch
    x = head_in.float()
    live_q = positions >= 0
    x_norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weights.in_norm.float()
    x_norm = torch.where(live_q[:, None], x_norm, torch.zeros_like(x_norm))
    q_low = F.linear(x_norm, weights.q_down.float())
    q_low = q_low * torch.rsqrt(q_low.square().mean(-1, keepdim=True) + eps) * weights.q_norm.float()
    q = F.linear(q_low, weights.q_up.float()).view(total_rows, weights.num_heads, weights.head_dim)

    freqs = rotary.frequencies[True].to(residual.device).float()
    angles = positions.clamp_min(0).float()[:, None] * freqs[None, :]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]

    def _rope(t: torch.Tensor, sign: float) -> torch.Tensor:
        out = t.clone()
        r = out[..., -64:]
        a, b = r[..., 0::2], r[..., 1::2]
        out[..., -64:] = torch.stack((a * cos - b * (sin * sign), a * (sin * sign) + b * cos), dim=-1).flatten(-2)
        return out

    q = _rope(q, 1.0)
    scores = torch.bmm(q.view(batch, m_len * weights.num_heads, 512), kv.float().transpose(1, 2))
    scores = scores.view(batch, m_len, weights.num_heads, k_sel) * (512.0 ** -0.5)
    mask = kv_valid.bool()[:, None, None, :] & live_q.view(batch, m_len)[:, :, None, None]
    scores = scores.masked_fill(~mask, -float("inf"))
    sink = weights.attn_sink.float().view(1, 1, weights.num_heads, 1).expand(batch, m_len, weights.num_heads, 1)
    probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :k_sel]
    attended = torch.bmm(probs.reshape(batch, m_len * weights.num_heads, k_sel), kv.float())
    attended = _rope(attended.view(total_rows, weights.num_heads, 512), -1.0)
    o_low = F.linear(attended.reshape(total_rows, -1), weights.o_down.float())
    delta = F.linear(o_low, weights.o_up.float())
    delta = torch.where(live_q[:, None], delta, torch.zeros_like(delta))
    head_out = head_in.float() + delta
    hidden = head_out * torch.rsqrt(head_out.square().mean(-1, keepdim=True) + eps) * draft_norm_w.float()
    return head_out, hidden


class _AOTFusedTailModule(torch.nn.Module):
    def __init__(
        self,
        tap: PreparedGlobalKVTap,
        idx_state: GlobalKVIndexState,
        residual: torch.Tensor,
        mix: torch.Tensor,
        draft_norm_w: torch.Tensor,
        positions: torch.Tensor,
        starts: torch.Tensor,
        page_table: torch.Tensor,
        state_rows: torch.Tensor,
        out_head: torch.Tensor,
        out_hidden: torch.Tensor,
    ) -> None:
        super().__init__()
        self.tap = tap
        self.idx_state = idx_state
        self.residual = residual
        self.mix = mix
        self.draft_norm_w = draft_norm_w
        self.positions = positions
        self.starts = starts
        self.page_table = page_table
        self.state_rows = state_rows
        self.out_head = out_head
        self.out_hidden = out_hidden

    def forward(self):
        hh, hn = self.tap.forward_fused_draft_tail(
            self.residual,
            self.mix,
            draft_norm_weight=self.draft_norm_w,
            positions=self.positions,
            starts=self.starts,
            page_table=self.page_table,
            index_table=self.idx_state.indices,
            state_rows=self.state_rows,
        )
        self.out_head.copy_(hh)
        self.out_hidden.copy_(hn)
        return self.out_hidden


class _StaticOverrideBroadcast:
    def __init__(self, override_row: torch.Tensor) -> None:
        self.override_row = override_row

    def __call__(self, term_sel: torch.Tensor) -> torch.Tensor:
        return self.override_row


class _AOTCollapseNormModule(torch.nn.Module):
    def __init__(self, res: torch.Tensor, mix: torch.Tensor, w: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.res = res
        self.mix = mix
        self.w = w
        self.eps = float(eps)

    def forward(self):
        return _draft_collapse_and_rmsnorm(self.res, self.mix, self.w, self.eps)[1]


class _AOTCommitModule(torch.nn.Module):
    def __init__(
        self,
        idx_state: GlobalKVIndexState,
        selected: torch.Tensor,
        counts: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        accepted_path: torch.Tensor | None,
        broadcast_fn=None,
    ) -> None:
        super().__init__()
        self.idx_state = idx_state
        self.selected = selected
        self.counts = counts
        self.meta = SimpleNamespace(query_start_loc=query_start_loc, state_rows=state_rows)
        self.accepted_path = accepted_path
        self.broadcast_fn = broadcast_fn

    def forward(self):
        self.idx_state.commit(
            self.selected,
            self.counts,
            self.meta,
            accepted_path=self.accepted_path,
            broadcast_indices_fn=self.broadcast_fn,
        )
        return self.idx_state.indices


@torch.no_grad()
def test_global_kv_tap_fused_tail_parity_aot_faketensor_and_bench(tmp_path):
    base_ckpt, sd_ckpt = _require_ckpts()
    device = torch.device("cuda:0")
    cfg = ModelConfig.load(inspect_indexed_checkpoint(base_ckpt).metadata_path)
    eps = float(cfg.text["rms_norm_eps"])
    rotary = Rotary(cfg, device)

    # High-signal weights stress every fused projection, RoPE, residual add, and final norm seam.
    tap_w_hi = _make_high_signal_tap_weights(device)
    draft_norm_w = (0.7 + 0.5 * torch.rand((5120,), dtype=torch.bfloat16, device=device)).contiguous()
    latent_page = _seed_nvfp4_pages(num_pages=16, device=device)
    tap_triton_ref = PreparedGlobalKVTap(tap_w_hi, latent_page, rotary, eps=eps)

    shapes = [(1, 4), (1, 7), (1, 8), (2, 4), (2, 7), (4, 6)]
    for overlap in (False, True):
        arena = ScratchArena(device, overlap=overlap)
        taps: dict[tuple[int, int], PreparedGlobalKVTap] = {}
        with RecordedPreparationSession(
            compile_workers=4,
            autotune_effort="off",
            device=device,
            checkpoint=f"test_fused_tap_ov{int(overlap)}",
            workload_schema="deepseek41-text",
            numerical_policy="checkpoint",
        ) as session:
            session.register_scratch(arena)
            for batch, m_len in shapes:
                taps[(batch, m_len)] = PreparedGlobalKVTap(
                    tap_w_hi,
                    latent_page,
                    rotary,
                    eps=eps,
                    page_size=128,
                    session=session,
                    name=f"tap_b{batch}_m{m_len}_ov{int(overlap)}",
                    workspace=arena,
                    max_rows=batch * m_len,
                    k_sel=512,
                    mla_compute_mode="bf16",
                )
            session.tune(show_progress=False)

        gen = torch.Generator(device=device).manual_seed(777)
        for batch, m_len in shapes:
            tap = taps[(batch, m_len)]
            assert tap._use_fused_small_m is True
            assert tap._has_aux_stream is overlap
            total = batch * m_len
            res = torch.randn((total, 4, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.35
            mix = torch.softmax(torch.randn((total, 4), dtype=torch.float32, device=device, generator=gen), dim=-1)
            pos = (
                torch.arange(400, 400 + m_len, dtype=torch.int64, device=device)[None, :]
                .expand(batch, m_len)
                .reshape(-1)
                .clone()
            )
            starts = torch.full((batch,), 800, dtype=torch.int64, device=device)
            pt = torch.arange(16, dtype=torch.int32, device=device)[None, :].expand(batch, 16).clone()
            idx_state = GlobalKVIndexState.allocate(slots=batch + 2, device=device, topk=512)
            srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
            for b_i in range(batch):
                idx_state.indices[b_i + 1, :] = torch.arange(512, dtype=torch.int32, device=device)
            # Inject edge cases: sentinel gaps, >= committed, unmapped page, inactive query row, empty request.
            idx_state.indices[1, 32:48] = -1
            idx_state.indices[1, 490:512] = 1500
            pt[0, 15] = -1
            pos[m_len - 1] = -1
            if batch > 1:
                starts[-1] = 0

            hh_fused, hn_fused = tap.forward_fused_draft_tail(
                res,
                mix,
                draft_norm_weight=draft_norm_w,
                positions=pos,
                starts=starts,
                page_table=pt,
                index_table=idx_state.indices,
                state_rows=srows,
            )
            assert bool(torch.isfinite(hh_fused).all()) and bool(torch.isfinite(hn_fused).all())

            # Compare directly against FP32 reference!
            sel_loaded = idx_state.load(srows)
            cpu_kv, cpu_val = dequantize_dsv41_global_kv_cpu(
                latent_page.cpu(), pt.cpu(), sel_loaded.cpu(), starts.cpu()
            )
            ref_hh, ref_hn = _fp32_draft_tail_reference(
                tap_w_hi,
                rotary,
                res,
                mix,
                draft_norm_w,
                positions=pos,
                kv=cpu_kv.to(device),
                kv_valid=cpu_val.to(device),
                eps=eps,
            )
            hh_rel = float(((hh_fused.float() - ref_hh).norm() / ref_hh.norm().clamp_min(1e-6)).item())
            hn_rel = float(((hn_fused.float() - ref_hn).norm() / ref_hn.norm().clamp_min(1e-6)).item())
            hn_max = float((hn_fused.float() - ref_hn).abs().max().item())
            assert hh_rel < 5e-3, f"hh_rel={hh_rel} for B={batch} M={m_len} overlap={overlap}"
            assert hn_rel < 5e-3, f"hn_rel={hn_rel} for B={batch} M={m_len} overlap={overlap}"
            assert hn_max < 5e-2, f"hn_max={hn_max} for B={batch} M={m_len} overlap={overlap}"

            # Also check tight BF16 parity against unfused collapse + Triton tap + normalize AND standalone tap().
            collapsed = (res.float() * mix[:, :, None]).sum(1).bfloat16()
            unfused_delta = tap_triton_ref(
                collapsed,
                positions=pos,
                starts=starts,
                page_table=pt,
                selected_indices=sel_loaded,
            )
            unfused_hh = (collapsed + unfused_delta).to(torch.bfloat16)
            unfused_hn = torch.empty_like(unfused_hh)
            normalize(unfused_hh, draft_norm_w, unfused_hn, eps)
            bf16_hh_rel = float(
                ((hh_fused.float() - unfused_hh.float()).norm() / unfused_hh.float().norm().clamp_min(1e-6)).item()
            )
            bf16_hn_rel = float(
                ((hn_fused.float() - unfused_hn.float()).norm() / unfused_hn.float().norm().clamp_min(1e-6)).item()
            )
            assert bf16_hh_rel < 4e-3, f"bf16_hh_rel={bf16_hh_rel} for B={batch} M={m_len}"
            assert bf16_hn_rel < 4e-3, f"bf16_hn_rel={bf16_hn_rel} for B={batch} M={m_len}"

            standalone_delta = tap(
                collapsed,
                positions=pos,
                starts=starts,
                page_table=pt,
                selected_indices=sel_loaded,
            )
            standalone_hh = (collapsed + standalone_delta).to(torch.bfloat16)
            standalone_rel = float(
                ((hh_fused.float() - standalone_hh.float()).norm() / standalone_hh.float().norm().clamp_min(1e-6)).item()
            )
            assert standalone_rel < 1e-3, f"standalone_rel={standalone_rel} for B={batch} M={m_len}"
            print(
                f"[PARITY] B={batch} M={m_len} ov={int(overlap)}: "
                f"vs_fp32(hh_rel={hh_rel:.6f}, hn_rel={hn_rel:.6f}, hn_max={hn_max:.5f}) "
                f"vs_unfused_triton(hh_rel={bf16_hh_rel:.6f}, hn_rel={bf16_hn_rel:.6f}) "
                f"vs_standalone={standalone_rel:.6f}"
            )

            # Verify inactive query row & empty-sequence rows get exact 0.0 tap delta!
            fused_collapsed, _ = _draft_collapse_and_rmsnorm(res, mix, draft_norm_w, eps)
            assert torch.equal(hh_fused[m_len - 1], fused_collapsed[m_len - 1])
            if batch > 1:
                assert torch.equal(hh_fused[-m_len:], fused_collapsed[-m_len:])

        # Verify FakeTensor tracing AND Heliopause AOT compile -> serialize -> reload -> CUDA graph replay!
        if overlap:
            tap7 = taps[(1, 7)]
            res7 = torch.randn((7, 4, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.35
            mix7 = torch.full((7, 4), 0.25, dtype=torch.float32, device=device)
            pos7 = torch.arange(400, 407, dtype=torch.int64, device=device)
            st7 = torch.tensor([800], dtype=torch.int64, device=device)
            pt7 = torch.arange(16, dtype=torch.int32, device=device)[None, :].contiguous()
            sr7 = torch.tensor([1], dtype=torch.int64, device=device)
            idx7 = GlobalKVIndexState.allocate(slots=4, device=device, topk=512)
            idx7.indices[1, :] = torch.arange(512, dtype=torch.int32, device=device)

            with FakeTensorMode(allow_non_fake_inputs=True) as fm:
                f_res = fm.from_tensor(res7)
                f_mix = fm.from_tensor(mix7)
                f_pos = fm.from_tensor(pos7)
                f_st = fm.from_tensor(st7)
                f_pt = fm.from_tensor(pt7)
                f_sr = fm.from_tensor(sr7)
                f_hh, f_hn = tap7.forward_fused_draft_tail(
                    f_res,
                    f_mix,
                    draft_norm_weight=fm.from_tensor(draft_norm_w),
                    positions=f_pos,
                    starts=f_st,
                    page_table=f_pt,
                    index_table=fm.from_tensor(idx7.indices),
                    state_rows=f_sr,
                )
                assert tuple(f_hh.shape) == (7, 5120) and tuple(f_hn.shape) == (7, 5120)

            out_hh = torch.empty((7, 5120), dtype=torch.bfloat16, device=device)
            out_hn = torch.empty((7, 5120), dtype=torch.bfloat16, device=device)
            mod = _AOTFusedTailModule(
                tap7, idx7, res7, mix7, draft_norm_w, pos7, st7, pt7, sr7, out_hh, out_hn
            )
            mod()
            torch.cuda.synchronize()
            eager_hh, eager_hn = out_hh.clone(), out_hn.clone()

            art = tmp_path / "fused_tail_b1_m7_ov1.bin"
            aot_forward(mod).save_compiled_function(str(art))
            assert art.is_file() and art.stat().st_size > 0
            with art.open("rb") as fh:
                reloaded = torch.compiler.load_compiled_function(fh)
            out_hh.zero_()
            out_hn.zero_()
            reloaded(mod)
            torch.cuda.synchronize()
            assert torch.equal(out_hh, eager_hh)
            assert torch.equal(out_hn, eager_hn)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                reloaded(mod)
            out_hh.zero_()
            out_hn.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_hh, eager_hh)
            assert torch.equal(out_hn, eager_hn)

            # Audit compiled AOT graph kernels: zero Inductor template GEMMs, zero PyTorch reduce_kernel!
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                g.replay()
                torch.cuda.synchronize()
            knames = [
                ev.name for ev in prof.events() if ev.device_type == torch.autograd.DeviceType.CUDA
            ]
            assert not any("triton_tem_fused" in n for n in knames), f"Unexpected Inductor template GEMM: {knames}"
            assert not any("reduce_kernel" in n for n in knames), f"Unexpected decomposed reduce_kernel: {knames}"
            assert not any("splitKreduce" in n for n in knames), f"Unexpected cuBLASLt splitKreduce: {knames}"
            print(f"\n[AOT AUDIT] Fused draft tail (B=1, M=7, overlap=True): {len(knames)} CUDA kernels (0 templates, 0 reduce_kernel)")
            g.reset()

    # Paired Warm/Cold-L2 microbenchmark on real stage1_v2 GlobalKVTap weights (M=4 and M=7)
    manifest = inspect_indexed_checkpoint(base_ckpt)
    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(rank=0, world_size=4),
        prefixes=("mtp.2.global_kv_tap", "mtp.2.norm"),
        dspark=True,
        solodspark_checkpoint=sd_ckpt,
    ) as loader:
        real_tap_w = GlobalKVTapWeights.load_from_loader(
            loader, prefix="mtp.2.global_kv_tap", head_dim=512, kv_source_layer=20, index_source_layer=36
        )
        real_norm_w = loader.load_tensor("mtp.2.norm.weight", dtype=torch.bfloat16)

    blocks = 264
    real_pages = _seed_nvfp4_pages(blocks, device, seed=99)
    idx_bench = GlobalKVIndexState.allocate(slots=4, device=device, topk=512)
    idx_bench.indices[1, :] = torch.linspace(0, 32767, 512, device=device).to(torch.int32)
    pt_bench = torch.arange(blocks, dtype=torch.int32, device=device)[None, :].contiguous()
    sr_bench = torch.tensor([1], dtype=torch.int64, device=device)
    st_bench = torch.tensor([32768], dtype=torch.int64, device=device)
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)

    for m_len in (4, 7):
        arena_b = ScratchArena(device, overlap=True)
        with RecordedPreparationSession(
            compile_workers=4,
            autotune_effort="off",
            device=device,
            checkpoint=f"real_bench_m{m_len}",
            workload_schema="deepseek41-text",
            numerical_policy="checkpoint",
        ) as session:
            session.register_scratch(arena_b)
            tap_b = PreparedGlobalKVTap(
                real_tap_w,
                real_pages,
                rotary,
                eps=eps,
                page_size=128,
                session=session,
                name=f"bench.tap.m{m_len}",
                workspace=arena_b,
                max_rows=m_len,
                k_sel=512,
                mla_compute_mode="bf16",
            )
            session.tune(show_progress=False)

        res_b = torch.randn((m_len, 4, 5120), dtype=torch.bfloat16, device=device) * 0.2
        mix_b = torch.full((m_len, 4), 0.25, dtype=torch.float32, device=device)
        pos_b = torch.arange(32768, 32768 + m_len, dtype=torch.int64, device=device)
        out_hh_b = torch.empty((m_len, 5120), dtype=torch.bfloat16, device=device)
        out_hn_b = torch.empty((m_len, 5120), dtype=torch.bfloat16, device=device)
        mod_b = _AOTFusedTailModule(
            tap_b, idx_bench, res_b, mix_b, real_norm_w, pos_b, st_bench, pt_bench, sr_bench, out_hh_b, out_hn_b
        )
        art_b = tmp_path / f"real_bench_m{m_len}.bin"
        aot_forward(mod_b).save_compiled_function(str(art_b))
        with art_b.open("rb") as fh:
            rel_b = torch.compiler.load_compiled_function(fh)
        rel_b(mod_b)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            rel_b(mod_b)
        torch.cuda.synchronize()
        warm, cold = [], []
        for _ in range(30):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); g.replay(); e.record(); torch.cuda.synchronize()
            warm.append(s.elapsed_time(e) * 1000.0)
        for _ in range(30):
            l2_flush.add_(1); torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); g.replay(); e.record(); torch.cuda.synchronize()
            cold.append(s.elapsed_time(e) * 1000.0)
        warm.sort(); cold.sort()
        print(
            f"[BENCH AOT Fused Draft Tail B=1 M={m_len}] warm_med={warm[len(warm)//2]:.2f} us | "
            f"cold_med={cold[len(cold)//2]:.2f} us"
        )
        g.reset()


@torch.no_grad()
def test_global_kv_index_state_commit_and_rank0_broadcast_aot(tmp_path):
    device = torch.device("cuda:0")

    # 1. Direct commit (no broadcast) for verify (accepted_path) and prefill (no path), including edge cases.
    state = GlobalKVIndexState.allocate(slots=6, device=device, topk=512)
    state.indices[0].fill_(777)
    state.indices[2].fill_(999)
    selected = torch.arange(16 * 512, dtype=torch.int32, device=device).view(16, 512)
    counts = torch.tensor([3, 0], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 8, 16], dtype=torch.int32, device=device)
    state_rows = torch.tensor([0, -1], dtype=torch.int64, device=device)
    accepted_path = torch.tensor([[0, 2, 5, -1, -1, -1, -1, -1], [0, -1, -1, -1, -1, -1, -1, -1]], dtype=torch.int32, device=device)
    meta = SimpleNamespace(query_start_loc=qsl, state_rows=state_rows)

    # Active slot 0 gets row 5; inactive slot -1 must NOT overwrite slot 0!
    state.commit(selected, counts, meta, accepted_path=accepted_path)
    assert torch.equal(state.indices[0], selected[5])
    assert bool((state.indices[2] == 999).all())

    # Prefill commit (accepted_path=None): counts=[2, 4] -> rows 1 and 8+3=11.
    counts_pf = torch.tensor([2, 4], dtype=torch.int32, device=device)
    srows_pf = torch.tensor([1, 3], dtype=torch.int64, device=device)
    state.commit(selected, counts_pf, SimpleNamespace(query_start_loc=qsl, state_rows=srows_pf))
    assert torch.equal(state.indices[1], selected[1])
    assert torch.equal(state.indices[3], selected[11])

    # 2. Single-rank PreparedGlobalKVIndexBroadcast (runtime=None) is a zero-op pass-through.
    bcast_single = PreparedGlobalKVIndexBroadcast(
        batch=2, topk=512, device=device, runtime=None, session=None, coordinator=None, name="single"
    )
    assert bcast_single.single is True
    state.indices[4].fill_(-1)
    state.commit(
        selected,
        torch.tensor([1, 2], dtype=torch.int32, device=device),
        SimpleNamespace(query_start_loc=qsl, state_rows=torch.tensor([4, 5], dtype=torch.int64, device=device)),
        broadcast_indices_fn=bcast_single,
    )
    assert torch.equal(state.indices[4], selected[0])
    assert torch.equal(state.indices[5], selected[9])

    # 3. Direct zero-pack gather path (simulating TP4 WordExchange where rank 0..3 hold distinct tie-broken indices).
    for batch in (1, 2):
        rank0_expected = torch.randint(-1, 32768, (batch, 512), dtype=torch.int32, device=device)
        rank1_local = torch.randint(-1, 32768, (batch, 512), dtype=torch.int32, device=device)

        # Build a PreparedGlobalKVIndexBroadcast in direct-gather mode with a mocked 4-rank gather output.
        bcast = object.__new__(PreparedGlobalKVIndexBroadcast)
        bcast.batch = batch
        bcast.topk = 512
        bcast.single = False
        bcast._direct_gather = True
        bcast._gather_cols_bf16 = 256  # 512 bytes/row = result_runtime geometry
        bcast._row_words = 128
        bcast._gather_rows = (batch * 512 * 4) // 512

        def _mock_gather(send_bf16, _r0=rank0_expected):
            # Rank 0 columns occupy [:, :256]; ranks 1..3 hold different bit patterns.
            rows = int(send_bf16.shape[0])
            r0 = _r0.view(torch.bfloat16).view(rows, 256)
            return torch.cat((r0, send_bf16, send_bf16, send_bf16), dim=1).contiguous()

        bcast._gather = _mock_gather

        # Standalone __call__ returns exact rank-0 tensor.
        assert torch.equal(bcast(rank1_local), rank0_expected)

        # Commit on rank 1 with rank 1's divergent selected tensor must persist rank 0's exact bits!
        st_rank1 = GlobalKVIndexState.allocate(slots=4, device=device, topk=512)
        sel_r1 = torch.full((batch * 8, 512), -1, dtype=torch.int32, device=device)
        for bi in range(batch):
            sel_r1[bi * 8 + 2] = rank1_local[bi]
        meta_b = SimpleNamespace(
            query_start_loc=torch.arange(0, batch * 8 + 1, 8, dtype=torch.int32, device=device),
            state_rows=torch.arange(1, batch + 1, dtype=torch.int64, device=device),
        )
        cnt_b = torch.full((batch,), 3, dtype=torch.int32, device=device)
        path_b = torch.tensor([[0, 1, 2, -1, -1, -1, -1, -1]] * batch, dtype=torch.int32, device=device)
        st_rank1.commit(sel_r1, cnt_b, meta_b, accepted_path=path_b, broadcast_indices_fn=bcast)
        for bi in range(batch):
            assert torch.equal(st_rank1.indices[bi + 1], rank0_expected[bi])

    # 4. Callback broadcast_indices_fn (both out-of-place and in-place None return) + AOT + CUDA graph replay!
    override_row = torch.arange(1000, 1512, dtype=torch.int32, device=device)[None, :].contiguous()
    st_cb = GlobalKVIndexState.allocate(slots=4, device=device, topk=512)
    meta_cb = SimpleNamespace(
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32, device=device),
        state_rows=torch.tensor([2], dtype=torch.int64, device=device),
    )
    def _inplace_override(t: torch.Tensor) -> None:
        t.copy_(override_row)
        return None

    st_cb.commit(
        selected[:8],
        torch.tensor([3], dtype=torch.int32, device=device),
        meta_cb,
        accepted_path=accepted_path[:1],
        broadcast_indices_fn=_inplace_override,
    )
    assert torch.equal(st_cb.indices[2], override_row[0])

    # Heliopause AOT compile -> serialize -> reload -> CUDA graph replay for commit()!
    st_aot = GlobalKVIndexState.allocate(slots=4, device=device, topk=512)
    c_mod = _AOTCommitModule(
        st_aot,
        selected[:8].contiguous(),
        torch.tensor([3], dtype=torch.int32, device=device),
        torch.tensor([0, 8], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int64, device=device),
        accepted_path[:1].contiguous(),
        broadcast_fn=_StaticOverrideBroadcast(override_row),
    )
    art = tmp_path / "commit_bcast.bin"
    aot_forward(c_mod).save_compiled_function(str(art))
    with art.open("rb") as fh:
        rel = torch.compiler.load_compiled_function(fh)
    st_aot.reset()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        rel(c_mod)
    st_aot.reset()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(st_aot.indices[1], override_row[0])
    g.reset()


@torch.no_grad()
def test_draft_collapse_and_rmsnorm_without_tap_parity_and_aot(tmp_path):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(321)
    res = torch.randn((7, 4, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
    mix = torch.softmax(torch.randn((7, 4), dtype=torch.float32, device=device, generator=gen), dim=-1)
    w = (0.5 + torch.rand((5120,), dtype=torch.bfloat16, device=device, generator=gen)).contiguous()
    eps = 1e-6

    ref_hh = (res.float() * mix[:, :, None]).sum(1).bfloat16()
    ref_hn = torch.empty_like(ref_hh)
    normalize(ref_hh, w, ref_hn, eps)

    hh, hn = _draft_collapse_and_rmsnorm(res, mix, w, eps)
    hn_fast = _fast_rmsnorm_cuda(ref_hh, w, eps)
    assert float((hh - ref_hh).abs().max().item()) <= 1e-3
    assert float((hn - ref_hn).abs().max().item()) <= 1e-2
    assert float(((hn - ref_hn).float().norm() / ref_hn.float().norm()).item()) < 2e-3
    assert float(((hn_fast - ref_hn).float().norm() / ref_hn.float().norm()).item()) < 2e-3

    m = _AOTCollapseNormModule(res, mix, w, eps)
    art = tmp_path / "collapse_norm.bin"
    aot_forward(m).save_compiled_function(str(art))
    with art.open("rb") as fh:
        rel = torch.compiler.load_compiled_function(fh)
    out_aot = rel(m)
    torch.cuda.synchronize()
    assert torch.equal(out_aot, hn)
