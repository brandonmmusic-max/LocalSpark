# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity, AOT tracing, and CUDA-graph tests for LiteTree kernels and rank-0 tree broadcast."""

from __future__ import annotations

import concurrent.futures
import os
import threading

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
import torch.nn.functional as F

from hyperflare_recipes.components.litetree_solodspark import (
    DraftTreeBatch,
    LiteTreeConfig,
    LiteTreeWeights,
    PreparedLiteTreeScorer,
    PreparedPipelinedShortlistLiteTree,
    PreparedTreeBroadcast,
    PreparedVPMarkovShortlists,
    build_best_first_trees_batched,
    build_markov_coupled_shortlists,
    litetree_expected_head_shapes,
    make_markov_logits_fn,
    tree_broadcast_words_per_row,
    truncate_draft_trees_batched,
    _litetree_embed_rmsnorm_prior_depth_kernel,
    _litetree_embed_rmsnorm_prior_kernel,
    _litetree_embed_rmsnorm_launch_cfg,
)
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight, fp8_markov_head
from hyperflare_recipes.components.prediction_carry import DSPARK_NOISE_TOKEN_ID
from ignition.preparation.compilation import compile_forward

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _require_cuda() -> None:
    if not RUN_CUDA:
        pytest.skip("Set FLARE_RUN_CUDA_TESTS=1 with a CUDA GPU available")


def _make_barrier_gather_fns(world: int):
    barrier = threading.Barrier(world)
    slots: list[torch.Tensor | None] = [None] * world

    def _make(rank: int):
        def _gather(pkt: torch.Tensor) -> torch.Tensor:
            slots[rank] = pkt.clone()
            barrier.wait()
            gathered = torch.cat([t for t in slots if t is not None], dim=-1)
            barrier.wait()
            return gathered

        return _gather

    return [_make(r) for r in range(world)]


def _make_synthetic_litetree(
    device: torch.device,
    *,
    vocab: int,
    h_dim: int,
    rank: int,
    mlp_dim: int,
    m_h: int = 32,
    depth: int = 15,
    top_k: int = 20,
    seed: int = 1234,
) -> tuple[LiteTreeConfig, LiteTreeWeights, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cfg = LiteTreeConfig(
        top_k=top_k,
        embed_dim=h_dim,
        hidden_dim=h_dim,
        depth=depth,
        rank=rank,
        mlp_dim=mlp_dim,
        hidden_features=m_h,
        mask_token_id=DSPARK_NOISE_TOKEN_ID,
    )
    shapes = litetree_expected_head_shapes(cfg)
    raw = {name: torch.randn(shape, generator=g, dtype=torch.float32) * 0.05 for name, shape in shapes.items()}
    weights = LiteTreeWeights.from_tensors(cfg, raw, device)
    embed = (torch.randn((vocab, h_dim), generator=g, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    return cfg, weights, embed


def _assert_trees_bit_exact(actual: DraftTreeBatch, expected: DraftTreeBatch, *, ctx: str = "") -> None:
    assert torch.equal(actual.tokens, expected.tokens), f"{ctx}: tokens mismatch"
    assert torch.equal(actual.parents, expected.parents), f"{ctx}: parents mismatch"
    assert torch.equal(actual.depths, expected.depths), f"{ctx}: depths mismatch"
    assert torch.equal(actual.positions, expected.positions), f"{ctx}: positions mismatch"
    assert torch.equal(actual.lengths, expected.lengths), f"{ctx}: lengths mismatch"

    if expected.reach_probs is None:
        assert actual.reach_probs is None, f"{ctx}: expected reach_probs=None"
    else:
        assert actual.reach_probs is not None
        assert torch.equal(
            actual.reach_probs.contiguous().view(torch.int32),
            expected.reach_probs.contiguous().view(torch.int32),
        ), f"{ctx}: reach_probs bit mismatch"

    if expected.selected_budget is None:
        assert actual.selected_budget is None, f"{ctx}: expected selected_budget=None"
    else:
        assert actual.selected_budget is not None
        assert torch.equal(actual.selected_budget, expected.selected_budget), f"{ctx}: selected_budget mismatch"

    if expected.confidence_reach_probs is None:
        assert actual.confidence_reach_probs is None, f"{ctx}: expected confidence_reach_probs=None"
    else:
        assert actual.confidence_reach_probs is not None
        assert torch.equal(
            actual.confidence_reach_probs.contiguous().view(torch.int32),
            expected.confidence_reach_probs.contiguous().view(torch.int32),
        ), f"{ctx}: confidence_reach_probs bit mismatch"

    if expected.confidence_depths is None:
        assert actual.confidence_depths is None, f"{ctx}: expected confidence_depths=None"
    else:
        assert actual.confidence_depths is not None
        assert torch.equal(actual.confidence_depths, expected.confidence_depths), f"{ctx}: confidence_depths mismatch"


# ---------------------------------------------------------------------------
# 1. parent_mix_k=1 VP Shortlist Exact Parity + Pipelined LiteTree + CUDA Graph
# ---------------------------------------------------------------------------


def test_vp_shortlist_mix1_exact_parity_and_pipelined_cuda_graph():
    """Verify parent_mix_k=1 TP4 exact top-K parity, precompute_d0, and pipelined CUDA-graph replay."""
    _require_cuda()
    device = torch.device("cuda:0")
    world = 4
    vocab = 129280
    local_v = vocab // world
    depth = 7
    top_k = 20
    mk_rank = 64

    torch.manual_seed(20261215)
    mk_embed = torch.empty((vocab, mk_rank), dtype=torch.bfloat16, device=device).normal_(0.0, 0.12)
    mk_head_bf16 = torch.empty((vocab, mk_rank), dtype=torch.bfloat16, device=device).normal_(0.0, 0.12)
    mk_head_fp8 = fp8_markov_head(mk_head_bf16)

    for batch in (1, 2):
        base_logits = torch.empty((batch, depth, vocab), dtype=torch.bfloat16, device=device).normal_(0.0, 2.0)
        roots = torch.tensor([42, 1337][:batch], dtype=torch.int64, device=device)
        for head_kind, full_head, temp in (
            ("fp8_T1.0", mk_head_fp8, 1.0),
            ("fp8_T0.7", mk_head_fp8, 0.7),
            ("bf16_T0.0", mk_head_bf16, 0.0),
        ):
            if isinstance(full_head, torch.Tensor):
                head_f32 = full_head.float()
                mk_ref_fn = lambda toks, _h=head_f32: F.linear(F.embedding(toks, mk_embed).float(), _h)
            else:
                mk_ref_fn = make_markov_logits_fn(mk_embed, full_head)
            ref_lp, ref_ids = build_markov_coupled_shortlists(
                base_logits,
                roots,
                top_k=top_k,
                markov_root_fn=mk_ref_fn,
                noise_token_id=DSPARK_NOISE_TOKEN_ID,
                parent_mix_k=1,
                temperatures=temp,
            )
            gather_fns = _make_barrier_gather_fns(world)
            builders = []
            for r in range(world):
                if isinstance(full_head, torch.Tensor):
                    h_shard = full_head[r * local_v : (r + 1) * local_v].contiguous()
                else:
                    h_shard = RowScaledFP8MarkovWeight(
                        full_head.values[r * local_v : (r + 1) * local_v].contiguous(),
                        full_head.scale[r * local_v : (r + 1) * local_v].contiguous(),
                    )
                builders.append(
                    PreparedVPMarkovShortlists(
                        batch=batch,
                        depth=depth,
                        local_vocab=local_v,
                        vocab_size=vocab,
                        top_k=top_k,
                        start=r * local_v,
                        world_size=world,
                        device=device,
                        markov_embed=mk_embed,
                        markov_head=h_shard,
                        noise_token_id=DSPARK_NOISE_TOKEN_ID,
                        parent_mix_k=1,
                        gather_fn=gather_fns[r],
                    )
                )

            precomp = [builders[r].precompute_markov_d0(roots) for r in range(world)]

            def _run_rank(r: int):
                shard_b = base_logits[:, :, r * local_v : (r + 1) * local_v].contiguous()
                return builders[r](shard_b, roots, temperatures=temp, precomputed_markov_d0=precomp[r])

            with concurrent.futures.ThreadPoolExecutor(max_workers=world) as ex:
                outs = list(ex.map(_run_rank, range(world)))

            for r, (got_lp, got_ids) in enumerate(outs):
                assert torch.equal(got_ids, ref_ids), f"B={batch} {head_kind} r={r}: top-K ID mismatch"
                assert float((got_lp - ref_lp).abs().max().item()) < 1e-4

    # Verify full production-dim (H=5120, R=512, MLP_DIM=512) pipelined mix1 in FP32 (<=1e-5) and BF16 + CUDA graph.
    _, weights_gpu, embed_gpu = _make_synthetic_litetree(
        device, vocab=4096, h_dim=5120, rank=512, mlp_dim=512, m_h=32, depth=15, top_k=top_k
    )
    mk_e_sm = torch.empty((4096, 64), dtype=torch.bfloat16, device=device).normal_(0.0, 0.12)
    mk_h_sm = fp8_markov_head(torch.empty((4096, 64), dtype=torch.bfloat16, device=device).normal_(0.0, 0.12))
    vp = PreparedVPMarkovShortlists(
        batch=1,
        depth=depth,
        local_vocab=4096,
        vocab_size=4096,
        top_k=top_k,
        start=0,
        world_size=1,
        device=device,
        markov_embed=mk_e_sm,
        markov_head=mk_h_sm,
        noise_token_id=4095,
        parent_mix_k=1,
    )
    aux = torch.cuda.Stream(device=device, priority=-1)
    logits_sm = torch.empty((1, depth, 4096), dtype=torch.bfloat16, device=device).normal_(0.0, 1.5)
    roots_sm = torch.tensor([17], dtype=torch.int64, device=device)
    hidden_sm = torch.empty((1, depth, 5120), dtype=torch.bfloat16, device=device).normal_(0.0, 0.3)
    seeds_sm = torch.tensor([987654321], dtype=torch.int64, device=device)
    rpos_sm = torch.tensor([2048], dtype=torch.int64, device=device)
    temps_sm = torch.tensor([1.0], dtype=torch.float32, device=device)

    for bf16_proj in (False, True):
        scorer = PreparedLiteTreeScorer(
            weights_gpu, embed_gpu, markov_embed=mk_e_sm, markov_head=mk_h_sm, bf16_projections=bf16_proj
        )
        pipe = PreparedPipelinedShortlistLiteTree(vp, scorer, auxiliary_stream=aux)
        ref_lp, ref_ids = vp(logits_sm, roots_sm, temperatures=temps_sm)
        ref_sc, ref_nn, ref_hd = scorer.score_with_hedge(
            roots_sm,
            hidden_sm,
            ref_lp,
            ref_ids,
            seeds=seeds_sm,
            root_positions=rpos_sm,
            hedge_w=0.5,
            hedge_top_p=0.95,
            temperatures=temps_sm,
        )
        compiled_pipe = compile_forward(
            lambda _pipe=pipe: _pipe(
                logits_sm,
                roots_sm,
                hidden_sm,
                temperatures=temps_sm,
                seeds=seeds_sm,
                root_positions=rpos_sm,
                hedge_w=0.5,
                hedge_top_p=0.95,
            )
        )
        got_lp, got_ids, got_sc, got_nn, got_hd = compiled_pipe()
        assert torch.equal(got_ids, ref_ids)
        torch.testing.assert_close(got_lp, ref_lp, atol=1e-5, rtol=1e-5)
        tol = 1e-2 if bf16_proj else 5e-5
        torch.testing.assert_close(got_sc, ref_sc, atol=tol, rtol=tol)
        torch.testing.assert_close(got_nn, ref_nn, atol=tol, rtol=tol)
        torch.testing.assert_close(got_hd, ref_hd, atol=tol, rtol=tol)

        if bf16_proj:
            ref_snap = (got_lp.clone(), got_ids.clone(), got_sc.clone(), got_nn.clone(), got_hd.clone())
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_lp, g_ids, g_sc, g_nn, g_hd = compiled_pipe()
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            assert torch.equal(g_ids, ref_snap[1])
            torch.testing.assert_close(g_lp, ref_snap[0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(g_sc, ref_snap[2], atol=0.0, rtol=0.0)
            torch.testing.assert_close(g_nn, ref_snap[3], atol=0.0, rtol=0.0)
            torch.testing.assert_close(g_hd, ref_snap[4], atol=0.0, rtol=0.0)
            graph.reset()


# ---------------------------------------------------------------------------
# 2. Single-Pass Embed RMSNorm & Split-R/Split-M Wave Numerical Parity
# ---------------------------------------------------------------------------


def test_embed_rmsnorm_single_pass_all_dimensions_parity():
    """Verify single-pass and fallback embed RMSNorm + prior dot parity across H in {512, 2048, 5120, 10240}."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(77)
    vocab = 512
    batch = 2
    depth = 4
    k = 20

    for h_dim in (512, 2048, 5120, 10240):
        embed = torch.randn((vocab, h_dim), dtype=torch.bfloat16, device=device) * 0.5
        prior_w = torch.randn((h_dim,), dtype=torch.float32, device=device) * 0.1
        ids = torch.randint(0, vocab, (batch, depth, k), dtype=torch.int64, device=device)
        block_h, nw = _litetree_embed_rmsnorm_launch_cfg(h_dim)

        for out_bf16 in (False, True):
            out_dtype = torch.bfloat16 if out_bf16 else torch.float32
            out_emb_d = torch.empty((batch * k, h_dim), dtype=out_dtype, device=device)
            out_pri_d = torch.empty((batch, depth, k), dtype=torch.float32, device=device)
            _litetree_embed_rmsnorm_prior_depth_kernel[(batch * k,)](
                embed,
                ids,
                prior_w,
                out_emb_d,
                out_pri_d,
                embed.stride(0),
                2,
                TOTAL_DEPTH=depth,
                K=k,
                VOCAB=vocab,
                H=h_dim,
                BLOCK_H=block_h,
                OUT_BF16=out_bf16,
                num_warps=nw,
            )
            src_ref = embed[ids[:, 2].reshape(-1)].float()
            inv_rms = torch.rsqrt((src_ref * src_ref).mean(dim=-1, keepdim=True) + 1e-5)
            emb_ref = src_ref * inv_rms
            pri_ref = (emb_ref * prior_w[None, :]).sum(dim=-1).view(batch, k)
            if out_bf16:
                torch.testing.assert_close(out_emb_d.float(), emb_ref.to(torch.bfloat16).float(), atol=1e-3, rtol=1e-3)
            else:
                torch.testing.assert_close(out_emb_d, emb_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out_pri_d[:, 2], pri_ref, atol=1e-4, rtol=1e-4)

            # Verify dense row mode (IS_EMBED=False, COMPUTE_PRIOR=False) used by prepare_hidden.
            dense_in = torch.randn((batch * depth, h_dim), dtype=torch.bfloat16, device=device) * 0.5
            dense_out = torch.empty((batch * depth, h_dim), dtype=out_dtype, device=device)
            _litetree_embed_rmsnorm_prior_kernel[(batch * depth,)](
                dense_in,
                dense_in,
                prior_w,
                dense_out,
                out_pri_d,
                dense_in.stride(0),
                VOCAB=1,
                H=h_dim,
                BLOCK_H=block_h,
                IS_EMBED=False,
                OUT_BF16=out_bf16,
                COMPUTE_PRIOR=False,
                num_warps=nw,
            )
            d_ref = dense_in.float()
            d_ref = d_ref * torch.rsqrt((d_ref * d_ref).mean(dim=-1, keepdim=True) + 1e-5)
            if out_bf16:
                torch.testing.assert_close(dense_out.float(), d_ref.to(torch.bfloat16).float(), atol=1e-3, rtol=1e-3)
            else:
                torch.testing.assert_close(dense_out, d_ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Warp-Wide INT64-Ordered FP64 Best-First Tree Builder Bit-Exact Parity
# ---------------------------------------------------------------------------


def test_best_first_tree_warp_argmax_bit_exact_parity():
    """Verify 0-ULP bit-exact parity of GPU warp-argmax tree builder vs CPU reference across all regimes."""
    _require_cuda()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(20261215)
    depth = 7
    k = 20
    slots = k + 1
    vocab = 129280

    for batch in (1, 2):
        for kind in ("random", "tied", "all_equal", "neg_zero", "extreme_neginf", "sparse_valid"):
            for width in (1, 4, 5, 6, 8, 10, 12, 16, 40):
                if kind == "random":
                    scores = torch.randn((batch, depth, slots, k), generator=gen, dtype=torch.float32) - 2.0
                    sizing = torch.randn((batch, depth, slots, k), generator=gen, dtype=torch.float32) - 2.0
                elif kind == "tied":
                    scores = torch.randint(-4, 0, (batch, depth, slots, k), generator=gen).float() * 0.5
                    sizing = scores.clone()
                elif kind == "all_equal":
                    scores = torch.full((batch, depth, slots, k), -1.25, dtype=torch.float32)
                    sizing = torch.full((batch, depth, slots, k), -0.75, dtype=torch.float32)
                elif kind == "neg_zero":
                    scores = torch.zeros((batch, depth, slots, k), dtype=torch.float32)
                    scores[:, :, :, ::2] = -0.0
                    sizing = torch.full((batch, depth, slots, k), -0.5, dtype=torch.float32)
                elif kind == "extreme_neginf":
                    scores = torch.full((batch, depth, slots, k), -float("inf"), dtype=torch.float32)
                    scores[:, 0, slots - 1, :3] = torch.tensor([-0.1, -0.2, -0.3])
                    sizing = scores.clone()
                else:
                    scores = torch.full((batch, depth, slots, k), -float("inf"), dtype=torch.float32)
                    scores[:, :, :, :2] = torch.randn((batch, depth, slots, 2), generator=gen) - 1.0
                    sizing = scores.clone()

                ids = torch.randint(0, vocab, (batch, depth, k), generator=gen, dtype=torch.int64)
                roots = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64)
                starts = torch.tensor([32768, 12345][:batch], dtype=torch.int64)
                budgets = torch.tensor([width, max(1, width - 2)][:batch], dtype=torch.int32)
                max_odd = torch.tensor([max(1, width // 2), width][:batch], dtype=torch.int32)
                conf_w = max(width, 8) if width <= 16 else width

                cpu_tree = build_best_first_trees_batched(
                    scores,
                    ids,
                    roots,
                    starts,
                    max_budget=width,
                    budgets=budgets,
                    max_odd_nodes=max_odd,
                    sizing_scores=sizing,
                    confidence_width=conf_w,
                )
                gpu_tree = build_best_first_trees_batched(
                    scores.to(device),
                    ids.to(device),
                    roots.to(device),
                    starts.to(device),
                    max_budget=width,
                    budgets=budgets.to(device),
                    max_odd_nodes=max_odd.to(device),
                    sizing_scores=sizing.to(device),
                    confidence_width=conf_w,
                )
                gpu_on_cpu = DraftTreeBatch(
                    tokens=gpu_tree.tokens.cpu(),
                    parents=gpu_tree.parents.cpu(),
                    depths=gpu_tree.depths.cpu(),
                    positions=gpu_tree.positions.cpu(),
                    lengths=gpu_tree.lengths.cpu(),
                    reach_probs=gpu_tree.reach_probs.cpu() if gpu_tree.reach_probs is not None else None,
                    selected_budget=gpu_tree.selected_budget.cpu() if gpu_tree.selected_budget is not None else None,
                    confidence_reach_probs=(
                        gpu_tree.confidence_reach_probs.cpu()
                        if gpu_tree.confidence_reach_probs is not None
                        else None
                    ),
                    confidence_depths=(
                        gpu_tree.confidence_depths.cpu() if gpu_tree.confidence_depths is not None else None
                    ),
                )
                _assert_trees_bit_exact(gpu_on_cpu, cpu_tree, ctx=f"B={batch} {kind} W={width}")


# ---------------------------------------------------------------------------
# 4. PreparedTreeBroadcast: Rank-0 Consensus, Fake-Tensor Tracing & CUDA Graph
# ---------------------------------------------------------------------------


def test_prepared_tree_broadcast_rank0_consensus_aot_and_cuda_graph():
    """Verify bit-exact rank-0 tree consensus, multi-row wrap, optional fields, AOT tracing, and CUDA graphs."""
    _require_cuda()
    device = torch.device("cuda:0")
    world = 4
    torch.manual_seed(4242)

    # 4a. Single-rank no-op returns the exact input object without launching work.
    noop_bc = PreparedTreeBroadcast(batch=1, width=8, world_size=1, device=device)
    dummy_tree = DraftTreeBatch(
        tokens=torch.arange(8, dtype=torch.int64, device=device)[None, :],
        parents=torch.tensor([[-1, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.int32, device=device),
        depths=torch.arange(8, dtype=torch.int32, device=device)[None, :],
        positions=torch.arange(100, 108, dtype=torch.int64, device=device)[None, :],
        lengths=torch.tensor([8], dtype=torch.int32, device=device),
    )
    assert noop_bc(dummy_tree) is dummy_tree

    # 4b. Multi-rank consensus: corrupt ranks 1..3 completely and verify rank 0 overwrites them bit-for-bit.
    for batch in (1, 2):
        for width, conf_w, prw in (
            (5, 8, None),      # wide confidence (CW > W), single-row packet
            (8, 8, None),      # standard W=8, single-row packet
            (12, 12, 32),      # multi-row wrap (narrow 32-word channel like sampling_runtime)
            (16, 16, 64),      # W=16 multi-row wrap
        ):
            assert tree_broadcast_words_per_row(width, conf_w) == 4 + 4 * width + 2 * conf_w
            scores = torch.randn((batch, 7, 21, 20), dtype=torch.float32, device=device) - 1.5
            ids = torch.randint(0, 129280, (batch, 7, 20), dtype=torch.int64, device=device)
            roots = torch.randint(0, 129280, (batch,), dtype=torch.int64, device=device)
            # Include a > 2^32 root position to verify full 64-bit root_pos pack/unpack.
            starts = torch.tensor([(1 << 33) + 777, 32768][:batch], dtype=torch.int64, device=device)
            budgets = torch.tensor([max(2, width - 1), width][:batch], dtype=torch.int32, device=device)
            rank0_full = build_best_first_trees_batched(
                scores,
                ids,
                roots,
                starts,
                max_budget=width,
                budgets=budgets,
                sizing_scores=scores - 0.25,
                confidence_width=conf_w,
            )
            # Also test truncated trees where reach_probs differs from confidence_reach_probs.
            rank0_trunc = truncate_draft_trees_batched(
                rank0_full, torch.tensor([max(1, width - 2), max(1, width - 1)][:batch], dtype=torch.int32, device=device)
            )
            rank0_minimal = DraftTreeBatch(
                tokens=rank0_full.tokens,
                parents=rank0_full.parents,
                depths=rank0_full.depths,
                positions=rank0_full.positions,
                lengths=rank0_full.lengths,
                reach_probs=None,
                selected_budget=None,
                confidence_reach_probs=None,
                confidence_depths=None,
            )

            for variant_name, rank0_tree in (("full", rank0_full), ("trunc", rank0_trunc), ("minimal", rank0_minimal)):
                for pass_starts in (True, False):
                    gather_fns = _make_barrier_gather_fns(world)
                    bcs = [
                        PreparedTreeBroadcast(
                            batch=batch,
                            width=width,
                            confidence_width=conf_w,
                            world_size=world,
                            device=device,
                            gather_fn=gather_fns[r],
                            packet_row_words=prw,
                        )
                        for r in range(world)
                    ]

                    per_rank_trees = [rank0_tree]
                    for r in range(1, world):
                        # Deliberately corrupt EVERY field on ranks 1..3 to simulate severe divergence.
                        per_rank_trees.append(
                            DraftTreeBatch(
                                tokens=torch.full_like(rank0_tree.tokens, 9999 + r),
                                parents=torch.full_like(rank0_tree.parents, -1),
                                depths=torch.full_like(rank0_tree.depths, -1),
                                positions=torch.full_like(rank0_tree.positions, -1),
                                lengths=torch.ones_like(rank0_tree.lengths),
                                reach_probs=(
                                    torch.zeros_like(rank0_tree.reach_probs)
                                    if rank0_tree.reach_probs is not None
                                    else None
                                ),
                                selected_budget=(
                                    torch.ones_like(rank0_tree.selected_budget)
                                    if rank0_tree.selected_budget is not None
                                    else None
                                ),
                                confidence_reach_probs=(
                                    torch.zeros_like(rank0_tree.confidence_reach_probs)
                                    if rank0_tree.confidence_reach_probs is not None
                                    else None
                                ),
                                confidence_depths=(
                                    torch.full_like(rank0_tree.confidence_depths, -1)
                                    if rank0_tree.confidence_depths is not None
                                    else None
                                ),
                            )
                        )

                    def _run_rank(r: int):
                        return bcs[r](per_rank_trees[r], starts=starts if pass_starts else None)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=world) as ex:
                        outs = list(ex.map(_run_rank, range(world)))

                    for r, out_tree in enumerate(outs):
                        _assert_trees_bit_exact(
                            out_tree,
                            rank0_tree,
                            ctx=f"B={batch} W={width} CW={conf_w} prw={prw} {variant_name} starts={pass_starts} r={r}",
                        )

    # 4c. Fake-tensor tracing + compile_forward + CUDA graph capture/replay (0 allocations on replay).
    def _mock_gather(pkt: torch.Tensor) -> torch.Tensor:
        return torch.cat([pkt, pkt + 1.0, pkt + 2.0, pkt + 3.0], dim=-1)

    bc = PreparedTreeBroadcast(
        batch=1,
        width=8,
        confidence_width=8,
        world_size=4,
        device=device,
        gather_fn=_mock_gather,
    )
    scores = torch.randn((1, 7, 21, 20), dtype=torch.float32, device=device) - 1.5
    ids = torch.randint(0, 129280, (1, 7, 20), dtype=torch.int64, device=device)
    roots = torch.tensor([42], dtype=torch.int64, device=device)
    starts = torch.tensor([32768], dtype=torch.int64, device=device)
    tree = build_best_first_trees_batched(
        scores, ids, roots, starts, max_budget=8, budgets=torch.tensor([8], dtype=torch.int32, device=device),
        sizing_scores=scores, confidence_width=8,
    )

    with FakeTensorMode():
        fake_tree = DraftTreeBatch(
            tokens=torch.empty((1, 8), dtype=torch.int64, device=device),
            parents=torch.empty((1, 8), dtype=torch.int32, device=device),
            depths=torch.empty((1, 8), dtype=torch.int32, device=device),
            positions=torch.empty((1, 8), dtype=torch.int64, device=device),
            lengths=torch.empty((1,), dtype=torch.int32, device=device),
            reach_probs=torch.empty((1, 8), dtype=torch.float32, device=device),
            selected_budget=torch.empty((1,), dtype=torch.int32, device=device),
            confidence_reach_probs=torch.empty((1, 8), dtype=torch.float32, device=device),
            confidence_depths=torch.empty((1, 8), dtype=torch.int32, device=device),
        )
        fake_starts = torch.empty((1,), dtype=torch.int64, device=device)
        fake_out = bc(fake_tree, starts=fake_starts)
        assert fake_out.tokens.shape == (1, 8)
        assert fake_out.positions.shape == (1, 8)
        assert fake_out.confidence_reach_probs is not None and fake_out.confidence_reach_probs.shape == (1, 8)

    def _flat_step():
        out = bc(tree, starts=starts)
        return (
            out.tokens,
            out.parents,
            out.depths,
            out.positions,
            out.lengths,
            out.reach_probs,
            out.selected_budget,
            out.confidence_reach_probs,
            out.confidence_depths,
        )

    compiled_bc = compile_forward(_flat_step)
    eager_out = tuple(x.clone() for x in compiled_bc())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = compiled_bc()
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    for go, eo in zip(graph_out, eager_out):
        if go.dtype == torch.float32:
            assert torch.equal(go.view(torch.int32), eo.view(torch.int32))
        else:
            assert torch.equal(go, eo)
    graph.reset()
