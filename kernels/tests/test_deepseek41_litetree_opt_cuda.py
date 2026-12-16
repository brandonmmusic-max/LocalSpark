# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity, CUDA-graph, and latency tests for LiteTree, VP shortlists, VP verifier, and survival confidence."""

from __future__ import annotations

import concurrent.futures
import os
import threading

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.litetree_solodspark import (
    DraftTreeBatch,
    LiteTreeConfig,
    LiteTreeWeights,
    PreparedLiteTreeScorer,
    PreparedPipelinedShortlistLiteTree,
    PreparedVPMarkovShortlists,
    PreparedVPTreeVerifier,
    build_best_first_trees_batched,
    build_markov_coupled_shortlists,
    compute_tree_depth_survival_confidence,
    hedge_scores_batched,
    litetree_expected_head_shapes,
    make_markov_logits_fn,
    run_shortlists_and_score_pipelined,
    sample_and_match_tree_verify,
)
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight, fp8_markov_head
from hyperflare_recipes.components.prediction_carry import DSPARK_NOISE_TOKEN_ID
from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
from ignition.components.completion import VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState
from ignition.preparation.compilation import compile_forward

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _reference_marginal_markov_shortlists(
    base_logits: torch.Tensor,
    root_id: int,
    *,
    markov_fn,
    top_k: int,
    noise_id: int,
    parent_mix_k: int,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent probability-space marginal mixture reference for Markov-coupled candidate shortlists."""
    depth, vocab = base_logits.shape
    device = base_logits.device
    ids_out = torch.empty((depth, top_k), dtype=torch.int64, device=device)
    lp_out = torch.empty((depth, top_k), dtype=torch.float32, device=device)
    inv_t = 1.0 / temperature if temperature > 0.0 else 1.0
    for d in range(depth):
        if d == 0:
            z = (base_logits[0].float() + markov_fn(torch.tensor([root_id], dtype=torch.int64, device=device))[0].float()) * inv_t
            if 0 <= noise_id < vocab:
                z[noise_id] = -float("inf")
            lp_full = F.log_softmax(z, dim=-1)
        else:
            m = min(parent_mix_k, top_k)
            prev_w = F.softmax(lp_out[d - 1, :m], dim=-1)
            mk_m = markov_fn(ids_out[d - 1, :m]).float()
            z_m = (base_logits[d].float()[None, :] + mk_m) * inv_t
            if 0 <= noise_id < vocab:
                z_m[:, noise_id] = -float("inf")
            p_m = F.softmax(z_m, dim=-1)
            mix_p = (prev_w[:, None] * p_m).sum(dim=0)
            lp_full = torch.log(mix_p.clamp_min(1e-30))
        vals, idx = torch.topk(lp_full, k=top_k, dim=-1)
        ids_out[d] = idx
        lp_out[d] = vals
    return ids_out, lp_out


def _require_cuda():
    if not RUN_CUDA:
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 with CUDA available")


def _make_barrier_gather_fns(world: int, *, counter: list[int] | None = None):
    """Build synchronized multi-rank AllGather mocks for single-GPU TP simulation."""
    barrier = threading.Barrier(world)
    slots: list[torch.Tensor | None] = [None] * world

    def _make_rank(rank: int):
        def _gather(src: torch.Tensor, output: torch.Tensor | None = None, gate: torch.Tensor | None = None):
            if gate is not None and int(gate.item()) == 0:
                return output if output is not None else torch.zeros(
                    (src.shape[0], world * src.shape[1]), dtype=src.dtype, device=src.device
                )
            if counter is not None and rank == 0:
                counter[0] += 1
            slots[rank] = src.detach().clone()
            barrier.wait()
            gathered = torch.cat([s for s in slots if s is not None], dim=1)
            barrier.wait()
            if output is not None:
                output.copy_(gathered)
                return output
            return gathered

        return _gather

    return [_make_rank(r) for r in range(world)]


def _make_synthetic_litetree(
    device: torch.device,
    *,
    vocab: int,
    h_dim: int,
    rank: int,
    mlp_dim: int,
    m_h: int,
    depth: int,
    top_k: int,
    seed: int = 1234,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cfg = LiteTreeConfig(
        top_k=top_k,
        embed_dim=h_dim,
        hidden_dim=h_dim,
        depth=depth,
        rank=rank,
        mlp_dim=mlp_dim,
        hidden_features=m_h,
    )
    head_tensors = {
        name: torch.randn(shape, generator=gen, dtype=torch.float32) * 0.04
        for name, shape in litetree_expected_head_shapes(cfg).items()
    }
    weights = LiteTreeWeights.from_tensors(cfg, head_tensors, device)
    embed_w = torch.empty((vocab, h_dim), dtype=torch.bfloat16, device=device)
    torch.manual_seed(seed + 1)
    embed_w.normal_(0.0, 0.05)
    return cfg, weights, embed_w


# ---------------------------------------------------------------------------
# 1. Probability-Space Marginal Mixture parent_mix_k Parity & Precomputed Depth-0 Shortlists
# ---------------------------------------------------------------------------


def test_parent_mix_k_exact_marginal_mixture_parity_and_precompute_d0():
    """Verify PreparedVPMarkovShortlists parity against the exact probability-space marginal mixture reference."""
    _require_cuda()
    device = torch.device("cuda:0")
    world = 4
    vocab = 129280
    local_v = vocab // world
    rank_dim = 256
    depth = 7
    top_k = 20

    torch.manual_seed(20261215)
    mk_embed = torch.empty((vocab, rank_dim), dtype=torch.bfloat16, device=device).normal_(0.0, 0.14)
    mk_head_bf16 = torch.empty((vocab, rank_dim), dtype=torch.bfloat16, device=device).normal_(0.0, 0.14)
    mk_head_fp8 = fp8_markov_head(mk_head_bf16)

    for batch in (1, 2):
        base_logits = torch.empty((batch, depth, vocab), dtype=torch.bfloat16, device=device).normal_(0.0, 2.0)
        for b_i in range(batch):
            for d_i in range(depth):
                base_logits[b_i, d_i, DSPARK_NOISE_TOKEN_ID] = 50.0
                for p_idx, tok_id in enumerate((17 + d_i, 32340 + d_i, 64670 + d_i, 97010 + d_i, 121000 - d_i)):
                    base_logits[b_i, d_i, tok_id] = 15.0 - p_idx * 0.65
        roots = torch.tensor([1111, 6789][:batch], dtype=torch.int64, device=device)

        for parent_mix_k in (1, 2, 4):
            for head_kind, full_head, temp in (
                ("fp8_T1.0", mk_head_fp8, 1.0),
                ("fp8_T0.7", mk_head_fp8, torch.tensor([0.7, 0.9][:batch], dtype=torch.float32, device=device)),
                ("bf16_T1.0", mk_head_bf16, 1.0),
            ):
                if isinstance(full_head, torch.Tensor):
                    mk_ref_fn = lambda toks, e=mk_embed, h=full_head: F.linear(
                        F.embedding(toks.to(torch.int64), e).float(), h.float()
                    )
                else:
                    mk_ref_fn = make_markov_logits_fn(mk_embed, full_head)

                ref_lp, ref_ids = build_markov_coupled_shortlists(
                    base_logits,
                    roots,
                    top_k=top_k,
                    markov_root_fn=mk_ref_fn,
                    noise_token_id=DSPARK_NOISE_TOKEN_ID,
                    parent_mix_k=parent_mix_k,
                    temperatures=temp,
                )

                # Cross-check against the independent probability-space marginal mixture reference for B=1 T=1.0.
                if batch == 1 and head_kind == "fp8_T1.0":
                    marg_ids, marg_lp = _reference_marginal_markov_shortlists(
                        base_logits[0].float(),
                        int(roots[0].item()),
                        markov_fn=mk_ref_fn,
                        top_k=top_k,
                        noise_id=DSPARK_NOISE_TOKEN_ID,
                        parent_mix_k=parent_mix_k,
                        temperature=1.0,
                    )
                    assert torch.equal(marg_ids, ref_ids[0])
                    torch.testing.assert_close(marg_lp, ref_lp[0], atol=1e-5, rtol=1e-5)

                gather_counter = [0]
                gather_fns = _make_barrier_gather_fns(world, counter=gather_counter)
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
                            parent_mix_k=parent_mix_k,
                            gather_fn=gather_fns[r],
                        )
                    )

                def _run_rank(r: int):
                    shard_b = base_logits[:, :, r * local_v : (r + 1) * local_v].contiguous()
                    return builders[r](shard_b, roots, temperatures=temp)

                with concurrent.futures.ThreadPoolExecutor(max_workers=world) as ex:
                    outs = list(ex.map(_run_rank, range(world)))

                if parent_mix_k in (1, 2):
                    assert gather_counter[0] == depth, f"parent_mix_k={parent_mix_k} used {gather_counter[0]} gathers != {depth}"

                for r, (got_lp, got_ids) in enumerate(outs):
                    assert not bool((got_ids == DSPARK_NOISE_TOKEN_ID).any().item())
                    assert torch.equal(got_ids, ref_ids), f"B={batch} mix={parent_mix_k} {head_kind} rank {r}: IDs mismatch"
                    max_err = float((got_lp - ref_lp).abs().max().item())
                    assert max_err < 1e-4, f"B={batch} mix={parent_mix_k} {head_kind} rank {r}: lp err {max_err}"

                # Verify precompute_markov_d0 produces 0-ULP bit-identical depth-0 results.
                if batch == 1 and head_kind == "fp8_T1.0" and parent_mix_k == 2:
                    precomp_d0 = [builders[r].precompute_markov_d0(roots) for r in range(world)]
                    gather_fns_p = _make_barrier_gather_fns(world)
                    for r in range(world):
                        builders[r]._gather_fn = gather_fns_p[r]

                    def _run_rank_precomp(r: int):
                        shard_b = base_logits[:, :, r * local_v : (r + 1) * local_v].contiguous()
                        return builders[r](shard_b, roots, temperatures=temp, precomputed_markov_d0=precomp_d0[r])

                    with concurrent.futures.ThreadPoolExecutor(max_workers=world) as ex:
                        outs_p = list(ex.map(_run_rank_precomp, range(world)))
                    for r in range(world):
                        assert torch.equal(outs_p[r][1], outs[r][1])
                        torch.testing.assert_close(outs_p[r][0], outs[r][0], atol=0.0, rtol=0.0)

    # Verify default parent_mix_k == 2, single-rank (world_size=1), compile_forward, and CUDA graph capture.
    b1_logits = torch.empty((1, depth, vocab), dtype=torch.bfloat16, device=device).normal_(0.0, 2.0)
    b1_roots = torch.tensor([42], dtype=torch.int64, device=device)
    s_default = PreparedVPMarkovShortlists(
        batch=1,
        depth=depth,
        local_vocab=vocab,
        vocab_size=vocab,
        top_k=top_k,
        start=0,
        world_size=1,
        device=device,
        markov_embed=mk_embed,
        markov_head=mk_head_fp8,
        noise_token_id=DSPARK_NOISE_TOKEN_ID,
    )
    assert s_default.parent_mix_k == 2
    ref_lp_s, ref_ids_s = build_markov_coupled_shortlists(
        b1_logits,
        b1_roots,
        top_k=top_k,
        markov_root_fn=make_markov_logits_fn(mk_embed, mk_head_fp8),
        noise_token_id=DSPARK_NOISE_TOKEN_ID,
        parent_mix_k=2,
    )
    compiled_s = compile_forward(lambda: s_default(b1_logits, b1_roots))
    lp_e, id_e = compiled_s()
    assert torch.equal(id_e, ref_ids_s)
    torch.testing.assert_close(lp_e, ref_lp_s, atol=1e-4, rtol=1e-4)
    lp_e, id_e = lp_e.clone(), id_e.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lp_g, id_g = compiled_s()
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    assert torch.equal(id_g, id_e)
    torch.testing.assert_close(lp_g, lp_e, atol=0.0, rtol=0.0)
    graph.reset()


# ---------------------------------------------------------------------------
# 2. Fused LiteTree + Fused Hedge + Multi-Stream Pipelined Overlap Parity
# ---------------------------------------------------------------------------


def test_litetree_fused_and_pipelined_multistream_parity_and_cuda_graph():
    """Verify fused LiteTree, fused Hedge, prepare_root/hidden, and pipelined multi-stream CUDA-graph parity."""
    _require_cuda()
    device = torch.device("cuda:0")
    vocab, local_v, h_dim, rank_lt, mlp_dim, m_h, rank_mk, depth, top_k = (
        4096, 1024, 512, 128, 128, 32, 64, 7, 20
    )
    _, weights_gpu, embed_gpu = _make_synthetic_litetree(
        device, vocab=vocab, h_dim=h_dim, rank=rank_lt, mlp_dim=mlp_dim, m_h=m_h, depth=15, top_k=top_k
    )
    weights_cpu = LiteTreeWeights.from_tensors(
        weights_gpu.config,
        {k: v.cpu() for k, v in weights_gpu.head.items()},
        torch.device("cpu"),
    )
    embed_cpu = embed_gpu.cpu()

    torch.manual_seed(999)
    mk_embed_gpu = torch.empty((vocab, rank_mk), dtype=torch.bfloat16, device=device).normal_(0.0, 0.12)
    mk_head_bf16 = torch.empty((vocab, rank_mk), dtype=torch.bfloat16, device=device).normal_(0.0, 0.12)
    mk_head_fp8 = fp8_markov_head(mk_head_bf16)
    mk_gate_gpu = torch.randn((15,), dtype=torch.float32, device=device) * 0.5

    for bf16_proj in (False, True):
        for mk_kind in ("none", "bf16_gate", "fp8_nogate"):
            if mk_kind == "none":
                sc_gpu = PreparedLiteTreeScorer(weights_gpu, embed_gpu, bf16_projections=bf16_proj)
                sc_cpu = PreparedLiteTreeScorer(weights_cpu, embed_cpu, bf16_projections=bf16_proj)
            elif mk_kind == "bf16_gate":
                sc_gpu = PreparedLiteTreeScorer(
                    weights_gpu, embed_gpu, markov_embed=mk_embed_gpu, markov_head=mk_head_bf16,
                    markov_gate_logits=mk_gate_gpu, bf16_projections=bf16_proj,
                )
                sc_cpu = PreparedLiteTreeScorer(
                    weights_cpu, embed_cpu, markov_embed=mk_embed_gpu.cpu(), markov_head=mk_head_bf16.cpu(),
                    markov_gate_logits=mk_gate_gpu.cpu(), bf16_projections=bf16_proj,
                )
            else:
                sc_gpu = PreparedLiteTreeScorer(
                    weights_gpu, embed_gpu, markov_embed=mk_embed_gpu, markov_head=mk_head_fp8,
                    bf16_projections=bf16_proj,
                )
                mk_head_fp8_cpu = RowScaledFP8MarkovWeight(mk_head_fp8.values.cpu(), mk_head_fp8.scale.cpu())
                sc_cpu = PreparedLiteTreeScorer(
                    weights_cpu, embed_cpu, markov_embed=mk_embed_gpu.cpu(), markov_head=mk_head_fp8_cpu,
                    bf16_projections=bf16_proj,
                )

            for batch in (1, 2):
                roots = torch.tensor([13, 77][:batch], dtype=torch.int64, device=device)
                hidden = torch.empty((batch, depth, h_dim), dtype=torch.bfloat16, device=device).normal_(0.0, 0.5)
                ids = torch.randint(0, vocab, (batch, depth, top_k), dtype=torch.int64, device=device)
                lp = F.log_softmax(torch.randn((batch, depth, top_k), dtype=torch.float32, device=device), dim=-1)
                seeds = torch.tensor([424242, 987654321][:batch], dtype=torch.int64, device=device)
                starts = torch.tensor([100, 250][:batch], dtype=torch.int64, device=device)
                temps = torch.tensor([1.0, 0.0][:batch], dtype=torch.float32, device=device)

                got_s, got_n = sc_gpu.score(roots, hidden, lp, ids)
                ref_s, ref_n = sc_cpu.score(roots.cpu(), hidden.cpu(), lp.cpu(), ids.cpu())
                tol = 3e-3 if bf16_proj else 1e-4
                torch.testing.assert_close(got_s.cpu(), ref_s, atol=tol, rtol=tol)
                torch.testing.assert_close(got_n.cpu(), ref_n, atol=tol, rtol=tol)

                # Verify standalone parallel hedge_scores_batched matches CPU fallback bit-exact (<1e-5).
                h_gpu = hedge_scores_batched(got_s, ids, lp, seeds, starts, w=0.5, top_p=0.95)
                h_cpu = hedge_scores_batched(got_s.cpu(), ids.cpu(), lp.cpu(), seeds.cpu(), starts.cpu(), w=0.5, top_p=0.95)
                torch.testing.assert_close(h_gpu.cpu(), h_cpu, atol=1e-5, rtol=1e-5)

                # Verify fused score_with_hedge matches score + hedge_scores_batched + temperature==0 bypass!
                f_unhedged, f_none, f_hedged = sc_gpu.score_with_hedge(
                    roots, hidden, lp, ids, seeds=seeds, root_positions=starts, hedge_w=0.5, hedge_top_p=0.95,
                    temperatures=temps,
                )
                torch.testing.assert_close(f_unhedged, got_s, atol=0.0, rtol=0.0)
                torch.testing.assert_close(f_none, got_n, atol=0.0, rtol=0.0)
                exp_hedged = torch.where((temps > 0.0).view(batch, 1, 1, 1), h_gpu, got_s)
                torch.testing.assert_close(f_hedged, exp_hedged, atol=1e-5, rtol=1e-5)

    # Multi-stream pipelined shortlist + LiteTree + Hedge parity & CUDA graph capture (B=1 and B=2, D=1 and D=7).
    aux_stream = torch.cuda.Stream(device=device)
    scorer = PreparedLiteTreeScorer(
        weights_gpu, embed_gpu, markov_embed=mk_embed_gpu, markov_head=mk_head_fp8, bf16_projections=True
    )
    mk_shard = RowScaledFP8MarkovWeight(
        mk_head_fp8.values[:local_v].contiguous(), mk_head_fp8.scale[:local_v].contiguous()
    )

    for batch in (1, 2):
        for test_depth in (1, depth):
            vp_sl = PreparedVPMarkovShortlists(
                batch=batch,
                depth=test_depth,
                local_vocab=local_v,
                vocab_size=vocab,
                top_k=top_k,
                start=0,
                world_size=4,
                device=device,
                markov_embed=mk_embed_gpu,
                markov_head=mk_shard,
                parent_mix_k=2,
                gather_fn=lambda pkt: pkt.repeat(1, 4),
            )
            base_shard = torch.empty((batch, test_depth, local_v), dtype=torch.bfloat16, device=device).normal_(0.0, 2.0)
            roots = torch.tensor([19, 88][:batch], dtype=torch.int64, device=device)
            hidden = torch.empty((batch, test_depth, h_dim), dtype=torch.bfloat16, device=device).normal_(0.0, 0.5)
            seeds = torch.tensor([111111, 222222][:batch], dtype=torch.int64, device=device)
            starts = torch.tensor([50, 75][:batch], dtype=torch.int64, device=device)
            temps = torch.tensor([1.0, 0.8][:batch], dtype=torch.float32, device=device)

            # Sequential reference
            seq_lp, seq_ids = vp_sl(base_shard, roots, temperatures=temps)
            seq_s, seq_n, seq_h = scorer.score_with_hedge(
                roots, hidden, seq_lp, seq_ids, seeds=seeds, root_positions=starts,
                hedge_w=0.5, hedge_top_p=0.95, temperatures=temps,
            )

            # Pipelined with inline start_prepare_hidden + precomputed root/markov_d0
            r_state, mk_d0, pending_r = scorer.start_prepare_root(
                roots, auxiliary_stream_handle=int(aux_stream.cuda_stream), vp_shortlist=vp_sl
            )
            scorer.join_auxiliary([r_state.u_root, mk_d0], pending_r, auxiliary_stream_handle=int(aux_stream.cuda_stream))

            pipelined = PreparedPipelinedShortlistLiteTree(vp_sl, scorer, auxiliary_stream=aux_stream)
            p_lp, p_ids, p_s, p_n, p_h = pipelined(
                base_shard, roots, hidden,
                temperatures=temps, seeds=seeds, root_positions=starts,
                hedge_w=0.5, hedge_top_p=0.95, root_state=r_state, precomputed_markov_d0=mk_d0,
            )
            assert torch.equal(p_ids, seq_ids)
            torch.testing.assert_close(p_lp, seq_lp, atol=0.0, rtol=0.0)
            torch.testing.assert_close(p_s, seq_s, atol=3e-3, rtol=3e-3)
            torch.testing.assert_close(p_n, seq_n, atol=3e-3, rtol=3e-3)
            torch.testing.assert_close(p_h, seq_h, atol=3e-3, rtol=3e-3)

            # Also test with externally forked prepare_hidden (simulating overlap behind draft_head).
            h_state, pending_h = scorer.start_prepare_hidden(
                hidden, auxiliary_stream_handle=int(aux_stream.cuda_stream), anchors=(base_shard,)
            )
            p2_lp, p2_ids, p2_s, p2_n, p2_h = pipelined(
                base_shard, roots, hidden,
                temperatures=temps, seeds=seeds, root_positions=starts,
                hedge_w=0.5, hedge_top_p=0.95, root_state=r_state, hidden_state=h_state,
                precomputed_markov_d0=mk_d0,
            )
            assert torch.equal(p2_ids, seq_ids)
            torch.testing.assert_close(p2_s, p_s, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(p2_h, p_h, atol=1e-5, rtol=1e-5)

    # Full compile_forward + CUDA graph capture & replay (0 allocations on replay) of pipelined multi-stream op!
    vp_sl1 = PreparedVPMarkovShortlists(
        batch=1, depth=depth, local_vocab=local_v, vocab_size=vocab, top_k=top_k,
        start=0, world_size=4, device=device, markov_embed=mk_embed_gpu, markov_head=mk_shard,
        parent_mix_k=2, gather_fn=lambda pkt: pkt.repeat(1, 4),
    )
    pipe1 = PreparedPipelinedShortlistLiteTree(vp_sl1, scorer, auxiliary_stream=aux_stream)
    base_in = torch.empty((1, depth, local_v), dtype=torch.bfloat16, device=device).normal_(0.0, 2.0)
    roots_in = torch.tensor([55], dtype=torch.int64, device=device)
    hidden_in = torch.empty((1, depth, h_dim), dtype=torch.bfloat16, device=device).normal_(0.0, 0.5)
    seeds_in = torch.tensor([777777], dtype=torch.int64, device=device)
    starts_in = torch.tensor([120], dtype=torch.int64, device=device)

    def _graph_step():
        r_st, mk0, pend_r = scorer.start_prepare_root(
            roots_in, auxiliary_stream_handle=int(aux_stream.cuda_stream), vp_shortlist=vp_sl1
        )
        h_st, _ = scorer.start_prepare_hidden(
            hidden_in, auxiliary_stream_handle=int(aux_stream.cuda_stream), anchors=(base_in,)
        )
        scorer.join_auxiliary([r_st.u_root, mk0], pend_r, auxiliary_stream_handle=int(aux_stream.cuda_stream))
        return pipe1(
            base_in, roots_in, hidden_in,
            seeds=seeds_in, root_positions=starts_in, hedge_w=0.5, hedge_top_p=0.95,
            root_state=r_st, hidden_state=h_st, precomputed_markov_d0=mk0,
        )

    compiled_pipe = compile_forward(_graph_step)
    eager_out = [t.clone() for t in compiled_pipe()]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = compiled_pipe()
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    for g_t, e_t in zip(graph_out, eager_out):
        torch.testing.assert_close(g_t, e_t, atol=0.0, rtol=0.0)
    # Mutate inputs and verify replay tracks mutated values!
    base_in.normal_(0.0, 2.0)
    roots_in.fill_(99)
    graph.replay()
    torch.cuda.synchronize()
    ref_mut = _graph_step()
    for g_t, r_t in zip(graph_out, ref_mut):
        torch.testing.assert_close(g_t, r_t, atol=1e-5, rtol=1e-5)
    graph.reset()


# ---------------------------------------------------------------------------
# 3. PreparedVPTreeVerifier raw_lse + Unfiltered Fast Path Parity
# ---------------------------------------------------------------------------


def test_vp_tree_verifier_raw_lse_and_unfiltered_fast_path_parity():
    """Verify exact raw_lse, path_raw_lse, unfiltered fast path, and PreparedVocabularyParallelLogprobs integration."""
    _require_cuda()
    device = torch.device("cuda:0")
    world = 4
    vocab = 129280
    local_v = vocab // world
    batch, nodes = 2, 8

    tokens = torch.tensor(
        [
            [100, 32325, 64650, 96970, 500, 32400, 64700, 97000],
            [200, 1000, 40000, 70000, 100000, 0, 0, 0],
        ],
        dtype=torch.int64,
        device=device,
    )
    parents = torch.tensor(
        [[-1, 0, 0, 1, 1, 2, 3, 4], [-1, 0, 0, 1, 2, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    depths = torch.tensor(
        [[0, 1, 1, 2, 2, 2, 3, 3], [0, 1, 1, 2, 2, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    starts = torch.tensor([42, 128], dtype=torch.int64, device=device)
    positions = torch.where(depths >= 0, starts[:, None] + depths.to(torch.int64), torch.full_like(tokens, -1))
    lengths = torch.tensor([8, 5], dtype=torch.int32, device=device)
    tree = DraftTreeBatch(tokens=tokens, parents=parents, depths=depths, positions=positions, lengths=lengths)

    torch.manual_seed(20261216)
    full_logits = torch.empty((batch, nodes, vocab), dtype=torch.float32, device=device).normal_(0.0, 2.0)
    for b_i in range(batch):
        for u in range(1, int(lengths[b_i].item())):
            p = int(parents[b_i, u].item())
            full_logits[b_i, p, int(tokens[b_i, u].item())] = 14.0 if u % 2 == 1 else 13.5

    ref_raw_lse = torch.logsumexp(full_logits.float(), dim=-1)
    seeds = torch.tensor([987654321, 123456789], dtype=torch.int64, device=device)
    token_limits = torch.tensor([8, 4], dtype=torch.int32, device=device)

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    requests.histogram[0, 32325] = 3
    requests.histogram[0, 96970] = 2
    requests.eos_token_ids[0, 0] = 97000
    requests.eos_count[0] = 1

    scenarios = [
        ("T1.0_unfiltered_fast", 1.0, 1.0, 0.0, -1, 1.0, False, [True, True]),
        ("T1.0_unfiltered_filt", 1.0, 1.0, 0.0, -1, 1.0, True, [True, True]),
        ("T0.6_topP0.90", 0.6, 0.90, 0.0, -1, 1.0, True, [True, True]),
        ("T0.0_greedy_fast", 0.0, 1.0, 0.0, -1, 1.0, False, [True, True]),
        ("T0.0_greedy_filt", 0.0, 1.0, 0.0, -1, 1.0, True, [True, True]),
        ("T1.0_rep1.1_fast_padded", 1.0, 1.0, 0.0, -1, 1.1, False, [True, False]),
        ("T0.8_topK50_minP0.05_rep1.1", 0.8, 0.95, 0.05, 50, 1.1, True, [True, True]),
    ]

    for sc_name, temp, top_p, min_p, top_k, rep, apply_filters, act_list in scenarios:
        requests.parameters.zero_()
        requests.parameters[:, 0] = temp
        requests.parameters[:, 1] = top_p
        requests.parameters[:, 2] = min_p
        requests.parameters[:, 3] = rep
        requests.top_k.fill_(top_k)
        active = torch.tensor(act_list, dtype=torch.bool, device=device)

        gather_fns = _make_barrier_gather_fns(world)
        verifiers = [
            PreparedVPTreeVerifier(
                batch=batch,
                nodes=nodes,
                local_vocab=local_v,
                vocab_size=vocab,
                start=r * local_v,
                world_size=world,
                device=device,
                requests=requests,
                apply_filters=apply_filters,
                compute_raw_lse=True,
                gather_fn=gather_fns[r],
                filter_gather_fn=gather_fns[r],
            )
            for r in range(world)
        ]

        def _run_rank(r: int):
            shard = full_logits[:, :, r * local_v : (r + 1) * local_v].contiguous()
            return verifiers[r](
                tree, shard, seeds=seeds, root_positions=starts, active=active,
                slots=slots, temperature=temp, token_limits=token_limits,
                eos_ids=requests.eos_token_ids, eos_counts=requests.eos_count, carry_block=1,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=world) as ex:
            results = list(ex.map(_run_rank, range(world)))

        if not apply_filters and rep == 1.0:
            triton_ref = sample_and_match_tree_verify(
                tree, seeds=seeds, root_positions=starts, active=active,
                target_logits=full_logits, temperature=temp, token_limits=token_limits,
                row_slot_ids=slots, eos_ids=requests.eos_token_ids, eos_counts=requests.eos_count,
                carry_block=1, compute_carry_top8=False,
            )
            assert torch.equal(results[0].emitted_tokens, triton_ref.emitted_tokens), f"{sc_name}: emitted mismatch"
            assert torch.equal(results[0].path_nodes, triton_ref.path_nodes), f"{sc_name}: path mismatch"
            assert torch.equal(results[0].acceptance.survival, triton_ref.acceptance.survival), f"{sc_name}: survival"

        for r, res in enumerate(results):
            assert res.raw_lse is not None and res.path_raw_lse is not None
            assert res.raw_lse.shape == (batch, nodes) and res.raw_lse.dtype == torch.float32
            assert res.raw_lse.is_contiguous() and res.path_raw_lse.is_contiguous()
            # Check raw_lse matches torch.logsumexp within <= 2 ULPs FP32 even under temp/penalties/filters!
            ulp_diff = (res.raw_lse.view(torch.int32) - ref_raw_lse.view(torch.int32)).abs().max().item()
            assert ulp_diff <= 2, f"{sc_name} rank {r}: raw_lse ULP diff={ulp_diff}"
            expected_path_lse = res.raw_lse.gather(1, res.path_nodes.clamp(0, nodes - 1).long())
            assert torch.equal(res.path_raw_lse, expected_path_lse), f"{sc_name} rank {r}: path_raw_lse gather mismatch"
            if r > 0:
                assert torch.equal(res.raw_lse, results[0].raw_lse)
                assert torch.equal(res.emitted_tokens, results[0].emitted_tokens)
                assert torch.equal(res.path_nodes, results[0].path_nodes)

    # Verify compute_raw_lse=False unfiltered fast path matches emitted_tokens/path_nodes 0-ULP!
    requests.parameters.zero_()
    requests.parameters[:, 0] = 1.0
    requests.parameters[:, 1] = 1.0
    requests.parameters[:, 3] = 1.0
    requests.top_k.fill_(-1)
    active_all = torch.tensor([True, True], dtype=torch.bool, device=device)
    v_with_lse = PreparedVPTreeVerifier(
        batch=batch, nodes=nodes, local_vocab=vocab, vocab_size=vocab, start=0, world_size=1,
        device=device, requests=requests, apply_filters=False, compute_raw_lse=True,
    )
    v_no_lse = PreparedVPTreeVerifier(
        batch=batch, nodes=nodes, local_vocab=vocab, vocab_size=vocab, start=0, world_size=1,
        device=device, requests=requests, apply_filters=False, compute_raw_lse=False,
    )
    res_lse = v_with_lse(
        tree, full_logits, seeds=seeds, root_positions=starts, active=active_all,
        slots=slots, temperature=1.0, token_limits=token_limits,
        eos_ids=requests.eos_token_ids, eos_counts=requests.eos_count,
    )
    res_nolse = v_no_lse(
        tree, full_logits, seeds=seeds, root_positions=starts, active=active_all,
        slots=slots, temperature=1.0, token_limits=token_limits,
        eos_ids=requests.eos_token_ids, eos_counts=requests.eos_count,
    )
    assert res_nolse.raw_lse is None and res_nolse.path_raw_lse is None
    assert torch.equal(res_nolse.emitted_tokens, res_lse.emitted_tokens)
    assert torch.equal(res_nolse.path_nodes, res_lse.path_nodes)

    # Verify PreparedVocabularyParallelLogprobs(..., raw_lse=res.path_raw_lse) matches internal normalization!
    from tests.components.completion_support import completion_outputs

    def _run_logprobs(use_external: bool):
        records = torch.zeros((2, 4, VECTOR_TOKENS_FIELD + 16), dtype=torch.int64, device=device)
        comp = completion_outputs(records)
        comp.requested[0] = 1
        comp.requested[1] = 1
        frame = torch.tensor([0], dtype=torch.int32, device=device)
        epochs = torch.tensor([1, 1], dtype=torch.int64, device=device)
        live = torch.tensor([batch], dtype=torch.int32, device=device)
        # Populate records with emitted tokens from res_lse so logprobs computes chosen + top-k logprobs.
        for b_i in range(batch):
            plen = int(res_lse.path_len[b_i].item())
            records[0, b_i, 0] = 1  # generation
            records[0, b_i, 1] = 1  # status ok
            records[0, b_i, 3] = plen  # emitted count
            for c_i in range(plen):
                records[0, b_i, VECTOR_TOKENS_FIELD + c_i] = int(res_lse.emitted_tokens[b_i, c_i].item())
        flat_logits = full_logits.reshape(batch * nodes, vocab).contiguous()
        sample_idx = (
            torch.arange(batch, device=device, dtype=torch.int64)[:, None] * nodes
            + res_lse.path_nodes.clamp(0, nodes - 1).to(torch.int64)
        ).reshape(-1).contiguous()
        lp_op = PreparedVocabularyParallelLogprobs(
            flat_logits,
            comp,
            slots,
            epochs,
            live,
            frame,
            vocabulary=vocab,
            offset=0,
            runtime=None,
            session=None,
            coordinator=None,
            name="test_vp_lp",
            raw_lse=res_lse.path_raw_lse if use_external else None,
            sample_indices=sample_idx,
            batch=batch,
            width=nodes,
        )
        assert lp_op.external_normalization is use_external
        lp_op.prepare()
        lp_op()
        return comp.logprobs[0, :2].clone()

    lp_int = _run_logprobs(False)
    lp_ext = _run_logprobs(True)
    # Token IDs (even indices) must match 0-ULP and float logprob payloads (odd indices) within 1e-5.
    assert torch.equal(lp_ext[..., 0::2], lp_int[..., 0::2])
    torch.testing.assert_close(
        lp_ext[..., 1::2].contiguous().view(torch.float32),
        lp_int[..., 1::2].contiguous().view(torch.float32),
        atol=1e-5,
        rtol=1e-5,
    )

    # CUDA graph capture + replay (0 allocations on replay).
    def _verify_step():
        r = v_with_lse(
            tree, full_logits, seeds=seeds, root_positions=starts, active=active_all,
            slots=slots, temperature=1.0, token_limits=token_limits,
            eos_ids=requests.eos_token_ids, eos_counts=requests.eos_count,
        )
        return r.emitted_tokens, r.raw_lse, r.path_raw_lse, r.acceptance.survival, r.acceptance.valid

    compiled_v = compile_forward(_verify_step)
    e_tok, e_lse, e_plse, e_surv, e_val = [t.clone() for t in compiled_v()]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_tok, g_lse, g_plse, g_surv, g_val = compiled_v()
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    assert torch.equal(g_tok, e_tok)
    assert torch.equal(g_lse, e_lse)
    assert torch.equal(g_plse, e_plse)
    assert torch.equal(g_surv, e_surv)
    assert torch.equal(g_val, e_val)
    graph.reset()


# ---------------------------------------------------------------------------
# 4. Best-First Prefix Invariant + Exact Depth-Summed Survival Confidence
# ---------------------------------------------------------------------------


def test_tree_prefix_invariant_and_depth_survival_confidence_cuda_graph():
    """Verify 8-node prefix-slice identity across W={2..8} and exact depth-summed survival confidence S_d."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(777)
    batch, rows, k = 2, 7, 20
    scores = F.log_softmax(torch.randn((batch, rows, k + 1, k), dtype=torch.float32, device=device), dim=-1)
    sizing = F.log_softmax(torch.randn((batch, rows, k + 1, k), dtype=torch.float32, device=device), dim=-1)
    ids = torch.stack([
        torch.stack([torch.randperm(500, device=device)[:k] + 10 for _ in range(rows)])
        for _ in range(batch)
    ]).to(torch.int64)
    roots = torch.tensor([5, 11], dtype=torch.int64, device=device)
    starts = torch.tensor([60, 125], dtype=torch.int64, device=device)

    tree8_direct = build_best_first_trees_batched(
        scores, ids, roots, starts, max_budget=8, sizing_scores=sizing
    )
    for w in (2, 3, 4, 5, 6, 8):
        tree_w_direct = build_best_first_trees_batched(
            scores, ids, roots, starts, max_budget=w, sizing_scores=sizing
        )
        tree_w_conf8 = build_best_first_trees_batched(
            scores, ids, roots, starts, max_budget=w, sizing_scores=sizing, confidence_width=8
        )
        # First W nodes MUST be 100% bit-identical to direct W-node build!
        assert torch.equal(tree_w_conf8.tokens, tree_w_direct.tokens)
        assert torch.equal(tree_w_conf8.parents, tree_w_direct.parents)
        assert torch.equal(tree_w_conf8.depths, tree_w_direct.depths)
        assert torch.equal(tree_w_conf8.positions, tree_w_direct.positions)
        assert torch.equal(tree_w_conf8.lengths, tree_w_direct.lengths)
        assert torch.equal(tree_w_conf8.reach_probs, tree_w_direct.reach_probs)
        # Full confidence_width=8 tensors MUST be 100% bit-identical to 8-node build!
        assert tree_w_conf8.confidence_reach_probs is not None
        assert tree_w_conf8.confidence_depths is not None
        assert torch.equal(tree_w_conf8.confidence_reach_probs, tree8_direct.reach_probs)
        assert torch.equal(tree_w_conf8.confidence_depths, tree8_direct.depths)
        # Verify parent[i] < i invariant on every prefix node!
        for b_i in range(batch):
            for u in range(1, w):
                p = int(tree_w_conf8.parents[b_i, u].item())
                assert 0 <= p < u
        # Verify CPU fallback matches GPU bit-for-bit!
        tree_cpu = build_best_first_trees_batched(
            scores.cpu(), ids.cpu(), roots.cpu(), starts.cpu(),
            max_budget=w, sizing_scores=sizing.cpu(), confidence_width=8,
        )
        assert torch.equal(tree_w_conf8.tokens.cpu(), tree_cpu.tokens)
        assert torch.equal(tree_w_conf8.parents.cpu(), tree_cpu.parents)
        assert torch.equal(tree_w_conf8.confidence_depths.cpu(), tree_cpu.confidence_depths)
        torch.testing.assert_close(tree_w_conf8.confidence_reach_probs.cpu(), tree_cpu.confidence_reach_probs, atol=1e-6, rtol=1e-6)

    # Exact depth-summed survival math on branching tree + inactive row + NaN/edge cases!
    # Row 0: branching tree:
    #   depth 0: node 0 (1.0)
    #   depth 1: nodes 1 (0.55), 2 (0.35) -> S_1 = 0.90
    #   depth 2: nodes 3 (0.30), 4 (0.15) -> S_2 = 0.45
    #   depth 3: node 5 (0.18)            -> S_3 = 0.18
    #   depth 4: node 6 (0.09)            -> S_4 = 0.09
    #   depth 5: node 7 (0.03)            -> S_5 = 0.03
    #   depth 6,7: none                   -> S_6 = 0.0, S_7 = 0.0
    # Row 1: inactive -> all 0.0
    rp = torch.tensor(
        [
            [1.0, 0.55, 0.35, 0.30, 0.15, 0.18, 0.09, 0.03],
            [1.0, float("nan"), 0.80, 0.50, 0.20, 0.10, 0.05, 0.02],
        ],
        dtype=torch.float32,
        device=device,
    )
    dep = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 4, 5],
            [0, 1, 1, 2, 3, 4, 5, 6],
        ],
        dtype=torch.int32,
        device=device,
    )
    act = torch.tensor([True, False], dtype=torch.bool, device=device)

    conf_gpu = compute_tree_depth_survival_confidence(rp, dep, act, max_drafts=7)
    conf_cpu = compute_tree_depth_survival_confidence(rp.cpu(), dep.cpu(), act.cpu(), max_drafts=7)
    torch.testing.assert_close(conf_gpu.cpu(), conf_cpu, atol=1e-6, rtol=1e-6)
    assert (conf_gpu >= 0.0).all() and (conf_gpu <= 1.0).all()
    assert torch.equal(conf_gpu[1], torch.zeros((7,), dtype=torch.float32, device=device))

    # Row 0 exact survival ratios & cumulative prefix product == S_d & E[AL] == 1 + sum(S_d) == 1 + sum_{v>=1} rp[v]
    expected_s = torch.tensor([0.90, 0.45, 0.18, 0.09, 0.03, 0.0, 0.0], dtype=torch.float32, device=device)
    expected_c = torch.tensor([0.90, 0.45 / 0.90, 0.18 / 0.45, 0.09 / 0.18, 0.03 / 0.09, 0.0, 0.0], dtype=torch.float32, device=device)
    torch.testing.assert_close(conf_gpu[0], expected_c, atol=1e-6, rtol=1e-6)
    prefix = torch.cumprod(conf_gpu[0], dim=0)
    torch.testing.assert_close(prefix, expected_s, atol=1e-6, rtol=1e-6)
    expected_al = 1.0 + rp[0, 1:].sum()
    torch.testing.assert_close(1.0 + prefix.sum(), expected_al, atol=1e-5, rtol=1e-5)

    # Verify W=5 with confidence_width=8 still populates deeper slots (d=5..7) when tree reaches depth 7!
    chain_scores = torch.full((1, 7, k + 1, k), -10.0, dtype=torch.float32, device=device)
    chain_scores[0, 0, k, 0] = -0.1
    for d_i in range(1, 7):
        chain_scores[0, d_i, 0, 0] = -0.1
    t5 = build_best_first_trees_batched(
        chain_scores, ids[:1], roots[:1], starts[:1], max_budget=5, confidence_width=8
    )
    c_full = compute_tree_depth_survival_confidence(
        t5.confidence_reach_probs, t5.confidence_depths, torch.tensor([True], device=device), max_drafts=7
    )
    # All 7 confidence slots must be live (~exp(-0.1) = 0.9048) even though verification width is W=5!
    assert (c_full[0] > 0.85).all(), f"Depth slots starved when W=5: {c_full[0].tolist()}"

    # CUDA graph capture + replay (0 allocations on replay).
    compiled_c = compile_forward(
        lambda: compute_tree_depth_survival_confidence(t5.confidence_reach_probs, t5.confidence_depths, act[:1], 7)
    )
    c_eager = compiled_c().clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        c_g = compiled_c()
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    torch.testing.assert_close(c_g, c_eager, atol=0.0, rtol=0.0)
    graph.reset()
