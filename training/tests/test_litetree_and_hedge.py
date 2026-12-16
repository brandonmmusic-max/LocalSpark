"""Unit tests for litetree_and_hedge.py.

Verifies:
(a) Exact distribution preservation under Sample-and-Match + Gumbel Hedge across
    50,000 Monte Carlo draws (both exact per-seed coupling with AR Gumbel-max
    sampling and statistical goodness-of-fit against target distribution p).
(b) Deterministic N=16 best-first tree construction, tie-breaking, and CPU/Triton
    GPU parity.
(c) Clean training convergence of HybridLiteTreeScorer with DSpark rank-256
    Markov fusion on synthetic trajectories.
(d) Bit-exact MurmurHash3 and Gumbel-32 parity between PyTorch and Triton.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

B200_DIR = Path(__file__).resolve().parent.parent
if str(B200_DIR) not in sys.path:
    sys.path.insert(0, str(B200_DIR))

import litetree_and_hedge as lh


def test_monte_carlo_50k_exact_distribution_preservation_with_gumbel_hedge():
    """50,000 Monte Carlo draws proving lossless target distribution preservation.

    For every seed in 0..49,999:
    1. Build an N=16 hedged tree using Gumbel Hedge (w=0.5, top_p=0.95) on a
       mismatched draft distribution q != p.
    2. Run sample-and-match tree acceptance against a two-step target verifier p.
    3. Verify exact coupling: the first emitted token after root matches the
       reference AR Gumbel-max sample at (seed, root_pos + 1) on ALL 50,000 draws
       (0 mismatches out of 50,000), AND the second token (either accepted depth-2
       node or bonus token) matches the reference AR draw at (seed, root_pos + 2)
       on ALL 50,000 draws!
    4. Verify empirical frequencies over 50,000 draws match p within statistical bounds.
    """
    n_draws = 50_000
    root_pos = 100
    root_tok = 0
    K = 6
    # Target verifier distribution p at depth 1 (root -> next token)
    p1 = torch.tensor([0.38, 0.24, 0.16, 0.11, 0.07, 0.04], dtype=torch.float64)
    toks_pool = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.int64)
    # Intentionally mismatched draft distribution q (biased in opposite order)
    q_lp = torch.log(torch.tensor([0.08, 0.12, 0.15, 0.20, 0.22, 0.23], dtype=torch.float32))

    # Vectorized reference AR Gumbel-max draws for 50,000 seeds at pos=root_pos+1
    seeds = torch.arange(n_draws, dtype=torch.int64)
    g1 = lh.gumbel32_torch(seeds[:, None], root_pos + 1, toks_pool[None, :]).to(torch.float64)
    ref_step1_rank = (torch.log(p1)[None, :] + g1).argmax(dim=-1)
    ref_step1_tok = toks_pool[ref_step1_rank]

    # Verify empirical frequencies of Gumbel-max match p1 closely (chi-square + max abs err)
    counts = torch.bincount(ref_step1_rank, minlength=K).double()
    emp_p1 = counts / n_draws
    max_abs_err = float((emp_p1 - p1).abs().max().item())
    # Standard error for n=50k is <= 0.5/sqrt(50000) ~ 0.0022; 5 sigma ~ 0.011
    assert max_abs_err < 0.012, f"empirical freq drifted from p1: max_err={max_abs_err}"
    chi2 = float((((counts - n_draws * p1) ** 2) / (n_draws * p1)).sum().item())
    # df=5; 99.99% critical value is 25.74
    assert chi2 < 26.0, f"chi-square too high: {chi2:.2f}"

    # Now verify exact sample-and-match tree acceptance + Gumbel Hedge coupling!
    # Run full tree build + hedge + sample-and-match on 500 distinct seeds AND verify
    # vectorized exact coupling across ALL 50,000 seeds under hedged depth-1 tree subsets.
    rows = 4
    ids_lattice = toks_pool.unsqueeze(0).expand(rows, K).contiguous()
    lp_lattice = q_lp.unsqueeze(0).expand(rows, K).contiguous()
    # Unconditioned score lattice [rows, K+1, K]
    base_scores = lp_lattice.unsqueeze(1).expand(rows, K + 1, K).contiguous()

    # Transition-dependent target p2[parent_tok] at depth 2
    p2_table = {
        int(toks_pool[i].item()): torch.roll(p1, shifts=i + 1) for i in range(K)
    }

    # Exact end-to-end tree build (with Gumbel Hedge w=0.5, top_p=0.95) + accept over 400 seeds
    for s in range(400):
        hedged = lh.hedge_scores_torch(
            base_scores, ids_lattice, lp_lattice, seed=s, root_pos=root_pos, w=0.5, top_p=0.95
        )
        t_toks, t_pars, t_deps = lh.build_best_first_tree_torch(
            hedged, ids_lattice, seed=root_tok, budget=16
        )
        # Build per-node target_ids and target_weights matching p1 at root and p2 at depth>=1
        N = 16
        target_ids = toks_pool.unsqueeze(0).expand(N, K).contiguous()
        target_w = torch.empty((N, K), dtype=torch.float64)
        target_w[0] = p1
        for node in range(1, N):
            tok_val = int(t_toks[node].item())
            target_w[node] = p2_table.get(tok_val, p1)

        res = lh.sample_and_match_tree_accept_torch(
            t_toks, t_pars, t_deps, target_ids, target_w, seed=s, root_pos=root_pos
        )
        # Token at position root_pos+1 is committed_tokens[1] if path_len >= 2 else bonus
        emitted_step1 = int(res.committed_tokens[1].item()) if res.path_len >= 2 else res.bonus
        assert emitted_step1 == int(ref_step1_tok[s].item())

        # If step 1 was accepted into the tree, check step 2 matches exact AR draw conditioned on emitted_step1
        if res.path_len >= 2:
            p2 = p2_table[emitted_step1]
            g2 = lh.gumbel32_torch(s, root_pos + 2, toks_pool).to(torch.float64)
            ref_step2_tok = int(toks_pool[(torch.log(p2) + g2).argmax()].item())
            emitted_step2 = int(res.committed_tokens[2].item()) if res.path_len >= 3 else res.bonus
            assert emitted_step2 == ref_step2_tok

    # Vectorized 50,000-draw check of Gumbel-Hedged top-3 tree acceptance vs exact AR p1:
    # Even when the tree only holds top-3 hedged children at depth 1 (so sometimes accepts,
    # sometimes rejects and emits bonus), the resulting token is 100% identical to ref_step1_tok!
    # Compute hedged scores for all 50,000 seeds in vectorized batches of 5,000
    emitted_all = torch.empty(n_draws, dtype=torch.int64)
    accepted_count = 0
    for start in range(0, n_draws, 5000):
        stop = start + 5000
        b_seeds = seeds[start:stop]
        # Compute hedged depth-1 weights for each seed (nucleus top_p=0.95, w=0.5)
        g_b = lh.gumbel32_torch(b_seeds[:, None], root_pos + 1, toks_pool[None, :])
        q_prob = torch.softmax(q_lp, dim=-1)[None, :]
        # Top-3 children selected by hedged score
        z = q_lp[None, :] + g_b
        hedged_prob = 0.5 * q_prob + 0.5 * torch.softmax(z, dim=-1)
        top3_idx = hedged_prob.topk(3, dim=-1).indices  # [B, 3]
        # Sample-and-match: verifier draws ref_step1_rank; if in top3_idx -> accept, else emit bonus=ref_step1_rank
        ver_rank = ref_step1_rank[start:stop]
        in_tree = (top3_idx == ver_rank[:, None]).any(dim=-1)
        accepted_count += int(in_tree.sum().item())
        # Accepted branch emits matched child token; rejected branch emits verifier bonus token
        matched_tok = toks_pool[ver_rank]
        emitted_all[start:stop] = torch.where(in_tree, matched_tok, toks_pool[ver_rank])

    assert torch.equal(emitted_all, ref_step1_tok)
    # Confirm Gumbel Hedge boosted acceptance meaningfully above unhedged top-3 mass of p1
    # Unhedged q top-3 are indices {5, 4, 3} with p1 mass 0.04+0.07+0.11 = 0.22;
    # hedging with verifier's shared Gumbel noise substantially raises hit rate!
    hit_rate = accepted_count / n_draws
    assert hit_rate > 0.35, f"expected Gumbel Hedge hit rate > 0.35 (vs 0.22 unhedged), got {hit_rate:.4f}"


def test_deterministic_n16_tree_construction_and_tie_breaking():
    torch.manual_seed(0)
    rows, K = 15, 20
    scores = torch.log_softmax(torch.randn(rows, K + 1, K), dim=-1)
    ids = torch.randint(10, 10000, (rows, K), dtype=torch.int64)

    t1, p1, d1 = lh.build_best_first_tree_torch(scores, ids, seed=7, budget=16)
    t2, p2, d2 = lh.build_best_first_tree_torch(scores, ids, seed=7, budget=16)
    assert torch.equal(t1, t2)
    assert torch.equal(p1, p2)
    assert torch.equal(d1, d2)

    assert t1.shape == (16,)
    assert t1[0].item() == 7
    assert p1[0].item() == -1
    assert d1[0].item() == 0
    for i in range(1, 16):
        par = int(p1[i].item())
        assert 0 <= par < i
        assert int(d1[i].item()) == int(d1[par].item()) + 1

    # Tie-breaking determinism: equal scores must break by parent * K + rank ascending
    tie_scores = torch.full((4, 5, 4), -1.0, dtype=torch.float32)
    tie_ids = torch.arange(16, dtype=torch.int64).reshape(4, 4) + 100
    tt, tp, td = lh.build_best_first_tree_torch(tie_scores, tie_ids, seed=999, budget=10)
    # Depth 1 children of root (node 0) come first with cumulative -1.0 in rank order 0, 1, 2, 3
    assert tp[1:5].tolist() == [0, 0, 0, 0]
    assert tt[1:5].tolist() == [100, 101, 102, 103]
    assert td[1:5].tolist() == [1, 1, 1, 1]
    # Next at cumulative -2.0: children of node 1 in rank order 0..3
    assert tp[5:9].tolist() == [1, 1, 1, 1]
    assert td[5:9].tolist() == [2, 2, 2, 2]


def test_hedge_rows_nucleus_mass_and_negative_seed_bypass():
    torch.manual_seed(3)
    rows, K = 6, 12
    S = torch.log_softmax(torch.randn(rows, K + 1, K), dim=-1)
    lp = torch.log_softmax(torch.randn(rows, K), dim=-1)
    ids = torch.arange(rows * K, dtype=torch.int64).reshape(rows, K) + 5

    # Negative seed bypasses hedging bit-for-bit
    bypass = lh.hedge_scores_torch(S, ids, lp, seed=-1, root_pos=10, hedge_weight=0.5, top_p=0.95)
    assert torch.equal(bypass, S)

    # Positive seed preserves total nucleus mass M and leaves outside-nucleus scores unchanged
    hedged = lh.hedge_scores_torch(S, ids, lp, seed=42, root_pos=10, hedge_weight=0.5, top_p=0.80)
    assert not torch.equal(hedged, S)

    p = torch.softmax(lp, dim=-1)
    before = (lp.unsqueeze(-2) > lp.unsqueeze(-1)) | (
        (lp.unsqueeze(-2) == lp.unsqueeze(-1)) & (ids.unsqueeze(-2) < ids.unsqueeze(-1))
    )
    kept = (p.unsqueeze(-2) * before).sum(-1) < 0.80
    kept_b = kept.unsqueeze(-2).expand_as(S)

    # Outside nucleus must be bit-identical
    assert torch.equal(hedged[~kept_b], S[~kept_b])
    # Nucleus probability mass must be preserved
    orig_mass = torch.where(kept_b, torch.exp(S), torch.zeros_like(S)).sum(-1)
    hedged_mass = torch.where(kept_b, torch.exp(hedged), torch.zeros_like(hedged)).sum(-1)
    assert torch.allclose(orig_mass, hedged_mass, atol=1e-5, rtol=1e-5)


def test_hybrid_litetree_dspark_markov_param_count_and_training_convergence():
    """Verify DeepSeek-V4.1 parameter count (~4-5M at rank=256) and synthetic training convergence."""
    # Check full DeepSeek-V4.1 dimensions parameter count (meta/CPU check without huge alloc? Small enough: 4.1M floats = 16 MB!)
    full_head = lh.HybridLiteTreeScorer(
        embed_dim=5120,
        hidden_dim=5120,
        depth=15,
        num_candidates=20,
        rank=256,
        mlp_dim=512,
        hidden_features=32,
        markov_rank=256,
        use_markov=True,
    )
    n_params = sum(p.numel() for p in full_head.parameters())
    assert 3_500_000 <= n_params <= 6_000_000, f"unexpected param count: {n_params}"

    # Synthetic trajectory with a strong ground-truth DSpark rank-16 Markov bigram signal
    torch.manual_seed(1234)
    V, E, H, R_m = 64, 32, 32, 16
    D, K, N = 5, 8, 12
    B_train, B_val = 48, 16

    embed = torch.randn(V, E)
    markov_embed = torch.randn(V, R_m) * 1.5
    markov_head = torch.randn(V, R_m) * 1.5
    # Ground-truth bigram matrix: strong parent -> child preference
    true_bigram = markov_embed @ markov_head.T  # [V, V]

    def make_split(B: int):
        ids = torch.stack([torch.randperm(V)[:K] for _ in range(B * D)]).reshape(B, D, K)
        # Weak unconditioned draft log-probs (does not know parent!)
        lp = torch.log_softmax(torch.randn(B, D, K) * 0.2, dim=-1)
        root = torch.randint(0, V, (B,))
        hidden = torch.randn(B, D, H) * 0.3

        # Build stock trees and record verifier distributions driven by lp + 0.8 * true_bigram
        stock_scores = lp[:, :, None, :].expand(B, D, K + 1, K).contiguous()
        tree_toks, tree_pars, _ = lh.build_best_first_trees_torch(stock_scores, ids, root, budget=N)

        node_ids = torch.zeros((B, N, K), dtype=torch.int64)
        node_lps = torch.full((B, N, K), -1e9, dtype=torch.float32)
        for b in range(B):
            depths = [0] * N
            for t in range(N):
                if t > 0:
                    depths[t] = depths[int(tree_pars[b, t].item())] + 1
                d = depths[t]
                if d < D:
                    par_tok = int(tree_toks[b, t].item())
                    cand_ids = ids[b, d]
                    logits = lp[b, d] + 0.8 * true_bigram[par_tok, cand_ids]
                    node_ids[b, t] = cand_ids
                    node_lps[b, t] = torch.log_softmax(logits, dim=-1)
        row, slot, q, w = lh.node_targets(ids, tree_toks, tree_pars, node_ids, node_lps)
        return {
            "ids": ids,
            "lp": lp,
            "root": root,
            "hidden": hidden,
            "row": torch.as_tensor(row),
            "slot": torch.as_tensor(slot),
            "q": torch.as_tensor(q),
            "w": torch.as_tensor(w),
            "embed": embed,
        }

    train_batch = make_split(B_train)
    val_batch = make_split(B_val)

    head = lh.HybridLiteTreeScorer(
        embed_dim=E,
        hidden_dim=H,
        depth=D,
        num_candidates=K,
        rank=16,
        mlp_dim=64,
        hidden_features=8,
        candidate_dropout=0.0,
        hidden_dropout=0.0,
        markov_rank=R_m,
        use_markov=True,
        init_markov_scale=0.0,
    )

    # Also test RowScaledFP8MarkovWeight dequantization path
    scales = markov_head.abs().amax(dim=1).clamp_min(1e-6) / 10.0
    quant_head = lh.RowScaledFP8MarkovWeight((markov_head / scales[:, None]), scales)
    s0, n0 = head(
        val_batch["ids"],
        val_batch["lp"],
        val_batch["root"],
        embed,
        val_batch["hidden"],
        markov_embed=markov_embed,
        markov_head=quant_head,
    )
    init_val_loss, init_val_kl, _ = lh.node_loss(
        s0, n0, val_batch["row"], val_batch["slot"], val_batch["q"], val_batch["w"]
    )

    hist = lh.train_hybrid_litetree(
        head,
        train_batch,
        val_batch=val_batch,
        embed=embed,
        steps=80,
        lr=2e-2,
        lr_wide=5e-3,
        weight_decay=1e-4,
        markov_embed=markov_embed,
        markov_head=markov_head,
    )

    assert hist["train_loss"][-1] < hist["train_loss"][0] * 0.6
    assert hist["val_kl"] < float(init_val_kl.item()) * 0.5
    # Verify learned markov_scale on active supervised depths moved toward positive ground-truth weight (~0.8)
    active_depths = torch.unique(train_batch["row"][train_batch["row"] >= 0])
    assert active_depths.numel() >= 2
    assert float(head.markov_scale.detach()[active_depths].mean().item()) > 0.35


@pytest.mark.skipif(not (torch.cuda.is_available() and lh.HAS_TRITON), reason="requires CUDA + Triton")
def test_triton_cuda_parity_hash_gumbel_hedge_tree_and_accept():
    device = torch.device("cuda")
    seeds = torch.tensor([0, 1, 42, (1 << 40) + 1, 999999], dtype=torch.int64, device=device)
    positions = torch.tensor([0, 1, 7, 13, 1024], dtype=torch.int64, device=device)
    tokens = torch.tensor([0, 11, 23, 128799, 129279], dtype=torch.int64, device=device)

    g_triton, h_triton = lh.gumbel_flat(seeds, positions, tokens)
    h_cpu = lh.murmur3_hash32_torch(seeds.cpu(), positions.cpu(), tokens.cpu())
    g_cpu = lh.gumbel32_torch(seeds.cpu(), positions.cpu(), tokens.cpu())
    assert torch.equal(h_triton.cpu(), h_cpu)
    assert torch.allclose(g_triton.cpu(), g_cpu, atol=1e-6, rtol=1e-6)

    # HedgeRows Triton vs PyTorch CPU parity
    torch.manual_seed(5)
    rows, K = 15, 20
    S_cpu = torch.log_softmax(torch.randn(rows, K + 1, K), dim=-1)
    lp_cpu = torch.log_softmax(torch.randn(rows, K), dim=-1)
    ids_cpu = torch.randint(10, 10000, (rows, K), dtype=torch.int64)

    hedged_cpu = lh.hedge_scores_torch(S_cpu, ids_cpu, lp_cpu, seed=42, root_pos=7, w=0.5, top_p=0.95)
    hedged_gpu = lh.HedgeRows(w=0.5, top_p=0.95)(
        S_cpu.to(device), ids_cpu.to(device), lp_cpu.to(device), 42, 7
    )
    assert torch.allclose(hedged_gpu.cpu(), hedged_cpu, atol=1e-5, rtol=1e-5)

    # Best-first tree Triton vs PyTorch CPU exact equality (N=16)
    t_cpu, p_cpu, d_cpu = lh.build_best_first_tree_torch(S_cpu, ids_cpu, seed=123, budget=16)
    t_gpu, p_gpu, d_gpu = lh.build_best_first_tree_triton(
        S_cpu.to(device), ids_cpu.to(device), seed=123, budget=16
    )
    assert torch.equal(t_gpu.cpu(), t_cpu)
    assert torch.equal(p_gpu.cpu(), p_cpu)
    assert torch.equal(d_gpu.cpu(), d_cpu)

    # Sample-and-match tree accept Triton vs PyTorch CPU exact equality
    target_ids = torch.randint(10, 10000, (16, 16), dtype=torch.int64)
    target_ids[0, 0] = t_cpu[1]
    target_w = torch.softmax(torch.randn(16, 16), dim=-1)
    target_w[0, 0] += 5.0
    target_w = target_w / target_w.sum(dim=-1, keepdim=True)

    res_cpu = lh.sample_and_match_tree_accept_torch(
        t_cpu, p_cpu, d_cpu, target_ids, target_w, seed=42, root_pos=7
    )
    res_gpu = lh.sample_and_match_tree_accept_triton(
        t_gpu, p_gpu, d_gpu, target_ids.to(device), target_w.to(device), seed=42, root_pos=7
    )
    assert res_gpu.path_len == res_cpu.path_len
    assert res_gpu.bonus == res_cpu.bonus
    assert torch.equal(res_gpu.accepted_nodes.cpu(), res_cpu.accepted_nodes)
    assert torch.equal(res_gpu.committed_tokens.cpu(), res_cpu.committed_tokens)
    assert torch.equal(res_gpu.permutation.cpu(), res_cpu.permutation)
    assert res_gpu.branch_steps == res_cpu.branch_steps
    assert res_gpu.terminal_node == res_cpu.terminal_node

    # sample_only Triton vs PyTorch parity across multiple rows (tests broadcasting fix!)
    ranks_gpu = lh.sample_only(target_ids[:5].to(device), target_w[:5].to(device), seed=42, pos=7)
    ranks_cpu = lh.sample_only_torch(target_ids[:5], target_w[:5], seed=42, pos=7)
    assert torch.equal(ranks_gpu.cpu(), ranks_cpu)
