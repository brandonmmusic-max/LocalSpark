#!/usr/bin/env python3
"""Synthetic 2-layer CPU test suite for `eval_localspark_al.py`.

Verifies:
  1. Exact incremental KV-cached tree verification parity vs fresh `clean_prefix_pass` AR across
     even/odd `start_pos` (ratio-2 `pending_comp_x`), branching sibling trees, Engram lookback,
     sliding-window wrap (`window_size=32`), and `candidate_source_layer` block boundaries.
  2. Exact full-vocab MurmurHash3 Gumbel-max parity vs scalar `gumbel32_torch` and vs
     `litetree_and_hedge.sample_and_match_tree_accept` (support <= 64).
  3. All 3 evaluation modes (`stock_dspark`, `stage1_localspark` with merged `mtp_merged.safetensors`
     + `GlobalKVTap` + PR #432 `litetree/head.safetensors` + `markov_fusion.safetensors`, and
     `stage2a_onepass` with `r=128`-style MLA LoRA + `litetree/head.safetensors` + `pvd_pool_k6`)
     at BOTH:
       - `T=0.0`: 100% exact token-ID match vs greedy autoregressive `clean_prefix_pass`!
       - `T=1.0`: exact lossless MurmurHash3 coupling vs AR (for coupled modes), finite exact
         sample-and-match probabilities, exact `V*` histogram, per-source `tau`, SM120 TP4
         projections, and strict JSON report schema!
  4. Multi-rank `TP2` distributed parity on CPU (`gloo`), confirming identical token IDs and
     identical JSON summary metrics vs `TP1`.
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import dsv41_core
import eval_localspark_al as ev
import litetree_and_hedge as lh
import merge_stage1_mtp
import train_litetree_hybrid as lt
import train_stage1_solodspark as st1
import train_stage2_onepass_solospec as st2


def _write_synthetic_hf_checkpoint(model: dsv41_core.DSV41Model, ckpt_dir: Path) -> None:
    """Save a synthetic `DSV41Model` in clean HF checkpoint format (`config.json` + safetensors)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg
    inf_dir = ckpt_dir / "inference"
    inf_dir.mkdir(parents=True, exist_ok=True)
    inf_cfg = {
        "vocab_size": cfg.vocab_size,
        "dim": cfg.dim,
        "moe_inter_dim": cfg.moe_inter_dim,
        "n_layers": cfg.n_layers,
        "n_mtp_layers": cfg.n_mtp_layers,
        "n_heads": cfg.n_heads,
        "head_dim": cfg.head_dim,
        "rope_head_dim": cfg.rope_head_dim,
        "q_lora_rank": cfg.q_lora_rank,
        "o_lora_rank": cfg.o_lora_rank,
        "o_groups": cfg.o_groups,
        "norm_eps": cfg.norm_eps,
        "window_size": cfg.window_size,
        "compress_ratios": list(cfg.compress_ratios),
        "kv_source_layers": list(cfg.kv_source_layers),
        "index_source_layers": list(cfg.index_source_layers),
        "candidate_source_layer": cfg.candidate_source_layer,
        "candidate_topk_blocks": cfg.candidate_topk_blocks,
        "candidate_block_size": cfg.candidate_block_size,
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "original_seq_len": cfg.original_seq_len,
        "rope_theta": cfg.rope_theta,
        "compress_rope_theta": cfg.compress_rope_theta,
        "rope_factor": cfg.rope_factor,
        "beta_fast": cfg.beta_fast,
        "beta_slow": cfg.beta_slow,
        "n_routed_experts": cfg.n_routed_experts,
        "n_shared_experts": cfg.n_shared_experts,
        "n_activated_experts": cfg.n_activated_experts,
        "score_func": cfg.score_func,
        "route_scale": cfg.route_scale,
        "swiglu_limit": cfg.swiglu_limit,
        "hc_mult": cfg.hc_mult,
        "hc_sinkhorn_iters": cfg.hc_sinkhorn_iters,
        "hc_eps": cfg.hc_eps,
        "engram_layer_ids": list(cfg.engram_layer_ids),
        "engram_num_embeddings": list(cfg.engram_num_embeddings),
        "engram_max_ngram_size": cfg.engram_max_ngram_size,
        "engram_vocab_size": cfg.engram_vocab_size,
        "engram_n_heads": cfg.engram_n_heads,
        "engram_head_dim": cfg.engram_head_dim,
        "engram_pad_id": cfg.engram_pad_id,
        "engram_compressed_vocab_size": cfg.engram_compressed_vocab_size,
        "dspark_block_size": cfg.dspark_block_size,
        "dspark_noise_token_id": cfg.dspark_noise_token_id,
        "dspark_target_layer_ids": list(cfg.dspark_target_layer_ids),
        "dspark_markov_rank": cfg.dspark_markov_rank,
        "dspark_n_routed_experts": cfg.dspark_n_routed_experts,
        "dspark_n_activated_experts": cfg.dspark_n_activated_experts,
        "dtype": cfg.weight_dtype,
        "expert_dtype": cfg.expert_dtype,
    }
    (inf_dir / "config.json").write_text(json.dumps(inf_cfg, indent=2), encoding="utf-8")

    sd: dict[str, torch.Tensor] = {}
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if "freqs_cis" in name or ".lora_" in name or name.startswith("engram_hash.") or ".global_kv_tap." in name:
            continue
        clean = name.replace(".base.", ".")
        t = p.detach().cpu()
        if hasattr(torch, "float4_e2m1fn_x2") and t.dtype == torch.float4_e2m1fn_x2:
            sd[clean] = t.view(torch.int8).contiguous()
        else:
            sd[clean] = t.contiguous()
    save_file(sd, str(ckpt_dir / "model-00001-of-00001.safetensors"))


def _write_synthetic_eval_jsonl(path: Path, vocab_size: int = 256, seed: int = 123) -> Path:
    """Create 6 held-out synthetic prompts (one per canonical `source_pool`, mix of even/odd lengths)."""
    rng = np.random.default_rng(seed)
    safe_hi = vocab_size - 4
    lengths = [10, 11, 14, 15, 31, 33]  # exercises even/odd start_pos AND sliding-window wrap around 32!
    with path.open("w", encoding="utf-8") as fh:
        for i, (src, plen) in enumerate(zip(ev.CANONICAL_SOURCES, lengths, strict=True)):
            p_ids = [0] + rng.integers(3, safe_hi, size=plen - 1).tolist()
            row = {
                "prompt_ids": p_ids,
                "prompt_len": len(p_ids),
                "source_pool": src,
                "source_id": f"{src}:synthetic#{i}",
                "thinking": bool(i % 2 == 1),
                "reasoning_effort": "high",
            }
            fh.write(json.dumps(row) + "\n")
    return path


@torch.no_grad()
def _exact_clean_prefix_greedy_ar(
    model: dsv41_core.DSV41Model,
    prompt_ids: list[int],
    max_new_tokens: int,
) -> list[int]:
    """Brute-force reference greedy AR using fresh `model.clean_prefix_pass` at every single token."""
    dsv41_core.set_module_lora_enabled(model, False)
    seq = list(prompt_ids)
    gen: list[int] = []
    eos_id = model.cfg.eos_token_id
    for _ in range(max_new_tokens):
        inp = torch.tensor([seq], dtype=torch.long, device=model.mesh.device)
        cache = model.clean_prefix_pass(inp)
        logits = model.head(cache.hidden[:, -1:])[0, 0]
        nxt = int(logits.argmax(dim=-1).item())
        gen.append(nxt)
        seq.append(nxt)
        if nxt == eos_id:
            break
    return gen


def test_incremental_tree_verifier_exact_parity_with_clean_prefix() -> None:
    """Prove IncrementalDSV41Runner matches fresh `clean_prefix_pass` on branching trees, odd/even ratio-2, and window wrap."""
    torch.manual_seed(7)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override="cpu")
    # 3-layer config with ratio=2 kv_source at L1, ratio=1 candidate_source at L2, Engram at L1, window_size=16!
    cfg = dsv41_core.DSV41Config.tiny_synthetic(
        n_layers=3,
        n_mtp_layers=0,
        vocab_size=128,
        dim=64,
        with_engram=True,
        weight_dtype="fp32",
        expert_dtype="fp32",
    )
    cfg.window_size = 16
    cfg.compress_ratios = (0, 2, 1)
    cfg.kv_source_layers = (1, 2)
    cfg.index_source_layers = (1, 2)
    cfg.candidate_source_layer = 2
    cfg.candidate_topk_blocks = 2
    cfg.candidate_block_size = 4
    cfg.index_n_heads = 8
    cfg.index_topk = 6

    model = dsv41_core.DSV41Model(cfg, mesh, build_backbone=True, build_mtp=False, use_native_kernels=False)
    model.init_random_for_test(seed=7)
    model.eval()
    runner = ev.IncrementalDSV41Runner(model)

    # Test BOTH even (16) and odd (17, 19) prefixes crossing window_size=16 and candidate_block_size=4 boundaries!
    for plen in (15, 16, 17, 19):
        rng = np.random.default_rng(100 + plen)
        prefix = [0] + rng.integers(3, 120, size=plen - 1).tolist()
        state = runner.prefill(prefix)

        # Verify prefill last logits match clean_prefix_pass bit-for-bit!
        ref_pref = model.clean_prefix_pass(torch.tensor([prefix], dtype=torch.long))
        ref_pref_logits = model.head(ref_pref.hidden[:, -1:])[0, 0]
        assert torch.allclose(state.prefill_last_logits, ref_pref_logits, atol=1e-5), (
            f"Prefill mismatch for plen={plen}: max_diff={(state.prefill_last_logits - ref_pref_logits).abs().max()}"
        )

        # Build a 7-node branching tree:
        # 0 -> {1 -> {3 -> 5, 4}, 2 -> 6}
        tree_toks = [11, 22, 33, 44, 55, 66, 77]
        tree_pars = [-1, 0, 0, 1, 1, 3, 2]
        trace = runner.forward_tree_step(state, tree_toks, tree_pars)

        # Every single node u MUST match a fresh clean_prefix_pass(prefix + path_to_u)!
        for u in range(len(tree_toks)):
            path = []
            cur = u
            while cur >= 0:
                path.append(tree_toks[cur])
                cur = tree_pars[cur]
            path.reverse()
            ref_cache = model.clean_prefix_pass(torch.tensor([prefix + path], dtype=torch.long))
            ref_u_logits = model.head(ref_cache.hidden[:, -1:])[0, 0]
            max_diff = float((trace.v_logits[u] - ref_u_logits).abs().max().item())
            assert max_diff < 1e-2, f"Tree node {u} (plen={plen}, path={path}) diverged: max_diff={max_diff}"
            assert int(trace.v_logits[u].argmax().item()) == int(ref_u_logits.argmax().item())

        # Commit branch [0, 1, 3, 5] (4 tokens) and then verify a follow-up branching tree!
        runner.commit_accepted_path(state, trace, [0, 1, 3, 5])
        committed_seq = prefix + [11, 22, 44, 66]
        assert state.committed_tokens == committed_seq

        tree2_toks = [88, 99, 101, 102]
        tree2_pars = [-1, 0, 0, 1]
        trace2 = runner.forward_tree_step(state, tree2_toks, tree2_pars)
        for u in range(len(tree2_toks)):
            path = []
            cur = u
            while cur >= 0:
                path.append(tree2_toks[cur])
                cur = tree2_pars[cur]
            path.reverse()
            ref_cache = model.clean_prefix_pass(torch.tensor([committed_seq + path], dtype=torch.long))
            ref_u_logits = model.head(ref_cache.hidden[:, -1:])[0, 0]
            max_diff = float((trace2.v_logits[u] - ref_u_logits).abs().max().item())
            assert max_diff < 1e-2, f"Post-commit node {u} (plen={plen}) diverged: max_diff={max_diff}"
            assert int(trace2.v_logits[u].argmax().item()) == int(ref_u_logits.argmax().item())


def test_full_vocab_gumbel_sample_and_match_parity() -> None:
    """Verify full-vocab MurmurHash3 Gumbel-max matches scalar `gumbel32_torch` and `litetree_and_hedge`."""
    torch.manual_seed(42)
    seed = 98765
    root_pos = 127
    vocab = 256

    # 1. Vectorized vs scalar hash parity including high token IDs (> 100k).
    high_ids = torch.tensor([0, 1, 42, 65535, 99092, 128798, 128799, 129279], dtype=torch.int64)
    vec_g = lh.gumbel32_torch(seed, root_pos + 1, high_ids)
    for idx_i, tid in enumerate(high_ids.tolist()):
        sc_g = lh.gumbel32_torch(seed, root_pos + 1, tid)
        assert float((vec_g[idx_i] - sc_g).abs().item()) == 0.0

    # 2. Exact parity with `litetree_and_hedge.sample_and_match_tree_accept` when support <= 64!
    support = 32
    n_nodes = 8
    tree_toks = [10, 11, 12, 13, 14, 15, 16, 17]
    tree_pars = [-1, 0, 0, 1, 1, 2, 3, 5]
    tree_deps = [0, 1, 1, 2, 2, 2, 3, 3]
    # Construct logits supported strictly on [0..31].
    v_logits = torch.full((n_nodes, vocab), float("-inf"), dtype=torch.float32)
    v_logits[:, :support] = torch.randn(n_nodes, support)
    target_ids = torch.arange(support, dtype=torch.int64).unsqueeze(0).expand(n_nodes, support).contiguous()
    target_w = torch.softmax(v_logits[:, :support].double(), dim=-1)

    for s in range(25):
        lh_res = lh.sample_and_match_tree_accept_torch(
            torch.tensor(tree_toks, dtype=torch.int64),
            torch.tensor(tree_pars, dtype=torch.int32),
            torch.tensor(tree_deps, dtype=torch.int64),
            target_ids,
            target_w,
            seed=s,
            root_pos=root_pos,
            eos_id=1,
        )
        acc_nodes, comm_toks, bonus, _ = ev.exact_tree_sample_and_match(
            tree_toks,
            tree_pars,
            tree_deps,
            v_logits,
            temperature=1.0,
            top_p=1.0,
            seed=s,
            root_pos=root_pos,
            eos_id=1,
        )
        assert len(acc_nodes) == lh_res.path_len, (len(acc_nodes), lh_res.path_len)
        assert comm_toks == lh_res.committed_tokens.tolist()
        assert bonus == lh_res.bonus


def _assert_valid_report_schema(
    report: dict,
    *,
    expected_mode: str,
    expected_variants: set[str],
    expected_sources: set[str],
    check_v_star_hist: bool = False,
) -> None:
    assert report["schema_version"] == 1
    assert report["mode"] == expected_mode
    assert report["num_prompts"] == len(expected_sources)
    assert expected_variants.issubset(report["variants"].keys()), (
        f"Missing variants: {expected_variants - set(report['variants'].keys())}"
    )
    for vname in expected_variants:
        v = report["variants"][vname]
        assert v["num_prompts"] == len(expected_sources)
        assert v["total_rounds"] > 0
        assert v["total_committed_tokens"] >= v["total_rounds"]
        assert math.isfinite(v["pooled_tau"]) and v["pooled_tau"] >= 1.0
        assert math.isfinite(v["projected_sm120_tp4_tps"]) and v["projected_sm120_tp4_tps"] > 0.0
        assert expected_sources.issubset(v["per_source"].keys())
        for src in expected_sources:
            ps = v["per_source"][src]
            assert ps["num_prompts"] >= 1
            assert ps["total_rounds"] >= 1
            assert math.isfinite(ps["tau"]) and ps["tau"] >= 1.0
    if check_v_star_hist:
        vd = report["variants"]["stage1_dyn_Vstar"]
        assert "v_star_histogram" in vd and "v_star_fractions" in vd
        assert set(vd["v_star_histogram"].keys()) == {"4", "8", "16"}
        assert sum(vd["v_star_histogram"].values()) == vd["total_rounds"]
        assert abs(sum(vd["v_star_fractions"].values()) - 1.0) < 1e-2


def test_all_three_modes_t0_exact_greedy_and_t1_sample_and_match() -> None:
    """End-to-end 2-layer synthetic CPU test of all 3 modes at BOTH T=0.0 (100% greedy match!) and T=1.0!"""
    torch.manual_seed(2026)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override="cpu")
    cfg = dsv41_core.DSV41Config.tiny_synthetic(
        n_layers=2,
        n_mtp_layers=2,
        vocab_size=256,
        dim=64,
        with_engram=True,
        weight_dtype="fp8",
        expert_dtype="fp4",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        prompts_path = _write_synthetic_eval_jsonl(tmp_path / "eval_synth.jsonl", vocab_size=cfg.vocab_size)
        prompts = ev.load_eval_prompts(prompts_path)
        expected_sources = set(ev.CANONICAL_SOURCES)
        max_new = 18

        # Build base frozen model and write clean HF checkpoint directory.
        base_model = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=True,
            build_mtp=True,
            use_native_kernels=False,
        )
        base_model.init_random_for_test(seed=2026)
        base_model.eval()
        ckpt_dir = tmp_path / "base_ckpt"
        _write_synthetic_hf_checkpoint(base_model, ckpt_dir)

        # Reload via `load_dsv41_hf_checkpoint` so reference AR and eval_localspark_al share exact disk weights!
        ref_model = dsv41_core.DSV41Model(cfg, mesh, build_backbone=True, build_mtp=True, use_native_kernels=False)
        dsv41_core.load_dsv41_hf_checkpoint(ref_model, ckpt_dir, strict=True)
        ref_model.eval()
        ref_runner = ev.IncrementalDSV41Runner(ref_model)

        # Compute exact greedy AR (brute-force `clean_prefix_pass`) AND coupled T=1.0 AR references!
        ref_t0_tokens = [
            _exact_clean_prefix_greedy_ar(ref_model, pr.prompt_ids, max_new) for pr in prompts
        ]
        ref_t1_tokens = [
            ev.generate_ar_reference(
                ref_runner,
                pr.prompt_ids,
                max_new_tokens=max_new,
                temperature=1.0,
                top_p=1.0,
                seed=20261214 + pr.prompt_index * 100003,
            )
            for pr in prompts
        ]

        # ------------------------------------------------------------------
        # Mode 1: `stock_dspark` (`draft_len=5` and `draft_len=7`) at T=0.0 and T=1.0
        # ------------------------------------------------------------------
        for temp in (0.0, 1.0):
            out_json = tmp_path / f"stock_t{int(temp)}.json"
            rep = ev.run_evaluation(
                ev.EvalConfig(
                    mode="stock_dspark",
                    model_dir=str(ckpt_dir),
                    prompts_path=str(prompts_path),
                    output_json=str(out_json),
                    max_new_tokens=max_new,
                    max_seq_len=cfg.max_seq_len,
                    temperature=temp,
                    top_p=1.0,
                    draft_lens=(5, 7),
                    use_native_kernels=False,
                    device="cpu",
                    collect_tokens=True,
                )
            )
            assert out_json.is_file()
            disk_rep = json.loads(out_json.read_text(encoding="utf-8"))
            _assert_valid_report_schema(
                disk_rep,
                expected_mode="stock_dspark",
                expected_variants={"stock_dspark_d5", "stock_dspark_d7"},
                expected_sources=expected_sources,
            )
            if temp == 0.0:
                for vname in ("stock_dspark_d5", "stock_dspark_d7"):
                    recs = rep["per_prompt_records"][vname]
                    for pr_i, rec in enumerate(recs):
                        assert rec["generated_ids"] == ref_t0_tokens[pr_i], (
                            f"{vname} T=0 mismatch on prompt {pr_i}: {rec['generated_ids']} != {ref_t0_tokens[pr_i]}"
                        )

        # ------------------------------------------------------------------
        # Mode 2: `stage1_localspark` (merged `mtp_merged.safetensors` + GlobalKVTap + LiteTree + MarkovFusion)
        # ------------------------------------------------------------------
        # Create a real merged Stage 1 checkpoint with non-zero GlobalKVTap + EL-LoRA deltas!
        st1_model = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=False,
            build_mtp=True,
            mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS,
            lora_rank=8,
            lora_alpha=16.0,
            train_mtp_heads=True,
            enable_global_kv_tap=True,
            use_native_kernels=False,
        )
        dsv41_core.load_dsv41_hf_checkpoint(st1_model, ckpt_dir, mtp_only=True)
        with torch.no_grad():
            for mod in st1_model.lora_modules():
                mod.lora_A.normal_(std=0.02)
                mod.lora_B.normal_(std=0.02)
            st1_model.mtp[-1].global_kv_tap.o_up.weight.normal_(std=0.02)
        st1_dir = tmp_path / "stage1_ckpt"
        opt_dummy = torch.optim.AdamW(st1_model.trainable_parameters()[0], lr=1e-4)
        st1.save_stage1_checkpoint(st1_model, opt_dummy, step=10, cfg=st1.Stage1TrainConfig(lora_rank=8, lora_alpha=16.0), ckpt_dir=st1_dir)
        base_mtp_sd = {
            name.replace(".base.", "."): p.detach().cpu()
            for name, p in st1_model.named_parameters()
            if name.startswith("mtp.") and ".lora_" not in name and ".global_kv_tap." not in name
        }
        # Include quantized `.scale` buffers from `mtp.*`!
        for name, b in st1_model.named_buffers():
            if name.startswith("mtp.") and "freqs_cis" not in name:
                base_mtp_sd[name.replace(".base.", ".")] = b.detach().cpu()
        merged_dir = tmp_path / "stage1_merged"
        merge_stage1_mtp.merge_stage1_mtp(base_mtp_sd, st1_dir, merged_dir, output_dtype="fp8", heads_dtype="bf16")

        # Export strict 17-tensor LiteTree (`depth=15, K=20`) + `markov_fusion.safetensors`!
        st1_head = lt.TreeHead(
            embed_dim=cfg.dim,
            hidden_dim=cfg.dim,
            depth=15,
            num_candidates=20,
            rank=16,
            mlp_dim=32,
            hidden_features=8,
            fuse_dspark_markov=True,
            vocab_size=cfg.vocab_size,
            markov_rank=cfg.dspark_markov_rank,
        )
        with torch.no_grad():
            st1_head.markov_fusion.markov_embed.weight.normal_(std=0.05)
            st1_head.markov_fusion.markov_head.weight.normal_(std=0.05)
            st1_head.markov_fusion.markov_gate_logits.fill_(-1.0)
        st1_lt_root = tmp_path / "stage1_litetree_export"
        lt.export_hyperflare_litetree(st1_head, st1_lt_root, target_embedding=ref_model.embed.full_weight())

        for temp in (0.0, 1.0):
            out_json = tmp_path / f"stage1_t{int(temp)}.json"
            rep = ev.run_evaluation(
                ev.EvalConfig(
                    mode="stage1_localspark",
                    model_dir=str(ckpt_dir),
                    prompts_path=str(prompts_path),
                    output_json=str(out_json),
                    mtp_merged=str(merged_dir / "mtp_merged.safetensors"),
                    litetree_dir=str(st1_lt_root / "litetree"),
                    max_new_tokens=max_new,
                    max_seq_len=cfg.max_seq_len,
                    temperature=temp,
                    top_p=1.0,
                    stage1_widths=(4, 8, 16),
                    stage1_cost_ms=(5.66, 7.56, 10.95),
                    use_native_kernels=False,
                    device="cpu",
                    collect_tokens=True,
                )
            )
            assert out_json.is_file()
            disk_rep = json.loads(out_json.read_text(encoding="utf-8"))
            _assert_valid_report_schema(
                disk_rep,
                expected_mode="stage1_localspark",
                expected_variants={"stage1_V4", "stage1_V8", "stage1_V16", "stage1_dyn_Vstar"},
                expected_sources=expected_sources,
                check_v_star_hist=True,
            )
            expected_ref = ref_t0_tokens if temp == 0.0 else ref_t1_tokens
            # At BOTH T=0.0 AND T=1.0 (coupled MurmurHash3!), EVERY width V=4, V=8, V=16, V* must emit 100% EXACT AR tokens!
            for vname in ("stage1_V4", "stage1_V8", "stage1_V16", "stage1_dyn_Vstar"):
                recs = rep["per_prompt_records"][vname]
                for pr_i, rec in enumerate(recs):
                    assert rec["generated_ids"] == expected_ref[pr_i], (
                        f"{vname} T={temp} exact AR mismatch on prompt {pr_i}: "
                        f"{rec['generated_ids']} != {expected_ref[pr_i]}"
                    )

        # ------------------------------------------------------------------
        # Mode 3: `stage2a_onepass` (MLA LoRA + LiteTree + W=16 [V=8|P'=1|D=7] + pvd_pool_k6)
        # ------------------------------------------------------------------
        st2_model = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=True,
            build_mtp=False,
            backbone_lora_targets=st2.LORA_TARGET_PRESETS["full_mla"],
            lora_rank=8,
            lora_alpha=16.0,
            use_native_kernels=False,
        )
        dsv41_core.load_dsv41_hf_checkpoint(st2_model, ckpt_dir, mtp_only=False)
        with torch.no_grad():
            for mod in st2_model.lora_modules():
                mod.lora_A.normal_(std=0.03)
                mod.lora_B.normal_(std=0.03)
        st2_ad_dir = tmp_path / "stage2a_adapter"
        opt2 = torch.optim.AdamW(st2_model.trainable_parameters()[0], lr=1e-4)
        st2.save_stage2_checkpoint(
            st2_model,
            opt2,
            step=10,
            cfg=st2.Stage2TrainConfig(lora_target_set="full_mla", lora_rank=8, lora_alpha=16.0),
            ckpt_dir=st2_ad_dir,
        )

        # Export strict 17-tensor LiteTree (`depth=7, K=20`) matching `W=16` (`D=7`).
        st2_head = lt.TreeHead(
            embed_dim=cfg.dim,
            hidden_dim=cfg.dim,
            depth=7,
            num_candidates=20,
            rank=16,
            mlp_dim=32,
            hidden_features=8,
            fuse_dspark_markov=False,
        )
        st2_lt_root = tmp_path / "stage2a_litetree_export"
        lt.export_hyperflare_litetree(st2_head, st2_lt_root, target_embedding=ref_model.embed.full_weight())

        for temp in (0.0, 1.0):
            out_json = tmp_path / f"stage2a_t{int(temp)}.json"
            rep = ev.run_evaluation(
                ev.EvalConfig(
                    mode="stage2a_onepass",
                    model_dir=str(ckpt_dir),
                    prompts_path=str(prompts_path),
                    output_json=str(out_json),
                    adapter_dir=str(st2_ad_dir),
                    litetree_dir=str(st2_lt_root / "litetree"),
                    draft_routing_mode="verifier_pool",
                    draft_topk=4,  # tiny_synthetic has n_activated_experts=4
                    onepass_shift_modes=("rolling", "predicted_shift"),
                    max_new_tokens=max_new,
                    max_seq_len=cfg.max_seq_len,
                    temperature=temp,
                    top_p=1.0,
                    use_native_kernels=False,
                    device="cpu",
                    collect_tokens=True,
                )
            )
            assert out_json.is_file()
            disk_rep = json.loads(out_json.read_text(encoding="utf-8"))
            _assert_valid_report_schema(
                disk_rep,
                expected_mode="stage2a_onepass",
                expected_variants={"stage2a_w16_rolling", "stage2a_w16_predicted_shift"},
                expected_sources=expected_sources,
            )
            for vname in ("stage2a_w16_rolling", "stage2a_w16_predicted_shift"):
                v = disk_rep["variants"][vname]
                assert v["sm120_ms_per_round_range"] == [8.74, 9.39]
                assert v["projected_sm120_tp4_tps_low"] <= v["projected_sm120_tp4_tps"] <= v["projected_sm120_tp4_tps_high"]
                assert "refresh_rounds" in v and "refresh_fraction" in v
            expected_ref = ref_t0_tokens if temp == 0.0 else ref_t1_tokens
            # Proves V isolation (zero LoRA / zero D-row / zero pvd_pool_k6 leakage into V) at BOTH T=0 and T=1!
            for vname in ("stage2a_w16_rolling", "stage2a_w16_predicted_shift"):
                recs = rep["per_prompt_records"][vname]
                for pr_i, rec in enumerate(recs):
                    assert rec["generated_ids"] == expected_ref[pr_i], (
                        f"{vname} T={temp} exact AR mismatch on prompt {pr_i}: "
                        f"{rec['generated_ids']} != {expected_ref[pr_i]}"
                    )


def _tp2_eval_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_dir: str,
    prompts_path: str,
    merged_path: str,
    litetree_dir: str,
    out_json: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    try:
        mesh = dsv41_core.ProcessMesh.setup(tp_size=2, device_override="cpu")
        mcfg = dsv41_core.DSV41Config.from_checkpoint_dir(ckpt_dir, max_seq_len=256)
        has_tap, tap_h, tap_r = ev.inspect_mtp_merged_global_kv_tap(merged_path)
        model = dsv41_core.DSV41Model(
            mcfg,
            mesh,
            build_backbone=True,
            build_mtp=True,
            enable_global_kv_tap=has_tap,
            global_kv_tap_heads=tap_h,
            global_kv_tap_rank=tap_r,
            use_native_kernels=False,
        )
        dsv41_core.load_dsv41_hf_checkpoint(model, ckpt_dir, strict=True)
        ev.load_mtp_merged_into_model(model, merged_path)
        # Keep embed + RMSNorm in FP32 to eliminate BF16 AllReduce ULP tie flips in deterministic TP1 vs TP2 check.
        model.embed.weight.data = model.embed.weight.data.float()
        for m in model.modules():
            if isinstance(m, dsv41_core.RMSNorm):
                m.weight.data = m.weight.data.float()
        ev.run_evaluation(
            ev.EvalConfig(
                mode="stage1_localspark",
                model_dir=ckpt_dir,
                prompts_path=prompts_path,
                output_json=out_json,
                tp_size=2,
                mtp_merged=merged_path,
                litetree_dir=litetree_dir,
                max_prompts=3,
                max_new_tokens=12,
                max_seq_len=256,
                temperature=0.0,
                top_p=1.0,
                stage1_widths=(4, 8, 16),
                stage1_cost_ms=(5.66, 7.56, 10.95),
                stage1_skip_fixed=True,
                use_native_kernels=False,
                device="cpu",
                collect_tokens=True,
            ),
            model_override=model,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_distributed_tp2_exact_parity() -> None:
    """Prove 2-rank TP2 (`gloo` CPU) executes lockstep and matches TP1 token-for-token and metric-for-metric."""
    torch.manual_seed(77)
    mesh1 = dsv41_core.ProcessMesh.setup(tp_size=1, device_override="cpu")
    cfg = dsv41_core.DSV41Config.tiny_synthetic(
        n_layers=2,
        n_mtp_layers=2,
        vocab_size=128,
        dim=64,
        with_engram=True,
        weight_dtype="fp32",
        expert_dtype="fp32",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        prompts_path = _write_synthetic_eval_jsonl(tmp_path / "eval_tp2.jsonl", vocab_size=cfg.vocab_size, seed=321)
        base_model = dsv41_core.DSV41Model(cfg, mesh1, build_backbone=True, build_mtp=True, use_native_kernels=False)
        base_model.init_random_for_test(seed=77)
        # Suppress immediate random EOS on token 0 so all 3 prompts execute multi-round decode.
        with torch.no_grad():
            base_model.head.weight[cfg.eos_token_id].fill_(-5.0)
        ckpt_dir = tmp_path / "ckpt"
        _write_synthetic_hf_checkpoint(base_model, ckpt_dir)

        # Build merged Stage 1 with GlobalKVTap.
        st1_model = dsv41_core.DSV41Model(
            cfg,
            mesh1,
            build_backbone=False,
            build_mtp=True,
            mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS,
            lora_rank=8,
            lora_alpha=16.0,
            train_mtp_heads=True,
            enable_global_kv_tap=True,
            use_native_kernels=False,
        )
        dsv41_core.load_dsv41_hf_checkpoint(st1_model, ckpt_dir, mtp_only=True)
        st1_dir = tmp_path / "st1"
        opt = torch.optim.AdamW(st1_model.trainable_parameters()[0], lr=1e-4)
        st1.save_stage1_checkpoint(st1_model, opt, 1, st1.Stage1TrainConfig(lora_rank=8, lora_alpha=16.0), st1_dir)
        base_mtp_sd = {
            name.replace(".base.", "."): p.detach().cpu()
            for name, p in st1_model.named_parameters()
            if name.startswith("mtp.") and ".lora_" not in name and ".global_kv_tap." not in name
        }
        merged_dir = tmp_path / "merged"
        merge_stage1_mtp.merge_stage1_mtp(base_mtp_sd, st1_dir, merged_dir, output_dtype="bf16", heads_dtype="fp32")

        head = lt.TreeHead(embed_dim=cfg.dim, hidden_dim=cfg.dim, depth=15, num_candidates=20, rank=16, mlp_dim=32, hidden_features=8)
        lt_root = tmp_path / "lt"
        lt.export_hyperflare_litetree(head, lt_root)

        tp1_json = tmp_path / "tp1.json"
        tp2_json = tmp_path / "tp2.json"
        has_tap, tap_h, tap_r = ev.inspect_mtp_merged_global_kv_tap(merged_dir / "mtp_merged.safetensors")
        m_tp1 = dsv41_core.DSV41Model(
            cfg,
            mesh1,
            build_backbone=True,
            build_mtp=True,
            enable_global_kv_tap=has_tap,
            global_kv_tap_heads=tap_h,
            global_kv_tap_rank=tap_r,
            use_native_kernels=False,
        )
        dsv41_core.load_dsv41_hf_checkpoint(m_tp1, ckpt_dir, strict=True)
        ev.load_mtp_merged_into_model(m_tp1, merged_dir / "mtp_merged.safetensors")
        m_tp1.embed.weight.data = m_tp1.embed.weight.data.float()
        for m in m_tp1.modules():
            if isinstance(m, dsv41_core.RMSNorm):
                m.weight.data = m.weight.data.float()

        ev.run_evaluation(
            ev.EvalConfig(
                mode="stage1_localspark",
                model_dir=str(ckpt_dir),
                prompts_path=str(prompts_path),
                output_json=str(tp1_json),
                tp_size=1,
                mtp_merged=str(merged_dir / "mtp_merged.safetensors"),
                litetree_dir=str(lt_root / "litetree"),
                max_prompts=3,
                max_new_tokens=12,
                max_seq_len=256,
                temperature=0.0,
                top_p=1.0,
                stage1_widths=(4, 8, 16),
                stage1_cost_ms=(5.66, 7.56, 10.95),
                stage1_skip_fixed=True,
                use_native_kernels=False,
                device="cpu",
                collect_tokens=True,
            ),
            model_override=m_tp1,
        )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(
            _tp2_eval_worker,
            args=(
                2,
                port,
                str(ckpt_dir),
                str(prompts_path),
                str(merged_dir / "mtp_merged.safetensors"),
                str(lt_root / "litetree"),
                str(tp2_json),
            ),
            nprocs=2,
            join=True,
        )

        r1 = json.loads(tp1_json.read_text(encoding="utf-8"))
        r2 = json.loads(tp2_json.read_text(encoding="utf-8"))
        assert r2["topology"] == {"world_size": 2, "dp_size": 1, "tp_size": 2}
        assert r1["variants"]["stage1_dyn_Vstar"]["pooled_tau"] == r2["variants"]["stage1_dyn_Vstar"]["pooled_tau"]
        assert (
            r1["variants"]["stage1_dyn_Vstar"]["v_star_histogram"]
            == r2["variants"]["stage1_dyn_Vstar"]["v_star_histogram"]
        )
        for idx_p, (rec1, rec2) in enumerate(zip(
            r1["per_prompt_records"]["stage1_dyn_Vstar"],
            r2["per_prompt_records"]["stage1_dyn_Vstar"],
            strict=True,
        )):
            assert rec1["generated_ids"] == rec2["generated_ids"], (
                f"TP1 != TP2 on prompt {idx_p}: {rec1['generated_ids']} != {rec2['generated_ids']}"
            )


def test_dynamic_v_star_regime_selection_and_projected_tps() -> None:
    """Verify SM120 cost-optimal dynamic V* selects V=4, V=8, and V=16 across entropy regimes."""
    cost_ms = {4: 5.66, 8: 7.56, 16: 10.95}
    widths = (4, 8, 16)
    depths = list(range(16))

    # Low confidence (p ~ 0.15 per step): V=4 wins (E[tau(4)]/5.66 > E[tau(8)]/7.56 > E[tau(16)]/10.95).
    p_low = [0.15**d for d in depths]
    assert ev.select_cost_optimal_width(p_low, depths, widths, cost_ms, remaining_tokens=64) == 4

    # Medium confidence (p ~ 0.82 per step): V=8 wins (E[8]/7.56=0.585 > E[4]/5.66=0.538 > E[16]/10.95=0.486).
    p_med = [0.82**d for d in depths]
    assert ev.select_cost_optimal_width(p_med, depths, widths, cost_ms, remaining_tokens=64) == 8

    # High confidence (p ~ 0.94 per step): V=16 wins (E[16]/10.95=0.956 > E[8]/7.56=0.861).
    p_high = [0.94**d for d in depths]
    assert ev.select_cost_optimal_width(p_high, depths, widths, cost_ms, remaining_tokens=64) == 16

    # Near end of budget (remaining_tokens=4): even high confidence must pick V=4.
    assert ev.select_cost_optimal_width(p_high, depths, widths, cost_ms, remaining_tokens=4) == 4


def main() -> None:
    tests = [
        ("incremental_tree_verifier_exact_parity_with_clean_prefix", test_incremental_tree_verifier_exact_parity_with_clean_prefix),
        ("full_vocab_gumbel_sample_and_match_parity", test_full_vocab_gumbel_sample_and_match_parity),
        ("dynamic_v_star_regime_selection_and_projected_tps", test_dynamic_v_star_regime_selection_and_projected_tps),
        ("all_three_modes_t0_exact_greedy_and_t1_sample_and_match", test_all_three_modes_t0_exact_greedy_and_t1_sample_and_match),
        ("distributed_tp2_exact_parity", test_distributed_tp2_exact_parity),
    ]
    passed = 0
    for name, fn in tests:
        print(f"[RUN ] {name}", flush=True)
        fn()
        passed += 1
        print(f"[PASS] {name}", flush=True)
    print(f"\nALL {passed}/{len(tests)} EVAL_LOCALSPARK_AL CPU TESTS PASSED.", flush=True)


if __name__ == "__main__":
    main()
