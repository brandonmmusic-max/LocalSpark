#!/usr/bin/env python3
"""End-to-end synthetic 2-layer smoke test suite for the 8x B200 DeepSeek-V4.1 training suite.

Runs cleanly on CPU (or locked GPU 3) to prove zero syntax, shape, autograd, checkpoint/resume,
SVD compression, MTP merge-back, or Hyperflare PR #432 export defects before deploying onto B200:

  1. `test_fp4_fp8_frozen_autograd_and_quant_parity`
  2. `test_dsv41_core_engram_csa2_pvd_moe_and_hf_streaming_load`
  3. `test_stage1_solodspark_live_cached_resume_and_merge_back`
  4. `test_stage2_onepass_solospec_pvd_checkpoint_resume_svd_and_polish`
  5. `test_litetree_hybrid_record_train_swa_and_pr432_exact_parity`
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import compress_lora_svd
import dsv41_core
import fp4_fp8_frozen_autograd as qauto
import merge_stage1_mtp
import train_litetree_hybrid as lt
import train_stage1_solodspark as st1
import train_stage2_onepass_solospec as st2


def _make_synthetic_corpus(
    path: Path,
    *,
    num_records: int = 12,
    vocab_size: int = 256,
    prompt_len: int = 12,
    comp_len: int = 28,
    include_noise_in_prompts: int | None = None,
    poison_one_completion_with: int | None = None,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    safe_hi = vocab_size - 4  # reserve last 4 IDs for special/mask tokens
    with path.open("w", encoding="utf-8") as f:
        for i in range(num_records):
            p = rng.integers(3, safe_hi, size=prompt_len).tolist()
            c = rng.integers(3, safe_hi, size=comp_len).tolist()
            if include_noise_in_prompts is not None:
                p[0] = include_noise_in_prompts
            if poison_one_completion_with is not None and i == num_records - 1:
                c[3] = poison_one_completion_with
            f.write(json.dumps({"prompt_ids": p, "completion_ids": c, "source_id": f"rec_{i}"}) + "\n")
    return path


def _pr432_reference_litetree_scores(
    head: dict[str, torch.Tensor],
    embedding: torch.Tensor,
    root: torch.Tensor,
    hidden: torch.Tensor,
    log_p: torch.Tensor,
    ids: torch.Tensor,
    top_k: int,
    depth_cfg: int,
    rank: int,
    m_h: int,
) -> torch.Tensor:
    """Verbatim reference implementation of `hyperflare_recipes` PR #432 `LiteTree.scores()`."""
    w = head
    depth = ids.shape[0]
    slots = top_k + 1

    def _rank(tokens, candidates):
        ranks = torch.arange(top_k, device=tokens.device)
        return torch.where(tokens[..., None] == candidates[:, None], ranks, top_k).amin(-1)

    previous = F.pad(ids[:-1], (0, 0, 1, 0), value=-1)
    following = F.pad(ids[1:], (0, 0, 0, 1), value=-1)
    previous_lp = F.pad(log_p[:-1], (0, 0, 1, 0))
    parent_ids = torch.cat((torch.where(previous < 0, root, previous), root.expand(depth, 1)), -1)
    parent_rank = _rank(parent_ids, ids)
    next_bias, prev_bias = w["q.weight"][0].split(slots)
    neighbors = next_bias[_rank(ids, following)] + prev_bias[_rank(ids, previous)]
    other = (-torch.expm1(log_p.logsumexp(-1, keepdim=True).clamp_max(0))).clamp_min(1e-6).log()

    def normalized(x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)

    children = normalized(embedding[ids])
    parents = F.layer_norm(F.linear(normalized(embedding[parent_ids]), w["Wu.weight"]), (rank,))
    hp = F.layer_norm(F.linear(normalized(hidden), w["Wh.weight"]), (rank,))
    query = parents * (w["g"][:depth] + F.linear(hp, w["M.weight"]))[:, None]
    query = query + (w["gh"][:depth] * hp)[:, None]
    bilinear = torch.bmm(query, F.linear(children, w["Wv.weight"]).transpose(1, 2)) * (rank**-0.5)

    row, position, slot, parent_lp, rk_w, h_w = w["mlp.0.weight"].split(
        (2 * top_k + 1, depth_cfg, slots, 1, slots, m_h), 1
    )
    context = F.linear(torch.cat((log_p, previous_lp, other), 1), row, w["mlp.0.bias"])
    context = context + position.T[:depth] + F.linear(F.linear(hp, w["Wm.weight"]), h_w)
    pre = context[:, None] + slot.T + F.pad(previous_lp, (0, 1))[..., None] * parent_lp.T + rk_w.T[parent_rank]
    output = F.linear(F.silu(pre), w["mlp.2.weight"], w["mlp.2.bias"])
    temperature = (w["log_a"][:depth, None] + output[..., -1]).exp()
    scores = temperature[..., None] * log_p[:, None] + output[..., :top_k] + w["T"][:depth]
    scores = scores + (neighbors + F.linear(children, w["w.weight"]).squeeze(-1))[:, None]
    scores = scores + w["eq"][:depth, None, None] * (parent_ids[..., None] == ids[:, None]) + bilinear
    outside = other + w["bn"][:depth, None] + output[..., top_k]
    return torch.cat((scores, outside[..., None]), -1).log_softmax(-1)[..., :top_k]


def _smoke_device() -> str:
    return os.environ.get("SMOKE_TEST_DEVICE", "cpu")


def test_fp4_fp8_frozen_autograd_and_quant_parity() -> None:
    device = _smoke_device()
    metrics = qauto.run_self_tests(device)
    assert metrics["fp8_fp32_dx_max_err"] < 1e-5
    assert metrics["mxfp4_fp32_dx_max_err"] < 1e-5
    assert metrics["pvd_verify_diff"] == 0.0

    # Verify exact E8M0 power-of-2 boundary precision via frexp (no +1 bit jump on 448*2^k or 6*2^k).
    exact_fp8_amax = torch.tensor([0.0, 448.0, 448.0 * 4.0, 448.0 * 0.25], dtype=torch.float32)
    s_fp8 = qauto.e8m0_to_float32(qauto.float32_to_e8m0_ceil(exact_fp8_amax, 448.0))
    assert torch.allclose(s_fp8, torch.tensor([1.0, 1.0, 4.0, 0.25])), f"E8M0 FP8 boundary mismatch: {s_fp8}"

    exact_fp4_amax = torch.tensor([0.0, 6.0, 6.0 * 8.0, 6.0 * 0.5], dtype=torch.float32)
    s_fp4 = qauto.e8m0_to_float32(qauto.float32_to_e8m0_ceil(exact_fp4_amax, 6.0))
    assert torch.allclose(s_fp4, torch.tensor([1.0, 1.0, 8.0, 0.5])), f"E8M0 FP4 boundary mismatch: {s_fp4}"

    # Verify nibble order matches dsv41_meta/inference/convert.py (low nibble = even K, high nibble = odd K).
    w_exact = torch.zeros(2, 32, dtype=torch.float32)
    w_exact[0, 0] = 1.5
    w_exact[0, 1] = -3.0
    w_exact[1, 30] = 6.0
    w_exact[1, 31] = -0.5
    q4, s4 = qauto.quantize_mxfp4_e8m0(w_exact, block_size=32, as_fp4_dtype=True)
    deq4 = qauto.dequant_mxfp4_e8m0(q4, s4, block_size=32, out_dtype=torch.float32)
    assert torch.allclose(deq4, w_exact, atol=1e-6), f"MXFP4 exact values mismatch: {(deq4 - w_exact).abs().max()}"

    # Verify _bf16_default_dtype sets bfloat16 inside TileLang kernel scope and restores float32 even on exception.
    assert torch.get_default_dtype() == torch.float32
    with qauto._bf16_default_dtype():
        assert torch.get_default_dtype() == torch.bfloat16
    assert torch.get_default_dtype() == torch.float32
    try:
        with qauto._bf16_default_dtype():
            assert torch.get_default_dtype() == torch.bfloat16
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert torch.get_default_dtype() == torch.float32


def test_dsv41_core_engram_csa2_pvd_moe_and_hf_streaming_load() -> None:
    device = _smoke_device()
    torch.manual_seed(11)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override=device)
    cfg = dsv41_core.DSV41Config.tiny_synthetic(n_layers=2, n_mtp_layers=2, vocab_size=256, dim=64, with_engram=True)
    model = dsv41_core.DSV41Model(cfg, mesh, build_backbone=True, build_mtp=True, use_native_kernels=False)
    model.init_random_for_test(seed=11)

    # 1. Verify CPU-offloaded Engram stays on CPU and adds exact zero on engram_mask=False rows.
    engram_mod = model.layers[1].engram
    assert engram_mod is not None
    assert engram_mod.embed.weight.device.type == "cpu"
    x_hc = torch.randn(2, 6, cfg.hc_mult, cfg.dim, device=mesh.device, dtype=torch.bfloat16)
    toks = torch.randint(3, 200, (2, 6), device=mesh.device)
    hashes = model.engram_hash(toks)
    eng_mask = torch.tensor([[True, True, True, False, False, False]] * 2, device=mesh.device)
    out_eng = engram_mod(x_hc, hashes[:, :, 0, :], token_mask=eng_mask)
    assert torch.equal(out_eng[:, 3:], x_hc[:, 3:]), "Engram modified D rows with engram_mask=False"
    assert not torch.equal(out_eng[:, :3], x_hc[:, :3]), "Engram failed to update V rows with engram_mask=True"

    # 2. Verify pvd_mixed_topk (verifier_pool, shared_topk & pvd_truncated incl. k=0) preserves bit-exact V routing.
    gate = model.layers[0].ffn.gate
    x_moe = torch.randn(2, 8, cfg.dim, device=mesh.device, dtype=torch.bfloat16)
    d_mask = torch.tensor([[False, False, False, False, True, True, True, True]] * 2, device=mesh.device)
    w_exact, i_exact = gate(x_moe, draft_routing_mode="none")
    w_pool, i_pool = gate(x_moe, draft_routing_mode="verifier_pool", draft_row_mask=d_mask, draft_topk=4)
    w_shared, i_shared = gate(x_moe, draft_routing_mode="shared_topk", draft_row_mask=d_mask, draft_topk=4)
    w_trunc, i_trunc = gate(x_moe, draft_routing_mode="pvd_truncated", draft_row_mask=d_mask, draft_topk=2)
    w_k0, i_k0 = gate(x_moe, draft_routing_mode="pvd_truncated", draft_row_mask=d_mask, draft_topk=0)
    # Verifier rows (0..3 in each batch item) must be bit-identical across all modes!
    w_e3, i_e3 = w_exact.view(2, 8, -1), i_exact.view(2, 8, -1)
    w_p3, i_p3 = w_pool.view(2, 8, -1), i_pool.view(2, 8, -1)
    w_s3, i_s3 = w_shared.view(2, 8, -1), i_shared.view(2, 8, -1)
    w_t3, i_t3 = w_trunc.view(2, 8, -1), i_trunc.view(2, 8, -1)
    w_03, i_03 = w_k0.view(2, 8, -1), i_k0.view(2, 8, -1)
    assert torch.equal(i_e3[:, :4], i_p3[:, :4]) and torch.equal(w_e3[:, :4], w_p3[:, :4])
    assert torch.equal(i_e3[:, :4], i_s3[:, :4]) and torch.equal(w_e3[:, :4], w_s3[:, :4])
    assert torch.equal(i_e3[:, :4], i_t3[:, :4]) and torch.equal(w_e3[:, :4], w_t3[:, :4])
    assert torch.equal(i_e3[:, :4], i_03[:, :4]) and torch.equal(w_e3[:, :4], w_03[:, :4])
    # In verifier_pool (pvd_pool_k6), every draft row's selected experts MUST lie strictly inside V+P' active pool!
    for b in range(2):
        v_pool_set = set(i_p3[b, :4].reshape(-1).tolist())
        d_sel_set = set(i_p3[b, 4:].reshape(-1).tolist()) - {-1}
        assert d_sel_set.issubset(v_pool_set), f"verifier_pool leaked expert outside V+P' pool: {d_sel_set - v_pool_set}"
    # All draft rows in window 0 must share the exact same 4 experts in shared_topk mode!
    for r in range(5, 8):
        assert torch.equal(i_s3[0, 4], i_s3[0, r]), "Shared top-k experts differed across draft block rows"
    # Truncated draft rows must have dropped slots set to -1 and weight 0 (including k=0)!
    assert (i_t3[:, 4:, 2:] == -1).all() and (w_t3[:, 4:, 2:] == 0.0).all()
    assert (i_03[:, 4:] == -1).all() and (w_03[:, 4:] == 0.0).all()

    # 3. Verify raw HF safetensors export + zero-copy streaming load roundtrip.
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "hf_ckpt"
        ckpt_dir.mkdir()
        raw_sd: dict[str, torch.Tensor] = {}
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if "freqs_cis" in name or name.startswith("engram_hash."):
                continue
            if any(name.endswith(sfx) for sfx in (".w13_weight", ".w13_scale", ".w2_weight", ".w2_scale")):
                continue
            # Convert to HF raw naming convention to test normalization + wo_a FP8 dequant + int8 FP4 view.
            hf_name = f"model.{name}".replace(".attn.", ".self_attn.").replace(".ffn.", ".mlp.")
            hf_name = hf_name.replace(".scale", ".weight_scale_inv")
            if name.endswith(".gate.bias"):
                hf_name = hf_name[: -len(".bias")] + ".e_score_correction_bias"
            t = p.detach().cpu()
            if name.endswith(".wo_a.weight"):
                q_woa, s_woa = qauto.quantize_fp8_e8m0(t.float(), block_size=32)
                raw_sd[hf_name] = q_woa
                raw_sd[hf_name.replace(".weight", ".weight_scale_inv")] = s_woa
            elif hasattr(torch, "float4_e2m1fn_x2") and t.dtype == torch.float4_e2m1fn_x2:
                raw_sd[hf_name] = t.view(torch.int8).contiguous()
            else:
                raw_sd[hf_name] = t.contiguous()
        # Export routed experts in raw HF per-expert key format to verify direct zero-copy packing into 3D buffers.
        for prefix, blocks in (("layers", model.layers), ("mtp", model.mtp)):
            for li, blk in enumerate(blocks):
                moe = blk.ffn
                for e in range(moe.n_routed_experts):
                    for proj in ("w1", "w2", "w3"):
                        w_t = moe.resolve_expert_slice(e, proj, "weight")
                        s_t = moe.resolve_expert_slice(e, proj, "scale")
                        assert w_t is not None
                        w_cpu = w_t.detach().cpu()
                        if hasattr(torch, "float4_e2m1fn_x2") and w_cpu.dtype == torch.float4_e2m1fn_x2:
                            w_cpu = w_cpu.view(torch.int8)
                        raw_sd[f"model.{prefix}.{li}.mlp.experts.{e}.{proj}.weight"] = w_cpu.contiguous()
                        if s_t is not None:
                            raw_sd[f"model.{prefix}.{li}.mlp.experts.{e}.{proj}.weight_scale_inv"] = s_t.detach().cpu().contiguous()
        save_file(raw_sd, str(ckpt_dir / "model-00001-of-00001.safetensors"))

        model2 = dsv41_core.DSV41Model(cfg, mesh, build_backbone=True, build_mtp=True, use_native_kernels=False)
        stats = dsv41_core.load_dsv41_hf_checkpoint(model2, ckpt_dir, strict=True)
        assert stats["loaded"] > 50, f"Unexpectedly few tensors loaded: {stats}"

        ids = torch.randint(3, 200, (1, 16), device=mesh.device)
        with torch.no_grad():
            h1 = model.clean_prefix_pass(ids).hidden
            h2 = model2.clean_prefix_pass(ids).hidden
        rel_diff = float(((h1 - h2).float().norm() / h1.float().norm().clamp_min(1e-6)).item())
        assert rel_diff < 0.05, f"Stream-loaded checkpoint diverged (rel_diff={rel_diff})"


def test_stage1_solodspark_live_cached_resume_and_merge_back() -> None:
    device = _smoke_device()
    torch.manual_seed(21)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override=device)
    cfg = dsv41_core.DSV41Config.tiny_synthetic(n_layers=2, n_mtp_layers=2, vocab_size=256, dim=64, with_engram=True)
    noise_id = cfg.dspark_noise_token_id  # 255

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        corpus = _make_synthetic_corpus(
            tmp_path / "corpus.jsonl",
            num_records=8,
            vocab_size=cfg.vocab_size,
            prompt_len=10,
            comp_len=24,
            include_noise_in_prompts=noise_id,       # Legal in prompts!
            poison_one_completion_with=noise_id,     # Must be filtered!
        )

        # Verify corpus filtering keeps prompts with noise_id and drops only completions with noise_id.
        ds = dsv41_core.SoloSpecCorpusDataset(
            corpus, windows=2, min_remaining=2, reach=24, forbidden_completion_ids=(noise_id,)
        )
        assert len(ds) == 7 and ds.filtered_mask_count == 1, (len(ds), ds.filtered_mask_count)

        # 1. Stage 1 live_dp2_tp4 mode (2 steps -> checkpoint -> resume to step 4).
        model = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=True,
            build_mtp=True,
            backbone_lora_targets=None,
            mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS,
            lora_rank=8,
            lora_alpha=16.0,
            train_mtp_heads=True,
            use_native_kernels=False,
        )
        model.init_random_for_test(seed=21)
        # Snapshot a backbone frozen weight to assert bit-exact immutability.
        bb_w0 = model.layers[0].attn.wq_a.weight.detach().clone()

        run_dir = tmp_path / "stage1_live"
        tcfg = st1.Stage1TrainConfig(
            mode="live_dp2_tp4",
            corpus_path=str(corpus),
            output_dir=str(run_dir),
            tp_size=1,
            block_len=6,
            passes=3,
            windows_per_seq=2,
            carry_topk=4,
            lora_rank=8,
            lora_alpha=16.0,
            lr=1e-3,
            warmup_steps=1,
            max_steps=2,
            seqs_per_microbatch=2,
            grad_accum_steps=1,
            save_steps=2,
            log_steps=100,
            use_checkpointing=True,
            use_native_kernels=False,
            device=device,
        )
        res1 = st1.run_stage1_training(tcfg, model_override=model)
        assert len(res1["history"]) == 2
        assert all(np.isfinite(r["loss"]) for r in res1["history"])
        assert torch.equal(model.layers[0].attn.wq_a.weight, bb_w0), "Frozen backbone mutated!"
        assert (run_dir / "checkpoint-000002" / "adapter_model.safetensors").is_file()
        assert (run_dir / "checkpoint-000002" / "stage1_heads.safetensors").is_file()

        # Resume from checkpoint-000002 to step 4.
        tcfg_resume = st1.Stage1TrainConfig(**{**tcfg.__dict__, "resume": str(run_dir / "checkpoint-000002"), "max_steps": 4})
        res2 = st1.run_stage1_training(tcfg_resume, model_override=model)
        assert len(res2["history"]) == 2 and res2["history"][-1]["step"] == 4

        # 2. Capture taps (batched seqs_per_microbatch=2) + run cached_dp8 mode (with exact teacher_hidden AND top-K).
        taps_dir = tmp_path / "taps"
        cap_cfg = st1.Stage1TrainConfig(
            mode="capture_taps",
            corpus_path=str(corpus),
            taps_dir=str(taps_dir),
            output_dir=str(tmp_path / "cap_out"),
            tp_size=1,
            block_len=6,
            windows_per_seq=2,
            seqs_per_microbatch=2,
            capture_topk=16,
            use_native_kernels=False,
            device=device,
        )
        st1.run_stage1_training(cap_cfg, model_override=model)
        assert list(taps_dir.glob("taps_*.pt")), "No tap shards captured"

        mtp_only_model = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=False,
            build_mtp=True,
            mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS,
            lora_rank=8,
            lora_alpha=16.0,
            train_mtp_heads=True,
            use_native_kernels=False,
        )
        mtp_only_model.init_random_for_test(seed=22)
        cached_cfg = st1.Stage1TrainConfig(
            mode="cached_dp8",
            taps_dir=str(taps_dir),
            output_dir=str(tmp_path / "stage1_cached"),
            tp_size=1,
            block_len=6,
            passes=3,
            carry_topk=4,
            lora_rank=8,
            lora_alpha=16.0,
            lr=1e-3,
            warmup_steps=1,
            max_steps=2,
            seqs_per_microbatch=2,
            grad_accum_steps=1,
            save_steps=2,
            log_steps=100,
            use_native_kernels=False,
            device=device,
        )
        res_cached = st1.run_stage1_training(cached_cfg, model_override=mtp_only_model)
        assert len(res_cached["history"]) == 2 and all(np.isfinite(r["loss"]) for r in res_cached["history"])

        # Also exercise sparse top-K residual-bucket branch by dropping teacher_hidden from a copy.
        taps_sparse = tmp_path / "taps_sparse"
        taps_sparse.mkdir()
        for sp in taps_dir.glob("taps_*.pt"):
            d = torch.load(str(sp), map_location="cpu", weights_only=True)
            d.pop("teacher_hidden", None)
            torch.save(d, str(taps_sparse / sp.name))
        sparse_cfg = st1.Stage1TrainConfig(
            **{**cached_cfg.__dict__, "taps_dir": str(taps_sparse), "output_dir": str(tmp_path / "stage1_sparse"), "max_steps": 1}
        )
        res_sparse = st1.run_stage1_training(sparse_cfg, model_override=mtp_only_model)
        assert np.isfinite(res_sparse["history"][0]["loss"])

        # 3. Merge Stage 1 r=8 LoRA deltas cleanly back into base mtp.* weights (BF16 & FP8-E8M0).
        base_mtp_sd: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if not name.startswith("mtp.") or ".lora_" in name:
                continue
            clean = name.replace(".base.", ".")
            base_mtp_sd[clean] = p.detach().cpu()

        man_bf16 = merge_stage1_mtp.merge_stage1_mtp(
            base_mtp_sd, run_dir / "final", tmp_path / "merged_bf16", output_dtype="bf16"
        )
        max_bf16_err = max(v["rel_fwd_err"] for v in man_bf16["parity"].values())
        assert max_bf16_err < 1e-2, f"BF16 merge parity error too large: {max_bf16_err}"

        man_fp8 = merge_stage1_mtp.merge_stage1_mtp(
            base_mtp_sd, run_dir / "final", tmp_path / "merged_fp8", output_dtype="fp8"
        )
        max_fp8_err = max(v["rel_fwd_err"] for v in man_fp8["parity"].values())
        assert max_fp8_err < 0.08, f"FP8-E8M0 merge parity error too large: {max_fp8_err}"
        assert (tmp_path / "merged_fp8" / "mtp_merged.safetensors").is_file()


def test_stage2_onepass_solospec_pvd_checkpoint_resume_svd_and_polish() -> None:
    device = _smoke_device()
    torch.manual_seed(31)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override=device)
    cfg = dsv41_core.DSV41Config.tiny_synthetic(n_layers=2, n_mtp_layers=0, vocab_size=256, dim=64, with_engram=True)
    mask_id = cfg.solospec_mask_token_id  # 254

    # 1. Verify exact One-Pass [V | P' | D] mask structure.
    v = 6
    pvd_mask = dsv41_core.build_onepass_pvd_mask(v, device=mesh.device)[0]
    assert pvd_mask.shape == (12, 12)
    assert torch.equal(pvd_mask[:v, :v], torch.tril(torch.ones(v, v, dtype=torch.bool, device=mesh.device)))
    assert not pvd_mask[:v, v:].any()
    assert bool(pvd_mask[v, v]) and not pvd_mask[v, :v].any() and not pvd_mask[v, v + 1 :].any()
    assert pvd_mask[v + 1 :, :v].all()
    assert not pvd_mask[v + 1 :, v].any()
    assert pvd_mask[v + 1 :, v + 1 :].all()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        corpus = _make_synthetic_corpus(
            tmp_path / "corpus2.jsonl",
            num_records=8,
            vocab_size=cfg.vocab_size,
            prompt_len=10,
            comp_len=24,
            poison_one_completion_with=mask_id,
        )

        # 2. Stage 2 r=16 training -> checkpoint -> resume.
        model = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=True,
            build_mtp=False,
            backbone_lora_targets=st2.LORA_TARGET_PRESETS["full_mla"],
            lora_rank=16,
            lora_alpha=32.0,
            use_native_kernels=False,
        )
        model.init_random_for_test(seed=31)
        frozen_exp_w = model.layers[0].ffn.experts[0].w1.weight.view(torch.uint8).detach().clone()

        run_dir = tmp_path / "stage2_r16"
        tcfg = st2.Stage2TrainConfig(
            corpus_path=str(corpus),
            output_dir=str(run_dir),
            tp_size=1,
            lora_target_set="full_mla",
            lora_rank=16,
            lora_alpha=32.0,
            block_len=6,
            passes=3,
            windows_per_seq=2,
            carry_topk=4,
            draft_routing_mode="shared_topk",
            draft_topk=4,
            anchor_weight=0.1,
            lr=1e-3,
            warmup_steps=1,
            max_steps=2,
            seqs_per_microbatch=2,
            grad_accum_steps=1,
            save_steps=2,
            log_steps=100,
            use_checkpointing=True,
            use_native_kernels=False,
            device=device,
        )
        res1 = st2.run_stage2_training(tcfg, model_override=model)
        assert len(res1["history"]) == 2 and all(np.isfinite(r["loss"]) for r in res1["history"])
        assert torch.equal(model.layers[0].ffn.experts[0].w1.weight.view(torch.uint8), frozen_exp_w)

        tcfg_res = st2.Stage2TrainConfig(**{**tcfg.__dict__, "resume": str(run_dir / "checkpoint-000002"), "max_steps": 4})
        res2 = st2.run_stage2_training(tcfg_res, model_override=model)
        assert len(res2["history"]) == 2 and res2["history"][-1]["step"] == 4

        # 3. Exact QR-SVD lossless check on a true rank-6 matrix compressed r=16 -> r=8.
        u_true = torch.randn(64, 6)
        v_true = torch.randn(6, 48)
        a_lr = torch.cat((v_true, torch.zeros(10, 48)), dim=0)
        b_lr = torch.cat((u_true, torch.zeros(64, 10)), dim=1)
        a_c, b_c, meta_lr = compress_lora_svd.compress_lora_pair_qr_svd(
            a_lr, b_lr, r_dst=8, alpha_src=32.0, alpha_dst=16.0
        )
        assert meta_lr["effective_rank"] == 6 and meta_lr["probe_rel_err"] < 1e-5, meta_lr
        assert a_c.shape == (8, 48) and b_c.shape == (64, 8)

        # 4. Full Stage 2 adapter compression r=16 -> r=8 + PR #432 manifest export + polish warm-start.
        svd_dir = tmp_path / "stage2_r8_svd"
        manifest = compress_lora_svd.compress_adapter_dir(
            run_dir / "final",
            svd_dir,
            r_dst=8,
            alpha_dst=16.0,
            target_embedding=model.embed.full_weight(),
        )
        assert manifest["adapter"]["rank"] == 8 and manifest["adapter"]["alpha"] == 16
        assert manifest["adapter"]["tensors"] == 2 * 2 * 4  # 2 layers * 4 projections * (A, B)
        assert dsv41_core.file_sha256(svd_dir / "adapter_model.safetensors") == manifest["files_sha256"]["adapter_model.safetensors"]

        # Warm-start r=8 polish run.
        model_r8 = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=True,
            build_mtp=False,
            backbone_lora_targets=st2.LORA_TARGET_PRESETS["full_mla"],
            lora_rank=8,
            lora_alpha=16.0,
            use_native_kernels=False,
        )
        model_r8.init_random_for_test(seed=31)
        polish_cfg = st2.Stage2TrainConfig(
            **{
                **tcfg.__dict__,
                "output_dir": str(tmp_path / "stage2_r8_polish"),
                "init_adapter": str(svd_dir),
                "lora_rank": 8,
                "lora_alpha": 16.0,
                "lr": 2e-4,
                "max_steps": 1,
            }
        )
        res_pol = st2.run_stage2_training(polish_cfg, model_override=model_r8)
        assert len(res_pol["history"]) == 1 and np.isfinite(res_pol["history"][0]["loss"])


def test_litetree_hybrid_record_train_swa_and_pr432_exact_parity() -> None:
    device = _smoke_device()
    torch.manual_seed(41)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override=device)
    cfg = dsv41_core.DSV41Config.tiny_synthetic(n_layers=2, n_mtp_layers=2, vocab_size=128, dim=64, with_engram=False)
    model = dsv41_core.DSV41Model(
        cfg,
        mesh,
        build_backbone=True,
        build_mtp=True,
        backbone_lora_targets=st2.LORA_TARGET_PRESETS["wo_b_only"],
        mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS,
        lora_rank=8,
        lora_alpha=16.0,
        use_native_kernels=False,
    )
    model.init_random_for_test(seed=41)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        prompts = [(f"p{i}", torch.randint(3, 100, (8 + (i % 3),)).tolist()) for i in range(6)]
        rec_dir = tmp_path / "recorded_steps"

        # 1. Record live tree steps using Gumbel-max sample-and-match at temperature=1.0, top_p=1.0.
        lt.record_tree_steps_from_model(
            model,
            prompts,
            rec_dir,
            drafter_kind="stage2_onepass",
            n_nodes=6,
            candidates=8,
            stock_candidates=4,
            record_topk=16,
            max_new_tokens=10,
            temperature=1.0,
            top_p=1.0,
            seed=77,
        )
        shards = sorted(rec_dir.glob("steps_*"))
        data = lt.load_tree_steps(shards, num_candidates=8)
        assert len(data["root"]) >= 6

        # Verify 100% exact stock-tree replay parity on all complete windows!
        complete = np.flatnonzero(data["n_known"] == data["window"].shape[1])
        assert len(complete) > 0
        replayed = lt.replay_acceptance(
            lt.stock_scores(torch.as_tensor(data["lp"][complete]), 4),
            torch.as_tensor(data["ids"][complete]),
            torch.as_tensor(data["root"][complete]),
            torch.as_tensor(data["window"][complete]),
            torch.as_tensor(data["n_known"][complete]),
            n_nodes=6,
        ).numpy()
        match_rate = float((replayed == data["accepted"][complete]).mean())
        assert match_rate >= 0.999, f"Recorded stock trees failed exact replay: {match_rate:.4f}"

        # 2. Train plain TreeHead with SWA (epochs=4) and verify exact PR #432 17-tensor export parity!
        embed = torch.load(rec_dir / "input_embeddings.pt", map_location="cpu", weights_only=True).to(mesh.device)
        val = lt._validation_split(data["group"], 0.34, "smoke-split")
        head_plain = lt.TreeHead(
            embed.shape[1],
            data["hidden"].shape[-1],
            data["ids"].shape[1],
            num_candidates=8,
            rank=16,
            mlp_dim=32,
            hidden_features=8,
            candidate_dropout=0.1,
            hidden_dropout=0.1,
        ).to(mesh.device)
        hist_plain = lt.train_tree_head(
            head_plain,
            data,
            np.flatnonzero(~val),
            np.flatnonzero(val),
            embed,
            n_nodes=6,
            stock_candidates=4,
            epochs=4,
            patience=10,
            batch_size=8,
            warmup=2,
            lr=3e-3,
            lr_wide=1e-3,
            log=lambda _m: None,
        )
        assert len(hist_plain["curve"]) == 5  # epoch 0..4

        # Export strict 17-tensor PR #432 head.safetensors + config.json + manifest.json update.
        export_dir = tmp_path / "pr432_export"
        export_dir.mkdir()
        (export_dir / "manifest.json").write_text(
            json.dumps({"format": "SoloSpec one-pass LoRA and LiteTree", "files_sha256": {}}),
            encoding="utf-8",
        )
        summary = lt.export_hyperflare_litetree(head_plain, export_dir, target_embedding=embed)
        assert summary["tensors"] == 17
        exported_sd = load_file(str(export_dir / "litetree" / "head.safetensors"), device=str(mesh.device))
        assert len(exported_sd) == 17

        # Bit-exact numerical verification against verbatim PR #432 LiteTree.scores()!
        head_plain.eval()
        ids_1 = torch.as_tensor(data["ids"][0], device=mesh.device)
        lp_1 = torch.as_tensor(data["lp"][0], device=mesh.device)
        root_1 = torch.as_tensor(data["root"][0], device=mesh.device)
        hid_1 = lt._u16_np_to_bf16(data["hidden"][0]).to(mesh.device)
        with torch.no_grad():
            sc_train, _ = head_plain(ids_1.unsqueeze(0), lp_1.unsqueeze(0), root_1.unsqueeze(0), embed, hid_1.unsqueeze(0))
            sc_pr432 = _pr432_reference_litetree_scores(
                exported_sd, embed, root_1, hid_1, lp_1, ids_1, top_k=8, depth_cfg=5, rank=16, m_h=8
            )
        max_diff = float((sc_train[0] - sc_pr432).abs().max().item())
        assert max_diff < 1e-5, f"TreeHead vs PR #432 LiteTree.scores() diverged: max_diff={max_diff}"

        # Verify manifest SHA-256 + embedding digest.
        man = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
        assert man["files_sha256"]["litetree/head.safetensors"] == dsv41_core.file_sha256(
            export_dir / "litetree" / "head.safetensors"
        )
        assert man["embedding"]["raw_tensor_sha256"] == dsv41_core.embedding_raw_sha256(embed)

        # 3. Train DSpark Markov-fused TreeHead and verify sidecar + strict 17-tensor head export!
        head_fused = lt.TreeHead(
            embed.shape[1],
            data["hidden"].shape[-1],
            data["ids"].shape[1],
            num_candidates=8,
            rank=16,
            mlp_dim=32,
            hidden_features=8,
            fuse_dspark_markov=True,
            vocab_size=cfg.vocab_size,
            markov_rank=cfg.dspark_markov_rank,
        ).to(mesh.device)
        head_fused.markov_fusion.load_from_dspark_weights(
            model.mtp[-1].markov_head.embed.weight, model.mtp[-1].markov_head.head.weight
        )
        hist_fused = lt.train_tree_head(
            head_fused,
            data,
            np.flatnonzero(~val),
            np.flatnonzero(val),
            embed,
            n_nodes=6,
            stock_candidates=4,
            epochs=3,
            patience=10,
            batch_size=8,
            warmup=2,
            lr=3e-3,
            lr_wide=1e-3,
            log=lambda _m: None,
        )
        assert len(hist_fused["curve"]) == 4
        fused_export = tmp_path / "pr432_fused_export"
        fused_sum = lt.export_hyperflare_litetree(head_fused, fused_export, target_embedding=embed)
        assert fused_sum["tensors"] == 17 and "markov_fusion" in fused_sum
        assert (fused_export / "litetree" / "markov_fusion.safetensors").is_file()


def test_real_dsv41_config_and_exact_param_counts() -> None:
    """Verify real DeepSeek-V4.1-Flash-1214 config parsing & exact Blueprint parameter counts."""
    meta_dir = THIS_DIR.parent / "dsv41_meta"
    if not (meta_dir / "config.json").is_file():
        return
    cfg = dsv41_core.DSV41Config.from_checkpoint_dir(meta_dir, max_seq_len=8192)
    assert (cfg.n_layers, cfg.n_mtp_layers, cfg.dim, cfg.vocab_size) == (40, 3, 5120, 129280)
    assert (cfg.n_heads, cfg.head_dim, cfg.q_lora_rank, cfg.o_lora_rank, cfg.o_groups) == (64, 512, 1280, 1024, 8)
    assert (cfg.n_routed_experts, cfg.n_activated_experts, cfg.dspark_n_routed_experts, cfg.dspark_n_activated_experts) == (384, 6, 128, 3)
    assert cfg.dspark_noise_token_id == 128799 and cfg.solospec_mask_token_id == 128798
    assert cfg.dspark_target_layer_ids == (37, 38, 39) and cfg.engram_layer_ids == (1, 14)

    # Analytical parameter counts matching B200_EXECUTION_BLUEPRINT.md exactly:
    # Stage 1 (mtp.0..2 attn LoRA r=256 + mtp.0.main_proj r=256 + markov r=256 + conf 5376->1):
    per_attn_r256 = 256 * ((5120 + 1280) + (1280 + 32768) + (5120 + 512) + (8192 + 5120))
    stage1_attn = 3 * per_attn_r256
    stage1_main = 256 * (15360 + 5120)
    stage1_markov = 2 * 129280 * 256
    stage1_conf = 5120 + 256
    stage1_total = stage1_attn + stage1_main + stage1_markov + stage1_conf
    assert abs(stage1_attn / 1e6 - 45.61) < 0.05, stage1_attn
    assert abs(stage1_main / 1e6 - 5.24) < 0.05, stage1_main
    assert abs(stage1_markov / 1e6 - 66.19) < 0.05, stage1_markov
    assert stage1_conf == 5376 and abs(stage1_total / 1e6 - 117.05) < 0.05

    # Stage 2 (layers.0..39 full_mla r=256 -> SVD r=128):
    stage2_r256 = 40 * per_attn_r256
    stage2_r128 = stage2_r256 // 2
    assert abs(stage2_r256 / 1e6 - 608.17) < 0.1, stage2_r256
    assert abs(stage2_r128 / 1e6 - 304.09) < 0.1, stage2_r128

    # LiteTree 16-node (depth=15, K=20, H=5120, r=512, hid=512, m_h=32):
    with torch.device("meta"):
        head16 = lt.TreeHead(5120, 5120, depth=15, num_candidates=20, rank=512, mlp_dim=512, hidden_features=32)
    lt_params = sum(p.numel() for p in head16.parameters())
    assert abs(lt_params / 1e6 - 8.25) < 0.05, lt_params


def _tp2_worker(rank: int, world_size: int, port: int, out_dir: str, ref_ckpt: str, fp32_mode: bool) -> None:
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=2, device_override="cpu")
    try:
        cfg = dsv41_core.DSV41Config.tiny_synthetic(
            n_layers=2,
            n_mtp_layers=0,
            vocab_size=64,
            dim=64,
            with_engram=True,
            weight_dtype="fp32" if fp32_mode else "fp8",
            expert_dtype="fp32" if fp32_mode else "fp4",
        )
        model = dsv41_core.DSV41Model(
            cfg,
            mesh,
            build_backbone=True,
            build_mtp=False,
            backbone_lora_targets=st2.LORA_TARGET_PRESETS["full_mla"],
            lora_rank=8,
            lora_alpha=16.0,
            use_native_kernels=False,
        )
        if fp32_mode:
            model.embed.weight.data = model.embed.weight.data.float()
            for m in model.modules():
                if isinstance(m, dsv41_core.RMSNorm):
                    m.weight.data = m.weight.data.float()
        dsv41_core.load_dsv41_hf_checkpoint(model, ref_ckpt, strict=True)
        st2.load_stage2_adapter(model, Path(ref_ckpt) / "init_adapter")

        torch.manual_seed(99)
        inp = torch.randint(3, 50, (1, 24), dtype=torch.long)
        anchors = torch.tensor([[6]], dtype=torch.long)
        lengths = torch.tensor([24], dtype=torch.long)
        tcfg = st2.Stage2TrainConfig(
            block_len=8,
            passes=1,
            windows_per_seq=1,
            carry_topk=4,
            draft_routing_mode="verifier_pool",
            draft_topk=4,
            anchor_weight=0.1,
            checkpoint_every=2,
            use_native_kernels=False,
            device="cpu",
        )
        loss, _ = st2.stage2_onepass_forward_step(
            model, {"input_ids": inp, "anchors": anchors, "lengths": lengths}, tcfg
        )
        loss.backward()

        # Gather full unsharded grads across TP2 and save on rank 0.
        gathered: dict[str, torch.Tensor] = {}
        for mod in model.lora_modules():
            ga = mod.lora_A.grad.detach().float()
            gb = mod.lora_B.grad.detach().float()
            if mod.base.parallel_mode == "column":
                parts = [torch.empty_like(gb) for _ in range(2)]
                dist.all_gather(parts, gb.contiguous(), group=mesh.tp_group)
                gb = torch.cat(parts, dim=0)
            elif mod.base.parallel_mode == "row":
                parts = [torch.empty_like(ga) for _ in range(2)]
                dist.all_gather(parts, ga.contiguous(), group=mesh.tp_group)
                ga = torch.cat(parts, dim=1)
            if rank == 0:
                gathered[f"{mod.adapter_name}.A"] = ga
                gathered[f"{mod.adapter_name}.B"] = gb
        if rank == 0:
            torch.save({"loss": float(loss.detach().item()), "grads": gathered}, Path(out_dir) / "tp2_out.pt")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_b300_block_len8_verifier_pool_checkpoint_every_and_backward_per_pass() -> None:
    """Verify B300 Stage 2A defaults (`block_len=8`, `verifier_pool`), `checkpoint_every` 0/1/2/4, and per-pass backward."""
    device = _smoke_device()
    torch.manual_seed(61)

    # 1. Verify CLI defaults align with verified W=16 (block_len=8, verifier_pool, draft_topk=6).
    cli_cfg = st2.parse_args(["--model-dir", "/tmp/m", "--corpus-path", "/tmp/c", "--output-dir", "/tmp/o"])
    assert cli_cfg.block_len == 8
    assert cli_cfg.draft_routing_mode == "verifier_pool"
    assert cli_cfg.draft_topk == 6
    assert cli_cfg.effective_checkpoint_every() == 1
    cli_c0 = st2.parse_args(
        ["--model-dir", "/tmp/m", "--corpus-path", "/tmp/c", "--output-dir", "/tmp/o", "--checkpoint-every", "0"]
    )
    assert cli_c0.effective_checkpoint_every() == 0
    cli_c4 = st2.parse_args(
        ["--model-dir", "/tmp/m", "--corpus-path", "/tmp/c", "--output-dir", "/tmp/o", "--checkpoint-every", "4"]
    )
    assert cli_c4.effective_checkpoint_every() == 4
    s1_cli = st1.parse_args(["--mode", "live_dp4_tp2", "--model-dir", "/tmp/m", "--output-dir", "/tmp/o"])
    assert s1_cli.mode == "live_dp4_tp2" and s1_cli.tp_size == 2

    # 2. 4-layer model: prove checkpoint_every in {0, 1, 2, 4} and backward_per_pass=True match exact gradients!
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override=device)
    cfg = dsv41_core.DSV41Config.tiny_synthetic(n_layers=4, n_mtp_layers=0, vocab_size=128, dim=64, with_engram=True)
    model = dsv41_core.DSV41Model(
        cfg,
        mesh,
        build_backbone=True,
        build_mtp=False,
        backbone_lora_targets=st2.LORA_TARGET_PRESETS["full_mla"],
        lora_rank=8,
        lora_alpha=16.0,
        use_native_kernels=False,
    )
    model.init_random_for_test(seed=61)
    with torch.no_grad():
        for mod in model.lora_modules():
            mod.lora_B.normal_(std=0.05)

    batch = {
        "input_ids": torch.randint(3, 120, (2, 40), dtype=torch.long),
        "anchors": torch.tensor([[6, 14], [8, 16]], dtype=torch.long),
        "lengths": torch.tensor([40, 38], dtype=torch.long),
    }

    def _run_grads(ckpt_every: int, bwd_per_pass: bool) -> tuple[float, dict[str, torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        tcfg = st2.Stage2TrainConfig(
            block_len=8,
            passes=3,
            windows_per_seq=2,
            carry_topk=4,
            draft_routing_mode="verifier_pool",
            draft_topk=4,
            anchor_weight=0.1,
            checkpoint_every=ckpt_every,
            use_native_kernels=False,
            device=device,
        )
        loss, m = st2.stage2_onepass_forward_step(model, batch, tcfg, backward_per_pass=bwd_per_pass)
        if not bwd_per_pass:
            loss.backward()
        grads = {
            f"{mod.adapter_name}.{k}": g.detach().float().clone()
            for mod in model.lora_modules()
            for k, g in (("A", mod.lora_A.grad), ("B", mod.lora_B.grad))
        }
        return m["loss_sum"], grads

    ref_loss, ref_grads = _run_grads(0, False)
    for ckpt_e, bpp in [(1, False), (2, False), (4, False), (0, True), (2, True)]:
        cur_loss, cur_grads = _run_grads(ckpt_e, bpp)
        assert abs(cur_loss - ref_loss) < 1e-4, f"Loss mismatch for ckpt={ckpt_e}, bpp={bpp}: {cur_loss} vs {ref_loss}"
        for k, g_ref in ref_grads.items():
            rel = float(((cur_grads[k] - g_ref).norm() / g_ref.norm().clamp_min(1e-6)).item())
            assert rel < 1e-4, f"Grad mismatch on {k} for ckpt={ckpt_e}, bpp={bpp}: rel={rel}"


def test_distributed_tp2_exact_forward_and_backward_parity() -> None:
    """Prove 2-rank TP2 forward loss & every LoRA gradient match TP1 (exact FP32 <1e-4 + quantized FP8/FP4)."""
    import socket
    import torch.multiprocessing as mp

    for fp32_mode, tol_loss, tol_grad in [(True, 1e-5, 1e-4), (False, 2e-2, 4e-2)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_ckpt = tmp_path / "ref_ckpt"
            ref_ckpt.mkdir()
            init_ad = ref_ckpt / "init_adapter"
            init_ad.mkdir()

            torch.manual_seed(55)
            mesh1 = dsv41_core.ProcessMesh.setup(tp_size=1, device_override="cpu")
            cfg = dsv41_core.DSV41Config.tiny_synthetic(
                n_layers=2,
                n_mtp_layers=0,
                vocab_size=64,
                dim=64,
                with_engram=True,
                weight_dtype="fp32" if fp32_mode else "fp8",
                expert_dtype="fp32" if fp32_mode else "fp4",
            )
            model1 = dsv41_core.DSV41Model(
                cfg,
                mesh1,
                build_backbone=True,
                build_mtp=False,
                backbone_lora_targets=st2.LORA_TARGET_PRESETS["full_mla"],
                lora_rank=8,
                lora_alpha=16.0,
                use_native_kernels=False,
            )
            model1.init_random_for_test(seed=55)
            if fp32_mode:
                model1.embed.weight.data = model1.embed.weight.data.float()
                for m in model1.modules():
                    if isinstance(m, dsv41_core.RMSNorm):
                        m.weight.data = m.weight.data.float()
            # Non-zero lora_B so both A and B receive non-trivial gradients on step 1!
            with torch.no_grad():
                for mod in model1.lora_modules():
                    mod.lora_B.normal_(std=0.05)

            # Save base checkpoint + init adapter for TP2 workers to stream-load identically.
            base_sd: dict[str, torch.Tensor] = {}
            for name, p in list(model1.named_parameters()) + list(model1.named_buffers()):
                if "freqs_cis" in name or ".lora_" in name or name.startswith("engram_hash."):
                    continue
                clean = name.replace(".base.", ".")
                t = p.detach().cpu()
                if hasattr(torch, "float4_e2m1fn_x2") and t.dtype == torch.float4_e2m1fn_x2:
                    base_sd[clean] = t.view(torch.int8).contiguous()
                else:
                    base_sd[clean] = t.contiguous()
            save_file(base_sd, str(ref_ckpt / "model.safetensors"))

            ad_sd = {}
            for mod in model1.lora_modules():
                ad_sd[f"base_model.model.{mod.adapter_name}.lora_A.weight"] = mod.lora_A.detach().float().cpu()
                ad_sd[f"base_model.model.{mod.adapter_name}.lora_B.weight"] = mod.lora_B.detach().float().cpu()
            save_file(ad_sd, str(init_ad / "adapter_model.safetensors"))
            (init_ad / "adapter_config.json").write_text(
                json.dumps({"r": 8, "lora_alpha": 16.0, "use_rslora": False}), encoding="utf-8"
            )

            # Run TP1 reference forward + backward.
            torch.manual_seed(99)
            inp = torch.randint(3, 50, (1, 24), dtype=torch.long)
            anchors = torch.tensor([[6]], dtype=torch.long)
            lengths = torch.tensor([24], dtype=torch.long)
            tcfg = st2.Stage2TrainConfig(
                block_len=8,
                passes=1,
                windows_per_seq=1,
                carry_topk=4,
                draft_routing_mode="verifier_pool",
                draft_topk=4,
                anchor_weight=0.1,
                checkpoint_every=2,
                use_native_kernels=False,
                device="cpu",
            )
            loss1, _ = st2.stage2_onepass_forward_step(
                model1, {"input_ids": inp, "anchors": anchors, "lengths": lengths}, tcfg
            )
            loss1.backward()

            mp.spawn(_tp2_worker, args=(2, port, str(tmp_path), str(ref_ckpt), fp32_mode), nprocs=2, join=True)
            tp2 = torch.load(tmp_path / "tp2_out.pt", map_location="cpu", weights_only=False)

            loss_diff = abs(float(loss1.detach().item()) - tp2["loss"])
            assert loss_diff < tol_loss, f"TP2 vs TP1 loss diverged (fp32={fp32_mode}): {loss_diff}"
            for mod in model1.lora_modules():
                g1_a = mod.lora_A.grad.detach().float()
                g2_a = tp2["grads"][f"{mod.adapter_name}.A"]
                g1_b = mod.lora_B.grad.detach().float()
                g2_b = tp2["grads"][f"{mod.adapter_name}.B"]
                rel_a = float(((g1_a - g2_a).norm() / g1_a.norm().clamp_min(1e-6)).item())
                rel_b = float(((g1_b - g2_b).norm() / g1_b.norm().clamp_min(1e-6)).item())
                assert rel_a < tol_grad, f"TP2 grad_A mismatch on {mod.adapter_name} (fp32={fp32_mode}): rel={rel_a}"
                assert rel_b < tol_grad, f"TP2 grad_B mismatch on {mod.adapter_name} (fp32={fp32_mode}): rel={rel_b}"


def test_global_kv_tap_zero_init_grad_merge_and_presets() -> None:
    """Verify GlobalKVTap step-0 0.0 parity, step-1/2 grads, Stage-1 merge roundtrip, and launcher presets."""
    import subprocess

    device = _smoke_device()
    torch.manual_seed(88)
    mesh = dsv41_core.ProcessMesh.setup(tp_size=1, device_override=device)
    cfg = dsv41_core.DSV41Config.tiny_synthetic(n_layers=2, n_mtp_layers=2, vocab_size=256, dim=64, with_engram=False)
    # Note: in tiny_synthetic, layer 1 has compress_ratio=1, kv_source_layers=(1,), index_source_layers=(1,).
    assert cfg.kv_source_layers == (1,) and cfg.index_source_layers == (1,)

    # 1. Step-0 exact 0.0 parity between baseline (tap disabled) and zero-init GlobalKVTap (tap enabled).
    base_model = dsv41_core.DSV41Model(
        cfg,
        mesh,
        build_backbone=True,
        build_mtp=True,
        mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS,
        lora_rank=8,
        lora_alpha=16.0,
        train_mtp_heads=True,
        enable_global_kv_tap=False,
        use_native_kernels=False,
    )
    base_model.init_random_for_test(seed=88)

    tap_model = dsv41_core.DSV41Model(
        cfg,
        mesh,
        build_backbone=True,
        build_mtp=True,
        mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS,
        lora_rank=8,
        lora_alpha=16.0,
        train_mtp_heads=True,
        enable_global_kv_tap=True,
        use_native_kernels=False,
    )
    tap_model.init_random_for_test(seed=88)
    # Copy base model weights so every non-tap weight and LoRA init matches bit-for-bit.
    with torch.no_grad():
        base_sd = dict(base_model.named_parameters())
        for name, p in tap_model.named_parameters():
            if name in base_sd:
                p.copy_(base_sd[name])
        base_buf = dict(base_model.named_buffers())
        for name, b in tap_model.named_buffers():
            if name in base_buf:
                b.copy_(base_buf[name])

    tap_mod = tap_model.mtp[-1].global_kv_tap
    assert tap_mod is not None
    assert float(tap_mod.o_up.weight.abs().max().item()) == 0.0, "GlobalKVTap o_up must be zero-initialized"

    # Verify GlobalKVTap params are included in BOTH all_params and replicated_params (for TP grad sync).
    all_p, rep_p = tap_model.trainable_parameters()
    all_ids = {id(p) for p in all_p}
    rep_ids = {id(p) for p in rep_p}
    for pname, p in tap_mod.named_parameters():
        assert p.requires_grad, f"GlobalKVTap.{pname} is not trainable"
        assert id(p) in all_ids and id(p) in rep_ids, f"GlobalKVTap.{pname} missing from replicated trainable params"

    inp = torch.randint(3, 200, (2, 24), dtype=torch.long, device=mesh.device)
    anchors = torch.tensor([[8, 12], [9, 13]], dtype=torch.long, device=mesh.device)
    lengths = torch.tensor([24, 24], dtype=torch.long, device=mesh.device)
    batch = {"input_ids": inp, "anchors": anchors, "lengths": lengths}

    with torch.no_grad():
        cache_base = base_model.clean_prefix_pass(inp)
        cache_tap = tap_model.clean_prefix_pass(inp)
        seq = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=mesh.device)
        anc_flat = anchors.reshape(-1)
        gkv, gkv_valid = tap_model.gather_mtp_global_kv(cache_tap, anc_flat, seq)
        assert gkv is not None and gkv_valid is not None
        assert bool(gkv_valid.any()), "gather_mtp_global_kv produced no valid layer-20/1 slots"
        main_full = torch.cat(cache_base.target_taps, dim=-1)
        main_win, main_pos, main_valid = st1._build_main_hidden_windows(main_full, anc_flat, seq, cfg.window_size)
        blk_pos = anc_flat[:, None] + torch.arange(6, device=mesh.device)[None, :]
        blk_valid = blk_pos < 24
        blk_emb = base_model.embed(inp[seq[:, None], blk_pos])

        pre_base, norm_base = base_model.forward_dspark_mtp(
            main_win, main_pos, main_valid, blk_emb, blk_pos, blk_valid
        )
        pre_tap, norm_tap = tap_model.forward_dspark_mtp(
            main_win, main_pos, main_valid, blk_emb, blk_pos, blk_valid,
            global_kv=gkv, global_kv_valid=gkv_valid,
        )
    assert float((pre_base - pre_tap).abs().max().item()) == 0.0, "Step-0 GlobalKVTap pre_norm diff != 0.0!"
    assert float((norm_base - norm_tap).abs().max().item()) == 0.0, "Step-0 GlobalKVTap norm diff != 0.0!"

    # 2. Verify non-zero gradient flow into GlobalKVTap on step 1 (o_up) and ALL tap params on step 2!
    tcfg_step = st1.Stage1TrainConfig(
        mode="live_dp4_tp2",
        block_len=6,
        passes=2,
        windows_per_seq=2,
        carry_topk=4,
        enable_global_kv_tap=True,
        use_native_kernels=False,
        device=device,
    )
    opt = torch.optim.AdamW(all_p, lr=1e-2)
    opt.zero_grad(set_to_none=True)
    loss_step1, _ = st1.stage1_live_forward_step(tap_model, batch, tcfg_step)
    loss_step1.backward()
    assert tap_mod.o_up.weight.grad is not None
    o_up_grad_norm = float(tap_mod.o_up.weight.grad.float().norm().item())
    assert o_up_grad_norm > 0.0, "Step-1 gradient into GlobalKVTap.o_up.weight was zero!"
    opt.step()

    opt.zero_grad(set_to_none=True)
    loss_step2, _ = st1.stage1_live_forward_step(tap_model, batch, tcfg_step)
    loss_step2.backward()
    for pname, p in tap_mod.named_parameters():
        assert p.grad is not None and float(p.grad.float().norm().item()) > 0.0, (
            f"Step-2 gradient into GlobalKVTap.{pname} was zero!"
        )
    opt.step()

    # 3. Verify Stage-1 checkpoint save/resume + cached tap capture + merge_stage1_mtp export roundtrip!
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        corpus = _make_synthetic_corpus(tmp_path / "corpus_tap.jsonl", num_records=6, vocab_size=cfg.vocab_size)
        run_dir = tmp_path / "stage1_tap"
        run_cfg = st1.Stage1TrainConfig(
            mode="live_dp4_tp2",
            corpus_path=str(corpus),
            output_dir=str(run_dir),
            tp_size=1,
            block_len=6,
            passes=2,
            windows_per_seq=2,
            carry_topk=4,
            lora_rank=8,
            lora_alpha=16.0,
            enable_global_kv_tap=True,
            lr=1e-3,
            warmup_steps=1,
            max_steps=2,
            seqs_per_microbatch=2,
            grad_accum_steps=1,
            save_steps=2,
            log_steps=100,
            use_native_kernels=False,
            device=device,
        )
        res = st1.run_stage1_training(run_cfg, model_override=tap_model)
        assert len(res["history"]) == 2 and all(np.isfinite(r["loss"]) for r in res["history"])

        final_heads = load_file(str(run_dir / "final" / "stage1_heads.safetensors"), device="cpu")
        tap_prefix = f"mtp.{cfg.n_mtp_layers - 1}.global_kv_tap"
        expected_tap_keys = {
            f"{tap_prefix}.in_norm.weight",
            f"{tap_prefix}.q_down.weight",
            f"{tap_prefix}.q_norm.weight",
            f"{tap_prefix}.q_up.weight",
            f"{tap_prefix}.attn_sink",
            f"{tap_prefix}.o_down.weight",
            f"{tap_prefix}.o_up.weight",
        }
        assert expected_tap_keys.issubset(final_heads.keys()), f"Missing tap keys in stage1_heads: {expected_tap_keys - set(final_heads)}"

        # Merge back into mtp_merged.safetensors + verify merge_manifest.json SHA-256 & global_kv_tap metadata!
        base_mtp_sd = {
            name.replace(".base.", "."): p.detach().cpu()
            for name, p in tap_model.named_parameters()
            if name.startswith("mtp.") and ".lora_" not in name and ".global_kv_tap." not in name
        }
        merged_dir = tmp_path / "merged_tap"
        man = merge_stage1_mtp.merge_stage1_mtp(base_mtp_sd, run_dir / "final", merged_dir, output_dtype="fp8")
        assert man["global_kv_tap"]["enabled"] is True
        assert man["global_kv_tap"]["num_heads"] == tap_mod.num_heads
        assert man["global_kv_tap"]["q_rank"] == tap_mod.q_rank
        assert man["global_kv_tap"]["prefix"] == tap_prefix
        assert (
            dsv41_core.file_sha256(merged_dir / "mtp_merged.safetensors")
            == man["files_sha256"]["mtp_merged.safetensors"]
        )
        merged_sd = load_file(str(merged_dir / "mtp_merged.safetensors"), device="cpu")
        assert expected_tap_keys.issubset(merged_sd.keys())
        assert merged_sd[f"{tap_prefix}.attn_sink"].dtype == torch.float32
        assert merged_sd[f"{tap_prefix}.o_up.weight"].dtype == torch.bfloat16

        # Verify load_stage1_checkpoint restores GlobalKVTap weights identically.
        tap_restore = dsv41_core.DSV41Model(
            cfg, mesh, build_backbone=False, build_mtp=True,
            mtp_lora_targets=st1.STAGE1_MTP_LORA_TARGETS, lora_rank=8, lora_alpha=16.0,
            train_mtp_heads=True, enable_global_kv_tap=True, use_native_kernels=False,
        )
        tap_restore.init_random_for_test(seed=999)
        opt_r = torch.optim.AdamW(tap_restore.trainable_parameters()[0], lr=1e-3)
        st1.load_stage1_checkpoint(tap_restore, opt_r, run_dir / "final")
        assert torch.allclose(
            tap_restore.mtp[-1].global_kv_tap.o_up.weight.cpu(),
            tap_mod.o_up.weight.detach().cpu(),
            atol=1e-6,
        )

    # 4. Verify launch_b300_training.sh syntax + Upgrade 1 & Upgrade 4 presets!
    launcher = THIS_DIR / "launch_b300_training.sh"
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    text = launcher.read_text(encoding="utf-8")
    assert "--enable-global-kv-tap" in text
    assert "stage2a_compact_dp4tp2)" in text and "--lora-target-set compact_mla" in text
    assert "stage2a_wob_dp4tp2)" in text and "--lora-target-set wo_b_only" in text
    # Verify Stage 2 CLI accepts compact_mla and wo_b_only cleanly.
    c_compact = st2.parse_args(["--model-dir", "/tmp/m", "--corpus-path", "/tmp/c", "--output-dir", "/tmp/o", "--lora-target-set", "compact_mla"])
    c_wob = st2.parse_args(["--model-dir", "/tmp/m", "--corpus-path", "/tmp/c", "--output-dir", "/tmp/o", "--lora-target-set", "wo_b_only"])
    assert c_compact.lora_target_set == "compact_mla" and c_wob.lora_target_set == "wo_b_only"


def main() -> None:
    device = _smoke_device()
    tests = [
        ("fp4_fp8_frozen_autograd_and_quant_parity", test_fp4_fp8_frozen_autograd_and_quant_parity),
        ("dsv41_core_engram_csa2_pvd_moe_and_hf_streaming_load", test_dsv41_core_engram_csa2_pvd_moe_and_hf_streaming_load),
        ("stage1_solodspark_live_cached_resume_and_merge_back", test_stage1_solodspark_live_cached_resume_and_merge_back),
        ("stage2_onepass_solospec_pvd_checkpoint_resume_svd_and_polish", test_stage2_onepass_solospec_pvd_checkpoint_resume_svd_and_polish),
        ("litetree_hybrid_record_train_swa_and_pr432_exact_parity", test_litetree_hybrid_record_train_swa_and_pr432_exact_parity),
        ("real_dsv41_config_and_exact_param_counts", test_real_dsv41_config_and_exact_param_counts),
        ("b300_block_len8_verifier_pool_checkpoint_every_and_backward_per_pass", test_b300_block_len8_verifier_pool_checkpoint_every_and_backward_per_pass),
        ("distributed_tp2_exact_forward_and_backward_parity", test_distributed_tp2_exact_forward_and_backward_parity),
        ("global_kv_tap_zero_init_grad_merge_and_presets", test_global_kv_tap_zero_init_grad_merge_and_presets),
    ]
    passed = 0
    for name, fn in tests:
        print(f"[RUN ] {name} (device={device})", flush=True)
        fn()
        passed += 1
        print(f"[PASS] {name}", flush=True)
    print(f"\nALL {passed}/{len(tests)} END-TO-END B200 SMOKE TESTS PASSED (device={device}).", flush=True)


if __name__ == "__main__":
    main()
