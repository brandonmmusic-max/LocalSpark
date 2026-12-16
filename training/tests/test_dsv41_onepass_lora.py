"""Unit tests for dsv41_onepass_lora.py.

Proves:
1. Exact DeepSeek-V4.1 sqrtsoftplus + noaux_tc top_k=6 routing parity against
   DeepSeek-V4.1-Flash-1214/inference/model.py::Gate.
2. 0-ULP bit-identity on V and P' rows across MLA LoRA, Engram zero-masking,
   and pvd_mixed_topk router when:
     - LoRA is toggled on vs off (with large non-zero random lora_B),
     - D rows are arbitrarily mutated (inputs and Engram hash ids),
     - draft routing policy switches across standard / verifier_pool /
       verifier_biased / shared_block_pool / truncate.
3. Exact QR-SVD rank compression from r=256 (alpha=512) to r=128 (alpha=256).
4. Triton CUDA kernel parity against PyTorch reference for E=384, top_k=6.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

B200_DIR = Path(__file__).resolve().parent.parent
if str(B200_DIR) not in sys.path:
    sys.path.insert(0, str(B200_DIR))

import dsv41_onepass_lora as dlo


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True iff two tensors match bit-for-bit (0 ULP, including -0.0 vs +0.0)."""
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype == torch.float32:
        return bool(torch.equal(a.contiguous().view(torch.uint32), b.contiguous().view(torch.uint32)))
    if a.dtype in (torch.bfloat16, torch.float16):
        return bool(torch.equal(a.contiguous().view(torch.uint16), b.contiguous().view(torch.uint16)))
    return bool(torch.equal(a, b))


def _small_cfg() -> dlo.DSV41OnePassConfig:
    return dlo.DSV41OnePassConfig(
        hidden_size=64,
        num_attention_heads=8,
        head_dim=16,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_lora_rank=16,
        o_groups=4,
        n_routed_experts=32,
        num_experts_per_tok=6,
        moe_intermediate_size=16,
        swiglu_limit=10.0,
        lora_rank=16,
        lora_alpha=32.0,
        lora_deploy_rank=8,
        hc_mult=4,
        engram_n_heads=2,
        engram_head_dim=8,
        engram_max_ngram_size=4,
    )


def test_exact_sqrtsoftplus_noaux_tc_router_parity():
    """Verify exact formula match against DeepSeek-V4.1 inference/model.py::Gate."""
    torch.manual_seed(0)
    M, D, E, K = 7, 64, 384, 6
    x = torch.randn(M, D, dtype=torch.bfloat16)
    weight = torch.randn(E, D, dtype=torch.bfloat16)
    bias = torch.randn(E, dtype=torch.float32) * 0.5
    bias_vl = torch.randn(E, dtype=torch.float32) * 0.5
    image_mask = torch.tensor([False, True, False, False, True, False, False])

    w, idx, scores = dlo.route_exact_sqrtsoftplus_noaux_tc(
        x,
        weight,
        bias,
        top_k=K,
        gate_temp=1.0,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        bias_vl=bias_vl,
        image_mask=image_mask,
    )

    # Direct reference from DeepSeek-V4.1 inference/model.py lines 813-829
    ref_scores = F.softplus(F.linear(x.float(), weight.float())).sqrt()
    ref_bias = torch.where(image_mask.unsqueeze(-1), bias_vl, bias)
    ref_idx = (ref_scores + ref_bias).topk(K, dim=-1).indices
    ref_w = ref_scores.gather(1, ref_idx)
    ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20)
    ref_w = ref_w * 1.5

    assert _bit_equal(scores, ref_scores)
    assert torch.equal(idx, ref_idx)
    assert _bit_equal(w, ref_w)
    # Weights sum to routed_scaling_factor = 1.5
    assert torch.allclose(w.sum(dim=-1), torch.full((M,), 1.5), atol=1e-6)


def test_pvd_mixed_topk_all_modes_and_verifier_pool_constraint():
    torch.manual_seed(17)
    cfg = _small_cfg()
    router = dlo.DSV41PVDMixedTopKRouter.from_config(cfg)
    with torch.no_grad():
        router.bias.normal_(0.0, 0.25)

    layout = dlo.PackedLayout(verify_rows=4, pending_rows=1, draft_rows=8)
    x = torch.randn(layout.total_rows, cfg.hidden_size)

    w_std, idx_std = router(x, layout, draft_mode="standard", draft_topk=6)
    v_pool = set(idx_std[: layout.verify_rows].reshape(-1).tolist())
    assert len(v_pool) >= 6

    # verifier_pool: every draft row expert must come strictly from V's active pool
    w_vp, idx_vp = router(x, layout, draft_mode="verifier_pool", draft_topk=6)
    assert _bit_equal(w_vp[: layout.exact_rows], w_std[: layout.exact_rows])
    assert torch.equal(idx_vp[: layout.exact_rows], idx_std[: layout.exact_rows])
    d_experts = set(idx_vp[layout.exact_rows :].reshape(-1).tolist())
    assert d_experts.issubset(v_pool)
    assert torch.allclose(w_vp[layout.exact_rows :].sum(dim=-1), torch.full((layout.draft_rows,), 1.5), atol=1e-5)

    # verifier_biased: strong positive pool_bias pushes D rows into V's pool
    w_vb, idx_vb = router(x, layout, draft_mode="verifier_biased", draft_topk=6, pool_bias=100.0)
    assert _bit_equal(w_vb[: layout.exact_rows], w_std[: layout.exact_rows])
    assert set(idx_vb[layout.exact_rows :].reshape(-1).tolist()).issubset(v_pool)

    # shared_block_pool: all D rows share the exact same 6 expert IDs
    w_sb, idx_sb = router(x, layout, draft_mode="shared_block_pool", draft_topk=6, pool_bias=1.0)
    assert _bit_equal(w_sb[: layout.exact_rows], w_std[: layout.exact_rows])
    first_d = idx_sb[layout.exact_rows]
    for r in range(layout.exact_rows + 1, layout.total_rows):
        assert torch.equal(idx_sb[r], first_d)

    # truncate: draft rows drop trailing slots to -1 and weight 0.0 while keeping sum == 1.5
    w_tr, idx_tr = router(x, layout, draft_mode="truncate", draft_topk=3, min_retained_mass=0.0)
    assert _bit_equal(w_tr[: layout.exact_rows], w_std[: layout.exact_rows])
    assert torch.all(idx_tr[layout.exact_rows :, 3:] == -1)
    assert torch.all(w_tr[layout.exact_rows :, 3:] == 0.0)
    assert torch.allclose(w_tr[layout.exact_rows :].sum(dim=-1), torch.full((layout.draft_rows,), 1.5), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_ulp_bit_identity_on_v_and_p_prime_rows(dtype: torch.dtype):
    """Prove V and P' outputs are 0-ULP bit-identical with LoRA toggled and D rows mutated."""
    torch.manual_seed(2026)
    cfg = _small_cfg()
    harness = dlo.DSV41OnePassLayerHarness(cfg, engram_num_embeddings=128, dtype=dtype)

    # Make LoRA B weights LARGE and non-zero so any leakage into V or P' would be immediately obvious!
    with torch.no_grad():
        for proj in (harness.mla.wq_a, harness.mla.wq_b, harness.mla.wkv, harness.mla.wo_b):
            proj.lora_B.normal_(0.0, 2.5)
        harness.router.bias.normal_(0.0, 0.3)

    layout = dlo.PackedLayout(verify_rows=4, pending_rows=2, draft_rows=10)
    exact_rows = layout.exact_rows
    x = torch.randn(layout.total_rows, cfg.hc_mult, cfg.hidden_size, dtype=dtype)
    hash_ids = torch.randint(0, 128, (layout.total_rows, cfg.engram_hash_cols))

    # Baseline: LoRA ON, verifier_pool
    out_on, aux_on = harness(
        x, hash_ids, layout, draft_mode="verifier_pool", draft_topk=6, lora_enabled=True, return_aux=True
    )
    # Toggle 1: LoRA OFF
    out_off, aux_off = harness(
        x, hash_ids, layout, draft_mode="verifier_pool", draft_topk=6, lora_enabled=False, return_aux=True
    )

    # Exact 0-ULP bit identity on V and P' rows!
    assert _bit_equal(out_on[:exact_rows], out_off[:exact_rows])
    assert _bit_equal(aux_on["weights"][:exact_rows], aux_off["weights"][:exact_rows])
    assert torch.equal(aux_on["indices"][:exact_rows], aux_off["indices"][:exact_rows])
    # Confirm LoRA genuinely changed D rows (not a no-op!)
    assert not torch.equal(out_on[exact_rows:], out_off[exact_rows:])

    # Toggle 2: Mutate D rows wildly (huge random values + garbage Engram hash IDs) AND switch draft_mode
    x_mut = x.clone()
    x_mut[exact_rows:] = torch.randn_like(x_mut[exact_rows:]) * 50.0
    hash_mut = hash_ids.clone()
    hash_mut[exact_rows:] = 999999  # Out-of-bounds if Engram ever dared touch D rows!

    for mode, dk in (
        ("standard", 6),
        ("verifier_pool", 6),
        ("verifier_biased", 6),
        ("shared_block_pool", 6),
        ("truncate", 3),
    ):
        out_mut, aux_mut = harness(
            x_mut,
            hash_mut,
            layout,
            draft_mode=mode,
            draft_topk=dk,
            lora_enabled=True,
            return_aux=True,
        )
        assert _bit_equal(out_on[:exact_rows], out_mut[:exact_rows]), f"bit mismatch in mode={mode}"
        assert _bit_equal(aux_on["weights"][:exact_rows], aux_mut["weights"][:exact_rows])
        assert torch.equal(aux_on["indices"][:exact_rows], aux_mut["indices"][:exact_rows])

    # Toggle 3: Compare against a pure [V, P'] run with draft_rows=0
    layout_exact_only = dlo.PackedLayout(verify_rows=4, pending_rows=2, draft_rows=0)
    out_exact_only = harness(
        x[:exact_rows],
        hash_ids[:exact_rows],
        layout_exact_only,
        draft_mode="standard",
        draft_topk=6,
        lora_enabled=False,
    )
    assert _bit_equal(out_on[:exact_rows], out_exact_only)

    # Toggle 4: Verify Engram passes D rows through bit-identically untouched
    engram_out = harness.engram(x, hash_mut, layout)
    assert _bit_equal(engram_out[exact_rows:], x[exact_rows:])
    assert not torch.equal(engram_out[:exact_rows], x[:exact_rows])


def test_qr_svd_rank_compression_256_to_128_and_dsv41_shapes():
    """Verify exact DeepSeek-V4.1 MLA projection shapes and QR-SVD r=256 -> r=128 compression."""
    cfg_full = dlo.DSV41OnePassConfig()
    assert cfg_full.hidden_size == 5120
    assert cfg_full.q_lora_rank == 1280
    assert cfg_full.wq_b_out_features == 64 * 512 == 32768
    assert cfg_full.head_dim == 512
    assert cfg_full.wo_b_in_features == 8 * 1024 == 8192
    assert cfg_full.n_routed_experts == 384
    assert cfg_full.num_experts_per_tok == 6
    assert cfg_full.routed_scaling_factor == 1.5
    assert cfg_full.engram_layer_ids == (1, 14)

    # Case A: True rank <= 128 embedded inside r=256, alpha=512 -> EXACT lossless compression to r=128, alpha=256
    torch.manual_seed(77)
    out_dim, in_dim = 512, 384
    true_u = torch.randn(out_dim, 64)
    true_v = torch.randn(64, in_dim)
    # Embed into rank 256 via random invertible mix
    Q_mix = torch.randn(256, 64)
    A_256 = (Q_mix @ true_v).float()  # [256, in_dim]
    B_256 = (true_u @ Q_mix.T).float()  # [out_dim, 256]

    A_128, B_128, metrics = dlo.compress_lora_svd(
        A_256, B_256, target_rank=128, src_alpha=512.0
    )
    assert A_128.shape == (128, in_dim)
    assert B_128.shape == (out_dim, 128)
    assert metrics["dst_alpha"] == 256.0
    assert metrics["scaling_src"] == 2.0
    assert metrics["scaling_dst"] == 2.0
    assert metrics["retained_energy"] > 0.999999
    assert metrics["relative_frobenius_error"] < 1e-6

    delta_orig = (512.0 / 256.0) * (B_256.double() @ A_256.double())
    delta_comp = (256.0 / 128.0) * (B_128.double() @ A_128.double())
    rel_frob = float(torch.linalg.norm(delta_comp - delta_orig) / torch.linalg.norm(delta_orig))
    assert rel_frob < 1e-6

    # Case B: Full-rank 256 matrix matches direct dense SVD Eckart-Young optimum
    A_full = torch.randn(256, 320) * 0.1
    B_full = torch.randn(400, 256) * 0.1
    A_c, B_c, m_full = dlo.compress_lora_svd(A_full, B_full, target_rank=128, src_alpha=512.0)
    dense = (512.0 / 256.0) * (B_full.double() @ A_full.double())
    U, S, Vh = torch.linalg.svd(dense, full_matrices=False)
    dense_opt = (U[:, :128] * S[:128]) @ Vh[:128, :]
    comp_dense = (256.0 / 128.0) * (B_c.double() @ A_c.double())
    assert torch.allclose(comp_dense, dense_opt, atol=1e-5, rtol=1e-5)
    assert 0.0 < m_full["retained_energy"] < 1.0

    # State dict compression round-trip for PEFT keys
    sd = {
        "base_model.model.layers.0.self_attn.wq_a.lora_A.weight": A_256,
        "base_model.model.layers.0.self_attn.wq_a.lora_B.weight": B_256,
        "base_model.model.layers.0.self_attn.wq_a.base_layer.weight": torch.randn(out_dim, in_dim),
    }
    comp_sd, sd_metrics = dlo.compress_adapter_state_dict_svd(
        sd, target_rank=128, src_alpha=512.0, return_metrics=True
    )
    assert comp_sd["base_model.model.layers.0.self_attn.wq_a.lora_A.weight"].shape == (128, in_dim)
    assert comp_sd["base_model.model.layers.0.self_attn.wq_a.lora_B.weight"].shape == (out_dim, 128)
    assert len(sd_metrics) == 1


@pytest.mark.skipif(
    not (torch.cuda.is_available() and dlo._TRITON_AVAILABLE),
    reason="requires CUDA + Triton",
)
def test_triton_cuda_dsv41_e384_topk6_router_parity():
    """Verify Triton pool + reroute kernel matches PyTorch reference for real E=384, top_k=6."""
    torch.manual_seed(99)
    device = torch.device("cuda")
    router = dlo.DSV41PVDMixedTopKRouter(
        hidden_size=128,
        n_routed_experts=384,
        top_k=6,
        routed_scaling_factor=1.5,
        dtype=torch.bfloat16,
        device=device,
    )
    with torch.no_grad():
        router.bias.normal_(0.0, 0.25)

    # Case 1: |pool| >= 6 (typical V=4 -> ~20 unique experts)
    layout = dlo.PackedLayout(verify_rows=4, pending_rows=1, draft_rows=16)
    x = torch.randn(layout.total_rows, 128, dtype=torch.bfloat16, device=device)

    for mode in ("verifier_pool", "verifier_biased"):
        w_pt, idx_pt = router(x, layout, draft_mode=mode, draft_topk=6, pool_bias=0.75, use_triton=False)
        w_tr, idx_tr = router(x, layout, draft_mode=mode, draft_topk=6, pool_bias=0.75, use_triton=True)
        assert _bit_equal(w_pt[: layout.exact_rows], w_tr[: layout.exact_rows])
        assert torch.equal(idx_pt[: layout.exact_rows], idx_tr[: layout.exact_rows])
        assert torch.equal(idx_pt, idx_tr), f"expert id mismatch in Triton mode={mode}"
        assert torch.allclose(w_pt, w_tr, atol=1e-6, rtol=1e-6)

    # Case 2: |pool| < draft_topk fallback (V=1 -> 6 experts, draft_topk=8)
    layout_small = dlo.PackedLayout(verify_rows=1, pending_rows=0, draft_rows=4)
    x_small = torch.randn(layout_small.total_rows, 128, dtype=torch.bfloat16, device=device)
    w_pt2, idx_pt2 = router(x_small, layout_small, draft_mode="verifier_pool", draft_topk=8, use_triton=False)
    w_tr2, idx_tr2 = router(x_small, layout_small, draft_mode="verifier_pool", draft_topk=8, use_triton=True)
    assert torch.equal(idx_pt2, idx_tr2)
    assert torch.allclose(w_pt2, w_tr2, atol=1e-6, rtol=1e-6)
