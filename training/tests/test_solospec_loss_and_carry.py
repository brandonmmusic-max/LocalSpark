"""Unit tests for solospec_loss_and_carry.py.

Verifies exact numerical parity with NVlabs/SoloSpec/train/solospec_train/loss.py,
greedy acceptance and block-boundary rules, gradient isolation from verify logits,
and soft top-k Verifier Prediction Carry embedding blending with mask id 128799.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

B200_DIR = Path(__file__).resolve().parent.parent
if str(B200_DIR) not in sys.path:
    sys.path.insert(0, str(B200_DIR))

import solospec_loss_and_carry as slc

SOLOSPEC_LOSS_PATH = Path(
    os.environ.get("SOLOSPEC_REF_LOSS", "SoloSpec/train/solospec_train/loss.py")
)


def _load_reference_loss_module():
    if not SOLOSPEC_LOSS_PATH.is_file():
        pytest.skip("SoloSpec loss reference not found; set SOLOSPEC_REF_LOSS to loss.py")
    spec = importlib.util.spec_from_file_location("ref_solospec_loss", SOLOSPEC_LOSS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_carry(verify_logits, n_committed, bonus, topk, mask_id):
    """Exact copy of SoloSpec/train/solospec_train/train.py::carry for parity checks."""
    _, block_len, _ = verify_logits.shape
    probs = torch.softmax(verify_logits.float(), dim=-1)
    top_probs, top_ids = probs.topk(topk, dim=-1)
    top_probs = top_probs * (top_ids != mask_id)
    top_probs = top_probs / top_probs.sum(-1, keepdim=True).clamp_min(1e-9)

    m = torch.arange(block_len, device=verify_logits.device)
    row = n_committed.unsqueeze(1) + m - 1
    carried = (m >= 1) & (row <= block_len - 2)
    row = row.clamp(0, block_len - 1).unsqueeze(-1).expand(-1, -1, topk)
    ids = torch.where(carried.unsqueeze(-1), top_ids.gather(1, row), mask_id)
    p = torch.where(carried.unsqueeze(-1), top_probs.gather(1, row), 0.0)
    p[..., 0] = torch.where(carried, p[..., 0], 1.0)
    ids[:, 0] = bonus.unsqueeze(1)
    p[:, 0] = 0.0
    p[:, 0, 0] = 1.0
    return ids, p


def test_exact_parity_with_solospec_loss_py_fp32_and_bf16():
    ref = _load_reference_loss_module()
    torch.manual_seed(42)

    for dtype in (torch.float32, torch.bfloat16):
        B, L, V = 4, 32, 256
        draft = torch.randn(B, L, V, dtype=dtype, requires_grad=True)
        verify = torch.randn(B, L, V, dtype=dtype)
        proposal = draft.detach().argmax(dim=-1)
        proposal[:, 0] = torch.randint(0, V, (B,))

        greedy, n_accept, bonus = slc.accept_greedy(proposal, verify)
        remaining = torch.tensor([64, 3, 1, 20], dtype=torch.long)
        _, active, _ = slc.block_boundaries(
            proposal, n_accept, bonus, remaining, eos_id=1
        )
        teacher, targets = slc.align_verifier_targets(verify, greedy)

        el_ours = slc.el_loss(draft, teacher, active)
        el_ref = ref.el_loss(draft, teacher, active)
        assert torch.allclose(el_ours, el_ref, atol=0.0, rtol=0.0)

        ce_ours = slc.ce_loss(draft, targets, active, slc.DEFAULT_CE_POSITION_DECAY)
        ce_ref = ref.ce_loss(draft, targets, active, 0.043)
        assert torch.allclose(ce_ours, ce_ref, atol=0.0, rtol=0.0)

        loss_fn = slc.SoloSpecLoss(
            el_weight=2.7, ce_weight=0.3, ce_position_decay=0.043
        )
        out = loss_fn(draft, verify, active)
        expected_total = 2.7 * el_ref + 0.3 * ce_ref
        assert torch.allclose(out.total, expected_total, atol=0.0, rtol=0.0)
        assert out.active_tokens == int(active.sum().item())
        assert out.active_blocks == int((active.sum(dim=1) > 0).sum().item())


def test_el_loss_analytic_tv_and_cumprod_formula():
    """Verify alpha_k = 1 - TV(p_k, q_k) and E[L] = sum_j prod_{k<=j} alpha_k."""
    torch.manual_seed(7)
    B, L, V = 2, 6, 16
    draft = torch.randn(B, L, V)
    verify = torch.randn(B, L, V)
    active = torch.tensor(
        [
            [False, True, True, True, False, False],
            [False, True, True, False, False, False],
        ]
    )

    q = torch.softmax(draft.float(), dim=-1)
    p = torch.softmax(verify.float(), dim=-1)
    tv = 0.5 * (p - q).abs().sum(dim=-1)
    alpha = (1.0 - tv).clamp(0.0, 1.0)

    e_l0 = alpha[0, 1] + alpha[0, 1] * alpha[0, 2] + alpha[0, 1] * alpha[0, 2] * alpha[0, 3]
    e_l1 = alpha[1, 1] + alpha[1, 1] * alpha[1, 2]
    expected = ((1.0 - e_l0 / 3.0) + (1.0 - e_l1 / 2.0)) / 2.0

    got = slc.el_loss(draft, verify, active)
    assert torch.allclose(got, expected, atol=1e-6, rtol=1e-6)


def test_gradient_isolation_and_empty_active_mask():
    torch.manual_seed(11)
    B, L, V = 3, 8, 32
    draft = torch.randn(B, L, V, requires_grad=True)
    verify = torch.randn(B, L, V, requires_grad=True)
    active = torch.zeros(B, L, dtype=torch.bool)
    active[0, 1:5] = True

    loss_fn = slc.SoloSpecLoss()
    out = loss_fn(draft, verify, active)
    out.total.backward()

    assert draft.grad is not None and torch.isfinite(draft.grad).all()
    assert draft.grad[0, 1:5].abs().sum() > 0
    assert torch.all(draft.grad[1:] == 0)
    assert verify.grad is None

    # Empty active set returns differentiable 0.0 without NaN
    draft.grad = None
    empty = torch.zeros(B, L, dtype=torch.bool)
    out_empty = loss_fn(draft, verify, empty)
    assert out_empty.total.item() == 0.0
    assert out_empty.el.item() == 0.0
    assert out_empty.ce.item() == 0.0
    assert out_empty.expected_accept_len == 0.0
    out_empty.total.backward()
    assert draft.grad is not None and torch.all(draft.grad == 0)


def test_reduced_vocab_out_k_ce_is_untempered():
    torch.manual_seed(19)
    B, L, V = 2, 6, 32
    draft = torch.randn(B, L, V)
    verify = torch.randn(B, L, V)
    active = torch.zeros(B, L, dtype=torch.bool)
    active[:, 1:4] = True

    out_t1 = slc.SoloSpecLoss(temperature=1.0, out_k=8)(draft, verify, active)
    out_t2 = slc.SoloSpecLoss(temperature=2.0, out_k=8)(draft, verify, active)
    # CE must remain identical when temperature changes because CE is untempered
    assert torch.allclose(out_t1.ce, out_t2.ce, atol=1e-6, rtol=1e-6)
    # EL changes when temperature changes
    assert not torch.allclose(out_t1.el, out_t2.el, atol=1e-4)


def test_block_boundaries_eos_and_budget():
    proposal = torch.tensor(
        [
            [10, 20, 1, 30, 40],  # EOS at pos 2
            [10, 20, 30, 40, 50],  # no EOS, limited by remaining=2
            [1, 20, 30, 40, 50],  # pending token itself is EOS
        ]
    )
    n_accept = torch.tensor([3, 4, 2])
    bonus = torch.tensor([99, 1, 88])
    remaining = torch.tensor([10, 2, 10])

    kept, active, finished = slc.block_boundaries(
        proposal, n_accept, bonus, remaining, eos_id=1
    )
    assert kept.tolist() == [2, 2, 0]
    assert finished.tolist() == [True, True, True]
    # Block 0: positions 1, 2 supervised (position 2 predicts EOS within budget)
    assert active[0].tolist() == [False, True, True, False, False]
    # Block 1: remaining=2 -> only position 1 (< remaining) is supervised
    assert active[1].tolist() == [False, True, False, False, False]
    # Block 2: pending token is EOS -> zero supervised positions
    assert active[2].tolist() == [False, False, False, False, False]


def test_carry_distributions_parity_and_dspark_noise_token_masking():
    torch.manual_seed(123)
    B, L, V = 3, 16, 129280
    # Use a compact vocab with explicit mask_id = 128799 for real DeepSeek-V4.1 vocab size
    verify_logits = torch.randn(B, L, 64)
    # Test exact parity with reference carry on small vocab first
    mask_id = 7
    verify_logits[:, :, mask_id] += 4.0  # force mask_id into top-k
    n_committed = torch.tensor([1, 5, 16], dtype=torch.long)
    bonus = torch.tensor([11, 22, 33], dtype=torch.long)

    ids, probs = slc.build_carry_distributions(
        verify_logits, n_committed, bonus, topk=8, mask_id=mask_id
    )
    ref_ids, ref_probs = _ref_carry(verify_logits, n_committed, bonus, 8, mask_id)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(probs, ref_probs)

    # Verify position 0 is one-hot bonus
    assert torch.all(ids[:, 0, 0] == bonus)
    assert torch.all(probs[:, 0, 0] == 1.0)
    assert torch.all(probs[:, 0, 1:] == 0.0)

    # Verify mask_id carries zero weight in all carried positions
    for b in range(B):
        c = int(n_committed[b].item())
        for m in range(1, L):
            if c + m - 1 <= L - 2:
                # Carried row
                mask_hits = ids[b, m] == mask_id
                assert torch.all(probs[b, m][mask_hits] == 0.0)
                assert pytest.approx(float(probs[b, m].sum().item()), abs=1e-5) == 1.0
            else:
                # Tail filled with one-hot mask_id
                assert torch.all(ids[b, m] == mask_id)
                assert probs[b, m, 0].item() == 1.0
                assert torch.all(probs[b, m, 1:] == 0.0)

    # Verify default mask_id is DeepSeek-V4.1 dspark_noise_token_id = 128799
    assert slc.DSPARK_NOISE_TOKEN_ID == 128799
    blender = slc.PredictionCarryBlender()
    assert blender.topk == 8
    assert blender.mask_id == 128799

    # Test real 129280 vocab carry + embedding blend with BF16 weights
    B2, L2, H = 2, 8, 32
    vl_full = torch.randn(B2, L2, V, dtype=torch.bfloat16)
    vl_full[:, :, slc.DSPARK_NOISE_TOKEN_ID] = 10.0  # force noise token into top-8
    nc2 = torch.tensor([2, 6], dtype=torch.long)
    bn2 = torch.tensor([42, 99], dtype=torch.long)
    ids2, probs2 = blender.next_block_inputs(vl_full, nc2, bn2)
    # Tail positions must be 128799
    assert torch.all(ids2[0, 6:] == slc.DSPARK_NOISE_TOKEN_ID)
    assert torch.all(ids2[1, 2:] == slc.DSPARK_NOISE_TOKEN_ID)
    # Carried positions strip 128799 probability
    carried_mask = ids2[0, 1:6] == slc.DSPARK_NOISE_TOKEN_ID
    assert torch.all(probs2[0, 1:6][carried_mask] == 0.0)

    embed = torch.randn(V, H, dtype=torch.bfloat16)
    blended = blender(embed, ids2, probs2, accumulate_fp32=True)
    manual = (F.embedding(ids2, embed).float() * probs2.unsqueeze(-1)).sum(dim=-2).to(torch.bfloat16)
    assert blended.dtype == torch.bfloat16
    assert blended.shape == (B2, L2, H)
    assert torch.equal(blended, manual)
