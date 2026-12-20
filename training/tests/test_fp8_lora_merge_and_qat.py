"""CPU parity, fidelity and training tests for block-scaled FP8 LoRA export."""

from __future__ import annotations

import hashlib
import json
import math
import signal
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

TRAINING = Path(__file__).resolve().parents[1]
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

import dsv41_core as core
import fp4_fp8_frozen_autograd as fp8
import merge_stage1_mtp as merge
import train_stage1_solodspark as stage1
import train_stage2_onepass_solospec as stage2


@pytest.fixture(autouse=True)
def _seed_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1220)
        yield


def _dequant(q, s, bs=32):
    return fp8.dequant_fp8_e8m0(q, s, block_size=bs, out_dtype=torch.float32)


def _rtn(w):
    return _dequant(*fp8.quantize_fp8_e8m0(w))


def _merged(w0, delta, mode):
    if mode == "rtn":
        return _rtn(w0 + delta)
    q, s, _ = fp8.quantize_fp8_e8m0_optimal_delta(w0, delta)
    return _dequant(q, s)


def _measure(w0, delta, ratio):
    reports = []
    for mode in ("rtn", "optimal_delta"):
        report = fp8.compute_fp8_merge_delta_diagnostics(w0, delta, _merged(w0, delta, mode))
        assert report["delta_to_base_norm_ratio"] == pytest.approx(ratio, rel=1e-4)
        print(f"{tuple(w0.shape)} r=256 {ratio:.2f} {mode}: {json.dumps(report, sort_keys=True)}")
        reports.append(report)
    return reports


@pytest.mark.parametrize("n", [5120, 15360])
def test_rank_256_mtp_gaussian_updates(n):
    """Measure full-size independent factors, including the regime where RTN already overshoots."""
    k = 5120
    w0 = _rtn(torch.randn(n, k) * 0.02)
    unit = torch.randn(n, 256) @ torch.randn(256, k)
    unit.mul_(w0.norm(dtype=torch.float64) / unit.norm(dtype=torch.float64))
    for ratio in (0.01, 0.03, 0.05):
        rtn, opt = _measure(w0, unit * ratio, ratio)
        assert 0.85 < opt["delta_l2_ratio"] < 1.055
        assert opt["rel_weight_err"] < 0.026
        assert opt["rel_fwd_err"] < 0.027
        assert opt["delta_cosine_sim"] >= rtn["delta_cosine_sim"] - 1e-5
        assert opt["delta_survival_rate"] >= rtn["delta_survival_rate"] - 1e-5
        if ratio == 0.01:
            assert abs(opt["delta_l2_ratio"] - 1) < 0.35 * abs(rtn["delta_l2_ratio"] - 1)
            assert opt["delta_cosine_sim"] > rtn["delta_cosine_sim"] + 0.04
            assert opt["delta_survival_rate"] > rtn["delta_survival_rate"] + 0.025
            assert opt["activation_delta_cosine_sim"] > rtn["activation_delta_cosine_sim"] + 0.035
            assert abs(opt["activation_delta_l2_ratio"] - 1) < 0.12
        elif ratio == 0.03:
            assert opt["delta_cosine_sim"] > rtn["delta_cosine_sim"]
            assert opt["delta_survival_rate"] > rtn["delta_survival_rate"]
            assert abs(opt["delta_l2_ratio"] - 1) < 0.015
        else:
            # At r > 1 and minimum MSE, reducing r must reduce cosine:
            # MSE / ||dW||^2 = 1 + r^2 - 2*r*cos. Do not force extra code changes.
            assert abs(opt["delta_l2_ratio"] - rtn["delta_l2_ratio"]) < 0.001
            assert opt["activation_delta_cosine_sim"] > 0.88


@pytest.mark.parametrize("ratio", [0.01, 0.03, 0.05])
def test_rank_256_dead_zone_with_exponent_cliffs(ratio):
    """Signed rank-256 updates below half an ULP, with one cliff crossing per block."""
    n, k = 5120, 1280
    a = torch.randn(256, k).sign() * torch.empty(256, k).uniform_(0.96, 1.04)
    b = F.one_hot(torch.arange(n) % 256, 256).float()
    delta = b @ a
    w0 = torch.randn(n, k).sign() * (1.125 / 64)
    w0[::32, ::32] = delta[::32, ::32].sign() * (1.75 / 64)
    delta.mul_(ratio * w0.norm(dtype=torch.float64) / delta.norm(dtype=torch.float64))
    _, scale = fp8.quantize_fp8_e8m0(w0 + delta)
    assert (fp8.e8m0_to_float32(scale) == 2 * (1.75 / 64) / 448).all()
    rtn, opt = _measure(w0, delta, ratio)
    assert rtn["delta_l2_ratio"] == 0
    assert 0.82 < opt["delta_l2_ratio"] < 1.02
    assert opt["delta_cosine_sim"] > rtn["delta_cosine_sim"] + 6 * ratio
    assert opt["delta_survival_rate"] > rtn["delta_survival_rate"] + 45 * ratio**2
    assert opt["activation_delta_cosine_sim"] > rtn["activation_delta_cosine_sim"] + 4 * ratio
    assert 0.76 < opt["activation_delta_l2_ratio"] < 1.08
    assert opt["rel_fwd_err"] < 0.056


def test_cliff_chooses_lower_exponent_only_where_it_saves_subnormals():
    w0 = torch.full((32, 64), 2.0**-9)
    w0[0, ::32] = 448
    delta = torch.zeros_like(w0)
    delta[0, 0] = 0.01
    q, s, stats = fp8.quantize_fp8_e8m0_optimal_delta(w0, delta, polish_steps=0)
    assert stats["exponent_shift_counts"] == {"-1": 1, "0": 1, "+1": 0}
    assert torch.equal(_dequant(q, s), w0)
    assert not _rtn(w0 + delta)[1:, :32].any()


@pytest.mark.parametrize("steps", [0, 1, 2])
def test_ragged_blocks_padding_and_zero_delta(steps):
    w0 = _rtn(torch.randn(39, 71))
    w0[:32, :32] = 0
    w0[0, 0] = -0.0
    w0[:32, 32:64] = 2.0**-80
    delta = torch.zeros_like(w0)
    q, s, stats = fp8.quantize_fp8_e8m0_optimal_delta(w0, delta, polish_steps=steps)
    assert q.shape == (39, 71) and s.shape == (2, 3)
    assert stats["exponent_shift_counts"] == {"-1": 0, "0": 6, "+1": 0}
    restored = _dequant(q, s)
    assert torch.equal(restored.view(torch.int32), w0.view(torch.int32))
    report = fp8.compute_fp8_merge_delta_diagnostics(w0, delta, restored)
    assert all(math.isfinite(v) for v in report.values())
    assert report["max_block_rel_err"] == report["max_abs_fwd_err"] == 0
    delta[32:, 64:] = torch.randn(7, 7) * 0.02
    q, s, _ = fp8.quantize_fp8_e8m0_optimal_delta(w0, delta, polish_steps=steps)
    merged = _dequant(q, s)
    assert torch.equal(merged[:32], w0[:32])
    assert torch.equal(merged[:, :64], w0[:, :64])
    q_tail, s_tail, _ = fp8.quantize_fp8_e8m0_optimal_delta(w0[32:, 64:], delta[32:, 64:], polish_steps=steps)
    assert torch.equal(merged[32:, 64:], _dequant(q_tail, s_tail))


def test_signed_zero_neighbors_match_exhaustive_prefix_minimum():
    # 448 pins the scale at 1; the remaining entries all round to signed zero.
    w0 = torch.zeros(4, 4)
    w0[0, 0] = 448
    delta = torch.linspace(0.49, 0.35, 15) * 2**-9
    delta[1::2].neg_()
    update = F.pad(delta, (1, 0)).view_as(w0)
    q, s, _ = fp8.quantize_fp8_e8m0_optimal_delta(w0, update, block_size=4)
    candidates = torch.arange(15) < torch.arange(16)[:, None]
    dq = candidates.float() * delta.sign() * 2**-9
    gap = delta.norm() - dq.norm(dim=1)
    loss = (dq - delta).square().sum(1) + gap.square() + 4 * gap.clamp_min(0).square()
    expected = dq[loss.argmin()]
    assert expected.min() < 0 < expected.max()
    assert torch.equal((_dequant(q, s, 4) - w0).flatten()[1:], expected)


def test_diagnostics_use_active_entries_and_worst_block_not_global_error():
    w0 = torch.tensor([[100.0, 0, 0, 0], [0, 0, 0, 0]])
    delta = torch.tensor([[0.0, 1e-9, 3, -4], [0, 0, 0, 0]])
    check = w0.clone()
    check[0, 2:] = torch.tensor([3.0, 4.0])
    report = fp8.compute_fp8_merge_delta_diagnostics(w0, delta, check, block_size=2)
    assert report["delta_survival_rate"] == 0.5
    assert report["delta_cosine_sim"] == pytest.approx(-7 / 25)
    assert report["delta_l2_ratio"] == 1
    assert report["max_block_rel_err"] == pytest.approx(8 / 5)
    assert report["rel_weight_err"] == pytest.approx(8 / math.sqrt(10025))
    assert report["delta_to_base_norm_ratio"] == pytest.approx(0.05)


def test_export_reload_parity_and_digests(tmp_path):
    modules = {"mtp.0.attn.wq_a": (65, 70), "mtp.0.main_proj": (48, 64)}
    base, state, layers = {}, {}, {}
    for name, (n, k) in modules.items():
        linear = fp8.FrozenQuantLinear(k, n, use_native_kernels=False)
        linear.load_float_weight(torch.randn(n, k))
        base[f"{name}.weight"] = linear.weight.detach()
        base[f"{name}.scale"] = linear.scale.detach()
        a, b = torch.randn(8, k), torch.randn(n, 8) * 0.0018
        state[f"base_model.model.{name}.lora_A.weight"] = a
        state[f"base_model.model.{name}.lora_B.weight"] = b
        layers[name] = fp8.FP8MergedLoRALinearSTE(linear, rank=8, alpha=16, adapter_name=name)
        layers[name].load_full_lora_ab(a, b)
    head = "mtp.2.confidence_head.proj.weight"
    head_weight = torch.randn(1, 64)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}))
    save_file(state, tmp_path / "adapter_model.safetensors")
    save_file({head: head_weight}, tmp_path / "stage1_heads.safetensors")
    metrics = {
        "rel_weight_err",
        "rel_fwd_err",
        "max_abs_fwd_err",
        "max_block_rel_err",
        "delta_l2_ratio",
        "delta_cosine_sim",
        "delta_survival_rate",
        "delta_to_base_norm_ratio",
        "activation_delta_l2_ratio",
        "activation_delta_cosine_sim",
    }
    summaries = {}
    for mode in ("rtn", "optimal_delta"):
        out = tmp_path / mode
        kwargs = {} if mode == "rtn" else {"merge_mode": mode}
        result = merge.merge_stage1_mtp(base, tmp_path, out, **kwargs)
        manifest = json.loads((out / "merge_manifest.json").read_text())
        assert result == manifest and manifest["merge_mode"] == mode
        artifact = out / "mtp_merged.safetensors"
        assert manifest["files_sha256"][artifact.name] == hashlib.sha256(artifact.read_bytes()).hexdigest()
        checkpoint = load_file(artifact)
        assert torch.equal(checkpoint[head], head_weight.bfloat16())
        parity = manifest["parity"]
        summary = summaries[mode] = manifest["delta_summary"]
        assert summary["num_modules"] == len(modules)
        for key in metrics:
            values = [parity[name][key] for name in modules]
            expected = max(values) if key.startswith("max_") else sum(values) / len(values)
            assert summary[key] == pytest.approx(expected)
        if mode == "optimal_delta":
            assert sum(summary["exponent_shift_counts"].values()) == 13
        else:
            assert "exponent_shift_counts" not in summary
        for name, layer in layers.items():
            layer.qat_mode = mode
            check = _dequant(checkpoint[f"{name}.weight"], checkpoint[f"{name}.scale"])
            a, b = layer.full_lora_ab()
            w0, delta = layer.base.dequantize(), 2 * (b @ a)
            assert torch.equal(check, _merged(w0, delta, mode))
            assert parity[name]["delta_l2_ratio"] == pytest.approx(float((check - w0).norm() / delta.norm()))
            if mode == "optimal_delta":
                n, k = modules[name]
                assert sum(parity[name]["exponent_shift_counts"].values()) == math.ceil(n / 32) * math.ceil(k / 32)
            x = torch.randn(11, check.shape[1])
            assert torch.equal(layer(x), F.linear(x, check))
    assert summaries["optimal_delta"]["delta_cosine_sim"] > summaries["rtn"]["delta_cosine_sim"]


def _adapter(quant_type="fp8"):
    base = fp8.FrozenQuantLinear(64, 48, quant_type=quant_type, use_native_kernels=False)
    base.load_float_weight(torch.randn(48, 64) * 0.1)
    mod = fp8.RowSelectiveLoRALinear(base, rank=8, alpha=16, adapter_name="mtp.0.main_proj")
    with torch.no_grad():
        mod.lora_B.normal_(std=0.003)
    return mod


@pytest.mark.parametrize("mode", ["rtn", "optimal_delta"])
def test_ste_exact_forward_and_analytical_gradients(mode):
    mod = fp8.FP8MergedLoRALinearSTE.from_row_selective_lora(_adapter(), qat_mode=mode)
    x = torch.randn(17, 64, requires_grad=True)
    g = torch.randn(17, 48)
    a, b = mod.full_lora_ab()
    wq = _merged(mod.base.dequantize(), mod.scaling * (b @ a), mode)
    out = mod(x)
    assert torch.equal(out, F.linear(x, wq))
    out.backward(g)
    grad = mod.scaling * (g.T @ x.detach())
    for actual, expected in ((x.grad, g @ wq), (mod.lora_A.grad, b.T @ grad), (mod.lora_B.grad, grad @ a.T)):
        assert torch.isfinite(actual).all() and actual.norm() > 0
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert mod.base.weight.grad is None and mod.base.scale.grad is None


@pytest.mark.parametrize("mode", ["rtn", "optimal_delta"])
@pytest.mark.parametrize("mask_kind", ["slice", "boolean"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_rows_bit_exact_and_backward_isolated(mode, mask_kind, dtype):
    mod = fp8.FP8MergedLoRALinearSTE.from_row_selective_lora(_adapter(), qat_mode=mode)
    x = torch.randn(2, 10, 64, dtype=dtype, requires_grad=True)
    active = torch.zeros(2, 10, dtype=torch.bool)
    active[:, 6:] = True
    if mask_kind == "boolean":
        active[1, 7] = False
    mask = active if mask_kind == "boolean" else slice(6, None)
    out = mod(x, lora_row_mask=mask, grad_row_mask=mask)
    frozen = mod.base(x)
    assert torch.equal(out[~active].view(torch.uint8), frozen[~active].view(torch.uint8))
    a, b = mod.full_lora_ab()
    wq = _merged(mod.base.dequantize(), mod.scaling * (b @ a), mode)
    assert torch.equal(out[active], F.linear(x[active].float(), wq).to(dtype))
    assert not torch.equal(out[active], frozen[active])
    out.float().sum().backward()
    assert not x.grad[~active].any() and x.grad[active].norm() > 0
    assert torch.equal(mod(x, lora_row_mask=torch.zeros_like(active)), frozen)
    assert torch.equal(mod(x, lora_row_mask=slice(5, 5)), frozen)


def test_conversion_sharing_toggles_and_non_fp8_fallback():
    original, dense = _adapter(), _adapter("fp32")
    model = nn.ModuleList([original, nn.Sequential(original), dense]).eval()
    x = torch.randn(9, 64)
    unmerged, frozen = original(x), original.base(x)
    state = model.state_dict()
    rng = torch.get_rng_state()
    assert fp8.convert_lora_modules_to_fp8_qat(model, qat_enabled=False) == 1
    assert torch.equal(torch.get_rng_state(), rng)
    mod = model[0]
    assert mod is model[1][0] and mod.base is original.base
    assert mod.lora_A is original.lora_A and mod.lora_B is original.lora_B
    assert isinstance(mod, fp8.RowSelectiveLoRALinear) and not mod.training
    assert mod.adapter_name == original.adapter_name and mod.scaling == original.scaling
    model.load_state_dict(state, strict=True)
    assert torch.equal(mod(x), unmerged)
    assert fp8.set_module_fp8_qat_enabled(model, True) == 1
    assert not torch.equal(mod(x), unmerged)
    fp8.set_module_lora_enabled(model, False)
    assert torch.equal(mod(x), frozen)
    fp8.set_module_lora_enabled(model, True)
    assert fp8.convert_lora_modules_to_fp8_qat(model, qat_mode="optimal_delta") == 0
    assert model[0] is mod and mod.qat_mode == "optimal_delta"
    fp8.set_module_fp8_qat_enabled(model, False)
    assert torch.equal(mod(x), unmerged)
    assert model[2] is dense
    assert torch.equal(fp8.FP8MergedLoRALinearSTE.from_row_selective_lora(dense)(x), dense(x))


def test_sgd_reduces_actual_exported_fp8_loss():
    base = fp8.FrozenQuantLinear(32, 32, use_native_kernels=False)
    base.load_float_weight(torch.randn(32, 32) * 0.1)
    mod = fp8.FP8MergedLoRALinearSTE(base, rank=4, alpha=4)
    x = torch.randn(64, 32)
    w0 = base.dequantize()
    target = F.linear(x, _rtn(w0 + 0.125 * (torch.randn(32, 4) @ mod.lora_A.detach())))
    opt = torch.optim.SGD([mod.lora_A, mod.lora_B], lr=2.0)
    losses = []
    for step in range(9):
        opt.zero_grad(set_to_none=True)
        y = mod(x)
        a, b = mod.full_lora_ab()
        exported = F.linear(x, _rtn(w0 + b @ a))
        assert torch.equal(y, exported)
        losses.append(F.mse_loss(exported, target).item())
        if step < 8:
            F.mse_loss(y, target).backward()
            opt.step()
    assert losses[-1] < 0.7 * losses[0]


def _check_shards(rank, *, exact):
    gen = torch.Generator().manual_seed(42)
    if exact:
        # Bounded dyadic operands keep every partial dot exactly representable in FP32.
        raw = torch.randint(-128, 129, (64, 64), generator=gen) / 128
        a = torch.randint(-4, 5, (8, 64), generator=gen) / 4
        b = torch.randint(-4, 5, (64, 8), generator=gen) / 1024
        x = torch.randint(-1, 2, (11, 64), generator=gen).float()
        g = torch.randint(-1, 2, (11, 64), generator=gen).float()
    else:
        raw = torch.randn(64, 64, generator=gen)
        a = torch.randn(8, 64, generator=gen)
        b = torch.randn(64, 8, generator=gen) * 0.002
        x = torch.randn(11, 64, generator=gen)
        g = torch.randn(11, 64, generator=gen)
    dw = 2 * (g.T @ x)
    wq = _merged(_rtn(raw), 2 * (b @ a), "optimal_delta")
    ref = F.linear(x, wq)
    dx, da, db = g @ wq, b.T @ dw, dw @ a.T
    shard = slice(rank * 32, rank * 32 + 32)
    for mode in ("column", "row"):
        col = mode == "column"
        base = fp8.FrozenQuantLinear(64, 64, parallel_mode=mode, tp_group=dist.group.WORLD, tp_size=2)
        base.load_float_weight(raw[shard] if col else raw[:, shard])
        mod = fp8.FP8MergedLoRALinearSTE(base, rank=8, alpha=16, qat_mode="optimal_delta")
        mod.load_full_lora_ab(a, b)
        x_local = (x if col else x[:, shard]).detach().requires_grad_()
        y = mod(x_local)
        y.backward(g[:, shard] if col else g)
        for actual, expected in (
            (y, ref[:, shard] if col else ref),
            (x_local.grad, dx if col else dx[:, shard]),
            (mod.lora_A.grad, da if col else da[:, shard]),
            (mod.lora_B.grad, db[shard] if col else db),
        ):
            if exact:
                assert torch.equal(actual, expected)
            else:
                # Sharding changes accumulation order, so use a normwise FP32 bound even near cancellation.
                assert (actual - expected).norm() < 4 * torch.finfo(torch.float32).eps * expected.norm()


def _tp_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        _check_shards(rank, exact=True)
        _check_shards(rank, exact=False)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU distributed backend unavailable")
def test_two_rank_sharded_qat_matches_unsharded_forward_and_gradients(tmp_path):
    torch.multiprocessing.spawn(_tp_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


@pytest.mark.parametrize("stage", [1, 2])
def test_qat_start_and_resume_on_real_tiny_model(stage, tmp_path):
    mesh = core.ProcessMesh.setup(tp_size=1, device_override="cpu")
    spec = core.DSV41Config.tiny_synthetic(with_engram=False, n_mtp_layers=2 if stage == 1 else 0)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"prompt_ids": list(range(5, 15)), "completion_ids": list(range(15, 39))}) + "\n")
    config, run = (
        (stage1.Stage1TrainConfig, stage1.run_stage1_training)
        if stage == 1
        else (stage2.Stage2TrainConfig, stage2.run_stage2_training)
    )
    cfg = config(
        corpus_path=str(corpus),
        output_dir=str(tmp_path),
        device="cpu",
        tp_size=1,
        lora_rank=8,
        lora_alpha=16,
        block_len=6,
        windows_per_seq=2,
        passes=1,
        warmup_steps=0,
        grad_accum_steps=1,
        use_native_kernels=False,
        fp8_merge_qat=True,
        fp8_merge_qat_mode="optimal_delta",
        fp8_merge_qat_start_step=2,
    )
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        for start, end in ((0, 1), (1, 3), (3, 4)):
            model = core.DSV41Model(
                spec,
                mesh,
                build_backbone=True,
                build_mtp=stage == 1,
                train_mtp_heads=stage == 1,
                mtp_lora_targets=stage1.STAGE1_MTP_LORA_TARGETS if stage == 1 else None,
                backbone_lora_targets=stage2.LORA_TARGET_PRESETS["full_mla"] if stage == 2 else None,
                lora_rank=8,
                lora_alpha=16,
                use_native_kernels=False,
            )
            model.init_random_for_test(seed=31)
            cfg.max_steps = end
            result = run(cfg, model_override=model)
            assert [row["step"] for row in result["history"]] == list(range(start + 1, end + 1))
            assert all(math.isfinite(row["loss"]) for row in result["history"])
            assert any(mod.lora_B.detach().norm() > 0 for mod in model.lora_modules())
            for mod in model.lora_modules():
                assert mod.qat_enabled == (end > cfg.fp8_merge_qat_start_step)
                assert mod.qat_mode == "optimal_delta"
            cfg.resume = result["final_dir"]
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


@pytest.mark.parametrize("parse", [stage1.parse_args, stage2.parse_args])
def test_training_cli_qat_opt_in(parse):
    args = ["--model-dir", "base", "--output-dir", "run", "--corpus-path", "corpus.jsonl"]
    defaults = parse(args)
    assert not defaults.fp8_merge_qat
    assert defaults.fp8_merge_qat_mode == "rtn" and defaults.fp8_merge_qat_start_step == 0
    cfg = parse(args + ["--fp8-merge-qat", "--fp8-merge-qat-mode", "optimal_delta", "--fp8-merge-qat-start-step", "5"])
    assert cfg.fp8_merge_qat and cfg.fp8_merge_qat_mode == "optimal_delta" and cfg.fp8_merge_qat_start_step == 5
    with pytest.raises(SystemExit):
        parse(args + ["--fp8-merge-qat-mode", "unsupported"])


def test_merge_cli_rtn_default_and_optimal_delta():
    args = ["--base-model-dir", "base", "--stage1-dir", "trained", "--output-dir", "merged"]
    assert merge.parse_args(args).merge_mode == "rtn"
    opt = merge.parse_args(args + ["--merge-mode", "optimal_delta", "--polish-steps", "2"])
    assert opt.merge_mode == "optimal_delta" and opt.polish_steps == 2
    with pytest.raises(SystemExit):
        merge.parse_args(args + ["--merge-mode", "unsupported"])
