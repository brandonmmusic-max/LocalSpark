"""CPU verification of donor cache contracts and held-out acceptance diagnostics."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import dsv41_core as core
import eval_localspark_al as ev
from global_kv_tap_reference import (
    GLOBAL_KV_TAP_PRESETS,
    DonorKVAdapter,
    GlobalKVTapBridge,
    GlobalKVTapConfig,
    list_global_kv_tap_presets,
)

# Hidden width, KV heads, key/value widths, rotary width/base, donor layer, parameters.
PRESETS = {
    "deepseek_v41_mla": (5120, 1, 512, 512, 64, 160000, 20, 6_821_136),
    "deepseek_v3_decoupled_mla": (7168, 1, 576, 512, 64, 10000, 32, 8_133_904),
    "mistral5_nano_95b_mqa": (3072, 1, 256, 256, 256, 1000000, 20, 3_673_360),
    "mistral5_flash_422b_mqa": (5632, 1, 256, 256, 256, 1000000, 28, 4_986_640),
    "qwen3_gqa": (8192, 8, 128, 128, 128, 1000000, 40, 5_251_344),
    "llama3_gqa": (8192, 8, 128, 128, 128, 500000, 40, 5_251_344),
    "hybrid_swa_nope_global": (4096, 4, 128, 128, 0, 10000, 24, 2_363_600),
}


@pytest.fixture(autouse=True)
def seeded_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        yield


def test_preset_lookup_and_validation():
    assert set(list_global_kv_tap_presets()) == set(GLOBAL_KV_TAP_PRESETS) == set(PRESETS)
    with pytest.raises(KeyError) as exc:
        GlobalKVTapConfig.from_preset("missing")
    assert all(name in str(exc.value) for name in PRESETS)
    with pytest.raises(ValueError, match="dividing"):
        GlobalKVTapConfig.from_preset("qwen3_gqa", num_heads=7)


@pytest.mark.parametrize("name", PRESETS)
def test_full_size_bridge(name):
    dim, heads, dk, dv, dr, theta, layer, params = PRESETS[name]
    cfg = GlobalKVTapConfig.from_preset(name, max_seq_len=128)
    assert GLOBAL_KV_TAP_PRESETS[name].max_seq_len != cfg.max_seq_len == 128
    assert (cfg.hidden_dim, cfg.num_kv_heads, cfg.head_dim, cfg.value_head_dim) == (dim, heads, dk, dv)
    assert (cfg.rope_head_dim, cfg.rope_theta, cfg.donor_kv_layer) == (dr, theta, layer)
    assert cfg.num_heads == 16 and cfg.kv_compress_ratio == 1
    assert cfg.q_rank == cfg.o_rank == (192 if dr == 0 else 256)
    shared = name == "deepseek_v41_mla"
    assert cfg.kv_mode == ("compressed_latent" if shared else "gqa")
    assert cfg.resolved_inverse_rope is shared
    assert cfg.donor_index_layer == (36 if shared else -1)
    assert cfg.original_seq_len == (65536 if shared else 4096 if dk != dv else 0)
    if cfg.original_seq_len:
        assert (cfg.rope_factor, cfg.beta_fast, cfg.beta_slow) == (16 if shared else 40, 32, 1)

    bridge = GlobalKVTapBridge(cfg)
    weights = dict(bridge.named_parameters())
    assert len(weights) == 7 and weights["attn_sink"].dtype == torch.float32
    assert sum(p.numel() for p in weights.values()) == cfg.parameter_count() == params
    bf16_bytes = sum(p.numel() * (4 if key == "attn_sink" else 2) for key, p in weights.items())
    assert cfg.memory_footprint_bytes(torch.bfloat16) == bf16_bytes
    assert cfg.memory_footprint_bytes(torch.float32) == params * 4
    if name.startswith("mistral5"):
        assert bf16_bytes < 50_000_000
    adapter = DonorKVAdapter(cfg)
    metadata = json.loads(json.dumps(bridge.export_metadata(name)))
    assert metadata == {"preset_name": name, **adapter.describe()}
    assert metadata["parameter_count"] == params and metadata["max_seq_len"] == 128
    assert metadata["bf16_bytes"] == bf16_bytes == metadata["bf16_mib"] * 2**20
    assert metadata["fp32_bytes"] == params * 4 == metadata["fp32_mib"] * 2**20
    assert metadata["tp_strategy"] == "replicated"

    if shared:
        raw = torch.randn(1, 6, dk)
    elif dk != dv:
        raw = (torch.randn(1, 6, dv), torch.randn(1, 6, dr))
    else:
        raw = (torch.randn(1, heads, 6, dk), torch.randn(1, heads, 6, dv))
    k, v = adapter.adapt(raw)
    x = torch.randn(1, 2, dim)
    positions = torch.tensor([[3, 4]])
    indices = torch.tensor([[0, 1, 2, 3, 4, 5, -1]])

    def forward(limit=3):
        return bridge(
            x, positions, k, donor_v=v, sparse_indices=indices, committed_lengths=torch.tensor([limit])
        )

    optimizer = torch.optim.SGD(bridge.parameters(), lr=0.1)
    target = torch.randn_like(x)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        delta = forward()
        if step == 0:
            assert torch.equal((x + delta).view(torch.int32), x.view(torch.int32))
        torch.nn.functional.mse_loss(x + delta, target).backward()
        for key, p in weights.items():
            assert p.grad is not None
            norm = p.grad.norm().item()
            assert math.isfinite(norm) and (norm > 0) == (step == 1 or key == "o_up.weight"), key
        optimizer.step()

    with torch.no_grad():
        active = forward()
        assert torch.count_nonzero(active) > 0
        # Change the backing cache, not the adapter's read-only views.
        for tensor in (raw,) if shared else raw:
            axis = 1 if tensor.ndim == 3 else 2
            tensor.narrow(axis, 3, 3).normal_(mean=50)
        k, v = adapter.adapt(raw)
        assert torch.equal(forward(), active)
        assert not torch.equal(forward(limit=4), active)
        masked = forward(limit=0)
        assert torch.isfinite(masked).all() and torch.count_nonzero(masked) == 0


@pytest.mark.parametrize("layout", ["compressed_latent", "decoupled_mla", "bnhd", "bhnd"])
def test_adapter_views_and_auto(layout):
    if layout == "compressed_latent":
        cfg = GLOBAL_KV_TAP_PRESETS["deepseek_v41_mla"]
        raw = expected_k = torch.randn(2, 5, 512, requires_grad=True)
        expected_v = None
    elif layout == "decoupled_mla":
        cfg = GLOBAL_KV_TAP_PRESETS["deepseek_v3_decoupled_mla"]
        c = torch.randn(2, 5, 512, requires_grad=True)
        rope = torch.randn(2, 5, 64, requires_grad=True)
        raw = (c, rope)
        expected_k, expected_v = torch.cat(raw, dim=-1).unsqueeze(2), c.unsqueeze(2)
    else:
        cfg = GLOBAL_KV_TAP_PRESETS["qwen3_gqa"]
        shape = (2, 5, 8, 128) if layout == "bnhd" else (2, 8, 5, 128)
        raw = (torch.randn(shape, requires_grad=True), torch.randn(shape, requires_grad=True))
        expected_k, expected_v = raw if layout == "bnhd" else (raw[0].transpose(1, 2), raw[1].transpose(1, 2))
    for mode in (layout, "auto"):
        k, v = DonorKVAdapter(cfg).adapt(raw, layout=mode)
        assert not k.requires_grad and torch.equal(k, expected_k)
        if layout != "decoupled_mla":
            assert k.data_ptr() == expected_k.data_ptr()
        if expected_v is None:
            assert v is None
        else:
            assert not v.requires_grad and torch.equal(v, expected_v)
            assert v.data_ptr() == expected_v.data_ptr()


@pytest.mark.parametrize(
    "name,layout,shapes,match",
    [
        ("deepseek_v41_mla", "auto", [(2, 5, 511)], "512"),
        ("deepseek_v41_mla", "auto", [(2, 5, 512), (2, 5, 512)], "single tensor"),
        ("deepseek_v3_decoupled_mla", "auto", [(2, 5, 512), (2, 5, 63)], "64"),
        ("deepseek_v3_decoupled_mla", "decoupled_mla", [(2, 5, 512), (2, 6, 64)], "decoupled_mla"),
        ("mistral5_flash_422b_mqa", "auto", [(2, 5, 256)], "pair"),
        ("mistral5_nano_95b_mqa", "bhnd", [(2, 5, 1, 256), (2, 5, 1, 256)], "KV heads"),
        ("qwen3_gqa", "auto", [(2, 5, 8, 128), (2, 5, 8, 64)], "dimensions"),
        ("qwen3_gqa", "auto", [(2, 5, 4, 128), (2, 5, 4, 128)], "8 KV heads"),
        ("qwen3_gqa", "bnhd", [(2, 5, 8, 128), (1, 5, 8, 128)], "matching"),
        ("qwen3_gqa", "auto", [(2, 5, 8, 128), (2, 8, 128)], "rank-4"),
        ("qwen3_gqa", "auto", [(2, 8, 8, 128), (2, 8, 8, 128)], "Ambiguous"),
        ("llama3_gqa", "compressed_latent", [(2, 5, 8, 128), (2, 5, 8, 128)], "layout"),
    ],
)
def test_invalid_donors(name, layout, shapes, match):
    tensors = tuple(torch.empty(shape) for shape in shapes)
    with pytest.raises(ValueError, match=match):
        DonorKVAdapter(GLOBAL_KV_TAP_PRESETS[name]).adapt(tensors[0] if len(tensors) == 1 else tensors, layout=layout)


def test_live_episode_counts_exclude_pending_root_and_future_drafts():
    mesh = core.ProcessMesh.setup(tp_size=1, device_override="cpu")
    cfg = core.DSV41Config.tiny_synthetic(
        n_layers=2, n_mtp_layers=2, vocab_size=128, dim=64,
        with_engram=False, weight_dtype="fp32", expert_dtype="fp32",
    )
    cfg.eos_token_id = -1
    model = core.DSV41Model(cfg, mesh, build_backbone=True, build_mtp=True, use_native_kernels=False)
    model.init_random_for_test(seed=42)
    runner = ev.IncrementalDSV41Runner(model.eval())
    state = runner.prefill([0, 3, 4, 5, 6, 7])
    settings = {"max_new_tokens": 2, "temperature": 0.0, "top_p": 1.0, "seed": 123}
    tree = {
        "tree_head": None, "embed_full": None, "hedge_weight": 0.0, "hedge_top_p": 1.0,
        "carry_topk": 8, "stock_candidates": 6,
    }
    stock = ev._run_stock_dspark_episode(runner, state, draft_len=5, **settings)
    stage1 = ev._run_stage1_localspark_episode(runner, state, fixed_v=4, **settings, **tree)
    stage2 = ev._run_stage2a_onepass_episode(runner, state, **settings, **tree)
    for record in (stock, stage1, stage2):
        hist = record["accepted_len_hist"]
        assert sum(hist.values()) == record["rounds"]
        assert sum(int(length) * count for length, count in hist.items()) == record["committed_tokens"] == 2
    assert stock["total_drafted_tokens"] == 5 * stock["rounds"]
    assert stage1["total_drafted_tokens"] == 3 * stage1["rounds"]
    assert stage2["accepted_len_hist"] == {"1": 2}
    assert stage2["total_drafted_tokens"] == 7  # One cold root, then eight live verifier slots.
    cfg.eos_token_id = int(state.prefill_last_logits.argmax())
    eos = ev._run_stock_dspark_episode(runner, state, draft_len=5, **settings)
    assert eos["generated_len"] == 1 and eos["accepted_len_hist"] == {} and eos["total_drafted_tokens"] == 0


def test_geometric_survival_and_depth_limits():
    # Exact integer masses for six Bernoulli trials, including the right-censored tail.
    hist = {str(d + 1): 3 * 7**d * 10 ** (5 - d) for d in range(6)}
    hist[7] = 7**6
    expected = {d: 0.7**d for d in range(1, 7)}
    assert ev.compute_depth_survival(hist) == pytest.approx(expected)
    assert ev.compute_depth_survival(hist, 2) == pytest.approx({1: 0.7, 2: 0.49})
    assert ev.compute_depth_survival({1: 2, "2": 1, 2: 1}, 3) == {1: 0.5, 2: 0.0, 3: 0.0}
    assert ev.compute_depth_survival({}) == {}
    assert ev.compute_depth_survival({1: 0}, 3) == {}
    assert ev.compute_depth_survival({2: 2}, 0) == {}
    for invalid in ({0: 1}, {2: -1}):
        with pytest.raises(ValueError):
            ev.compute_depth_survival(invalid)


def test_token_efficiency():
    metrics = ev.compute_token_efficiency_metrics(total_rounds=8, total_committed=15, total_drafted=20)
    assert metrics["accepted_draft_tokens"] == 7
    assert metrics["mean_draft_width"] == 2.5
    assert metrics["raw_draft_acceptance_rate"] == 7 / 20
    assert metrics["token_efficiency"] == 15 / 28
    assert metrics["wasted_draft_tokens_per_round"] == 13 / 8
    assert not any(ev.compute_token_efficiency_metrics(0, 0, 0).values())
    roots = ev.compute_token_efficiency_metrics(3, 3, 0)
    assert roots["raw_draft_acceptance_rate"] == 0 and roots["token_efficiency"] == 1


def _record(source, rounds, committed, hist, drafted):
    return {
        "source_pool": source,
        "rounds": rounds,
        "committed_tokens": committed,
        "generated_len": committed,
        "accepted_len_hist": hist,
        "total_drafted_tokens": drafted,
    }


def _report(**variants):
    return {
        "mode": "stock_dspark", "temperature": 0.0, "top_p": 1.0,
        "num_prompts": 4, "max_new_tokens": 16, "variants": variants,
    }


@pytest.fixture
def candidate():
    records = [
        _record("code", 2, 4, {1: 1, 3: 1}, 4),
        _record("code", 2, 6, {"3": 2}, 4),
        _record("math", 3, 3, {"1": 3}, 9),
        _record("chat", 1, 2, {"2": 1}, 3),
    ]
    return ev._aggregate_variant_records("candidate", records, mode="stock_dspark", fixed_cost_ms=10)


def test_pooled_and_domain_diagnostics(candidate):
    assert candidate["accepted_len_hist"] == {"1": 4, "2": 1, "3": 3}
    assert candidate["survival_by_depth"] == {"1": 0.5, "2": 0.375}
    assert 1.0 + sum(candidate["survival_by_depth"].values()) == candidate["pooled_tau"] == 15 / 8
    assert candidate["total_drafted_tokens"] == 20
    assert candidate["mean_draft_width"] == 2.5
    assert candidate["raw_draft_acceptance_rate"] == 0.35
    assert candidate["token_efficiency"] == 0.5357
    assert candidate["wasted_draft_tokens_per_round"] == 1.625
    code = candidate["per_source"]["code"]
    assert code["survival_by_depth"] == {"1": 0.75, "2": 0.75}
    assert code["total_drafted_tokens"] == 8
    assert code["mean_draft_width"] == 2 and code["raw_draft_acceptance_rate"] == 0.75
    assert code["token_efficiency"] == 0.8333 and code["wasted_draft_tokens_per_round"] == 0.5
    assert candidate["per_source"]["math"]["survival_by_depth"] == {"1": 0.0, "2": 0.0}
    for domain in candidate["per_source"].values():
        assert 1 + sum(domain["survival_by_depth"].values()) == domain["tau"]
        assert domain["tau_delta_vs_pooled"] == domain["tau"] - candidate["pooled_tau"]


def test_legacy_and_partial_records(candidate):
    old = {"source_pool": "code", "rounds": 3, "committed_tokens": 4, "generated_len": 5}
    empty = {"source_pool": "empty", "rounds": 0, "committed_tokens": 0, "generated_len": 1}
    legacy = ev._aggregate_variant_records("old", [old, empty], mode="stock_dspark")
    assert legacy["pooled_tau"] == 1.3333 and legacy["total_generated_tokens"] == 6
    assert legacy["per_source"]["empty"]["tau"] is None
    assert legacy["per_source"]["code"]["tau_delta_vs_pooled"] == 0
    assert "survival_by_depth" not in legacy and "token_efficiency" not in legacy
    comparison = ev.compare_variant_reports(candidate, legacy)
    assert comparison["delta_tps"] is None and comparison["delta_s_vr_1"] is None
    assert comparison["delta_raw_acc"] is None and comparison["delta_token_efficiency"] is None
    assert set(comparison["per_source"]) == {"code"}
    text = ev.format_diagnostics_report(_report(old=legacy))
    assert "S_vr(" not in text and "delta tau vs" not in text and "code" in text
    mixed = ev._aggregate_variant_records("mixed", [_record("chat", 1, 2, {2: 1}, 2), old], mode="stock_dspark")
    assert mixed["pooled_tau"] == 1.5 and "token_efficiency" not in mixed and "survival_by_depth" not in mixed
    assert mixed["per_source"]["chat"]["token_efficiency"] == 0.6667
    zero = ev._aggregate_variant_records("zero", [empty], mode="stock_dspark", fixed_cost_ms=10)
    diff = ev.compare_variant_reports(candidate, zero)
    assert diff["delta_tau_pct"] is None and diff["delta_tps_pct"] is None


def test_variant_comparison_and_ascii_tables(candidate):
    records = [
        _record("code", 2, 2, {1: 2}, 6),
        _record("code", 2, 4, {2: 2}, 6),
        _record("math", 3, 6, {2: 3}, 9),
        _record("chat", 1, 2, {2: 1}, 3),
    ]
    base = ev._aggregate_variant_records("base", records, mode="stock_dspark", fixed_cost_ms=10)
    diff = ev.compare_variant_reports(candidate, base)
    assert diff["delta_tau"] == 0.125 and diff["delta_tps"] == 12.5
    assert diff["delta_tau_pct"] == diff["delta_tps_pct"] == 7.1429
    assert diff["delta_s_vr_1"] == -0.25 and diff["delta_raw_acc"] == 0.1
    assert diff["delta_token_efficiency"] == 0.0982
    assert diff["domain_wins_tau"] == diff["domain_losses_tau"] == diff["domain_ties_tau"] == 1
    assert {s: d["delta_tau"] for s, d in diff["per_source"].items()} == {"code": 1, "math": -1, "chat": 0}
    assert diff["per_source"]["code"]["delta_tps"] == 100
    report = _report(base=base, candidate=candidate)
    text = ev.format_diagnostics_report(report, baseline_variant="base")
    assert text.isascii() and text.startswith(ev.format_summary_table(report))
    assert "S_vr(1)" in text and "S_vr(2)" in text and "Tokens/slot" in text
    assert "0.5357" in text and "delta tau vs base" in text
    assert any("candidate" in line and "code" in line and "+1.0000" in line for line in text.splitlines())
    assert any("candidate" in line and "math" in line and "-1.0000" in line for line in text.splitlines())
