"""CPU coverage for the long-context prompt builder and both training stages."""

from __future__ import annotations

import json
import math
import signal
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_solospec_150m_prompts as prompts
import dsv41_core as core
import global_kv_tap_reference as ref
import train_stage1_solodspark as stage1
import train_stage2_onepass_solospec as stage2

PRESET = "agentic_swe_longctx"
BUCKETS = ("short_lt_2k", "mid_2k_8k", "long_8k_16k", "long_16k_32k", "long_32k_64k")
LENGTHS = (16, 2048, 8192, 16384, 32768)


def test_verified_agentic_sources_and_limits():
    specs = prompts.get_mixture_specs(PRESET)
    assert sum(s.weight for s in specs) == 1.0
    assert {s.name: s.weight for s in specs} == {
        "cascade2_swe_agentic": 0.25,
        "cascade2_terminal_agent": 0.15,
        "cascade2_swe_rl": 0.25,
        "cascade2_multi_rl": 0.15,
        "v2_code": 0.10,
        "v2_math": 0.05,
        "cascade2_sft_general": 0.05,
    }
    verified = {(s.repo_id, f) for s in prompts.MIXTURE_SPECS for f in s.files}
    for spec in specs:
        assert spec.repo_id.startswith("nvidia/Nemotron-") and spec.files
        assert all((spec.repo_id, f) in verified for f in spec.files)
    files = {s.name: set(s.files) for s in specs}
    assert files["cascade2_swe_agentic"] == {"swe/swe_agentic.jsonl", "swe/swe_agentless.jsonl"}
    assert files["cascade2_terminal_agent"] == {
        "terminal_agent/terminal_agent.jsonl",
        "conversational_agent/conversational_agent.jsonl",
    }
    assert files["cascade2_swe_rl"] == {"SWE-RL/train.jsonl"}
    assert files["cascade2_multi_rl"] == {"multi-domain-RL/train.jsonl", "IF-RL/train.jsonl", "MOPD/train.jsonl"}
    assert all(
        f.startswith(("math/", "science/", "instruction_following/", "chat/")) for f in files["cascade2_sft_general"]
    )
    defaults = prompts.parse_args([])
    assert defaults.mixture == "solospec_default" and defaults.max_prompt_len == 2048
    assert prompts.get_mixture_specs(defaults.mixture) == prompts.MIXTURE_SPECS
    assert prompts.parse_args(["--mixture", PRESET]).max_prompt_len == 65536
    for flag in ("--max-prompt-len", "--longctx-max-prompt-len"):
        assert prompts.parse_args(["--mixture", PRESET, flag, "32768"]).max_prompt_len == 32768


def test_signal_edges_and_multiplicative_boosts():
    assert prompts.LONGCTX_LENGTH_BUCKETS == BUCKETS
    for i, start in enumerate((0, 2048, 8192, 16384, 32768)):
        for length in (start, (2048, 8192, 16384, 32768, 65536)[i] - 1):
            assert prompts.classify_prompt_signals([], None, length)["length_bucket"] == BUCKETS[i]
    for length in (65536, 70000):
        assert prompts.classify_prompt_signals([], None, length)["length_bucket"] == BUCKETS[-1]
    messages = [
        {"role": "system", "content": "Review changes"},
        {"role": "user", "content": "Read the patch"},
        {"role": "assistant", "content": "<tool_call>read</tool_call>"},
        {"role": "tool", "content": [{"type": "text", "text": "--- a/x\n+++ b/x"}]},
    ]
    signals = prompts.classify_prompt_signals(messages, None, 8192)
    assert signals["num_turns"] == 3 and signals["is_multi_turn"]
    assert signals["has_tool_calls"] and signals["has_unified_diff"]
    assert prompts.compute_curriculum_weight(8192, signals) == pytest.approx(1.75 * 1.5 * 1.6 * 1.25)
    assert prompts.compute_curriculum_weight(8191, {}) == 1.0
    assert not prompts.classify_prompt_signals(messages[:-1], None, 16)["is_multi_turn"]
    for msg in (
        messages[2],
        messages[3],
        {"role": "assistant", "function_call": {"name": "f"}},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]},
    ):
        assert prompts.classify_prompt_signals([msg], None, 16)["has_tool_calls"]
    assert prompts.classify_prompt_signals([], [{"name": "run"}], 16)["has_tool_calls"]
    for content in ("diff --git a/x b/x", "@@ -1,3 +1,4 @@", "--- a/x\n+++ b/x"):
        assert prompts.classify_prompt_signals([{"role": "user", "content": content}], None, 16)["has_unified_diff"]
    plain = prompts.classify_prompt_signals([{"role": "user", "content": "--- a/x"}], [], 16)
    assert not plain["has_unified_diff"] and not plain["has_tool_calls"]


def test_selection_exact_quotas_priority_and_shortfall():
    for total in (0, 1, 3, 17, 100, 85714):
        assert sum(prompts.allocate_length_stratified_quotas(total).values()) == total
    assert prompts.allocate_length_stratified_quotas(100) == dict(zip(BUCKETS, [25, 25, 20, 18, 12]))
    records = [
        {"prompt_len": length, "id": (length, i), "signals": {"has_tool_calls": i == 0, "has_unified_diff": i == 1}}
        for length in LENGTHS
        for i in range(40)
    ]
    chosen = prompts.select_curriculum_records(records, 100, seed=4)
    assert chosen == prompts.select_curriculum_records(records, 100, seed=4)
    assert Counter(r["prompt_len"] for r in chosen) == dict(zip(LENGTHS, [25, 25, 20, 18, 12]))
    assert {(length, i) for length in LENGTHS for i in (0, 1)} <= {r["id"] for r in chosen}
    scarcity = records[:41]
    filled = prompts.select_curriculum_records(scarcity, 30, bucket_targets={BUCKETS[1]: 1.0})
    assert len({r["id"] for r in filled}) == 30 and scarcity[-1] in filled
    assert len(prompts.select_curriculum_records(scarcity, 99)) == 41
    assert prompts.select_curriculum_records(records, 0) == []


@pytest.mark.parametrize("mixture", ["solospec_default", PRESET])
def test_local_pool_manifest_and_priorities(tmp_path, mixture):
    class ByteTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(messages[0]["content"].encode())

    sources = {}
    for spec in prompts.get_mixture_specs(mixture):
        path = tmp_path / f"{spec.name}.jsonl"
        with path.open("w") as stream:
            for i in range(10):
                text = f"{spec.name} request {i}"
                if i == 0:
                    text += "\ndiff --git a/x b/x" + "x" * 8192
                stream.write(json.dumps({"messages": [{"role": "user", "content": text}]}) + "\n")
        sources[spec.name] = str(path)
    output = tmp_path / "out"
    manifest = prompts.build_prompt_pool(
        output,
        mixture=mixture,
        local_sources=sources,
        tokenizer=ByteTokenizer(),
        target_prompts=20,
        num_workers=1,
        dedup_overprovision=8,
    )
    rows = [json.loads(line) for path in output.glob("prompts_shard_*.jsonl") for line in path.read_text().splitlines()]
    assert manifest["mixture"] == mixture and len(rows) == 20
    assert Counter(r["source_pool"] for r in rows) == {
        s.name: round(20 * s.weight) for s in prompts.get_mixture_specs(mixture)
    }
    long_rows = [r for r in rows if r["prompt_len"] >= 8192]
    if mixture == PRESET:
        assert long_rows and all(r["curriculum_weight"] > 1.75 for r in long_rows)
    else:
        assert not long_rows and all("curriculum_weight" not in r for r in rows)
    assert manifest["length_bucket_counts"][BUCKETS[2]] == len(long_rows)
    assert manifest["curriculum_signals"]["has_unified_diff"] == len(long_rows)
    assert sum(manifest["length_bucket_counts"].values()) == 20


@pytest.mark.parametrize("kind", ["cosine", "linear", "sqrt"])
def test_wsd_ramp_plateau_and_final_floor(kind):
    values = [core.wsd_lr(i, 12, 4, 5, min_ratio=0.2, decay_type=kind) for i in range(12)]
    assert values[:4] == [0.25, 0.5, 0.75, 1.0]
    assert values[4:8] == [1.0] * 4
    assert values[-1] == 0.2
    for i in range(8, 11):
        t = (i - 7) / 4
        shape = {"linear": 1 - t, "cosine": math.cos(math.pi * t / 2) ** 2, "sqrt": 1 - math.sqrt(t)}[kind]
        assert values[i] == pytest.approx(0.2 + 0.8 * shape)
        assert values[i] == core.compute_lr_multiplier(
            i, 12, 4, schedule="wsd", min_lr_ratio=0.2, decay_steps=5, decay_type=kind
        )


def test_schedule_dispatch_and_short_runs():
    assert core.cosine_warmup_lr(10, 10, 2, 0.1) == 0.1
    assert core.compute_lr_multiplier(6, 10, 2, min_lr_ratio=0.1) == pytest.approx(0.55)
    for i in range(23):
        assert core.compute_lr_multiplier(i, 23, 3) == core.cosine_warmup_lr(i, 23, 3)
        assert core.compute_lr_multiplier(i, 23, 3, schedule="wsd") == core.wsd_lr(i, 23, 3, 4)
    assert [core.wsd_lr(i, 5, 2, 0) for i in range(5)] == [0.5, 1, 1, 1, 1]
    assert [core.wsd_lr(i, 5, 2, 8) for i in range(5)] == pytest.approx([0.5, 1, 1, 0.5, 0])
    assert core.wsd_lr(0, 1, 0, 1) == core.wsd_lr(0, 0, 0, 0) == 1.0
    assert core.wsd_lr(3, 4, 1, 1, min_ratio=0.25) == 0.25
    with pytest.raises(ValueError):
        core.compute_lr_multiplier(0, 10, 2, schedule="other")
    with pytest.raises(ValueError):
        core.wsd_lr(8, 10, 2, 3, decay_type="other")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def tiny_model(first_stage=True):
    cfg = core.DSV41Config.tiny_synthetic(n_mtp_layers=2 if first_stage else 0, with_engram=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(32)
        model = core.DSV41Model(
            cfg,
            core.ProcessMesh(),
            build_mtp=first_stage,
            train_mtp_heads=first_stage,
            enable_global_kv_tap=first_stage,
            lora_rank=8,
            lora_alpha=16.0,
            use_native_kernels=False,
            mtp_lora_targets=stage1.STAGE1_MTP_LORA_TARGETS if first_stage else None,
            backbone_lora_targets=None if first_stage else stage2.LORA_TARGET_PRESETS["full_mla"],
        )
        model.init_random_for_test(seed=32)
    return model


def test_grouped_adamw_rates_decay_and_tap_gradients():
    model = tiny_model()
    groups = core.build_stage1_param_groups(model, base_lr=0.001, weight_decay=0.03, tap_lr_mult=4, head_lr_mult=2)
    opt = torch.optim.AdamW(groups)
    by_param = {p: group for group in opt.param_groups for p in group["params"]}
    assert set(by_param) == set(model.trainable_parameters()[0])
    assert all(g["params"] for g in groups)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = by_param[p]
        if ".global_kv_tap." in name:
            assert (g["name"], g["lr_mult"]) == ("global_kv_tap", 4)
            assert g["weight_decay"] == (0 if p.ndim == 1 else 0.03)
        elif "markov_head" in name or "confidence_head" in name:
            assert (g["name"], g["lr_mult"]) == ("mtp_heads", 2)
        else:
            assert (g["name"], g["lr_mult"]) == ("mtp_lora", 1)
    # A unit gradient makes the first Adam update exactly the effective LR (modulo epsilon).
    before = {p: p.detach().clone() for p in by_param}
    for p in by_param:
        p.grad = torch.ones_like(p)
    opt.step()
    for p, group in by_param.items():
        rate = 0.001 * group["lr_mult"]
        torch.testing.assert_close(p, before[p] * (1 - rate * group["weight_decay"]) - rate, rtol=0, atol=2e-7)
    opt.zero_grad(set_to_none=True)
    tap = model.mtp[-1].global_kv_tap
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(2, 3, model.cfg.dim, generator=gen)
    kv = torch.randn(2, 5, model.cfg.head_dim, generator=gen)
    tap(x, torch.arange(3).expand(2, 3), kv, torch.ones(2, 5, dtype=torch.bool)).square().sum().backward()
    assert len(list(tap.parameters())) == 7
    for p in tap.parameters():
        assert p.grad is not None and p.grad.norm() > 0 and torch.isfinite(p.grad).all()


def test_ema_fp32_math_exception_restore_and_state():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
    ema = core.ModelEMA({"w": p}, 0.75, warmup_decay=False)
    warm = core.ModelEMA([("w", p)], 0.99)
    with torch.no_grad():
        p.add_(4)
    ema.update()
    warm.update()
    torch.testing.assert_close(ema.shadow["w"], torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(warm.shadow["w"], p.float() - 4 * (2 / 11))
    with pytest.raises(RuntimeError, match="export"), ema.apply_shadow():
        assert p.tolist() == [2, 3]
        raise RuntimeError("export failed")
    assert p.tolist() == [5, 6]
    warm.load_state_dict(ema.state_dict())
    warm.update()
    torch.testing.assert_close(warm.shadow["w"], torch.tensor([2.75, 3.75]))
    assert warm.num_updates == 2 and ema.num_updates == 1
    assert ema.shadow["w"].tolist() == [2, 3]
    for invalid in (0.0, 1.0, -0.01):
        with pytest.raises(ValueError):
            core.ModelEMA({"w": p}, invalid)


def test_stage1_legacy_optimizer_remaps_moments_and_seeds_missing_ema(tmp_path):
    model = tiny_model()
    params, _ = model.trainable_parameters()
    old = torch.optim.AdamW(params)
    for i, p in enumerate(params, 1):
        p.grad = torch.full_like(p, i)
    old.step()
    stage1.save_stage1_checkpoint(model, old, 9, stage1.Stage1TrainConfig(), tmp_path)
    assert not (tmp_path / "ema_state.pt").exists()
    grouped = torch.optim.AdamW(core.build_stage1_param_groups(model, base_lr=0.01, weight_decay=0.1, tap_lr_mult=5))
    with torch.no_grad():
        for p in params:
            p.zero_()
    ema = core.ModelEMA(((n, p) for n, p in model.named_parameters() if p.requires_grad), 0.99)
    assert stage1.load_stage1_checkpoint(model, grouped, tmp_path, ema=ema) == 9
    for n, p in ema.params.items():
        torch.testing.assert_close(grouped.state[p]["exp_avg"], old.state[p]["exp_avg"])
        torch.testing.assert_close(ema.shadow[n], p)
    assert ema.num_updates == 0 and all(g["lr_mult"] == 5 for g in grouped.param_groups if g["name"] == "global_kv_tap")


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "examples.jsonl"
    path.write_text(json.dumps({"prompt_ids": list(range(5, 17)), "completion_ids": list(range(17, 45))}) + "\n")
    return str(path)


@pytest.mark.parametrize("first_stage", [True, False])
def test_ema_export_and_resume_matches_uninterrupted(tmp_path, corpus, first_stage):
    config = {
        "corpus_path": corpus,
        "output_dir": str(tmp_path),
        "device": "cpu",
        "tp_size": 1,
        "block_len": 4,
        "passes": 1,
        "windows_per_seq": 1,
        "grad_accum_steps": 1,
        "lora_rank": 8,
        "lora_alpha": 16.0,
        "max_steps": 2,
        "save_steps": 1,
        "lr": 0.001,
        "warmup_steps": 0,
        "lr_schedule": "wsd",
        "min_lr_ratio": 0.25,
        "ema_decay": 0.99,
        "use_native_kernels": False,
        "use_checkpointing": False,
    }
    if first_stage:
        train = stage1.run_stage1_training
        cfg = stage1.Stage1TrainConfig(**config, enable_global_kv_tap=True, tap_lr_mult=4, head_lr_mult=2)
    else:
        train = stage2.run_stage2_training
        cfg = stage2.Stage2TrainConfig(**config)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        history = train(cfg, model_override=tiny_model(first_stage))["history"]
        resumed = replace(cfg, output_dir=str(tmp_path / "resume"), resume=str(tmp_path / "checkpoint-000001"))
        resumed_history = train(resumed, model_override=tiny_model(first_stage))["history"]
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert [r["lr"] for r in history] == [0.001, 0.00025]
    assert len(resumed_history) == 1 and resumed_history[0]["step"] == 2
    if first_stage:
        row = resumed_history[0]
        assert (row["lr_lora"], row["lr_heads"], row["lr_tap"]) == (0.00025, 0.0005, 0.001)
        assert row["tap_health_status"] == "healthy" and 0 < row["tap_mean_sink_mass"] < 1
    direct = tmp_path / "final"
    restored = tmp_path / "resume" / "final"
    state = torch.load(direct / "ema_state.pt", weights_only=True)
    assert state["num_updates"] == 2
    torch.testing.assert_close(torch.load(restored / "ema_state.pt", weights_only=True), state, rtol=0, atol=0)
    for file in ["adapter_model.safetensors"] + (["stage1_heads.safetensors"] if first_stage else []):
        raw = load_file(direct / file)
        export = load_file(direct / "ema" / file)
        assert raw.keys() == export.keys() and any(not torch.equal(raw[k], export[k]) for k in raw)
        torch.testing.assert_close(load_file(restored / file), raw, rtol=0, atol=0)
        torch.testing.assert_close(load_file(restored / "ema" / file), export, rtol=0, atol=0)
        if file == "stage1_heads.safetensors":
            key = "mtp.1.global_kv_tap.o_up.weight"
            torch.testing.assert_close(export[key], state["shadow"][key])


@pytest.mark.parametrize("module", [core, ref])
def test_sink_dead_zone_and_restoring_gradient(module):
    interior = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    loss = module.compute_tap_sink_anti_collapse_loss(interior)
    loss.backward()
    assert loss.item() == 0 and not interior.grad.any()
    logits = torch.tensor([-5.0, 5.0], requires_grad=True)
    loss = module.compute_tap_sink_anti_collapse_loss(logits)
    loss.backward()
    assert loss.item() == pytest.approx((0.15 - 1 / (1 + math.exp(5))) ** 2)
    assert logits.grad[0] < 0 < logits.grad[1]


@pytest.mark.parametrize("mode", ["core", "compressed_latent", "gqa"])
def test_sink_mass_uses_live_queries_and_softmax(mode):
    if mode == "core":
        tap = core.GlobalKVTap(core.DSV41Config.tiny_synthetic())
    else:
        tap = ref.GlobalKVTapBridge(
            ref.GlobalKVTapConfig(
                hidden_dim=64,
                num_heads=4,
                head_dim=32,
                q_rank=8,
                o_rank=8,
                rope_head_dim=8,
                kv_mode=mode,
                num_kv_heads=2 if mode == "gqa" else 1,
            )
        )
    x = torch.ones(1, 2, 64)
    pos = torch.tensor([[1, -1]])

    def forward(mask):
        valid = torch.tensor([mask], dtype=torch.bool)
        keys = torch.zeros(1, len(mask), 32)
        if mode == "core":
            tap(x, pos, keys, valid)
        elif mode == "gqa":
            keys = keys.unsqueeze(2).expand(-1, -1, 2, -1)
            tap(x, pos, keys, donor_v=keys, kv_valid=valid)
        else:
            tap(x, pos, keys, kv_valid=valid)
        return tap.last_sink_mass

    assert forward([False, False]) == 1.0
    assert forward([True, False, True]) == pytest.approx(1 / 3)
    metrics = core.compute_tap_health_telemetry(tap)
    assert metrics["tap_mean_sink_mass"] == pytest.approx(1 / 3)
    assert metrics["tap_attn_sink_sigmoid_mean"] == 0.5
    assert core.compute_tap_health_telemetry(tap, last_sink_mass=0.0)["tap_mean_sink_mass"] == 0.0
    pos.fill_(-1)
    assert forward([True]) == 1.0
    assert forward([]) == 1.0


@torch.no_grad()
def test_tap_health_status_and_thresholds():
    tap = core.GlobalKVTap(core.DSV41Config.tiny_synthetic())
    report = core.compute_tap_health_telemetry
    assert report(tap, step=9)["tap_health_status"] == "healthy"
    assert report(tap, step=10)["tap_health_status"] == "warning_o_up_stalled"
    tap.o_up.weight[0, 0] = 11
    assert report(tap)["tap_health_status"] == "warning_o_up_exploding"
    tap.o_up.weight[0, 0] = 1
    tap.attn_sink[0] = 5
    high = report(tap)
    assert high["tap_health_status"] == "warning_sink_saturation" and high["tap_saturated_high_heads"] == 1
    assert high["tap_attn_sink_sigmoid_max"] > 0.95 and high["tap_attn_sink_std"] > 0
    tap.attn_sink[0] = -5
    low = report(tap)
    assert low["tap_health_status"] == "warning_sink_starvation" and low["tap_saturated_low_heads"] == 1
    assert low["tap_attn_sink_sigmoid_min"] < 0.05 and low["tap_o_up_norm"] == 1


@pytest.mark.parametrize("cached", [False, True])
def test_stage1_regularization_scales_by_active_units(tmp_path, corpus, cached):
    model = tiny_model()
    sink = model.mtp[-1].global_kv_tap.attn_sink
    with torch.no_grad():
        sink.fill_(4)
    cfg = stage1.Stage1TrainConfig(
        enable_global_kv_tap=True,
        taps_dir=str(tmp_path / "taps"),
        windows_per_seq=2,
        passes=2,
        block_len=4,
        tap_sink_high=0.7,
        capture_save_hidden=False,
    )
    dataset = core.SoloSpecCorpusDataset(corpus, windows=2, min_remaining=2, reach=9)
    if cached:
        path = stage1.capture_stage1_taps(model, dataset, cfg)
        batch = stage1.CachedTapDataset(path).get_batch([0, 1], model.mesh.device)
        forward = stage1.stage1_cached_forward_step
    else:
        batch = core.collate_solospec_batch([dataset.sample_draw(0, draw_id=0)])
        forward = stage1.stage1_live_forward_step
    base, stats = forward(model, batch, cfg)
    base.backward()
    assert not sink.grad.any()
    model.zero_grad(set_to_none=True)
    reg, metrics = forward(model, batch, replace(cfg, lambda_tap_sink_reg=2.0), backward_per_pass=True)
    expected = 2 * stats["units"] * (torch.sigmoid(sink[0]).item() - 0.7) ** 2
    assert metrics["units"] == stats["units"] > 1
    assert reg.item() - base.item() == pytest.approx(expected, abs=1e-5)
    assert metrics["loss_sum"] - stats["loss_sum"] == pytest.approx(expected, abs=1e-5)
    assert (sink.grad > 0).all()


def test_dual_context_penalty_applied_once():
    sink = torch.nn.Parameter(torch.tensor([-4.0]))
    logits = torch.nn.Parameter(torch.zeros(1, 2, 3))
    batch = {
        "targets": torch.zeros(1, 2, dtype=torch.long),
        "valid": torch.ones(1, 2, dtype=torch.bool),
        "teacher_logits": torch.ones_like(logits),
    }
    params = [logits, sink]
    opt = torch.optim.SGD(params, lr=0.1)
    cfg = ref.DualContextDistillationConfig(lambda_tap_sink_reg=3.0, tap_sink_low=0.3)
    metrics = ref.DualContextDistillationStep(cfg).step(
        lambda batch: {"draft_logits": logits},
        batch,
        batch,
        params,
        opt,
        attn_sink=sink,
    )
    assert metrics.total_loss - metrics.short_loss == pytest.approx(3 * (0.3 - 1 / (1 + math.exp(4))) ** 2)
    assert sink.item() > -4


@pytest.mark.parametrize("trainer", [stage1, stage2])
def test_training_cli(trainer):
    args = ["--model-dir", "model", "--corpus-path", "corpus", "--output-dir", "out"]
    default = trainer.parse_args(args)
    assert (default.lr_schedule, default.min_lr_ratio, default.ema_decay) == ("cosine", 0, 0)
    assert (default.wsd_decay_steps, default.wsd_decay_type) == (0, "cosine")
    args += [
        "--lr-schedule",
        "wsd",
        "--min-lr-ratio",
        "0.2",
        "--wsd-decay-steps",
        "42",
        "--wsd-decay-type",
        "sqrt",
        "--ema-decay",
        "0.98",
    ]
    if trainer is stage1:
        assert (default.tap_lr_mult, default.head_lr_mult, default.lambda_tap_sink_reg) == (1, 1, 0)
        args += [
            "--enable-global-kv-tap",
            "--tap-lr-mult",
            "4",
            "--head-lr-mult",
            "2",
            "--lambda-tap-sink-reg",
            "0.01",
            "--tap-sink-low",
            "0.2",
            "--tap-sink-high",
            "0.8",
        ]
    cfg = trainer.parse_args(args)
    assert (cfg.lr_schedule, cfg.min_lr_ratio, cfg.ema_decay) == ("wsd", 0.2, 0.98)
    assert (cfg.wsd_decay_steps, cfg.wsd_decay_type) == (42, "sqrt")
    if trainer is stage1:
        assert (cfg.tap_lr_mult, cfg.head_lr_mult, cfg.lambda_tap_sink_reg) == (4, 2, 0.01)
        assert (cfg.tap_sink_low, cfg.tap_sink_high) == (0.2, 0.8)
