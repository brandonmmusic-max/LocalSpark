# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for suffix proposals, serving dispatch and joint calibration."""

import ast
import importlib.util
import json
import random
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import itertools

from kernels.hyperflare_recipes.components.suffix_trie_drafter import (
    OnlineSuffixAutomaton,
    SuffixMatchResult,
    SuffixTrieConfig,
    SuffixTrieHybridDrafter,
    apply_suffix_trie_shortlist_graft,
    simulate_lossless_verification,
)
from kernels.hyperflare_recipes.recipes.deepseek41 import (
    solodspark_tap_runtime as runtime,
)
from training import calibrate_steered_localspark as cal


@pytest.fixture(scope="module", autouse=True)
def small_cpu_windows():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(812)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


CODE = "def total(items):\n    return sum(item.price * item.count for item in items if item.available)\n"
EDIT = CODE.replace("item.available", "item.in_stock")
TOOL = '{"name":"edit_file","arguments":{"path":"src/shop.py","replace":"price","value":"total"}}'


@pytest.mark.parametrize(
    "prompt,target",
    [
        (CODE, f"<<<<<<< SEARCH\n{CODE}=======\n{EDIT}>>>>>>> REPLACE\n"),
        (CODE, f"--- a/shop.py\n+++ b/shop.py\n@@ -1,2 +1,2 @@\n-{CODE}+{EDIT}"),
        (TOOL, TOOL.replace("shop.py", "cart.py")),
        (
            "Above the river the falcons wheel.",
            "Tonight a patient gardener watches silver shadows spread across quiet hills.",
        ),
    ],
    ids=["search-replace", "unified-diff", "tool-json", "novel-prose"],
)
def test_exact_target_replay(prompt, target):
    vocab = {}

    def encode(text):
        return [vocab.setdefault(word, len(vocab)) for word in re.findall(r"\w+|\s+|[^\w\s]", text)]

    history, expected = encode(prompt), encode(target)
    replay = simulate_lossless_verification(history, expected)
    assert replay.output_tokens == tuple(expected)
    assert replay.divergent_tokens == 0
    assert replay.tokens_per_step == len(expected) / replay.steps
    if prompt.startswith("Above"):
        assert replay.matches == replay.accepted_tokens == 0
        assert replay.tokens_per_step == 1.0
    else:
        assert replay.tokens_per_step >= 2.0
    print(f"{len(expected)} tokens / {replay.steps} steps; {replay.matches} matches")


@pytest.mark.parametrize("order", [1, 2, 5, 64])
def test_online_matches_against_exhaustive_history(order):
    rng = random.Random(1023)
    index = OnlineSuffixAutomaton(max_history_tokens=91, max_match_len=order)
    for _ in range(400):
        index.extend(rng.randrange(3))
        h = index.history
        for query in (h, [rng.randrange(3) for _ in range(10)]):
            result = index.longest_suffix_match(query, min_match_len=1, max_draft_len=4)
            for length in range(min(order, len(query)), 0, -1):
                ends = [e for e in range(length, len(h)) if h[e - length : e] == query[-length:]]
                if ends:
                    end = ends[-1]
                    assert result.matched
                    assert (result.match_len, result.end_pos, result.occ_count) == (length, end - 1, len(ends))
                    assert result.continuation == tuple(h[end : end + 4])
                    break
            else:
                assert result == SuffixMatchResult()


def test_long_history_compaction_and_repetitive_input():
    limit = 32768
    index = OnlineSuffixAutomaton(max_history_tokens=limit)
    start = time.perf_counter()
    index.extend_many(range(limit * 4))
    print(f"{limit * 4} indexed tokens in {time.perf_counter() - start:.3f}s")
    assert len(index.history) <= limit and len(index.states) <= 2 * limit + 1
    assert not index.longest_suffix_match([0, 1, 2]).matched
    assert index.longest_suffix_match(index.history[-10:-7]).continuation == tuple(index.history[-7:])
    index.extend_many([3] * (limit + 1))
    result = index.longest_suffix_match([3] * 1000)
    assert result.match_len == 64 and result.continuation == (3,)
    assert result.occ_count == len(index.history) - 64
    assert len(index.states) <= 2 * limit + 1


def test_request_lifetime_and_confidence():
    drafter = SuffixTrieHybridDrafter()
    for slot in (11, 7):
        drafter.ingest(slot, [4, 5, 6, slot])
    drafter.commit_tokens(7, [4, 5, 6, 8, 4, 5, 6])
    assert drafter.propose(7, [4, 5, 6]).continuation[0] == 8
    drafter.reset(7)
    assert not drafter.propose(7, [4, 5, 6]).matched
    assert drafter.propose(11, [4, 5, 6]).continuation == (11,)
    drafter.evict(11)
    assert not drafter.propose(11, [4, 5, 6]).matched
    gated = SuffixTrieHybridDrafter(SuffixTrieConfig(min_confidence=1.0))
    gated.ingest(1, [4, 5, 6, 7])
    assert not gated.propose(1, [4, 5, 6]).matched


def test_shortlist_graft_promotes_inserts_and_preserves_other_bits():
    lp = torch.tensor(
        [[[-0.4, -1.0, -3.0], [-0.5, -1.5, -4.0]], [[-0.0, -3.0, -float("inf")], [-0.8, -1.1, -2.1]]]
    )
    ids = torch.tensor([[[2, 3, 4], [5, 6, 7]], [[8, 9, 10], [11, 12, 13]]])
    saved_lp, saved_ids = lp.clone(), ids.clone()
    a, b = apply_suffix_trie_shortlist_graft(lp, ids)
    assert a is lp and b is ids
    drafter = SuffixTrieHybridDrafter()
    drafter.ingest(42, [0, 1, 2, 3, 14])
    args = {"suffix_drafter": drafter, "slot_ids": torch.tensor([42, 1]), "recent_tokens": [[0, 1, 2]] * 2}
    assert apply_suffix_trie_shortlist_graft(lp, ids, min_match_len=4, **args)[0] is lp
    scores, tokens = apply_suffix_trie_shortlist_graft(lp, ids, **args)
    assert tokens[0].tolist() == [[3, 2, 4], [14, 5, 6]]
    torch.testing.assert_close(scores[0], torch.tensor([[0.0, -0.4, -3.0], [-0.4, -0.5, -1.5]]))
    assert (scores <= 0).all() and (scores.diff(dim=-1) <= 0).all()
    assert torch.equal(scores[1].view(torch.int32), saved_lp[1].view(torch.int32))
    assert torch.equal(tokens[1], saved_ids[1])
    assert torch.equal(lp, saved_lp) and torch.equal(ids, saved_ids)


def _tap_inputs():
    tap = cal.GlobalKVTapBridge(
        cal.GlobalKVTapConfig(
            hidden_dim=12,
            num_heads=2,
            head_dim=8,
            q_rank=4,
            o_rank=4,
            rope_head_dim=4,
            max_seq_len=16,
        )
    )
    with torch.no_grad():
        tap.o_up.weight.normal_(std=0.5)
    x = torch.randn(2, 3, 12)
    pos = torch.tensor([[4, 5, -1], [6, -1, -1]])
    return tap, x, pos, torch.randn(2, 5, 8)


def test_resolve_optional_fused_and_missing_module(monkeypatch):
    tap, x, pos, keys = _tap_inputs()
    ref = tap(x, pos, keys)
    assert runtime.resolve_global_kv_tap_runner(tap).runner is tap
    optional = runtime.__package__ + ".fused_global_kv_tap"
    available = importlib.util.find_spec(optional) is not None
    chosen = runtime.resolve_global_kv_tap_runner(tap, use_fused=True)
    assert chosen.backend == ("fused_cpu" if available else "reference_fallback")
    torch.testing.assert_close(chosen(x, pos, keys), ref, atol=1e-6, rtol=1e-5)
    monkeypatch.setitem(sys.modules, optional, None)
    for weights in (tap, tap.state_dict(), tap.export_flat_state_dict()):
        resolved = runtime.resolve_global_kv_tap_runner(weights, use_fused=True, config=asdict(tap.config))
        assert resolved.backend == "reference_fallback"
        assert torch.equal(resolved(x, pos, keys), ref)
    with pytest.raises(ImportError):
        runtime.resolve_global_kv_tap_runner(tap, use_fused=True, fallback_to_reference=False)


@pytest.mark.parametrize("scale", [None, 0.0, torch.tensor(0.0), torch.zeros(2)])
def test_steering_bypass_is_bitwise_and_skips_hook(scale):
    tap, x, pos, keys = _tap_inputs()

    def forbidden(*args):
        pytest.fail("disabled steering must not call a hook")

    out = runtime.run_global_kv_tap_with_steering(
        tap,
        x,
        pos,
        keys,
        steering_scale=scale,
        steering_delta=torch.full_like(x, torch.nan),
        pre_norm_residual_hook=forbidden,
    )
    assert torch.equal(out.view(torch.int32), tap(x, pos, keys).view(torch.int32))
    assert torch.count_nonzero(out[pos < 0]) == 0


def test_scale_one_masked_hook_and_committed_boundary():
    tap, x, pos, keys = _tap_inputs()
    delta = torch.randn_like(x)
    live = (pos >= 0)[..., None]
    runner = runtime.resolve_global_kv_tap_runner(tap)
    out = runner(x, pos, keys, steering_scale=1.0, steering_delta=delta)
    assert torch.equal(out, tap(torch.where(live, x + delta, x), pos, keys))
    assert not torch.equal(out, tap(x, pos, keys))
    assert out[pos < 0].count_nonzero() == 0
    scales = torch.tensor([1.0, 0.0])
    limits = torch.tensor([2, 3])
    args = {
        "steering_scale": scales,
        "steering_delta": delta,
        "pre_norm_residual_hook": lambda t, s: t * 2,
        "committed_lengths": limits,
    }
    result = runner(x, pos, keys, **args)
    valid = torch.arange(keys.size(1)) < limits[:, None]
    expected = tap(torch.where(live & scales[:, None, None].bool(), x * 2 + delta, x), pos, keys, kv_valid=valid)
    assert torch.equal(result, expected)
    keys[~valid] = 10000
    assert torch.equal(result, runner(x, pos, keys, **args))


def test_native_steering_forwarded_once():
    _, x, pos, keys = _tap_inputs()
    delta = torch.randn_like(x)

    def native(t, positions, donor, *, steering_scale, steering_delta, pre_norm_residual_hook):
        return pre_norm_residual_hook(t, steering_scale) + steering_delta * steering_scale

    actual = runtime.run_global_kv_tap_with_steering(
        native, x, pos, keys, steering_scale=0.5, steering_delta=delta, pre_norm_residual_hook=lambda t, s: t * s
    )
    assert torch.equal(actual, x * 0.5 + delta * 0.5)


def test_round_keyword_only_defaults():
    # This serving module imports graph-only dependencies absent from CPU training installations.
    tree = ast.parse(Path(runtime.__file__).with_name("solodspark.py").read_text())
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    optional = {
        "use_fused_global_kv_tap": False,
        "global_kv_tap": None,
        "steering_scale": None,
        "enable_suffix_drafter": False,
        "suffix_drafter": None,
        "suffix_boost_logprob": 2.5,
        "suffix_min_match_len": 3,
    }
    for name, method, expected in [
        ("SoloDSparkTreeRound", "__init__", optional),
        ("PreparedSoloDSparkHeliosRound", "__init__", optional),
        (
            "SoloDSparkTreeRound",
            "run_step",
            {"recent_context_tokens": None, "steering_scale": None, "steering_delta": None},
        ),
    ]:
        args = next(n.args for n in classes[name].body if isinstance(n, ast.FunctionDef) and n.name == method)
        defaults = {arg.arg: value for arg, value in zip(args.kwonlyargs, args.kw_defaults, strict=True)}
        for key, value in expected.items():
            actual = ast.literal_eval(defaults[key])
            assert type(actual) is type(value) and actual == value


def test_joint_calibration_and_deployed_export(tmp_path):
    cfg = cal.SteeredCalibrationConfig(output_dir=str(tmp_path))
    model, train, held_out = cal.synthetic_problem(cfg)
    initial_a = model.lora.lora_A.detach().clone()
    frozen = model.lora.base.dequantize()
    head = model.lm_head.clone()
    trainer = cal.SteeredLocalSparkCalibrator(model, cfg)
    report = trainer.calibrate(train, validation=held_out)
    assert not torch.equal(model.lora.lora_A, initial_a) and model.lora.lora_B.count_nonzero() > 0
    assert torch.equal(frozen, model.lora.base.dequantize()) and torch.equal(model.lm_head, head)
    before, after = report["before"], report["after"]
    assert after["1.0"]["expected_al"] > before["1.0"]["expected_al"]
    assert after["0.0"]["expected_al"] >= before["0.0"]["expected_al"] * 0.99
    assert before["0.0"]["tap_o_up_norm"] == 0.0
    norms = report["tap_o_up_norm_by_step"]
    assert 0 < norms[0] < norms[-1] == after["1.0"]["tap_o_up_norm"]
    assert max(abs(b - a) for a, b in itertools.pairwise(norms)) < 0.1 * norms[-1]
    for stage in (before, after):
        assert stage["0.0"]["unsteered_zero_scale_max_abs_diff"] == 0.0
        for metrics in stage.values():
            survival = metrics["survival_by_depth"]
            assert metrics["post_merge_fp8_max_abs_diff"] == 0.0
            assert metrics["expected_al"] == 1.0 + sum(survival)
            assert survival == sorted(survival, reverse=True)
            assert cfg.sink_target_low < metrics["tap_attn_sink_sigmoid_mean"] < cfg.sink_target_high
    manifest = json.loads((tmp_path / "calibration_manifest.json").read_text())
    assert manifest["after"] == after
    state = load_file(tmp_path / "calibrated_adapter_and_tap.safetensors")
    saved_tap = cal.GlobalKVTapBridge(cal.GlobalKVTapConfig(**manifest["tap_config"]))
    saved_tap.load_flat_state_dict(state)
    weight = cal.fp8.dequant_fp8_e8m0(
        state["mtp.2.projection.weight"], state["mtp.2.projection.scale"], out_dtype=torch.float32
    )
    a, b = (state["mtp.2.projection.lora_" + key] for key in ("A", "B"))
    assert torch.equal(a, model.lora.lora_A) and torch.equal(b, model.lora.lora_B)
    for scale, batch in held_out.items():
        args = {k: v for k, v in batch.items() if k != "teacher_logits"}
        hidden = args["x"] @ weight.T
        steered = hidden + scale * args["steering_delta"]
        delta = saved_tap(steered, args["block_positions"], args["donor_k"])
        assert torch.equal((hidden + delta) @ head.T, model(**args, steering_scale=scale))


def test_analytical_acceptance_and_padding():
    cfg = cal.SteeredCalibrationConfig()
    model, _, _ = cal.synthetic_problem(cfg)
    trainer = cal.SteeredLocalSparkCalibrator(model, cfg)
    # Overlap of uniform and (0.75, 0.25) is 0.75. Padding terminates the whole prefix.
    logits = torch.zeros(2, 3, 2)
    target = torch.tensor([0.75, 0.25]).expand_as(logits)
    live = torch.tensor([[True, True, True], [True, False, False]])
    _, survival, _ = trainer._loss(logits, target, live)
    assert survival.tolist() == [0.75, 0.75**2 / 2, 0.75**3 / 2]


def test_cli_multi_scale_and_cached_windows(tmp_path, capsys):
    argv = ["--synthetic-smoke", "--steering-scales", "0", "0.5", "1", "--steps", "3"]
    assert cal.parse_args(argv).steering_scales == (0.0, 0.5, 1.0)
    cal.main(argv)
    result = json.loads(capsys.readouterr().out)
    assert set(result["after"]) == {"0.0", "0.5", "1.0"}
    assert result["after"]["0.5"]["post_merge_fp8_max_abs_diff"] == 0.0
    model, batches, validation = cal.synthetic_problem(cal.SteeredCalibrationConfig())
    inputs = tmp_path / "windows.pt"
    torch.save(
        {
            "base_weight": model.lora.base.dequantize(),
            "lm_head": model.lm_head,
            "tap_config": asdict(model.global_kv_tap.config),
            "tap_state": model.global_kv_tap.state_dict(),
            "rank": model.lora.rank,
            "alpha": model.lora.alpha,
            "lora_A": model.lora.lora_A.detach(),
            "lora_B": model.lora.lora_B.detach(),
            "batches": batches,
            "validation": validation,
        },
        inputs,
    )
    cal.main(["--input", str(inputs), "--steps", "3", "--no-use-fp8-ste-qat"])
    report = json.loads(capsys.readouterr().out)
    assert report["after"]["0.0"]["unsteered_zero_scale_max_abs_diff"] == 0
    assert report["after"]["1.0"]["post_merge_fp8_max_abs_diff"] > 0
