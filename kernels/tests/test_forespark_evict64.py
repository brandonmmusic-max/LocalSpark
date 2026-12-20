# SPDX-License-Identifier: Apache-2.0
"""CPU and offline SM120 contracts. Also runnable beside the standalone module."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import os
import subprocess
import sys
from copy import copy
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
RECIPES = HERE.parent / "hyperflare_recipes"
DEEPSEEK = RECIPES / "recipes" / "deepseek41"
MODULE = HERE if (HERE / "forespark_evict64.py").exists() else DEEPSEEK
spec = importlib.util.spec_from_file_location("forespark_evict64", MODULE / "forespark_evict64.py")
fs = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fs
spec.loader.exec_module(fs)


def reference(gains, active, total, floor=1, cap=10):
    cap = min(cap, gains.shape[1])
    gains = gains.tolist()
    rows = [i for i, on in enumerate(active.tolist()) if on]
    result = [0] * len(active)
    if len(rows) > total:
        for i in sorted(rows, key=lambda i: -gains[i][0])[:total]:
            result[i] = 1
        return result
    for _ in range(min(floor, cap)):
        for i in rows:
            if sum(result) == total:
                return result
            result[i] += 1
    while sum(result) < min(total, len(rows) * cap):
        winner = max((i for i in rows if result[i] < cap), key=lambda i: gains[i][result[i]])
        result[winner] += 1
    return result


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("total", [8, 16, 32, 64, 128])
def test_dynamic_prefixes_in_static_bucket(batch, total):
    gen = torch.Generator().manual_seed(19 + batch)
    tokens = torch.arange(batch * 10).reshape(batch, 10) + 100
    parents = ((torch.arange(10) - 1) // 2).int().expand(batch, -1)
    positions = torch.arange(batch)[:, None] * 100 + torch.tensor([0, 1, 1, 2, 2, 2, 2, 3, 3, 3])
    for active in (
        torch.ones(batch, dtype=torch.bool),
        torch.arange(batch) % 3 == 1,
        torch.zeros(batch, dtype=torch.bool),
    ):
        gains = torch.randint(0, 7, (batch, 10), generator=gen).float().sort(descending=True).values
        w = fs.allocate_ragged_tree_budgets(gains, active, m_total=total)
        assert w.dtype == torch.int32 and w.tolist() == reference(gains, active, total)
        live = min(total, int(active.sum()) * 10)
        assert w.sum() == live and (w[~active] == 0).all()
        packed = fs.pack_ragged_tree_verify_metadata(tokens, parents, positions, w, active, m_total=total)
        for field in (
            packed.positions,
            packed.token_ids,
            packed.requests,
            packed.parents,
            packed.global_parents,
        ):
            assert field.shape == (total,)
        assert packed.token_ids.dtype == packed.positions.dtype == torch.int64
        assert packed.requests.dtype == packed.parents.dtype == packed.global_parents.dtype == torch.int32
        qsl = packed.query_start_loc
        assert qsl.dtype == packed.lengths.dtype == packed.live_counts.dtype == torch.int32
        assert qsl[0] == 0 and qsl[-1] == live and qsl.shape == (batch + 1,)
        assert torch.equal(qsl.diff(), w) and torch.equal(packed.lengths, w)
        assert packed.live_counts.tolist() == [live, min(total, int(active.sum()))]
        assert packed.m_total == total and packed.utilization == live / total
        rows, cols = (torch.arange(10) < w[:, None]).nonzero(as_tuple=True)
        assert torch.equal(packed.requests[:live], rows)
        assert torch.equal(packed.token_ids[:live], tokens[rows, cols])
        assert torch.equal(packed.positions[:live], positions[rows, cols])
        assert torch.equal(packed.parents[:live], parents[rows, cols])
        expected_parent = torch.where(cols > 0, qsl[rows] + parents[rows, cols], -1)
        assert torch.equal(packed.global_parents[:live], expected_parent)
        assert (packed.requests[live:] == 0).all() and (packed.token_ids[live:] == 0).all()
        for field in (packed.positions, packed.parents, packed.global_parents):
            assert (field[live:] == -1).all()


def test_high_gain_gets_width_and_ties_are_stable():
    active = torch.tensor([True] * 7 + [False])
    gains = torch.zeros(8, 12)
    gains[3] = 0.9
    gains[7] = 1.0
    w = fs.allocate_ragged_tree_budgets(gains, active, m_total=16)
    assert w.tolist() == [1, 1, 1, 10, 1, 1, 1, 0]
    tied = torch.zeros_like(gains)
    assert fs.allocate_ragged_tree_budgets(tied, active, m_total=16).tolist() == [10, 1, 1, 1, 1, 1, 1, 0]
    roots = torch.zeros(12, 4)
    roots[10:, 0] = 2
    w = fs.allocate_ragged_tree_budgets(roots, torch.ones(12, dtype=torch.bool), m_total=8)
    assert w.tolist() == [1] * 6 + [0] * 4 + [1, 1]


@pytest.mark.parametrize("total,floor,cap", [(8, 3, 5), (16, 2, 2), (32, 1, 10), (16, 2, 4)])
def test_floor_partial_levels_and_width_limit(total, floor, cap):
    gains = torch.arange(30).reshape(6, 5).flip(1).double()
    active = torch.tensor([1, 0, 1, 1, 1, 1])
    w = fs.allocate_ragged_tree_budgets(gains, active, m_total=total, min_budget=floor, max_budget=cap)
    assert w.tolist() == reference(gains, active, total, floor, cap)


def test_manual_overflow_and_inactive_budgets():
    x = torch.arange(15).reshape(3, 5)
    packed = fs.pack_ragged_tree_verify_metadata(
        x,
        x - 1,
        x,
        torch.tensor([7, 2, 4]),
        torch.tensor([1, 0, 1]),
        m_total=8,
    )
    assert packed.query_start_loc.tolist() == [0, 5, 5, 8]
    assert packed.token_ids.tolist() == [0, 1, 2, 3, 4, 10, 11, 12]
    assert packed.global_parents.tolist() == [-1, 0, 1, 2, 3, -1, -1, -1]
    with pytest.raises(ValueError):
        fs.allocate_ragged_tree_budgets(x, torch.ones(3), m_total=7)
    with pytest.raises(ValueError):
        fs.allocate_ragged_tree_budgets(torch.ones(65, 5), torch.ones(65), m_total=128)


def test_coupon_collector_and_byte_cost():
    assert fs.expected_distinct_experts(0) == 0.0
    assert fs.expected_distinct_experts(1) == 8.0
    assert fs.expected_distinct_experts(0.5, num_experts=8) == 8.0
    for t in (0.5, 4, 8, 16, 64, 128):
        assert fs.expected_distinct_experts(t) == pytest.approx(384 * (1 - (1 - 8 / 384) ** t), abs=1e-12)
    costs = [fs.estimate_verify_round_ms(m) for m in range(129)]
    assert all(a < b for a, b in pairwise(costs))
    model = fs.SM120MoECostModel(
        num_moe_layers=2, expert_bytes_per_layer=1_000_000, hbm_bandwidth_gb_s=4, fixed_ms=1
    )
    assert fs.estimate_verify_round_ms(1, cost_model=model) == 5.0
    with pytest.raises(ValueError):
        fs.expected_distinct_experts(1, num_experts=4)


def test_staircase_follows_survival_and_charges_root_once():
    sharp = torch.tensor([0.95, 0.7, 0.2] + [0.001] * 8)
    wide = torch.full((11,), 0.85)
    narrow, rates = fs.select_evict_staircase_bucket(sharp)
    broad, wide_rates = fs.select_evict_staircase_bucket(wide)
    assert narrow in (4, 6) and broad in (8, 12)
    assert 1 - fs.expected_distinct_experts(narrow) / fs.expected_distinct_experts(broad) >= 0.25
    assert rates[narrow] > rates[broad] and wide_rates[broad] > wide_rates[narrow]
    for m in (4, 6, 8, 12):
        assert rates[m] == pytest.approx((1 + sum(sharp[: m - 1].tolist())) / fs.estimate_verify_round_ms(m))
    best, rates = fs.select_evict_staircase_bucket(torch.empty(0), candidate_buckets=(8, 1))
    assert best == 1 and rates[1] == 1 / fs.estimate_verify_round_ms(1)


def clustered_scores(tokens):
    gen = torch.Generator().manual_seed(314)
    logits = torch.randn(tokens, 384, generator=gen) - 0.65 * torch.arange(1, 385).log()
    logits[:, 24:48] += 1.0
    return torch.nn.functional.softplus(logits).sqrt(), torch.randn(384, generator=gen) * 0.03


@pytest.mark.parametrize("tokens", [8, 16])
def test_coprune_clustered_window_and_bitwise_identity(tokens):
    scores, bias = clustered_scores(tokens)
    original, original_bias = scores.clone(), bias.clone()
    baseline = (scores + bias).topk(8).indices
    raw = scores.gather(1, baseline)
    target = raw / raw.sum(1, keepdim=True) * 1.5
    ids, weights, stats = fs.coprune_draft_moe_routes(scores, selection_bias=bias)
    core = torch.unique(baseline[:, :3])
    keep = torch.isin(baseline, core)
    assert keep[:, 3:].any() and (~keep[:, 3:]).any()
    assert torch.equal(ids[:, :3], baseline[:, :3])
    assert torch.equal(ids, baseline.masked_fill(~keep, -1))
    retained = raw.masked_fill(~keep, 0)
    torch.testing.assert_close(weights, retained / retained.sum(1, keepdim=True) * 1.5)
    assert (weights[~keep] == 0).all()
    torch.testing.assert_close(weights.sum(1), torch.full((tokens,), 1.5), rtol=0, atol=3e-7)
    before, after = baseline.unique().numel(), ids[keep].unique().numel()
    assert stats == pytest.approx(
        {
            "unique_experts_baseline": before,
            "unique_experts_coprune": after,
            "hbm_expert_fetch_reduction_pct": 100 * (1 - after / before),
            "mean_active_experts_per_tok": keep.sum().item() / tokens,
        }
    )
    assert stats["hbm_expert_fetch_reduction_pct"] >= 30
    assert fs.verify_target_routing_untouched(scores, selection_bias=bias)
    assert torch.equal(scores, original) and torch.equal(bias, original_bias)
    new_ids = (scores + bias).topk(8).indices
    assert torch.equal(new_ids, baseline)
    new_raw = scores.gather(1, new_ids)
    new_weights = new_raw / new_raw.sum(1, keepdim=True) * 1.5
    assert torch.equal(target.view(torch.int32), new_weights.view(torch.int32))


def test_coprune_guard_and_unscaled_bias_selection():
    with pytest.raises(ValueError) as error:
        fs.coprune_draft_moe_routes(torch.empty(0), is_target_verifier=True)
    assert str(error.value) == (
        "CoPrune is strictly restricted to mtp.0..2 draft MoE layers and must NEVER be applied to the target verifier"
    )
    scores = torch.tensor([[0.8, 0.2, 0.1], [0.1, 0.9, 0.2]])
    ids, weights, _ = fs.coprune_draft_moe_routes(
        scores,
        top_k=2,
        k_min=1,
        selection_bias=torch.tensor([0.0, 0.0, 0.75]),
        norm_topk_prob=False,
        routed_scaling_factor=2,
    )
    assert ids.tolist() == [[2, -1], [2, -1]]
    torch.testing.assert_close(weights, torch.tensor([[0.2, 0.0], [0.4, 0.0]]))
    ids, weights, stats = fs.coprune_draft_moe_routes(scores, top_k=2, k_min=2)
    assert torch.equal(ids, scores.topk(2).indices) and stats["hbm_expert_fetch_reduction_pct"] == 0
    assert fs.verify_target_routing_untouched(scores, top_k=2, k_min=1)


@pytest.mark.parametrize("batch,total", [(1, 8), (64, 128)])
def test_offline_sm120_compilation(batch, total):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)
    shapes = {"B": batch, "K": 10, "M": total, "BLOCK": batch}
    for kernel, types, constants, warps in (
        (fs._forespark_ragged_budget_kernel, ["*fp32", "*i1", "*i32"], dict(shapes, FLOOR=1, CAP=10), 1),
        (
            fs._pack_ragged_tree_metadata_kernel,
            ["*i64", "*i32", "*i64", "*i32", "*i1", "*i64", "*i64"] + ["*i32"] * 6,
            shapes,
            4,
        ),
    ):
        signature = dict(zip(kernel.arg_names, types + ["constexpr"] * len(constants), strict=True))
        src = ASTSource(kernel, signature=signature, constexprs=constants)
        binary = triton.compile(src, target=target, options={"num_warps": warps})
        assert ".target sm_120" in binary.asm["ptx"] and binary.asm["cubin"]


def test_interpreted_kernels_match_torch():
    pytest.importorskip("triton")
    # Triton decorates its own reductions at import time, before kernel launch.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
    )


def _compare_kernels(batch, total, floor):
    import triton

    active = torch.arange(batch) % 4 != 1
    gains = torch.randint(0, 5, (batch, 10), generator=torch.Generator().manual_seed(20)).float()
    gains[:, 1:] = gains[:, 1:].sort(descending=True).values
    params = {"B": batch, "K": 10, "M": total, "BLOCK": triton.next_power_of_2(batch)}
    w = torch.empty(batch, dtype=torch.int32)
    fs._forespark_ragged_budget_kernel[(1,)](
        gains,
        active,
        w,
        FLOOR=floor,
        CAP=10,
        **params,
    )
    assert w.tolist() == reference(gains, active, total, floor)
    tokens = torch.arange(batch * 10).reshape(batch, 10)
    parents = ((tokens.int() % 10 - 1) // 2).contiguous()
    inputs = (tokens, parents, tokens + 99, w, active)
    expected = fs.pack_ragged_tree_verify_metadata(*inputs, m_total=total)
    fields = [v for v in vars(expected).values() if isinstance(v, torch.Tensor)]
    outputs = [torch.empty_like(v) for v in fields]
    fs._pack_ragged_tree_metadata_kernel[(1,)](*inputs, *outputs, **params)
    for actual, want in zip(outputs, fields):
        assert torch.equal(actual, want)


if __name__ == "__main__" and os.environ.get("TRITON_INTERPRET") == "1":
    for case in ((1, 16, 1), (5, 8, 2), (13, 8, 1), (64, 128, 1)):
        _compare_kernels(*case)


@pytest.fixture(scope="module")
def solo():
    """Run real CPU round methods without importing the external GPU runtime."""
    if MODULE == HERE:
        pytest.skip("Standalone distribution does not include SoloDSpark")

    def save_hidden(hidden, target, rows, active):
        target[rows[active]] = hidden[active]

    env = dict(
        vars(fs),
        copy=copy,
        replace=replace,
        dataclass=dataclass,
        math=math,
        save_hidden=save_hidden,
        DEFAULT_CARRY_TOPK=8,
        DSPARK_NOISE_TOKEN_ID=128799,
        Metadata=SimpleNamespace,
        SpeculativeAcceptance=SimpleNamespace,
        persistent_copy=torch.clone,
        record_numeric_tensor=[].append,
    )

    def load(path, names):
        nodes = []
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                nodes.append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                lhs = node.targets[0] if isinstance(node, ast.Assign) else node.target
                if isinstance(lhs, ast.Name) and lhs.id.startswith(
                    ("SOLODSPARK_", "DEFAULT_COST_", "DEFAULT_SM120_")
                ):
                    nodes.append(node)
        exec(compile(ast.Module(nodes, []), str(path), "exec"), env)  # noqa: S102 - repo definitions only

    load(
        RECIPES / "components" / "litetree_solodspark.py",
        {
            "DraftTreeBatch",
            "TreeVerificationResult",
            "truncate_draft_trees_batched",
            "select_cost_optimal_tree_budget",
            "build_best_first_trees_batched",
            "sample_and_match_tree_verify",
            "_run_tree_walk_accept",
            "_mul32_cpu",
            "_rotl32_cpu",
            "_mix32_cpu",
            "murmur3_hash32_cpu",
            "gumbel32_cpu",
            "map_tree_sample_indices_to_accepted_path",
        },
    )
    load(
        DEEPSEEK / "solodspark.py",
        {
            "use_tree_speculation_for_batch",
            "SoloDSparkTreeRound",
            "PreparedSoloDSparkHeliosRound",
            "_DraftExperts",
            "_coprune_draft",
            "_ragged_verify_metadata",
            "compute_ratio2_max_odd_nodes",
            "_expand_token_page_table",
            "pack_tree_verify_metadata",
        },
    )
    return SimpleNamespace(**env)


def test_opt_in_only(solo):
    choose = solo.use_tree_speculation_for_batch
    for batch in (0, 1, 2, 3, 8, 32, 64, 65):
        for method in ("solodspark", "solospec-onepass"):
            assert choose(method, batch) == (1 <= batch <= 2)
            assert choose(method, batch, use_ragged_tree_packing=True) == (1 <= batch <= 64)
            assert not choose(method, batch, has_litetree=False, use_ragged_tree_packing=True)
        assert not choose("dspark", batch, use_ragged_tree_packing=True)
    for cls in (solo.SoloDSparkTreeRound, solo.PreparedSoloDSparkHeliosRound):
        params = inspect.signature(cls).parameters
        assert params["ragged_m_total"].default == 64
        for key in ("use_ragged_tree_packing", "use_evict_staircase", "use_draft_coprune"):
            assert params[key].default is False
    with pytest.raises(ValueError, match="supports B"):
        solo.SoloDSparkTreeRound(
            batch=3, decoder=None, draft=None, context=None, litetree=None, embed_weight=None
        )
    with pytest.raises(ValueError, match="ragged_m_total"):
        solo.PreparedSoloDSparkHeliosRound(None, 8, 4, "test", use_ragged_tree_packing=True, ragged_m_total=9)


@pytest.mark.parametrize("split", [True, False])
def test_shared_backbone_not_modified(solo, split):
    scores, bias = clustered_scores(8)
    ids = (scores + bias).topk(8).indices
    weights = scores.gather(1, ids)
    weights = 1.5 * weights / weights.sum(1, keepdim=True)
    expected_ids, expected_weights, _ = fs.coprune_draft_moe_routes(scores, selection_bias=bias)
    layers = [SimpleNamespace(experts=lambda x, i, w, **kw: (i, w)) for _ in range(3)]
    config = SimpleNamespace(text={"norm_topk_prob": True, "routed_scaling_factor": 1.5})
    draft = SimpleNamespace(
        layers=layers[:2] if split else layers,
        final_ffn=layers[-1] if split else None,
        weights=SimpleNamespace(config=config, draft=SimpleNamespace(layers=layers)),
    )
    isolated = solo._coprune_draft(draft)
    for original, layer in zip(
        layers, list(isolated.layers) + ([isolated.final_ffn] if split else []), strict=True
    ):
        got, scaled = layer.experts(None, ids, weights, router_logits=scores)
        assert torch.equal(got, expected_ids)
        torch.testing.assert_close(scaled, expected_weights)
        original_ids, original_weights = original.experts(None, ids, weights, router_logits=scores)
        assert original_ids is ids and original_weights is weights
    with pytest.raises(ValueError, match="mtp"):
        solo._coprune_draft(SimpleNamespace(layers=layers * 14))


@pytest.mark.parametrize(
    "batch,total,evict", [(2, None, False), (4, 8, False), (64, 8, False), (64, 128, True)]
)
def test_round_walk_and_commit_on_cpu(solo, batch, total, evict):
    # Synthetic boundary: each request drafts and verifies its own repeated token.
    rows = torch.arange(batch)
    roots = rows + 1
    active = rows % 4 != 1
    vocab = batch + 2
    pages = rows.int()[:, None] + 100
    committed = {}

    class Decoder:
        def __call__(self, meta, **kwargs):
            assert meta.positions.numel() == (total or batch * 4)
            assert torch.equal(meta.token_page_table, pages[meta.requests])
            ids = roots[meta.requests]
            assert torch.equal(meta.token_ids[meta.positions >= 0], ids[meta.positions >= 0])
            logits = torch.nn.functional.one_hot(ids, vocab).float()
            return meta.positions[:, None], logits, None, None

        def commit(self, counts, records, meta, accepted_path):
            committed["counts"] = counts
            committed["lengths"] = meta.lengths

    def draft(meta):
        logits = torch.nn.functional.one_hot(roots, vocab).float()[:, None, :].expand(-1, 3, -1) * 10
        return logits, None, {"normed_hidden": logits}

    def score(roots, hidden, lp, ids, **kwargs):
        return lp.unsqueeze(2).expand(-1, -1, 2, -1), None

    def commit(logits, *, sample_indices, acceptance, **kwargs):
        top = logits[sample_indices].argmax(1).view(batch, 4)
        valid = torch.arange(4) < acceptance.proposed_count[:, None]
        assert torch.equal(top[valid], acceptance.token_ids[valid])
        committed["tokens"] = acceptance.token_ids

    op = solo.SoloDSparkTreeRound(
        decoder=Decoder(),
        draft=draft,
        context=None,
        litetree=SimpleNamespace(
            config=SimpleNamespace(top_k=1, depth=3),
            score=score,
        ),
        embed_weight=torch.zeros(1),
        batch=batch,
        max_tree_budget=4,
        hedge_weight=0.0,
        use_ragged_tree_packing=total is not None,
        ragged_m_total=total or 64,
        use_evict_staircase=evict,
        commit_op=commit,
    )
    for mask in (active, ~active):
        pool = SimpleNamespace(last_hidden=torch.full((batch + 1, 1), -1))
        tree, result = op.run_step(
            slots=rows,
            generations=rows,
            pending_tokens=roots,
            starts=rows * 4,
            state_rows=roots,
            page_table=pages,
            active=mask,
            seeds=-roots,
            draft_metadata=SimpleNamespace(max_query_tokens=3),
            temperatures=torch.zeros(batch),
            pool=pool,
        )
        expected = min(int(mask.sum()) * 4, total or batch * 4)
        assert result.path_len.sum() == expected
        assert torch.equal(committed["counts"], committed["lengths"])
        assert not committed["counts"][~mask].any()
        live = result.path_len > 0
        assert torch.equal(committed["tokens"][live, 0], roots[live])
        assert torch.equal(tree.lengths[live], result.path_len[live])
        assert torch.equal(pool.last_hidden[roots[live], 0], rows[live] * 4 + result.path_len[live] - 1)
        assert (pool.last_hidden[roots[~live]] == -1).all()
