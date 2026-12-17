# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 SoloDSpark (LocalSpark) planning, GlobalKVTap, and LiteTree contracts on CPU."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file, save_file
import torch

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
from hyperflare_recipes.components import litetree_solodspark as lt
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41 import attention, bootstrap, global_kv_tap, recipe
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, PreparedLayer, _collapse_and_normalize
from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft
from hyperflare_recipes.recipes.deepseek41.global_kv_tap import (
    GLOBAL_KV_TAP_MAX_BATCH,
    GlobalKVIndexState,
    PreparedGlobalKVTap,
)
from hyperflare_recipes.recipes.deepseek41.solodspark_weights import (
    GlobalKVTapWeights,
    inspect_solodspark_checkpoint,
    validate_litetree_contract,
)
from hyperflare_recipes.recipes.deepseek41.staged import wrap_staged_forward
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
from tests.components.test_external_stream_anchoring import _has_dep_path, _main_rw, _main_rw2, _trace_storage_dag

MODEL = "deepseek-v4.1-flash"
TAP_PREFIX = "mtp.2.global_kv_tap"
TAP_DIM, TAP_HEADS, TAP_HEAD_DIM, TAP_Q_RANK, TAP_O_RANK = 64, 2, 512, 16, 16
LITETREE_CONFIG = {"K": 4, "d_embed": 64, "d_h": 64, "depth": 8, "hid": 16, "m_h": 8, "r": 16}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tap_tensors(generator: torch.Generator, *, zero_output: bool = False) -> dict[str, torch.Tensor]:
    def rand(*shape):
        return 0.05 * torch.randn(shape, generator=generator)

    return {
        f"{TAP_PREFIX}.in_norm.weight": torch.ones(TAP_DIM),
        f"{TAP_PREFIX}.q_down.weight": rand(TAP_Q_RANK, TAP_DIM),
        f"{TAP_PREFIX}.q_norm.weight": torch.ones(TAP_Q_RANK),
        f"{TAP_PREFIX}.q_up.weight": rand(TAP_HEADS * TAP_HEAD_DIM, TAP_Q_RANK),
        f"{TAP_PREFIX}.attn_sink": torch.zeros(TAP_HEADS),
        f"{TAP_PREFIX}.o_down.weight": rand(TAP_O_RANK, TAP_HEADS * TAP_HEAD_DIM),
        f"{TAP_PREFIX}.o_up.weight": torch.zeros(TAP_DIM, TAP_O_RANK) if zero_output else rand(TAP_DIM, TAP_O_RANK),
    }


def _litetree_head(generator: torch.Generator) -> dict[str, torch.Tensor]:
    cfg = lt.LiteTreeConfig.from_dict(LITETREE_CONFIG)
    return {
        name: 0.1 * torch.randn(shape, generator=generator)
        for name, shape in lt.litetree_expected_head_shapes(cfg).items()
    }


def _write_checkpoint(root: Path, *, mtp: bool = True, litetree: bool = True) -> Path:
    """Write a SoloDSpark checkpoint with digest manifests in the public LocalSpark directory layout."""
    g = torch.Generator().manual_seed(1214)
    root.mkdir(parents=True)
    files: dict[str, str] = {}
    if mtp:
        merged = root / "mtp_merged"
        merged.mkdir()
        tensors = {"mtp.2.attn.wq_a.weight": torch.randn(32, 64, generator=g).to(torch.bfloat16)}
        tensors.update(_tap_tensors(g))
        save_file(tensors, str(merged / "mtp_merged.safetensors"))
        merge_manifest = {
            "output_dtype": "bf16",
            "merged_modules": ["mtp.2.attn.wq_a"],
            "global_kv_tap": {"enabled": True},
            "block_len": 8,
            "files_sha256": {"mtp_merged.safetensors": _sha256(merged / "mtp_merged.safetensors")},
        }
        (merged / "merge_manifest.json").write_text(json.dumps(merge_manifest))
    if litetree:
        lt_dir = root / "litetree"
        lt_dir.mkdir()
        (lt_dir / "config.json").write_text(json.dumps(LITETREE_CONFIG))
        save_file(_litetree_head(g), str(lt_dir / "head.safetensors"))
        files["litetree/config.json"] = _sha256(lt_dir / "config.json")
        files["litetree/head.safetensors"] = _sha256(lt_dir / "head.safetensors")
    (root / "manifest.json").write_text(json.dumps({"files_sha256": files}))
    return root


def _write_steering_sidecar(path: Path) -> Path:
    g = torch.Generator().manual_seed(7)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(4, 6):
        direction = torch.randn(5120, generator=g)
        tensors[f"layers.{layer}.direction"] = (direction / direction.norm()).to(torch.bfloat16)
        tensors[f"layers.{layer}.alpha"] = torch.tensor(0.7)
        tensors[f"layers.{layer}.attn_row_gain"] = torch.ones(5120, dtype=torch.bfloat16)
    save_file(tensors, str(path))
    return path


def _resolve_cli(*flags: str):
    args = parse_args(["export", MODEL, *flags], recipes=recipes())
    return preparation.resolve_parameters(resolve(MODEL), args, None)


def _manifest_entries(params) -> dict[str, tuple]:
    return {key: (scope, value) for key, scope, value in params.manifest_parameters(ParameterContext(world_size=4))}


def test_cli_parses_and_validates_solodspark_alone_and_with_steering_sidecar(tmp_path):
    ckpt = _write_checkpoint(tmp_path / "ckpt")
    sidecar = _write_steering_sidecar(tmp_path / "steer.safetensors")
    digest = inspect_solodspark_checkpoint(ckpt)["checkpoint_sha256"]
    context = ParameterContext(world_size=4)

    alone = _resolve_cli("--speculative-method", "solodspark", "--solodspark-checkpoint", str(ckpt))
    assert alone.speculation.method == "solodspark" and alone.solodspark_checkpoint == str(ckpt)
    alone.validate(context)
    entries = _manifest_entries(alone)
    assert entries["deepseek41.solodspark_checkpoint_sha256"] == (ParameterScope.DRAFT_WEIGHT, digest)
    assert "deepseek41.steering_sidecar_sha256" not in entries

    combined = _resolve_cli(
        "--speculative-method", "solodspark", "--solodspark-checkpoint", str(ckpt), "--steering-sidecar", str(sidecar),
    )
    combined.validate(context)
    entries = _manifest_entries(combined)
    assert entries["deepseek41.solodspark_checkpoint_sha256"] == (ParameterScope.DRAFT_WEIGHT, digest)
    assert entries["deepseek41.steering_sidecar_sha256"] == (ParameterScope.TARGET_WEIGHT, _sha256(sidecar))
    config = bootstrap.PreparationConfig(parameters=combined)
    assert config.speculative_method == "solodspark" and config.dspark and not config.is_dfly2
    assert config.solodspark_checkpoint == str(ckpt) and config.steering_sidecar == str(sidecar)

    # LocalSpark's merged-MTP form keeps the DSpark method name.
    _resolve_cli("--speculative-method", "dspark", "--solodspark-checkpoint", str(ckpt)).validate(context)


def test_cli_rejects_incomplete_or_tampered_solodspark_requests(tmp_path):
    context = ParameterContext(world_size=4)
    ckpt = _write_checkpoint(tmp_path / "ckpt")
    with pytest.raises(UsageError, match="requires --solodspark-checkpoint"):
        _resolve_cli("--speculative-method", "solodspark").validate(context)
    with pytest.raises(UsageError, match="requires --speculative-method solodspark or dspark"):
        replace(
            _resolve_cli("--speculative-method", "dfly2", "--mtp-draft-tokens", "5", "--vocabulary-parallel-sampling"),
            solodspark_checkpoint=str(ckpt),
        ).validate(context)
    litetree_only = _write_checkpoint(tmp_path / "litetree_only", mtp=False)
    with pytest.raises(UsageError, match="requires mtp_merged.safetensors"):
        _resolve_cli("--speculative-method", "solodspark", "--solodspark-checkpoint", str(litetree_only)).validate(
            context
        )
    with pytest.raises(UsageError, match="does not exist"):
        _resolve_cli("--speculative-method", "solodspark", "--solodspark-checkpoint", str(tmp_path / "x")).validate(
            context
        )
    tampered = _write_checkpoint(tmp_path / "tampered")
    with (tampered / "litetree" / "config.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(UsageError, match="SHA-256 mismatch"):
        _resolve_cli("--speculative-method", "solodspark", "--solodspark-checkpoint", str(tampered)).validate(context)
    with pytest.raises(ValueError, match="requires --solodspark-checkpoint"):
        bootstrap.PreparationConfig(
            parameters=replace(recipe.RECIPE.parameters, speculation=replace(
                recipe.RECIPE.parameters.speculation, method="solodspark"))
        )


def _dispatched_config(monkeypatch, params):
    from ignition.preparation import rank_group

    gpus = tuple(planning.Gpu(i, "GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1)) for i in range(4))
    plan = planning.fit(recipe.RECIPE, recipe.RECIPE.checkpoints[0], gpus, parameters=params, reserve_bytes=6 << 30)
    calls = []
    monkeypatch.setattr(rank_group, "prepare_group", lambda *args, **kwargs: calls.append(args))
    recipe.prepare("checkpoint", plan, compile_forwards=True, kernel_cache=None, progress=None, core_storage=object())
    return plan, calls[0][1]


def test_planning_matches_stock_dspark_except_draft_identity(tmp_path, monkeypatch):
    ckpt = _write_checkpoint(tmp_path / "ckpt")
    speculation = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, token_capacity=128, packed_verification=True,
        draft_prefix_selection="gpu", graph_budget=64,
    )
    stock_params = replace(recipe.RECIPE.parameters, max_concurrency=16, speculation=speculation)
    solo_params = replace(
        stock_params, speculation=replace(speculation, method="solodspark"), solodspark_checkpoint=str(ckpt),
    )
    stock_plan, stock = _dispatched_config(monkeypatch, stock_params)
    solo_plan, solo = _dispatched_config(monkeypatch, solo_params)

    assert solo.speculative_method == "solodspark" and solo.solodspark_checkpoint == str(ckpt)
    assert stock.solodspark_checkpoint is None
    for name in ("max_active", "draft_tokens", "speculative_widths", "packed_speculative_shapes",
                 "speculative_shapes", "decode_tokens", "completion_token_capacity", "draft_block_size"):
        assert getattr(solo, name) == getattr(stock, name), name
    assert solo_plan.weights_bytes == stock_plan.weights_bytes
    assert solo_plan.costs == stock_plan.costs
    assert recipe.RECIPE.speculative_methods["solodspark"].ranks == recipe.RECIPE.speculative_methods["dspark"].ranks

    stock_payload = bootstrap._preparation_identity_payload({}, ["h"], world_size=4)
    solo_payload = bootstrap._preparation_identity_payload(
        {}, ["h"], world_size=4, solodspark_checkpoint_sha256=bootstrap._solodspark_checkpoint_sha256(solo),
    )
    assert "solodspark_checkpoint_sha256" not in stock_payload
    assert bootstrap._solodspark_checkpoint_sha256(stock) is None
    assert solo_payload == {**stock_payload, "solodspark_checkpoint_sha256": inspect_solodspark_checkpoint(ckpt)[
        "checkpoint_sha256"]}


def test_stock_dspark_draft_decoder_and_staging_take_no_globalkvtap_path(monkeypatch):
    captured = []
    monkeypatch.setattr(bootstrap, "PreparedDraft", lambda *args, **kwargs: captured.append(kwargs))
    metadata = SimpleNamespace(starts=torch.zeros(4))
    bootstrap._prepare_draft("w", "s", metadata, "p", draft_vocabulary_runtime=None)
    assert "global_kv_index_state" not in captured[-1] and "use_global_kv_tap" not in captured[-1]
    state = object()
    bootstrap._prepare_draft("w", "s", metadata, "p", draft_vocabulary_runtime=None, global_kv_index_state=state)
    assert captured[-1]["global_kv_index_state"] is state and captured[-1]["use_global_kv_tap"] is True
    wide = SimpleNamespace(starts=torch.zeros(GLOBAL_KV_TAP_MAX_BATCH))
    bootstrap._prepare_draft("w", "s", wide, "p", draft_vocabulary_runtime=None, global_kv_index_state=state)
    assert captured[-1]["use_global_kv_tap"] is False

    assert PreparedDecoder.global_kv_index_layer is None and PreparedDecoder.global_kv_index_state is None

    tapped = SimpleNamespace(global_kv_index_layer=36, dfly2_indices=False, _offload_runtime=None, scoring=None,
                             row_shard_roce=False, row_shard_dma=False, encoder_only=False)
    packed = object.__new__(PreparedPackedSpeculativeRound)
    packed.target = SimpleNamespace(decoder=tapped)
    parallel = object.__new__(PreparedParallelDraftRound)
    parallel.decoder, parallel.proposal_only, parallel.sparse_verification = tapped, False, False
    generation = object.__new__(PreparedGeneration)
    generation.decoder = tapped
    assert wrap_staged_forward(packed, kind="speculative", name="packed-speculative1x8-drafts7-tokens8") is packed
    assert wrap_staged_forward(parallel, kind="speculative", name="speculative1x1") is parallel
    assert wrap_staged_forward(generation, kind="decode", name="decode1") is generation


class _CpuWeightSession:
    """Read real safetensors and queue host copies until the loader requests a flush."""

    def __init__(self):
        self.pending = []

    def weights(self, paths):
        for path in paths:
            yield from load_file(path).items()

    def __call__(self, destination, source):
        self.pending.append((destination, source))
        return True

    def flush(self):
        for destination, source in self.pending:
            destination.copy_(source)
        self.pending.clear()


def _overlay_loader(root):
    loader = object.__new__(DeepSeekWeightLoader)
    loader.config = SimpleNamespace(
        is_exl3=False, quantization={"weight_block_size": [32, 32]}, text={"vocab_size": 8, "dspark_markov_rank": 4},
    )
    loader.device = torch.device("cpu")
    loader.prefixes = loader._display = None
    loader.solodspark_checkpoint = root
    loader._session = _CpuWeightSession()
    loader._solodspark_bf16_overrides = {}
    loader._sources = {
        "mtp.2.attn.wq_a.weight": torch.zeros(32, 64, dtype=torch.float8_e4m3fn),
        "mtp.2.attn.wq_a.scale": torch.full((1, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    }
    return loader


def _read_projection(loader):
    values, scales, rows, cols = loader._dense_blocks("mtp.2.attn.wq_a")
    loader._session.flush()
    factors = torch.exp2(scales.float() - 127).repeat_interleave(rows, 0).repeat_interleave(cols, 1)
    return values.float() * factors


@pytest.mark.parametrize("manifest", [True, False], ids=["bf16_manifest", "no_manifest"])
def test_bf16_overlay_routes_dense_blocks_and_direct_tensors(tmp_path, manifest):
    loader = _overlay_loader(tmp_path)
    direct = {
        "mtp.2.markov_head.head.weight": torch.arange(32).reshape(8, 4).bfloat16(),
        "mtp.2.markov_head.embed.weight": torch.full((8, 4), 2, dtype=torch.bfloat16),
        "mtp.2.ffn.gate.weight": torch.full((4, 64), 3, dtype=torch.bfloat16),
        "mtp.2.norm.weight": torch.full((64,), 4, dtype=torch.bfloat16),
        "mtp.2.confidence_head.proj.weight": torch.full((1, 64), 5, dtype=torch.bfloat16),
    }
    loader._sources.update({name: torch.zeros_like(value) for name, value in direct.items()})
    tap = {name: t.bfloat16() for name, t in _tap_tensors(torch.Generator().manual_seed(9)).items()}
    tap[f"{TAP_PREFIX}.attn_sink"] = torch.tensor([0.5, -0.5])
    projection = torch.full((32, 64), 0.25, dtype=torch.bfloat16)
    projection[:, 32:] = -4
    overlay = {"mtp.2.attn.wq_a.weight": projection, **direct, **tap}
    path = tmp_path / "mtp_merged.safetensors"
    save_file(overlay, path)
    if manifest:
        (tmp_path / "merge_manifest.json").write_text(json.dumps({
            "output_dtype": "bf16",
            "merged_modules": [name.removesuffix(".weight") for name in overlay if name.endswith(".weight")],
            "files_sha256": {path.name: _sha256(path)},
        }))
    loader._overlay_solodspark_mtp()
    torch.testing.assert_close(_read_projection(loader), projection.float(), rtol=0, atol=0)
    for name, expected in direct.items():
        torch.testing.assert_close(loader.load_tensor(name), expected)
    name = "mtp.2.markov_head.head.weight"
    padded = loader.load_padded_tensor(name, rows=(5, 10))
    torch.testing.assert_close(padded, torch.nn.functional.pad(direct[name][5:], (0, 0, 0, 2)))
    weights = GlobalKVTapWeights.load_from_loader(loader)
    for name, expected in tap.items():
        field = name.removeprefix(f"{TAP_PREFIX}.").removesuffix(".weight")
        torch.testing.assert_close(getattr(weights, field), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_float_overlay_of_exl3_projection_rounds_once(tmp_path, dtype):
    loader = _overlay_loader(tmp_path)
    loader.config.is_exl3 = True
    loader._sources = {"mtp.2.attn.wq_a.trellis": torch.zeros(1, dtype=torch.int16)}
    # Rounding through BF16 would move this value onto the tie between 1 and 1.125.
    value = torch.full((32, 64), 1.0634765625, dtype=dtype)
    save_file({"mtp.2.attn.wq_a.weight": value}, tmp_path / "mtp_merged.safetensors")
    loader._overlay_solodspark_mtp()
    torch.testing.assert_close(_read_projection(loader), torch.full_like(value.float(), 1.125))


def test_fp8_overlay_requires_own_scales_before_replacing_any_source(tmp_path):
    loader = _overlay_loader(tmp_path)
    loader._sources["mtp.0.norm.weight"] = torch.zeros(4)
    save_file({
        "mtp.0.norm.weight": torch.ones(4),
        "mtp.2.attn.wq_a.weight": torch.ones(32, 64).to(torch.float8_e4m3fn),
    }, tmp_path / "mtp_merged.safetensors")
    with pytest.raises(ValueError, match=r"FP8 .*requires matching mtp\.2\.attn\.wq_a\.scale"):
        loader._overlay_solodspark_mtp()
    torch.testing.assert_close(loader.load_tensor("mtp.0.norm.weight"), torch.zeros(4))
    torch.testing.assert_close(_read_projection(loader), torch.zeros(32, 64))


def test_fp8_pair_supersedes_floating_projection_override(tmp_path):
    loader = _overlay_loader(tmp_path)
    path = tmp_path / "mtp_merged.safetensors"
    save_file({"mtp.2.attn.wq_a.weight": torch.ones(32, 64, dtype=torch.bfloat16)}, path)
    loader._overlay_solodspark_mtp()
    torch.testing.assert_close(_read_projection(loader), torch.ones(32, 64))
    save_file({
        "mtp.2.attn.wq_a.weight": torch.full((32, 64), 3.0).to(torch.float8_e4m3fn),
        "mtp.2.attn.wq_a.scale": torch.full((1, 2), 128, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    }, path)
    loader._overlay_solodspark_mtp()
    torch.testing.assert_close(_read_projection(loader), torch.full((32, 64), 6.0))


def test_globalkvtap_weights_validate_geometry_and_loader_presence():
    g = torch.Generator().manual_seed(3)
    tensors = _tap_tensors(g)
    weights = GlobalKVTapWeights.from_tensors(tensors, "cpu", kv_source_layer=20, index_source_layer=36)
    assert (weights.dim, weights.num_heads, weights.q_rank, weights.o_rank) == (
        TAP_DIM, TAP_HEADS, TAP_Q_RANK, TAP_O_RANK)
    assert weights.parameter_count == sum(t.numel() for t in tensors.values())
    assert weights.attn_sink.dtype == torch.float32 and weights.q_up.dtype == torch.bfloat16

    bad = dict(tensors, **{f"{TAP_PREFIX}.o_up.weight": torch.zeros(TAP_DIM, TAP_O_RANK + 1)})
    with pytest.raises(ValueError, match="o_up must have shape"):
        GlobalKVTapWeights.from_tensors(bad, "cpu")
    nonfinite = dict(tensors, **{f"{TAP_PREFIX}.q_norm.weight": torch.full((TAP_Q_RANK,), float("nan"))})
    with pytest.raises(ValueError, match="q_norm contains non-finite"):
        GlobalKVTapWeights.from_tensors(nonfinite, "cpu")
    with pytest.raises(KeyError, match="attn_sink"):
        GlobalKVTapWeights.from_tensors({k: v for k, v in tensors.items() if "attn_sink" not in k}, "cpu")

    class Loader:
        def __init__(self, sources):
            self._sources = sources

        def load_tensor(self, name, *, dtype=None):
            return self._sources[name].to(dtype)

    assert GlobalKVTapWeights.load_from_loader(Loader({"mtp.2.attn.wq_a.weight": torch.zeros(1)})) is None
    loaded = GlobalKVTapWeights.load_from_loader(Loader(tensors))
    assert torch.equal(loaded.o_down, tensors[f"{TAP_PREFIX}.o_down.weight"].to(torch.bfloat16))
    with pytest.raises(KeyError, match="Incomplete GlobalKVTap"):
        GlobalKVTapWeights.load_from_loader(Loader({f"{TAP_PREFIX}.in_norm.weight": torch.ones(TAP_DIM)}))


@pytest.fixture
def indexed_prefill(monkeypatch):
    # Only the two selector rows take the CUDA mapping branch. All storage and arithmetic stay on CPU.
    logical = torch.full((2, 512), -1, dtype=torch.int32)
    logical[:, :2] = torch.tensor([[63, 64], [1, 67]])
    physical = torch.full_like(logical, -1)
    physical[:, :2] = torch.tensor([[383, 128], [321, 131]])
    counts = torch.tensor([2, 2], dtype=torch.int32)
    pages = torch.tensor([[5, 2]], dtype=torch.int32)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t.dtype == torch.int32 and t.shape == logical.shape))

    def map_pages(indices, lengths, page_table, output, handle, page_size, num_pages, request_ids):
        page = page_table.gather(1, indices.long().clamp_min(0) // page_size)
        slots = page * page_size + indices % page_size
        output.copy_(torch.where(torch.arange(indices.shape[1]) < lengths[:, None], slots, -1))

    monkeypatch.setattr(attention, "_map_indexed_pages_op", map_pages)

    def select(*args, candidates, output=None, **kwargs):
        return candidates.clone() if output is None else output.copy_(candidates)

    def attend(query, *args, page_table, indexed_indices, **kwargs):
        assert page_table is None
        return query + indexed_indices[:, :1].to(query.dtype)

    attend.plan = SimpleNamespace(handle=0)
    attn = object.__new__(attention.PreparedAttention)
    attn.mode, attn.layer, attn.candidate_source = "prefill", 36, 20
    attn.ratio, attn.half_tokens, attn._indexed_num_pages = 2, 1, 6
    attn.dedup_map_indexed = attn.use_compressed_rope = attn.mla_fused_q_rope = True
    attn.owns_window_metadata = attn.dfly_indexed = attn.fused_qkv_norm_rope = False
    attn.global_kv = attn.concurrent_query = None
    attn.selectors = (select,)
    attn.projections = {"qkv_a": torch.nn.Identity(), "q_b": torch.nn.Identity()}
    attn.query_shape = (2, TAP_DIM)
    attn.norm_quant_fused_kv_rope = True
    attn.norm_quant = lambda x, **kw: (x, x, None)
    attn._project_index_q_with_rope = lambda q, *args, **kw: q
    attn.index_weight = torch.nn.Identity()
    attn.attention = attend
    attn.output_projection = lambda x, **kw: x
    attn.token_offsets = torch.arange(2)
    attn.window_page_size = 128
    attn.window = torch.zeros((3, 128 * 528), dtype=torch.uint8)
    attn.window_writer = lambda x, slots, cache, **kw: cache.view(-1, TAP_DIM).index_copy_(0, slots, x.byte())
    attn.commit = lambda counts, record, m: attn.window.index_copy_(0, m.state_rows, record[0])
    metadata = SimpleNamespace(
        token_ids=torch.arange(2), positions=torch.tensor([200, 201]), starts=torch.tensor([200]),
        lengths=torch.tensor([2]), live_counts=torch.tensor([2]), query_start_loc=torch.tensor([0, 2]),
        state_rows=torch.tensor([1]), sample_indices=torch.tensor([1]), token_page_table=pages.expand(2, -1),
    )
    geometry = SimpleNamespace(lengths=torch.tensor([100, 101]), index_lengths=counts, active_width=101)
    indices = SimpleNamespace(
        angles={(True, 0): torch.zeros(2, 64)}, window_slots=torch.arange(2), window_indices=torch.arange(2)[:, None],
        window_lengths=torch.ones(2, dtype=torch.int32), compressed=lambda ratio: geometry,
    )
    return attn, metadata, indices, logical, counts, physical


@pytest.mark.parametrize("pipelined", [False, True], ids=["standard", "mla_wo"])
def test_prefill_hands_off_logical_indices_but_returns_physical_slots(indexed_prefill, pipelined):
    attn, metadata, indices, logical, counts, physical = indexed_prefill
    source = torch.ones((2, TAP_DIM), dtype=torch.bfloat16)
    handoff = []
    args = (source, metadata, (None, logical, counts))
    if pipelined:
        selection = attn.run_prefix(*args, indices=indices, logical_selected_handoff=handoff)[3]
    else:
        _, _, selection = attn(*args, indices=indices, logical_selected_handoff=handoff)
    torch.testing.assert_close(selection[0], physical)
    assert selection[1] is logical and selection[2] is counts
    torch.testing.assert_close(handoff, [logical])


def _prefill_layer(attn, pipelined):
    """Exercise the prepared layer with single-rank reductions and one local expert."""
    class Reduction:
        def start(self, x, **kwargs):
            return x

        def finish(self, pending, dependency):
            return pending

    def mix(x, *streams, pre_mix, pre_out):
        pre_out.copy_(pre_mix)
        return (*streams, x) if streams else (x, pre_mix, pre_mix, x[:, 0])

    layer = object.__new__(PreparedLayer)
    layer.attention = attn
    layer.engram = layer.boundary = layer.concurrent_shared = None
    layer.has_image_mask = layer.defer_mlp_b = False
    layer.pipelined_attn = "mla_wo" if pipelined else None
    layer.pipelined_ffn, layer.half_tokens = pipelined, 1
    layer.cr_att_0 = layer.cr_att_1 = layer.cr_mlp_0 = layer.cr_mlp_1 = Reduction()
    layer.attention_hc = layer.ffn_hc = mix
    layer.attention_reduce = layer.mlp_reduce = layer.router_projection = layer.shared = torch.nn.Identity()
    layer.router = lambda x, **kw: SimpleNamespace(ids=x.argmax(-1), weights=x[:, :1], selected_logits=x[:, :1])
    layer.experts = lambda x, ids, weights, **kw: x * weights
    layer.post = lambda x, residual, *args: residual + x[:, None, :]
    return layer


@pytest.mark.parametrize("path", ["standard", "mla_wo", "unmapped"])
def test_decoder_commits_logical_indices_and_forwards_target_selection(indexed_prefill, path):
    attn, metadata, indices, logical, counts, physical = indexed_prefill
    seen = []

    def preceding(incoming, mix, metadata, indices, selection, **kwargs):
        assert "logical_selected_handoff" not in kwargs
        return incoming, mix, None, (None, logical, counts)

    def unmapped(incoming, mix, metadata, indices, selection, **kwargs):
        return incoming, mix, None, (logical, logical, counts)

    def following(incoming, mix, metadata, indices, selection, **kwargs):
        assert "logical_selected_handoff" not in kwargs
        seen.append(selection[0])
        return incoming, mix, None, selection

    for layer in (preceding, unmapped, following):
        layer.has_image_mask = False
        layer.boundary = None
    source = unmapped if path == "unmapped" else _prefill_layer(attn, path == "mla_wo")
    decoder = object.__new__(PreparedDecoder)
    decoder.mode = "prefill"
    decoder.layers = [preceding] * 36 + [source, following]
    decoder.global_kv_index_layer = 36
    decoder.global_kv_index_state = GlobalKVIndexState.allocate(3, "cpu")
    decoder.weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=20, text={"rms_norm_eps": 1e-6}), norm=torch.ones(TAP_DIM),
    )
    decoder.table_requests = SimpleNamespace(commit=lambda counts, history, m: history.copy_(counts))
    decoder.embedding = lambda token_ids, num_rows: token_ids[:, None].expand(-1, TAP_DIM).bfloat16()
    decoder.window_metadata = lambda m: indices
    decoder.vision = decoder.scoring = decoder.staging_shape = None
    decoder.encoder_only = decoder.dfly2_indices = decoder.compact_head = False
    decoder.aux_layers = decoder.index_capture_layers = ()
    decoder.auxiliary_shape, decoder.auxiliary_dtype = (2, 0), torch.bfloat16
    decoder.engram_consumers = decoder.engram_overlaps = decoder.ffn_engram_overlaps = decoder.engram_projects = {}
    decoder.head = lambda hidden, row_indices: hidden.float()
    decoder(metadata, prepublished_raw_history=torch.zeros_like(metadata.lengths))
    torch.testing.assert_close(seen, [logical if path == "unmapped" else physical])
    torch.testing.assert_close(decoder.global_kv_index_state.load(metadata.state_rows), logical[1:])


def test_global_kv_index_state_commits_last_accepted_row_per_state_row():
    state = GlobalKVIndexState.allocate(4, "cpu", topk=8)
    selected = torch.arange(6 * 8, dtype=torch.int32).view(6, 8)
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
    )
    state.commit(selected, torch.tensor([2, 0], dtype=torch.int32), metadata)
    loaded = state.load(torch.tensor([1, 2, 9], dtype=torch.int64))
    assert torch.equal(loaded[0], selected[1])
    assert torch.equal(loaded[1], torch.full((8,), -1, dtype=torch.int32))
    assert torch.equal(loaded[2], torch.full((8,), -1, dtype=torch.int32))
    state.commit(selected, torch.tensor([3, 1], dtype=torch.int32), metadata)
    assert torch.equal(state.load(torch.tensor([1, 2]))[1], selected[3])
    state.reset()
    assert bool((state.indices == -1).all())


def _tapped_draft(tap: PreparedGlobalKVTap, state: GlobalKVIndexState, norm: torch.Tensor) -> PreparedDraft:
    draft = object.__new__(PreparedDraft)
    draft.global_kv_tap, draft.global_kv_index_state = tap, state
    draft.weights = SimpleNamespace(draft=SimpleNamespace(norm=norm), config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    return draft


def test_globalkvtap_draft_tail_zero_init_parity_and_masked_delta():
    g = torch.Generator().manual_seed(11)
    batch, block, pages = 2, 4, 3
    rows = batch * block
    residual = torch.randn(rows, 4, TAP_DIM, generator=g).to(torch.bfloat16)
    pre_mix = torch.softmax(torch.randn(rows, 4, generator=g), dim=-1)
    norm = (1 + 0.1 * torch.randn(TAP_DIM, generator=g)).to(torch.bfloat16)
    positions = torch.tensor([200, 201, 202, 203, 150, 151, -1, -1])
    metadata = SimpleNamespace(
        sample_indices=torch.arange(rows),
        positions=positions,
        starts=torch.tensor([200, 150]),
        page_table=torch.tensor([[0, 1], [2, 0]], dtype=torch.int32),
        state_rows=torch.tensor([1, 2]),
    )
    latent_page = torch.randint(0, 256, (pages, 128 * 288), generator=g, dtype=torch.uint8)
    rotary = SimpleNamespace(frequencies={True: 1.0 / (10000 ** (torch.arange(32) / 32))})
    state = GlobalKVIndexState.allocate(4, "cpu", topk=16)
    state.indices[1] = torch.randint(0, 200, (16,), generator=g, dtype=torch.int32)
    state.indices[2] = torch.randint(0, 150, (16,), generator=g, dtype=torch.int32)
    stock_hidden, stock_head = _collapse_and_normalize(
        residual, pre_mix, norm, 1e-6, samples=metadata.sample_indices, return_collapsed=True
    )

    zero_tap = PreparedGlobalKVTap(
        GlobalKVTapWeights.from_tensors(_tap_tensors(g, zero_output=True), "cpu"), latent_page, rotary
    )
    hidden, head = _tapped_draft(zero_tap, state, norm)._tapped_draft_tail(residual, pre_mix, metadata)
    assert torch.equal(hidden.view(torch.int16), stock_hidden.view(torch.int16))
    assert torch.equal(head.view(torch.int16), stock_head.view(torch.int16))

    tap = PreparedGlobalKVTap(GlobalKVTapWeights.from_tensors(_tap_tensors(g), "cpu"), latent_page, rotary)
    hidden, head = _tapped_draft(tap, state, norm)._tapped_draft_tail(residual, pre_mix, metadata)
    assert torch.isfinite(hidden.float()).all()
    live = positions >= 0
    assert not torch.equal(head[live], stock_head[live])
    assert torch.equal(head[~live].view(torch.int16), stock_head[~live].view(torch.int16))

    # Before any committed selection (all -1) the tap attends only to its sink and adds nothing.
    empty = GlobalKVIndexState.allocate(4, "cpu", topk=16)
    hidden, head = _tapped_draft(tap, empty, norm)._tapped_draft_tail(residual, pre_mix, metadata)
    assert torch.equal(hidden.view(torch.int16), stock_hidden.view(torch.int16))


def test_litetree_contract_accepts_depth8_head_and_rejects_geometry_drift(tmp_path):
    ckpt = _write_checkpoint(tmp_path / "ckpt")
    config = validate_litetree_contract(ckpt / "litetree")
    assert (config.top_k, config.depth, config.rank) == (4, 8, 16)
    info = inspect_solodspark_checkpoint(ckpt)
    assert info["has_litetree"] and info["has_mtp_merged"] and info["has_global_kv_tap"]
    assert info["block_len"] == 8 and info["carry_enabled"] is False

    head_path = ckpt / "litetree" / "head.safetensors"
    head = _litetree_head(torch.Generator().manual_seed(5))
    save_file({**head, "T": head["T"].half()}, str(head_path))
    with pytest.raises(ValueError, match="requires F32"):
        validate_litetree_contract(ckpt / "litetree")
    save_file({**head, "extra": torch.zeros(1)}, str(head_path))
    with pytest.raises(ValueError, match="unexpected=\\['extra'\\]"):
        validate_litetree_contract(ckpt / "litetree")


def _litetree_weights(*, markov: str | None) -> lt.LiteTreeWeights:
    g = torch.Generator().manual_seed(21)
    cfg = lt.LiteTreeConfig.from_dict(LITETREE_CONFIG, mask_token_id=999)
    head = _litetree_head(g)
    markov_tensors = None
    if markov is not None:
        markov_tensors = {
            "markov_embed.weight": 0.1 * torch.randn(1000, 8, generator=g),
            "markov_head.weight": torch.zeros(1000, 8) if markov == "zero" else 0.1 * torch.randn(1000, 8, generator=g),
            "markov_gate_logits": torch.zeros(cfg.depth),
        }
    return lt.LiteTreeWeights.from_tensors(cfg, head, "cpu", markov_tensors=markov_tensors)


def test_globalkvtap_slot_mapping_follows_draft_collapse(monkeypatch):
    weights = GlobalKVTapWeights.from_tensors(_tap_tensors(torch.Generator().manual_seed(7)), "cpu")
    rotary = SimpleNamespace(frequencies={True: torch.ones(32)})
    tap = PreparedGlobalKVTap(weights, torch.empty(2, 128 * 288, dtype=torch.uint8), rotary)
    tap._has_aux_stream, tap._aux_stream_handle = True, 1

    # Model the collapse's norm output as an opaque write. End the trace before the GPU-only Q projection.
    monkeypatch.setattr(global_kv_tap, "normalize", lambda x, weight, out, eps: _main_rw2(x, weight, out))

    class QueryProjection(Exception):
        pass

    def stop_at_projection(kernel):
        assert kernel is global_kv_tap._global_kv_tap_q_down_splitk_kernel
        raise QueryProjection

    monkeypatch.setattr(torch.library, "wrap_triton", stop_at_projection)

    def forward():
        with pytest.raises(QueryProjection):
            tap.forward_fused_draft_tail(
                torch.empty(2, 4, TAP_DIM, dtype=torch.bfloat16), torch.empty(2, 4),
                draft_norm_weight=weights.in_norm, positions=torch.arange(2), starts=torch.zeros(1, dtype=torch.long),
                page_table=torch.empty(1, 2, dtype=torch.int32), index_table=torch.empty(3, 512, dtype=torch.int32),
                state_rows=torch.ones(1, dtype=torch.long),
            )

    _, names, adj = _trace_storage_dag(forward)
    collapse = names.index("flare::test_anchor_main_rw2")
    fork = names.index("flare::start_global_kv_tap_map_slots")
    assert _has_dep_path(adj, collapse, fork)
    assert _has_dep_path(adj, fork, names.index("flare::order_barrier"))


@pytest.mark.parametrize("part", ["root", "hidden"])
def test_litetree_forks_follow_anchor_producers(part):
    scorer = lt.PreparedLiteTreeScorer(_litetree_weights(markov=None), torch.zeros(1000, 64))
    roots = torch.tensor([3, 7])
    hidden = torch.zeros(2, 8, 64)

    def trace(anchored):
        def forward():
            logits = torch.empty(2, 8, 16)
            _main_rw(hidden, logits)
            anchors = (logits,) if anchored else ()
            if part == "root":
                state, _, _ = scorer.start_prepare_root(roots, auxiliary_stream_handle=1, anchors=anchors)
                return state.u_root
            state, _ = scorer.start_prepare_hidden(hidden, auxiliary_stream_handle=1, anchors=anchors)
            return state.g_mix

        _, names, adj = _trace_storage_dag(forward)
        return _has_dep_path(adj, names.index("flare::test_anchor_main_rw"), names.index(f"flare::litetree_fork_{part}"))

    assert trace(True)
    assert not trace(False)


def test_litetree_markov_fused_scores_normalize_per_parent_slot():
    g = torch.Generator().manual_seed(9)
    embedding = torch.randn(1000, 64, generator=g)
    batch, depth, k = 2, 8, 4
    roots = torch.tensor([3, 7])
    hidden = torch.randn(batch, depth, 64, generator=g)
    log_p = torch.log_softmax(torch.randn(batch, depth, k, generator=g), dim=-1) - 0.3
    ids = torch.randint(0, 999, (batch, depth, k), generator=g)

    scores = {}
    for markov in (None, "zero", "fused"):
        s, none = lt.PreparedLiteTreeScorer(_litetree_weights(markov=markov), embedding).score(roots, hidden, log_p, ids)
        assert s.shape == (batch, depth, k + 1, k) and none.shape == (batch, depth, k + 1)
        total = torch.logsumexp(torch.cat((s, none[..., None]), dim=-1), dim=-1)
        torch.testing.assert_close(total, torch.zeros_like(total), atol=1e-5, rtol=0)
        scores[markov] = s
    assert torch.equal(scores["zero"], scores[None])
    assert not torch.allclose(scores["fused"], scores[None])


def test_litetree_best_first_16_node_depth8_trees_are_causal_prefix_budgeted():
    g = torch.Generator().manual_seed(13)
    batch, depth, k = 2, 8, 4
    scores = torch.log_softmax(torch.randn(batch, depth, k + 1, k, generator=g), dim=-1)
    ids = torch.randint(0, 1000, (batch, depth, k), generator=g)
    roots, root_positions = torch.tensor([5, 6]), torch.tensor([10, 20])
    budgets = torch.tensor([16, 5], dtype=torch.int32)
    tree = lt.build_best_first_trees_batched(scores, ids, roots, root_positions, max_budget=16, budgets=budgets)

    assert torch.equal(tree.lengths, budgets)
    for b in range(batch):
        n = int(tree.lengths[b])
        parents, depths = tree.parents[b], tree.depths[b]
        assert int(tree.tokens[b, 0]) == int(roots[b]) and int(parents[0]) == -1 and int(depths[0]) == 0
        visible = torch.eye(n, dtype=torch.bool)
        for i in range(1, n):
            p = int(parents[i])
            assert 0 <= p < i and int(depths[i]) == int(depths[p]) + 1 <= depth
            assert int(tree.positions[b, i]) == int(root_positions[b]) + int(depths[i])
            assert float(tree.reach_probs[b, i]) <= float(tree.reach_probs[b, p]) + 1e-12
            visible[i] = visible[p]
            visible[i, i] = True
        # Tree verification masks attend only to ancestors, which best-first order keeps causal.
        assert torch.equal(visible, visible.tril())
        assert bool(visible[:, 0].all())
        assert bool((parents[n:] == -1).all()) and bool((depths[n:] == -1).all())
        assert bool((tree.reach_probs[b, 1:n].diff() <= 1e-12).all())
    survival = lt.compute_tree_depth_survival_confidence(tree.reach_probs, tree.depths, max_drafts=7)
    assert survival.shape == (batch, 7) and bool(((survival >= 0) & (survival <= 1)).all())


def test_markov_coupled_shortlists_mask_noise_and_condition_depth0_on_root():
    g = torch.Generator().manual_seed(17)
    vocab, noise = 50, 7
    base = torch.randn(2, 3, vocab, generator=g)
    base[:, :, noise] = 100.0
    embed, head = torch.randn(vocab, 4, generator=g), torch.randn(vocab, 4, generator=g)
    markov = lt.make_markov_logits_fn(embed, head)
    roots = torch.tensor([1, 2])
    log_p, ids = lt.build_markov_coupled_shortlists(
        base, roots, top_k=5, markov_root_fn=markov, noise_token_id=noise, parent_mix_k=2
    )
    assert log_p.shape == ids.shape == (2, 3, 5)
    assert not bool((ids == noise).any())
    assert bool((log_p.diff(dim=-1) <= 0).all())
    z0 = base[:, 0].clone() + markov(roots)
    z0[:, noise] = -float("inf")
    expected_lp, expected_ids = torch.topk(torch.log_softmax(z0, dim=-1), 5, dim=-1)
    assert torch.equal(ids[:, 0], expected_ids)
    torch.testing.assert_close(log_p[:, 0], expected_lp)
