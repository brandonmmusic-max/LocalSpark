# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity with the independent training bridge, plus optional Triton contracts."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# This archive is not an installed recipes or training package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from kernels.hyperflare_recipes.recipes.deepseek41 import fused_global_kv_tap as tap
    from training.global_kv_tap_reference import GlobalKVTapBridge, GlobalKVTapConfig
finally:
    sys.path.pop(0)


SMALL = GlobalKVTapConfig(
    hidden_dim=48,
    num_heads=8,
    head_dim=32,
    q_rank=13,
    o_rank=17,
    rope_head_dim=12,
    max_seq_len=1024,
    original_seq_len=128,
)


@pytest.fixture(scope="module", autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(1234)
        yield


def _trained(config=SMALL):
    bridge = GlobalKVTapBridge(config)
    bridge.o_up.weight.normal_(std=0.02)
    bridge.in_norm.weight.uniform_(0.7, 1.3)
    bridge.q_norm.weight.uniform_(0.7, 1.3)
    bridge.attn_sink.copy_(torch.linspace(-4, 6, config.num_heads))
    return bridge, tap.FusedGlobalKVTap.from_reference_bridge(bridge)


def _inputs(c=SMALL, b=2, m=5, slots=131, dtype=torch.float32):
    x = torch.randn(b, m, c.hidden_dim, dtype=dtype)
    positions = torch.arange(b * m).reshape(b, m) + 731
    positions[:, -1] = -1
    if c.kv_mode == "compressed_latent":
        k = torch.randn(b, slots, c.head_dim, dtype=dtype)
        v = None
    else:
        k = torch.randn(b, slots, c.num_kv_heads, c.head_dim, dtype=dtype)
        v = torch.randn(b, slots, c.num_kv_heads, c.resolved_value_head_dim, dtype=dtype)
    return (x, positions, k), {"donor_v": v, "kv_valid": torch.rand(b, slots) > 0.15}


def _assert_zero(tensor):
    assert torch.isfinite(tensor).all()
    assert tensor.abs().max().item() == 0.0
    assert not torch.signbit(tensor).any()


def _assert_identical(actual, expected):
    assert actual.dtype == expected.dtype
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _assert_parity(actual, expected):
    assert actual.dtype == expected.dtype
    error = (actual.float() - expected.float()).abs()
    assert expected.abs().max() > 0
    max_abs_err = error.max().item()
    if expected.dtype == torch.bfloat16:
        rel_err = torch.linalg.vector_norm(error) / torch.linalg.vector_norm(expected.float())
        assert max_abs_err <= 1e-3 and rel_err <= 1e-3, (max_abs_err, rel_err)
    else:
        assert max_abs_err <= 1e-5, max_abs_err


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_step_zero_and_reference_snapshot(dtype):
    bridge = GlobalKVTapBridge(SMALL)
    fused = tap.FusedGlobalKVTap.from_reference_bridge(bridge)
    args, kwargs = _inputs(dtype=dtype)
    expected = bridge(*args, **kwargs)
    actual = fused(*args, **kwargs)
    _assert_zero(actual)
    assert (actual - expected).abs().max().item() == 0.0
    bridge.o_up.weight.normal_()
    _assert_identical(fused(*args, **kwargs), actual)
    assert bridge(*args, **kwargs).abs().max() > 0


@pytest.mark.parametrize("prefix", ["mtp.2.global_kv_tap", "bridge", ""])
def test_flat_state_and_serving_weights(prefix):
    bridge, fused = _trained()
    state = bridge.export_flat_state_dict(prefix)
    config = tap.FusedGlobalKVTapConfig(**vars(SMALL))
    flat = tap.FusedGlobalKVTap.from_flat_state_dict(config, state, prefix)
    # The serving container's seven tensors and metadata, without the runtime dependencies.
    fields = {name.removesuffix(".weight"): value for name, value in bridge.state_dict().items()}
    weights = SimpleNamespace(
        **fields,
        dim=SMALL.hidden_dim,
        num_heads=SMALL.num_heads,
        head_dim=SMALL.head_dim,
        q_rank=SMALL.q_rank,
        o_rank=SMALL.o_rank,
        kv_source_layer=11,
        index_source_layer=19,
    )
    serving = tap.FusedGlobalKVTap.from_tap_weights(
        weights,
        rope_head_dim=SMALL.rope_head_dim,
        max_seq_len=SMALL.max_seq_len,
        original_seq_len=SMALL.original_seq_len,
    )
    assert serving.config == replace(config, donor_kv_layer=11, donor_index_layer=19)
    args, kwargs = _inputs()
    expected = bridge(*args, **kwargs)
    for impl in (fused, flat, serving):
        _assert_parity(impl(*args, **kwargs), expected)
    with pytest.raises(KeyError, match="q_norm"):
        tap.FusedGlobalKVTap.from_flat_state_dict(config, {k: v for k, v in state.items() if "q_norm" not in k}, prefix)
    with pytest.raises(ValueError, match="o_down"):
        tap.FusedGlobalKVTap.from_flat_state_dict(replace(config, o_rank=18), state, prefix)


def test_projection_cache_tracks_updates_and_preserves_checkpoint():
    with torch.inference_mode():
        _, fused = _trained(replace(SMALL, q_rank=19))
        for name in ("q_down", "q_up", "o_down", "o_up"):
            original = getattr(fused, name)
            cached = fused._projection(name, torch.bfloat16)
            assert cached.is_contiguous() and cached is fused._projection(name, torch.bfloat16)
            assert original.dtype == torch.float32
            _assert_identical(cached, original.bfloat16())
            original.zero_()
            _assert_zero(fused._projection(name, torch.bfloat16))
            setattr(fused, name, torch.ones_like(original))
            _assert_identical(fused._projection(name, torch.float16), torch.ones_like(original, dtype=torch.float16))
        assert set(fused.state_dict()) == set(fused.config.weight_shapes())
        loaded = tap.FusedGlobalKVTap(fused.config, **{k: v.clone() for k, v in fused.state_dict().items()})
        cached = loaded._projection("q_up", torch.bfloat16)
        assert cached is loaded._projection("q_up", torch.bfloat16)
        loaded.q_up.zero_()
        _assert_zero(loaded._projection("q_up", torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_deepseek_b1_w8_yarn_shared_latent(dtype):
    config = GlobalKVTapConfig(hidden_dim=5120, head_dim=512, rope_head_dim=64, original_seq_len=1024)
    bridge, fused = _trained(config)
    args, kwargs = _inputs(config, b=1, m=8, slots=512, dtype=dtype)
    args[1][0] = torch.tensor([0, 1, 1023, 1024, 2047, 3001, 4095, 131071])
    actual = fused(*args, **kwargs, force_reference_path=False)
    _assert_parity(actual, bridge(*args, **kwargs))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("rope", [0, 12])
def test_separate_gqa_or_mqa(dtype, heads, rope):
    config = replace(
        SMALL,
        kv_mode="gqa",
        num_kv_heads=heads,
        value_head_dim=19,
        rope_head_dim=rope,
        apply_inverse_rope_to_output=False,
    )
    bridge, fused = _trained(config)
    args, kwargs = _inputs(config, dtype=dtype)
    actual = fused(*args, **kwargs)
    _assert_parity(actual, bridge(*args, **kwargs))
    _assert_zero(actual[args[1] < 0])


@pytest.mark.parametrize("slots", [1, 63, 64, 65, 129])
def test_online_tile_boundaries_and_changing_maxima(slots):
    bridge, fused = _trained()
    args, kwargs = _inputs(slots=slots)
    kwargs["kv_valid"].fill_(True)
    args[2][:, -1].mul_(20)
    _assert_parity(fused(*args, **kwargs), bridge(*args, **kwargs))


def test_single_value_has_exact_virtual_sink_mass():
    # At zero query, one value and sink logit log(3) give the real value one quarter of the mass.
    c = replace(SMALL, num_heads=1, head_dim=2, hidden_dim=2, q_rank=2, o_rank=2, rope_head_dim=0)
    bridge = GlobalKVTapBridge(c)
    bridge.attn_sink.fill_(torch.log(torch.tensor(3.0)))
    bridge.o_down.weight.copy_(torch.eye(2))
    bridge.o_up.weight.copy_(torch.eye(2))
    fused = tap.FusedGlobalKVTap.from_reference_bridge(bridge)
    value = torch.tensor([[[4.0, -8.0]]])
    result = fused(torch.zeros_like(value), torch.tensor([[0]]), value)
    torch.testing.assert_close(result, value / 4, atol=1e-6, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inactive_rows_stay_positive_zero(dtype):
    _, fused = _trained()
    (x, pos, k), kwargs = _inputs(dtype=dtype)
    pos[0, 1] = -127
    clean = fused(x, pos, k, **kwargs)
    x[pos < 0] = 1e4
    actual = fused(x, pos, k, **kwargs)
    _assert_zero(actual[pos < 0])
    _assert_identical(actual, clean)
    assert actual[pos >= 0].abs().max() > 0


@pytest.mark.parametrize("slots", [0, 64, 133])
@pytest.mark.parametrize("mode", ["compressed_latent", "gqa"])
def test_virtual_sink_empty_or_fully_masked(slots, mode):
    c = replace(SMALL, kv_mode=mode)
    bridge, fused = _trained(c)
    args, kwargs = _inputs(c, slots=slots)
    kwargs["kv_valid"].fill_(False)
    _assert_zero(fused(*args, **kwargs))
    assert torch.equal(fused(*args, **kwargs), bridge(*args, **kwargs))
    args[2].fill_(torch.nan)
    if kwargs["donor_v"] is not None:
        kwargs["donor_v"].fill_(torch.nan)
    _assert_zero(fused(*args, **kwargs))


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("mode", ["compressed_latent", "gqa"])
def test_sparse_prefix_is_exclusive_read_only_and_masked(ratio, mode):
    c = replace(SMALL, kv_mode=mode, kv_compress_ratio=ratio)
    bridge, fused = _trained(c)
    args, kwargs = _inputs(c, slots=90)
    lengths = torch.tensor([49, 79], dtype=torch.int32)
    indices = torch.arange(-1, 89, dtype=torch.int32).repeat(2, 1)
    indices[:, -1] = 9999
    indices[:, -2] = 0
    kwargs.update(sparse_indices=indices, committed_lengths=lengths)
    kwargs["kv_valid"].fill_(True)
    kwargs["kv_valid"][:, 2] = False  # exclude slot 1, which would otherwise be visible
    donors = [t for t in (args[2], kwargs["donor_v"]) if t is not None]
    originals = [t.clone() for t in donors]
    actual = fused(*args, **kwargs)
    _assert_parity(actual, bridge(*args, **kwargs))
    for tensor, original in zip(donors, originals, strict=True):
        _assert_identical(tensor, original)
        for row, end in enumerate((lengths // ratio).tolist()):
            tensor[row, end:] = 1e4
            tensor[row, 1] = -1e4
    _assert_identical(fused(*args, **kwargs), actual)
    # A mutation just inside the prefix must still be visible.
    donors[-1][0, lengths[0] // ratio - 1] += 1.0
    assert not torch.equal(fused(*args, **kwargs)[0], actual[0])


def test_dense_prefix_and_no_committed_tokens():
    _, fused = _trained()
    (x, pos, k), _ = _inputs()
    lengths = torch.tensor([0, 64])
    dense = fused(x, pos, k, committed_lengths=lengths)
    _assert_zero(dense[0])
    mask = torch.arange(k.size(1)) < lengths[:, None]
    _assert_identical(dense, fused(x, pos, k, kv_valid=mask))
    indices = torch.tensor([[-1, 0, 2], [1, 2, 3]])
    _assert_zero(fused(x, pos, k[:, :0], sparse_indices=indices))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("slots", [0, 129])
def test_residual_then_draft_rmsnorm(dtype, slots):
    bridge, fused = _trained()
    (x, pos, k), kwargs = _inputs(dtype=dtype, slots=slots)
    weight = torch.rand(SMALL.hidden_dim)
    residual = x.clone()
    residual[pos < 0] = 1e4
    added = residual + bridge(x, pos, k, **kwargs)
    live = pos >= 0
    actual = fused(x, pos, k, residual_add=residual, **kwargs)
    _assert_parity(actual[live], added[live])
    _assert_zero(actual[~live])
    normalized = torch.nn.functional.rms_norm(added.float(), (SMALL.hidden_dim,), weight, SMALL.norm_eps)
    actual = fused(x, pos, k, residual_add=residual, draft_norm_weight=weight, **kwargs)
    _assert_parity(actual[live], normalized[live].to(dtype))
    _assert_zero(actual[~live])


@pytest.mark.parametrize("scale", [None, 0.0, torch.tensor(0.0), torch.zeros(2, 5, 1)])
def test_disabled_steering_skips_hook_and_delta_bitwise(scale):
    _, fused = _trained()
    args, kwargs = _inputs()
    baseline = fused(*args, **kwargs)

    def forbidden(x, scale):
        pytest.fail("zero scale must not invoke the hook")

    poison = torch.full_like(args[0], torch.nan)
    for hook in (None, forbidden):
        out = fused(*args, **kwargs, steering_scale=scale, steering_delta=poison, pre_norm_residual_hook=hook)
        _assert_identical(out, baseline)


@pytest.mark.parametrize("scale", [1.0, torch.tensor(1.0), 0.375])
def test_steering_hook_and_delta_precede_norm(scale):
    bridge, fused = _trained()
    (x, pos, k), kwargs = _inputs()
    original = x.clone()
    step = torch.randn_like(x)
    step[pos < 0] = 1e4

    def hook(pre_norm, strength):
        return pre_norm + step * strength

    expected = bridge(hook(x, scale), pos, k, **kwargs)
    baseline = fused(x, pos, k, **kwargs)
    for steering in ({"pre_norm_residual_hook": hook}, {"steering_delta": step}):
        out = fused(x, pos, k, **kwargs, **steering, steering_scale=scale)
        _assert_parity(out, expected)
        _assert_zero(out[pos < 0])
        assert not torch.equal(out[pos >= 0], baseline[pos >= 0])
    _assert_identical(x, original)


def test_row_scales_and_composed_hook_do_not_change_residual_source():
    bridge, fused = _trained()
    (x, pos, k), kwargs = _inputs()
    scale = torch.tensor([[0.0], [0.5]])
    delta = torch.randn_like(x)

    def hook(t, s):
        return t * (1 + s[..., None])

    steered = hook(x, scale) + scale[..., None] * delta
    expected = x + bridge(steered, pos, k, **kwargs)
    out = fused(
        x, pos, k, **kwargs, steering_scale=scale, steering_delta=delta, pre_norm_residual_hook=hook, residual_add=x
    )
    _assert_parity(out[pos >= 0], expected[pos >= 0])
    _assert_identical(out[0], fused(x, pos, k, **kwargs, residual_add=x)[0])
    _assert_zero(out[pos < 0])


def test_b1_w8_logical_traffic_and_launches():
    c = tap.FusedGlobalKVTapConfig(hidden_dim=5120)
    profiles = tap.analyze_tap_launch_profile(1, 8, 512, c)
    ref = profiles["unfused_reference"]
    prepared = profiles["splitk_prepared_v075"]
    fast = profiles["fused_c1_fastpath"]
    assert (ref.kernel_launches, prepared.kernel_launches, fast.kernel_launches) == (14, 9, 4)
    assert (prepared.aux_stream_syncs, fast.aux_stream_syncs) == (2, 0)
    assert ref.intermediate_bytes["scores"] == ref.intermediate_bytes["probs"] == 8 * 16 * 512 * 4
    assert prepared.intermediate_bytes["q_part"] == 20 * 8 * 256 * 4
    assert prepared.intermediate_bytes["o_part"] == 32 * 8 * 256 * 4
    assert fast.intermediate_bytes == {"q_low": 4096, "q": 131072, "attended": 131072}
    assert (ref.hbm_read_bytes, ref.hbm_write_bytes) == (16_346_496, 1_650_688)
    assert (prepared.hbm_read_bytes, prepared.hbm_write_bytes) == (14_672_936, 878_624)
    assert (fast.hbm_read_bytes, fast.hbm_write_bytes) == (14_519_616, 348_160)
    assert fast.total_hbm_bytes < prepared.total_hbm_bytes < ref.total_hbm_bytes
    wider = tap.analyze_tap_launch_profile(1, 8, 1024, c)["fused_c1_fastpath"]
    assert wider.hbm_write_bytes == fast.hbm_write_bytes
    assert wider.hbm_read_bytes - fast.hbm_read_bytes == 512 * (512 * 2 + 1)


def test_litetree_depth_and_node_budget():
    full = tap.estimate_litetree_c1_overhead(1)
    assert full["pipelined_launches"] == 22 and full["batched_launches"] == 7
    assert full["aux_stream_syncs"] == 8 and full["batched_aux_stream_syncs"] == 0
    assert full["score_elements"] == 2940
    narrow = tap.estimate_litetree_c1_overhead(2, depth=7, top_k=10, nodes=3)
    assert narrow["depth_waves"] == 2 and narrow["candidate_rows"] == 40
    assert narrow["pipelined_launches"] == 7 and narrow["aux_stream_syncs"] == 3
    assert tap.estimate_litetree_c1_overhead(1, depth=1)["launches_saved"] < 0


_KERNELS = {
    "_fused_masked_rmsnorm_q_down_q_norm_kernel": "X Pos InNorm Down QNorm Low Delta Scale",
    "_fused_q_up_donor_rope_kernel": "Low Up Pos Table Q",
    "_fused_sink_flash_xattn_inv_rope_kernel": "Q K V Sink Pos Table Valid Indices Lengths Attended",
    "_fused_o_down_o_up_residual_epilogue_kernel": "Attended Down UpT Pos Residual Norm Out",
}


@pytest.mark.parametrize("name", _KERNELS)
def test_triton_jit_signature(name):
    pytest.importorskip("triton")
    from triton.runtime.jit import JITFunction

    kernel = getattr(tap, name)
    assert isinstance(kernel, JITFunction)
    args = _KERNELS[name].split()
    assert kernel.arg_names[: len(args)] == args
    assert kernel.constexprs == list(range(len(args), len(kernel.arg_names)))


def test_triton_cpu_interpreter():
    """Triton selects interpreter mode for its own reduction primitives at import time."""
    pytest.importorskip("triton")
    env = {**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"}
    subprocess.run([sys.executable, __file__], check=True, env=env, timeout=45)


def _check_interpreted_kernels(mode):
    shared = mode == "compressed_latent"
    c = replace(
        SMALL,
        kv_mode=mode,
        num_heads=4,
        num_kv_heads=1 if shared else 2,
        head_dim=66,
        value_head_dim=None if shared else 19,
    )
    bridge, fused = _trained(c)
    (x, pos, k), kwargs = _inputs(c, b=1, m=3, slots=130)
    k = k[:, ::2]
    v = None if shared else kwargs["donor_v"][:, ::2]
    valid = kwargs["kv_valid"][:, ::2]
    valid[:, -1] = True
    indices = None if shared else torch.arange(64, -1, -1, dtype=torch.int32)[None]
    lengths = None if shared else torch.tensor([61])
    delta = None if shared else torch.randn_like(x)
    scale = None if shared else torch.tensor([[0.0, 0.5, 1.0]])
    residual = None if shared else x
    norm = None if shared else torch.rand(c.hidden_dim)
    query = x if shared else x + scale[..., None] * delta
    expected = bridge(query, pos, k, donor_v=v, kv_valid=valid, sparse_indices=indices, committed_lengths=lengths)
    if not shared:
        expected = torch.nn.functional.rms_norm(expected + x, (c.hidden_dim,), norm, c.norm_eps)
    result = fused._triton_forward(x, pos, k, v, valid, indices, lengths, residual, norm, delta, scale)
    _assert_parity(result[pos >= 0], expected[pos >= 0])
    _assert_zero(result[pos < 0])
    if shared:
        valid.zero_()
        _assert_zero(fused._triton_forward(x, pos, k, None, valid, None, None, None, None, None, None))


def _check_grouped_interpreter(shared):
    # Non-power-of-two ranks, head and row tails, multiple D fragments and uneven KV splits.
    c = replace(
        SMALL,
        hidden_dim=145,
        q_rank=23,
        o_rank=21,
        num_heads=4,
        kv_mode="compressed_latent" if shared else "gqa",
        num_kv_heads=1 if shared else 2,
        head_dim=512 if shared else 133,
        value_head_dim=None if shared else 19,
        apply_inverse_rope_to_output=True,
        kv_compress_ratio=2,
    )
    bridge, fused = _trained(c)
    (x, pos, k), kwargs = _inputs(c, b=2, m=5, slots=150)
    k = k[:, ::2]
    v = None if shared else kwargs["donor_v"][:, ::2]
    valid = kwargs["kv_valid"][:, ::2]
    indices = torch.arange(74, -1, -1, dtype=torch.int32).repeat(2, 1)
    indices[:, :2] = torch.tensor([-1, 10000])
    lengths = torch.tensor([123, 73])
    scale = torch.tensor([0.0, 0.5])[:, None].expand_as(pos)
    delta = torch.randn_like(x)
    norm = torch.randn(c.hidden_dim)
    query = x + scale[..., None] * delta
    expected = bridge(query, pos, k, donor_v=v, kv_valid=valid, sparse_indices=indices, committed_lengths=lengths)
    expected = torch.nn.functional.rms_norm(expected + x, (c.hidden_dim,), norm, c.norm_eps)
    delta[0] = torch.nan
    for donor in (k,) if shared else (k, v):
        donor[0, 61:] = torch.nan
        donor[1, 36:] = torch.nan
    actual = fused._triton_forward(x, pos, k, v, valid, indices, lengths, x, norm, delta, scale)
    _assert_parity(actual[pos >= 0], expected[pos >= 0])
    _assert_zero(actual[pos < 0])
    valid.zero_()
    _assert_zero(fused._triton_forward(x, pos, k, v, valid, indices, lengths, None, None, None, None))

    # A single KV tile writes directly, including inverse rotation and inactive masking.
    k = k[:, :15]
    v = None if shared else v[:, :15]
    baseline = fused._triton_forward(x, pos, k, v, None, None, None, None, None, None, None)
    _assert_parity(baseline, bridge(x, pos, k, donor_v=v))
    disabled = fused._triton_forward(x, pos, k, v, None, None, None, None, None, delta, torch.zeros_like(scale))
    _assert_identical(disabled, baseline)
    empty_v = None if shared else v[:, :0]
    empty = fused._triton_forward(x, pos, k[:, :0], empty_v, None, indices, lengths, x, None, None, None)
    _assert_identical(empty, torch.where((pos >= 0)[..., None], x, 0.0))
    fused.o_up.zero_()
    _assert_zero(fused._triton_forward(x, pos, k, v, None, None, None, None, None, None, None))


if __name__ == "__main__":
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("Run via pytest or set TRITON_INTERPRET=1 for the CPU kernel checks")
    torch.random.default_generator.manual_seed(1234)
    with torch.no_grad():
        _check_interpreted_kernels("compressed_latent")
        _check_interpreted_kernels("gqa")
        _check_grouped_interpreter(True)
        _check_grouped_interpreter(False)
