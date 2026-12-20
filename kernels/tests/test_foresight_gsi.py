"""CPU proofs for stochastic traversal and fixed-tree guidance."""

from __future__ import annotations

import ast
import math
from dataclasses import fields
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
COMPONENTS = (
    HERE if (HERE / "foresight_gsi.py").exists() else HERE.parent / "hyperflare_recipes" / "components"
)


@pytest.fixture(scope="module")
def gsi():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(COMPONENTS))
        import foresight_gsi

        yield foresight_gsi


@pytest.fixture(scope="module", autouse=True)
def small_tensors():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


# A prefix is a base-4 integer with a leading 1. Change the preferred token
# with the history so a wrong parent lookup changes the joint distribution.
def transitions(prefix, draft=False):
    base = [0.82, 0.10, 0.055, 0.025] if draft else [0.52, 0.29, 0.13, 0.06]
    shift = (prefix + prefix // 4 + prefix // 16) % 4
    return torch.tensor(base, dtype=torch.float64)[(torch.arange(4) - shift[..., None]) % 4]


def trajectories(parents, *, replacement=False, draws=None, gen=None):
    width = len(parents)
    if draws is None:
        # Include every ordered labeling. Repeated siblings without replacement
        # have zero probability, so discard just those impossible trees.
        choices = torch.tensor(list(product(range(4), repeat=width - 1)))
        if not replacement:
            for j in range(1, width):
                for i in range(1, j):
                    if parents[i] == parents[j]:
                        choices = choices[choices[:, i - 1] != choices[:, j - 1]]
        draws = len(choices)
    else:
        choices = None
    tokens = torch.zeros((draws, width), dtype=torch.long)
    prefix = torch.ones_like(tokens)
    prob = torch.ones(draws, dtype=torch.float64)
    depth = [0]
    for j, u in enumerate(parents[1:], 1):
        depth.append(depth[u] + 1)
        proposal = transitions(prefix[:, u], draft=True)
        if not replacement:
            for i in range(1, j):
                if parents[i] == u:
                    proposal.scatter_(1, tokens[:, i : i + 1], 0)
            proposal /= proposal.sum(-1, keepdim=True)
        token = (
            choices[:, j - 1]
            if choices is not None
            else torch.multinomial(proposal, 1, generator=gen).squeeze(1)
        )
        tokens[:, j] = token
        prefix[:, j] = 4 * prefix[:, u] + token
        prob *= proposal.gather(1, token[:, None]).squeeze(1)
    args = (
        tokens,
        torch.tensor(parents, dtype=torch.int32).expand_as(tokens),
        torch.full((draws,), width),
        transitions(prefix),
        transitions(prefix, draft=True),
    )
    return args, prob, prefix, torch.tensor(depth)


def marginal_error(result, prob, prefix, depth):
    # Integrate both random decisions, including the actual residual bonus.
    # A round can stop early. Only *after* its bonus, complete short sequences
    # with fresh target transitions; do not renormalize on surviving rounds.
    joint = result.terminal_probs[..., None] * result.residual_probs
    assert torch.allclose(joint.sum((1, 2)), torch.ones_like(prob), atol=1e-12, rtol=0)
    joint *= prob[:, None, None]
    emitted = torch.zeros(2 * 4 ** (int(depth.max()) + 1), dtype=torch.float64)
    ids = 4 * prefix[..., None] + torch.arange(4)
    emitted.scatter_add_(0, ids.flatten(), joint.flatten())
    exact = torch.ones(1, dtype=torch.float64)
    for d in range(int(depth.max()) + 1):
        start = 4**d
        kernel = transitions(torch.arange(start, 2 * start))
        exact = (exact[:, None] * kernel).flatten()
        emitted[4 * start : 8 * start] += (emitted[start : 2 * start, None] * kernel).flatten()
    actual = emitted[4 * start : 8 * start]
    errors = []
    for length in range(1, int(depth.max()) + 2):
        diff = (actual - exact).view(4**length, -1).sum(-1)
        errors.append(diff.abs().max().item())
    return max(errors)


@pytest.mark.parametrize(
    "parents,replacement",
    [
        ([-1, 0, 1], False),
        ([-1, 0, 1, 2], False),
        ([-1, 0, 0, 1, 2], False),
        ([-1, 0, 0, 1, 2, 3, 4], False),
        ([-1, 0, 1, 1, 2, 3], False),
        ([-1, 0, 1, 1, 2, 3], True),
    ],
    ids=["chain2", "chain3", "fork2", "fork3", "nested3", "iid3"],
)
def test_all_draft_trees(gsi, parents, replacement):
    args, prob, prefix, depth = trajectories(parents, replacement=replacement)
    assert prob.sum().item() == pytest.approx(1.0, abs=1e-13)
    means = []
    for verify in (gsi.top_down_tree_verify, gsi.bottom_up_traversal_verify):
        result = verify(*args, replacement=replacement, rng_uniforms=torch.zeros(len(prob), 2))
        err = marginal_error(result, prob, prefix, depth)
        mean = (prob[:, None] * result.terminal_probs * depth).sum().item()
        print(verify.__name__, len(prob), f"max error={err:.3g}, accepted={mean:.8f}")
        assert err < 1e-6
        means.append(mean)
    assert means[1] > means[0]


def test_joint_ratio_example(gsi):
    p = torch.tensor([[[0.5, 0.5], [0.8, 0.2], [0.3, 0.7]]], dtype=torch.double)
    q = torch.tensor([[[0.8, 0.2], [0.4, 0.6], [0.6, 0.4]]], dtype=torch.double)
    args = (torch.tensor([[1, 0, 0]]), torch.tensor([[-1, 0, 1]]), torch.tensor([3]), p, q)
    coins = torch.tensor([[0.1, 0.65]])
    td = gsi.top_down_tree_verify(*args, rng_uniforms=coins)
    bu = gsi.bottom_up_traversal_verify(*args, rng_uniforms=coins)
    assert td.terminal_probs[0, 2].item() == pytest.approx(0.625)
    assert bu.terminal_probs[0, 2].item() == 1
    assert bu.emitted_tokens.tolist() == [[0, 0, 1]]
    assert td.emitted_tokens.tolist() == [[1, -1, -1]]


def test_monte_carlo_10000(gsi):
    gen = torch.Generator().manual_seed(2025)
    args, _, _, depth = trajectories([-1, 0, 0, 1, 2, 3, 4, 5, 6], draws=10_000, gen=gen)
    coins = torch.rand(10_000, 2, generator=gen, dtype=torch.double)
    td = gsi.top_down_tree_verify(*args, rng_uniforms=coins)
    bu = gsi.bottom_up_traversal_verify(*args, rng_uniforms=coins)
    first, second = bu.emitted_tokens[:, :2].unbind(1)
    early = second < 0
    second = second.clone()
    second[early] = torch.multinomial(transitions(4 + first[early]), 1, generator=gen).squeeze(1)
    empirical = torch.bincount(4 * first + second, minlength=16).double().view(4, 4) / len(first)
    exact = transitions(torch.tensor(1))[:, None] * transitions(torch.arange(4, 8))
    tv = (empirical - exact).abs().sum().item() / 2
    top, bottom = (r.accepted_drafts.double().mean().item() for r in (td, bu))
    expected = [(r.terminal_probs * depth).sum(-1).mean().item() for r in (td, bu)]
    print(
        f"TV(2)={tv:.6f}, accepted={top:.4f}->{bottom:.4f}, gain={bottom / top - 1:.3%}, conditional={expected}"
    )
    assert tv < 0.02
    assert bottom >= 1.06 * top
    assert expected[1] >= 1.06 * expected[0]


def identical(a, b):
    for field in fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        assert x.dtype == y.dtype and torch.equal(
            x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
        ), field.name


def test_greedy_ragged_and_padding(gsi):
    tokens = torch.tensor([[8, 1, 0, 2], [7, 1, -1, -1], [6, -1, -1, -1]])
    parents = torch.tensor([[-1, 0, 0, 2], [-1, 0, -1, -1], [-1, -1, -1, -1]])
    p = torch.tensor([[[0.5, 0.5, 0], [0.2, 0.2, 0.6], [0.1, 0.1, 0.8], [0.2, 0.7, 0.1]]]).expand(3, -1, -1)
    args = tokens, parents, torch.tensor([4, 2, 1]), p, p
    gen = torch.Generator().manual_seed(7)
    before = gen.get_state()
    exact = gsi.bottom_up_traversal_verify(*args, temperature=0, generator=gen)
    assert exact.emitted_tokens.tolist() == [[0, 2, 1, -1], [0, -1, -1, -1], [0, -1, -1, -1]]
    assert exact.path_nodes[0].tolist() == [0, 2, 3, 0]
    assert torch.equal(before, gen.get_state())
    identical(exact, gsi.top_down_tree_verify(*args, temperature=0))
    identical(
        exact,
        gsi.foresight_gsi_verify(*args, temperature=0, cfg=gsi.ForesightGSIConfig(4), phase="REPAIR_IMPL"),
    )


@pytest.mark.parametrize("beta,phase", [(0, "INITIAL_IMPL"), (5, "THINK"), (5, "OTHER")])
def test_exact_bypass(gsi, beta, phase):
    args, *_ = trajectories([-1, 0, 0, 1, 2])
    expected = gsi.bottom_up_traversal_verify(*args, generator=torch.Generator().manual_seed(321))
    cfg = gsi.ForesightGSIConfig(beta, active_phases=("THINK", "OTHER", "INITIAL_IMPL"))
    actual = gsi.foresight_gsi_verify(
        *args, cfg=cfg, phase=phase, generator=torch.Generator().manual_seed(321)
    )
    identical(expected, actual)


def test_invalid_tree_and_replacement(gsi):
    args, *_ = trajectories([-1, 0, 0])
    tokens, parents, lengths, p, q = args
    tokens[:, 2] = tokens[:, 1]
    with pytest.raises(ValueError, match="replacement"):
        gsi.bottom_up_traversal_verify(*args)
    with pytest.raises(ValueError, match="parent"):
        gsi.bottom_up_traversal_verify(tokens, parents + 1, lengths, p, q)
    with pytest.raises(ValueError, match="two children"):
        gsi.ForesightGSIConfig(min_fork_children=1)


def fork():
    tokens = torch.tensor([[3, 0, 1, 0, 0, 0, 0]])
    parents = torch.tensor([[-1, 0, 0, 1, 2, 3, 4]])
    clean = [0.97, 0.01, 0.01, 0.01]
    trap = [0.25] * 4
    p = torch.tensor(
        [[[0.49, 0.46, 0.03, 0.02], [0.01, 0.97, 0.01, 0.01], clean, trap, clean, trap, clean]],
        dtype=torch.double,
    )
    cosine = torch.tensor([[0.0, 0.0, 0.0, -1.0, 1.0, -1.0, 1.0]])
    return (tokens, parents, torch.tensor([7]), p, p), cosine


@pytest.mark.parametrize("phase", ["INITIAL_IMPL", "REPAIR_IMPL"])
def test_lookahead(gsi, phase):
    args, cosine = fork()
    cfg = gsi.ForesightGSIConfig(5)
    p = args[3]
    entropy = torch.special.entr(p).sum(-1)
    reward = gsi.compute_subtree_foresight_rewards(*args[:4], proto_cosine=cosine, cfg=cfg)
    a, b = (math.log(p[0, 0, i]) - 0.25 * entropy[0, i + 1].item() for i in range(2))
    future = math.log(0.97) - 0.25 * entropy[0, 4].item() + 0.5
    assert a > b
    assert reward[0, 1].item() == pytest.approx(a)
    assert reward[0, 2].item() == pytest.approx((b + 2 * future) / 3)
    coins = torch.tensor([[0.55, 0.10]])
    guided = gsi.foresight_gsi_verify(*args, cfg=cfg, phase=phase, proto_cosine=cosine, rng_uniforms=coins)
    branch_b = guided.terminal_probs[0, [2, 4, 6]].sum().item()
    expected = 0.95 / (1 + 0.49 / 0.46 * math.exp(5 * (a - (b + 2 * future) / 3)))
    print(phase, f"P(B): 0.460000 -> {branch_b:.6f}")
    assert branch_b == pytest.approx(expected)
    assert branch_b > 0.90
    assert guided.emitted_tokens[0, 0].item() == 1
    assert guided.terminal_probs[0, 0].item() == pytest.approx(0.05)
    assert guided.residual_probs[0, 0].tolist() == pytest.approx([0, 0, 0.6, 0.4])
    # Below the minimum arity the stochastic traversal itself is unchanged.
    inactive = gsi.foresight_gsi_verify(
        *args,
        cfg=gsi.ForesightGSIConfig(5, min_fork_children=3),
        phase=phase,
        proto_cosine=cosine,
        rng_uniforms=coins,
    )
    identical(inactive, gsi.bottom_up_traversal_verify(*args, rng_uniforms=coins))


def test_summary_and_local_features(gsi):
    logits = torch.zeros(3, 20, dtype=torch.float16)
    logits[0, :16] = 1
    logits[1, 1:] = -torch.inf
    logits[2] = -torch.inf
    hidden = torch.tensor([[3.0, 4.0], [-2.0, 0.0], [0.0, 0.0]])
    proto = torch.tensor([5.0, 0.0])
    entropy, cosine = gsi.compute_target_topk_entropy_and_proto_score(logits, hidden, proto)
    torch.testing.assert_close(entropy, torch.tensor([math.log(16), 0.0, 0.0]))
    torch.testing.assert_close(cosine, torch.tensor([0.6, -1.0, 0.0]))
    for h, c in ((None, proto), (hidden, None)):
        _, zero = gsi.compute_target_topk_entropy_and_proto_score(logits, h, c)
        assert not zero.any()
    words = torch.arange(96, dtype=torch.int32).reshape(3, 32).view(torch.float32)
    words[0, 5] = torch.nan
    before = words.view(torch.int32).clone()
    packed = gsi.pack_vp_summary_foresight_slots(words, entropy, cosine)
    assert packed.data_ptr() == words.data_ptr() and packed.nbytes == 3 * 32 * 4
    assert torch.equal(packed[:, :30].view(torch.int32), before[:, :30])
    assert torch.equal(packed[:, 30], entropy) and torch.equal(packed[:, 31], cosine)
    with pytest.raises(ValueError, match="32-word"):
        gsi.pack_vp_summary_foresight_slots(words[:, :-1], entropy, cosine)
    with pytest.raises(ValueError, match="reserved"):
        gsi.ForesightGSIConfig(vp_summary_entropy_slot=29)


def test_vp_guidance_and_stochastic_projection(gsi):
    args, cosine = fork()
    tokens, parents, lengths, p, q = args
    tree = SimpleNamespace(tokens=tokens, parents=parents, lengths=lengths)
    cfg = gsi.ForesightGSIConfig(5)
    entropy = torch.special.entr(p).sum(-1)
    stats = gsi.pack_vp_summary_foresight_slots(torch.zeros(1, 7, 32), entropy, cosine)
    gathered = stats.repeat(1, 1, 2).view(7, 64)
    logp = p[0, parents.clamp_min(0), tokens].log()
    stock = torch.tensor([[0, 1, 0, 2, 0, 1, 3]])
    coins = torch.full((1, 7), 0.25)
    for enabled, winner, expected in [(True, 0, 1), (False, 0, 0), (True, 2, 2)]:
        stock[0, 0] = winner
        out = gsi.guide_vp_samples(tree, stock, gathered, logp, coins, torch.tensor([enabled]), cfg)
        assert out.tolist() == [[expected, 1, 0, 2, 0, 1, 3]]
    out = gsi.traversal_vp_samples(
        tree, stock, p, q, coins[:, :2], torch.tensor([True]), cfg, "INITIAL_IMPL", gathered
    )
    assert out.tolist() == [[1, 1, 0, 2, 0, 1, 0]]
    exact = gsi.traversal_vp_samples(
        tree, stock, p, q, coins[:, :2], torch.tensor([True]), cfg, "THINK", gathered
    )
    assert exact.tolist() == [[0, 0, 0, 0, 0, 1, 3]]


def test_prepared_call_contract():
    # Inspect the callable interface without importing the optional serving stack.
    source = COMPONENTS / "litetree_solodspark.py"
    if not source.exists() and COMPONENTS == HERE:
        pytest.skip("standalone copy has no prepared verifier")
    body = ast.parse(source.read_text()).body
    verifier = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == "PreparedVPTreeVerifier")
    for name in ("__init__", "__call__"):
        args = next(n.args for n in verifier.body if isinstance(n, ast.FunctionDef) and n.name == name)
        defaults = {arg.arg: default for arg, default in zip(args.kwonlyargs, args.kw_defaults)}
        assert ast.literal_eval(defaults["foresight_beta"]) == 0.0
        assert ast.literal_eval(defaults["foresight_config"]) is None
    assert ast.literal_eval(defaults["phase"]) == "OTHER"
    words = next(
        n.value
        for n in body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_VP_SUMMARY_WORDS" for t in n.targets)
    )
    assert ast.literal_eval(words) == 32


def test_triton_cpu_traversal(gsi):
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction

    scores = torch.tensor([[0.0, -1.0, -2.0, 3.0, -1.0, 2.0, 4.0], [0.0, 1.0, -3.0, 1.0, 9.0, 8.0, 7.0]])
    parents = torch.tensor([[0, 0, 0, 1, 2, 3, 4], [0, 0, 1, 2, 0, 0, 0]])
    edge = torch.tensor([[False] + [True] * 6, [False] + [True] * 3 + [False] * 3])
    best = torch.full_like(scores, -torch.inf)
    fn = InterpretedFunction(gsi._foresight_gsi_reward_and_traverse_kernel.fn)
    fn[(2,)](scores, parents, edge, best, WIDTH=7, BLOCK=8)
    neg = -torch.inf
    expected = torch.tensor([[neg, 4 / 3, 1 / 3, 3.0, 1.5, 2.0, 4.0], [neg, 1.0, -1.0, 1.0, neg, neg, neg]])
    torch.testing.assert_close(best, expected)


@pytest.mark.parametrize("arch", [100, 120])
def test_triton_offline(gsi, arch):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    kernel = gsi._foresight_gsi_reward_and_traverse_kernel
    signature = {
        "Score": "*fp32",
        "Parent": "*i64",
        "Edge": "*i1",
        "Best": "*fp32",
        "WIDTH": "constexpr",
        "BLOCK": "constexpr",
    }
    src = ASTSource(kernel, signature, constexprs={"WIDTH": 7, "BLOCK": 8})
    # Explicit cross-compilation target, no CUDA driver initialization or launch.
    binary = triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_warps": 1})
    assert binary.asm["cubin"] and kernel.__name__ in binary.asm["ptx"]
