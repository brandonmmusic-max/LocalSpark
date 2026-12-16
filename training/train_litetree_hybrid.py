#!/usr/bin/env python3
"""LiteTree (`TreeHead`) + DSpark Markov Fusion trainer, step recorder, and Hyperflare PR #432 exporter.

Implements NVIDIA Model-Optimizer PR #3714 (`TreeHead`, path-probability weighted node CE loss,
exact best-first tree replay, SWA from epoch 2) extended with optional DSpark rank-256 Markov
transition fusion, plus a `/dev/shm`-backed draft-verify step recorder (supporting both greedy
and zero-bias Gumbel-max sample-and-match at `temperature=1.0, top_p=1.0`).

Export contract (`export_hyperflare_litetree`):
  - `<export_dir>/litetree/config.json`:
      `{"K": 20, "d_embed": 5120, "d_h": 5120, "depth": 15|31, "drop": 0.5, "drop_h": 0.1, "hid": 512, "m_h": 32, "r": 512}`
  - `<export_dir>/litetree/head.safetensors`:
      Strict 17-tensor FP32 state_dict matching `hyperflare-recipes` PR #432 `LiteTree.scores()`:
      `M.weight, T, Wh.weight, Wm.weight, Wu.weight, Wv.weight, bn, eq, g, gh, log_a,
       mlp.0.bias, mlp.0.weight, mlp.2.bias, mlp.2.weight, q.weight, w.weight`
  - `<export_dir>/litetree/markov_fusion.safetensors` (optional sidecar when `--fuse-dspark-markov`):
      `markov_embed.weight, markov_head.weight, markov_gate_logits`
  - Optional `<export_dir>/manifest.json` SHA-256 update matching PR #432 `solospec_config.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from dsv41_core import embedding_raw_sha256, file_sha256

NONE_FLOOR = 1e-6

# Exact PR #3714 TreeHead -> Hyperflare PR #432 17-tensor key mapping (Blueprint Section 5).
TREEHEAD_TO_HYPERFLARE_MAP: dict[str, str] = {
    "parent_hidden_mix.weight": "M.weight",
    "slot_table": "T",
    "hidden_proj.weight": "Wh.weight",
    "hidden_mlp_proj.weight": "Wm.weight",
    "parent_proj.weight": "Wu.weight",
    "cand_proj.weight": "Wv.weight",
    "none_bias": "bn",
    "repeat_bias": "eq",
    "parent_gain": "g",
    "hidden_gain": "gh",
    "lp_log_scale": "log_a",
    "mlp.0.bias": "mlp.0.bias",
    "mlp.0.weight": "mlp.0.weight",
    "mlp.2.bias": "mlp.2.bias",
    "mlp.2.weight": "mlp.2.weight",
    "neighbor_rank.weight": "q.weight",
    "token_prior.weight": "w.weight",
}


# ---------------------------------------------------------------------------
# Deterministic Tree Construction, Stock Scores, Gumbel S&M, and Exact Replay
# ---------------------------------------------------------------------------


def stock_scores(lp: torch.Tensor, stock_candidates: int) -> torch.Tensor:
    """Renormalized marginal log-probs over top `stock_candidates`, broadcast across parent slots.

    Args:
        lp: `[B, D, K]` drafter top-K log-probabilities.
    Returns:
        `[B, D, K + 1, K]` parent-independent transition log-probabilities.
    """
    bsz, depth, k = lp.shape
    c = min(int(stock_candidates), k)
    top = lp[..., :c].float()
    norm = top - torch.logsumexp(top, dim=-1, keepdim=True)
    row = torch.full((bsz, depth, k), float("-inf"), dtype=torch.float32, device=lp.device)
    row[..., :c] = norm
    return row.unsqueeze(-2).expand(bsz, depth, k + 1, k).contiguous()


def build_trees(
    scores: torch.Tensor,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact best-first heap tree builder over `[B, D, K + 1, K]` transition log-probs.

    Deterministic tie-break: `(-cum_log_prob, parent_insertion_order, candidate_rank)`.
    Returns `(rank [B, N], parent [B, N], depth [B, N])` int64 tensors (`-1` for unused/root rank).
    """
    bsz, depth_max, slots, k = scores.shape
    root_slot = k
    assert slots == k + 1
    sc_cpu = scores.detach().to(device="cpu", dtype=torch.float64).numpy()

    ranks = np.full((bsz, n_nodes), -1, dtype=np.int64)
    parents = np.full((bsz, n_nodes), -1, dtype=np.int64)
    depths = np.full((bsz, n_nodes), -1, dtype=np.int64)

    for b in range(bsz):
        depths[b, 0] = 0
        cum = [0.0]
        heap: list[tuple[float, int, int]] = []

        def offer(node_id: int, slot: int, base_cost: float) -> None:
            d = int(depths[b, node_id])
            if d >= depth_max:
                return
            row_sc = sc_cpu[b, d, slot]
            for c in range(k):
                val = float(row_sc[c])
                if math.isfinite(val) and val > -1e20:
                    heapq.heappush(heap, (base_cost - val, node_id, c))

        offer(0, root_slot, 0.0)
        count = 1
        while heap and count < n_nodes:
            cost, par, cand_rank = heapq.heappop(heap)
            ranks[b, count] = cand_rank
            parents[b, count] = par
            depths[b, count] = depths[b, par] + 1
            cum.append(-cost)
            offer(count, cand_rank, cost)
            count += 1

    dev = scores.device
    return (
        torch.from_numpy(ranks).to(dev),
        torch.from_numpy(parents).to(dev),
        torch.from_numpy(depths).to(dev),
    )


def node_tokens(
    ids: torch.Tensor,
    root: torch.Tensor,
    rank: torch.Tensor,
    depth: torch.Tensor,
) -> torch.Tensor:
    """Resolve tree node token IDs `[B, N]` from candidate lattice `ids [B, D, K]` and `root [B]`."""
    bsz, n_nodes = rank.shape
    device = ids.device
    b_idx = torch.arange(bsz, device=device)[:, None].expand(bsz, n_nodes)
    d_safe = (depth - 1).clamp(0, ids.shape[1] - 1)
    r_safe = rank.clamp(0, ids.shape[2] - 1)
    gathered = ids[b_idx, d_safe, r_safe]
    out = torch.full((bsz, n_nodes), -1, dtype=torch.long, device=device)
    out = torch.where(depth == 0, root[:, None].long(), out)
    out = torch.where((depth > 0) & (rank >= 0), gathered.long(), out)
    return out


def accepted_depth(
    tokens: torch.Tensor,
    parent: torch.Tensor,
    window: torch.Tensor,
    n_known: torch.Tensor,
) -> torch.Tensor:
    """Exact drafted tokens accepted `[B]` when replaying a tree against committed `window [B, D]`."""
    tok_np = tokens.detach().cpu().numpy()
    par_np = parent.detach().cpu().numpy()
    win_np = window.detach().cpu().numpy()
    nk_np = n_known.detach().cpu().numpy()
    bsz, n_nodes = tok_np.shape
    out = np.zeros(bsz, dtype=np.int64)

    for b in range(bsz):
        children: dict[tuple[int, int], int] = {}
        for t in range(1, n_nodes):
            p = int(par_np[b, t])
            tok = int(tok_np[b, t])
            if p >= 0 and tok >= 0:
                children.setdefault((p, tok), t)
        cur = 0
        acc = 0
        limit = int(nk_np[b])
        for d in range(limit):
            nxt = children.get((cur, int(win_np[b, d])))
            if nxt is None:
                break
            cur = nxt
            acc += 1
        out[b] = acc
    return torch.from_numpy(out).to(tokens.device)


@torch.no_grad()
def replay_acceptance(
    scores: torch.Tensor,
    ids: torch.Tensor,
    root: torch.Tensor,
    window: torch.Tensor,
    n_known: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    """Replay trees built from `scores [B, D, K + 1, K]` against committed `window [B, D]`."""
    rank, parent, depth = build_trees(scores.double(), n_nodes)
    return accepted_depth(node_tokens(ids, root, rank, depth), parent, window, n_known)


class GumbelSampleMatch:
    """Deterministic per-(seed, position) Gumbel-max sampler for lossless `T > 0` tree verification.

    At `temperature=0.0`, uses strict greedy `argmax`. At `temperature > 0` (e.g. DeepSeek-V4.1's
    recommended `temperature=1.0, top_p=1.0`), uses a deterministic per-position Gumbel draw so
    any two trees evaluating the same prefix commit the exact same single-token AR distribution.
    """

    def __init__(self, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0):
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)

    def cut_logprobs(self, logits: torch.Tensor) -> torch.Tensor:
        z = logits.float()
        if self.temperature <= 0.0:
            best = z.argmax(dim=-1, keepdim=True)
            out = torch.full_like(z, float("-inf"))
            out.scatter_(-1, best, 0.0)
            return out
        z = z / self.temperature
        if self.top_k > 0 and self.top_k < z.shape[-1]:
            kth = z.topk(self.top_k, dim=-1).values[..., -1:]
            z = z.masked_fill(z < kth, float("-inf"))
        if self.top_p < 1.0:
            s_val, s_idx = torch.sort(z, dim=-1, descending=True)
            probs = torch.softmax(s_val, dim=-1)
            cum = probs.cumsum(dim=-1)
            keep = torch.ones_like(cum, dtype=torch.bool)
            if cum.shape[-1] > 1:
                keep[..., 1:] = cum[..., :-1] < self.top_p
            s_val = s_val.masked_fill(~keep, float("-inf"))
            z = torch.full_like(z, float("-inf")).scatter(-1, s_idx, s_val)
        return F.log_softmax(z, dim=-1)

    def sample_at_position(self, logits: torch.Tensor, seed: int, position: int) -> tuple[int, torch.Tensor]:
        lp = self.cut_logprobs(logits)
        if self.temperature <= 0.0:
            return int(lp.argmax(dim=-1).item()), lp
        s = (int(seed) * 1000003 + int(position) * 9176) & 0x7FFFFFFF
        gen = torch.Generator(device=lp.device).manual_seed(s)
        u = torch.rand(lp.shape, generator=gen, device=lp.device, dtype=torch.float32).clamp(1e-7, 1.0 - 1e-7)
        gumbel = -torch.log(-torch.log(u))
        tok = int((lp + gumbel).argmax(dim=-1).item())
        return tok, lp


# ---------------------------------------------------------------------------
# Exact ModelOpt PR #3714 TreeHead + Optional DSpark Rank-256 Markov Fusion
# ---------------------------------------------------------------------------


def _rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def _rank_one_hot(tokens: torch.Tensor, row: torch.Tensor, k: int) -> torch.Tensor:
    """One-hot `[B, D, M, K + 1]` of the rank of `tokens [B, D, M]` in `row [B, D, K]`; `K` = absent."""
    eq = tokens[..., :, None] == row[..., None, :]
    has = eq.any(-1)
    rk = torch.where(has, eq.float().argmax(-1), torch.full_like(has, k, dtype=torch.long))
    return F.one_hot(rk, k + 1).float()


class DSparkMarkovFusionSidecar(nn.Module):
    """Optional rank-256 DSpark Markov transition bias fused into `TreeHead` candidate logits."""

    def __init__(self, vocab_size: int, depth: int, markov_rank: int = 256):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.depth = int(depth)
        self.markov_rank = int(markov_rank)
        self.markov_embed = nn.Embedding(self.vocab_size, self.markov_rank)
        self.markov_head = nn.Embedding(self.vocab_size, self.markov_rank)
        # Initialized negative so initial gate ~ 0.12 (near-zero init while keeping strong initial gradient flow).
        self.markov_gate_logits = nn.Parameter(torch.full((self.depth,), -2.0, dtype=torch.float32))

    @torch.no_grad()
    def load_from_dspark_weights(self, embed_w: torch.Tensor, head_w: torch.Tensor) -> None:
        self.markov_embed.weight.copy_(embed_w.float().to(self.markov_embed.weight.device))
        self.markov_head.weight.copy_(head_w.float().to(self.markov_head.weight.device))

    def forward(self, ptok: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Compute `[B, D, K + 1, K]` gated Markov transition bias `<embed[parent], head[cand]>`."""
        # Clamp any -1 padded token IDs safely to 0 (masked out downstream if unreachable).
        p_emb = self.markov_embed(ptok.clamp_min(0))  # [B, D, K+1, R]
        c_emb = self.markov_head(ids.clamp_min(0))    # [B, D, K, R]
        raw = torch.einsum("bjsr,bjcr->bjsc", p_emb.float(), c_emb.float())
        gate = torch.sigmoid(self.markov_gate_logits).view(1, self.depth, 1, 1)
        return gate * raw


class TreeHead(nn.Module):
    """Exact NVIDIA Model-Optimizer PR #3714 `TreeHead` with optional DSpark Markov Fusion.

    Matches `hyperflare-recipes` PR #432 `LiteTree.scores()` bit-for-bit when `markov_fusion` is None.
    """

    WIDE = ("token_prior", "cand_proj", "parent_proj", "hidden_proj")

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        depth: int,
        num_candidates: int = 20,
        rank: int = 512,
        mlp_dim: int = 512,
        mlp_layers: int = 1,
        hidden_features: int = 32,
        candidate_dropout: float = 0.5,
        hidden_dropout: float = 0.1,
        backend: str | None = "dsv41_solospec",
        fuse_dspark_markov: bool = False,
        vocab_size: int | None = None,
        markov_rank: int = 256,
    ):
        super().__init__()
        if depth < 1 or num_candidates < 2 or min(rank, mlp_dim, mlp_layers) < 1:
            raise ValueError("Needs depth >= 1, num_candidates >= 2, and positive sizes.")
        self.config = {
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "depth": depth,
            "num_candidates": num_candidates,
            "rank": rank,
            "mlp_dim": mlp_dim,
            "mlp_layers": mlp_layers,
            "hidden_features": hidden_features,
            "candidate_dropout": candidate_dropout,
            "hidden_dropout": hidden_dropout,
            "backend": backend,
            "fuse_dspark_markov": fuse_dspark_markov,
            "vocab_size": vocab_size,
            "markov_rank": markov_rank,
        }
        self.backend = backend
        k, slots = num_candidates, num_candidates + 1
        self.depth, self.num_candidates, self.rank = depth, k, rank
        self.embed_dim, self.hidden_dim = embed_dim, hidden_dim
        self.mlp_dim, self.hidden_features = mlp_dim, hidden_features
        self.candidate_dropout, self.hidden_dropout = candidate_dropout, hidden_dropout

        # Exact PR #3714 parameter creation order and zero-initialization.
        self.lp_log_scale = nn.Parameter(torch.zeros(depth))
        self.none_bias = nn.Parameter(torch.zeros(depth))
        self.slot_table = nn.Parameter(torch.zeros(depth, slots, k))
        self.token_prior = nn.Linear(embed_dim, 1, bias=False)
        nn.init.zeros_(self.token_prior.weight)
        self.neighbor_rank = nn.Linear(2 * (k + 1), 1, bias=False)
        nn.init.zeros_(self.neighbor_rank.weight)
        n_in = 2 * k + 1 + depth + slots + 1 + (k + 1) + hidden_features
        layers: list[nn.Module] = [nn.Linear(n_in, mlp_dim), nn.SiLU()]
        for _ in range(mlp_layers - 1):
            layers += [nn.Linear(mlp_dim, mlp_dim), nn.SiLU()]
        layers.append(nn.Linear(mlp_dim, k + 2))
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        self.mlp = nn.Sequential(*layers)
        self.cand_proj = nn.Linear(embed_dim, rank, bias=False)
        nn.init.zeros_(self.cand_proj.weight)
        self.parent_proj = nn.Linear(embed_dim, rank, bias=False)
        self.parent_gain = nn.Parameter(torch.ones(depth, rank))
        self.repeat_bias = nn.Parameter(torch.zeros(depth))
        self.hidden_proj = nn.Linear(hidden_dim, rank, bias=False)
        self.hidden_gain = nn.Parameter(torch.ones(depth, rank))
        self.hidden_mlp_proj = nn.Linear(rank, hidden_features, bias=False)
        self.parent_hidden_mix = nn.Linear(rank, rank, bias=False)
        nn.init.zeros_(self.parent_hidden_mix.weight)

        self.markov_fusion: DSparkMarkovFusionSidecar | None = None
        if fuse_dspark_markov:
            if vocab_size is None:
                raise ValueError("vocab_size is required when fuse_dspark_markov=True")
            self.markov_fusion = DSparkMarkovFusionSidecar(vocab_size, depth, markov_rank)

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        wide, decay, rest = [], [], []
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            if top in self.WIDE or (top == "markov_fusion" and p.dim() >= 2):
                wide.append(p)
            elif p.dim() >= 2 and top != "slot_table":
                decay.append(p)
            else:
                rest.append(p)
        return wide, decay, rest

    def _wide(self, linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return linear(x).float()
        return linear(x.float())

    @staticmethod
    def _ln(x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],))

    def forward(
        self,
        ids: torch.Tensor,
        lp: torch.Tensor,
        root: torch.Tensor,
        embed: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, depth, k = ids.shape
        slots, root_slot = k + 1, k
        if (depth, k) != (self.depth, self.num_candidates) or hidden.shape[:2] != (batch, depth):
            raise ValueError(f"Inputs of shape {tuple(ids.shape)} do not fit this head.")
        device = lp.device
        lp = lp.float()
        ec = _rms(embed[ids])
        if self.training and self.candidate_dropout > 0:
            ec = F.dropout(ec, self.candidate_dropout)
        mass = torch.logsumexp(lp, -1)
        none0 = torch.log(torch.clamp(-torch.expm1(torch.clamp(mass, max=0.0)), min=NONE_FLOOR))
        lp_prev = torch.cat([torch.zeros_like(lp[:, :1]), lp[:, :-1]], 1)
        depth_oh = torch.eye(depth, device=device).expand(batch, depth, depth)
        ctx = torch.cat([lp, lp_prev, none0[..., None], depth_oh], -1)
        pad = torch.full_like(ids[:, :1], -1)
        nxt = torch.cat([ids[:, 1:], pad.expand(batch, 1, k)], 1)
        prv = torch.cat([pad.expand(batch, 1, k), ids[:, :-1]], 1)
        cf = torch.cat([_rank_one_hot(ids, nxt, k), _rank_one_hot(ids, prv, k)], -1)
        hp = self._ln(self._wide(self.hidden_proj, _rms(hidden)))
        if self.training and self.hidden_dropout > 0:
            hp = F.dropout(hp, self.hidden_dropout)
        hm = self.hidden_mlp_proj(hp)
        ptok = torch.full((batch, depth, slots), -1, dtype=ids.dtype, device=device)
        ptok[:, 0, :] = root[:, None]
        ptok[:, 1:, :k] = ids[:, :-1]
        ptok[:, 1:, root_slot] = root[:, None]
        slot_oh = torch.eye(slots, device=device).expand(batch, depth, slots, slots)
        plp = torch.zeros(batch, depth, slots, device=device)
        plp[:, 1:, :k] = lp[:, :-1, :]
        feats = torch.cat(
            [
                ctx[:, :, None, :].expand(batch, depth, slots, ctx.shape[-1]),
                slot_oh,
                plp[..., None],
                _rank_one_hot(ptok, ids, k),
                hm[:, :, None, :].expand(batch, depth, slots, hm.shape[-1]),
            ],
            -1,
        )
        o = self.mlp(feats)
        bias_c, bias_none, t = o[..., :k], o[..., k], o[..., k + 1]
        temp = torch.exp(self.lp_log_scale[None, :, None] + t)
        z = temp[..., None] * lp[:, :, None, :] + bias_c + self.slot_table[None]
        z = z + self._wide(self.token_prior, ec)[..., 0][:, :, None, :]
        z = z + self.neighbor_rank(cf)[..., 0][:, :, None, :]
        z = z + self.repeat_bias[None, :, None, None] * (ptok[..., None] == ids[:, :, None, :])
        v = self._wide(self.cand_proj, ec)
        uc = self._ln(self._wide(self.parent_proj, ec))
        ur = self._ln(self._wide(self.parent_proj, _rms(embed[root])))
        u = ur[:, None, None, :].expand(batch, depth, slots, ur.shape[-1]).clone()
        u[:, 1:, :k, :] = uc[:, :-1]
        q = u * self.parent_gain[None, :, None, :]
        q = q + u * self.parent_hidden_mix(hp)[:, :, None, :]
        q = q + (self.hidden_gain[None] * hp)[:, :, None, :]
        z = z + torch.einsum("bjsr,bjcr->bjsc", q, v) / math.sqrt(self.rank)
        if self.markov_fusion is not None:
            z = z + self.markov_fusion(ptok, ids)
        zn = none0[:, :, None] + self.none_bias[None, :, None] + bias_none
        full = torch.log_softmax(torch.cat([z, zn[..., None]], -1), -1)
        return full[..., :k], full[..., k]

    def save(self, path: str | Path) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, str(path))

    @classmethod
    def load(cls, path: str | Path, device=None) -> "TreeHead":
        saved = torch.load(str(path), map_location="cpu", weights_only=True)
        head = cls(**saved["config"])
        head.load_state_dict(saved["state_dict"])
        return head.to(device).eval()


# ---------------------------------------------------------------------------
# Path-Probability Weighted Targets, Loss, Step Loader, SWA, and Training Loop
# ---------------------------------------------------------------------------


def node_targets(ids, tree_tokens, tree_parents, node_ids, node_logprobs):
    """Exact PR #3714 path-probability weighted node targets over `[n, N]` recorded trees."""
    n, depth, k = ids.shape
    width = tree_tokens.shape[1]
    steps = np.arange(n)
    logp = np.where(np.isfinite(node_logprobs), node_logprobs, -np.inf).astype(np.float64)

    def prob_of(nodes, tokens):
        at, lps = node_ids[steps, nodes, None, :], logp[steps, nodes, None, :]
        hit = (tokens[:, :, None] == at) & (at >= 0)
        return (hit * np.exp(lps)).sum(-1)

    node_depth = np.full((n, width), -1)
    node_depth[:, 0] = 0
    path_prob = np.zeros((n, width))
    path_prob[:, 0] = 1.0
    row = np.full((n, width), -1, np.int64)
    slot = np.full((n, width), -1, np.int64)
    q = np.zeros((n, width, k + 1), np.float32)

    for t in range(width):
        if t:
            par = tree_parents[:, t]
            ok = par >= 0
            p = np.clip(par, 0, width - 1)
            node_depth[:, t] = np.where(ok, node_depth[steps, p] + 1, -1)
            step_p = prob_of(p, tree_tokens[:, t, None])[:, 0]
            path_prob[:, t] = np.where(ok, path_prob[steps, p] * step_p, 0.0)
            own = ids[steps, np.clip(node_depth[:, t] - 1, 0, depth - 1)] == tree_tokens[:, t, None]
            s = np.where(own.any(-1), own.argmax(-1), -1)
        else:
            s = np.full(n, k)
        d = node_depth[:, t]
        target = (d >= 0) & (d < depth) & (s >= 0)
        cand = prob_of(np.full(n, t), ids[steps, np.clip(d, 0, depth - 1)])
        q[:, t, :k] = np.where(target[:, None], cand, 0.0)
        q[:, t, k] = np.where(target, np.clip(1.0 - cand.sum(-1), 0.0, 1.0), 0.0)
        row[:, t] = np.where(target, d, -1)
        slot[:, t] = np.where(target, s, -1)
    w = np.where(row >= 0, path_prob, 0.0).astype(np.float32)
    return row, slot, q, w


def node_loss(scores, none, row, slot, q, w):
    """Weighted cross-entropy over `K + 1` outcomes (`K` candidates + `none`)."""
    full = torch.cat([scores, none[..., None]], -1)
    ok = row >= 0
    b = torch.arange(len(row), device=row.device)[:, None].expand_as(row)
    pred = full[b, row.clamp(min=0), slot.clamp(min=0)]
    ce = -(q * pred).sum(-1)
    ent = torch.where(q > 0, q * torch.log(q.clamp(min=1e-30)), torch.zeros_like(q)).sum(-1)
    w = w * ok
    total = w.sum().clamp(min=1e-12)
    return (ce * w).sum() / total, ((ce + ent) * w).sum() / total, float(w.sum())


def _bf16_to_u16_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy()


def _u16_np_to_bf16(bits: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(bits).view(np.int16)).view(torch.bfloat16)


class TreeStepRecorder:
    """Writes recorded draft-verify steps into `/dev/shm` matching ModelOpt PR #3714 shard layout."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        rank: int = 0,
        tree_nodes: int = 16,
        tree_stock_candidates: int = 6,
        backend: str = "dsv41_solospec",
        tree_head: str | None = None,
        shard_size: int = 4096,
    ):
        self.root = Path(output_dir)
        self.shard_dir = self.root / f"steps_{rank:05d}"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.manifest = {
            "backend": backend,
            "tree_nodes": int(tree_nodes),
            "tree_stock_candidates": int(tree_stock_candidates),
            "tree_head": tree_head,
        }
        (self.shard_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        self.requests: list[dict[str, Any]] = []
        self._buf: list[dict[str, np.ndarray]] = []
        self._hid_buf: list[np.ndarray] = []
        self._part = 0

    def save_embeddings(self, embedding: torch.Tensor) -> None:
        torch.save(embedding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(), self.root / "input_embeddings.pt")

    def add_request(self, group: str) -> int:
        req_id = len(self.requests)
        self.requests.append({"group": group})
        return req_id

    def add_step(
        self,
        *,
        request_id: int,
        root: int,
        draft_ids: np.ndarray,
        draft_logprobs: np.ndarray,
        hidden_bf16: torch.Tensor,
        tree_tokens: np.ndarray,
        tree_parents: np.ndarray,
        node_ids: np.ndarray,
        node_logprobs: np.ndarray,
        window: np.ndarray,
        n_known: int,
        accepted: int,
    ) -> None:
        self._buf.append(
            {
                "request": np.int64(request_id),
                "root": np.int64(root),
                "draft_ids": np.asarray(draft_ids, dtype=np.int32),
                "draft_logprobs": np.asarray(draft_logprobs, dtype=np.float32),
                "tree_tokens": np.asarray(tree_tokens, dtype=np.int32),
                "tree_parents": np.asarray(tree_parents, dtype=np.int32),
                "node_ids": np.asarray(node_ids, dtype=np.int32),
                "node_logprobs": np.asarray(node_logprobs, dtype=np.float32),
                "window": np.asarray(window, dtype=np.int32),
                "n_known": np.int64(n_known),
                "accepted": np.int64(accepted),
            }
        )
        self._hid_buf.append(_bf16_to_u16_np(hidden_bf16))
        if len(self._buf) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        keys = self._buf[0].keys()
        stacked = {k: np.stack([row[k] for row in self._buf], axis=0) for k in keys}
        stem = f"steps_{self._part:05d}"
        np.savez(self.shard_dir / f"{stem}.npz", **stacked)
        np.save(self.shard_dir / f"{stem}_hidden.npy", np.stack(self._hid_buf, axis=0))
        self._buf.clear()
        self._hid_buf.clear()
        self._part += 1

    def close(self) -> None:
        self.flush()
        with (self.shard_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
            for r in self.requests:
                f.write(json.dumps(r) + "\n")


def load_tree_steps(dirs: list[str | Path], num_candidates: int) -> dict[str, np.ndarray]:
    """Load recorded step shards into head inputs, path-weighted targets, and replay windows."""
    parts, hidden, groups = [], [], []
    for d in map(Path, dirs):
        requests = [json.loads(line) for line in (d / "requests.jsonl").open(encoding="utf-8") if line.strip()]
        names = [str(r.get("group", f"{d}:{i}")) for i, r in enumerate(requests)]
        for path in sorted(d.glob("steps_*[0-9].npz")):
            with np.load(path) as z:
                parts.append({key: z[key] for key in z.files})
            hidden.append(np.load(path.with_name(f"{path.stem}_hidden.npy"), mmap_mode="r"))
            groups.append(np.asarray(names)[parts[-1]["request"]])
    if not parts:
        raise FileNotFoundError(f"No recorded steps in {list(dirs)}.")
    steps = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if steps["draft_ids"].shape[-1] < num_candidates:
        raise ValueError(f"Steps hold {steps['draft_ids'].shape[-1]} candidates < {num_candidates}.")
    ids = steps["draft_ids"][..., :num_candidates].astype(np.int64)
    row, slot, q, w = node_targets(
        ids, steps["tree_tokens"], steps["tree_parents"], steps["node_ids"], steps["node_logprobs"]
    )
    return {
        "ids": ids,
        "lp": steps["draft_logprobs"][..., :num_candidates].astype(np.float32),
        "root": steps["root"].astype(np.int64),
        "hidden": np.concatenate(hidden),
        "row": row,
        "slot": slot,
        "q": q,
        "w": w,
        "window": steps["window"].astype(np.int64),
        "n_known": steps["n_known"].astype(np.int64),
        "accepted": steps["accepted"].astype(np.int64),
        "tree_tokens": steps["tree_tokens"].astype(np.int64),
        "tree_parents": steps["tree_parents"].astype(np.int64),
        "group": np.concatenate(groups),
    }


class _Steps:
    def __init__(self, data: dict[str, np.ndarray], index: np.ndarray, device: torch.device):
        self.n = len(index)

        def take(key):
            return torch.as_tensor(data[key][index], device=device)

        self.ids, self.lp, self.root = take("ids"), take("lp"), take("root")
        self.row, self.slot, self.q, self.w = take("row"), take("slot"), take("q"), take("w")
        self.window, self.n_known = take("window"), take("n_known")
        self.hidden = _u16_np_to_bf16(data["hidden"][index]).to(device)

    def scores(self, head: TreeHead, b, embed: torch.Tensor):
        return head(self.ids[b], self.lp[b], self.root[b], embed, self.hidden[b])


class _SWA:
    """Uniform average of epoch-end weights starting at epoch 2."""

    def __init__(self, model: nn.Module):
        self.params = list(model.parameters())
        self.mean: list[torch.Tensor] | None = None
        self.n = 0

    def end_epoch(self, epoch: int) -> None:
        if epoch < 2:
            return
        with torch.no_grad():
            if self.mean is None:
                self.mean = [p.detach().clone() for p in self.params]
                self.n = 1
            else:
                self.n += 1
                for m, p in zip(self.mean, self.params):
                    m.add_(p.detach() - m, alpha=1.0 / self.n)

    @contextmanager
    def swapped(self):
        if self.mean is None:
            yield
            return
        raw = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, m in zip(self.params, self.mean):
                p.copy_(m)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, r in zip(self.params, raw):
                    p.copy_(r)


def _lr_factor(step: int, total: int, warmup: int, floor: float = 0.05) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))


def _validation_split(groups: np.ndarray, fraction: float, salt: str) -> np.ndarray:
    picked = {}
    for g in np.unique(groups):
        digest = hashlib.sha256(f"{salt}:{g}".encode()).digest()
        picked[g] = int.from_bytes(digest[:8], "big") / 2**64 < fraction
    mask = np.array([picked[g] for g in groups], dtype=bool)
    # Guarantee at least one train and one val group in tiny synthetic tests.
    if not mask.any() or mask.all():
        uniq = np.unique(groups)
        mask = np.isin(groups, uniq[: max(1, len(uniq) // 5)])
    return mask


def train_tree_head(
    head: TreeHead,
    data: dict[str, np.ndarray],
    train_index: np.ndarray,
    val_index: np.ndarray,
    embed: torch.Tensor,
    *,
    n_nodes: int = 16,
    stock_candidates: int = 6,
    epochs: int = 90,
    patience: int = 30,
    batch_size: int = 256,
    eval_batch_size: int = 1024,
    lr: float = 3e-4,
    lr_wide: float = 6e-5,
    weight_decay: float = 0.03,
    warmup: int = 500,
    seed: int = 0,
    log=print,
) -> dict[str, Any]:
    """Train `TreeHead` with AdamW, warmup + cosine to 5%, SWA from epoch 2, and exact replay selection."""
    device = embed.device
    window_known = data["n_known"][val_index] == data["window"].shape[1]
    val_index = val_index[window_known]
    train_index = train_index[(data["row"][train_index] >= 0).any(1)]
    if not len(train_index) or not len(val_index):
        raise ValueError(f"{len(train_index)} training and {len(val_index)} validation steps.")
    train, val = _Steps(data, train_index, device), _Steps(data, val_index, device)

    @torch.no_grad()
    def evaluate(scores_of):
        accepted, loss, weight = [], 0.0, 0.0
        for s in range(0, val.n, eval_batch_size):
            b = slice(s, s + eval_batch_size)
            scores, none = scores_of(b)
            if none is not None:
                _, kl, w = node_loss(scores, none, val.row[b], val.slot[b], val.q[b], val.w[b])
                loss, weight = loss + float(kl) * w, weight + w
            accepted.append(
                replay_acceptance(scores, val.ids[b], val.root[b], val.window[b], val.n_known[b], n_nodes)
            )
        return 1.0 + torch.cat(accepted).double().mean().item(), loss / max(weight, 1e-12)

    def head_scores(b):
        head.eval()
        old = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return val.scores(head, b, embed)
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = old
            head.train()

    stock_al, _ = evaluate(lambda b: (stock_scores(val.lp[b], stock_candidates), None))
    wide, decay, rest = head.param_groups()
    groups = [
        {"params": wide, "weight_decay": weight_decay, "base_lr": lr_wide},
        {"params": decay, "weight_decay": weight_decay, "base_lr": lr},
        {"params": rest, "weight_decay": 0.0, "base_lr": lr},
    ]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=(0.9, 0.98))
    swa = _SWA(head)
    per_epoch = math.ceil(train.n / batch_size)
    total = epochs * per_epoch
    init_al, init_kl = evaluate(head_scores)
    history: dict[str, Any] = {
        "train_steps": train.n,
        "val_steps": val.n,
        "stock_al": stock_al,
        "curve": [{"epoch": 0, "val_al": init_al, "val_kl": init_kl}],
    }
    best = {"epoch": 0, "val_al": init_al}
    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    log(f"stock AL {stock_al:.4f}; init AL {init_al:.4f} KL {init_kl:.4f}; {train.n} train steps")
    generator = torch.Generator().manual_seed(seed)
    step = 0
    head.train()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            perm = torch.randperm(train.n, generator=generator)
            train_kl = train_weight = 0.0
            skipped = 0
            for s in range(0, train.n, batch_size):
                b = perm[s : s + batch_size].to(device)
                factor = _lr_factor(step, total, warmup)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * factor
                scores, none = train.scores(head, b, embed)
                loss, kl, w = node_loss(scores, none, train.row[b], train.slot[b], train.q[b], train.w[b])
                opt.zero_grad(set_to_none=True)
                step += 1
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                train_kl, train_weight = train_kl + float(kl.detach()) * w, train_weight + w
            if skipped == per_epoch:
                raise RuntimeError(f"Every batch of epoch {epoch} had a non-finite loss.")
            swa.end_epoch(epoch)
            with swa.swapped():
                val_al, val_kl = evaluate(head_scores)
                if val_al > best["val_al"]:
                    best = {"epoch": epoch, "val_al": val_al}
                    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            history["curve"].append(
                {
                    "epoch": epoch,
                    "train_kl": train_kl / max(train_weight, 1e-12),
                    "val_al": val_al,
                    "val_kl": val_kl,
                    "skipped_steps": skipped,
                    "seconds": round(time.time() - t0, 3),
                }
            )
            log(
                f"epoch {epoch}: train KL {history['curve'][-1]['train_kl']:.4f}, "
                f"val KL {val_kl:.4f}, val AL {val_al:.4f} "
                f"(best {best['val_al']:.4f} at epoch {best['epoch']})"
            )
            if epoch - best["epoch"] >= patience:
                history["stop"] = f"no better validation AL in {patience} epochs"
                break
        else:
            history["stop"] = f"{epochs} epochs"
    finally:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    head.load_state_dict(best_state)
    history["best"] = best
    return history


# ---------------------------------------------------------------------------
# Strict 17-Tensor Hyperflare PR #432 Export (+ Optional Markov Fusion Sidecar)
# ---------------------------------------------------------------------------


def export_hyperflare_litetree(
    head: TreeHead,
    export_dir: str | Path,
    *,
    target_embedding: torch.Tensor | None = None,
    update_manifest: bool = True,
) -> dict[str, Any]:
    """Export strict 17-tensor FP32 `litetree/head.safetensors` + `litetree/config.json` (PR #432).

    If `head.markov_fusion` is active, also saves `litetree/markov_fusion.safetensors` as an
    optional sidecar without adding any non-standard key to `head.safetensors`.
    """
    root = Path(export_dir)
    lt_dir = root / "litetree"
    lt_dir.mkdir(parents=True, exist_ok=True)

    sd = head.state_dict()
    exported: dict[str, torch.Tensor] = {}
    for src_key, dst_key in TREEHEAD_TO_HYPERFLARE_MAP.items():
        if src_key not in sd:
            raise KeyError(f"TreeHead missing required export tensor {src_key!r}")
        t = sd[src_key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite values in TreeHead tensor {src_key!r}")
        exported[dst_key] = t

    k = head.num_candidates
    d = head.depth
    r = head.rank
    m_h = head.hidden_features
    hid = head.mlp_dim
    in_dim = 2 * k + 1 + d + (k + 1) + 1 + (k + 1) + m_h
    expected_shapes = {
        "M.weight": (r, r),
        "T": (d, k + 1, k),
        "Wh.weight": (r, head.hidden_dim),
        "Wm.weight": (m_h, r),
        "Wu.weight": (r, head.embed_dim),
        "Wv.weight": (r, head.embed_dim),
        "bn": (d,),
        "eq": (d,),
        "g": (d, r),
        "gh": (d, r),
        "log_a": (d,),
        "mlp.0.bias": (hid,),
        "mlp.0.weight": (hid, in_dim),
        "mlp.2.bias": (k + 2,),
        "mlp.2.weight": (k + 2, hid),
        "q.weight": (1, 2 * (k + 1)),
        "w.weight": (1, head.embed_dim),
    }
    assert len(exported) == 17 and set(exported.keys()) == set(expected_shapes.keys())
    for name, shp in expected_shapes.items():
        if tuple(exported[name].shape) != shp:
            raise ValueError(f"Shape mismatch for {name}: got {tuple(exported[name].shape)}, expected {shp}")

    head_path = lt_dir / "head.safetensors"
    save_file(exported, str(head_path))

    lt_cfg = {
        "K": k,
        "d_embed": head.embed_dim,
        "d_h": head.hidden_dim,
        "depth": d,
        "drop": head.candidate_dropout,
        "drop_h": head.hidden_dropout,
        "hid": hid,
        "m_h": m_h,
        "r": r,
    }
    cfg_path = lt_dir / "config.json"
    cfg_path.write_text(json.dumps(lt_cfg, indent=2, sort_keys=True), encoding="utf-8")

    summary: dict[str, Any] = {
        "config": "litetree/config.json",
        "weights": "litetree/head.safetensors",
        "dtype": "float32",
        "tensors": 17,
        "parameters": sum(t.numel() for t in exported.values()),
        "state_dict": "named parameters, strict loading",
        "sha256": {
            "litetree/config.json": file_sha256(cfg_path),
            "litetree/head.safetensors": file_sha256(head_path),
        },
    }

    if head.markov_fusion is not None:
        sidecar = {
            "markov_embed.weight": head.markov_fusion.markov_embed.weight.detach().float().cpu().contiguous(),
            "markov_head.weight": head.markov_fusion.markov_head.weight.detach().float().cpu().contiguous(),
            "markov_gate_logits": head.markov_fusion.markov_gate_logits.detach().float().cpu().contiguous(),
        }
        sc_path = lt_dir / "markov_fusion.safetensors"
        save_file(sidecar, str(sc_path))
        summary["markov_fusion"] = {
            "weights": "litetree/markov_fusion.safetensors",
            "rank": head.markov_fusion.markov_rank,
            "sha256": file_sha256(sc_path),
        }

    manifest_path = root / "manifest.json"
    if update_manifest and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["litetree"] = {
            "config": "litetree/config.json",
            "weights": "litetree/head.safetensors",
            "dtype": "float32",
            "tensors": 17,
            "parameters": summary["parameters"],
            "state_dict": "named parameters, strict loading",
        }
        manifest.setdefault("files_sha256", {}).update(summary["sha256"])
        if target_embedding is not None and "embedding" not in manifest:
            manifest["embedding"] = {
                "source": "base_model",
                "safetensors_key": "embed.weight",
                "dtype": "BF16",
                "shape": list(target_embedding.shape),
                "raw_tensor_sha256": embedding_raw_sha256(target_embedding),
            }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return summary


# ---------------------------------------------------------------------------
# Live Step Recorder Against DeepSeek-V4.1 Model (Stage 1 or Stage 2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def record_tree_steps_from_model(
    model,
    prompts: list[tuple[str, list[int]]],
    output_dir: str | Path,
    *,
    drafter_kind: str = "stage2_onepass",
    n_nodes: int = 8,
    candidates: int = 20,
    stock_candidates: int = 6,
    record_topk: int = 64,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_p: float = 1.0,
    draft_routing_mode: str = "verifier_pool",
    draft_topk: int = 6,
    carry_topk: int = 8,
    block_len: int = 0,
    use_carry: bool = True,
    seed: int = 1234,
) -> Path:
    """Record draft-verify tree steps from a Stage 1 or Stage 2 `DSV41Model` using incremental KV caching."""
    from eval_localspark_al import (
        IncrementalDSV41Runner,
        build_draft_carry_tape,
        build_markov_coupled_candidate_lattice,
        tp_broadcast_obj,
        update_hybrid_tree_carry,
    )
    from fp4_fp8_frozen_autograd import set_module_lora_enabled

    mesh = model.mesh
    device = mesh.device
    cfg = model.cfg
    vocab = cfg.vocab_size
    rec_k = min(max(candidates, record_topk), vocab - 1)
    sampler = GumbelSampleMatch(temperature=temperature, top_p=top_p)
    runner = IncrementalDSV41Runner(model)
    has_tap = (
        drafter_kind == "stage1_dspark"
        and len(model.mtp) > 0
        and getattr(model.mtp[-1], "global_kv_tap", None) is not None
    )

    # Collective full_weight() must execute on every TP rank before rank 0 writes disk.
    full_emb = model.embed.full_weight()
    recorder = (
        TreeStepRecorder(
            output_dir,
            rank=mesh.dp_rank,
            tree_nodes=n_nodes,
            tree_stock_candidates=stock_candidates,
            backend=drafter_kind,
        )
        if mesh.is_tp_main
        else None
    )
    if mesh.is_main and recorder is not None:
        recorder.save_embeddings(full_emb)
    del full_emb

    mask_id = cfg.dspark_noise_token_id if drafter_kind == "stage1_dspark" else cfg.solospec_mask_token_id
    eos_id = cfg.eos_token_id
    if drafter_kind == "stage1_dspark":
        draft_block_len = int(block_len) if block_len > 0 else max(n_nodes - 1, n_nodes)
        depth = min(n_nodes - 1, draft_block_len)
    else:
        depth = n_nodes - 1
        draft_block_len = depth
    t0 = time.perf_counter()
    total_steps = 0
    total_accepted = 0

    for p_idx, (group_id, prompt_ids) in enumerate(prompts):
        req_id = recorder.add_request(group_id) if recorder is not None else -1
        state = runner.prefill(prompt_ids)
        req_seed = int(seed) + int(p_idx) * 100003
        if mesh.is_tp_main:
            root_tok, _ = sampler.sample_at_position(state.prefill_last_logits, req_seed, state.seq_len)
        else:
            root_tok = 0
        root_tok = int(tp_broadcast_obj(mesh, root_tok))

        # Generate up to `max_new_tokens + depth` so every recorded step gets exact `depth`-token future window
        # with zero extra verifier rollout passes (exact sample-and-match preserves the AR trajectory).
        generated_stream: list[int] = []
        pending_steps: list[dict[str, Any]] = []
        carry: tuple[torch.Tensor, torch.Tensor] | None = None
        use_lora_in_draft = len(model.lora_modules()) > 0

        while len(generated_stream) < max_new_tokens + depth and root_tok != eos_id:
            if state.seq_len + n_nodes + 4 >= cfg.max_seq_len:
                break
            anchor = state.seq_len
            record_this = len(generated_stream) < max_new_tokens

            if drafter_kind == "stage1_dspark":
                set_module_lora_enabled(model, use_lora_in_draft)
                win_len = min(cfg.window_size, anchor)
                main_win = state.target_taps[:, anchor - win_len : anchor]
                main_pos = torch.arange(anchor - win_len, anchor, dtype=torch.long, device=device).unsqueeze(0)
                main_valid = torch.ones(1, win_len, dtype=torch.bool, device=device)
                if carry is None:
                    blk_ids = torch.full((1, draft_block_len), mask_id, dtype=torch.long, device=device)
                    blk_ids[0, 0] = root_tok
                    blk_embeds = model.embed(blk_ids)
                else:
                    c_ids, c_probs = carry
                    blk_embeds = model.soft_embed(c_ids.unsqueeze(0).to(device), c_probs.unsqueeze(0).to(device))
                blk_pos = torch.arange(anchor, anchor + draft_block_len, dtype=torch.long, device=device).unsqueeze(0)
                blk_valid = torch.ones(1, draft_block_len, dtype=torch.bool, device=device)

                global_kv = global_kv_valid = None
                if has_tap and cfg.kv_source_layers and cfg.index_source_layers:
                    kv_src = int(cfg.kv_source_layers[-1])
                    idx_src = int(cfg.index_source_layers[-1])
                    src_comp = state.compress_kv.get(kv_src)
                    tk_row = state.last_prefix_topk.get(idx_src)
                    if src_comp is not None and tk_row is not None and src_comp.size(1) > 0 and tk_row.size(-1) > 0:
                        sel = tk_row.to(device).long()
                        valid_g = (sel >= 0) & (sel < src_comp.size(1))
                        global_kv = src_comp[0, sel.clamp(0, src_comp.size(1) - 1)]
                        global_kv_valid = valid_g

                _, normed_h = model.forward_dspark_mtp(
                    main_win,
                    main_pos,
                    main_valid,
                    blk_embeds,
                    blk_pos,
                    blk_valid,
                    global_kv=global_kv,
                    global_kv_valid=global_kv_valid,
                    use_checkpointing=False,
                )
                draft_h = normed_h[0, :depth]  # [D, H]
                draft_logits_full = model.head(normed_h)[0].float()  # [draft_block_len, V]
                draft_logits_full[:, mask_id] = float("-inf")
                draft_logits = draft_logits_full[:depth]
            else:
                # Stage 2 One-Pass standalone draft probe at current anchor via single-pass incremental runner.
                d_ids = torch.full((1, depth), mask_id, dtype=torch.long, device=device)
                d_embeds = model.embed(d_ids)
                d_positions = [anchor + 1 + j for j in range(depth)]
                probe = runner.forward_tree_step(
                    state,
                    [root_tok],
                    [-1],
                    onepass_draft_embeds=d_embeds,
                    onepass_d_positions=d_positions,
                    onepass_d_visible_v=[0],
                    onepass_draft_routing_mode=draft_routing_mode,
                    onepass_draft_topk=draft_topk,
                )
                assert probe.d_hidden is not None and probe.d_logits is not None
                draft_h = probe.d_hidden  # [D, H]
                draft_logits = probe.d_logits.float()  # [D, V]
                draft_logits[:, mask_id] = float("-inf")
                draft_logits_full = draft_logits

            exact_mk_scores: torch.Tensor | None = None
            if drafter_kind == "stage1_dspark":
                d_ids_top, d_lp, exact_mk_scores = build_markov_coupled_candidate_lattice(
                    model,
                    draft_logits,
                    root_tok,
                    num_candidates=rec_k,
                    temperature=temperature,
                    top_p=top_p,
                    noise_id=mask_id,
                    compute_exact_scores=True,
                    score_k=candidates,
                )
            else:
                d_ids_top = d_lp = None

            if mesh.is_tp_main:
                if drafter_kind != "stage1_dspark":
                    draft_lp_all = F.log_softmax(draft_logits, dim=-1)
                    d_lp, d_ids_top = draft_lp_all.topk(rec_k, dim=-1)  # [D, rec_k]
                assert d_lp is not None and d_ids_top is not None
                if exact_mk_scores is not None:
                    sc = exact_mk_scores.unsqueeze(0)
                else:
                    sc = stock_scores(d_lp[:, :candidates].unsqueeze(0), stock_candidates)
                rk, par, dep = build_trees(sc.double(), n_nodes)
                t_toks_t = node_tokens(
                    d_ids_top[:, :candidates].unsqueeze(0),
                    torch.tensor([root_tok], dtype=torch.long, device=device),
                    rk,
                    dep,
                )[0]
                t_toks_list = [int(x) for x in t_toks_t.tolist()]
                t_par_list = [int(x) for x in par[0].tolist()]
                t_dep_list = [int(x) for x in dep[0].tolist()]
                tree_pkt = (t_toks_list, t_par_list, t_dep_list)
            else:
                tree_pkt = None
            t_toks_list, t_par_list, t_dep_list = tp_broadcast_obj(mesh, tree_pkt)

            # Single-pass incremental KV-cached tree verification over all `n_nodes` tree nodes!
            trace = runner.forward_tree_step(state, t_toks_list, t_par_list)

            if mesh.is_tp_main:
                n_ids_arr = np.full((n_nodes, rec_k), -1, dtype=np.int32)
                n_lp_arr = np.full((n_nodes, rec_k), float("-inf"), dtype=np.float32)
                node_samples = [-1] * n_nodes
                for t in range(n_nodes):
                    if t > 0 and t_par_list[t] < 0:
                        continue
                    next_pos = anchor + t_dep_list[t] + 1
                    samp_tok, cut_lp = sampler.sample_at_position(trace.v_logits[t], req_seed, next_pos)
                    node_samples[t] = samp_tok
                    vlp, vids = cut_lp.topk(rec_k, dim=-1)
                    n_ids_arr[t] = vids.cpu().numpy().astype(np.int32)
                    n_lp_arr[t] = vlp.cpu().numpy().astype(np.float32)

                children: dict[tuple[int, int], int] = {}
                for t in range(1, n_nodes):
                    p = t_par_list[t]
                    if p >= 0:
                        children.setdefault((p, t_toks_list[t]), t)
                cur = 0
                accepted_path = [0]
                while (nxt := children.get((cur, node_samples[cur]))) is not None:
                    accepted_path.append(nxt)
                    cur = nxt
                acc_count = len(accepted_path) - 1
                bonus = int(node_samples[cur])
                ver_pkt = (accepted_path, bonus)
            else:
                n_ids_arr = n_lp_arr = None
                acc_count = 0
                ver_pkt = None
            accepted_path, bonus = tp_broadcast_obj(mesh, ver_pkt)

            if record_this and recorder is not None:
                assert d_ids_top is not None and d_lp is not None and n_ids_arr is not None and n_lp_arr is not None
                pending_steps.append(
                    {
                        "gen_offset": len(generated_stream),
                        "root": int(root_tok),
                        "draft_ids": d_ids_top.cpu().numpy(),
                        "draft_logprobs": d_lp.cpu().numpy(),
                        "hidden_bf16": draft_h.to(torch.bfloat16).cpu(),
                        "tree_tokens": np.asarray(t_toks_list, dtype=np.int32),
                        "tree_parents": np.asarray(t_par_list, dtype=np.int32),
                        "node_ids": n_ids_arr,
                        "node_logprobs": n_lp_arr,
                        "accepted": int(acc_count),
                    }
                )

            if drafter_kind == "stage1_dspark" and use_carry:
                draft_carry = build_draft_carry_tape(
                    draft_logits_full,
                    block_len=draft_block_len,
                    carry_topk=carry_topk,
                    mask_id=mask_id,
                    temperature=max(temperature, 1.0),
                )
                carry = update_hybrid_tree_carry(
                    trace.v_logits,
                    t_par_list,
                    accepted_path,
                    bonus,
                    draft_carry,
                    block_len=draft_block_len,
                    carry_topk=carry_topk,
                    mask_id=mask_id,
                    temperature=max(temperature, 1.0),
                )
            else:
                carry = None

            runner.commit_accepted_path(state, trace, accepted_path)
            committed_toks = [t_toks_list[n] for n in accepted_path]
            # Note: `committed_toks[0]` is `root_tok`; tokens after root are `committed_toks[1:] + [bonus]`.
            generated_stream.extend(committed_toks)
            root_tok = bonus
            if eos_id in committed_toks:
                break

        # Flush final pending root token into stream so the last recorded step has `bonus` in its window.
        if root_tok != eos_id:
            generated_stream.append(root_tok)

        if recorder is not None:
            for st in pending_steps:
                # Tokens after `root` start at `gen_offset + 1`.
                after_root = generated_stream[st["gen_offset"] + 1 : st["gen_offset"] + 1 + depth]
                n_known = len(after_root)
                win_pad = np.full(depth, -1, dtype=np.int32)
                if n_known > 0:
                    win_pad[:n_known] = after_root
                recorder.add_step(
                    request_id=req_id,
                    root=st["root"],
                    draft_ids=st["draft_ids"],
                    draft_logprobs=st["draft_logprobs"],
                    hidden_bf16=st["hidden_bf16"],
                    tree_tokens=st["tree_tokens"],
                    tree_parents=st["tree_parents"],
                    node_ids=st["node_ids"],
                    node_logprobs=st["node_logprobs"],
                    window=win_pad,
                    n_known=n_known,
                    accepted=st["accepted"],
                )
                total_steps += 1
                total_accepted += int(st["accepted"])

        if mesh.is_main and ((p_idx + 1) % 5 == 0 or (p_idx + 1) == len(prompts)):
            el = time.perf_counter() - t0
            mean_tau = 1.0 + (total_accepted / max(total_steps, 1))
            print(
                f"[litetree-record] dp0 prompt {p_idx + 1}/{len(prompts)} "
                f"dp0_steps={total_steps} est_global_steps={total_steps * mesh.dp_size} "
                f"dp0_tau={mean_tau:.3f} elapsed={el:.1f}s ({(total_steps * mesh.dp_size) / max(el, 1e-6):.1f} steps/s)",
                flush=True,
            )

    if recorder is not None:
        recorder.close()
    return Path(output_dir)


def _load_prompts_from_jsonl(corpus_path: str | Path, max_prompts: int = 512, seed: int = 0) -> list[tuple[str, list[int]]]:
    root = Path(corpus_path)
    files = sorted(root.glob("*.jsonl")) if root.is_dir() else [root]
    if not files:
        raise FileNotFoundError(f"No .jsonl files found at {corpus_path}")
    prompts: list[tuple[str, list[int]]] = []
    for fp in files:
        with fp.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                row = json.loads(line)
                p_ids = row.get("prompt_ids") or []
                if not p_ids:
                    continue
                gid = str(row.get("source_id") or f"{fp.stem}:{idx}")
                prompts.append((gid, [int(t) for t in p_ids]))
    if max_prompts > 0 and len(prompts) > max_prompts:
        perm = np.random.default_rng(seed).permutation(len(prompts))[:max_prompts]
        prompts = [prompts[int(i)] for i in perm]
    return prompts


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["train", "record"], default="train")
    ap.add_argument("--data", nargs="+", default=None, help="Recorded tree-step directories (required for --mode train).")
    ap.add_argument("--output-dir", required=True, help="Export root (train) or recorded steps output dir (record).")
    # Recording options (`--mode record`, supports DP4 x TP2 via torchrun):
    ap.add_argument("--model-dir", default=None, help="Base DeepSeek-V4.1 checkpoint dir (for --mode record).")
    ap.add_argument("--corpus-path", default=None, help="JSONL corpus/prompts file or dir (for --mode record).")
    ap.add_argument("--adapter-dir", default=None, help="Optional Stage 2 PEFT adapter or unmerged Stage 1 dir (for --mode record).")
    ap.add_argument("--mtp-merged", default=None, help="Optional merged Stage 1 mtp_merged.safetensors or parent dir (for --mode record).")
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--drafter-kind", choices=["stage2_onepass", "stage1_dspark"], default="stage2_onepass")
    ap.add_argument("--lora-target-set", choices=["full_mla", "compact_mla", "wo_b_only"], default="full_mla")
    ap.add_argument("--lora-rank", type=int, default=128)
    ap.add_argument("--lora-alpha", type=float, default=256.0)
    ap.add_argument(
        "--draft-routing-mode",
        choices=["verifier_pool", "shared_topk", "pvd_truncated", "none"],
        default="verifier_pool",
    )
    ap.add_argument("--draft-topk", type=int, default=6)
    ap.add_argument("--max-prompts", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--record-topk", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--block-len", type=int, default=0, help="Explicit Stage 1 MTP block length (0 = auto).")
    ap.add_argument("--no-carry", action="store_true", help="Disable soft Prediction Carry during Stage 1 recording.")
    ap.add_argument("--no-native-kernels", action="store_true")
    # Training options (`--mode train`):
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--split-salt", default="dsv41-solospec-litetree")
    ap.add_argument("--n-nodes", type=int, default=8)
    ap.add_argument("--candidates", type=int, default=20)
    ap.add_argument("--stock-candidates", type=int, default=6)
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--mlp-dim", type=int, default=512)
    ap.add_argument("--mlp-layers", type=int, default=1)
    ap.add_argument("--hidden-features", type=int, default=32)
    ap.add_argument("--candidate-dropout", type=float, default=0.5)
    ap.add_argument("--hidden-dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-wide", type=float, default=6e-5)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--fuse-dspark-markov", action="store_true")
    ap.add_argument("--markov-init-safetensors", default=None, help="Optional stage1_heads.safetensors to init Markov.")
    ap.add_argument("--markov-rank", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.mode == "record":
        if not args.model_dir or not args.corpus_path:
            ap.error("--mode record requires --model-dir and --corpus-path")
        from dsv41_core import (
            DSV41Config,
            DSV41Model,
            ProcessMesh,
            build_engram_token_map,
            load_dsv41_hf_checkpoint,
        )
        from eval_localspark_al import (
            inspect_mtp_merged_global_kv_tap,
            inspect_stage1_dir_global_kv_tap,
            load_mtp_merged_into_model,
            load_unmerged_stage1_into_model,
        )
        from train_stage1_solodspark import STAGE1_MTP_LORA_TARGETS
        from train_stage2_onepass_solospec import LORA_TARGET_PRESETS, load_stage2_adapter

        mesh = ProcessMesh.setup(args.tp_size, None if args.device.startswith("cuda") else args.device)
        mcfg = DSV41Config.from_checkpoint_dir(args.model_dir, max_seq_len=args.max_seq_len)
        engram_tmap = build_engram_token_map(args.model_dir, mcfg)
        use_stage2 = args.drafter_kind == "stage2_onepass"
        has_tap, tap_h, tap_r = False, None, None
        mtp_lora_targets = None
        lora_r, lora_a = args.lora_rank, args.lora_alpha
        if not use_stage2:
            if args.mtp_merged:
                has_tap, tap_h, tap_r = inspect_mtp_merged_global_kv_tap(args.mtp_merged)
                mtp_lora_targets = None
            elif args.adapter_dir:
                has_tap, tap_h, tap_r = inspect_stage1_dir_global_kv_tap(args.adapter_dir)
                mtp_lora_targets = STAGE1_MTP_LORA_TARGETS
                ad_cfg_p = Path(args.adapter_dir) / "adapter_config.json"
                if ad_cfg_p.is_file():
                    ad_cfg = json.loads(ad_cfg_p.read_text(encoding="utf-8"))
                    lora_r, lora_a = int(ad_cfg["r"]), float(ad_cfg["lora_alpha"])
        model = DSV41Model(
            mcfg,
            mesh,
            build_backbone=True,
            build_mtp=not use_stage2,
            backbone_lora_targets=LORA_TARGET_PRESETS[args.lora_target_set] if use_stage2 else None,
            mtp_lora_targets=mtp_lora_targets,
            lora_rank=lora_r,
            lora_alpha=lora_a,
            enable_global_kv_tap=has_tap,
            global_kv_tap_heads=tap_h,
            global_kv_tap_rank=tap_r,
            use_native_kernels=not args.no_native_kernels,
            engram_token_map=engram_tmap,
        )
        load_dsv41_hf_checkpoint(model, args.model_dir, mtp_only=False)
        if use_stage2 and args.adapter_dir:
            load_stage2_adapter(model, Path(args.adapter_dir))
        elif not use_stage2 and args.mtp_merged:
            load_mtp_merged_into_model(model, args.mtp_merged)
        elif not use_stage2 and args.adapter_dir:
            load_unmerged_stage1_into_model(model, args.adapter_dir)
        all_prompts = _load_prompts_from_jsonl(args.corpus_path, max_prompts=args.max_prompts, seed=args.seed)
        local_prompts = all_prompts[mesh.dp_rank :: mesh.dp_size]
        record_tree_steps_from_model(
            model,
            local_prompts,
            args.output_dir,
            drafter_kind=args.drafter_kind,
            n_nodes=args.n_nodes,
            candidates=args.candidates,
            stock_candidates=args.stock_candidates,
            record_topk=args.record_topk,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            draft_routing_mode=args.draft_routing_mode,
            draft_topk=args.draft_topk,
            block_len=args.block_len,
            use_carry=not args.no_carry,
            seed=args.seed + mesh.dp_rank * 100003,
        )
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if mesh.is_main:
            print(
                f"Recorded {len(all_prompts)} prompts across DP{mesh.dp_size} x TP{mesh.tp_size} "
                f"(n_nodes={args.n_nodes}, mode={args.draft_routing_mode}) to {args.output_dir}",
                flush=True,
            )
        return

    if not args.data:
        ap.error("--mode train requires --data")

    shards = [d for root in map(Path, args.data) for d in sorted(root.glob("steps_*")) if d.is_dir()]
    data = load_tree_steps(shards, args.candidates)
    val = _validation_split(data["group"], args.val_fraction, args.split_salt)

    embed = torch.load(Path(args.data[0]) / "input_embeddings.pt", map_location="cpu", weights_only=True).to(args.device)
    torch.manual_seed(args.seed)
    head = TreeHead(
        embed.shape[1],
        data["hidden"].shape[-1],
        data["ids"].shape[1],
        num_candidates=args.candidates,
        rank=args.rank,
        mlp_dim=args.mlp_dim,
        mlp_layers=args.mlp_layers,
        hidden_features=args.hidden_features,
        candidate_dropout=args.candidate_dropout,
        hidden_dropout=args.hidden_dropout,
        fuse_dspark_markov=args.fuse_dspark_markov,
        vocab_size=embed.shape[0],
        markov_rank=args.markov_rank,
    ).to(args.device)

    if args.fuse_dspark_markov and args.markov_init_safetensors:
        mk_sd = load_file(args.markov_init_safetensors, device="cpu")
        head.markov_fusion.load_from_dspark_weights(
            mk_sd["mtp.2.markov_head.embed.weight"],
            mk_sd["mtp.2.markov_head.head.weight"],
        )

    history = train_tree_head(
        head,
        data,
        np.flatnonzero(~val),
        np.flatnonzero(val),
        embed,
        n_nodes=args.n_nodes,
        stock_candidates=args.stock_candidates,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_wide=args.lr_wide,
        weight_decay=args.weight_decay,
        warmup=args.warmup,
        seed=args.seed,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    head.save(out_dir / "tree_head.pt")
    export_summary = export_hyperflare_litetree(head, out_dir, target_embedding=embed)
    (out_dir / "history.json").write_text(
        json.dumps({"args": vars(args), "export": export_summary, **history}, indent=2),
        encoding="utf-8",
    )
    best = history["best"]
    print(
        f"best epoch {best['epoch']}: val AL {best['val_al']:.4f} vs stock {history['stock_al']:.4f}; "
        f"exported 17-tensor litetree to {out_dir / 'litetree'}"
    )


if __name__ == "__main__":
    main()
