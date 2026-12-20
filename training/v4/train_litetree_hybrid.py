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
from collections import deque
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open, save_file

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

    GATE0_FROZEN_VALUE: float = -10.0
    GATE_DEFAULT_INIT: float = -2.0

    def __init__(
        self,
        vocab_size: int,
        depth: int,
        markov_rank: int = 256,
        *,
        freeze_markov: bool = True,
        freeze_gate0: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.depth = int(depth)
        self.markov_rank = int(markov_rank)
        self.freeze_markov = bool(freeze_markov)
        self.freeze_gate0 = bool(freeze_gate0)
        self.markov_embed = nn.Embedding(self.vocab_size, self.markov_rank)
        self.markov_head = nn.Embedding(self.vocab_size, self.markov_rank)
        # Depth d >= 1 starts at -2.0 (sigmoid ~ 0.119) for clean gradient flow.
        # When freeze_gate0 is enabled, depth 0 is pinned at -10.0 (sigmoid ~ 4.54e-5) to prevent
        # double-counting root-conditioned Markov logits already included in top_lp[:, 0].
        init_gates = torch.full((self.depth,), self.GATE_DEFAULT_INIT, dtype=torch.float32)
        if self.freeze_gate0 and self.depth > 0:
            init_gates[0] = self.GATE0_FROZEN_VALUE
        self.markov_gate_logits = nn.Parameter(init_gates)
        self.set_markov_frozen(self.freeze_markov)

    def set_markov_frozen(self, frozen: bool) -> None:
        self.freeze_markov = bool(frozen)
        self.markov_embed.weight.requires_grad_(not self.freeze_markov)
        self.markov_head.weight.requires_grad_(not self.freeze_markov)

    def set_gate0_frozen(self, frozen: bool) -> None:
        self.freeze_gate0 = bool(frozen)
        if self.freeze_gate0 and self.depth > 0:
            with torch.no_grad():
                self.markov_gate_logits.data[0] = self.GATE0_FROZEN_VALUE

    @torch.no_grad()
    def enforce_gate0_invariant(self) -> None:
        if not self.freeze_gate0 or self.depth <= 0:
            return
        if self.markov_gate_logits.grad is not None:
            self.markov_gate_logits.grad[0].zero_()
        self.markov_gate_logits.data[0] = self.GATE0_FROZEN_VALUE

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
        raw = raw - raw.mean(dim=-1, keepdim=True)
        if self.freeze_gate0 and self.depth > 0:
            g0 = self.markov_gate_logits[:1].detach()
            gate_logits = torch.cat((g0, self.markov_gate_logits[1:]), dim=0) if self.depth > 1 else g0
        else:
            gate_logits = self.markov_gate_logits
        gate = torch.sigmoid(gate_logits).view(1, self.depth, 1, 1)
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
        freeze_markov: bool = True,
        freeze_gate0: bool = True,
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
            "freeze_markov": bool(freeze_markov),
            "freeze_gate0": bool(freeze_gate0),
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
            self.markov_fusion = DSparkMarkovFusionSidecar(
                vocab_size,
                depth,
                markov_rank,
                freeze_markov=freeze_markov,
                freeze_gate0=freeze_gate0,
            )

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        wide, decay, rest = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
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
    """Writes recorded draft-verify steps into `/dev/shm` or disk matching ModelOpt PR #3714 shard layout.

    Supports atomic shard-level checkpointing and `--resume-record` recovery via `record_state.json`.
    """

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
        resume: bool = False,
    ):
        self.root = Path(output_dir)
        self.shard_dir = self.root / f"steps_{rank:05d}"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = max(1, int(shard_size))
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
        self.completed_prompt_keys: set[tuple[int, str]] = set()
        self._pending_completed_keys: list[tuple[int, str]] = []
        self.total_flushed_steps = 0
        self.total_flushed_accepted = 0
        if resume:
            self._load_resume_state()
        elif self._state_path().is_file():
            try:
                self._state_path().unlink()
            except OSError:
                pass

    def _state_path(self) -> Path:
        return self.shard_dir / "record_state.json"

    def _load_resume_state(self) -> None:
        # Remove any stale temporary files left by an interrupted flush.
        for tmp in self.shard_dir.glob(".*.tmp*"):
            try:
                tmp.unlink()
            except OSError:
                pass
        st_path = self._state_path()
        if not st_path.is_file():
            return
        state = json.loads(st_path.read_text(encoding="utf-8"))
        next_part = int(state.get("next_part", 0))
        # Verify contiguous shards exist on disk; never advance past an incomplete pair.
        verified_part = 0
        for p in range(next_part):
            stem = f"steps_{p:05d}"
            if (self.shard_dir / f"{stem}.npz").is_file() and (self.shard_dir / f"{stem}_hidden.npy").is_file():
                verified_part = p + 1
            else:
                break
        if verified_part != next_part:
            # Corrupted or truncated checkpoint; refuse silent partial state and start fresh.
            return
        # Clean up any orphan shard files written after the last committed state.
        for orphan in list(self.shard_dir.glob("steps_*[0-9].npz")) + list(self.shard_dir.glob("steps_*_hidden.npy")):
            name = orphan.name
            try:
                part_num = int(name.split("_")[1].split(".")[0])
            except (IndexError, ValueError):
                continue
            if part_num >= verified_part:
                try:
                    orphan.unlink()
                except OSError:
                    pass
        req_path = self.shard_dir / "requests.jsonl"
        flushed_reqs = int(state.get("flushed_requests", 0))
        if req_path.is_file():
            loaded_reqs = [json.loads(line) for line in req_path.open(encoding="utf-8") if line.strip()]
            self.requests = loaded_reqs[:flushed_reqs]
        self._part = verified_part
        self.completed_prompt_keys = {
            (int(k[0]), str(k[1])) for k in state.get("completed_prompt_keys", [])
        }
        self.total_flushed_steps = int(state.get("total_steps", 0))
        self.total_flushed_accepted = int(state.get("total_accepted", 0))

    def _write_checkpoint_metadata(self) -> None:
        req_tmp = self.shard_dir / ".requests.jsonl.tmp"
        with req_tmp.open("w", encoding="utf-8") as f:
            for r in self.requests:
                f.write(json.dumps(r) + "\n")
        os.replace(req_tmp, self.shard_dir / "requests.jsonl")

        state_payload = {
            "next_part": self._part,
            "flushed_requests": len(self.requests),
            "completed_prompt_keys": [[idx, gid] for idx, gid in sorted(self.completed_prompt_keys)],
            "total_steps": self.total_flushed_steps,
            "total_accepted": self.total_flushed_accepted,
        }
        st_tmp = self.shard_dir / ".record_state.json.tmp"
        st_tmp.write_text(json.dumps(state_payload, indent=2), encoding="utf-8")
        os.replace(st_tmp, self._state_path())

    def save_embeddings(self, embedding: torch.Tensor) -> None:
        out_path = self.root / "input_embeddings.pt"
        tmp_path = self.root / ".input_embeddings.pt.tmp"
        torch.save(embedding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(), tmp_path)
        os.replace(tmp_path, out_path)

    def add_request(self, group: str) -> int:
        req_id = len(self.requests)
        self.requests.append({"group": group})
        return req_id

    def mark_prompt_completed(self, orig_prompt_idx: int, group: str) -> None:
        self._pending_completed_keys.append((int(orig_prompt_idx), str(group)))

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
        auto_flush: bool = True,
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
        if auto_flush and len(self._buf) >= self.shard_size:
            self.flush()

    def maybe_flush(self) -> bool:
        """Flush buffered steps and checkpoint state at a prompt boundary when `shard_size` is reached."""
        if len(self._buf) >= self.shard_size:
            self.flush()
            return True
        return False

    def flush(self, *, write_state_if_empty: bool = False) -> None:
        if not self._buf:
            if write_state_if_empty and (self._pending_completed_keys or self.requests):
                self.completed_prompt_keys.update(self._pending_completed_keys)
                self._pending_completed_keys.clear()
                self._write_checkpoint_metadata()
            return
        keys = self._buf[0].keys()
        stacked = {k: np.stack([row[k] for row in self._buf], axis=0) for k in keys}
        stem = f"steps_{self._part:05d}"
        tmp_npz = self.shard_dir / f".{stem}.tmp.npz"
        tmp_npy = self.shard_dir / f".{stem}_hidden.tmp.npy"
        np.savez(tmp_npz, **stacked)
        np.save(tmp_npy, np.stack(self._hid_buf, axis=0))
        os.replace(tmp_npz, self.shard_dir / f"{stem}.npz")
        os.replace(tmp_npy, self.shard_dir / f"{stem}_hidden.npy")
        self.total_flushed_steps += len(self._buf)
        self.total_flushed_accepted += int(sum(int(row["accepted"]) for row in self._buf))
        self._buf.clear()
        self._hid_buf.clear()
        self._part += 1
        self.completed_prompt_keys.update(self._pending_completed_keys)
        self._pending_completed_keys.clear()
        self._write_checkpoint_metadata()

    def close(self) -> None:
        self.flush(write_state_if_empty=True)
        if not (self.shard_dir / "requests.jsonl").is_file():
            self._write_checkpoint_metadata()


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
    """Dataset buffer holding step metadata on target device and hidden states in pinned CPU RAM.

    When `keep_hidden_on_cpu=True` on CUDA, `self.hidden` resides in pinned host memory and only
    active minibatches are staged and transferred with `non_blocking=True`, avoiding GPU OOM on
    large step caches (`>= 950K` steps at `80 KiB/step`).
    """

    def __init__(
        self,
        data: dict[str, np.ndarray],
        index: np.ndarray,
        device: torch.device,
        *,
        keep_hidden_on_cpu: bool = True,
    ):
        self.n = len(index)
        self.device = torch.device(device)
        self.keep_hidden_on_cpu = bool(keep_hidden_on_cpu) and self.device.type == "cuda"

        def take(key):
            return torch.as_tensor(data[key][index], device=self.device)

        self.ids, self.lp, self.root = take("ids"), take("lp"), take("root")
        self.row, self.slot, self.q, self.w = take("row"), take("slot"), take("q"), take("w")
        self.window, self.n_known = take("window"), take("n_known")
        hid_cpu = _u16_np_to_bf16(data["hidden"][index]).contiguous()
        if self.keep_hidden_on_cpu:
            self.hidden = hid_cpu.pin_memory()
            self._stage_bufs: list[torch.Tensor | None] = [None, None]
            self._stage_events: list[torch.cuda.Event] = [
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
            ]
            self._stage_slot = 0
        else:
            self.hidden = hid_cpu.to(self.device)
            self._stage_bufs = []
            self._stage_events = []
            self._stage_slot = 0

    def fetch_hidden(self, b_cpu: slice | torch.Tensor) -> torch.Tensor:
        if not self.keep_hidden_on_cpu:
            return self.hidden[b_cpu]
        if isinstance(b_cpu, slice):
            # `self.hidden` is pinned and immutable; slicing yields a zero-copy pinned host view.
            return self.hidden[b_cpu].to(self.device, non_blocking=True)
        idx_cpu = b_cpu if b_cpu.device.type == "cpu" else b_cpu.to("cpu")
        n_b = int(idx_cpu.numel())
        slot = self._stage_slot
        self._stage_slot ^= 1
        ev = self._stage_events[slot]
        # Wait only for the prior transfer using this double-buffered staging slot.
        ev.synchronize()
        buf = self._stage_bufs[slot]
        if buf is None or buf.shape[0] < n_b:
            buf = torch.empty(
                (n_b, *self.hidden.shape[1:]),
                dtype=self.hidden.dtype,
                pin_memory=True,
            )
            self._stage_bufs[slot] = buf
        view = buf[:n_b]
        torch.index_select(self.hidden, 0, idx_cpu, out=view)
        out = view.to(self.device, non_blocking=True)
        ev.record(torch.cuda.current_stream(self.device))
        return out

    def scores(
        self,
        head: TreeHead,
        b: slice | torch.Tensor,
        embed: torch.Tensor,
        *,
        b_cpu: slice | torch.Tensor | None = None,
    ):
        if isinstance(b, slice):
            b_dev = b
            h_idx: slice | torch.Tensor = b
        else:
            b_dev = b if b.device == self.device else b.to(self.device, non_blocking=True)
            if self.keep_hidden_on_cpu:
                h_idx = b_cpu if b_cpu is not None else (b if b.device.type == "cpu" else b.to("cpu"))
            else:
                h_idx = b_dev
        h_b = self.fetch_hidden(h_idx)
        return head(self.ids[b_dev], self.lp[b_dev], self.root[b_dev], embed, h_b)


class _SWA:
    """Uniform average of post-warmup epoch-end trainable weights (all epochs or last-K window)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        start_epoch: int = 2,
        max_window: int = 0,
        post_restore_fn: Callable[[], None] | None = None,
    ):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.start_epoch = max(1, int(start_epoch))
        self.max_window = max(0, int(max_window))
        self.post_restore_fn = post_restore_fn
        self.mean: list[torch.Tensor] | None = None
        self._window: deque[list[torch.Tensor]] | None = (
            deque(maxlen=self.max_window) if self.max_window > 0 else None
        )
        self.n = 0

    def end_epoch(self, epoch: int) -> None:
        if epoch < self.start_epoch or not self.params:
            return
        with torch.no_grad():
            if self._window is not None:
                self._window.append([p.detach().cpu().clone() for p in self.params])
                self.n = len(self._window)
                self.mean = [
                    torch.stack([snap[i] for snap in self._window], dim=0).mean(dim=0).to(self.params[i].device)
                    for i in range(len(self.params))
                ]
            elif self.mean is None:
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
            if self.post_restore_fn is not None:
                self.post_restore_fn()
        try:
            yield
        finally:
            with torch.no_grad():
                for p, r in zip(self.params, raw):
                    p.copy_(r)
                if self.post_restore_fn is not None:
                    self.post_restore_fn()


class _EMA:
    """Lightweight post-warmup exponential moving average over trainable parameters."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.995,
        post_restore_fn: Callable[[], None] | None = None,
    ):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.decay = float(decay)
        self.post_restore_fn = post_restore_fn
        self.shadow: list[torch.Tensor] | None = None
        self.n = 0

    @property
    def enabled(self) -> bool:
        return self.decay > 0.0 and len(self.params) > 0

    def update(self) -> None:
        if not self.enabled:
            return
        with torch.no_grad():
            if self.shadow is None:
                self.shadow = [p.detach().clone() for p in self.params]
                self.n = 1
            else:
                self.n += 1
                # Warm bias-adjusted effective decay so initial post-warmup updates track fast.
                eff_decay = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
                for s, p in zip(self.shadow, self.params):
                    s.mul_(eff_decay).add_(p.detach(), alpha=1.0 - eff_decay)

    @contextmanager
    def swapped(self):
        if self.shadow is None:
            yield
            return
        raw = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, s in zip(self.params, self.shadow):
                p.copy_(s)
            if self.post_restore_fn is not None:
                self.post_restore_fn()
        try:
            yield
        finally:
            with torch.no_grad():
                for p, r in zip(self.params, raw):
                    p.copy_(r)
                if self.post_restore_fn is not None:
                    self.post_restore_fn()


def compute_warmup_steps(
    total_steps: int,
    *,
    warmup_ratio: float = 0.04,
    warmup_steps: int | None = None,
    min_warmup_steps: int = 10,
) -> int:
    """Compute linear warmup steps from `warmup_ratio` (default 4%) with optional explicit override.

    When `warmup_steps` is positive, it overrides `warmup_ratio` verbatim. Otherwise computes
    `round(total_steps * warmup_ratio)` floored at `min_warmup_steps` (capped at `total_steps // 2`
    for tiny runs so cosine decay still completes).
    """
    total = max(1, int(total_steps))
    if warmup_steps is not None and int(warmup_steps) > 0:
        return int(warmup_steps)
    ratio = float(warmup_ratio)
    if ratio <= 0.0:
        return 0
    computed = int(round(total * ratio))
    floor = max(0, int(min_warmup_steps))
    capped_floor = min(floor, max(1, total // 2)) if total > 1 else 0
    return min(total, max(computed, capped_floor))


def _lr_factor(step: int, total: int, warmup: int, floor: float = 0.05) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))


def _group_hash_u01(group: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _validation_split(groups: np.ndarray, fraction: float, salt: str) -> np.ndarray:
    picked = {g: _group_hash_u01(str(g), salt) < fraction for g in np.unique(groups)}
    mask = np.array([picked[g] for g in groups], dtype=bool)
    # Guarantee at least one train and one val group in tiny synthetic tests.
    if not mask.any() or mask.all():
        uniq = np.unique(groups)
        mask = np.isin(groups, uniq[: max(1, len(uniq) // 5)])
    return mask


def _three_way_split(
    groups: np.ndarray,
    val_fraction: float = 0.075,
    test_fraction: float = 0.075,
    salt: str = "dsv41-solospec-litetree",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic prompt-grouped 3-way split `(train_mask, val_mask, test_mask)`.

    Defaults to `85%` train / `7.5%` early-stopping val / `7.5%` held-out test so checkpoint
    selection on `val` never contaminates final `test` acceptance-length estimates. When
    `test_fraction <= 0`, falls back to a 2-way `(train, val)` split with empty `test_mask`.
    """
    val_f = float(val_fraction)
    test_f = float(test_fraction)
    if val_f <= 0.0 or val_f + max(test_f, 0.0) >= 1.0:
        raise ValueError(f"Invalid split fractions: val_fraction={val_f}, test_fraction={test_f}")
    if test_f <= 0.0:
        val_mask = _validation_split(groups, val_f, salt)
        return ~val_mask, val_mask, np.zeros(len(groups), dtype=bool)

    uniq = list(np.unique(groups))
    hashed = {g: _group_hash_u01(str(g), salt) for g in uniq}
    val_groups = {g for g, u in hashed.items() if u < val_f}
    test_groups = {g for g, u in hashed.items() if val_f <= u < (val_f + test_f)}
    train_groups = {g for g, u in hashed.items() if u >= (val_f + test_f)}

    # Guarantee non-empty splits on tiny synthetic datasets when enough unique prompts exist.
    if len(uniq) >= 3 and (not train_groups or not val_groups or not test_groups):
        ordered = sorted(uniq, key=lambda g: (hashed[g], str(g)))
        n_u = len(ordered)
        n_val = max(1, min(n_u - 2, int(round(n_u * val_f))))
        n_test = max(1, min(n_u - 1 - n_val, int(round(n_u * test_f))))
        val_groups = set(ordered[:n_val])
        test_groups = set(ordered[n_val : n_val + n_test])
        train_groups = set(ordered[n_val + n_test :])
    elif len(uniq) == 2 and (not train_groups or not val_groups):
        ordered = sorted(uniq, key=lambda g: (hashed[g], str(g)))
        val_groups = {ordered[0]}
        train_groups = {ordered[1]}
        test_groups = set()

    train_mask = np.array([g in train_groups for g in groups], dtype=bool)
    val_mask = np.array([g in val_groups for g in groups], dtype=bool)
    test_mask = np.array([g in test_groups for g in groups], dtype=bool)
    return train_mask, val_mask, test_mask


def train_tree_head(
    head: TreeHead,
    data: dict[str, np.ndarray],
    train_index: np.ndarray,
    val_index: np.ndarray,
    embed: torch.Tensor,
    *,
    test_index: np.ndarray | None = None,
    n_nodes: int = 16,
    stock_candidates: int = 6,
    epochs: int = 90,
    patience: int = 30,
    batch_size: int = 256,
    eval_batch_size: int = 1024,
    lr: float = 3e-4,
    lr_wide: float = 6e-5,
    weight_decay: float = 0.03,
    warmup_ratio: float = 0.04,
    warmup_steps: int | None = None,
    min_warmup_steps: int = 10,
    warmup: int | None = None,
    swa_last_k: int = 0,
    ema_decay: float = 0.995,
    freeze_markov: bool | None = None,
    freeze_gate0: bool | None = None,
    keep_hidden_on_cpu: bool = True,
    seed: int = 0,
    log=print,
) -> dict[str, Any]:
    """Train `TreeHead` with proportional warmup + cosine decay, post-warmup SWA/EMA, and replay selection."""
    device = embed.device
    if head.markov_fusion is not None:
        if freeze_markov is not None:
            head.markov_fusion.set_markov_frozen(freeze_markov)
        if freeze_gate0 is not None:
            head.markov_fusion.set_gate0_frozen(freeze_gate0)
        head.markov_fusion.enforce_gate0_invariant()

    eff_freeze_markov = head.markov_fusion.freeze_markov if head.markov_fusion is not None else False
    eff_freeze_gate0 = head.markov_fusion.freeze_gate0 if head.markov_fusion is not None else False
    enforce_gate0 = (
        head.markov_fusion.enforce_gate0_invariant if head.markov_fusion is not None and eff_freeze_gate0 else None
    )

    window_known = data["n_known"][val_index] == data["window"].shape[1]
    val_index = val_index[window_known]
    train_index = train_index[(data["row"][train_index] >= 0).any(1)]
    if not len(train_index) or not len(val_index):
        raise ValueError(f"{len(train_index)} training and {len(val_index)} validation steps.")

    train = _Steps(data, train_index, device, keep_hidden_on_cpu=keep_hidden_on_cpu)
    val = _Steps(data, val_index, device, keep_hidden_on_cpu=keep_hidden_on_cpu)
    test_steps: _Steps | None = None
    if test_index is not None and len(test_index) > 0:
        test_known = data["n_known"][test_index] == data["window"].shape[1]
        test_filtered = test_index[test_known]
        if len(test_filtered) > 0:
            test_steps = _Steps(data, test_filtered, device, keep_hidden_on_cpu=keep_hidden_on_cpu)

    @torch.no_grad()
    def evaluate(split: _Steps, scores_of) -> tuple[float, float, float]:
        accepted, loss, weight = [], 0.0, 0.0
        for s in range(0, split.n, eval_batch_size):
            b = slice(s, s + eval_batch_size)
            scores, none = scores_of(split, b)
            if none is not None:
                _, kl, w = node_loss(scores, none, split.row[b], split.slot[b], split.q[b], split.w[b])
                loss, weight = loss + float(kl) * w, weight + w
            accepted.append(
                replay_acceptance(scores, split.ids[b], split.root[b], split.window[b], split.n_known[b], n_nodes)
            )
        acc_all = torch.cat(accepted).double()
        al_mean = 1.0 + acc_all.mean().item()
        al_se = float(acc_all.std(unbiased=True).item() / math.sqrt(acc_all.numel())) if acc_all.numel() > 1 else 0.0
        return al_mean, loss / max(weight, 1e-12), al_se

    def head_scores(split: _Steps, b):
        head.eval()
        old = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return split.scores(head, b, embed)
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = old
            head.train()

    def stock_eval_fn(split: _Steps, b):
        return stock_scores(split.lp[b], stock_candidates), None

    stock_al, _, stock_al_se = evaluate(val, stock_eval_fn)
    wide, decay, rest = head.param_groups()
    groups = [
        {"params": wide, "weight_decay": weight_decay, "base_lr": lr_wide},
        {"params": decay, "weight_decay": weight_decay, "base_lr": lr},
        {"params": rest, "weight_decay": 0.0, "base_lr": lr},
    ]
    active_groups = [g for g in groups if g["params"]]
    trainable_params_list = [p for g in active_groups for p in g["params"]]
    opt = torch.optim.AdamW(active_groups, lr=lr, betas=(0.9, 0.98))

    per_epoch = math.ceil(train.n / batch_size)
    total = epochs * per_epoch
    explicit_warmup = warmup_steps if (warmup_steps is not None and int(warmup_steps) > 0) else warmup
    eff_warmup = compute_warmup_steps(
        total,
        warmup_ratio=warmup_ratio,
        warmup_steps=explicit_warmup,
        min_warmup_steps=min_warmup_steps,
    )
    if explicit_warmup is not None and int(explicit_warmup) > 0 and eff_warmup > max(2 * per_epoch, int(0.15 * total)):
        log(
            f"[warn] explicit warmup_steps={eff_warmup} spans {eff_warmup / max(per_epoch, 1):.1f} epochs "
            f"({100.0 * eff_warmup / max(total, 1):.1f}% of total_steps={total}); consider --warmup-ratio 0.04."
        )
    warmup_epochs = math.ceil(eff_warmup / per_epoch) if eff_warmup > 0 else 0
    swa_start_epoch = max(2, warmup_epochs + 1) if eff_warmup > 0 else 2
    if eff_warmup > 0 and swa_start_epoch > epochs and epochs >= 2:
        swa_start_epoch = max(2, min(epochs, warmup_epochs))

    swa = _SWA(head, start_epoch=swa_start_epoch, max_window=swa_last_k, post_restore_fn=enforce_gate0)
    ema = _EMA(head, decay=ema_decay, post_restore_fn=enforce_gate0)

    init_al, init_kl, init_al_se = evaluate(val, head_scores)
    trainable_count = sum(p.numel() for p in trainable_params_list)
    total_count = sum(p.numel() for p in head.parameters())
    init_gate_logits = (
        [float(x) for x in head.markov_fusion.markov_gate_logits.detach().cpu().tolist()]
        if head.markov_fusion is not None
        else None
    )

    history: dict[str, Any] = {
        "train_steps": train.n,
        "val_steps": val.n,
        "test_steps": test_steps.n if test_steps is not None else 0,
        "steps_per_epoch": per_epoch,
        "total_steps": total,
        "warmup_steps": eff_warmup,
        "warmup_ratio": float(warmup_ratio),
        "swa_start_epoch": swa_start_epoch,
        "swa_last_k": int(swa_last_k),
        "ema_decay": float(ema_decay),
        "freeze_markov": bool(eff_freeze_markov),
        "freeze_gate0": bool(eff_freeze_gate0),
        "keep_hidden_on_cpu": bool(train.keep_hidden_on_cpu),
        "trainable_params": trainable_count,
        "total_params": total_count,
        "stock_al": stock_al,
        "stock_al_se": stock_al_se,
        "curve": [{"epoch": 0, "val_al": init_al, "val_kl": init_kl, "val_al_se": init_al_se}],
    }
    if init_gate_logits is not None:
        history["initial_markov_gate_logits"] = init_gate_logits

    best: dict[str, Any] = {
        "epoch": 0,
        "val_al": init_al,
        "val_kl": init_kl,
        "val_al_se": init_al_se,
        "source": "init",
    }
    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}

    def _is_better(cand_al: float, cand_kl: float) -> bool:
        if cand_al > best["val_al"] + 1e-12:
            return True
        return abs(cand_al - best["val_al"]) <= 1e-12 and cand_kl < best["val_kl"] - 1e-12
    log(
        f"stock AL {stock_al:.4f}; init AL {init_al:.4f} KL {init_kl:.4f}; "
        f"train_steps={train.n}, val_steps={val.n}, test_steps={history['test_steps']}; "
        f"steps_per_epoch={per_epoch}, total_steps={total}, warmup_steps={eff_warmup} "
        f"(ratio={eff_warmup / max(total, 1):.4f}), swa_start_epoch={swa_start_epoch}, "
        f"ema_decay={ema_decay:.4f}, hidden_on_cpu={train.keep_hidden_on_cpu}; "
        f"trainable_params={trainable_count:,}/{total_count:,}"
    )
    if init_gate_logits is not None:
        log(
            f"markov_fusion: freeze_markov={eff_freeze_markov}, freeze_gate0={eff_freeze_gate0}, "
            f"init_gate_logits={[round(x, 4) for x in init_gate_logits]}"
        )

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
            last_factor = 0.0
            for s in range(0, train.n, batch_size):
                b_cpu = perm[s : s + batch_size]
                b_dev = b_cpu.to(device, non_blocking=True)
                factor = _lr_factor(step, total, eff_warmup)
                last_factor = factor
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * factor
                scores, none = train.scores(head, b_dev, embed, b_cpu=b_cpu)
                loss, kl, w = node_loss(scores, none, train.row[b_dev], train.slot[b_dev], train.q[b_dev], train.w[b_dev])
                opt.zero_grad(set_to_none=True)
                step += 1
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                loss.backward()
                if enforce_gate0 is not None:
                    enforce_gate0()
                torch.nn.utils.clip_grad_norm_(trainable_params_list, 1.0)
                opt.step()
                if enforce_gate0 is not None:
                    enforce_gate0()
                if step >= eff_warmup and ema.enabled:
                    ema.update()
                train_kl, train_weight = train_kl + float(kl.detach()) * w, train_weight + w
            if skipped == per_epoch:
                raise RuntimeError(f"Every batch of epoch {epoch} had a non-finite loss.")

            swa.end_epoch(epoch)
            with swa.swapped():
                val_al_swa, val_kl_swa, val_se_swa = evaluate(val, head_scores)
                cand_src = "swa" if swa.n > 0 else "raw"
                val_al, val_kl, val_se = val_al_swa, val_kl_swa, val_se_swa
                if _is_better(val_al_swa, val_kl_swa):
                    best = {
                        "epoch": epoch,
                        "val_al": val_al_swa,
                        "val_kl": val_kl_swa,
                        "val_al_se": val_se_swa,
                        "source": cand_src,
                    }
                    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}

            val_al_ema: float | None = None
            val_kl_ema: float | None = None
            if ema.n > 0:
                with ema.swapped():
                    val_al_ema, val_kl_ema, val_se_ema = evaluate(val, head_scores)
                    if _is_better(val_al_ema, val_kl_ema):
                        best = {
                            "epoch": epoch,
                            "val_al": val_al_ema,
                            "val_kl": val_kl_ema,
                            "val_al_se": val_se_ema,
                            "source": "ema",
                        }
                        best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                    if val_al_ema > val_al + 1e-12 or (abs(val_al_ema - val_al) <= 1e-12 and val_kl_ema < val_kl):
                        val_al, val_kl, val_se = val_al_ema, val_kl_ema, val_se_ema

            ep_rec: dict[str, Any] = {
                "epoch": epoch,
                "step": step,
                "lr_factor": float(last_factor),
                "train_kl": train_kl / max(train_weight, 1e-12),
                "val_al": val_al,
                "val_kl": val_kl,
                "val_al_se": val_se,
                "val_al_swa": val_al_swa,
                "swa_n": swa.n,
                "ema_n": ema.n,
                "skipped_steps": skipped,
                "seconds": round(time.time() - t0, 3),
            }
            if val_al_ema is not None:
                ep_rec["val_al_ema"] = val_al_ema
                ep_rec["val_kl_ema"] = val_kl_ema
            history["curve"].append(ep_rec)
            log(
                f"epoch {epoch}: lr_f {last_factor:.3f}, train KL {ep_rec['train_kl']:.4f}, "
                f"val KL {val_kl:.4f}, val AL {val_al:.4f} "
                f"(best {best['val_al']:.4f} at epoch {best['epoch']} [{best['source']}])"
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
    if enforce_gate0 is not None:
        enforce_gate0()
    history["best"] = best
    history["swa_epochs_averaged"] = swa.n
    history["ema_updates"] = ema.n

    if head.markov_fusion is not None:
        final_gate_logits = [float(x) for x in head.markov_fusion.markov_gate_logits.detach().cpu().tolist()]
        history["final_markov_gate_logits"] = final_gate_logits
        log(f"final_markov_gate_logits={[round(x, 4) for x in final_gate_logits]}")

    if test_steps is not None:
        test_stock_al, _, test_stock_se = evaluate(test_steps, stock_eval_fn)
        test_al, test_kl, test_se = evaluate(test_steps, head_scores)
        history["test"] = {
            "steps": test_steps.n,
            "stock_al": test_stock_al,
            "stock_al_se": test_stock_se,
            "test_al": test_al,
            "test_kl": test_kl,
            "test_al_se": test_se,
        }
        log(
            f"held-out test AL {test_al:.4f} +/- {test_se:.4f} (KL {test_kl:.4f}) "
            f"vs stock {test_stock_al:.4f} +/- {test_stock_se:.4f} ({test_steps.n} steps)"
        )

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
        head.markov_fusion.enforce_gate0_invariant()
        sidecar = {
            "markov_embed.weight": head.markov_fusion.markov_embed.weight.detach().float().cpu().contiguous(),
            "markov_head.weight": head.markov_fusion.markov_head.weight.detach().float().cpu().contiguous(),
            "markov_gate_logits": head.markov_fusion.markov_gate_logits.detach().float().cpu().contiguous(),
        }
        for name, tensor in sidecar.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite values in Markov fusion tensor {name!r}")
        sc_path = lt_dir / "markov_fusion.safetensors"
        save_file(sidecar, str(sc_path))
        summary["markov_fusion"] = {
            "weights": "litetree/markov_fusion.safetensors",
            "rank": head.markov_fusion.markov_rank,
            "freeze_markov": head.markov_fusion.freeze_markov,
            "freeze_gate0": head.markov_fusion.freeze_gate0,
            "markov_gate_logits": [float(x) for x in sidecar["markov_gate_logits"].tolist()],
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
# Batched Incremental DSV41 Runner & Live Step Recorder (Stage 1 or Stage 2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_markov_coupled_candidate_lattice_batched(
    model,
    base_logits: torch.Tensor,
    root_toks: Sequence[int],
    *,
    num_candidates: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    noise_id: int = -1,
    parent_mix_k: int = 4,
    compute_exact_scores: bool = False,
    score_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Batched Markov-coupled top-K candidate lattice over `[B, D, V]` draft logits.

    Mathematically identical per slot to `eval_localspark_al.build_markov_coupled_candidate_lattice`:
    - Depth `0`: exact `base_logits[:, 0] + markov_head(root_toks)` distribution.
    - Depth `d >= 1`: marginal mixture over top `parent_mix_k` parents from depth `d - 1`.
    - Optional `exact_scores`: `[B, D, sk + 1, sk]` conditional transition log-probabilities.
    """
    from eval_localspark_al import _apply_top_p_logprobs

    dev = base_logits.device
    bsz, depth, vocab = base_logits.shape
    k_eff = min(int(num_candidates), vocab - 1)
    t_norm = float(temperature) if temperature > 0.0 else 1.0
    mtp_last = model.mtp[-1]

    d_ids = torch.empty((bsz, depth, k_eff), dtype=torch.long, device=dev)
    d_lp = torch.empty((bsz, depth, k_eff), dtype=torch.float32, device=dev)

    # Depth 0: exact root conditioning across the full batch.
    roots_t = torch.tensor([int(r) for r in root_toks], dtype=torch.long, device=dev).view(bsz, 1)
    mk0, _ = mtp_last.markov_head(roots_t)  # [B, 1, V]
    z0 = base_logits[:, 0].float() + mk0[:, 0].float()
    if noise_id >= 0:
        z0[:, noise_id] = float("-inf")
    lp0 = _apply_top_p_logprobs(z0, temperature=t_norm, top_p=top_p)
    d_lp[:, 0], d_ids[:, 0] = lp0.topk(k_eff, dim=-1)

    m_mix = min(int(parent_mix_k), k_eff)
    for d in range(1, depth):
        prev_ids = d_ids[:, d - 1, :m_mix]  # [B, m_mix]
        prev_w = F.softmax(d_lp[:, d - 1, :m_mix], dim=-1)  # [B, m_mix]
        mk_m, _ = mtp_last.markov_head(prev_ids)  # [B, m_mix, V]
        zm = base_logits[:, d].float().unsqueeze(1) + mk_m.float()
        if noise_id >= 0:
            zm[:, :, noise_id] = float("-inf")
        pm = torch.softmax(zm / t_norm, dim=-1)
        mix_p = (prev_w.unsqueeze(-1) * pm).sum(dim=1)  # [B, V]
        lp_d = torch.log(mix_p.clamp_min(1e-30))
        d_lp[:, d], d_ids[:, d] = lp_d.topk(k_eff, dim=-1)

    exact_scores: torch.Tensor | None = None
    if compute_exact_scores:
        sk = min(int(score_k) if score_k is not None else k_eff, k_eff)
        exact_scores = torch.full((bsz, depth, sk + 1, sk), float("-inf"), dtype=torch.float32, device=dev)
        exact_scores[:, 0, sk, :] = d_lp[:, 0, :sk]
        for d in range(1, depth):
            p_ids = d_ids[:, d - 1, :sk]  # [B, sk]
            mk_p, _ = mtp_last.markov_head(p_ids)  # [B, sk, V]
            zp = base_logits[:, d].float().unsqueeze(1) + mk_p.float()
            if noise_id >= 0:
                zp[:, :, noise_id] = float("-inf")
            row_lp = F.log_softmax(zp / t_norm, dim=-1)
            exact_scores[:, d, :sk, :] = row_lp.gather(2, d_ids[:, d, :sk].unsqueeze(1).expand(bsz, sk, sk))

    return d_ids, d_lp, exact_scores


def _local_plus_gathered_comp_attn_with_sink(
    q: torch.Tensor,
    local_kv: torch.Tensor,
    local_mask: torch.Tensor,
    comp_kv: torch.Tensor | None,
    comp_topk_idx: torch.Tensor | None,
    attn_sink: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Unified attention over dense local KV plus gathered top-K compressed KV with `attn_sink`.

    Keeps compressed-KV attention complexity `O(B * M * (N_loc + K_sel))` rather than
    `O(B * M * N_comp)` so 16K-64K recording gathers only the selected `K_sel <= 512` compressed
    keys per query instead of attending densely over all compressed slots.
    """
    from dsv41_core import dense_masked_attn_with_sink

    if comp_kv is None or comp_topk_idx is None or comp_kv.size(1) == 0 or comp_topk_idx.size(-1) == 0:
        return dense_masked_attn_with_sink(q, local_kv, attn_sink, local_mask, softmax_scale)

    bsz, m, h, d = q.shape
    n_loc = local_kv.size(1)
    n_comp = comp_kv.size(1)
    k_sel = comp_topk_idx.size(-1)
    use_bf16_tc = q.dtype == torch.bfloat16 and local_kv.dtype == torch.bfloat16 and comp_kv.dtype == torch.bfloat16

    if use_bf16_tc:
        q_2d = q.reshape(bsz, m * h, d)
        scores_loc = torch.bmm(q_2d, local_kv.transpose(-1, -2)).view(bsz, m, h, n_loc).float() * softmax_scale
    else:
        scores_loc = torch.einsum("bmhd,bnd->bmhn", q.float(), local_kv.float()) * softmax_scale
    scores_loc = scores_loc.masked_fill(~local_mask.unsqueeze(2), float("-inf"))

    valid_k = (comp_topk_idx >= 0) & (comp_topk_idx < n_comp)
    safe_k = comp_topk_idx.clamp(0, n_comp - 1)
    flat_idx = safe_k.reshape(bsz, m * k_sel).unsqueeze(-1).expand(-1, -1, d)
    comp_kv_g = torch.gather(comp_kv, 1, flat_idx).view(bsz, m, k_sel, d)

    if use_bf16_tc:
        scores_comp = torch.matmul(q, comp_kv_g.transpose(-1, -2)).float() * softmax_scale
    else:
        scores_comp = torch.einsum("bmhd,bmkd->bmhk", q.float(), comp_kv_g.float()) * softmax_scale
    scores_comp = scores_comp.masked_fill(~valid_k.unsqueeze(2), float("-inf"))

    sink_col = attn_sink.float().view(1, 1, h, 1).expand(bsz, m, h, 1)
    all_probs = torch.softmax(torch.cat((scores_loc, scores_comp, sink_col), dim=-1), dim=-1)
    probs_loc = all_probs[..., :n_loc]
    probs_comp = all_probs[..., n_loc : n_loc + k_sel]

    if use_bf16_tc:
        o_loc = torch.bmm(probs_loc.to(local_kv.dtype).reshape(bsz, m * h, n_loc), local_kv).view(bsz, m, h, d)
        o_comp = torch.matmul(probs_comp.to(comp_kv_g.dtype), comp_kv_g)
        return (o_loc.float() + o_comp.float()).to(q.dtype)
    o_loc = torch.einsum("bmhn,bnd->bmhd", probs_loc, local_kv.float())
    o_comp = torch.einsum("bmhk,bmkd->bmhd", probs_comp, comp_kv_g.float())
    return (o_loc + o_comp).to(q.dtype)


class BatchedIncrementalDSV41Runner:
    """Batched incremental KV-cached prefill and tree-verification runner for `DSV41Model`.

    Amortizes frozen 40-layer backbone weight reads across `B` active prompt slots simultaneously
    while preserving per-slot causal exactness across heterogeneous sequence lengths, ratio-2 CSA2
    even/odd boundaries, Layer-20 candidate blocks, Engram lookback, and optional One-Pass `[V|P'|D]`
    probes. Trims sliding-window `window_kv` and `target_taps` to the trailing `cfg.window_size`
    tokens per slot to bound KV cache VRAM across concurrent long-context slots.
    """

    def __init__(self, model):
        from eval_localspark_al import IncrementalDSV41Runner

        self.model = model
        self.cfg = model.cfg
        self.mesh = model.mesh
        self.device = model.mesh.device
        self._single_helper = IncrementalDSV41Runner(model)

    @torch.no_grad()
    def _prefill_chunk(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        trim_window: bool = True,
    ):
        from dsv41_core import make_identity_pre_mix
        from eval_localspark_al import IncrementalCacheState
        from fp4_fp8_frozen_autograd import set_module_lora_enabled

        model = self.model
        set_module_lora_enabled(model, False)
        bsz = len(prompts)
        ids_lists = [[int(t) for t in p] for p in prompts]
        lens = [len(p) for p in ids_lists]
        l_max = max(lens)
        win = self.cfg.window_size

        # Right-pad shorter prompts with token 0; strict causal masking ensures positions < lens[b]
        # never depend on any padded position >= lens[b].
        inp = torch.zeros((bsz, l_max), dtype=torch.long, device=self.device)
        for b, seq in enumerate(ids_lists):
            inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

        engram_hashes = model.engram_hash(inp) if model.engram_hash is not None else None
        h = model.embed(inp).unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        pre_mix = make_identity_pre_mix(bsz, l_max, model.hc_mult, self.device)

        final_idx_src = int(self.cfg.index_source_layers[-1]) if self.cfg.index_source_layers else -1
        runtime_state: dict[str, Any] = {
            "compress_kv": {},
            "index_k": {},
            "capture_score_sorted_layer": final_idx_src,
        }
        window_kv_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(bsz)]
        pending_comp_x_per_b: list[dict[int, torch.Tensor | None]] = [{} for _ in range(bsz)]
        layer_kv_source: dict[int, int] = {}
        layer_index_source: dict[int, int] = {}
        last_prefix_topk_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(bsz)]
        last_prefix_topk_ss_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(bsz)]
        taps: dict[int, torch.Tensor] = {}

        for i, layer in enumerate(model.layers):
            if layer.engram is not None and engram_hashes is not None:
                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], None)
            if i in model.target_layer_ids:
                taps[i] = h.mean(dim=2)
            residual = h
            attn_pre, attn_post, attn_comb = layer.hc_mixes(
                h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
            )
            h_in = layer.attn_norm(layer.hc_pre(h, pre_mix))
            if layer.attn.is_kv_source and layer.attn.compress_ratio == 2:
                for b, lb in enumerate(lens):
                    pending_comp_x_per_b[b][i] = h_in[b : b + 1, lb - 1 : lb, :].clone() if (lb % 2 == 1) else None
            h_attn, wkv, p_topk = layer.attn.forward_clean_prefix(h_in, runtime_state)
            h = layer.hc_post(h_attn, residual, attn_post, attn_comb)

            residual = h
            ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(
                h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base
            )
            h_ffn = layer.ffn(layer.ffn_norm(layer.hc_pre(h, attn_pre)))
            h = layer.hc_post(h_ffn, residual, ffn_post, ffn_comb)
            pre_mix = ffn_pre

            for b, lb in enumerate(lens):
                w_start = max(0, lb - win) if trim_window else 0
                window_kv_per_b[b][i] = wkv[b : b + 1, w_start:lb].clone()

            if layer.attn.compress_ratio:
                layer_kv_source[i] = runtime_state["kv_source_id"]
                layer_index_source[i] = runtime_state["index_source_id"]
                if layer.attn.is_index_source and p_topk is not None and layer.attn.indexer is not None:
                    ratio = layer.attn.compress_ratio
                    ss_topk = (
                        runtime_state.get("topk_idxs_score_sorted")
                        if i == final_idx_src
                        else None
                    )
                    for b, lb in enumerate(lens):
                        k_b = min(layer.attn.indexer.index_topk, lb // ratio)
                        last_prefix_topk_per_b[b][i] = p_topk[b, lb - 1 : lb, :k_b].clone()
                        if ss_topk is not None:
                            last_prefix_topk_ss_per_b[b][i] = ss_topk[b, lb - 1 : lb, :k_b].clone()

        h_out = model.norm(model.layers[-1].hc_pre(h, pre_mix))
        b_idx = torch.arange(bsz, device=self.device)
        last_pos = torch.tensor([lb - 1 for lb in lens], dtype=torch.long, device=self.device)
        last_logits_all = model.head(h_out[b_idx, last_pos].unsqueeze(1))[:, 0]  # [B, V]
        ordered_taps = [taps[i] for i in model.target_layer_ids if i in taps]
        taps_cat = torch.cat(ordered_taps, dim=-1) if ordered_taps else h_out.new_empty(bsz, l_max, 0)

        states: list[IncrementalCacheState] = []
        for b, lb in enumerate(lens):
            comp_kv_b: dict[int, torch.Tensor] = {}
            idx_k_b: dict[int, torch.Tensor] = {}
            for kv_src, ckv_all in runtime_state["compress_kv"].items():
                ratio = max(int(self.cfg.compress_ratios[kv_src]), 1)
                n_comp_b = lb // ratio
                comp_kv_b[kv_src] = ckv_all[b : b + 1, :n_comp_b].clone()
                idx_k_b[kv_src] = runtime_state["index_k"][kv_src][b : b + 1, :n_comp_b].clone()
            t_start = max(0, lb - win) if trim_window else 0
            states.append(
                IncrementalCacheState(
                    committed_tokens=ids_lists[b],
                    window_kv=window_kv_per_b[b],
                    compress_kv=comp_kv_b,
                    index_k=idx_k_b,
                    pending_comp_x=pending_comp_x_per_b[b],
                    layer_kv_source=dict(layer_kv_source),
                    layer_index_source=dict(layer_index_source),
                    last_prefix_topk=last_prefix_topk_per_b[b],
                    target_taps=taps_cat[b : b + 1, t_start:lb].clone(),
                    prefill_last_logits=last_logits_all[b].clone(),
                    last_prefix_topk_score_sorted=last_prefix_topk_ss_per_b[b],
                )
            )
        return states

    @torch.no_grad()
    def prefill_batch(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        prefill_token_budget: int = 8192,
        trim_window: bool = True,
    ):
        """Prefill `B` prompts in length-grouped chunks respecting `prefill_token_budget`."""
        n = len(prompts)
        if n == 0:
            return []
        budget = max(1, int(prefill_token_budget))
        order = sorted(range(n), key=lambda idx: (len(prompts[idx]), idx))
        results: list[Any] = [None] * n
        cur_chunk: list[int] = []
        cur_max_len = 0
        for idx in order:
            plen = len(prompts[idx])
            cand_max = max(cur_max_len, plen)
            if cur_chunk and (len(cur_chunk) + 1) * cand_max > budget:
                chunk_states = self._prefill_chunk([prompts[i] for i in cur_chunk], trim_window=trim_window)
                for i, st in zip(cur_chunk, chunk_states):
                    results[i] = st
                cur_chunk = [idx]
                cur_max_len = plen
            else:
                cur_chunk.append(idx)
                cur_max_len = cand_max
        if cur_chunk:
            chunk_states = self._prefill_chunk([prompts[i] for i in cur_chunk], trim_window=trim_window)
            for i, st in zip(cur_chunk, chunk_states):
                results[i] = st
        return results

    @torch.no_grad()
    def forward_tree_step_batch(
        self,
        states: Sequence[Any],
        tree_tokens_batch: Sequence[Sequence[int]],
        tree_parents_batch: Sequence[Sequence[int]],
        *,
        onepass_draft_embeds: torch.Tensor | None = None,
        onepass_d_positions_batch: Sequence[Sequence[int]] | None = None,
        onepass_d_visible_v: Sequence[int] | None = None,
        onepass_draft_routing_mode: str = "verifier_pool",
        onepass_draft_topk: int = 6,
        onepass_lora_on_anchor: bool = False,
        onepass_d_comp_source_nodes: Sequence[int | None] | None = None,
    ):
        """Run exact batched tree verification (or packed One-Pass `[V|P'|D]` draft probe) over `B` slots."""
        import torch.distributed as dist

        from dsv41_core import (
            apply_rotary_emb_outplace,
            make_identity_pre_mix,
            select_candidate_blocks,
        )
        from eval_localspark_al import IncrementalDSV41Runner, StepTrace, validate_and_recompute_tree
        from fp4_fp8_frozen_autograd import set_module_lora_enabled, tp_copy_to_region

        bsz = len(states)
        assert bsz == len(tree_tokens_batch) == len(tree_parents_batch)
        if bsz == 0:
            return []

        model = self.model
        cfg = self.cfg
        dev = self.device
        win = cfg.window_size

        tokens_lists: list[list[int]] = []
        parents_lists: list[list[int]] = []
        depths_lists: list[list[int]] = []
        start_pos_list: list[int] = []
        v_lens: list[int] = []
        v_pos_lists: list[list[int]] = []

        for b in range(bsz):
            raw_toks = [int(x) for x in tree_tokens_batch[b]]
            raw_pars = [int(x) for x in tree_parents_batch[b]]
            # Trim any trailing unused slots (parent < 0 at u >= 1) cleanly if a tree had < n_nodes nodes.
            valid_n = 1
            for u in range(1, len(raw_toks)):
                if raw_pars[u] < 0 or raw_toks[u] < 0:
                    break
                valid_n = u + 1
            toks_b, pars_b, deps_b = validate_and_recompute_tree(raw_toks[:valid_n], raw_pars[:valid_n])
            sp_b = int(states[b].seq_len)
            tokens_lists.append(toks_b)
            parents_lists.append(pars_b)
            depths_lists.append(deps_b)
            start_pos_list.append(sp_b)
            v_lens.append(len(toks_b))
            v_pos_lists.append([sp_b + d for d in deps_b])

        v_max = max(v_lens)
        is_onepass = onepass_draft_embeds is not None
        d_len = int(onepass_draft_embeds.shape[1]) if is_onepass else 0
        m_len = v_max + (1 + d_len if is_onepass else 0)

        positions = torch.zeros((bsz, m_len), dtype=torch.long, device=dev)
        v_ids = torch.zeros((bsz, v_max), dtype=torch.long, device=dev)
        v_valid = torch.zeros((bsz, v_max), dtype=torch.bool, device=dev)
        for b in range(bsz):
            vb = v_lens[b]
            sp_b = start_pos_list[b]
            positions[b, :vb] = torch.tensor(v_pos_lists[b], dtype=torch.long, device=dev)
            if vb < v_max:
                positions[b, vb:v_max] = sp_b
            v_ids[b, :vb] = torch.tensor(tokens_lists[b], dtype=torch.long, device=dev)
            v_valid[b, :vb] = True
            if is_onepass:
                positions[b, v_max] = sp_b
                if onepass_d_positions_batch is not None:
                    d_pos_b = [int(p) for p in onepass_d_positions_batch[b]]
                    assert len(d_pos_b) == d_len
                else:
                    d_pos_b = [sp_b + 1 + j for j in range(d_len)]
                positions[b, v_max + 1 :] = torch.tensor(d_pos_b, dtype=torch.long, device=dev)

        v_pos_t = positions[:, :v_max]  # [B, v_max]
        v_emb = model.embed(v_ids)  # [B, v_max, dim]
        if is_onepass:
            p_emb = v_emb[:, :1, :].clone()
            d_emb = onepass_draft_embeds.to(device=dev, dtype=v_emb.dtype)
            packed_emb = torch.cat((v_emb, p_emb, d_emb), dim=1)
        else:
            packed_emb = v_emb

        h = packed_emb.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        pre_mix = make_identity_pre_mix(bsz, m_len, model.hc_mult, dev)

        # Build batched Engram hashes `[B, M, n_engram_layers, n_hash_cols]` when Engram is enabled.
        engram_hashes: torch.Tensor | None = None
        if model.engram_hash is not None:
            per_slot_eh = []
            for b in range(bsz):
                eh_b, _ = self._single_helper._compute_tree_engram_hashes(
                    states[b].committed_tokens,
                    tokens_lists[b],
                    parents_lists[b],
                    include_p_prime=is_onepass,
                    d_len=d_len,
                )
                assert eh_b is not None
                if v_lens[b] < v_max:
                    pad_v = v_max - v_lens[b]
                    zeros = torch.zeros(
                        (1, pad_v, eh_b.shape[2], eh_b.shape[3]), dtype=eh_b.dtype, device=dev
                    )
                    eh_b = torch.cat((eh_b[:, : v_lens[b]], zeros, eh_b[:, v_lens[b] :]), dim=1)
                per_slot_eh.append(eh_b)
            engram_hashes = torch.cat(per_slot_eh, dim=0)

        # Per-slot ancestry matrices, packed block masks, and committed sliding-window prefix masks.
        anc_batch = torch.zeros((bsz, v_max, v_max), dtype=torch.bool, device=dev)
        p_win_list = [min(sp_b, win - 1) for sp_b in start_pos_list]
        p_win_max = max(p_win_list)
        pref_win_mask = torch.zeros((bsz, m_len, p_win_max), dtype=torch.bool, device=dev)
        block_mask = torch.zeros((bsz, m_len, m_len), dtype=torch.bool, device=dev)

        for b in range(bsz):
            vb = v_lens[b]
            sp_b = start_pos_list[b]
            anc_b = IncrementalDSV41Runner._build_ancestry_matrix(parents_lists[b], dev)
            anc_batch[b, :vb, :vb] = anc_b
            in_win_b = positions[b, None, :] >= (positions[b, :, None] - win + 1)
            block_mask[b, :vb, :vb] = anc_b & in_win_b[:vb, :vb]
            if is_onepass:
                block_mask[b, v_max, v_max] = True
                if onepass_d_visible_v is None:
                    vis_v = list(range(vb))
                else:
                    vis_v = [int(x) for x in onepass_d_visible_v if int(x) < vb]
                if vis_v:
                    vis_idx = torch.tensor(vis_v, dtype=torch.long, device=dev)
                    block_mask[b, v_max + 1 :, vis_idx] = in_win_b[v_max + 1 :, vis_idx]
                block_mask[b, v_max + 1 :, v_max + 1 :] = True

            pw_b = p_win_list[b]
            if pw_b > 0:
                comm_win_pos_b = torch.arange(sp_b - pw_b, sp_b, dtype=torch.long, device=dev)
                pref_win_mask[b, :vb, :pw_b] = comm_win_pos_b[None, :] >= (positions[b, :vb, None] - win + 1)
                if is_onepass:
                    pref_win_mask[b, v_max:, :pw_b] = comm_win_pos_b[None, :] >= (positions[b, v_max:, None] - win + 1)

        if is_onepass:
            set_module_lora_enabled(model, True)
            draft_row_mask: torch.Tensor | None = torch.zeros((bsz, m_len), dtype=torch.bool, device=dev)
            draft_row_mask[:, v_max + 1 :] = True
            lora_row_slice: slice | None = slice(v_max, None) if onepass_lora_on_anchor else slice(v_max + 1, None)
            routing_mode = onepass_draft_routing_mode
            routing_topk: int | None = onepass_draft_topk
        else:
            set_module_lora_enabled(model, False)
            draft_row_mask = None
            lora_row_slice = None
            routing_mode = "none"
            routing_topk = None

        step_window_kv: dict[int, torch.Tensor] = {}
        step_node_h_in: dict[int, torch.Tensor] = {}
        step_tree_comp_kv: dict[int, torch.Tensor] = {}
        step_tree_comp_valid: dict[int, torch.Tensor] = {}
        step_tree_index_k: dict[int, torch.Tensor] = {}
        step_node_topk_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(bsz)]
        step_node_topk_ss_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(bsz)]
        step_taps: dict[int, torch.Tensor] = {}
        final_idx_src = int(self.cfg.index_source_layers[-1]) if self.cfg.index_source_layers else -1

        cur_kv_src = -1
        cur_all_ckv: torch.Tensor | None = None
        cur_all_ik: torch.Tensor | None = None
        cur_n_comm_list: list[int] = [0] * bsz
        cur_n_comm_max = 0
        cur_topk_full_batch: torch.Tensor | None = None
        cand_keep_batch: torch.Tensor | None = None

        for i, layer in enumerate(model.layers):
            if layer.engram is not None and engram_hashes is not None:
                n_eng = v_max + (1 if is_onepass else 0)
                h_eng = layer.engram(
                    h[:, :n_eng],
                    engram_hashes[:, :n_eng, layer.engram.layer_hash_index, :],
                    None,
                )
                h = torch.cat((h_eng, h[:, n_eng:]), dim=1) if n_eng < m_len else h_eng
            if i in model.target_layer_ids:
                step_taps[i] = h[:, :v_max].mean(dim=2)

            residual = h
            attn_pre, attn_post, attn_comb = layer.hc_mixes(
                h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
            )
            h_in = layer.attn_norm(layer.hc_pre(h, pre_mix))

            attn = layer.attn
            freqs = attn.freqs_cis[positions.clamp(0, attn.freqs_cis.size(0) - 1)]
            qr = attn.q_norm(attn._call_proj(attn.wq_a, h_in, lora_row_mask=lora_row_slice))
            q = attn._call_proj(attn.wq_b, qr, lora_row_mask=lora_row_slice).unflatten(
                -1, (attn.n_local_heads, attn.head_dim)
            )
            q = apply_rotary_emb_outplace(q, freqs, attn.rope_head_dim)

            blk_kv = attn.kv_norm(attn._call_proj(attn.wkv, h_in, lora_row_mask=lora_row_slice))
            blk_kv = apply_rotary_emb_outplace(blk_kv, freqs, attn.rope_head_dim)
            blk_kv = tp_copy_to_region(blk_kv, attn.tp_group)
            step_window_kv[i] = blk_kv[:, :v_max]

            pref_kv = blk_kv.new_zeros((bsz, p_win_max, attn.head_dim))
            for b in range(bsz):
                pw_b = p_win_list[b]
                if pw_b > 0:
                    pref_kv[b, :pw_b] = states[b].window_kv[i][0, -pw_b:]

            if attn.compress_ratio:
                ratio = attn.compress_ratio
                if attn.is_kv_source:
                    cur_kv_src = i
                    comp = attn.compressor
                    idxer = attn.indexer
                    assert comp is not None and idxer is not None
                    if ratio == 2:
                        step_node_h_in[i] = h_in[:, :v_max].clone()
                    tree_ckv = h_in.new_zeros((bsz, v_max, attn.head_dim))
                    tree_ik = h_in.new_zeros((bsz, v_max, idxer.index_head_dim))
                    tree_valid = torch.zeros((bsz, v_max), dtype=torch.bool, device=dev)

                    if ratio == 1:
                        latent = comp.norm(comp.wkv(h_in[:, :v_max]))
                        cfreqs = attn.freqs_cis[v_pos_t.clamp(0, attn.freqs_cis.size(0) - 1)]
                        tree_ckv = apply_rotary_emb_outplace(latent, cfreqs, attn.rope_head_dim)
                        k_raw = idxer.k_norm(idxer.wk(latent))
                        tree_ik = apply_rotary_emb_outplace(k_raw, cfreqs, idxer.rope_head_dim)
                        tree_valid = v_valid.clone()
                    else:
                        even_list = []
                        odd_list = []
                        cpos_list = []
                        odd_b_idx = []
                        odd_u_idx = []
                        for b in range(bsz):
                            for u in range(v_lens[b]):
                                if v_pos_lists[b][u] % 2 == 1:
                                    par = parents_lists[b][u]
                                    if par >= 0:
                                        even_h = h_in[b : b + 1, par : par + 1, :]
                                    else:
                                        pend = states[b].pending_comp_x.get(i)
                                        if pend is None:
                                            raise RuntimeError(
                                                f"Layer {i} ratio=2 slot {b} root at odd start_pos={start_pos_list[b]} "
                                                "missing pending_comp_x"
                                            )
                                        even_h = pend
                                    even_list.append(even_h)
                                    odd_list.append(h_in[b : b + 1, u : u + 1, :])
                                    cpos_list.append(v_pos_lists[b][u] - 1)
                                    odd_b_idx.append(b)
                                    odd_u_idx.append(u)
                        if even_list:
                            pair_x = torch.stack(
                                (torch.cat(even_list, dim=1), torch.cat(odd_list, dim=1)), dim=2
                            ).float()  # [1, N_odd, 2, dim]
                            kv_p = comp.wkv(pair_x)
                            sc_p = comp.wgate(pair_x)
                            pooled = (kv_p * sc_p.softmax(dim=2)).sum(dim=2)
                            lat = comp.norm(pooled.to(h_in.dtype))
                            cpos_t = torch.tensor(cpos_list, dtype=torch.long, device=dev)
                            cfreqs = attn.freqs_cis[cpos_t.clamp(0, attn.freqs_cis.size(0) - 1)]
                            ckv_odd = apply_rotary_emb_outplace(lat, cfreqs, attn.rope_head_dim)
                            ik_odd = apply_rotary_emb_outplace(
                                idxer.k_norm(idxer.wk(lat)), cfreqs, idxer.rope_head_dim
                            )
                            b_t = torch.tensor(odd_b_idx, dtype=torch.long, device=dev)
                            u_t = torch.tensor(odd_u_idx, dtype=torch.long, device=dev)
                            tree_ckv[b_t, u_t] = ckv_odd[0]
                            tree_ik[b_t, u_t] = ik_odd[0]
                            tree_valid[b_t, u_t] = True

                    step_tree_comp_kv[i] = tree_ckv
                    step_tree_comp_valid[i] = tree_valid
                    step_tree_index_k[i] = tree_ik

                    # Build padded `[B, n_comm_max + v_max, ...]` compressed KV/index_k once per KV source layer.
                    cur_n_comm_list = [int(states[b].compress_kv[cur_kv_src].size(1)) for b in range(bsz)]
                    cur_n_comm_max = max(cur_n_comm_list)
                    comm_ckv_pad = tree_ckv.new_zeros((bsz, cur_n_comm_max, attn.head_dim))
                    comm_ik_pad = tree_ik.new_zeros((bsz, cur_n_comm_max, idxer.index_head_dim))
                    for b in range(bsz):
                        nc_b = cur_n_comm_list[b]
                        if nc_b > 0:
                            comm_ckv_pad[b, :nc_b] = states[b].compress_kv[cur_kv_src][0]
                            comm_ik_pad[b, :nc_b] = states[b].index_k[cur_kv_src][0]
                    cur_all_ckv = torch.cat((comm_ckv_pad, tree_ckv), dim=1)
                    cur_all_ik = torch.cat((comm_ik_pad, tree_ik), dim=1)

                assert cur_all_ckv is not None and cur_all_ik is not None
                t_valid_batch = step_tree_comp_valid[cur_kv_src]

                if attn.is_index_source and attn.indexer is not None:
                    idxer = attn.indexer
                    n_total_comp = cur_all_ik.size(1)
                    if n_total_comp == 0:
                        cur_topk_full_batch = torch.empty((bsz, m_len, 0), dtype=torch.long, device=dev)
                    else:
                        q_idx = idxer.wq_b(qr[:, :v_max]).unflatten(-1, (idxer.n_local_heads, idxer.index_head_dim))
                        q_idx = apply_rotary_emb_outplace(q_idx, freqs[:, :v_max], idxer.rope_head_dim)
                        w_idx = idxer.weights_proj(h_in[:, :v_max]).float() * (
                            idxer.softmax_scale * (idxer.n_heads**-0.5)
                        )
                        sc_batch = torch.einsum("bshd,btd->bsht", q_idx.float(), cur_all_ik.float())
                        sc_batch = (sc_batch.relu() * w_idx.unsqueeze(-1)).sum(dim=2)  # [B, v_max, n_comm_max + v_max]
                        if idxer.tp_group is not None and dist.is_initialized() and dist.get_world_size(idxer.tp_group) > 1:
                            dist.all_reduce(sc_batch, group=idxer.tp_group)

                        max_abs_comp = max(((p + 1) // ratio for pl in v_pos_lists for p in pl), default=0)
                        k_sel = min(idxer.index_topk, max(max_abs_comp, 1)) if max_abs_comp > 0 else 0

                        if max_abs_comp > 0 and k_sel > 0:
                            cur_n_comm_t = torch.tensor(cur_n_comm_list, dtype=torch.long, device=dev)
                            c_lens_v = ((v_pos_t + 1) // ratio) * v_valid.long()  # [B, v_max]
                            # Allocate `v_max` dummy tail columns so invalid tree slots scatter to unique
                            # out-of-range columns with zero GPU->CPU syncs and zero scatter index collisions.
                            ext_w = max_abs_comp + v_max
                            path_sc_ext = torch.full(
                                (bsz, v_max, ext_w), float("-inf"), dtype=sc_batch.dtype, device=dev
                            )
                            abs_to_global_ext = torch.full((bsz, v_max, ext_w), -1, dtype=torch.long, device=dev)
                            abs_to_local_ext = torch.full((bsz, v_max, ext_w), -1, dtype=torch.long, device=dev)

                            if cur_n_comm_max > 0:
                                comm_col = torch.arange(cur_n_comm_max, dtype=torch.long, device=dev)
                                vis_comm = (
                                    (comm_col[None, None, :] < cur_n_comm_t[:, None, None])
                                    & (comm_col[None, None, :] < c_lens_v.unsqueeze(-1))
                                    & v_valid.unsqueeze(-1)
                                )
                                path_sc_ext[:, :, :cur_n_comm_max] = sc_batch[:, :, :cur_n_comm_max].masked_fill(
                                    ~vis_comm, float("-inf")
                                )
                                comm_idx = comm_col.view(1, 1, cur_n_comm_max).expand(bsz, v_max, cur_n_comm_max)
                                neg_one = torch.full_like(comm_idx, -1)
                                abs_to_global_ext[:, :, :cur_n_comm_max] = torch.where(vis_comm, comm_idx, neg_one)
                                abs_to_local_ext[:, :, :cur_n_comm_max] = torch.where(vis_comm, comm_idx, neg_one)

                            tree_abs_slots = v_pos_t // ratio  # [B, v_max]
                            vis_tree = (
                                anc_batch
                                & t_valid_batch[:, None, :]
                                & v_valid[:, :, None]
                                & (tree_abs_slots[:, None, :] < max_abs_comp)
                            )
                            a_range = torch.arange(v_max, dtype=torch.long, device=dev)
                            dummy_cols = (max_abs_comp + a_range).view(1, 1, v_max).expand(bsz, v_max, v_max)
                            target_col = torch.where(
                                vis_tree,
                                tree_abs_slots[:, None, :].expand(bsz, v_max, v_max),
                                dummy_cols,
                            )
                            path_sc_ext.scatter_(
                                2, target_col, sc_batch[:, :, cur_n_comm_max : cur_n_comm_max + v_max]
                            )
                            tree_global_idx = (cur_n_comm_max + a_range).view(1, 1, v_max).expand(bsz, v_max, v_max)
                            tree_local_idx = (
                                cur_n_comm_t[:, None, None] + a_range.view(1, 1, v_max)
                            ).expand(bsz, v_max, v_max)
                            abs_to_global_ext.scatter_(2, target_col, tree_global_idx)
                            abs_to_local_ext.scatter_(2, target_col, tree_local_idx)

                            path_sc = path_sc_ext[:, :, :max_abs_comp]
                            abs_to_global = abs_to_global_ext[:, :, :max_abs_comp]
                            abs_to_local = abs_to_local_ext[:, :, :max_abs_comp]

                            if (
                                idxer.is_candidate_source
                                and idxer.candidate_topk_blocks > 0
                                and idxer.candidate_block_size > 0
                            ):
                                cand_keep_batch = select_candidate_blocks(
                                    path_sc,
                                    c_lens_v.unsqueeze(-1),
                                    idxer.candidate_topk_blocks,
                                    idxer.candidate_block_size,
                                    return_block_mask=True,
                                )
                            elif idxer.uses_candidates and cand_keep_batch is not None:
                                cand_exp = cand_keep_batch.repeat_interleave(idxer.candidate_block_size, dim=-1)
                                keep_w = min(max_abs_comp, cand_exp.size(-1))
                                path_sc[:, :, :keep_w] = path_sc[:, :, :keep_w].masked_fill(
                                    ~cand_exp[:, :, :keep_w], float("-inf")
                                )

                            want_ss = i == final_idx_src
                            top = path_sc.topk(k_sel, dim=-1, sorted=False)
                            valid_top = (
                                torch.isfinite(top.values)
                                & (top.indices < c_lens_v.unsqueeze(-1))
                                & v_valid.unsqueeze(-1)
                            )
                            sentinel = torch.full_like(top.indices, max_abs_comp)
                            sel_abs_sorted = torch.where(valid_top, top.indices, sentinel).sort(dim=-1).values
                            valid_sorted = sel_abs_sorted < max_abs_comp
                            safe_abs = sel_abs_sorted.clamp(0, max_abs_comp - 1)
                            neg_sel = torch.full_like(safe_abs, -1)
                            v_topk_global_batch = torch.where(
                                valid_sorted, abs_to_global.gather(2, safe_abs), neg_sel
                            )
                            v_topk_local_batch = torch.where(
                                valid_sorted, abs_to_local.gather(2, safe_abs), neg_sel
                            )
                            if want_ss:
                                vals_asc = torch.where(
                                    valid_sorted,
                                    path_sc.gather(2, safe_abs),
                                    torch.full_like(top.values, float("-inf")),
                                )
                                ss_ord = vals_asc.sort(dim=-1, descending=True, stable=True).indices
                                v_topk_ss_local_batch: torch.Tensor | None = v_topk_local_batch.gather(2, ss_ord)
                            else:
                                v_topk_ss_local_batch = None
                        else:
                            v_topk_global_batch = torch.empty((bsz, v_max, 0), dtype=torch.long, device=dev)
                            v_topk_local_batch = torch.empty((bsz, v_max, 0), dtype=torch.long, device=dev)
                            v_topk_ss_local_batch = (
                                torch.empty((bsz, v_max, 0), dtype=torch.long, device=dev)
                                if i == final_idx_src
                                else None
                            )

                        for b in range(bsz):
                            step_node_topk_per_b[b][i] = v_topk_local_batch[b, : v_lens[b]]
                            if v_topk_ss_local_batch is not None:
                                step_node_topk_ss_per_b[b][i] = v_topk_ss_local_batch[b, : v_lens[b]]

                        if is_onepass:
                            p_topk_rows = v_topk_global_batch[:, :1, :]
                            d_rows_list: list[torch.Tensor] = []
                            for b in range(bsz):
                                vb = v_lens[b]
                                nc_b = cur_n_comm_list[b]
                                src_node = (
                                    onepass_d_comp_source_nodes[b]
                                    if onepass_d_comp_source_nodes is not None
                                    else None
                                )
                                if src_node is not None and 0 <= src_node < vb:
                                    d_row = v_topk_global_batch[b, src_node : src_node + 1]
                                else:
                                    prev_tk = states[b].last_prefix_topk.get(i)
                                    if prev_tk is not None and prev_tk.numel() > 0:
                                        d_row = prev_tk.to(device=dev, dtype=torch.long).reshape(1, -1)
                                        if d_row.size(1) < k_sel:
                                            d_row = F.pad(d_row, (0, k_sel - d_row.size(1)), value=-1)
                                        else:
                                            d_row = d_row[:, :k_sel]
                                        d_row = torch.where(
                                            (d_row >= 0) & (d_row < nc_b), d_row, torch.full_like(d_row, -1)
                                        )
                                    else:
                                        d_row = torch.full((1, k_sel), -1, dtype=torch.long, device=dev)
                                d_rows_list.append(d_row.expand(d_len, -1))
                            cur_topk_full_batch = torch.cat(
                                (v_topk_global_batch, p_topk_rows, torch.stack(d_rows_list, dim=0)), dim=1
                            )
                        else:
                            cur_topk_full_batch = v_topk_global_batch

            local_kv = torch.cat((pref_kv, blk_kv), dim=1)
            local_mask = torch.cat((pref_win_mask, block_mask), dim=-1)
            o = _local_plus_gathered_comp_attn_with_sink(
                q,
                local_kv,
                local_mask,
                cur_all_ckv if attn.compress_ratio else None,
                cur_topk_full_batch if attn.compress_ratio else None,
                attn.attn_sink,
                attn.softmax_scale,
            )
            o = apply_rotary_emb_outplace(o, freqs, attn.rope_head_dim, inverse=True)
            h_attn = attn._project_output(o, lora_row_mask=lora_row_slice)
            h = layer.hc_post(h_attn, residual, attn_post, attn_comb)

            residual = h
            ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(
                h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base
            )
            h_ffn_in = layer.ffn_norm(layer.hc_pre(h, attn_pre))
            h_ffn = layer.ffn(
                h_ffn_in,
                draft_routing_mode=routing_mode,
                draft_row_mask=draft_row_mask,
                draft_topk=routing_topk,
            )
            h = layer.hc_post(h_ffn, residual, ffn_post, ffn_comb)
            pre_mix = ffn_pre

        h_final = model.norm(model.layers[-1].hc_pre(h, pre_mix))
        v_logits_batch = model.head(h_final[:, :v_max])  # [B, v_max, vocab]
        d_hidden_batch = h_final[:, v_max + 1 :] if is_onepass else None
        d_logits_batch = model.head(d_hidden_batch) if (is_onepass and d_hidden_batch is not None) else None

        ordered_taps = [step_taps[i] for i in model.target_layer_ids if i in step_taps]
        taps_cat = torch.cat(ordered_taps, dim=-1) if ordered_taps else h_final.new_empty(bsz, v_max, 0)

        traces: list[StepTrace] = []
        for b in range(bsz):
            vb = v_lens[b]
            traces.append(
                StepTrace(
                    tree_tokens=tokens_lists[b],
                    tree_parents=parents_lists[b],
                    tree_depths=depths_lists[b],
                    start_pos=start_pos_list[b],
                    v_logits=v_logits_batch[b, :vb],
                    d_hidden=d_hidden_batch[b] if d_hidden_batch is not None else None,
                    d_logits=d_logits_batch[b] if d_logits_batch is not None else None,
                    window_kv={lid: w[b : b + 1, :vb] for lid, w in step_window_kv.items()},
                    node_h_in={lid: x[b : b + 1, :vb] for lid, x in step_node_h_in.items()},
                    tree_comp_kv={lid: c[b : b + 1, :vb] for lid, c in step_tree_comp_kv.items()},
                    tree_comp_valid={lid: v[b, :vb] for lid, v in step_tree_comp_valid.items()},
                    tree_index_k={lid: k[b : b + 1, :vb] for lid, k in step_tree_index_k.items()},
                    node_topk=step_node_topk_per_b[b],
                    target_taps=taps_cat[b : b + 1, :vb],
                    node_topk_score_sorted=step_node_topk_ss_per_b[b],
                )
            )
        return traces

    @torch.no_grad()
    def commit_accepted_path(
        self,
        state: Any,
        trace: Any,
        accepted_nodes: Sequence[int],
        *,
        trim_window: bool = True,
    ) -> None:
        """Commit strictly the accepted path into `state`, optionally trimming sliding-window tails."""
        self._single_helper.commit_accepted_path(state, trace, accepted_nodes)
        if trim_window:
            win = self.cfg.window_size
            for lid, wkv in state.window_kv.items():
                if wkv.size(1) > win:
                    state.window_kv[lid] = wkv[:, -win:].contiguous()
            if state.target_taps.size(1) > win:
                state.target_taps = state.target_taps[:, -win:].contiguous()


@dataclass
class _ActiveRecordSlot:
    orig_p_idx: int
    group_id: str
    req_seed: int
    state: Any
    root_tok: int
    generated_stream: list[int] = field(default_factory=list)
    pending_steps: list[dict[str, Any]] = field(default_factory=list)
    carry: tuple[torch.Tensor, torch.Tensor] | None = None


def _finalize_recorded_prompt(
    recorder: TreeStepRecorder | None,
    *,
    orig_p_idx: int,
    group_id: str,
    generated_stream: list[int],
    pending_steps: list[dict[str, Any]],
    root_tok: int,
    eos_id: int,
    depth: int,
) -> tuple[int, int]:
    """Flush a finished prompt's pending steps into `recorder` at a clean prompt boundary."""
    if root_tok != eos_id:
        generated_stream.append(root_tok)
    if recorder is None:
        return 0, 0
    req_id = recorder.add_request(group_id)
    added_steps = 0
    added_accepted = 0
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
            auto_flush=False,
        )
        added_steps += 1
        added_accepted += int(st["accepted"])
    recorder.mark_prompt_completed(orig_p_idx, group_id)
    recorder.maybe_flush()
    return added_steps, added_accepted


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
    record_batch_size: int = 16,
    record_shard_size: int = 4096,
    prefill_token_budget: int = 8192,
    parent_mix_k: int = 4,
    resume_record: bool = False,
    seed: int = 1234,
    global_kv_index_policy: str = "L36_step0",
) -> Path:
    """Record draft-verify tree steps from a Stage 1 or Stage 2 `DSV41Model`.

    When `record_batch_size > 1`, buckets prompts by length and executes batched prefill, batched
    drafting, and batched tree verification with continuous slot retirement/refill, amortizing
    frozen backbone weight reads across active slots while preserving exact per-slot parity with
    `record_batch_size == 1`. Supports atomic shard-level checkpoint/resume via `resume_record=True`.
    """
    from eval_localspark_al import (
        IncrementalDSV41Runner,
        _gather_state_global_kv,
        build_draft_carry_tape,
        build_markov_coupled_candidate_lattice,
        tp_broadcast_obj,
        update_hybrid_tree_carry,
    )
    from fp4_fp8_frozen_autograd import set_module_lora_enabled

    mesh = model.mesh
    device = mesh.device
    cfg = model.cfg
    _validate_prompt_lengths_for_record(prompts, max_seq_len=cfg.max_seq_len, n_nodes=n_nodes)
    vocab = cfg.vocab_size
    rec_k = min(max(candidates, record_topk), vocab - 1)
    sampler = GumbelSampleMatch(temperature=temperature, top_p=top_p)
    has_tap = (
        drafter_kind == "stage1_dspark"
        and len(model.mtp) > 0
        and model.get_global_kv_tap()[0] is not None
    )

    # Collective full_weight() must execute on every TP rank before rank 0 writes disk.
    emb_path = Path(output_dir) / "input_embeddings.pt"
    need_save_emb = bool(tp_broadcast_obj(mesh, not (resume_record and emb_path.is_file())))
    recorder = (
        TreeStepRecorder(
            output_dir,
            rank=mesh.dp_rank,
            tree_nodes=n_nodes,
            tree_stock_candidates=stock_candidates,
            backend=drafter_kind,
            shard_size=record_shard_size,
            resume=resume_record,
        )
        if mesh.is_tp_main
        else None
    )
    if need_save_emb:
        full_emb = model.embed.full_weight()
        if mesh.is_main and recorder is not None:
            recorder.save_embeddings(full_emb)
        del full_emb

    completed_keys: set[tuple[int, str]] = (
        set(recorder.completed_prompt_keys) if (resume_record and recorder is not None) else set()
    )
    completed_keys = set(tp_broadcast_obj(mesh, sorted(completed_keys)))

    mask_id = cfg.dspark_noise_token_id if drafter_kind == "stage1_dspark" else cfg.solospec_mask_token_id
    eos_id = cfg.eos_token_id
    if drafter_kind == "stage1_dspark":
        draft_block_len = int(block_len) if block_len > 0 else max(n_nodes - 1, n_nodes)
        depth = min(n_nodes - 1, draft_block_len)
    else:
        depth = n_nodes - 1
        draft_block_len = depth

    indexed_prompts = [(p_idx, gid, p_ids) for p_idx, (gid, p_ids) in enumerate(prompts)]
    remaining_prompts = [item for item in indexed_prompts if (item[0], item[1]) not in completed_keys]

    t0 = time.perf_counter()
    total_steps = recorder.total_flushed_steps if (resume_record and recorder is not None) else 0
    total_accepted = recorder.total_flushed_accepted if (resume_record and recorder is not None) else 0
    done_prompts = len(completed_keys)
    use_lora_in_draft = len(model.lora_modules()) > 0
    eff_record_bs = max(1, int(record_batch_size))

    if mesh.is_main and resume_record and done_prompts > 0:
        print(
            f"[litetree-record] resuming dp0: {done_prompts}/{len(prompts)} prompts already flushed "
            f"({total_steps} steps); {len(remaining_prompts)} prompts remaining.",
            flush=True,
        )

    def _maybe_log_progress() -> None:
        if mesh.is_main and (done_prompts % 5 == 0 or done_prompts == len(prompts)):
            el = time.perf_counter() - t0
            mean_tau = 1.0 + (total_accepted / max(total_steps, 1))
            print(
                f"[litetree-record] dp0 prompt {done_prompts}/{len(prompts)} (B={eff_record_bs}) "
                f"dp0_steps={total_steps} est_global_steps={total_steps * mesh.dp_size} "
                f"dp0_tau={mean_tau:.3f} elapsed={el:.1f}s ({(total_steps * mesh.dp_size) / max(el, 1e-6):.1f} steps/s)",
                flush=True,
            )

    if eff_record_bs == 1:
        runner = IncrementalDSV41Runner(model)
        for p_idx, group_id, prompt_ids in remaining_prompts:
            state = runner.prefill(prompt_ids)
            req_seed = int(seed) + int(p_idx) * 100003
            if mesh.is_tp_main:
                root_tok, _ = sampler.sample_at_position(state.prefill_last_logits, req_seed, state.seq_len)
            else:
                root_tok = 0
            root_tok = int(tp_broadcast_obj(mesh, root_tok))

            generated_stream: list[int] = []
            pending_steps: list[dict[str, Any]] = []
            carry: tuple[torch.Tensor, torch.Tensor] | None = None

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

                    global_kv, global_kv_valid = (
                        _gather_state_global_kv(
                            state, cfg, device, index_policy=global_kv_index_policy
                        )
                        if has_tap
                        else (None, None)
                    )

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
                    draft_h = probe.d_hidden
                    draft_logits = probe.d_logits.float()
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
                        parent_mix_k=parent_mix_k,
                        compute_exact_scores=True,
                        score_k=candidates,
                    )
                else:
                    d_ids_top = d_lp = None

                if mesh.is_tp_main:
                    if drafter_kind != "stage1_dspark":
                        draft_lp_all = F.log_softmax(draft_logits, dim=-1)
                        d_lp, d_ids_top = draft_lp_all.topk(rec_k, dim=-1)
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
                generated_stream.extend(committed_toks)
                root_tok = bonus
                if eos_id in committed_toks:
                    break

            add_s, add_a = _finalize_recorded_prompt(
                recorder,
                orig_p_idx=p_idx,
                group_id=group_id,
                generated_stream=generated_stream,
                pending_steps=pending_steps,
                root_tok=root_tok,
                eos_id=eos_id,
                depth=depth,
            )
            total_steps += add_s
            total_accepted += add_a
            done_prompts += 1
            _maybe_log_progress()
    else:
        batched_runner = BatchedIncrementalDSV41Runner(model)
        # Length buckets prevent mixing 32K prompts with short prompts inside the same active batch.
        short_items = [x for x in remaining_prompts if len(x[2]) <= 4096]
        mid_items = [x for x in remaining_prompts if 4096 < len(x[2]) <= 16384]
        long_items = [x for x in remaining_prompts if len(x[2]) > 16384]
        buckets = [
            (sorted(short_items, key=lambda x: (len(x[2]), x[0])), eff_record_bs),
            (sorted(mid_items, key=lambda x: (len(x[2]), x[0])), min(eff_record_bs, 16)),
            (sorted(long_items, key=lambda x: (len(x[2]), x[0])), min(eff_record_bs, 4)),
        ]

        for bucket_prompts, bucket_bs in buckets:
            if not bucket_prompts:
                continue
            pending_q: deque[tuple[int, str, list[int]]] = deque(bucket_prompts)
            active: list[_ActiveRecordSlot] = []

            def _refill_active() -> None:
                nonlocal done_prompts, total_steps, total_accepted
                while len(active) < bucket_bs and pending_q:
                    n_take = min(bucket_bs - len(active), len(pending_q))
                    batch_items = [pending_q.popleft() for _ in range(n_take)]
                    states = batched_runner.prefill_batch(
                        [item[2] for item in batch_items],
                        prefill_token_budget=prefill_token_budget,
                        trim_window=True,
                    )
                    if mesh.is_tp_main:
                        roots_pkt = [
                            int(
                                sampler.sample_at_position(
                                    states[j].prefill_last_logits,
                                    int(seed) + int(batch_items[j][0]) * 100003,
                                    states[j].seq_len,
                                )[0]
                            )
                            for j in range(n_take)
                        ]
                    else:
                        roots_pkt = None
                    root_toks = tp_broadcast_obj(mesh, roots_pkt)
                    for j, (orig_idx, gid, _) in enumerate(batch_items):
                        r_tok = int(root_toks[j])
                        st = states[j]
                        if r_tok == eos_id or st.seq_len + n_nodes + 4 >= cfg.max_seq_len:
                            add_s, add_a = _finalize_recorded_prompt(
                                recorder,
                                orig_p_idx=orig_idx,
                                group_id=gid,
                                generated_stream=[],
                                pending_steps=[],
                                root_tok=r_tok,
                                eos_id=eos_id,
                                depth=depth,
                            )
                            total_steps += add_s
                            total_accepted += add_a
                            done_prompts += 1
                            _maybe_log_progress()
                        else:
                            active.append(
                                _ActiveRecordSlot(
                                    orig_p_idx=orig_idx,
                                    group_id=gid,
                                    req_seed=int(seed) + int(orig_idx) * 100003,
                                    state=st,
                                    root_tok=r_tok,
                                )
                            )

            _refill_active()
            while active:
                b_act = len(active)
                anchors = [int(slot.state.seq_len) for slot in active]
                record_flags = [len(slot.generated_stream) < max_new_tokens for slot in active]

                if drafter_kind == "stage1_dspark":
                    set_module_lora_enabled(model, use_lora_in_draft)
                    win_lens = [min(cfg.window_size, a) for a in anchors]
                    p_max = max(win_lens)
                    tap_dim = active[0].state.target_taps.shape[-1]
                    tap_dtype = active[0].state.target_taps.dtype
                    main_win = torch.zeros((b_act, p_max, tap_dim), dtype=tap_dtype, device=device)
                    main_pos = torch.zeros((b_act, p_max), dtype=torch.long, device=device)
                    main_valid = torch.zeros((b_act, p_max), dtype=torch.bool, device=device)
                    for j, slot in enumerate(active):
                        wl = win_lens[j]
                        main_win[j, :wl] = slot.state.target_taps[0, -wl:]
                        main_pos[j, :wl] = torch.arange(anchors[j] - wl, anchors[j], dtype=torch.long, device=device)
                        main_valid[j, :wl] = True

                    if all(slot.carry is None for slot in active):
                        blk_ids = torch.full((b_act, draft_block_len), mask_id, dtype=torch.long, device=device)
                        for j, slot in enumerate(active):
                            blk_ids[j, 0] = slot.root_tok
                        blk_embeds = model.embed(blk_ids)
                    else:
                        k_c = next(slot.carry[0].shape[1] for slot in active if slot.carry is not None)
                        c_ids_all = torch.full((b_act, draft_block_len, k_c), mask_id, dtype=torch.long, device=device)
                        c_probs_all = torch.zeros((b_act, draft_block_len, k_c), dtype=torch.float32, device=device)
                        for j, slot in enumerate(active):
                            if slot.carry is None:
                                c_ids_all[j, 0, 0] = slot.root_tok
                                c_probs_all[j, :, 0] = 1.0
                            else:
                                c_ids_all[j] = slot.carry[0].to(device)
                                c_probs_all[j] = slot.carry[1].to(device)
                        blk_embeds = model.soft_embed(c_ids_all, c_probs_all)

                    blk_pos = torch.stack(
                        [torch.arange(a, a + draft_block_len, dtype=torch.long, device=device) for a in anchors], dim=0
                    )
                    blk_valid = torch.ones((b_act, draft_block_len), dtype=torch.bool, device=device)

                    global_kv = global_kv_valid = None
                    if has_tap and cfg.kv_source_layers and cfg.index_source_layers:
                        per_slot_gkv = [
                            _gather_state_global_kv(
                                slot.state, cfg, device, index_policy=global_kv_index_policy
                            )
                            for slot in active
                        ]
                        k_max_g = max(
                            (int(gkv.size(1)) for gkv, _ in per_slot_gkv if gkv is not None),
                            default=0,
                        )
                        if k_max_g > 0:
                            kv_dtype = next(
                                (gkv.dtype for gkv, _ in per_slot_gkv if gkv is not None),
                                torch.bfloat16,
                            )
                            global_kv = torch.zeros((b_act, k_max_g, cfg.head_dim), dtype=kv_dtype, device=device)
                            global_kv_valid = torch.zeros((b_act, k_max_g), dtype=torch.bool, device=device)
                            for j, (gkv_j, gval_j) in enumerate(per_slot_gkv):
                                if gkv_j is not None and gval_j is not None and gkv_j.size(1) > 0:
                                    k_j = int(gkv_j.size(1))
                                    global_kv[j, :k_j] = gkv_j[0]
                                    global_kv_valid[j, :k_j] = gval_j[0]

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
                    draft_h_batch = normed_h[:, :depth]  # [B, D, H]
                    draft_logits_full_batch = model.head(normed_h).float()  # [B, draft_block_len, V]
                    draft_logits_full_batch[:, :, mask_id] = float("-inf")
                    draft_logits_batch = draft_logits_full_batch[:, :depth]
                else:
                    d_ids_mask = torch.full((b_act, depth), mask_id, dtype=torch.long, device=device)
                    d_embeds = model.embed(d_ids_mask)
                    probes = batched_runner.forward_tree_step_batch(
                        [slot.state for slot in active],
                        [[slot.root_tok] for slot in active],
                        [[-1] for _ in active],
                        onepass_draft_embeds=d_embeds,
                        onepass_d_positions_batch=[[a + 1 + j for j in range(depth)] for a in anchors],
                        onepass_d_visible_v=[0],
                        onepass_draft_routing_mode=draft_routing_mode,
                        onepass_draft_topk=draft_topk,
                    )
                    draft_h_batch = torch.stack([p.d_hidden for p in probes], dim=0)
                    draft_logits_batch = torch.stack([p.d_logits.float() for p in probes], dim=0)
                    draft_logits_batch[:, :, mask_id] = float("-inf")
                    draft_logits_full_batch = draft_logits_batch

                exact_mk_scores_batch: torch.Tensor | None = None
                if drafter_kind == "stage1_dspark":
                    d_ids_top_b, d_lp_b, exact_mk_scores_batch = build_markov_coupled_candidate_lattice_batched(
                        model,
                        draft_logits_batch,
                        [slot.root_tok for slot in active],
                        num_candidates=rec_k,
                        temperature=temperature,
                        top_p=top_p,
                        noise_id=mask_id,
                        parent_mix_k=parent_mix_k,
                        compute_exact_scores=True,
                        score_k=candidates,
                    )
                else:
                    d_ids_top_b = d_lp_b = None

                if mesh.is_tp_main:
                    if drafter_kind != "stage1_dspark":
                        draft_lp_all = F.log_softmax(draft_logits_batch, dim=-1)
                        d_lp_b, d_ids_top_b = draft_lp_all.topk(rec_k, dim=-1)
                    assert d_lp_b is not None and d_ids_top_b is not None
                    if exact_mk_scores_batch is not None:
                        sc_b = exact_mk_scores_batch
                    else:
                        sc_b = stock_scores(d_lp_b[:, :, :candidates], stock_candidates)
                    rk_b, par_b, dep_b = build_trees(sc_b.double(), n_nodes)
                    t_toks_b = node_tokens(
                        d_ids_top_b[:, :, :candidates],
                        torch.tensor([slot.root_tok for slot in active], dtype=torch.long, device=device),
                        rk_b,
                        dep_b,
                    )
                    tree_pkts = [
                        (
                            [int(x) for x in t_toks_b[j].tolist()],
                            [int(x) for x in par_b[j].tolist()],
                            [int(x) for x in dep_b[j].tolist()],
                        )
                        for j in range(b_act)
                    ]
                else:
                    tree_pkts = None
                tree_pkts = tp_broadcast_obj(mesh, tree_pkts)

                traces = batched_runner.forward_tree_step_batch(
                    [slot.state for slot in active],
                    [pkt[0] for pkt in tree_pkts],
                    [pkt[1] for pkt in tree_pkts],
                )

                if mesh.is_tp_main:
                    ver_pkts = []
                    node_arrays: list[tuple[np.ndarray, np.ndarray, int]] = []
                    for j, slot in enumerate(active):
                        t_toks_list, t_par_list, t_dep_list = tree_pkts[j]
                        trace_j = traces[j]
                        n_ids_arr = np.full((n_nodes, rec_k), -1, dtype=np.int32)
                        n_lp_arr = np.full((n_nodes, rec_k), float("-inf"), dtype=np.float32)
                        node_samples = [-1] * n_nodes
                        for t in range(len(trace_j.tree_tokens)):
                            if t > 0 and t_par_list[t] < 0:
                                continue
                            next_pos = anchors[j] + t_dep_list[t] + 1
                            samp_tok, cut_lp = sampler.sample_at_position(trace_j.v_logits[t], slot.req_seed, next_pos)
                            node_samples[t] = samp_tok
                            vlp, vids = cut_lp.topk(rec_k, dim=-1)
                            n_ids_arr[t] = vids.cpu().numpy().astype(np.int32)
                            n_lp_arr[t] = vlp.cpu().numpy().astype(np.float32)

                        children = {}
                        for t in range(1, len(trace_j.tree_tokens)):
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
                        ver_pkts.append((accepted_path, bonus))
                        node_arrays.append((n_ids_arr, n_lp_arr, acc_count))
                else:
                    ver_pkts = None
                    node_arrays = []
                ver_pkts = tp_broadcast_obj(mesh, ver_pkts)

                next_active: list[_ActiveRecordSlot] = []
                for j, slot in enumerate(active):
                    t_toks_list, t_par_list, _ = tree_pkts[j]
                    accepted_path, bonus = ver_pkts[j]
                    trace_j = traces[j]

                    if record_flags[j] and recorder is not None:
                        assert d_ids_top_b is not None and d_lp_b is not None
                        n_ids_arr, n_lp_arr, acc_count = node_arrays[j]
                        slot.pending_steps.append(
                            {
                                "gen_offset": len(slot.generated_stream),
                                "root": int(slot.root_tok),
                                "draft_ids": d_ids_top_b[j].cpu().numpy(),
                                "draft_logprobs": d_lp_b[j].cpu().numpy(),
                                "hidden_bf16": draft_h_batch[j].to(torch.bfloat16).cpu(),
                                "tree_tokens": np.asarray(t_toks_list, dtype=np.int32),
                                "tree_parents": np.asarray(t_par_list, dtype=np.int32),
                                "node_ids": n_ids_arr,
                                "node_logprobs": n_lp_arr,
                                "accepted": int(acc_count),
                            }
                        )

                    if drafter_kind == "stage1_dspark" and use_carry:
                        draft_carry = build_draft_carry_tape(
                            draft_logits_full_batch[j],
                            block_len=draft_block_len,
                            carry_topk=carry_topk,
                            mask_id=mask_id,
                            temperature=max(temperature, 1.0),
                        )
                        slot.carry = update_hybrid_tree_carry(
                            trace_j.v_logits,
                            t_par_list[: len(trace_j.tree_tokens)],
                            accepted_path,
                            bonus,
                            draft_carry,
                            block_len=draft_block_len,
                            carry_topk=carry_topk,
                            mask_id=mask_id,
                            temperature=max(temperature, 1.0),
                        )
                    else:
                        slot.carry = None

                    batched_runner.commit_accepted_path(slot.state, trace_j, accepted_path, trim_window=True)
                    committed_toks = [t_toks_list[n] for n in accepted_path]
                    slot.generated_stream.extend(committed_toks)
                    slot.root_tok = bonus

                    finished = (
                        (eos_id in committed_toks)
                        or (slot.root_tok == eos_id)
                        or (len(slot.generated_stream) >= max_new_tokens + depth)
                        or (slot.state.seq_len + n_nodes + 4 >= cfg.max_seq_len)
                    )
                    if finished:
                        add_s, add_a = _finalize_recorded_prompt(
                            recorder,
                            orig_p_idx=slot.orig_p_idx,
                            group_id=slot.group_id,
                            generated_stream=slot.generated_stream,
                            pending_steps=slot.pending_steps,
                            root_tok=slot.root_tok,
                            eos_id=eos_id,
                            depth=depth,
                        )
                        slot.state = None
                        total_steps += add_s
                        total_accepted += add_a
                        done_prompts += 1
                        _maybe_log_progress()
                    else:
                        next_active.append(slot)

                active = next_active
                _refill_active()

    if recorder is not None:
        recorder.close()
    return Path(output_dir)


def _load_mtp_merge_manifest(mtp_merged_path: str | Path | None) -> dict[str, Any] | None:
    """Read `merge_manifest.json` adjacent to an `mtp_merged.safetensors` file or directory, if present."""
    if not mtp_merged_path:
        return None
    p = Path(mtp_merged_path)
    manifest_path = (p / "merge_manifest.json") if p.is_dir() else (p.parent / "merge_manifest.json")
    if not manifest_path.is_file():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _resolve_record_defaults_from_manifest(
    mtp_merged_path: str | Path | None,
    *,
    block_len: int,
    use_carry: bool | None,
) -> tuple[int, bool, dict[str, Any] | None]:
    """Resolve `block_len` and `use_carry` for Stage-1 recording from `merge_manifest.json` and CLI overrides.

    When `--mtp-merged` / `--mtp-merged-dir` is supplied:
      - `block_len` defaults to `manifest["block_len"]` when `--block-len` is 0 (auto).
      - `use_carry` defaults to `manifest.get("carry_enabled", False)` unless explicitly overridden via
        `--use-carry` or `--no-carry`.
    Without `--mtp-merged`, `use_carry` defaults to `True` unless `--no-carry` is passed.
    """
    manifest = _load_mtp_merge_manifest(mtp_merged_path)
    resolved_block_len = int(block_len)
    if resolved_block_len <= 0 and manifest is not None and manifest.get("block_len"):
        cand_bl = int(manifest["block_len"])
        if cand_bl > 0:
            resolved_block_len = cand_bl
    if use_carry is not None:
        resolved_use_carry = bool(use_carry)
    elif mtp_merged_path is not None:
        resolved_use_carry = bool(manifest.get("carry_enabled", False)) if manifest is not None else False
    else:
        resolved_use_carry = True
    return resolved_block_len, resolved_use_carry, manifest


def _validate_prompt_lengths_for_record(
    prompts: Sequence[tuple[str, Sequence[int]]],
    *,
    max_seq_len: int,
    n_nodes: int,
) -> None:
    """Fail fast before model execution if any prompt exceeds `--max-seq-len` recording headroom."""
    too_long: list[tuple[str, int]] = []
    for gid, p_ids in prompts:
        plen = len(p_ids)
        if plen + n_nodes + 4 >= max_seq_len:
            too_long.append((gid, plen))
    if too_long:
        worst_gid, max_len = max(too_long, key=lambda x: x[1])
        min_required = max_len + n_nodes + 5
        raise ValueError(
            f"Prompt corpus contains {len(too_long)} prompt(s) exceeding recording headroom: "
            f"longest prompt {worst_gid!r} has {max_len} tokens, requiring "
            f"len + n_nodes({n_nodes}) + 4 = {max_len + n_nodes + 4} < max_seq_len={max_seq_len}. "
            f"Pass --max-seq-len {min_required} (or larger), or filter oversized prompts."
        )


def _load_markov_init_weights(safetensors_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load only the final-stage Markov `(embed, head)` weight pair via memory-mapped `safe_open`.

    Resolves the highest complete `mtp.<idx>.markov_head.{embed,head}.weight` stage (with optional
    `model.` prefix) or sidecar `markov_{embed,head}.weight` keys without reading unrelated tensors.
    """
    p = Path(safetensors_path)
    if p.is_dir():
        for cand_name in ("stage1_heads.safetensors", "mtp_merged.safetensors", "markov_fusion.safetensors"):
            cand = p / cand_name
            if cand.is_file():
                p = cand
                break
        else:
            raise FileNotFoundError(
                f"No stage1_heads.safetensors, mtp_merged.safetensors, or markov_fusion.safetensors found in {p}"
            )
    if not p.is_file():
        raise FileNotFoundError(f"Markov init safetensors not found: {p}")

    stage_pat = re.compile(r"^(?:model\.)?mtp\.(\d+)\.markov_head\.(embed|head)\.weight$")
    stages: dict[int, dict[str, str]] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            m = stage_pat.match(k)
            if m is not None:
                stages.setdefault(int(m.group(1)), {})[m.group(2)] = k
        complete = sorted(idx for idx, pair in stages.items() if "embed" in pair and "head" in pair)
        if complete:
            last_stage = complete[-1]
            return f.get_tensor(stages[last_stage]["embed"]), f.get_tensor(stages[last_stage]["head"])
        if "markov_embed.weight" in keys and "markov_head.weight" in keys:
            return f.get_tensor("markov_embed.weight"), f.get_tensor("markov_head.weight")
        raise KeyError(
            f"Could not locate Markov transition weights (`mtp.<last>.markov_head.{{embed,head}}.weight` "
            f"or `markov_{{embed,head}}.weight`) in {p}; sample keys={keys[:10]}"
        )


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
    ap.add_argument(
        "--mtp-merged",
        "--mtp-merged-dir",
        dest="mtp_merged",
        default=None,
        help="Optional merged Stage 1 mtp_merged.safetensors or parent dir (for --mode record).",
    )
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
    ap.add_argument("--max-seq-len", type=int, default=65536)
    ap.add_argument("--record-topk", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument(
        "--block-len",
        type=int,
        default=0,
        help="Explicit Stage 1 MTP block length (0 = inherit from merge_manifest.json when --mtp-merged is set, else auto).",
    )
    ap.add_argument(
        "--use-carry",
        dest="use_carry",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable soft Prediction Carry during Stage 1 recording (default: inherit carry_enabled from merge_manifest.json for --mtp-merged, else True).",
    )
    ap.add_argument(
        "--no-carry",
        dest="use_carry",
        action="store_false",
        help="Alias for --no-use-carry: disable soft Prediction Carry during Stage 1 recording.",
    )
    ap.add_argument("--record-batch-size", type=int, default=16, help="Concurrent prompt batch size for recording (1 = single-prompt).")
    ap.add_argument("--record-shard-size", type=int, default=4096, help="Flush threshold (steps) per recorded shard.")
    ap.add_argument("--prefill-token-budget", type=int, default=8192, help="Max tokens per batched prefill chunk.")
    ap.add_argument("--parent-mix-k", type=int, default=4, help="Parent shortlist mixture width during recording (1 matches serving).")
    ap.add_argument(
        "--tap-placement",
        choices=["post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"],
        default=None,
        help="Optional override for GlobalKVTap placement (auto-read from merge_manifest.json when omitted).",
    )
    ap.add_argument(
        "--global-kv-index-policy",
        choices=["L36_step0", "L36_widen3", "L36_widen8"],
        default=None,
        help="Optional override for GlobalKVTap index policy (auto-read from merge_manifest.json when omitted).",
    )
    ap.add_argument("--resume-record", action="store_true", help="Resume recording from flushed shard checkpoints in --output-dir.")
    ap.add_argument("--no-native-kernels", action="store_true")
    # Training options (`--mode train`):
    ap.add_argument("--val-fraction", "--val-frac", dest="val_fraction", type=float, default=0.075, help="Prompt-grouped validation split fraction (default: 0.075).")
    ap.add_argument("--test-fraction", "--test-frac", dest="test_fraction", type=float, default=0.075, help="Prompt-grouped held-out test split fraction (default: 0.075; 0 disables).")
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
    ap.add_argument("--warmup-ratio", type=float, default=0.04, help="Warmup fraction of total optimizer steps when --warmup-steps is 0.")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Explicit warmup step override (>0 disables --warmup-ratio).")
    ap.add_argument("--warmup", type=int, default=None, dest="warmup_legacy", help="Deprecated alias for --warmup-steps.")
    ap.add_argument("--min-warmup-steps", type=int, default=10, help="Minimum warmup steps when using --warmup-ratio.")
    ap.add_argument("--swa-last-k", type=int, default=0, help="Average last K post-warmup epochs in SWA (0 = all post-warmup epochs).")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="Post-warmup online EMA decay over trainable TreeHead params (0 = disable).")
    ap.add_argument("--fuse-dspark-markov", action="store_true")
    ap.add_argument(
        "--freeze-markov",
        "--freeze-markov-tables",
        dest="freeze_markov",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze pretrained markov_embed and markov_head tables (default: True).",
    )
    ap.add_argument(
        "--unfreeze-markov",
        dest="freeze_markov",
        action="store_false",
        help="Ablation toggle: unfreeze markov_embed and markov_head tables.",
    )
    ap.add_argument(
        "--freeze-gate0",
        "--freeze-depth0-markov-gate",
        dest="freeze_gate0",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pin markov_gate_logits[0] = -10.0 and freeze depth-0 gate (default: True).",
    )
    ap.add_argument(
        "--unfreeze-gate0",
        dest="freeze_gate0",
        action="store_false",
        help="Ablation toggle: allow markov_gate_logits[0] to train freely.",
    )
    ap.add_argument(
        "--keep-hidden-on-cpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep step hidden states in pinned CPU RAM and stream active minibatches to GPU (default: True).",
    )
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
            inspect_mtp_merged_v4_metadata,
            inspect_stage1_dir_v4_metadata,
            load_mtp_merged_into_model,
            load_unmerged_stage1_into_model,
        )
        from train_stage1_solodspark import STAGE1_MTP_LORA_TARGETS
        from train_stage2_onepass_solospec import LORA_TARGET_PRESETS, load_stage2_adapter

        all_prompts = _load_prompts_from_jsonl(args.corpus_path, max_prompts=args.max_prompts, seed=args.seed)
        _validate_prompt_lengths_for_record(all_prompts, max_seq_len=args.max_seq_len, n_nodes=args.n_nodes)
        use_stage2 = args.drafter_kind == "stage2_onepass"
        if not use_stage2:
            resolved_block_len, resolved_use_carry, merge_manifest = _resolve_record_defaults_from_manifest(
                args.mtp_merged,
                block_len=args.block_len,
                use_carry=args.use_carry,
            )
        else:
            resolved_block_len = int(args.block_len)
            resolved_use_carry = True if args.use_carry is None else bool(args.use_carry)
            merge_manifest = None

        mesh = ProcessMesh.setup(args.tp_size, None if args.device.startswith("cuda") else args.device)
        mcfg = DSV41Config.from_checkpoint_dir(args.model_dir, max_seq_len=args.max_seq_len)
        engram_tmap = build_engram_token_map(args.model_dir, mcfg)
        has_tap, tap_h, tap_r = False, None, None
        resolved_tap_placement = args.tap_placement or "post_mtp2"
        resolved_index_policy = args.global_kv_index_policy or "L36_step0"
        mtp_lora_targets = None
        lora_r, lora_a = args.lora_rank, args.lora_alpha
        if not use_stage2:
            if args.mtp_merged:
                tap_info = inspect_mtp_merged_v4_metadata(args.mtp_merged)
                has_tap, tap_h, tap_r = bool(tap_info["has_tap"]), tap_info["heads"], tap_info["rank"]
                resolved_tap_placement = args.tap_placement or str(tap_info["placement"])
                resolved_index_policy = args.global_kv_index_policy or str(tap_info["index_policy"])
                mtp_lora_targets = None
                if mesh.is_main:
                    src_note = "merge_manifest.json" if merge_manifest is not None else "merged defaults"
                    print(
                        f"[litetree-record] Stage 1 merged recording config ({src_note}): "
                        f"block_len={resolved_block_len}, use_carry={resolved_use_carry}, "
                        f"tap_placement={resolved_tap_placement}, index_policy={resolved_index_policy}, "
                        f"max_seq_len={args.max_seq_len}, prompts={len(all_prompts)}",
                        flush=True,
                    )
            elif args.adapter_dir:
                tap_info = inspect_stage1_dir_v4_metadata(args.adapter_dir)
                has_tap, tap_h, tap_r = bool(tap_info["has_tap"]), tap_info["heads"], tap_info["rank"]
                resolved_tap_placement = args.tap_placement or str(tap_info["placement"])
                resolved_index_policy = args.global_kv_index_policy or str(tap_info["index_policy"])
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
            global_kv_tap_placement=resolved_tap_placement,  # type: ignore[arg-type]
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
            block_len=resolved_block_len,
            use_carry=resolved_use_carry,
            record_batch_size=args.record_batch_size,
            record_shard_size=args.record_shard_size,
            prefill_token_budget=args.prefill_token_budget,
            parent_mix_k=args.parent_mix_k,
            resume_record=args.resume_record,
            seed=args.seed + mesh.dp_rank * 100003,
            global_kv_index_policy=resolved_index_policy,
        )
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if mesh.is_main:
            print(
                f"Recorded {len(all_prompts)} prompts across DP{mesh.dp_size} x TP{mesh.tp_size} "
                f"(B={args.record_batch_size}, n_nodes={args.n_nodes}, mode={args.draft_routing_mode}) to {args.output_dir}",
                flush=True,
            )
        return

    if not args.data:
        ap.error("--mode train requires --data")

    if args.fuse_dspark_markov and args.freeze_markov and not args.markov_init_safetensors:
        raise ValueError(
            "--mode train with --fuse-dspark-markov and --freeze-markov requires --markov-init-safetensors "
            "so frozen Markov tables load pretrained Stage-1 weights instead of random N(0, 1) parameters "
            "(pass --unfreeze-markov to train Markov tables from scratch)."
        )

    shards = [d for root in map(Path, args.data) for d in sorted(root.glob("steps_*")) if d.is_dir()]
    data = load_tree_steps(shards, args.candidates)
    train_mask, val_mask, test_mask = _three_way_split(
        data["group"],
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        salt=args.split_salt,
    )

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
        freeze_markov=args.freeze_markov,
        freeze_gate0=args.freeze_gate0,
    ).to(args.device)

    if args.fuse_dspark_markov and args.markov_init_safetensors:
        mk_embed_w, mk_head_w = _load_markov_init_weights(args.markov_init_safetensors)
        head.markov_fusion.load_from_dspark_weights(mk_embed_w, mk_head_w)

    explicit_warmup = (
        args.warmup_steps
        if args.warmup_steps > 0
        else (args.warmup_legacy if args.warmup_legacy is not None and args.warmup_legacy > 0 else 0)
    )
    history = train_tree_head(
        head,
        data,
        np.flatnonzero(train_mask),
        np.flatnonzero(val_mask),
        embed,
        test_index=np.flatnonzero(test_mask) if test_mask.any() else None,
        n_nodes=args.n_nodes,
        stock_candidates=args.stock_candidates,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_wide=args.lr_wide,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=explicit_warmup,
        min_warmup_steps=args.min_warmup_steps,
        swa_last_k=args.swa_last_k,
        ema_decay=args.ema_decay,
        freeze_markov=args.freeze_markov,
        freeze_gate0=args.freeze_gate0,
        keep_hidden_on_cpu=args.keep_hidden_on_cpu,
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
    test_str = ""
    if "test" in history:
        tinfo = history["test"]
        test_str = f"; held-out test AL {tinfo['test_al']:.4f} +/- {tinfo['test_al_se']:.4f} vs stock {tinfo['stock_al']:.4f}"
    print(
        f"best epoch {best['epoch']} [{best.get('source', 'swa')}]: val AL {best['val_al']:.4f} vs stock {history['stock_al']:.4f}"
        f"{test_str}; exported 17-tensor litetree to {out_dir / 'litetree'}"
    )


if __name__ == "__main__":
    main()
