"""SoloSpec LiteTree scorer with DeepSeek-V4.1 DSpark Markov fusion, deterministic
best-first tree construction, MurmurHash3 Gumbel-32 noise, Gumbel Hedge, and
sample-and-match tree acceptance.

All routines have exact PyTorch CPU/GPU fallbacks; CUDA inputs use Triton kernels
when Triton is importable.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - Triton is optional
    triton = None
    tl = None
    HAS_TRITON = False


NONE_FLOOR = 1e-6  # floor of the drafter's probability outside its top K


# ---------------------------------------------------------------------------
# Small shape / integer helpers
# ---------------------------------------------------------------------------

def _next_power_of_2(n: int) -> int:
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _support_block(k: int) -> int:
    return max(16, _next_power_of_2(k))


def _node_block(n: int) -> int:
    return max(16, _next_power_of_2(n))


def _as_int_scalar(x: Any, name: str = "value") -> int:
    if isinstance(x, torch.Tensor):
        if x.numel() != 1:
            raise TypeError(f"{name} must be a single integer")
        return int(x.item())
    try:
        return int(operator.index(x))
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc


def _as_int64_tensor(x: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(torch.int64)
        if device is not None and t.device != device:
            t = t.to(device)
        return t
    return torch.tensor(x, dtype=torch.int64, device=device)


def _scalar_i64_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=device, dtype=torch.int64)
        if t.numel() != 1:
            raise ValueError("expected a scalar seed or position")
        return t.reshape(1).contiguous()
    return torch.tensor([_as_int_scalar(x)], dtype=torch.int64, device=device)


def _per_batch(x: Any, b: int, batch: int) -> Any:
    if isinstance(x, torch.Tensor):
        if x.ndim >= 1 and x.shape[0] == batch:
            return x[b]
        return x
    if isinstance(x, (list, tuple)) and len(x) == batch:
        return x[b]
    return x


# ---------------------------------------------------------------------------
# MurmurHash3 + Gumbel-32 in pure PyTorch (CPU/GPU)
# ---------------------------------------------------------------------------

def _mul32_torch(a: torch.Tensor, b: Any) -> torch.Tensor:
    """Exact (a * b) mod 2^32 in int64 tensors without 64-bit overflow."""
    a_lo = a & 0xFFFF
    a_hi = (a >> 16) & 0xFFFF
    if isinstance(b, torch.Tensor):
        b_lo = b & 0xFFFF
        b_hi = (b >> 16) & 0xFFFF
    else:
        b = int(b)
        b_lo = b & 0xFFFF
        b_hi = (b >> 16) & 0xFFFF
    lo = a_lo * b_lo
    mid = (a_lo * b_hi + a_hi * b_lo) & 0xFFFF
    return (lo + (mid << 16)) & 0xFFFFFFFF


def _rotl32_torch(x: torch.Tensor, s: int) -> torch.Tensor:
    return ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF


def _mix32_torch(h: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    k = _mul32_torch(k, 0xCC9E2D51)
    k = _rotl32_torch(k, 15)
    k = _mul32_torch(k, 0x1B873593)
    h = h ^ k
    h = _rotl32_torch(h, 13)
    return (_mul32_torch(h, 5) + 0xE6546B64) & 0xFFFFFFFF


def murmur3_hash32_torch(seed: Any, pos: Any, tok: Any) -> torch.Tensor:
    """Domain-zero MurmurHash3 32-bit hash over broadcastable seed, pos and token IDs.

    Returns int64 values in ``[0, 2**32)``. Mirrors the Triton ``murmur3_hash32``
    word mixing bit-for-bit.
    """
    dev = None
    for x in (seed, pos, tok):
        if isinstance(x, torch.Tensor):
            dev = x.device
            break
    s = _as_int64_tensor(seed, dev)
    p = _as_int64_tensor(pos, dev)
    t = _as_int64_tensor(tok, dev)
    s, p, t = torch.broadcast_tensors(s, p, t)

    s_lo = s & 0xFFFFFFFF
    s_hi = (s >> 32) & 0xFFFFFFFF
    p_lo = p & 0xFFFFFFFF
    o32 = t & 0xFFFFFFFF

    h = torch.zeros_like(s_lo)
    h = _mix32_torch(h, s_lo)
    h = _mix32_torch(h, s_hi)
    h = _mix32_torch(h, p_lo)
    h = _mix32_torch(h, o32)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = _mul32_torch(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul32_torch(h, 0xC2B2AE35)
    return h ^ (h >> 16)


def _gumbel32_from_hash_torch(r: torch.Tensor, fused_cuda: bool = False) -> torch.Tensor:
    hi = ((r >> 16) & 0xFFFF).to(torch.float32)
    lo = (r & 0xFFFF).to(torch.float32)

    if fused_cuda:
        # CUDA builds contract mul+add into fma; addcmul reproduces that rounding.
        t2 = (lo + 0.5) * 2.3283064365386963e-10
        c1 = torch.full_like(hi, 1.52587890625e-05)
        u = torch.addcmul(t2, hi, c1, value=1.0)

        def horner(poly: torch.Tensor, c: float) -> torch.Tensor:
            return torch.addcmul(torch.full_like(u, c), u, poly, value=1.0)
    else:
        u = hi * 1.52587890625e-05 + (lo + 0.5) * 2.3283064365386963e-10

        def horner(poly: torch.Tensor, c: float) -> torch.Tensor:
            return u * poly + c

    poly = torch.full_like(u, 0.125)
    poly = horner(poly, 0.14285714285714285)
    poly = horner(poly, 0.16666666666666666)
    poly = horner(poly, 0.2)
    poly = horner(poly, 0.25)
    poly = horner(poly, 0.3333333333333333)
    poly = horner(poly, 0.5)
    poly = horner(poly, 1.0)
    series = (-u) * poly
    one_m = torch.clamp(1.0 - u, min=5.960464477539063e-08)
    x = torch.where(u < 0.25, series, torch.log(one_m))
    return -torch.log(-x)


def gumbel32_torch(seed: Any, pos: Any, tok: Any) -> torch.Tensor:
    """Position-keyed Gumbel-32 variates from MurmurHash3 noise (float32).

    On CUDA with Triton available this launches the exact Triton ``gumbel32``
    kernel over broadcast inputs. Otherwise it uses the pure PyTorch formula
    (with fused-rounded Horner steps on CUDA fallback for Triton parity).
    """
    dev = None
    for x in (seed, pos, tok):
        if isinstance(x, torch.Tensor):
            dev = x.device
            break
    if dev is None:
        dev = torch.device("cpu")
    s = _as_int64_tensor(seed, dev)
    p = _as_int64_tensor(pos, dev)
    t = _as_int64_tensor(tok, dev)
    s_b, p_b, t_b = torch.broadcast_tensors(s, p, t)

    if HAS_TRITON and dev.type == "cuda":
        shape = s_b.shape
        sf = s_b.reshape(-1).contiguous()
        pf = p_b.reshape(-1).contiguous()
        tf = t_b.reshape(-1).contiguous()
        n = sf.numel()
        out = torch.empty(n, dtype=torch.float32, device=dev)
        if n > 0:
            _gumbel_grid_kernel[(triton.cdiv(n, 1024),)](
                sf, pf, tf, out, n, BLOCK=1024
            )
        return out.reshape(shape)

    r = murmur3_hash32_torch(s_b, p_b, t_b)
    return _gumbel32_from_hash_torch(r, fused_cuda=(dev.type == "cuda"))


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _rotl32(x, s: tl.constexpr):
        return ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF

    @triton.jit
    def _mix32(h, k):
        k = (k * 0xCC9E2D51) & 0xFFFFFFFF
        k = _rotl32(k, 15)
        k = (k * 0x1B873593) & 0xFFFFFFFF
        h = h ^ k
        h = _rotl32(h, 13)
        return (h * 5 + 0xE6546B64) & 0xFFFFFFFF

    @triton.jit
    def murmur3_hash32(seed, pos, tok):
        """Hash broadcastable seed, position and token tensors in domain zero."""
        s_lo = (seed & 0xFFFFFFFF).to(tl.uint64)
        s_hi = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint64)
        p_lo = (pos & 0xFFFFFFFF).to(tl.uint64)
        o32 = (tok & 0xFFFFFFFF).to(tl.uint64)
        h = s_lo * 0  # uint64 zeros of the broadcast shape (domain 0)
        h = _mix32(h, s_lo)
        h = _mix32(h, s_hi)
        h = _mix32(h, p_lo)
        h = _mix32(h, o32)
        h = h ^ 16
        h = h ^ (h >> 16)
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h = h ^ (h >> 13)
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        return h ^ (h >> 16)

    @triton.jit
    def gumbel32(seed, pos, tok):
        r = murmur3_hash32(seed, pos, tok)
        hi = (r >> 16).to(tl.int32).to(tl.float32)
        lo = (r & 0xFFFF).to(tl.int32).to(tl.float32)
        u = hi * 1.52587890625e-05 + (lo + 0.5) * 2.3283064365386963e-10
        poly = tl.full(u.shape, 0.125, tl.float32)
        poly = u * poly + 0.14285714285714285
        poly = u * poly + 0.16666666666666666
        poly = u * poly + 0.2
        poly = u * poly + 0.25
        poly = u * poly + 0.3333333333333333
        poly = u * poly + 0.5
        poly = u * poly + 1.0
        series = (-u) * poly
        one_m = tl.maximum(1.0 - u, 5.960464477539063e-08)
        x = tl.where(u < 0.25, series, tl.log(one_m))
        return -tl.log(-x)

    @triton.jit
    def _gumbel_grid_kernel(seed_p, pos_p, tok_p, out_p, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        s = tl.load(seed_p + i, mask=m, other=0)
        p = tl.load(pos_p + i, mask=m, other=0)
        t = tl.load(tok_p + i, mask=m, other=0)
        tl.store(out_p + i, gumbel32(s, p, t), mask=m)

    @triton.jit
    def _hash_grid_kernel(seed_p, pos_p, tok_p, out_p, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        s = tl.load(seed_p + i, mask=m, other=0)
        p = tl.load(pos_p + i, mask=m, other=0)
        t = tl.load(tok_p + i, mask=m, other=0)
        tl.store(out_p + i, murmur3_hash32(s, p, t).to(tl.int64), mask=m)

    @triton.jit
    def _gumbel_argmax(ids, weights, mask, seed, pos, SUPPORT_BLOCK: tl.constexpr):
        offs = tl.arange(0, SUPPORT_BLOCK)
        ok = mask & (weights > 0.0)
        g = gumbel32(
            seed + offs * 0, pos + offs * 0, tl.where(ok, ids, 0).to(tl.int64)
        ).to(tl.float64)
        score = tl.where(ok, tl.log(weights) + g, -float("inf"))
        best = tl.max(score, axis=0)
        rank = tl.min(tl.where(ok & (score == best), offs, SUPPORT_BLOCK), axis=0)
        return rank

    @triton.jit
    def _sample_rows_kernel(
        target_ids, target_weights, seed, pos, out,
        SUPPORT: tl.constexpr, SUPPORT_BLOCK: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, SUPPORT_BLOCK)
        m = offs < SUPPORT
        ids = tl.load(target_ids + r * SUPPORT + offs, mask=m, other=-1)
        w = tl.load(
            target_weights + r * SUPPORT + offs, mask=m, other=0.0
        ).to(tl.float64)
        tl.store(
            out + r,
            _gumbel_argmax(
                ids, w, m, seed.to(tl.int64) + r, pos.to(tl.int64), SUPPORT_BLOCK
            ),
        )

    @triton.jit
    def _hedge_rows_kernel(
        S, ids, lp, seed_p, pos_p, out,
        NS: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
        W: tl.constexpr, TOP_P: tl.constexpr,
    ):
        j = tl.program_id(0)
        c = tl.arange(0, BK)
        cm = c < K
        v = tl.load(lp + j * K + c, mask=cm, other=-float("inf")).to(tl.float32)
        t = tl.load(ids + j * K + c, mask=cm, other=0).to(tl.int64)
        mx = tl.max(tl.where(cm, v, -float("inf")), axis=0)
        e = tl.where(cm, tl.exp(v - mx), 0.0)
        p = e / tl.sum(e, axis=0)
        # Exclusive cumulative mass in the canonical order (value desc, id asc).
        vr = tl.reshape(v, (1, BK))
        tr = tl.reshape(t, (1, BK))
        pr = tl.reshape(p, (1, BK))
        mr = tl.reshape(cm, (1, BK))
        vc = tl.reshape(v, (BK, 1))
        tcol = tl.reshape(t, (BK, 1))
        before = mr & ((vr > vc) | ((vr == vc) & (tr < tcol)))
        excl = tl.sum(tl.where(before, pr, 0.0), axis=1)
        kept = cm & (excl < TOP_P)
        seed = tl.load(seed_p).to(tl.int64)
        pos = tl.load(pos_p).to(tl.int64) + j + 1
        g = gumbel32(seed + c * 0, pos + c * 0, t)
        for s in tl.range(0, NS, num_stages=1):
            x = tl.load(S + (j * NS + s) * K + c, mask=cm, other=-float("inf"))
            q = tl.exp(x)
            M = tl.sum(tl.where(kept, q, 0.0), axis=0)
            z = tl.where(kept, x + g, -float("inf"))
            mz = tl.max(z, axis=0)
            mz = tl.where(mz == -float("inf"), 0.0, mz)
            ez = tl.where(kept, tl.exp(z - mz), 0.0)
            den = tl.sum(ez, axis=0)
            cc = tl.where(den > 0, ez / tl.where(den > 0, den, 1.0), 0.0)
            h = tl.log((1.0 - W) * q + W * M * cc)
            tl.store(
                out + (j * NS + s) * K + c,
                tl.where(kept & (seed >= 0), h, x),
                mask=cm,
            )

    @triton.jit
    def _lattice_sort_kernel(
        lattice, srank, sscore,
        K: tl.constexpr, NSLOT: tl.constexpr, BS: tl.constexpr, BC: tl.constexpr,
        TOP1_LOG_BONUS: tl.constexpr, EDGE_LOG_BONUS: tl.constexpr,
    ):
        j = tl.program_id(0)
        s = tl.arange(0, BS)
        c = tl.arange(0, BC)
        m = (s[:, None] < NSLOT) & (c[None, :] < K)
        x = tl.load(
            lattice + (j * NSLOT + s[:, None]) * K + c[None, :],
            mask=m,
            other=-float("inf"),
        )
        x += EDGE_LOG_BONUS
        x += tl.where(c[None, :] == 0, TOP1_LOG_BONUS, 0.0)
        x = tl.where(m, x, -float("inf"))
        i = x.to(tl.int32, bitcast=True)
        o = tl.where(i >= 0, i, i ^ 0x7FFFFFFF).to(tl.int64)
        key = o * 64 + (63 - c[None, :]).to(tl.int64)
        key = tl.sort(key, dim=1, descending=True)
        rk = (63 - (key & 63)).to(tl.int32)
        o2 = (key >> 6).to(tl.int32)
        xs = tl.where(o2 >= 0, o2, o2 ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
        tl.store(srank + (j * NSLOT + s[:, None]) * K + c[None, :], rk, mask=m)
        tl.store(sscore + (j * NSLOT + s[:, None]) * K + c[None, :], xs, mask=m)

    @triton.jit(do_not_specialize=["ROWS"])
    def _lattice_tree_lazy_kernel(
        srank, sscore, token_rows, seed, out_tokens, out_parents, out_depths, ROWS,
        K: tl.constexpr, NSLOT: tl.constexpr, BUDGET: tl.constexpr, FB: tl.constexpr,
    ):
        e = tl.arange(0, FB)
        tl.store(out_tokens, seed)
        tl.store(out_parents, -1)
        tl.store(out_depths, 0)
        r0 = tl.load(srank + (NSLOT - 1) * K)
        s0 = tl.load(sscore + (NSLOT - 1) * K).to(tl.float64)
        root = e == 0
        sc = tl.where(root, s0, -float("inf"))  # entry score (fp64 cumulative)
        cum = tl.zeros((FB,), dtype=tl.float64)  # entry's parent cumulative
        row = tl.zeros((FB,), dtype=tl.int32)  # lattice row of entry's children
        slot = tl.where(root, NSLOT - 1, 0)
        ptr = tl.zeros((FB,), dtype=tl.int32)
        rk = tl.where(root, r0, 0)
        for node in tl.range(1, BUDGET, num_stages=1):
            mx = tl.max(sc, axis=0)
            off = tl.where(sc == mx, e * K + rk, FB * K + K)
            best = tl.min(off, axis=0)
            w = best // K
            sel = e == w
            rank = best % K
            r_w = tl.sum(tl.where(sel, row, 0), axis=0)
            s_w = tl.sum(tl.where(sel, slot, 0), axis=0)
            p_w = tl.sum(tl.where(sel, ptr, 0), axis=0)
            c_w = tl.sum(tl.where(sel, cum, 0.0), axis=0)
            depth = r_w + 1
            token = tl.load(token_rows + r_w * K + rank)
            valid = mx > -float("inf")
            tl.store(out_tokens + node, tl.where(valid, token, -1))
            tl.store(out_parents + node, tl.where(valid, w, -1))
            tl.store(out_depths + node, tl.where(valid, depth, -1))
            nxt = p_w + 1
            has_n = nxt < K
            base = (r_w * NSLOT + s_w) * K
            nr = tl.load(srank + base + nxt, mask=has_n, other=0)
            ns = tl.load(sscore + base + nxt, mask=has_n, other=0.0)
            has_c = depth < ROWS
            cbase = (depth * NSLOT + rank) * K
            cr = tl.load(srank + cbase, mask=has_c, other=0)
            cs = tl.load(sscore + cbase, mask=has_c, other=0.0)
            sc = tl.where(
                sel,
                tl.where(valid & has_n, c_w + ns.to(tl.float64), -float("inf")),
                sc,
            )
            rk = tl.where(sel, nr, rk)
            ptr = tl.where(sel, nxt, ptr)
            newe = e == node
            sc = tl.where(
                newe,
                tl.where(valid & has_c, mx + cs.to(tl.float64), -float("inf")),
                sc,
            )
            cum = tl.where(newe, mx, cum)
            row = tl.where(newe, depth, row)
            slot = tl.where(newe, rank, slot)
            ptr = tl.where(newe, 0, ptr)
            rk = tl.where(newe, cr, rk)

    @triton.jit
    def _gumbel_sample_match_kernel(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        seed, root_pos, result, committed, permutation, meta, eos_id,
        NODES: tl.constexpr, NODE_BLOCK: tl.constexpr, DRAFT_ROWS: tl.constexpr,
        SUPPORT: tl.constexpr, SUPPORT_BLOCK: tl.constexpr,
    ):
        node_offsets = tl.arange(0, NODE_BLOCK)
        node_mask = node_offsets < NODES
        all_tokens = tl.load(tree_tokens + node_offsets, mask=node_mask, other=-1)
        all_parents = tl.load(tree_parents + node_offsets, mask=node_mask, other=-2)
        all_depths = tl.load(tree_depths + node_offsets, mask=node_mask, other=0)
        max_depth = tl.max(all_depths, axis=0)
        current = 0
        current_depth = 0
        path_len = 1
        path = tl.where(node_offsets == 0, 0, -1)
        active = True
        branch_steps = 0
        bonus = tl.full((), 0, tl.int64)
        termination = tl.full((), 0, tl.int64)
        tl.store(result + 2, 0)
        support_offsets = tl.arange(0, SUPPORT_BLOCK)
        support_mask = support_offsets < SUPPORT
        seed64 = seed.to(tl.int64)
        root64 = root_pos.to(tl.int64)
        for depth in tl.range(0, DRAFT_ROWS, num_stages=1):
            step_active = active & (depth < max_depth)
            p_ids = tl.load(
                target_ids + current * SUPPORT + support_offsets,
                mask=support_mask,
                other=-1,
            )
            p_weights = tl.load(
                target_weights + current * SUPPORT + support_offsets,
                mask=support_mask,
                other=0.0,
            ).to(tl.float64)
            target_rank = _gumbel_argmax(
                p_ids, p_weights, support_mask, seed64, root64 + depth + 1, SUPPORT_BLOCK
            )
            target_rank = tl.minimum(target_rank, SUPPORT - 1)
            proposal = tl.sum(
                tl.where(support_offsets == target_rank, p_ids, 0), axis=0
            ).to(tl.int64)
            matches = (
                node_mask
                & step_active
                & (all_parents == current)
                & (all_tokens == proposal)
            )
            child = tl.min(tl.where(matches, node_offsets, NODE_BLOCK), axis=0)
            first_child = tl.min(
                tl.where(
                    node_mask & step_active & (all_parents == current),
                    node_offsets,
                    NODE_BLOCK,
                ),
                axis=0,
            )
            found = step_active & (child < NODE_BLOCK)
            missing = step_active & ~found
            termination = tl.where(missing, 2, termination)
            bonus = tl.where(missing, proposal, bonus)
            path = tl.where((node_offsets == path_len) & found, child, path)
            tl.store(result + 2 + path_len, child, mask=found)
            path_len += found.to(tl.int32)
            branch_steps += (found & (child != first_child)).to(tl.int32)
            current_depth += found.to(tl.int32)
            current = tl.where(found, child, current)
            active = tl.where(step_active, found, active)
        terminal_ids = tl.load(
            target_ids + current * SUPPORT + support_offsets,
            mask=support_mask,
            other=-1,
        )
        terminal_weights = tl.load(
            target_weights + current * SUPPORT + support_offsets,
            mask=support_mask,
            other=0.0,
        ).to(tl.float64)
        terminal_rank = _gumbel_argmax(
            terminal_ids,
            terminal_weights,
            support_mask,
            seed64,
            root64 + current_depth + 1,
            SUPPORT_BLOCK,
        )
        terminal_rank = tl.minimum(terminal_rank, SUPPORT - 1)
        terminal_bonus = tl.sum(
            tl.where(support_offsets == terminal_rank, terminal_ids, 0), axis=0
        )
        bonus = tl.where(active, terminal_bonus, bonus)
        full_path_mask = node_offsets < path_len
        full_path_tokens = tl.load(tree_tokens + path, mask=full_path_mask, other=-1)
        eos_position = tl.min(
            tl.where(
                full_path_mask & (eos_id >= 0) & (full_path_tokens == eos_id),
                node_offsets,
                NODE_BLOCK,
            ),
            axis=0,
        )
        path_len = tl.minimum(path_len, eos_position + 1)
        tl.store(result, path_len)
        tl.store(result + 1, bonus)
        path_mask = node_offsets < path_len
        path_tokens = tl.load(tree_tokens + path, mask=path_mask, other=0)
        tl.store(committed + node_offsets, path_tokens, mask=path_mask)
        tl.store(permutation + node_offsets, path, mask=path_mask)
        tl.store(meta + 2 + node_offsets, path_tokens, mask=node_mask)
        in_path = tl.zeros((NODE_BLOCK,), dtype=tl.int1)
        for j in tl.static_range(0, NODE_BLOCK):
            path_node = tl.sum(tl.where(node_offsets == j, path, 0), axis=0)
            in_path = in_path | ((j < path_len) & (node_offsets == path_node))
        non_path = node_mask & ~in_path
        non_path_rank = tl.cumsum(non_path.to(tl.int32), axis=0) - 1
        tl.store(permutation + path_len + non_path_rank, node_offsets, mask=non_path)
        terminal = tl.sum(
            tl.where(node_offsets == path_len - 1, path, 0), axis=0
        )
        tl.store(meta, path_len)
        tl.store(meta + 1, bonus)
        tl.store(meta + 2 + NODES, branch_steps)
        tl.store(meta + 3 + NODES, terminal)
        tl.store(result + DRAFT_ROWS + 3, termination)


# ---------------------------------------------------------------------------
# Triton entry points with PyTorch fallbacks
# ---------------------------------------------------------------------------

def gumbel_flat(seed, pos, tok):
    """Flattened int64 seed/pos/token inputs -> (fp32 G, int64 hash) on that device."""
    seed, pos, tok = (
        torch.as_tensor(x, dtype=torch.int64)
        if not isinstance(x, torch.Tensor)
        else x.to(torch.int64)
        for x in (seed, pos, tok)
    )
    device = seed.device
    seed = seed.to(device).contiguous().view(-1)
    pos = pos.to(device).contiguous().view(-1)
    tok = tok.to(device).contiguous().view(-1)
    n = seed.numel()
    if pos.numel() != n or tok.numel() != n:
        raise ValueError("seed, pos and tok must have the same number of elements")
    if HAS_TRITON and device.type == "cuda":
        g = torch.empty(n, dtype=torch.float32, device=device)
        h = torch.empty(n, dtype=torch.int64, device=device)
        if n > 0:
            grid = (triton.cdiv(n, 1024),)
            _gumbel_grid_kernel[grid](seed, pos, tok, g, n, BLOCK=1024)
            _hash_grid_kernel[grid](seed, pos, tok, h, n, BLOCK=1024)
        return g, h
    return gumbel32_torch(seed, pos, tok), murmur3_hash32_torch(seed, pos, tok)


def _gumbel_argmax_row_torch(
    ids_row: torch.Tensor,
    weights_row: torch.Tensor,
    seed: int,
    pos: int,
    support_block: int,
) -> int:
    ids = ids_row.to(torch.int64)
    w = weights_row.to(torch.float64)
    ok = w > 0.0
    tok = torch.where(ok, ids, torch.zeros_like(ids))
    g = gumbel32_torch(seed, pos, tok).to(torch.float64)
    score = torch.where(
        ok, torch.log(w) + g, torch.full_like(w, -float("inf"))
    )
    best = score.max()
    offs = torch.arange(ids.numel(), device=ids.device, dtype=torch.int64)
    sentinel = torch.full_like(offs, int(support_block))
    rank = torch.where(ok & (score == best), offs, sentinel).min()
    return int(rank.item())


def gumbel_max_sample_torch(
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    pos: Any,
) -> torch.Tensor:
    """Gumbel-max draw per row of [R, K], row r keyed (seed + r, pos) -> ranks [R]."""
    if target_ids.ndim != 2 or target_ids.shape != target_weights.shape:
        raise ValueError("target_ids and target_weights must be matching [R, K] tensors")
    R, K = target_ids.shape
    if K < 1:
        raise ValueError("support must be non-empty")
    dev = target_ids.device
    if R == 0:
        return torch.empty((0,), dtype=torch.int64, device=dev)
    row = torch.arange(R, device=dev, dtype=torch.int64)
    seed_t = _as_int64_tensor(seed, dev)
    pos_t = _as_int64_tensor(pos, dev)
    ids = target_ids.to(torch.int64)
    w = target_weights.to(torch.float64)
    ok = w > 0.0
    tok = torch.where(ok, ids, torch.zeros_like(ids))
    seed_col = (seed_t + row).unsqueeze(-1)
    pos_col = pos_t.unsqueeze(-1) if pos_t.ndim == 1 else pos_t
    g = gumbel32_torch(seed_col, pos_col, tok).to(torch.float64)
    score = torch.where(
        ok, torch.log(w) + g, torch.full_like(w, -float("inf"))
    )
    best = score.max(dim=-1, keepdim=True).values
    offs = torch.arange(K, device=dev, dtype=torch.int64)
    block = _support_block(K)
    sentinel = torch.full((R, K), block, dtype=torch.int64, device=dev)
    rank = torch.where(
        ok & (score == best), offs.view(1, K), sentinel
    ).min(dim=-1).values
    return rank


def sample_only_torch(
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    pos: Any,
) -> torch.Tensor:
    """PyTorch equivalent of the Triton ``sample_only`` helper."""
    return gumbel_max_sample_torch(target_ids, target_weights, seed, pos)


def sample_only(
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    pos: Any,
) -> torch.Tensor:
    """One Gumbel-max draw per row of [R, K], row r keyed (seed + r, pos) -> ranks [R]."""
    if target_ids.ndim != 2 or target_ids.shape != target_weights.shape:
        raise ValueError("target_ids and target_weights must be matching [R, K] tensors")
    R, K = target_ids.shape
    if K < 1:
        raise ValueError("support must be non-empty")
    dev = target_ids.device
    block = _support_block(K)
    if (
        HAS_TRITON
        and dev.type == "cuda"
        and target_ids.dtype in (torch.int32, torch.int64)
        and target_weights.dtype in (torch.float32, torch.float64)
    ):
        out = torch.empty(R, dtype=torch.int64, device=dev)
        if R > 0:
            _sample_rows_kernel[(R,)](
                target_ids.contiguous(),
                target_weights.contiguous(),
                _as_int_scalar(seed, "seed"),
                _as_int_scalar(pos, "pos"),
                out,
                SUPPORT=K,
                SUPPORT_BLOCK=block,
            )
        return out
    return sample_only_torch(target_ids, target_weights, seed, pos)


# ---------------------------------------------------------------------------
# LiteTree scorer with DSpark Markov fusion
# ---------------------------------------------------------------------------

def _rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rank_one_hot(tokens: torch.Tensor, row: torch.Tensor, k: int) -> torch.Tensor:
    """One-hot [..., M, K + 1] of the rank of ``tokens`` [..., M] in ``row`` [..., K]; K: absent."""
    eq = tokens[..., :, None] == row[..., None, :]
    has = eq.any(-1)
    rank = torch.where(has, eq.float().argmax(-1), torch.full_like(has, k, dtype=torch.long))
    return F.one_hot(rank, k + 1).float()


class RowScaledFP8MarkovWeight:
    """FP8 weight matrix [V, R] with per-row fp32 scale [V] or [V, 1] (or [V, R])."""

    def __init__(self, values: torch.Tensor, row_scales: torch.Tensor):
        self.values = values
        self.row_scales = row_scales

    def dequantize(self) -> torch.Tensor:
        scales = self.row_scales.float()
        if scales.ndim == 1:
            scales = scales[:, None]
        return self.values.float() * scales


def _gather_markov_rows(table: Any, indices: torch.Tensor) -> torch.Tensor:
    """Gather rows of a markov table at integer ``indices``, returning fp32 on indices.device."""
    if isinstance(table, torch.Tensor):
        return table[indices.to(table.device)].float().to(indices.device)
    if isinstance(table, RowScaledFP8MarkovWeight):
        vals, scales = table.values, table.row_scales
        rows = vals[indices.to(vals.device)].float()
        s = scales[indices.to(scales.device)].float()
        if s.ndim == rows.ndim - 1:
            s = s.unsqueeze(-1)
        return (rows * s).to(indices.device)
    if isinstance(table, (tuple, list)) and len(table) == 2:
        return _gather_markov_rows(
            RowScaledFP8MarkovWeight(table[0], table[1]), indices
        )
    raise TypeError(
        "markov table must be a tensor, a (values, row_scales) pair, or RowScaledFP8MarkovWeight"
    )


def markov_bias_for_lattice(
    ids: torch.Tensor,
    root: torch.Tensor,
    markov_embed: Any,
    markov_head: Any,
) -> torch.Tensor:
    """DSpark 2-gram transition logits M[b, j, s, c] = <embed[parent], head[cand]> (fp32)."""
    if not isinstance(ids, torch.Tensor) or not isinstance(root, torch.Tensor):
        raise TypeError("ids and root must be tensors")
    if ids.ndim != 3:
        raise ValueError("ids must have shape [B, D, K]")
    batch, depth, k = ids.shape
    slots = k + 1
    device = ids.device
    root = root.to(device=device)
    if root.ndim == 0:
        root = root.view(1).expand(batch)
    if root.shape[0] != batch:
        raise ValueError("root must have one entry per batch row")

    ptok = torch.full((batch, depth, slots), -1, dtype=torch.int64, device=device)
    ptok[:, 0, :] = root.to(torch.int64)[:, None]
    if depth > 1:
        ptok[:, 1:, :k] = ids[:, :-1].to(torch.int64)
        ptok[:, 1:, k] = root.to(torch.int64)[:, None]
    ptok = ptok.clamp(min=0)

    me = _gather_markov_rows(markov_embed, ptok)          # [B, D, slots, R]
    mh = _gather_markov_rows(markov_head, ids.clamp(min=0))  # [B, D, K, R]
    if me.shape[-1] != mh.shape[-1]:
        raise ValueError("markov_embed and markov_head rank mismatch")
    return torch.matmul(me, mh.transpose(-1, -2)).to(
        device=device, dtype=torch.float32
    )


class HybridLiteTreeScorer(nn.Module):
    """Re-scores each row's top-K drafter candidates, conditioned on the parent node,
    with an optional DSpark rank-R Markov 2-gram logit term.

    For row j, parent slot s and candidate c, with e = RMSNorm(verifier input embedding)
    and h = the drafter's final hidden state of the row:

    * ``z[j,s,c] = exp(lp_log_scale[j] + t) * lp[j,c] + mlp bias + slot_table[j,s,c]
      + token_prior(e_c) + neighbor_rank(ranks of c in rows j - 1, j + 1)
      + repeat_bias[j] * [parent == c] + <Q[j,s], cand_proj(e_c)> / sqrt(r)``,
      with ``Q = U * parent_gain + U * parent_hidden_mix(hp) + hidden_gain * hp``,
      ``U = LN(parent_proj(e_parent))`` and ``hp = LN(hidden_proj(RMSNorm(h)))``;
    * ``z_none = log(1 - sum_c exp lp[j,c]) + none_bias[j] + mlp bias``;
    * when DSpark tables are supplied, ``effective_scale = markov_scale[j]
      + markov_ctx_scale(hm)`` multiplies the 2-gram logits
      ``M[b,j,s,c] = <markov_embed[parent_token], markov_head[candidate_token]>``
      and is added to ``z`` before the ``(K + 1)`` log-softmax.

    Every term but the drafter's log-prob starts at zero; with ``init_markov_scale=0``
    and zero-initialized ``markov_ctx_scale`` the forward pass equals ``TreeHead``.
    """

    WIDE = ("token_prior", "cand_proj", "parent_proj", "hidden_proj")

    def __init__(
        self,
        embed_dim: int = 5120,
        hidden_dim: int = 5120,
        depth: int = 15,
        num_candidates: int = 20,
        rank: int = 256,
        mlp_dim: int = 512,
        mlp_layers: int = 1,
        hidden_features: int = 32,
        candidate_dropout: float = 0.5,
        hidden_dropout: float = 0.1,
        backend: str | None = None,
        markov_rank: int = 256,
        use_markov: bool = True,
        init_markov_scale: float = 0.0,
    ):
        super().__init__()
        if (
            depth < 1
            or num_candidates < 2
            or min(rank, mlp_dim, mlp_layers, hidden_features) < 1
            or min(embed_dim, hidden_dim, markov_rank) < 1
        ):
            raise ValueError("Needs depth >= 1, num_candidates >= 2 and positive sizes.")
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
            "markov_rank": markov_rank,
            "use_markov": use_markov,
            "init_markov_scale": init_markov_scale,
        }
        self.backend = backend
        self.use_markov = use_markov
        k, slots = num_candidates, num_candidates + 1
        self.depth, self.num_candidates, self.rank = depth, k, rank
        self.candidate_dropout, self.hidden_dropout = candidate_dropout, hidden_dropout

        # Parameter creation order matches TreeHead so a seed initializes them alike.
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

        if use_markov:
            self.markov_scale = nn.Parameter(
                torch.full((depth,), float(init_markov_scale))
            )
            self.markov_ctx_scale = nn.Linear(hidden_features, 1, bias=False)
            nn.init.zeros_(self.markov_ctx_scale.weight)
        else:
            self.register_parameter("markov_scale", None)
            self.markov_ctx_scale = None

    def save(self, path):
        """Save the scorer's configuration and weights to ``path``."""
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device=None) -> "HybridLiteTreeScorer":
        """Load a scorer saved at ``path``, on ``device``, for scoring."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg = dict(saved["config"])
        sd = saved["state_dict"]
        if "markov_scale" not in sd and "use_markov" not in cfg:
            cfg["use_markov"] = False
        head = cls(**cfg)
        missing, unexpected = head.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        return head.to(device).eval()

    def param_groups(self) -> tuple[list, list, list]:
        """(wide, other weight matrices, the rest): learning-rate / weight-decay groups."""
        wide, decay, rest = [], [], []
        for name, p in self.named_parameters():
            if p is None:
                continue
            top = name.split(".")[0]
            if top in self.WIDE:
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

    markov_bias_for_lattice = staticmethod(markov_bias_for_lattice)

    def forward(
        self,
        ids: torch.Tensor,
        lp: torch.Tensor,
        root: torch.Tensor,
        embed: torch.Tensor,
        hidden: torch.Tensor,
        markov_embed: Any = None,
        markov_head: Any = None,
        markov_scores: Optional[torch.Tensor] = None,
    ):
        """Score candidates ``ids`` [B, D, K] (log-probs ``lp``) under ``root`` [B].

        ``embed`` [V, E] is the verifier's input embedding, ``hidden`` [B, D, H] the
        drafter's final hidden rows. Optional ``markov_scores`` [B, D, K+1, K] may be
        passed precomputed instead of ``markov_embed``/``markov_head`` tables.
        Returns ``(scores [B, D, K + 1, K], none [B, D, K + 1])``.
        """
        batch, depth, k = ids.shape
        slots, root_slot = k + 1, k
        if (depth, k) != (self.depth, self.num_candidates) or hidden.shape[:2] != (
            batch,
            depth,
        ):
            raise ValueError(f"Inputs of shape {tuple(ids.shape)} do not fit this head.")
        device = lp.device
        lp = lp.float()
        ec = _rms(embed[ids])
        if self.training and self.candidate_dropout > 0:
            ec = F.dropout(ec, self.candidate_dropout)
        mass = torch.logsumexp(lp, -1)
        none0 = torch.log(
            torch.clamp(-torch.expm1(torch.clamp(mass, max=0.0)), min=NONE_FLOOR)
        )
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
        z = z + self.repeat_bias[None, :, None, None] * (
            ptok[..., None] == ids[:, :, None, :]
        )
        v = self._wide(self.cand_proj, ec)
        uc = self._ln(self._wide(self.parent_proj, ec))
        ur = self._ln(self._wide(self.parent_proj, _rms(embed[root])))
        u = ur[:, None, None, :].expand(batch, depth, slots, ur.shape[-1]).clone()
        u[:, 1:, :k, :] = uc[:, :-1]
        q = u * self.parent_gain[None, :, None, :]
        q = q + u * self.parent_hidden_mix(hp)[:, :, None, :]
        q = q + (self.hidden_gain[None] * hp)[:, :, None, :]
        z = z + torch.einsum("bjsr,bjcr->bjsc", q, v) / math.sqrt(self.rank)

        if self.use_markov and self.markov_scale is not None:
            m = None
            if markov_scores is not None:
                m = markov_scores.to(device=device, dtype=torch.float32)
                if m.ndim == 3 and tuple(m.shape) == (depth, slots, k):
                    m = m[None].expand(batch, depth, slots, k)
            elif markov_embed is not None and markov_head is not None:
                m = self.markov_bias_for_lattice(ids, root, markov_embed, markov_head)
            if m is not None:
                if tuple(m.shape) != tuple(z.shape):
                    raise ValueError(
                        f"markov scores of shape {tuple(m.shape)} do not match {tuple(z.shape)}"
                    )
                eff = (
                    self.markov_scale[None, :, None, None]
                    + self.markov_ctx_scale(hm)[:, :, None, :]
                )
                z = z + eff * m

        zn = none0[:, :, None] + self.none_bias[None, :, None] + bias_none
        full = torch.log_softmax(torch.cat([z, zn[..., None]], -1), -1)
        return full[..., :k], full[..., k]


# ---------------------------------------------------------------------------
# Lattice sorting and deterministic best-first tree builder
# ---------------------------------------------------------------------------

def lattice_sort_torch(
    scores: torch.Tensor,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
):
    """Sort each [..., K] candidate row by decreasing score, ties to lower candidate index.

    Uses the same float-to-ordered-int key packing as the Triton sort kernel.
    Returns ``(ranks int32 [..., K], ordered_scores float32 [..., K])``.
    """
    x = scores.float()
    k = x.shape[-1]
    if k < 1:
        raise ValueError("candidate dimension must be non-empty")
    c = torch.arange(k, device=x.device, dtype=torch.int64)
    x = x + float(edge_log_bonus)
    adj = torch.zeros_like(x)
    adj[..., 0] = float(top1_log_bonus)
    x = x + adj

    bits = x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    s32 = torch.where(bits >= 0x80000000, bits - 0x100000000, bits)
    o = torch.where(s32 >= 0, s32, s32 ^ 0x7FFFFFFF)
    key = o * 64 + (63 - c)
    sorted_key, _ = torch.sort(key, dim=-1, descending=True)
    rk = (63 - (sorted_key & 63)).to(torch.int32)
    o2 = torch.div(sorted_key, 64, rounding_mode="floor")
    o2_back = torch.where(o2 >= 0, o2, o2 ^ 0x7FFFFFFF)
    xs = o2_back.to(torch.int32).contiguous().view(torch.float32)
    return rk, xs


def _validate_builder_inputs(
    scores: torch.Tensor, ids: torch.Tensor, budget: int
) -> Tuple[int, int, int]:
    if not isinstance(scores, torch.Tensor) or not isinstance(ids, torch.Tensor):
        raise TypeError("scores and ids must be tensors")
    if scores.ndim != 3 or ids.ndim != 2:
        raise ValueError("Expected scores [rows, K + 1, K] and ids [rows, K]")
    rows, slots, k = scores.shape
    if ids.shape != (rows, k):
        raise ValueError("ids shape must match [rows, K]")
    if slots != k + 1:
        raise ValueError("Expected slots == K + 1")
    if rows < 1 or k < 1:
        raise ValueError("rows and K must be positive")
    if k > 64:
        raise ValueError("candidate count K must be <= 64")
    if not torch.is_floating_point(scores):
        raise TypeError("scores must be floating point")
    if ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError("ids must be an integer tensor")
    budget = int(budget)
    if budget < 1 or budget > 64:
        raise ValueError("budget must be in [1, 64]")
    return rows, slots, k


def build_best_first_tree_torch(
    scores: torch.Tensor,
    ids: torch.Tensor,
    seed: Any,
    budget: int = 16,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
):
    """Deterministic best-first tree builder in PyTorch (CPU/GPU).

    Cumulative log-scores are accumulated in fp64. Ties among frontier entries
    are broken by the smallest ``parent_node_idx * K + candidate_index``, matching
    the Triton kernel exactly. Returns ``(tokens int64, parents int32, depths int64)``.
    """
    rows, slots, k = _validate_builder_inputs(scores, ids, budget)
    if scores.device != ids.device:
        raise ValueError("scores and ids must share a device")
    budget = int(budget)
    seed_val = _as_int_scalar(seed, "seed")
    device = ids.device

    ranks, ordered = lattice_sort_torch(
        scores, top1_log_bonus=top1_log_bonus, edge_log_bonus=edge_log_bonus
    )
    ranks_np = ranks.detach().cpu().tolist()
    ordered_np = ordered.detach().cpu().tolist()
    ids_np = ids.detach().cpu().to(torch.int64).tolist()

    tokens = [-1] * budget
    parents = [-1] * budget
    depths = [-1] * budget
    tokens[0] = seed_val
    parents[0] = -1
    depths[0] = 0

    neg_inf = -float("inf")
    sc = [neg_inf] * budget
    cum = [0.0] * budget
    row = [0] * budget
    slot = [0] * budget
    ptr = [0] * budget
    rk = [0] * budget

    root_slot = slots - 1
    sc[0] = float(ordered_np[0][root_slot][0])
    rk[0] = int(ranks_np[0][root_slot][0])
    slot[0] = root_slot
    row[0] = 0
    ptr[0] = 0

    sentinel = budget * k + k
    for node in range(1, budget):
        mx = max(sc[:node]) if node > 0 else neg_inf
        if mx == neg_inf:
            break
        best_off = sentinel
        w = 0
        for e in range(node):
            if sc[e] == mx:
                off = e * k + rk[e]
                if off < best_off:
                    best_off = off
                    w = e
        rank = int(rk[w])
        r_w = int(row[w])
        s_w = int(slot[w])
        p_w = int(ptr[w])
        c_w = float(cum[w])
        depth = r_w + 1
        tokens[node] = int(ids_np[r_w][rank])
        parents[node] = w
        depths[node] = depth

        nxt = p_w + 1
        if nxt < k:
            sc[w] = c_w + float(ordered_np[r_w][s_w][nxt])
            rk[w] = int(ranks_np[r_w][s_w][nxt])
        else:
            sc[w] = neg_inf
            rk[w] = 0
        ptr[w] = nxt

        if depth < rows:
            sc[node] = float(mx) + float(ordered_np[depth][rank][0])
            rk[node] = int(ranks_np[depth][rank][0])
        else:
            sc[node] = neg_inf
            rk[node] = 0
        cum[node] = float(mx)
        row[node] = depth
        slot[node] = rank
        ptr[node] = 0

    return (
        torch.tensor(tokens, dtype=torch.int64, device=device),
        torch.tensor(parents, dtype=torch.int32, device=device),
        torch.tensor(depths, dtype=torch.int64, device=device),
    )


def build_best_first_tree_triton(
    scores: torch.Tensor,
    ids: torch.Tensor,
    seed: Any,
    budget: int = 16,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
):
    """CUDA Triton best-first tree builder (matching the PyTorch fp64 builder)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available")
    rows, slots, k = _validate_builder_inputs(scores, ids, budget)
    if not (scores.is_cuda and ids.is_cuda and scores.device == ids.device):
        raise ValueError("Tree scores and token IDs must share a CUDA device.")
    if scores.dtype != torch.float32:
        raise ValueError("Expected FP32 scores.")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer token IDs.")
    budget = int(budget)
    seed_val = _as_int_scalar(seed, "seed")
    device = scores.device

    scores_c = scores.contiguous()
    ids_c = ids.contiguous()
    ranks = torch.empty_like(scores_c, dtype=torch.int32)
    ordered = torch.empty_like(scores_c, dtype=torch.float32)
    bs = max(16, _next_power_of_2(slots))
    bc = max(16, _next_power_of_2(k))
    _lattice_sort_kernel[(rows,)](
        scores_c,
        ranks,
        ordered,
        K=k,
        NSLOT=slots,
        BS=bs,
        BC=bc,
        TOP1_LOG_BONUS=float(top1_log_bonus),
        EDGE_LOG_BONUS=float(edge_log_bonus),
        num_warps=4,
    )
    fb = max(16, _next_power_of_2(budget))
    tokens = torch.full((budget,), -1, dtype=torch.int64, device=device)
    parents = torch.full((budget,), -1, dtype=torch.int32, device=device)
    depths = torch.full((budget,), -1, dtype=torch.int64, device=device)
    _lattice_tree_lazy_kernel[(1,)](
        ranks,
        ordered,
        ids_c,
        seed_val,
        tokens,
        parents,
        depths,
        rows,
        K=k,
        NSLOT=slots,
        BUDGET=budget,
        FB=fb,
        num_warps=1,
    )
    return tokens, parents, depths


def build_best_first_tree(
    scores: torch.Tensor,
    ids: torch.Tensor,
    seed: Any,
    budget: int = 16,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
):
    """Best-first tree builder, using Triton on CUDA fp32 lattices else PyTorch."""
    _validate_builder_inputs(scores, ids, budget)
    if scores.device != ids.device:
        raise ValueError("scores and ids must share a device")
    seed_val = _as_int_scalar(seed, "seed")
    budget = int(budget)
    if (
        HAS_TRITON
        and scores.is_cuda
        and scores.dtype == torch.float32
        and ids.dtype in (torch.int32, torch.int64)
    ):
        return build_best_first_tree_triton(
            scores, ids, seed_val, budget, top1_log_bonus, edge_log_bonus
        )
    return build_best_first_tree_torch(
        scores, ids, seed_val, budget, top1_log_bonus, edge_log_bonus
    )


def build_tree(
    scores: torch.Tensor,
    ids: torch.Tensor,
    seed: Any,
    budget: int = 16,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
):
    """Alias for :func:`build_best_first_tree`."""
    return build_best_first_tree(
        scores, ids, seed, budget=budget,
        top1_log_bonus=top1_log_bonus, edge_log_bonus=edge_log_bonus,
    )


def _seeds_list(seeds: Any, batch: int) -> list[int]:
    if isinstance(seeds, torch.Tensor):
        vals = [int(v) for v in seeds.reshape(-1).tolist()]
        if len(vals) == 1:
            return vals * batch
        if len(vals) != batch:
            raise ValueError("seeds must be scalar or have one entry per batch item")
        return vals
    if isinstance(seeds, (list, tuple)):
        if len(seeds) != batch:
            raise ValueError("seeds must have one entry per batch item")
        return [_as_int_scalar(v, "seed") for v in seeds]
    return [_as_int_scalar(seeds, "seed")] * batch


def build_best_first_trees_torch(
    scores: torch.Tensor,
    ids: torch.Tensor,
    seeds: Any,
    budget: int = 16,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
):
    """Batched PyTorch best-first tree builder over scores [B, D, K + 1, K]."""
    if scores.ndim != 4 or ids.ndim != 3 or scores.shape[0] != ids.shape[0]:
        raise ValueError("Expected scores [B, D, K + 1, K] and ids [B, D, K]")
    if scores.shape[1] != ids.shape[1] or scores.shape[3] != ids.shape[2]:
        raise ValueError("scores and ids dimensions disagree")
    B = scores.shape[0]
    dev = ids.device
    if B == 0:
        return (
            torch.empty((0, int(budget)), dtype=torch.int64, device=dev),
            torch.empty((0, int(budget)), dtype=torch.int32, device=dev),
            torch.empty((0, int(budget)), dtype=torch.int64, device=dev),
        )
    seed_list = _seeds_list(seeds, B)
    toks, pars, deps = [], [], []
    for b in range(B):
        t, p, d = build_best_first_tree_torch(
            scores[b], ids[b], seed_list[b], budget,
            top1_log_bonus, edge_log_bonus,
        )
        toks.append(t)
        pars.append(p)
        deps.append(d)
    return torch.stack(toks, 0), torch.stack(pars, 0), torch.stack(deps, 0)


def build_best_first_trees(
    scores: torch.Tensor,
    ids: torch.Tensor,
    seeds: Any,
    budget: int = 16,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
):
    """Batched best-first tree builder dispatching per item to Triton/PyTorch."""
    if scores.ndim != 4 or ids.ndim != 3 or scores.shape[0] != ids.shape[0]:
        raise ValueError("Expected scores [B, D, K + 1, K] and ids [B, D, K]")
    if scores.shape[1] != ids.shape[1] or scores.shape[3] != ids.shape[2]:
        raise ValueError("scores and ids dimensions disagree")
    B = scores.shape[0]
    dev = ids.device
    if B == 0:
        return (
            torch.empty((0, int(budget)), dtype=torch.int64, device=dev),
            torch.empty((0, int(budget)), dtype=torch.int32, device=dev),
            torch.empty((0, int(budget)), dtype=torch.int64, device=dev),
        )
    seed_list = _seeds_list(seeds, B)
    toks, pars, deps = [], [], []
    for b in range(B):
        t, p, d = build_best_first_tree(
            scores[b], ids[b], seed_list[b], budget,
            top1_log_bonus, edge_log_bonus,
        )
        toks.append(t)
        pars.append(p)
        deps.append(d)
    return torch.stack(toks, 0), torch.stack(pars, 0), torch.stack(deps, 0)


# ---------------------------------------------------------------------------
# Gumbel Hedge
# ---------------------------------------------------------------------------

def hedge_scores_torch(
    S: torch.Tensor,
    ids: torch.Tensor,
    lp: torch.Tensor,
    seed: Any,
    root_pos: Any,
    w: float = 0.5,
    top_p: float = 0.95,
    *,
    hedge_weight: Optional[float] = None,
) -> torch.Tensor:
    """Adjust draft edge scores with the verifier's position-keyed noise.

    ``S`` is [..., rows, NS, K] log-scores; ``ids`` and ``lp`` are [..., rows, K]
    candidate IDs and drafter log-probs defining each row's nucleus in canonical
    order (probability desc, token ID asc). For each parent slot, the nucleus mass
    is preserved while mixing original probabilities with a Gumbel-perturbed
    softmax on the nucleus; outside-nucleus scores are unchanged. A negative seed
    bypasses hedging.
    """
    if S.ndim < 3:
        raise ValueError("S must have shape [..., rows, slots, K]")
    lead = S.shape[:-3]
    rows, ns, k = S.shape[-3], S.shape[-2], S.shape[-1]
    if tuple(ids.shape) != tuple(lead) + (rows, k) or tuple(lp.shape) != tuple(lead) + (rows, k):
        raise ValueError("ids and lp must have shape [..., rows, K] matching S")
    if k < 1:
        return S.float()

    dev = S.device
    S32 = S.float()
    lp32 = lp.float()
    t = ids.to(torch.int64)
    p = torch.softmax(lp32, dim=-1)

    vr = lp32.unsqueeze(-2)
    vc = lp32.unsqueeze(-1)
    tr = t.unsqueeze(-2)
    tc = t.unsqueeze(-1)
    pr = p.unsqueeze(-2)
    before = (vr > vc) | ((vr == vc) & (tr < tc))
    excl = (pr * before).sum(-1)
    kept = excl < float(top_p)
    kept_b = kept.unsqueeze(-2)

    seed_t = (
        seed.to(device=dev, dtype=torch.int64)
        if isinstance(seed, torch.Tensor)
        else torch.tensor(_as_int_scalar(seed, "seed"), dtype=torch.int64, device=dev)
    )
    if seed_t.numel() != 1:
        raise ValueError("seed must be a scalar")
    seed_t = seed_t.reshape(())

    root_t = (
        root_pos.to(device=dev, dtype=torch.int64)
        if isinstance(root_pos, torch.Tensor)
        else torch.tensor(_as_int_scalar(root_pos, "root_pos"), dtype=torch.int64, device=dev)
    )
    row_idx = torch.arange(rows, device=dev, dtype=torch.int64)
    if root_t.numel() == 1:
        pos = (root_t.reshape(()) + row_idx + 1).view(*([1] * len(lead)), rows, 1)
    else:
        root_shape = tuple(root_t.shape)
        if root_shape != tuple(lead):
            raise ValueError("root_pos must be scalar or have shape matching S batch dims")
        pos = (root_t.reshape(*lead, 1) + row_idx.view(*([1] * len(lead)), rows) + 1).unsqueeze(-1)

    g = gumbel32_torch(seed_t, pos, t)
    g_b = g.unsqueeze(-2)

    q = torch.exp(S32)
    M = torch.where(kept_b, q, torch.zeros_like(q)).sum(-1, keepdim=True)
    z = torch.where(kept_b, S32 + g_b, torch.full_like(S32, -float("inf")))
    mz = z.max(dim=-1, keepdim=True).values
    mz = torch.where(mz == -float("inf"), torch.zeros_like(mz), mz)
    ez = torch.where(kept_b, torch.exp(z - mz), torch.zeros_like(S32))
    den = ez.sum(dim=-1, keepdim=True)
    cc = torch.where(
        den > 0, ez / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(ez)
    )
    eff_w = float(w if hedge_weight is None else hedge_weight)
    h = torch.log((1.0 - eff_w) * q + eff_w * M * cc)
    return torch.where(kept_b & (seed_t >= 0), h, S32)


hedge_rows_torch = hedge_scores_torch


class HedgeRows:
    """Persistent output buffer per shape for position-keyed Gumbel hedge rows."""

    def __init__(self, w: float = 0.5, top_p: float = 0.95):
        self.w, self.top_p, self.buf = float(w), float(top_p), {}

    def __call__(self, S: torch.Tensor, ids: torch.Tensor, lp: torch.Tensor, seed, root_pos):
        if S.ndim == 3:
            return self._call_rows(S, ids, lp, seed, root_pos)
        if S.ndim == 4:
            B = S.shape[0]
            outs = []
            for b in range(B):
                rp = _per_batch(root_pos, b, B)
                sb = _per_batch(seed, b, B)
                outs.append(self._call_rows(S[b], ids[b], lp[b], sb, rp))
            return torch.stack(outs, dim=0)
        raise ValueError("S must have shape [rows, slots, K] or [batch, rows, slots, K]")

    def _call_rows(self, S, ids, lp, seed, root_pos):
        rows, ns, k = S.shape
        if ids.shape != (rows, k) or lp.shape != (rows, k):
            raise ValueError("ids and lp must have shape [rows, K]")
        if (
            HAS_TRITON
            and S.is_cuda
            and ids.is_cuda
            and lp.is_cuda
            and S.device == ids.device == lp.device
            and S.dtype == torch.float32
            and lp.dtype == torch.float32
            and ids.dtype in (torch.int32, torch.int64)
            and 1 <= k <= 64
            and 1 <= ns <= 64
        ):
            key = (S.device, rows, ns, k)
            out = self.buf.get(key)
            if out is None:
                out = self.buf[key] = torch.empty(
                    (rows, ns, k), dtype=torch.float32, device=S.device
                )
            seed_t = _scalar_i64_tensor(seed, S.device)
            pos_t = _scalar_i64_tensor(root_pos, S.device)
            _hedge_rows_kernel[(rows,)](
                S.contiguous(),
                ids.contiguous(),
                lp.contiguous(),
                seed_t,
                pos_t,
                out,
                NS=ns,
                K=k,
                BK=_support_block(k),
                W=self.w,
                TOP_P=self.top_p,
                num_warps=1,
            )
            return out
        return hedge_scores_torch(
            S, ids, lp, seed, root_pos, w=self.w, top_p=self.top_p
        )


def hedge_scores(
    S: torch.Tensor,
    ids: torch.Tensor,
    lp: torch.Tensor,
    seed: Any,
    root_pos: Any,
    w: float = 0.5,
    top_p: float = 0.95,
    *,
    hedge_weight: Optional[float] = None,
) -> torch.Tensor:
    """Gumbel Hedge dispatcher: Triton on CUDA fp32 3-D inputs, else PyTorch."""
    eff_w = float(w if hedge_weight is None else hedge_weight)
    if S.ndim == 3 and S.is_cuda and S.dtype == torch.float32:
        return HedgeRows(w=eff_w, top_p=top_p)(S, ids, lp, seed, root_pos)
    return hedge_scores_torch(S, ids, lp, seed, root_pos, w=eff_w, top_p=top_p)


# ---------------------------------------------------------------------------
# Sample-and-Match tree acceptance
# ---------------------------------------------------------------------------

@dataclass
class TreeAcceptResult:
    path_len: int
    bonus: int
    accepted_nodes: torch.Tensor
    committed_tokens: torch.Tensor
    permutation: torch.Tensor
    branch_steps: int
    terminal_node: int


def _validate_accept_inputs(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    result: torch.Tensor,
    committed: torch.Tensor,
    permutation: torch.Tensor,
    meta: torch.Tensor,
) -> Tuple[int, int, int]:
    for name, x in (
        ("tree_tokens", tree_tokens),
        ("tree_parents", tree_parents),
        ("tree_depths", tree_depths),
        ("target_ids", target_ids),
        ("target_weights", target_weights),
        ("result", result),
        ("committed", committed),
        ("permutation", permutation),
        ("meta", meta),
    ):
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
    if tree_parents.numel() < tree_tokens.numel() or tree_depths.numel() < tree_tokens.numel():
        raise ValueError("tree_parents and tree_depths must have >= N entries")
    nodes = int(tree_tokens.numel())
    if nodes < 1 or nodes > 64:
        raise ValueError("gumbel sample-match supports 1<=N<=64")
    if target_ids.shape != target_weights.shape or target_ids.ndim != 2 or target_ids.shape[0] < nodes:
        raise ValueError("target id / weight shapes")
    support = int(target_ids.shape[1])
    if support < 1 or support > 64:
        raise ValueError("gumbel sample-match supports K<=64")
    draft_rows = max(nodes - 1, 1)
    if (
        result.numel() < draft_rows + 4
        or committed.numel() < nodes
        or permutation.numel() < nodes
        or meta.numel() < nodes + 4
    ):
        raise ValueError("buffer sizes")
    return nodes, support, draft_rows


def _gumbel_sample_match_state_out_torch(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: int,
    root_pos: int,
    result: torch.Tensor,
    committed: torch.Tensor,
    permutation: torch.Tensor,
    meta: torch.Tensor,
    eos_id: int,
) -> None:
    nodes = int(tree_tokens.numel())
    support = int(target_ids.shape[1])
    draft_rows = max(nodes - 1, 1)
    tokens = tree_tokens.detach().cpu().to(torch.int64).tolist()
    parents = tree_parents.detach().cpu().to(torch.int64).tolist()
    depths = tree_depths.detach().cpu().to(torch.int64).tolist()
    max_depth = max(int(depths[i]) for i in range(nodes))
    support_block = _support_block(support)

    current = 0
    current_depth = 0
    path = [0]
    active = True
    branch_steps = 0
    bonus = 0
    termination = 0

    for depth in range(draft_rows):
        step_active = active and (depth < max_depth)
        if not step_active:
            continue
        rank = _gumbel_argmax_row_torch(
            target_ids[current], target_weights[current],
            seed, root_pos + depth + 1, support_block,
        )
        rank = min(rank, support - 1)
        proposal = int(target_ids[current, rank].item())

        child = nodes
        first_child = nodes
        for v in range(nodes):
            if parents[v] == current:
                if first_child == nodes:
                    first_child = v
                if tokens[v] == proposal and child == nodes:
                    child = v
        found = child < nodes
        missing = step_active and not found
        if missing:
            termination = 2
            bonus = proposal
        if found:
            path.append(child)
            if child != first_child:
                branch_steps += 1
            current_depth += 1
            current = child
        active = found

    rank = _gumbel_argmax_row_torch(
        target_ids[current], target_weights[current],
        seed, root_pos + current_depth + 1, support_block,
    )
    rank = min(rank, support - 1)
    terminal_bonus = int(target_ids[current, rank].item())
    if active:
        bonus = terminal_bonus

    path_full_len = len(path)
    full_tokens = [tokens[p] for p in path]
    eos_pos = nodes
    if eos_id >= 0:
        for i, tok in enumerate(full_tokens):
            if tok == eos_id:
                eos_pos = i
                break
    path_len = min(path_full_len, eos_pos + 1)
    path_trunc = path[:path_len]
    terminal = path_trunc[-1]

    dev = result.device
    result[2] = 0
    for i in range(1, path_full_len):
        result[2 + i] = path[i]
    result[0] = path_len
    result[1] = bonus
    result[draft_rows + 3] = termination

    committed_dev = committed.device
    committed[:path_len] = torch.tensor(
        [tokens[p] for p in path_trunc], dtype=committed.dtype, device=committed_dev
    )

    perm_dev = permutation.device
    permutation[:path_len] = torch.tensor(
        path_trunc, dtype=permutation.dtype, device=perm_dev
    )
    path_set = set(path_trunc)
    non_path = [v for v in range(nodes) if v not in path_set]
    if non_path:
        permutation[path_len:path_len + len(non_path)] = torch.tensor(
            non_path, dtype=permutation.dtype, device=perm_dev
        )

    meta_dev = meta.device
    meta[0] = path_len
    meta[1] = bonus
    meta_tokens = [
        tokens[path_trunc[i]] if i < path_len else 0 for i in range(nodes)
    ]
    meta[2:2 + nodes] = torch.tensor(
        meta_tokens, dtype=meta.dtype, device=meta_dev
    )
    meta[2 + nodes] = branch_steps
    meta[3 + nodes] = terminal


def sample_and_match_tree_accept_state_out_torch(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    root_pos: Any,
    result: torch.Tensor,
    committed: torch.Tensor,
    permutation: torch.Tensor,
    meta: torch.Tensor,
    eos_id: Any = -1,
):
    """PyTorch sample-and-match acceptance writing into caller buffers."""
    _validate_accept_inputs(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        result, committed, permutation, meta,
    )
    seed_val = _as_int_scalar(seed, "seed")
    root_val = _as_int_scalar(root_pos, "root_pos")
    eos_val = _as_int_scalar(eos_id, "eos_id")
    _gumbel_sample_match_state_out_torch(
        tree_tokens.contiguous(),
        tree_parents.contiguous(),
        tree_depths.contiguous(),
        target_ids.contiguous(),
        target_weights.contiguous(),
        seed_val,
        root_val,
        result,
        committed,
        permutation,
        meta,
        eos_val,
    )
    return result, committed, permutation, meta


def sample_and_match_tree_accept_state_out_triton(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    root_pos: Any,
    result: torch.Tensor,
    committed: torch.Tensor,
    permutation: torch.Tensor,
    meta: torch.Tensor,
    eos_id: Any = -1,
):
    """Triton sample-and-match acceptance writing into caller CUDA buffers."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available")
    nodes, support, draft_rows = _validate_accept_inputs(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        result, committed, permutation, meta,
    )
    tensors = (
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        result, committed, permutation, meta,
    )
    if not all(t.is_cuda for t in tensors):
        raise ValueError("Triton tree acceptance requires CUDA tensors")
    device = tree_tokens.device
    if any(t.device != device for t in tensors):
        raise ValueError("all tensors must share a CUDA device")
    if any(
        not t.is_contiguous()
        for t in (result, committed, permutation, meta)
    ):
        raise ValueError("output buffers must be contiguous")
    if tree_tokens.dtype not in (torch.int32, torch.int64) or tree_parents.dtype not in (
        torch.int32,
        torch.int64,
    ) or tree_depths.dtype not in (torch.int32, torch.int64):
        raise ValueError("tree tensors must be integer")
    if target_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("target_ids must be integer")
    if target_weights.dtype not in (torch.float32, torch.float64):
        raise ValueError("target_weights must be float32 or float64")
    seed_val = _as_int_scalar(seed, "seed")
    root_val = _as_int_scalar(root_pos, "root_pos")
    eos_val = _as_int_scalar(eos_id, "eos_id")
    _gumbel_sample_match_kernel[(1,)](
        tree_tokens.contiguous(),
        tree_parents.contiguous(),
        tree_depths.contiguous(),
        target_ids.contiguous(),
        target_weights.contiguous(),
        seed_val,
        root_val,
        result,
        committed,
        permutation,
        meta,
        eos_val,
        NODES=nodes,
        NODE_BLOCK=_node_block(nodes),
        DRAFT_ROWS=draft_rows,
        SUPPORT=support,
        SUPPORT_BLOCK=_support_block(support),
        num_warps=1,
        num_stages=1,
    )
    return result, committed, permutation, meta


def gumbel_sample_match_tree_accept_state_out(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    root_pos: Any,
    result: torch.Tensor,
    committed: torch.Tensor,
    permutation: torch.Tensor,
    meta: torch.Tensor,
    eos_id: Any = -1,
):
    """Sample-and-match tree acceptance into caller buffers (Triton CUDA or PyTorch)."""
    nodes, support, _ = _validate_accept_inputs(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        result, committed, permutation, meta,
    )
    inputs = (tree_tokens, tree_parents, tree_depths, target_ids, target_weights)
    outputs = (result, committed, permutation, meta)
    use_triton = (
        HAS_TRITON
        and tree_tokens.is_cuda
        and all(t.is_cuda and t.device == tree_tokens.device for t in (*inputs, *outputs))
        and all(t.is_contiguous() for t in outputs)
        and tree_tokens.dtype in (torch.int32, torch.int64)
        and tree_parents.dtype in (torch.int32, torch.int64)
        and tree_depths.dtype in (torch.int32, torch.int64)
        and target_ids.dtype in (torch.int32, torch.int64)
        and target_weights.dtype in (torch.float32, torch.float64)
    )
    if use_triton:
        return sample_and_match_tree_accept_state_out_triton(
            tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
            seed, root_pos, result, committed, permutation, meta, eos_id=eos_id,
        )
    return sample_and_match_tree_accept_state_out_torch(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        seed, root_pos, result, committed, permutation, meta, eos_id=eos_id,
    )


def _buffers_to_result(
    result: torch.Tensor,
    committed: torch.Tensor,
    permutation: torch.Tensor,
    meta: torch.Tensor,
    nodes: int,
) -> TreeAcceptResult:
    path_len = int(result[0].item())
    bonus = int(result[1].item())
    accepted_nodes = permutation[:path_len].clone()
    committed_tokens = committed[:path_len].clone()
    branch_steps = int(meta[2 + nodes].item())
    terminal_node = int(meta[3 + nodes].item())
    return TreeAcceptResult(
        path_len=path_len,
        bonus=bonus,
        accepted_nodes=accepted_nodes,
        committed_tokens=committed_tokens,
        permutation=permutation,
        branch_steps=branch_steps,
        terminal_node=terminal_node,
    )


def _allocate_accept_buffers(
    nodes: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    draft_rows = max(nodes - 1, 1)
    result = torch.zeros(draft_rows + 4, dtype=torch.int64, device=device)
    committed = torch.zeros(nodes, dtype=torch.int64, device=device)
    permutation = torch.zeros(nodes, dtype=torch.int64, device=device)
    meta = torch.zeros(nodes + 4, dtype=torch.int64, device=device)
    return result, committed, permutation, meta


def sample_and_match_tree_accept_torch(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    root_pos: Any,
    eos_id: Any = -1,
) -> TreeAcceptResult:
    """PyTorch sample-and-match tree acceptance returning a :class:`TreeAcceptResult`."""
    nodes = int(tree_tokens.numel())
    result, committed, permutation, meta = _allocate_accept_buffers(
        nodes, tree_tokens.device
    )
    sample_and_match_tree_accept_state_out_torch(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        seed, root_pos, result, committed, permutation, meta, eos_id=eos_id,
    )
    return _buffers_to_result(result, committed, permutation, meta, nodes)


def sample_and_match_tree_accept_triton(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    root_pos: Any,
    eos_id: Any = -1,
) -> TreeAcceptResult:
    """Triton CUDA sample-and-match tree acceptance returning a :class:`TreeAcceptResult`."""
    nodes = int(tree_tokens.numel())
    result, committed, permutation, meta = _allocate_accept_buffers(
        nodes, tree_tokens.device
    )
    sample_and_match_tree_accept_state_out_triton(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        seed, root_pos, result, committed, permutation, meta, eos_id=eos_id,
    )
    return _buffers_to_result(result, committed, permutation, meta, nodes)


def sample_and_match_tree_accept(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    root_pos: Any,
    eos_id: Any = -1,
) -> TreeAcceptResult:
    """Sample-and-match tree acceptance with automatic Triton/PyTorch dispatch."""
    nodes = int(tree_tokens.numel())
    result, committed, permutation, meta = _allocate_accept_buffers(
        nodes, tree_tokens.device
    )
    gumbel_sample_match_tree_accept_state_out(
        tree_tokens, tree_parents, tree_depths, target_ids, target_weights,
        seed, root_pos, result, committed, permutation, meta, eos_id=eos_id,
    )
    return _buffers_to_result(result, committed, permutation, meta, nodes)


gumbel_sample_match_tree_accept = sample_and_match_tree_accept


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def node_targets(ids, tree_tokens, tree_parents, node_ids, node_logprobs):
    """Training targets at every node of recorded trees, over candidate lattices ``ids`` [n, D, K].

    ``tree_tokens`` / ``tree_parents`` [n, N] (-1 past a tree's nodes; parents precede children)
    and the verifier's top tokens at each node, ``node_ids`` / ``node_logprobs`` [n, N, T], are
    as recorded. A node at depth j < D whose token is a candidate of its own row (always so for
    the root) is a target of the head's (row j, slot) distribution: ``q`` [K + 1] = the verifier's
    probabilities of its K candidate children and of the rest, ``w`` = its path probability.
    Returns ``(row, slot)`` int64 [n, N] (-1: no target), ``q`` float32 [n, N, K + 1] and ``w``
    float32 [n, N].
    """
    def _np(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    ids = _np(ids)
    tree_tokens = _np(tree_tokens)
    tree_parents = _np(tree_parents)
    node_ids = _np(node_ids)
    node_logprobs = _np(node_logprobs)

    n, depth, k = ids.shape
    width = tree_tokens.shape[1]
    steps = np.arange(n)
    logp = np.where(np.isfinite(node_logprobs), node_logprobs, -np.inf).astype(np.float64)

    def prob_of(nodes, tokens):  # [n, C] probabilities of ``tokens`` [n, C] at ``nodes`` [n]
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
    """Weighted cross-entropy of the head's distributions to the node targets.

    Returns ``(loss, mean KL, total weight)``.
    """
    full = torch.cat([scores, none[..., None]], -1)
    ok = row >= 0
    b = torch.arange(len(row), device=row.device)[:, None].expand_as(row)
    pred = full[b, row.clamp(min=0), slot.clamp(min=0)]
    ce = -(q * pred).sum(-1)
    ent = torch.where(q > 0, q * torch.log(q.clamp(min=1e-30)), torch.zeros_like(q)).sum(-1)
    w = w * ok
    total = w.sum().clamp(min=1e-12)
    return (ce * w).sum() / total, ((ce + ent) * w).sum() / total, float(w.sum())


def accepted_depth(tree_depths, accepted_nodes) -> int:
    """Depth of the deepest accepted node on a tree path (root has depth 0; empty -> -1)."""
    if isinstance(accepted_nodes, torch.Tensor):
        if accepted_nodes.numel() == 0:
            return -1
        idx = accepted_nodes.to(dtype=torch.long)
        if isinstance(tree_depths, torch.Tensor):
            td = tree_depths.to(device=idx.device, dtype=torch.long)
        else:
            td = torch.as_tensor(tree_depths, dtype=torch.long, device=idx.device)
        return int(td[idx].max().item())
    nodes = list(accepted_nodes)
    if not nodes:
        return -1
    if isinstance(tree_depths, torch.Tensor):
        td = tree_depths.detach().cpu().tolist()
    else:
        td = list(tree_depths)
    return int(max(int(td[int(i)]) for i in nodes))


def replay_acceptance(
    tree_tokens: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_depths: torch.Tensor,
    target_ids: torch.Tensor,
    target_weights: torch.Tensor,
    seed: Any,
    root_pos: Any,
    eos_id: Any = -1,
) -> TreeAcceptResult:
    """Replay sample-and-match acceptance over recorded per-node target distributions."""
    return sample_and_match_tree_accept(
        tree_tokens,
        tree_parents,
        tree_depths,
        target_ids,
        target_weights,
        seed,
        root_pos,
        eos_id=eos_id,
    )


def _batch_field(batch: Any, key: str) -> Any:
    if isinstance(batch, Mapping):
        return batch.get(key)
    return getattr(batch, key, None)


def _req_tensor(batch: Any, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    v = _batch_field(batch, key)
    if v is None:
        raise KeyError(f"batch is missing required key {key!r}")
    t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
    return t.to(device=device, dtype=dtype)


def _prepare_train_batch(batch: Any, device: torch.device) -> dict:
    out = {
        "ids": _req_tensor(batch, "ids", device, torch.long),
        "lp": _req_tensor(batch, "lp", device, torch.float32),
        "root": _req_tensor(batch, "root", device, torch.long),
        "hidden": _req_tensor(batch, "hidden", device, torch.float32),
        "row": _req_tensor(batch, "row", device, torch.long),
        "slot": _req_tensor(batch, "slot", device, torch.long),
        "q": _req_tensor(batch, "q", device, torch.float32),
        "w": _req_tensor(batch, "w", device, torch.float32),
    }
    ms = _batch_field(batch, "markov_scores")
    if ms is not None:
        t = ms if isinstance(ms, torch.Tensor) else torch.as_tensor(ms)
        out["markov_scores"] = t.to(device=device, dtype=torch.float32)
    return out


def _freeze_table_to_device(table: Any, device: torch.device) -> Any:
    if table is None:
        return None
    if isinstance(table, RowScaledFP8MarkovWeight):
        return RowScaledFP8MarkovWeight(
            table.values.detach().to(device), table.row_scales.detach().to(device)
        )
    if isinstance(table, (tuple, list)) and len(table) == 2:
        return (
            table[0].detach().to(device),
            table[1].detach().to(device),
        )
    if isinstance(table, torch.Tensor):
        return table.detach().to(device)
    return table


def train_hybrid_litetree(
    head: HybridLiteTreeScorer,
    train_batch: Any,
    val_batch: Any = None,
    embed: Optional[torch.Tensor] = None,
    steps: int = 100,
    lr: float = 1e-3,
    lr_wide: Optional[float] = None,
    weight_decay: float = 0.01,
    grad_clip: Optional[float] = 1.0,
    log_every: int = 0,
    markov_embed: Any = None,
    markov_head: Any = None,
) -> dict:
    """Train a :class:`HybridLiteTreeScorer` on recorded/synthetic node targets.

    ``train_batch`` (and optional ``val_batch``) provides ``ids`` [B, D, K], ``lp``
    [B, D, K], ``root`` [B], ``hidden`` [B, D, H], and node targets ``row`` [B, N],
    ``slot`` [B, N], ``q`` [B, N, K + 1], ``w`` [B, N] (as produced by
    :func:`node_targets`). ``embed`` [V, E] and optional DSpark tables may be passed
    directly or inside the batch mapping. Returns a history dict.
    """
    device = next(head.parameters()).device

    if embed is None:
        embed = _batch_field(train_batch, "embed")
    if embed is None:
        raise ValueError("an embedding table [V, E] is required (embed argument or batch['embed'])")
    embed_t = (embed if isinstance(embed, torch.Tensor) else torch.as_tensor(embed))
    embed_t = embed_t.detach().to(device)

    if markov_embed is None:
        markov_embed = _batch_field(train_batch, "markov_embed")
    if markov_head is None:
        markov_head = _batch_field(train_batch, "markov_head")
    me = _freeze_table_to_device(markov_embed, device)
    mh = _freeze_table_to_device(markov_head, device)

    tb = _prepare_train_batch(train_batch, device)
    vb = _prepare_train_batch(val_batch, device) if val_batch is not None else None

    wide, decay, rest = head.param_groups()
    groups = []
    if wide:
        groups.append(
            {
                "params": wide,
                "lr": lr if lr_wide is None else lr_wide,
                "weight_decay": weight_decay,
            }
        )
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if rest:
        groups.append({"params": rest, "lr": lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)

    history: dict[str, Any] = {
        "train_loss": [],
        "train_kl": [],
        "train_weight": [],
        "val_loss": None,
        "val_kl": None,
        "val_weight": None,
        "loss": None,
        "kl": None,
    }

    head.train()
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        scores, none = head(
            tb["ids"],
            tb["lp"],
            tb["root"],
            embed_t,
            tb["hidden"],
            markov_embed=me,
            markov_head=mh,
            markov_scores=tb.get("markov_scores"),
        )
        loss, kl, total_w = node_loss(
            scores, none, tb["row"], tb["slot"], tb["q"], tb["w"]
        )
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
        opt.step()

        loss_val = float(loss.detach())
        kl_val = float(kl.detach())
        history["train_loss"].append(loss_val)
        history["train_kl"].append(kl_val)
        history["train_weight"].append(float(total_w))
        if log_every and (step + 1) % log_every == 0:
            print(f"step {step + 1}: loss={loss_val:.6f} kl={kl_val:.6f}")

    head.eval()
    if vb is not None:
        with torch.no_grad():
            v_scores, v_none = head(
                vb["ids"],
                vb["lp"],
                vb["root"],
                embed_t,
                vb["hidden"],
                markov_embed=me,
                markov_head=mh,
                markov_scores=vb.get("markov_scores"),
            )
            v_loss, v_kl, v_w = node_loss(
                v_scores, v_none, vb["row"], vb["slot"], vb["q"], vb["w"]
            )
        history["val_loss"] = float(v_loss)
        history["val_kl"] = float(v_kl)
        history["val_weight"] = float(v_w)

    if history["train_loss"]:
        history["loss"] = history["train_loss"][-1]
        history["kl"] = history["train_kl"][-1]
    return history


__all__ = [
    "HAS_TRITON",
    "NONE_FLOOR",
    "RowScaledFP8MarkovWeight",
    "HybridLiteTreeScorer",
    "TreeAcceptResult",
    "HedgeRows",
    "murmur3_hash32_torch",
    "gumbel32_torch",
    "gumbel_flat",
    "hedge_scores_torch",
    "hedge_rows_torch",
    "hedge_scores",
    "lattice_sort_torch",
    "build_best_first_tree_torch",
    "build_best_first_tree_triton",
    "build_best_first_tree",
    "build_best_first_trees_torch",
    "build_best_first_trees",
    "build_tree",
    "gumbel_max_sample_torch",
    "sample_only_torch",
    "sample_only",
    "sample_and_match_tree_accept_state_out_torch",
    "sample_and_match_tree_accept_state_out_triton",
    "gumbel_sample_match_tree_accept_state_out",
    "sample_and_match_tree_accept_torch",
    "sample_and_match_tree_accept_triton",
    "sample_and_match_tree_accept",
    "gumbel_sample_match_tree_accept",
    "markov_bias_for_lattice",
    "node_targets",
    "node_loss",
    "accepted_depth",
    "replay_acceptance",
    "train_hybrid_litetree",
]


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Hash + Gumbel determinism
    s = torch.tensor([123], device=device)
    p = torch.tensor([7], device=device)
    t = torch.tensor([1000, 2000], device=device)
    g = gumbel32_torch(s, p, t)
    h = murmur3_hash32_torch(s, p, t)
    assert g.shape == (2,) and h.shape == (2,)

    # Tree builder + hedge
    rows, K = 15, 8
    scores = torch.randn(rows, K + 1, K, device=device) * 0.1
    ids = torch.arange(rows * K, device=device).reshape(rows, K) + 10
    toks, pars, deps = build_best_first_tree(scores, ids, 5, budget=16)
    assert toks.shape == (16,) and pars[0].item() == -1 and deps[0].item() == 0

    S = torch.randn(rows, K + 1, K, device=device)
    lp = torch.log_softmax(torch.randn(rows, K, device=device), -1)
    out = hedge_scores_torch(S, ids, lp, 123, 0)
    assert out.shape == S.shape

    # Scorer forward with DSpark markov fusion
    embed_dim, hidden_dim = 32, 24
    head = HybridLiteTreeScorer(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        depth=4,
        num_candidates=K,
        rank=16,
        mlp_dim=32,
        hidden_features=8,
        markov_rank=12,
    ).to(device)
    embed = torch.randn(500, embed_dim, device=device)
    B, D = 2, 4
    ids_b = torch.randint(10, 500, (B, D, K), device=device)
    lp_b = torch.log_softmax(torch.randn(B, D, K, device=device), -1)
    root_b = torch.randint(10, 500, (B,), device=device)
    hidden_b = torch.randn(B, D, hidden_dim, device=device)
    me = torch.randn(500, 12, device=device) * 0.05
    mh = torch.randn(500, 12, device=device) * 0.05
    sc, none = head(ids_b, lp_b, root_b, embed, hidden_b, markov_embed=me, markov_head=mh)
    assert sc.shape == (B, D, K + 1, K) and none.shape == (B, D, K + 1)

    # Sample-and-match acceptance
    target_ids = torch.randint(10, 500, (16, 8), device=device)
    target_w = torch.softmax(torch.randn(16, 8, device=device), -1)
    res = sample_and_match_tree_accept(toks, pars, deps, target_ids, target_w, 99, 3)
    assert 1 <= res.path_len <= 16

    # Training smoke
    Bt, Dt, Kt, Nt = 2, 4, K, 8
    ids_tr = torch.randint(10, 500, (Bt, Dt, Kt), device=device)
    lp_tr = torch.log_softmax(torch.randn(Bt, Dt, Kt, device=device), -1)
    root_tr = torch.randint(10, 500, (Bt,), device=device)
    hid_tr = torch.randn(Bt, Dt, hidden_dim, device=device)
    row_tr = torch.randint(0, Dt, (Bt, Nt), device=device)
    slot_tr = torch.randint(0, Kt + 1, (Bt, Nt), device=device)
    q_tr = torch.softmax(torch.randn(Bt, Nt, Kt + 1, device=device), -1)
    w_tr = torch.ones(Bt, Nt, device=device)
    batch = {
        "ids": ids_tr,
        "lp": lp_tr,
        "root": root_tr,
        "hidden": hid_tr,
        "row": row_tr,
        "slot": slot_tr,
        "q": q_tr,
        "w": w_tr,
        "embed": embed,
    }
    hist = train_hybrid_litetree(head, batch, steps=2, lr=1e-3)
    assert len(hist["train_loss"]) == 2

    print("litetree_and_hedge smoke ok", res.path_len, res.bonus, hist["loss"])
