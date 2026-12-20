# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe LiteTree scorer, Gumbel Hedge, best-first tree builder, and sample-and-match verifier."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import load_file

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .collectives import order_barrier
from .markov_sampling import RowScaledFP8MarkovWeight
from .prediction_carry import DEFAULT_CARRY_TOPK, DSPARK_NOISE_TOKEN_ID, extract_topk_carry_from_logits
from .shortlist_topk import _ord_u32_to_f32_u32, f32_u32_to_ord
from .speculation import SpeculativeAcceptance

NONE_FLOOR = 1e-6
_VP_SUMMARY_WORDS = 32
_VP_SHORTLIST_PACKET_WORDS = 256
_I64_PAD_MAX = tl.constexpr(0x7FFFFFFFFFFFFFFF)

# 17-tensor LiteTree head key map from TreeHead state_dict names to serialized head.safetensors names.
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


def _checked_bytes(path: Path, expected_sha256: str | None) -> bytes:
    data = path.read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"LiteTree SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}")
    return data


def _embedding_raw_sha256(embedding: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for chunk in embedding.detach().split(1024):
        digest.update(memoryview(chunk.contiguous().view(torch.uint8).cpu().numpy()))
    return digest.hexdigest()


def litetree_expected_head_shapes(cfg: "LiteTreeConfig") -> dict[str, tuple[int, ...]]:
    k, d, r, m_h, hid = cfg.top_k, cfg.depth, cfg.rank, cfg.hidden_features, cfg.mlp_dim
    in_dim = 2 * k + 1 + d + (k + 1) + 1 + (k + 1) + m_h
    return {
        "M.weight": (r, r),
        "T": (d, k + 1, k),
        "Wh.weight": (r, cfg.hidden_dim),
        "Wm.weight": (m_h, r),
        "Wu.weight": (r, cfg.embed_dim),
        "Wv.weight": (r, cfg.embed_dim),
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
        "w.weight": (1, cfg.embed_dim),
    }


@dataclass(frozen=True)
class LiteTreeConfig:
    """Geometry contract for a 17-tensor LiteTree head."""

    top_k: int = 20
    embed_dim: int = 5120
    hidden_dim: int = 5120
    depth: int = 15
    rank: int = 512
    mlp_dim: int = 512
    hidden_features: int = 32
    candidate_dropout: float = 0.5
    hidden_dropout: float = 0.1
    mask_token_id: int = DSPARK_NOISE_TOKEN_ID

    @property
    def K(self) -> int:
        return self.top_k

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, mask_token_id: int = DSPARK_NOISE_TOKEN_ID) -> "LiteTreeConfig":
        required = ("K", "d_embed", "d_h", "depth", "hid", "m_h", "r")
        missing = [key for key in required if key not in raw]
        if missing:
            raise ValueError(f"litetree/config.json missing required keys: {missing}")
        cfg = cls(
            top_k=int(raw["K"]),
            embed_dim=int(raw["d_embed"]),
            hidden_dim=int(raw["d_h"]),
            depth=int(raw["depth"]),
            rank=int(raw["r"]),
            mlp_dim=int(raw["hid"]),
            hidden_features=int(raw["m_h"]),
            candidate_dropout=float(raw.get("drop", 0.5)),
            hidden_dropout=float(raw.get("drop_h", 0.1)),
            mask_token_id=int(mask_token_id),
        )
        if cfg.top_k < 2 or cfg.top_k > 64:
            raise ValueError(f"LiteTree K must be in [2, 64], got {cfg.top_k}")
        if cfg.depth < 1 or cfg.depth > 64:
            raise ValueError(f"LiteTree depth must be in [1, 64], got {cfg.depth}")
        if min(cfg.embed_dim, cfg.hidden_dim, cfg.rank, cfg.mlp_dim, cfg.hidden_features) < 1:
            raise ValueError("LiteTree dimensions must be positive")
        return cfg

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None,
             mask_token_id: int = DSPARK_NOISE_TOKEN_ID) -> "LiteTreeConfig":
        raw = json.loads(_checked_bytes(Path(path), expected_sha256).decode("utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("litetree/config.json must decode to a JSON object")
        return cls.from_dict(raw, mask_token_id=mask_token_id)


@weight_container(("markov_embed", "markov_head", "gate_logits"))
@dataclass(frozen=True)
class MarkovFusionSidecar:
    """Optional rank-R DSpark Markov transition fusion sidecar for LiteTree."""

    markov_embed: torch.Tensor
    markov_head: torch.Tensor
    gate_logits: torch.Tensor

    @property
    def rank(self) -> int:
        return int(self.markov_embed.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.markov_embed.shape[0])

    @property
    def depth(self) -> int:
        return int(self.gate_logits.shape[0])


@weight_container(("head", "markov_fusion"))
@dataclass(frozen=True)
class LiteTreeWeights:
    """Persistent zero-offset LiteTree head weights and optional Markov fusion sidecar."""

    config: LiteTreeConfig
    head: dict[str, torch.Tensor]
    markov_fusion: MarkovFusionSidecar | None = None
    manifest_sha256: str | None = None

    @classmethod
    def from_tensors(
        cls,
        config: LiteTreeConfig,
        tensors: Mapping[str, torch.Tensor],
        device: torch.device | str,
        *,
        markov_tensors: Mapping[str, torch.Tensor] | None = None,
        manifest_sha256: str | None = None,
    ) -> "LiteTreeWeights":
        dev = torch.device(device)
        expected = litetree_expected_head_shapes(config)
        if set(tensors.keys()) != set(expected.keys()):
            missing = sorted(set(expected) - set(tensors))
            extra = sorted(set(tensors) - set(expected))
            raise ValueError(f"LiteTree head tensor keys mismatch: missing={missing}, unexpected={extra}")
        head: dict[str, torch.Tensor] = {}
        for name, shape in expected.items():
            tensor = tensors[name]
            if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
                raise ValueError(
                    f"LiteTree head tensor {name!r} requires FP32 {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
                )
            if not torch.isfinite(tensor).all():
                raise ValueError(f"LiteTree head tensor {name!r} contains non-finite values")
            copied = persistent_copy(tensor.detach().to(device=dev, dtype=torch.float32).contiguous())
            record_numeric_tensor(copied)
            head[name] = copied

        markov_fusion = None
        if markov_tensors is not None:
            req_mk = {"markov_embed.weight", "markov_head.weight", "markov_gate_logits"}
            if set(markov_tensors.keys()) != req_mk:
                raise ValueError(
                    f"markov_fusion.safetensors keys must be {sorted(req_mk)}, got {sorted(markov_tensors)}"
                )
            me = markov_tensors["markov_embed.weight"]
            mh = markov_tensors["markov_head.weight"]
            gl = markov_tensors["markov_gate_logits"]
            if me.ndim != 2 or mh.ndim != 2 or me.shape != mh.shape:
                raise ValueError(f"markov_embed and markov_head shape mismatch: {tuple(me.shape)} vs {tuple(mh.shape)}")
            if gl.ndim != 1 or int(gl.shape[0]) != config.depth:
                raise ValueError(f"markov_gate_logits must have shape ({config.depth},), got {tuple(gl.shape)}")
            for nm, t in (("markov_embed.weight", me), ("markov_head.weight", mh), ("markov_gate_logits", gl)):
                if not torch.isfinite(t).all():
                    raise ValueError(f"Markov fusion tensor {nm!r} contains non-finite values")
            me_p = persistent_copy(me.detach().to(device=dev, dtype=torch.bfloat16).contiguous())
            mh_p = persistent_copy(mh.detach().to(device=dev, dtype=torch.bfloat16).contiguous())
            gl_p = persistent_copy(gl.detach().to(device=dev, dtype=torch.float32).contiguous())
            for t in (me_p, mh_p, gl_p):
                record_numeric_tensor(t)
            markov_fusion = MarkovFusionSidecar(markov_embed=me_p, markov_head=mh_p, gate_logits=gl_p)

        return cls(config=config, head=head, markov_fusion=markov_fusion, manifest_sha256=manifest_sha256)

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        device: torch.device | str,
        *,
        mask_token_id: int = DSPARK_NOISE_TOKEN_ID,
        embedding: torch.Tensor | None = None,
        verify_manifest: bool = True,
    ) -> "LiteTreeWeights":
        """Load ``litetree/{config.json,head.safetensors}`` + optional ``markov_fusion.safetensors``."""
        root = Path(checkpoint_dir)
        lt_dir = root / "litetree" if (root / "litetree").is_dir() else root
        cfg_sha = head_sha = manifest_sha = None
        manifest_path = root / "manifest.json"
        if verify_manifest and manifest_path.is_file():
            raw_manifest = manifest_path.read_bytes()
            manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
            manifest = json.loads(raw_manifest.decode("utf-8"))
            digests = manifest.get("files_sha256") or {}
            cfg_sha = digests.get("litetree/config.json")
            head_sha = digests.get("litetree/head.safetensors")
            emb_decl = manifest.get("embedding")
            if embedding is not None and isinstance(emb_decl, dict) and "raw_tensor_sha256" in emb_decl:
                if list(embedding.shape) != emb_decl.get("shape"):
                    raise ValueError(
                        f"LiteTree embedding shape mismatch: expected {emb_decl.get('shape')}, got {list(embedding.shape)}"
                    )
                actual_emb_sha = _embedding_raw_sha256(embedding)
                if actual_emb_sha != emb_decl["raw_tensor_sha256"]:
                    raise ValueError("LiteTree target embedding SHA-256 mismatch against manifest.json")

        cfg = LiteTreeConfig.load(lt_dir / "config.json", expected_sha256=cfg_sha, mask_token_id=mask_token_id)
        head_bytes = _checked_bytes(lt_dir / "head.safetensors", head_sha)
        head_tensors = load_safetensors_bytes(head_bytes)

        markov_tensors = None
        for cand in (lt_dir / "markov_fusion.safetensors", root / "markov_fusion.safetensors"):
            if cand.is_file():
                markov_tensors = load_file(str(cand), device="cpu")
                break

        return cls.from_tensors(
            cfg,
            head_tensors,
            device,
            markov_tensors=markov_tensors,
            manifest_sha256=manifest_sha,
        )


# ---------------------------------------------------------------------------
# MurmurHash3 + Gumbel-32 Triton Primitives (bit-exact with b200_train)
# ---------------------------------------------------------------------------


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
    """Domain-zero MurmurHash3 32-bit hash over broadcastable seed, pos, and token IDs."""
    s_lo = (seed & 0xFFFFFFFF).to(tl.uint64)
    s_hi = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint64)
    p_lo = (pos & 0xFFFFFFFF).to(tl.uint64)
    o32 = (tok & 0xFFFFFFFF).to(tl.uint64)
    h = s_lo * 0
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
    """Position-keyed standard Gumbel(0, 1) variates derived from MurmurHash3."""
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


# ---------------------------------------------------------------------------
# LiteTree Fused MLP Pre-SiLU + Scoring Epilogue Kernels (CUDA-graph safe)
# ---------------------------------------------------------------------------


@triton.jit
def _litetree_embed_rmsnorm_prior_kernel(
    Src,
    Toks,
    PriorW,
    OutEmb,
    OutPrior,
    src_stride,
    VOCAB: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    IS_EMBED: tl.constexpr,
    OUT_BF16: tl.constexpr,
    COMPUTE_PRIOR: tl.constexpr,
):
    """Fused single-pass embedding gather (or dense row read), FP32 RMSNorm, cast, and token prior dot."""
    row = tl.program_id(0).to(tl.int64)
    if IS_EMBED:
        tok = tl.load(Toks + row).to(tl.int64)
        tok = tl.minimum(tl.maximum(tok, 0), VOCAB - 1)
        src_ptr = Src + tok * src_stride
    else:
        src_ptr = Src + row * src_stride

    out_ptr = OutEmb + row * H
    if H == 5120:
        h = tl.arange(0, 1024)
        x0 = tl.load(src_ptr + h).to(tl.float32)
        x1 = tl.load(src_ptr + 1024 + h).to(tl.float32)
        x2 = tl.load(src_ptr + 2048 + h).to(tl.float32)
        x3 = tl.load(src_ptr + 3072 + h).to(tl.float32)
        x4 = tl.load(src_ptr + 4096 + h).to(tl.float32)
        if COMPUTE_PRIOR:
            w0 = tl.load(PriorW + h).to(tl.float32)
            w1 = tl.load(PriorW + 1024 + h).to(tl.float32)
            w2 = tl.load(PriorW + 2048 + h).to(tl.float32)
            w3 = tl.load(PriorW + 3072 + h).to(tl.float32)
            w4 = tl.load(PriorW + 4096 + h).to(tl.float32)
        sum_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)
        if OUT_BF16:
            tl.store(out_ptr + h, (x0 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 1024 + h, (x1 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 2048 + h, (x2 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 3072 + h, (x3 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 4096 + h, (x4 * inv_rms).to(tl.bfloat16))
        else:
            tl.store(out_ptr + h, x0 * inv_rms)
            tl.store(out_ptr + 1024 + h, x1 * inv_rms)
            tl.store(out_ptr + 2048 + h, x2 * inv_rms)
            tl.store(out_ptr + 3072 + h, x3 * inv_rms)
            tl.store(out_ptr + 4096 + h, x4 * inv_rms)
        if COMPUTE_PRIOR:
            raw_prior = tl.sum(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + x4 * w4, axis=0)
            tl.store(OutPrior + row, raw_prior * inv_rms)
    elif BLOCK_H >= H:
        h = tl.arange(0, BLOCK_H)
        hm = h < H
        x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
        if COMPUTE_PRIOR:
            wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)
        xn = x * inv_rms
        if OUT_BF16:
            tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
        else:
            tl.store(out_ptr + h, xn, mask=hm)
        if COMPUTE_PRIOR:
            raw_prior = tl.sum(x * wp, axis=0)
            tl.store(OutPrior + row, raw_prior * inv_rms)
    else:
        sq_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            sq_vec += x * x
        inv_rms = tl.rsqrt(tl.sum(sq_vec, axis=0) * (1.0 / H) + 1e-5)

        prior_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            xn = x * inv_rms
            if OUT_BF16:
                tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
            else:
                tl.store(out_ptr + h, xn, mask=hm)
            if COMPUTE_PRIOR:
                wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
                prior_vec += xn * wp
        if COMPUTE_PRIOR:
            tl.store(OutPrior + row, tl.sum(prior_vec, axis=0))


@triton.jit
def _litetree_layernorm_rows_kernel(
    X,
    Out,
    stride_x,
    stride_o,
    R: tl.constexpr,
    BR: tl.constexpr,
):
    """Parameter-free FP32 layer normalization over strided rows of width R."""
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, BR)
    rm = r < R
    x = tl.load(X + row * stride_x + r, mask=rm, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) * (1.0 / R)
    diff = tl.where(rm, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) * (1.0 / R)
    y = diff * tl.rsqrt(var + 1e-5)
    tl.store(Out + row * stride_o + r, y, mask=rm)


@triton.jit
def _litetree_hidden_finalize_kernel(
    Hp,
    MWmOut,
    G,
    Gh,
    Mlp0HWT,
    PosT,
    Mlp0Bias,
    OutGMix,
    OutGhHp,
    OutMlpHTerm,
    DEPTH: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
    M_H: tl.constexpr,
    MLP_DIM: tl.constexpr,
    BM: tl.constexpr,
):
    """Fuse depth-conditioned g_mix, gh * hp, and hidden MLP context terms."""
    bj = tl.program_id(0).to(tl.int64)
    d = bj % DEPTH

    r = tl.arange(0, BR)
    rm = r < R
    hp = tl.load(Hp + bj * R + r, mask=rm, other=0.0).to(tl.float32)
    m_base = bj * (R + M_H)
    m_part = tl.load(MWmOut + m_base + r, mask=rm, other=0.0).to(tl.float32)
    g_d = tl.load(G + d * R + r, mask=rm, other=0.0).to(tl.float32)
    gh_d = tl.load(Gh + d * R + r, mask=rm, other=0.0).to(tl.float32)
    tl.store(OutGMix + bj * R + r, g_d + m_part, mask=rm)
    tl.store(OutGhHp + bj * R + r, gh_d * hp, mask=rm)

    m = tl.arange(0, BM)
    mm = m < MLP_DIM
    acc = (
        tl.load(Mlp0Bias + m, mask=mm, other=0.0).to(tl.float32)
        + tl.load(PosT + d * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
    )
    for j in range(M_H):
        hm_j = tl.load(MWmOut + m_base + R + j).to(tl.float32)
        w_j = tl.load(Mlp0HWT + j * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        acc += hm_j * w_j
    tl.store(OutMlpHTerm + bj * MLP_DIM + m, acc, mask=mm)


@triton.jit
def _litetree_query_bilinear_kernel(
    URoot,
    UPrev,
    GMix,
    GhHp,
    V,
    OutBilinear,
    u_batch_stride,
    u_depth_stride,
    v_batch_stride,
    v_depth_stride,
    v_k_stride,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SCALE_R: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
):
    """Fused parent query modulation and scaled bilinear score dot product without materializing queries."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
        v_d = tl.full((), 0, dtype=tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
        v_d = d
    bj = b * TOTAL_DEPTH + d

    use_root = (d == 0) | (s == K)
    u_ptr = tl.where(
        use_root,
        URoot + b * R,
        UPrev + b * u_batch_stride + tl.maximum(d - 1, 0) * u_depth_stride + tl.minimum(s, K - 1) * R,
    )
    g_ptr = GMix + bj * R
    gh_ptr = GhHp + bj * R
    v_base = V + b * v_batch_stride + v_d * v_depth_stride

    c = tl.arange(0, BK)
    cm = c < K
    acc = tl.zeros((BK,), dtype=tl.float32)
    for r0 in range(0, R, BLOCK_R):
        col_r = r0 + tl.arange(0, BLOCK_R)
        r_ok = col_r < R
        u_vec = tl.load(u_ptr + col_r, mask=r_ok, other=0.0).to(tl.float32)
        g_vec = tl.load(g_ptr + col_r, mask=r_ok, other=0.0).to(tl.float32)
        gh_vec = tl.load(gh_ptr + col_r, mask=r_ok, other=0.0).to(tl.float32)
        q_vec = u_vec * g_vec + gh_vec
        v_mat = tl.load(
            v_base + c[:, None].to(tl.int64) * v_k_stride + col_r[None, :],
            mask=cm[:, None] & r_ok[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(v_mat * q_vec[None, :], axis=1)

    tl.store(OutBilinear + (bj * SLOTS + s) * K + c, acc * SCALE_R, mask=cm)


@triton.jit
def _litetree_markov_bias_kernel(
    Roots,
    Ids,
    MarkEmbed,
    MarkHead,
    MarkScale,
    GateLogits,
    OutMarkovBias,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    MK_VOCAB: tl.constexpr,
    MK_RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    FP8: tl.constexpr,
    HAS_GATE_LOGITS: tl.constexpr,
    DEFAULT_GATE: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
):
    """Fused Markov parent/candidate embedding gather, inner product, and depth gate scaling."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
    bj = b * TOTAL_DEPTH + d

    use_root = (d == 0) | (s == K)
    ptok = tl.where(
        use_root,
        tl.load(Roots + b).to(tl.int64),
        tl.load(Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0).to(tl.int64),
    )
    ptok = tl.minimum(tl.maximum(ptok, 0), MK_VOCAB - 1)

    c = tl.arange(0, BK)
    cm = c < K
    ctok = tl.load(Ids + bj * K + c, mask=cm, other=0).to(tl.int64)
    ctok = tl.minimum(tl.maximum(ctok, 0), MK_VOCAB - 1)

    acc = tl.zeros((BK,), dtype=tl.float32)
    for r0 in range(0, MK_RANK, BLOCK_R):
        col_r = r0 + tl.arange(0, BLOCK_R)
        r_ok = col_r < MK_RANK
        p_vec = tl.load(MarkEmbed + ptok * MK_RANK + col_r, mask=r_ok, other=0.0).to(tl.float32)
        c_mat = tl.load(
            MarkHead + ctok[:, None] * MK_RANK + col_r[None, :],
            mask=cm[:, None] & r_ok[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(c_mat * p_vec[None, :], axis=1)

    if FP8:
        scale = tl.load(MarkScale + ctok, mask=cm, other=0.0).to(tl.float32)
        acc *= scale
    if HAS_GATE_LOGITS:
        gate = tl.sigmoid(tl.load(GateLogits + d).to(tl.float32))
    else:
        gate = DEFAULT_GATE
    tl.store(OutMarkovBias + (bj * SLOTS + s) * K + c, acc * gate, mask=cm)


@triton.jit
def _litetree_fused_mlp_kernel(
    Roots,
    LogP,
    Ids,
    MlpHTerm,
    Mlp0LpWT,
    Mlp0PrevLpWT,
    Mlp0NoneT,
    Mlp0SlotT,
    Mlp0ParentLpT,
    Mlp0RankT,
    Mlp2W,
    Mlp2B,
    OutMlp,
    OutNone0,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    MLP_DIM: tl.constexpr,
    BM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    OT: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
):
    """Fused none0, parent rank lookup, split-MLP layer 0, SiLU, and layer 2 projection."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
    bj = b * TOTAL_DEPTH + d

    c = tl.arange(0, BK)
    cm = c < K
    lp_vec = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
    ctok_vec = tl.load(Ids + bj * K + c, mask=cm, other=-1).to(tl.int64)

    mx_lp = tl.max(tl.where(cm, lp_vec, -float("inf")), axis=0)
    safe_mx = tl.where(mx_lp == -float("inf"), 0.0, mx_lp)
    sum_exp = tl.sum(tl.where(cm, tl.exp(lp_vec - safe_mx), 0.0), axis=0)
    mass = tl.minimum(mx_lp + tl.log(sum_exp), 0.0)
    neg_expm1 = tl.where(
        mass > -1e-3,
        -mass * (1.0 + mass * (0.5 + mass * (0.16666666666666666 + mass * 0.041666666666666664))),
        1.0 - tl.exp(mass),
    )
    none0 = tl.log(tl.maximum(neg_expm1, 1e-6))
    if s == 0:
        tl.store(OutNone0 + bj, none0)

    use_root = (d == 0) | (s == K)
    ptok = tl.where(
        use_root,
        tl.load(Roots + b).to(tl.int64),
        tl.load(Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0).to(tl.int64),
    )
    parent_rank = tl.min(tl.where(cm & (ctok_vec == ptok), c, K), axis=0).to(tl.int64)
    has_plp = (d > 0) & (s < K)
    plp_s = tl.load(LogP + (bj - 1) * K + tl.minimum(s, K - 1), mask=has_plp, other=0.0).to(tl.float32)

    m = tl.arange(0, BM)
    mm = m < MLP_DIM
    acc = (
        tl.load(MlpHTerm + bj * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        + tl.load(Mlp0SlotT + s * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        + plp_s * tl.load(Mlp0ParentLpT + m, mask=mm, other=0.0).to(tl.float32)
        + tl.load(Mlp0RankT + parent_rank * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        + none0 * tl.load(Mlp0NoneT + m, mask=mm, other=0.0).to(tl.float32)
    )
    for c_i in range(K):
        lp_ci = tl.load(LogP + bj * K + c_i).to(tl.float32)
        acc += lp_ci * tl.load(Mlp0LpWT + c_i * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)
        if d > 0:
            plp_ci = tl.load(LogP + (bj - 1) * K + c_i).to(tl.float32)
            acc += plp_ci * tl.load(Mlp0PrevLpWT + c_i * MLP_DIM + m, mask=mm, other=0.0).to(tl.float32)

    silu = acc * tl.sigmoid(acc)
    out_base = (bj * SLOTS + s) * OUT_DIM
    for o0 in range(0, OUT_DIM, OT):
        o = o0 + tl.arange(0, OT)
        om = o < OUT_DIM
        w2 = tl.load(
            Mlp2W + o[:, None] * MLP_DIM + m[None, :],
            mask=om[:, None] & mm[None, :],
            other=0.0,
        ).to(tl.float32)
        b2 = tl.load(Mlp2B + o, mask=om, other=0.0).to(tl.float32)
        y = b2 + tl.sum(silu[None, :] * w2, axis=1)
        tl.store(OutMlp + out_base + o, y, mask=om)


def _litetree_wave_splits(rank: int, mlp_dim: int, slots: int) -> tuple[int, int, int, int]:
    """Return ``(split_r, chunk_r, split_m, chunk_m)`` fitting within ``slots`` CTAs per batch row."""
    split_r = 1
    for cand in (8, 4, 2):
        if cand <= slots and rank >= cand * 64 and (rank % cand == 0):
            split_r = cand
            break
    if split_r == 1:
        for cand in (8, 4, 2):
            if cand <= slots and rank >= cand * 32 and (rank % cand == 0):
                split_r = cand
                break
    split_m = 1
    for cand in (16, 8, 4, 2):
        if cand <= slots and mlp_dim >= cand * 32 and (mlp_dim % cand == 0):
            split_m = cand
            break
    if split_m == 1:
        for cand in (16, 8, 4, 2):
            if cand <= slots and mlp_dim >= cand * 16 and (mlp_dim % cand == 0):
                split_m = cand
                break
    return split_r, rank // split_r, split_m, mlp_dim // split_m


@triton.jit
def _litetree_post_proj_wave_kernel(
    Roots,
    URoot,
    UBuf,
    GMix,
    GHHp,
    ProjUV,
    VSrc,
    LogP,
    Ids,
    MlpHTerm,
    Mlp0LpWT,
    Mlp0PrevLpWT,
    Mlp0NoneT,
    Mlp0SlotT,
    Mlp0ParentLpT,
    Mlp0RankT,
    Mlp2W,
    Mlp2B,
    MarkEmbed,
    MarkHead,
    MarkScale,
    GateLogits,
    SlotTable,
    TokenPrior,
    PrevBias,
    NextBias,
    LogA,
    NoneBias,
    RepeatBias,
    Seeds,
    RootPos,
    Temperatures,
    OutBilinear,
    OutMarkovBias,
    OutMlp,
    OutNone0,
    OutScores,
    OutNone,
    OutHedged,
    u_stride_b,
    u_stride_d,
    proj_stride_r,
    v_stride_b,
    v_stride_k,
    body_depth,
    epi_depth,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SCALE_R: tl.constexpr,
    MLP_DIM: tl.constexpr,
    BM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    OT: tl.constexpr,
    MK_VOCAB: tl.constexpr,
    MK_RANK: tl.constexpr,
    MK_BLOCK_R: tl.constexpr,
    HAS_MARKOV: tl.constexpr,
    FP8: tl.constexpr,
    HAS_GATE_LOGITS: tl.constexpr,
    DEFAULT_GATE: tl.constexpr,
    NEED_U: tl.constexpr,
    FUSE_HEDGE: tl.constexpr,
    HEDGE_W: tl.constexpr,
    HEDGE_TOP_P: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
    BS: tl.constexpr = 32,
    BO: tl.constexpr = 32,
    SPLIT_R: tl.constexpr = 1,
    CHUNK_R: tl.constexpr = 512,
    SPLIT_M: tl.constexpr = 1,
    CHUNK_M: tl.constexpr = 512,
    TILE_M: tl.constexpr = 64,
):
    """Task-parallel wave executing split-R bilinear, split-M all-slots MLP, Markov bias, u-LN, and epilogue."""
    pid = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    b = pid // SLOTS
    s = pid % SLOTS

    if task == 0:
        if s < SPLIT_R:
            d = (b * 0 + body_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            s_idx = tl.arange(0, BS)
            s_ok = s_idx < SLOTS
            c_idx = tl.arange(0, BK)
            c_ok = c_idx < K
            r_start = s * CHUNK_R
            r_end = tl.minimum(r_start + CHUNK_R, R)
            g_off = bj * R
            v_base = b * v_stride_b
            acc = tl.zeros((BS, BK), dtype=tl.float32)

            for r_off in tl.static_range(0, CHUNK_R, BLOCK_R):
                col_r = r_start + r_off + tl.arange(0, BLOCK_R)
                r_ok = col_r < r_end
                g_m = tl.load(GMix + g_off + col_r, mask=r_ok, other=0.0).to(tl.float32)
                gh_v = tl.load(GHHp + g_off + col_r, mask=r_ok, other=0.0).to(tl.float32)
                u_root_v = tl.load(URoot + b * R + col_r, mask=r_ok, other=0.0).to(tl.float32)
                if d == 0:
                    u_mat = tl.broadcast_to(u_root_v[None, :], (BS, BLOCK_R))
                else:
                    prev_u_base = b * u_stride_b + (d - 1) * u_stride_d
                    s_clamp = tl.minimum(s_idx, K - 1).to(tl.int64)
                    u_prev = tl.load(
                        UBuf + prev_u_base + s_clamp[:, None] * R + col_r[None, :],
                        mask=(s_idx[:, None] < K) & r_ok[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    u_mat = tl.where(s_idx[:, None] < K, u_prev, u_root_v[None, :])
                q_mat = tl.where(s_ok[:, None] & r_ok[None, :], u_mat * g_m[None, :] + gh_v[None, :], 0.0)
                v_mat = tl.load(
                    VSrc + v_base + c_idx[:, None].to(tl.int64) * v_stride_k + col_r[None, :],
                    mask=c_ok[:, None] & r_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(q_mat, tl.trans(v_mat), allow_tf32=False)

            out_base = ((bj * SPLIT_R + s) * SLOTS) * K
            tl.store(
                OutBilinear + out_base + s_idx[:, None].to(tl.int64) * K + c_idx[None, :],
                acc * SCALE_R,
                mask=s_ok[:, None] & c_ok[None, :],
            )
    elif task == 1:
        if s < SPLIT_M:
            d = (b * 0 + body_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            s_idx = tl.arange(0, BS)
            s_ok = s_idx < SLOTS
            c_idx = tl.arange(0, BK)
            c_ok = c_idx < K
            o_idx = tl.arange(0, BO)
            o_ok = o_idx < OUT_DIM

            lp_vec = tl.load(LogP + bj * K + c_idx, mask=c_ok, other=-float("inf")).to(tl.float32)
            ctok_vec = tl.load(Ids + bj * K + c_idx, mask=c_ok, other=-1).to(tl.int64)

            mx_lp = tl.max(tl.where(c_ok, lp_vec, -float("inf")), axis=0)
            safe_mx = tl.where(mx_lp == -float("inf"), 0.0, mx_lp)
            sum_exp = tl.sum(tl.where(c_ok, tl.exp(lp_vec - safe_mx), 0.0), axis=0)
            mass = tl.minimum(mx_lp + tl.log(sum_exp), 0.0)
            neg_expm1 = tl.where(
                mass > -1e-3,
                -mass * (1.0 + mass * (0.5 + mass * (0.16666666666666666 + mass * 0.041666666666666664))),
                1.0 - tl.exp(mass),
            )
            none0 = tl.log(tl.maximum(neg_expm1, 1e-6))
            if s == 0:
                tl.store(OutNone0 + bj, none0)

            root_tok = tl.load(Roots + b).to(tl.int64)
            if d == 0:
                ptoks = tl.full((BS,), 0, dtype=tl.int64) + root_tok
                plp_s = tl.zeros((BS,), dtype=tl.float32)
                plp_vec = tl.zeros((BK,), dtype=tl.float32)
            else:
                s_clamp = tl.minimum(s_idx, K - 1).to(tl.int64)
                prev_toks = tl.load(Ids + (bj - 1) * K + s_clamp, mask=s_idx < K, other=0).to(tl.int64)
                ptoks = tl.where(s_idx < K, prev_toks, root_tok)
                plp_s = tl.load(LogP + (bj - 1) * K + s_clamp, mask=s_idx < K, other=0.0).to(tl.float32)
                plp_vec = tl.load(LogP + (bj - 1) * K + c_idx, mask=c_ok, other=0.0).to(tl.float32)

            match_r = c_ok[None, :] & (ctok_vec[None, :] == ptoks[:, None])
            parent_ranks = tl.min(tl.where(match_r, c_idx[None, :], K), axis=1).to(tl.int64)

            m_start = s * CHUNK_M
            m_end = tl.minimum(m_start + CHUNK_M, MLP_DIM)
            acc = tl.zeros((BS, BO), dtype=tl.float32)
            for m_off in tl.static_range(0, CHUNK_M, TILE_M):
                col_m = m_start + m_off + tl.arange(0, TILE_M)
                m_ok = col_m < m_end
                w_lp = tl.load(
                    Mlp0LpWT + c_idx[:, None].to(tl.int64) * MLP_DIM + col_m[None, :],
                    mask=c_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                ctx_m = (
                    tl.load(MlpHTerm + bj * MLP_DIM + col_m, mask=m_ok, other=0.0).to(tl.float32)
                    + none0 * tl.load(Mlp0NoneT + col_m, mask=m_ok, other=0.0).to(tl.float32)
                    + tl.sum(tl.where(c_ok[:, None], lp_vec[:, None] * w_lp, 0.0), axis=0)
                )
                if d > 0:
                    w_plp = tl.load(
                        Mlp0PrevLpWT + c_idx[:, None].to(tl.int64) * MLP_DIM + col_m[None, :],
                        mask=c_ok[:, None] & m_ok[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    ctx_m += tl.sum(tl.where(c_ok[:, None], plp_vec[:, None] * w_plp, 0.0), axis=0)

                slot_t = tl.load(
                    Mlp0SlotT + s_idx[:, None].to(tl.int64) * MLP_DIM + col_m[None, :],
                    mask=s_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                parent_lp_t = tl.load(Mlp0ParentLpT + col_m, mask=m_ok, other=0.0).to(tl.float32)
                rank_t = tl.load(
                    Mlp0RankT + parent_ranks[:, None] * MLP_DIM + col_m[None, :],
                    mask=s_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                pre = ctx_m[None, :] + slot_t + plp_s[:, None] * parent_lp_t[None, :] + rank_t
                silu = tl.where(s_ok[:, None] & m_ok[None, :], pre * tl.sigmoid(pre), 0.0)
                w2 = tl.load(
                    Mlp2W + o_idx[:, None].to(tl.int64) * MLP_DIM + col_m[None, :],
                    mask=o_ok[:, None] & m_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(silu, tl.trans(w2), allow_tf32=False)

            if s == 0:
                b2 = tl.load(Mlp2B + o_idx, mask=o_ok, other=0.0).to(tl.float32)
                acc += b2[None, :]

            out_base = ((bj * SPLIT_M + s) * SLOTS) * OUT_DIM
            tl.store(
                OutMlp + out_base + s_idx[:, None].to(tl.int64) * OUT_DIM + o_idx[None, :],
                acc,
                mask=s_ok[:, None] & o_ok[None, :],
            )
    elif task == 2:
        if HAS_MARKOV and (s == 0):
            d = (b * 0 + body_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            s_idx = tl.arange(0, BS)
            s_ok = s_idx < SLOTS
            c_idx = tl.arange(0, BK)
            c_ok = c_idx < K

            root_tok = tl.load(Roots + b).to(tl.int64)
            if d == 0:
                ptoks = tl.full((BS,), 0, dtype=tl.int64) + root_tok
            else:
                s_clamp = tl.minimum(s_idx, K - 1).to(tl.int64)
                prev_toks = tl.load(Ids + (bj - 1) * K + s_clamp, mask=s_idx < K, other=0).to(tl.int64)
                ptoks = tl.where(s_idx < K, prev_toks, root_tok)
            ptoks = tl.minimum(tl.maximum(ptoks, 0), MK_VOCAB - 1)
            ctoks = tl.minimum(
                tl.maximum(tl.load(Ids + bj * K + c_idx, mask=c_ok, other=0).to(tl.int64), 0),
                MK_VOCAB - 1,
            )

            acc = tl.zeros((BS, BK), dtype=tl.float32)
            for r0 in tl.static_range(0, MK_RANK, MK_BLOCK_R):
                col_r = r0 + tl.arange(0, MK_BLOCK_R)
                r_ok = col_r < MK_RANK
                p_mat = tl.load(
                    MarkEmbed + ptoks[:, None] * MK_RANK + col_r[None, :],
                    mask=s_ok[:, None] & r_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                c_mat = tl.load(
                    MarkHead + ctoks[:, None] * MK_RANK + col_r[None, :],
                    mask=c_ok[:, None] & r_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(p_mat, tl.trans(c_mat), allow_tf32=False)
            if FP8:
                sc = tl.load(MarkScale + ctoks, mask=c_ok, other=0.0).to(tl.float32)
                acc *= sc[None, :]
            gate = tl.sigmoid(tl.load(GateLogits + d).to(tl.float32)) if HAS_GATE_LOGITS else DEFAULT_GATE
            tl.store(
                OutMarkovBias + (bj * SLOTS + s_idx[:, None].to(tl.int64)) * K + c_idx[None, :],
                acc * gate,
                mask=s_ok[:, None] & c_ok[None, :],
            )
    elif task == 3:
        if NEED_U and (s < K):
            d = (b * 0 + body_depth).to(tl.int64)
            row = b * K + s
            r = tl.arange(0, BR)
            rm = r < R
            x = tl.load(ProjUV + row * proj_stride_r + r, mask=rm, other=0.0).to(tl.float32)
            mean = tl.sum(x, axis=0) * (1.0 / R)
            diff = tl.where(rm, x - mean, 0.0)
            var = tl.sum(diff * diff, axis=0) * (1.0 / R)
            y = diff * tl.rsqrt(var + 1e-5)
            tl.store(UBuf + ((b * TOTAL_DEPTH + d) * K + s) * R + r, y, mask=rm)
    elif task == 4:
        if epi_depth >= 0:
            d = (b * 0 + epi_depth).to(tl.int64)
            bj = b * TOTAL_DEPTH + d
            slot_row = bj * SLOTS + s
            c = tl.arange(0, BK)
            cm = c < K

            lp = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
            none0 = tl.load(OutNone0 + bj).to(tl.float32)

            if SPLIT_M == 1:
                mlp_base = slot_row * OUT_DIM
                bias_c = tl.load(OutMlp + mlp_base + c, mask=cm, other=0.0).to(tl.float32)
                bias_none = tl.load(OutMlp + mlp_base + K).to(tl.float32)
                t_val = tl.load(OutMlp + mlp_base + K + 1).to(tl.float32)
            else:
                bias_c = tl.zeros((BK,), dtype=tl.float32)
                bias_none = tl.full((), 0.0, dtype=tl.float32)
                t_val = tl.full((), 0.0, dtype=tl.float32)
                for sp in tl.static_range(SPLIT_M):
                    mlp_base = ((bj * SPLIT_M + sp) * SLOTS + s) * OUT_DIM
                    bias_c += tl.load(OutMlp + mlp_base + c, mask=cm, other=0.0).to(tl.float32)
                    bias_none += tl.load(OutMlp + mlp_base + K).to(tl.float32)
                    t_val += tl.load(OutMlp + mlp_base + K + 1).to(tl.float32)

            if SPLIT_R == 1:
                bilin = tl.load(OutBilinear + slot_row * K + c, mask=cm, other=0.0).to(tl.float32)
            else:
                bilin = tl.zeros((BK,), dtype=tl.float32)
                for sp in tl.static_range(SPLIT_R):
                    bi_base = ((bj * SPLIT_R + sp) * SLOTS + s) * K
                    bilin += tl.load(OutBilinear + bi_base + c, mask=cm, other=0.0).to(tl.float32)

            log_a_j = tl.load(LogA + d).to(tl.float32)
            temp = tl.exp(log_a_j + t_val)

            slot_bias = tl.load(SlotTable + (d * SLOTS + s) * K + c, mask=cm, other=0.0).to(tl.float32)
            tok_prior = tl.load(TokenPrior + bj * K + c, mask=cm, other=0.0).to(tl.float32)

            use_root = (d == 0) | (s == K)
            ptok = tl.where(
                use_root,
                tl.load(Roots + b).to(tl.int64),
                tl.load(Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0).to(tl.int64),
            )
            ctok = tl.load(Ids + bj * K + c, mask=cm, other=-1).to(tl.int64)

            if d > 0:
                prev_c = tl.load(Ids + (bj - 1) * K + c, mask=cm, other=-2).to(tl.int64)
                match_p = cm[None, :] & (ctok[:, None] == prev_c[None, :])
                rank_p = tl.min(tl.where(match_p, c[None, :], K), axis=1)
            else:
                rank_p = tl.full((BK,), K, dtype=tl.int32)
            nb_prev = tl.load(PrevBias + rank_p, mask=cm, other=0.0).to(tl.float32)

            if d < TOTAL_DEPTH - 1:
                next_c = tl.load(Ids + (bj + 1) * K + c, mask=cm, other=-2).to(tl.int64)
                match_n = cm[None, :] & (ctok[:, None] == next_c[None, :])
                rank_n = tl.min(tl.where(match_n, c[None, :], K), axis=1)
            else:
                rank_n = tl.full((BK,), K, dtype=tl.int32)
            nb_next = tl.load(NextBias + rank_n, mask=cm, other=0.0).to(tl.float32)

            eq_j = tl.load(RepeatBias + d).to(tl.float32)
            rep = tl.where(cm & (ptok == ctok), eq_j, 0.0)

            z = temp * lp + bias_c + slot_bias + tok_prior + nb_prev + nb_next + rep + bilin
            if HAS_MARKOV:
                z += tl.load(OutMarkovBias + slot_row * K + c, mask=cm, other=0.0).to(tl.float32)

            zn = none0 + tl.load(NoneBias + d).to(tl.float32) + bias_none
            z_masked = tl.where(cm, z, -float("inf"))
            max_c = tl.max(z_masked, axis=0)
            mx = tl.maximum(max_c, zn)
            sum_exp = tl.sum(tl.where(cm, tl.exp(z_masked - mx), 0.0), axis=0) + tl.exp(zn - mx)
            lse = mx + tl.log(sum_exp)

            out_s = z - lse
            tl.store(OutScores + slot_row * K + c, out_s, mask=cm)
            tl.store(OutNone + slot_row, zn - lse)

            if FUSE_HEDGE:
                v = lp
                t_tok = tl.where(cm, ctok, 0)
                mx_v = tl.max(tl.where(cm, v, -float("inf")), axis=0)
                e_v = tl.where(cm, tl.exp(v - mx_v), 0.0)
                p_v = e_v / tl.maximum(tl.sum(e_v, axis=0), 1e-30)

                vr = tl.reshape(v, (1, BK))
                tr = tl.reshape(t_tok, (1, BK))
                pr = tl.reshape(p_v, (1, BK))
                mr = tl.reshape(cm, (1, BK))
                vc = tl.reshape(v, (BK, 1))
                tcol = tl.reshape(t_tok, (BK, 1))
                before = mr & ((vr > vc) | ((vr == vc) & (tr < tcol)))
                excl = tl.sum(tl.where(before, pr, 0.0), axis=1)
                kept = cm & (excl < HEDGE_TOP_P)

                seed = tl.load(Seeds + b).to(tl.int64)
                pos = tl.load(RootPos + b).to(tl.int64) + d + 1
                if HAS_TEMPERATURES:
                    req_temp = tl.load(Temperatures + b).to(tl.float32)
                else:
                    req_temp = FIXED_TEMP
                do_hedge = (seed >= 0) & (req_temp > 0.0)

                g = gumbel32(seed + c * 0, pos + c * 0, t_tok)
                q = tl.exp(out_s)
                mass = tl.sum(tl.where(kept, q, 0.0), axis=0)
                zh = tl.where(kept, out_s + g, -float("inf"))
                mzh = tl.max(zh, axis=0)
                mzh = tl.where(mzh == -float("inf"), 0.0, mzh)
                ezh = tl.where(kept, tl.exp(zh - mzh), 0.0)
                den = tl.sum(ezh, axis=0)
                cc = tl.where(den > 0.0, ezh / tl.where(den > 0.0, den, 1.0), 0.0)
                h = tl.log(tl.maximum((1.0 - HEDGE_W) * q + HEDGE_W * mass * cc, 1e-38))
                tl.store(OutHedged + slot_row * K + c, tl.where(kept & do_hedge, h, out_s), mask=cm)


@triton.jit
def _litetree_epilogue_logsoftmax_kernel(
    Roots,
    LogP,
    None0,
    MlpOut,
    SlotTable,
    TokenPrior,
    PrevBias,
    NextBias,
    Ids,
    Bilinear,
    MarkovBias,
    LogA,
    NoneBias,
    RepeatBias,
    Seeds,
    RootPos,
    Temperatures,
    OutScores,
    OutNone,
    OutHedged,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    HAS_MARKOV: tl.constexpr,
    SINGLE_DEPTH: tl.constexpr,
    FUSE_HEDGE: tl.constexpr,
    HEDGE_W: tl.constexpr,
    HEDGE_TOP_P: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
    SPLIT_R: tl.constexpr = 1,
    SPLIT_M: tl.constexpr = 1,
):
    """Fused LiteTree neighbor lookup, logit combination, (K + 1)-way log-softmax, and optional Gumbel Hedge."""
    pid = tl.program_id(0).to(tl.int64)
    s = pid % SLOTS
    if SINGLE_DEPTH:
        b = pid // SLOTS
        d = (b * 0 + depth_idx).to(tl.int64)
    else:
        bj_local = pid // SLOTS
        b = bj_local // TOTAL_DEPTH
        d = bj_local % TOTAL_DEPTH
    bj = b * TOTAL_DEPTH + d
    slot_row = bj * SLOTS + s

    c = tl.arange(0, BK)
    cm = c < K

    lp = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
    none0 = tl.load(None0 + bj).to(tl.float32)

    if SPLIT_M == 1:
        mlp_base = slot_row * (K + 2)
        bias_c = tl.load(MlpOut + mlp_base + c, mask=cm, other=0.0).to(tl.float32)
        bias_none = tl.load(MlpOut + mlp_base + K).to(tl.float32)
        t_val = tl.load(MlpOut + mlp_base + K + 1).to(tl.float32)
    else:
        bias_c = tl.zeros((BK,), dtype=tl.float32)
        bias_none = tl.full((), 0.0, dtype=tl.float32)
        t_val = tl.full((), 0.0, dtype=tl.float32)
        for sp in tl.static_range(SPLIT_M):
            mlp_base = ((bj * SPLIT_M + sp) * SLOTS + s) * (K + 2)
            bias_c += tl.load(MlpOut + mlp_base + c, mask=cm, other=0.0).to(tl.float32)
            bias_none += tl.load(MlpOut + mlp_base + K).to(tl.float32)
            t_val += tl.load(MlpOut + mlp_base + K + 1).to(tl.float32)

    if SPLIT_R == 1:
        bilin = tl.load(Bilinear + slot_row * K + c, mask=cm, other=0.0).to(tl.float32)
    else:
        bilin = tl.zeros((BK,), dtype=tl.float32)
        for sp in tl.static_range(SPLIT_R):
            bi_base = ((bj * SPLIT_R + sp) * SLOTS + s) * K
            bilin += tl.load(Bilinear + bi_base + c, mask=cm, other=0.0).to(tl.float32)

    log_a_j = tl.load(LogA + d).to(tl.float32)
    temp = tl.exp(log_a_j + t_val)

    slot_bias = tl.load(SlotTable + (d * SLOTS + s) * K + c, mask=cm, other=0.0).to(tl.float32)
    tok_prior = tl.load(TokenPrior + bj * K + c, mask=cm, other=0.0).to(tl.float32)

    use_root = (d == 0) | (s == K)
    ptok = tl.where(
        use_root,
        tl.load(Roots + b).to(tl.int64),
        tl.load(Ids + (bj - 1) * K + tl.minimum(s, K - 1), mask=~use_root, other=0).to(tl.int64),
    )
    ctok = tl.load(Ids + bj * K + c, mask=cm, other=-1).to(tl.int64)

    if d > 0:
        prev_c = tl.load(Ids + (bj - 1) * K + c, mask=cm, other=-2).to(tl.int64)
        match_p = cm[None, :] & (ctok[:, None] == prev_c[None, :])
        rank_p = tl.min(tl.where(match_p, c[None, :], K), axis=1)
    else:
        rank_p = tl.full((BK,), K, dtype=tl.int32)
    nb_prev = tl.load(PrevBias + rank_p, mask=cm, other=0.0).to(tl.float32)

    if d < TOTAL_DEPTH - 1:
        next_c = tl.load(Ids + (bj + 1) * K + c, mask=cm, other=-2).to(tl.int64)
        match_n = cm[None, :] & (ctok[:, None] == next_c[None, :])
        rank_n = tl.min(tl.where(match_n, c[None, :], K), axis=1)
    else:
        rank_n = tl.full((BK,), K, dtype=tl.int32)
    nb_next = tl.load(NextBias + rank_n, mask=cm, other=0.0).to(tl.float32)

    eq_j = tl.load(RepeatBias + d).to(tl.float32)
    rep = tl.where(cm & (ptok == ctok), eq_j, 0.0)

    z = temp * lp + bias_c + slot_bias + tok_prior + nb_prev + nb_next + rep + bilin
    if HAS_MARKOV:
        z += tl.load(MarkovBias + slot_row * K + c, mask=cm, other=0.0).to(tl.float32)

    zn = none0 + tl.load(NoneBias + d).to(tl.float32) + bias_none
    z_masked = tl.where(cm, z, -float("inf"))
    max_c = tl.max(z_masked, axis=0)
    mx = tl.maximum(max_c, zn)
    sum_exp = tl.sum(tl.where(cm, tl.exp(z_masked - mx), 0.0), axis=0) + tl.exp(zn - mx)
    lse = mx + tl.log(sum_exp)

    out_s = z - lse
    tl.store(OutScores + slot_row * K + c, out_s, mask=cm)
    tl.store(OutNone + slot_row, zn - lse)

    if FUSE_HEDGE:
        v = lp
        t_tok = tl.where(cm, ctok, 0)
        mx_v = tl.max(tl.where(cm, v, -float("inf")), axis=0)
        e_v = tl.where(cm, tl.exp(v - mx_v), 0.0)
        p_v = e_v / tl.maximum(tl.sum(e_v, axis=0), 1e-30)

        vr = tl.reshape(v, (1, BK))
        tr = tl.reshape(t_tok, (1, BK))
        pr = tl.reshape(p_v, (1, BK))
        mr = tl.reshape(cm, (1, BK))
        vc = tl.reshape(v, (BK, 1))
        tcol = tl.reshape(t_tok, (BK, 1))
        before = mr & ((vr > vc) | ((vr == vc) & (tr < tcol)))
        excl = tl.sum(tl.where(before, pr, 0.0), axis=1)
        kept = cm & (excl < HEDGE_TOP_P)

        seed = tl.load(Seeds + b).to(tl.int64)
        pos = tl.load(RootPos + b).to(tl.int64) + d + 1
        if HAS_TEMPERATURES:
            req_temp = tl.load(Temperatures + b).to(tl.float32)
        else:
            req_temp = FIXED_TEMP
        do_hedge = (seed >= 0) & (req_temp > 0.0)

        g = gumbel32(seed + c * 0, pos + c * 0, t_tok)
        q = tl.exp(out_s)
        mass = tl.sum(tl.where(kept, q, 0.0), axis=0)
        zh = tl.where(kept, out_s + g, -float("inf"))
        mzh = tl.max(zh, axis=0)
        mzh = tl.where(mzh == -float("inf"), 0.0, mzh)
        ezh = tl.where(kept, tl.exp(zh - mzh), 0.0)
        den = tl.sum(ezh, axis=0)
        cc = tl.where(den > 0.0, ezh / tl.where(den > 0.0, den, 1.0), 0.0)
        h = tl.log(tl.maximum((1.0 - HEDGE_W) * q + HEDGE_W * mass * cc, 1e-38))
        tl.store(OutHedged + slot_row * K + c, tl.where(kept & do_hedge, h, out_s), mask=cm)


# ---------------------------------------------------------------------------
# Batched CUDA-Graph-Safe Gumbel Hedge & Best-First Tree Builder Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _hedge_rows_batched_kernel(
    S,
    Ids,
    LogP,
    Seeds,
    RootPos,
    Out,
    ROWS: tl.constexpr,
    NS: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    W: tl.constexpr,
    TOP_P: tl.constexpr,
):
    """Batched position-keyed Gumbel Hedge over [B, ROWS, NS, K], parallel across all (b, j, s)."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    s = tl.program_id(2).to(tl.int64)
    c = tl.arange(0, BK)
    cm = c < K

    bj = b * ROWS + j
    v = tl.load(LogP + bj * K + c, mask=cm, other=-float("inf")).to(tl.float32)
    t = tl.load(Ids + bj * K + c, mask=cm, other=0).to(tl.int64)
    mx = tl.max(tl.where(cm, v, -float("inf")), axis=0)
    e = tl.where(cm, tl.exp(v - mx), 0.0)
    p = e / tl.maximum(tl.sum(e, axis=0), 1e-30)

    vr = tl.reshape(v, (1, BK))
    tr = tl.reshape(t, (1, BK))
    pr = tl.reshape(p, (1, BK))
    mr = tl.reshape(cm, (1, BK))
    vc = tl.reshape(v, (BK, 1))
    tcol = tl.reshape(t, (BK, 1))
    before = mr & ((vr > vc) | ((vr == vc) & (tr < tcol)))
    excl = tl.sum(tl.where(before, pr, 0.0), axis=1)
    kept = cm & (excl < TOP_P)

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + j + 1
    g = gumbel32(seed + c * 0, pos + c * 0, t)

    slot_off = (bj * NS + s) * K
    x = tl.load(S + slot_off + c, mask=cm, other=-float("inf")).to(tl.float32)
    q = tl.exp(x)
    mass = tl.sum(tl.where(kept, q, 0.0), axis=0)
    z = tl.where(kept, x + g, -float("inf"))
    mz = tl.max(z, axis=0)
    mz = tl.where(mz == -float("inf"), 0.0, mz)
    ez = tl.where(kept, tl.exp(z - mz), 0.0)
    den = tl.sum(ez, axis=0)
    cc = tl.where(den > 0.0, ez / tl.where(den > 0.0, den, 1.0), 0.0)
    h = tl.log(tl.maximum((1.0 - W) * q + W * mass * cc, 1e-38))
    tl.store(
        Out + slot_off + c,
        tl.where(kept & (seed >= 0), h, x),
        mask=cm,
    )


@triton.jit
def _lattice_sort_batched_kernel(
    Lattice,
    SRank,
    SScore,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    NSLOT: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    TOP1_LOG_BONUS: tl.constexpr,
    EDGE_LOG_BONUS: tl.constexpr,
):
    """Sort each [NSLOT, K] score slab in decreasing order with deterministic low-index tie-break."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    s = tl.arange(0, BS)
    c = tl.arange(0, BC)
    m = (s[:, None] < NSLOT) & (c[None, :] < K)
    base = (b * ROWS + j) * NSLOT * K
    x = tl.load(Lattice + base + s[:, None] * K + c[None, :], mask=m, other=-float("inf")).to(tl.float32)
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
    tl.store(SRank + base + s[:, None] * K + c[None, :], rk, mask=m)
    tl.store(SScore + base + s[:, None] * K + c[None, :], xs, mask=m)


@triton.jit
def _f64_to_ord64(x):
    """Map finite or -inf IEEE-754 float64 values to order-preserving signed int64 keys."""
    bits = x.to(tl.int64, bitcast=True)
    neg_zero = tl.full((), -0x7FFFFFFFFFFFFFFF - 1, dtype=tl.int64)
    bits = tl.where(bits == neg_zero, 0, bits)
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFFFFFFFFFF)


@triton.jit
def _ord64_to_f64(o):
    """Invert ``_f64_to_ord64`` back to the exact IEEE-754 float64 bit pattern."""
    bits = tl.where(o >= 0, o, o ^ 0x7FFFFFFFFFFFFFFF)
    return bits.to(tl.float64, bitcast=True)


@triton.jit
def _best_first_combine_ord64(ord_a, meta_a, cum_a, ord_b, meta_b, cum_b):
    """Combine two best-first frontier lanes maximizing ordered score and tie-breaking by lowest metadata key."""
    take_a = (ord_a > ord_b) | ((ord_a == ord_b) & (meta_a < meta_b))
    return (
        tl.where(take_a, ord_a, ord_b),
        tl.where(take_a, meta_a, meta_b),
        tl.where(take_a, cum_a, cum_b),
    )


@triton.jit
def _lattice_tree_lazy_batched_kernel(
    SRank,
    SScore,
    RawScores,
    TokenRows,
    Roots,
    RootPositions,
    Budgets,
    MaxOddNodes,
    OutTokens,
    OutParents,
    OutDepths,
    OutPositions,
    OutLengths,
    OutReachProbs,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    NSLOT: tl.constexpr,
    MAX_BUDGET: tl.constexpr,
    VERIFY_BUDGET: tl.constexpr,
    FB: tl.constexpr,
    HAS_BUDGETS: tl.constexpr,
    HAS_MAX_ODD: tl.constexpr,
    MAX_DEPTH: tl.constexpr = 0,
):
    """Batched FP64 best-first tree builder using single-pass warp argmax and parallel reach-prob epilogue."""
    b = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, FB)

    root_tok = tl.load(Roots + b).to(tl.int64)
    root_pos = tl.load(RootPositions + b).to(tl.int64)
    if HAS_BUDGETS:
        budget = tl.minimum(tl.maximum(tl.load(Budgets + b).to(tl.int32), 1), MAX_BUDGET)
    else:
        budget = MAX_BUDGET
    if HAS_MAX_ODD:
        max_odd = tl.maximum(tl.load(MaxOddNodes + b).to(tl.int32), 1)
    else:
        max_odd = MAX_BUDGET

    sbase = b * ROWS * NSLOT * K
    tbase = b * ROWS * K
    obase = b * MAX_BUDGET

    r0 = tl.load(SRank + sbase + (NSLOT - 1) * K)
    s0 = tl.load(SScore + sbase + (NSLOT - 1) * K).to(tl.float64)
    neg_inf_ord = _f64_to_ord64(tl.full((), -float("inf"), dtype=tl.float64))
    s0_ord = _f64_to_ord64(s0)

    root = e == 0
    sc_ord = tl.where(root, s0_ord, neg_inf_ord)
    cum = tl.zeros((FB,), dtype=tl.float64)
    row = tl.zeros((FB,), dtype=tl.int32)
    slot = tl.where(root, NSLOT - 1, 0)
    ptr = tl.zeros((FB,), dtype=tl.int32)
    rk = tl.where(root, r0, 0)

    out_par = tl.full((FB,), -1, dtype=tl.int32)
    out_par_slot = tl.zeros((FB,), dtype=tl.int32)
    out_dep = tl.where(root, 0, -1)
    out_valid = root
    actual_len = tl.full((), 1, tl.int32)
    odd_count = ((root_pos & 1) == 1).to(tl.int32)

    USE_I64_META: tl.constexpr = (FB > 32) or (ROWS > 63)
    if MAX_BUDGET > 1:
        for node in tl.range(1, MAX_BUDGET, num_stages=1):
            in_budget = node < budget
            if HAS_MAX_ODD:
                enforce_odd = node < VERIFY_BUDGET
                child_is_odd = ((root_pos + row.to(tl.int64) + 1) & 1) == 1
                cand_ord = tl.where(enforce_odd & (odd_count >= max_odd) & child_is_odd, neg_inf_ord, sc_ord)
            else:
                cand_ord = sc_ord

            if USE_I64_META:
                meta = (
                    (e.to(tl.int64) << 28)
                    | (rk.to(tl.int64) << 21)
                    | (row.to(tl.int64) << 14)
                    | (slot.to(tl.int64) << 7)
                    | ptr.to(tl.int64)
                )
            else:
                # Top bits (e, rk) strictly preserve lexicographic e * K + rk tie-breaking across distinct lanes.
                meta = (e << 26) | (rk << 20) | (row << 14) | (slot << 7) | ptr

            mx_ord, best_meta, c_w = tl.reduce((cand_ord, meta, cum), axis=0, combine_fn=_best_first_combine_ord64)
            if USE_I64_META:
                w = ((best_meta >> 28) & 127).to(tl.int32)
                rank = ((best_meta >> 21) & 127).to(tl.int32)
                r_w = ((best_meta >> 14) & 127).to(tl.int32)
                s_w = ((best_meta >> 7) & 127).to(tl.int32)
                p_w = (best_meta & 127).to(tl.int32)
            else:
                w = (best_meta >> 26) & 31
                rank = (best_meta >> 20) & 63
                r_w = (best_meta >> 14) & 63
                s_w = (best_meta >> 7) & 127
                p_w = best_meta & 127

            depth = r_w + 1
            valid = in_budget & (mx_ord > neg_inf_ord)
            mx = _ord64_to_f64(mx_ord)

            actual_len += valid.to(tl.int32)
            if HAS_MAX_ODD:
                odd_count += (valid & (((root_pos + depth.to(tl.int64)) & 1) == 1)).to(tl.int32)

            nxt = p_w + 1
            has_n = nxt < K
            parent_base = sbase + (r_w * NSLOT + s_w) * K
            nr = tl.load(SRank + parent_base + nxt, mask=has_n, other=0)
            ns = tl.load(SScore + parent_base + nxt, mask=has_n, other=0.0)
            has_c = depth < ROWS
            child_base = sbase + (depth * NSLOT + rank) * K
            cr = tl.load(SRank + child_base, mask=has_c, other=0)
            cs = tl.load(SScore + child_base, mask=has_c, other=0.0)

            next_parent_ord = tl.where(valid & has_n, _f64_to_ord64(c_w + ns.to(tl.float64)), neg_inf_ord)
            next_child_ord = tl.where(valid & has_c, _f64_to_ord64(mx + cs.to(tl.float64)), neg_inf_ord)

            sel = e == w
            newe = e == node
            sc_ord = tl.where(sel, next_parent_ord, sc_ord)
            rk = tl.where(sel, nr, rk)
            ptr = tl.where(sel, nxt, ptr)

            sc_ord = tl.where(newe, next_child_ord, sc_ord)
            cum = tl.where(newe, mx, cum)
            row = tl.where(newe, depth, row)
            slot = tl.where(newe, rank, slot)
            ptr = tl.where(newe, 0, ptr)
            rk = tl.where(newe, cr, rk)

            out_par = tl.where(newe, tl.where(valid, w, -1), out_par)
            out_par_slot = tl.where(newe, s_w, out_par_slot)
            out_dep = tl.where(newe, tl.where(valid, depth, -1), out_dep)
            out_valid = tl.where(newe, valid, out_valid)

    in_b = e < MAX_BUDGET
    is_child = in_b & out_valid & (e > 0)
    par_row = tl.maximum(out_dep - 1, 0)
    tok_child = tl.load(TokenRows + tbase + par_row * K + slot, mask=is_child, other=0).to(tl.int64)
    tokens = tl.where(root, root_tok, tl.where(is_child, tok_child, 0))
    positions = tl.where(out_valid, root_pos + out_dep.to(tl.int64), -1)

    raw_edge = tl.load(
        RawScores + sbase + (par_row * NSLOT + out_par_slot) * K + slot,
        mask=is_child,
        other=-float("inf"),
    ).to(tl.float64)

    rc = tl.where(root, 0.0, -float("inf"))
    safe_par = tl.maximum(out_par, 0)
    EFF_DEPTH: tl.constexpr = (ROWS if ROWS < (MAX_BUDGET - 1) else (MAX_BUDGET - 1)) if MAX_DEPTH == 0 else MAX_DEPTH
    if EFF_DEPTH > 0:
        for d in tl.static_range(1, EFF_DEPTH + 1):
            par_rc = tl.gather(rc, safe_par, axis=0)
            rc = tl.where(is_child & (out_dep == d), par_rc + raw_edge, rc)

    reach_p = tl.where(
        root,
        1.0,
        tl.where(is_child, tl.minimum(tl.maximum(tl.exp(rc), 0.0), 1.0).to(tl.float32), 0.0),
    )

    tl.store(OutTokens + obase + e, tokens, mask=in_b)
    tl.store(OutParents + obase + e, out_par, mask=in_b)
    tl.store(OutDepths + obase + e, out_dep, mask=in_b)
    tl.store(OutPositions + obase + e, positions, mask=in_b)
    tl.store(OutReachProbs + obase + e, reach_p, mask=in_b)
    tl.store(OutLengths + b, actual_len)


@triton.jit
def _tree_depth_survival_confidence_kernel(
    ReachProbs,
    Depths,
    Active,
    OutConfidence,
    NODES: tl.constexpr,
    NODE_BLOCK: tl.constexpr,
    MAX_DRAFTS: tl.constexpr,
    EPS: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
):
    """Compute exact depth-summed survival ratios c_d = clamp(S_d / max(S_{d-1}, eps), 0, 1) per row."""
    b = tl.program_id(0).to(tl.int64)
    act = (tl.load(Active + b) != 0) if HAS_ACTIVE else tl.full((), True, tl.int1)
    n = tl.arange(0, NODE_BLOCK)
    nm = n < NODES
    base = b * NODES
    raw_rp = tl.load(ReachProbs + base + n, mask=nm, other=0.0).to(tl.float32)
    finite_rp = tl.where((raw_rp == raw_rp) & (raw_rp > 0.0), tl.minimum(raw_rp, 1.0), 0.0)
    dep = tl.load(Depths + base + n, mask=nm, other=-1).to(tl.int32)

    prev_s = tl.full((), 1.0, dtype=tl.float32)
    out_base = b * MAX_DRAFTS
    for d in tl.static_range(1, MAX_DRAFTS + 1):
        s_d = tl.sum(tl.where(nm & (dep == d), finite_rp, 0.0), axis=0)
        s_d = tl.minimum(tl.maximum(s_d, 0.0), prev_s)
        denom = tl.maximum(prev_s, EPS)
        ratio = tl.minimum(tl.maximum(s_d / denom, 0.0), 1.0)
        c_d = tl.where(act & (prev_s > EPS), ratio, 0.0)
        tl.store(OutConfidence + out_base + (d - 1), c_d)
        prev_s = s_d


# ---------------------------------------------------------------------------
# Device-Resident Sample-and-Match Tree Verification Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _vocab_gumbel_argmax_pass1_kernel(
    Logits,
    TreeDepths,
    Seeds,
    RootPos,
    Temperatures,
    BlockBestVal,
    BlockBestTok,
    logit_row_stride,
    NODES: tl.constexpr,
    VOCAB: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCKS: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Pass 1: per-block Gumbel-max (or greedy when T==0) reduction across full vocabulary."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    b = row // NODES
    depth = tl.load(TreeDepths + row).to(tl.int64)
    valid_node = depth >= 0

    tok = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    in_v = (tok < VOCAB) & valid_node
    z = tl.load(Logits + row * logit_row_stride + tok, mask=in_v, other=-float("inf")).to(tl.float32)

    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    use_gumbel = (temp > 0.0) & (seed >= 0)
    safe_t = tl.where(temp > 0.0, temp, 1.0)
    g = tl.where(use_gumbel, gumbel32(seed + tok * 0, pos + tok * 0, tok.to(tl.int64)), 0.0)
    score = tl.where(in_v, tl.div_rn(z, safe_t) + g, -float("inf"))

    best_val = tl.max(score, axis=0)
    is_best = in_v & (score == best_val)
    best_tok = tl.min(tl.where(is_best, tok, VOCAB + 1), axis=0)
    best_tok = tl.where(valid_node & (best_tok < VOCAB), best_tok, 0)

    out_idx = row * BLOCKS + blk
    tl.store(BlockBestVal + out_idx, best_val)
    tl.store(BlockBestTok + out_idx, best_tok.to(tl.int64))


@triton.jit
def _vocab_gumbel_argmax_pass2_kernel(
    BlockBestVal,
    BlockBestTok,
    OutSampled,
    BLOCKS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Pass 2: reduce block maxima into exact global Gumbel-max token ID per tree node."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_B)
    m = offs < BLOCKS
    vals = tl.load(BlockBestVal + row * BLOCKS + offs, mask=m, other=-float("inf")).to(tl.float32)
    toks = tl.load(BlockBestTok + row * BLOCKS + offs, mask=m, other=0).to(tl.int64)
    mx = tl.max(vals, axis=0)
    best_blk = tl.min(tl.where(m & (vals == mx), offs, BLOCK_B), axis=0)
    winner = tl.sum(tl.where(offs == best_blk, toks, 0), axis=0)
    tl.store(OutSampled + row, winner)


@triton.jit
def _support_gumbel_argmax_batched_kernel(
    TargetIds,
    TargetWeights,
    TreeDepths,
    Seeds,
    RootPos,
    OutSampled,
    NODES: tl.constexpr,
    SUPPORT: tl.constexpr,
    SUPPORT_BLOCK: tl.constexpr,
):
    """Batched Gumbel-max over top-K filtered target support [B, N, SUPPORT] in FP64."""
    row = tl.program_id(0).to(tl.int64)
    b = row // NODES
    depth = tl.load(TreeDepths + row).to(tl.int64)
    offs = tl.arange(0, SUPPORT_BLOCK)
    sm = offs < SUPPORT
    ids = tl.load(TargetIds + row * SUPPORT + offs, mask=sm, other=-1).to(tl.int64)
    w = tl.load(TargetWeights + row * SUPPORT + offs, mask=sm, other=0.0).to(tl.float64)
    ok = sm & (w > 0.0) & (depth >= 0)
    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    g = tl.where(
        seed >= 0,
        gumbel32(seed + offs * 0, pos + offs * 0, tl.where(ok, ids, 0)).to(tl.float64),
        0.0,
    )
    score = tl.where(ok, tl.log(tl.where(ok, w, 1.0)) + g, -float("inf"))
    best = tl.max(score, axis=0)
    rank = tl.min(tl.where(ok & (score == best), offs, SUPPORT_BLOCK), axis=0)
    rank = tl.minimum(rank, SUPPORT - 1)
    sampled = tl.sum(tl.where(offs == rank, ids, 0), axis=0)
    tl.store(OutSampled + row, tl.where(depth >= 0, sampled, 0))


@triton.jit
def _tree_walk_accept_kernel(
    TreeTokens,
    TreeParents,
    TreeDepths,
    SampledTokens,
    Active,
    TokenLimits,
    RowSlotIds,
    EosIds,
    EosCounts,
    DistOk,
    RawLse,
    OutPathLen,
    OutPathNodes,
    OutEmittedTokens,
    OutPathInputTokens,
    OutTerminalNode,
    OutBonusTokens,
    OutOfferedDrafts,
    OutAcceptedDrafts,
    OutCarrySrcRows,
    OutValid,
    OutSurvival,
    OutPathRawLse,
    NODES: tl.constexpr,
    NODE_BLOCK: tl.constexpr,
    CARRY_BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    EOS_WIDTH: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_EOS: tl.constexpr,
    HAS_DIST_OK_PER_NODE: tl.constexpr,
    HAS_DIST_OK_PER_ROW: tl.constexpr,
    HAS_RAW_LSE: tl.constexpr,
    WRITE_SURVIVAL: tl.constexpr,
):
    """Device-resident sample-and-match tree acceptance, survival, path raw_lse, and carry extraction."""
    b = tl.program_id(0).to(tl.int64)
    n_offs = tl.arange(0, NODE_BLOCK)
    nm = n_offs < NODES
    base = b * NODES

    act = tl.load(Active + b) != 0
    tokens = tl.load(TreeTokens + base + n_offs, mask=nm, other=-1).to(tl.int64)
    parents = tl.load(TreeParents + base + n_offs, mask=nm, other=-2).to(tl.int32)
    depths = tl.load(TreeDepths + base + n_offs, mask=nm, other=-1).to(tl.int32)
    sampled = tl.load(SampledTokens + base + n_offs, mask=nm, other=0).to(tl.int64)

    max_depth = tl.maximum(tl.max(tl.where(nm, depths, 0), axis=0), 0)
    if HAS_LIMITS:
        limit = tl.minimum(tl.maximum(tl.load(TokenLimits + b).to(tl.int32), 1), NODES)
    else:
        limit = NODES

    current = tl.full((), 0, tl.int32)
    path_len = tl.full((), 1, tl.int32)
    path = tl.where(n_offs == 0, 0, -1).to(tl.int32)
    emitted = tl.full((NODE_BLOCK,), -1, tl.int64)
    walking = act

    for step in tl.range(0, NODES - 1, num_stages=1):
        step_ok = walking & (step < max_depth) & (path_len < limit)
        prop = tl.sum(tl.where(n_offs == current, sampled, 0), axis=0)
        matches = nm & step_ok & (parents == current) & (tokens == prop)
        child = tl.min(tl.where(matches, n_offs, NODE_BLOCK), axis=0).to(tl.int32)
        found = step_ok & (child < NODE_BLOCK)
        emitted = tl.where(step_ok & (n_offs == path_len - 1), prop, emitted)
        path = tl.where(found & (n_offs == path_len), child, path)
        path_len += found.to(tl.int32)
        current = tl.where(found, child, current)
        walking = tl.where(step_ok, found, walking)

    # Emit terminal bonus when loop ended because walk reached a leaf or token limit.
    term_prop = tl.sum(tl.where(n_offs == current, sampled, 0), axis=0)
    emitted = tl.where(walking & (n_offs == path_len - 1), term_prop, emitted)

    # Extract input tokens (and optional raw_lse) along path: path_inputs[k] = tokens[path[k]].
    path_inputs = tl.full((NODE_BLOCK,), 0, tl.int64)
    if HAS_RAW_LSE:
        node_lse = tl.load(RawLse + base + n_offs, mask=nm, other=0.0).to(tl.float32)
        path_lse = tl.full((NODE_BLOCK,), 0.0, tl.float32)
    for k_i in tl.range(0, NODES, num_stages=1):
        p_node = tl.sum(tl.where(n_offs == k_i, path, 0), axis=0)
        tok_k = tl.sum(tl.where(n_offs == p_node, tokens, 0), axis=0)
        path_inputs = tl.where((n_offs == k_i) & (k_i < path_len), tok_k, path_inputs)
        if HAS_RAW_LSE:
            safe_node = tl.minimum(tl.maximum(p_node, 0), NODES - 1)
            lse_k = tl.sum(tl.where(n_offs == safe_node, node_lse, 0.0), axis=0)
            path_lse = tl.where(n_offs == k_i, lse_k, path_lse)

    # Truncate path cleanly at first EOS token if present among committed outputs.
    hit_eos = tl.full((), False, tl.int1)
    if HAS_EOS and EOS_WIDTH > 0:
        slot = tl.load(RowSlotIds + b).to(tl.int64)
        slot_ok = (slot >= 0) & (slot < CAPACITY)
        safe_slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        eos_cnt = tl.where(slot_ok, tl.load(EosCounts + safe_slot), 0)
        eos_hit = tl.zeros((NODE_BLOCK,), dtype=tl.int1)
        for e_i in tl.range(0, EOS_WIDTH, num_stages=1):
            ev = e_i < eos_cnt
            etok = tl.load(EosIds + safe_slot * EOS_WIDTH + e_i, mask=ev, other=-1).to(tl.int64)
            eos_hit = eos_hit | (ev & (n_offs < path_len) & (emitted == etok))
        hit_eos = tl.max(eos_hit.to(tl.int32), axis=0) != 0
        first_eos = tl.min(tl.where(eos_hit, n_offs + 1, NODE_BLOCK), axis=0).to(tl.int32)
        path_len = tl.minimum(path_len, first_eos)

    final_len = tl.where(act, path_len, 0)
    term_idx = tl.maximum(final_len - 1, 0)
    terminal = tl.sum(tl.where(n_offs == term_idx, path, 0), axis=0)
    bonus = tl.sum(tl.where(n_offs == term_idx, emitted, 0), axis=0)

    dist_ok = tl.full((), True, tl.int1)
    if HAS_DIST_OK_PER_NODE:
        node_ok = tl.load(DistOk + base + n_offs, mask=nm, other=1).to(tl.int32)
        dist_ok = tl.min(tl.where(nm, node_ok, 1), axis=0) != 0
    elif HAS_DIST_OK_PER_ROW:
        dist_ok = tl.load(DistOk + b) != 0
    final_valid = act & dist_ok

    in_path = nm & (n_offs < final_len)
    offered = tl.where(act, tl.minimum(max_depth, tl.maximum(limit - 1, 0)), 0)
    accepted = tl.where(act, tl.maximum(final_len - 1, 0), 0)
    tl.store(OutPathLen + b, final_len)
    tl.store(OutPathNodes + base + n_offs, tl.where(in_path, path, 0), mask=nm)
    tl.store(OutEmittedTokens + base + n_offs, tl.where(in_path, emitted, -1), mask=nm)
    tl.store(OutPathInputTokens + base + n_offs, tl.where(in_path, path_inputs, 0), mask=nm)
    tl.store(OutTerminalNode + b, tl.where(act, terminal, 0))
    tl.store(OutBonusTokens + b, tl.where(act, bonus, 0))
    tl.store(OutOfferedDrafts + b, offered)
    tl.store(OutAcceptedDrafts + b, accepted)
    tl.store(OutValid + b, final_valid)
    if HAS_RAW_LSE:
        tl.store(OutPathRawLse + base + n_offs, path_lse, mask=nm)
    if WRITE_SURVIVAL:
        sm = n_offs < (NODES - 1)
        obs_s = final_valid & (n_offs < offered)
        surv_v = tl.where(obs_s, (n_offs < accepted).to(tl.float32), -1.0)
        tl.store(OutSurvival + b * (NODES - 1) + n_offs, surv_v, mask=sm)

    # Extract only token-matched uncommitted continuations from terminal_node for Prediction Carry.
    # Rejected children (tokens != bonus) and post-EOS steps never carry; they map to -1 (noise fallback).
    c_base = b * CARRY_BLOCK
    tl.store(OutCarrySrcRows + c_base, -1)
    cur_c = terminal
    want_tok = bonus
    carry_ok = act & (~hit_eos)
    for m_i in tl.range(1, CARRY_BLOCK, num_stages=1):
        has_cur = carry_ok & (cur_c >= 0) & (cur_c < NODES)
        match_m = nm & has_cur & (parents == cur_c) & (tokens == want_tok)
        child_m = tl.min(tl.where(match_m, n_offs, NODE_BLOCK), axis=0).to(tl.int32)
        ok_m = has_cur & (child_m < NODE_BLOCK)
        tl.store(OutCarrySrcRows + c_base + m_i, tl.where(ok_m, child_m, -1))
        next_want = tl.sum(tl.where(n_offs == child_m, sampled, 0), axis=0)
        carry_ok = ok_m
        cur_c = tl.where(ok_m, child_m, -1)
        want_tok = next_want


# ---------------------------------------------------------------------------
# High-Level CUDA-Graph-Safe Scorer, Tree Builder, and Verifier Classes
# ---------------------------------------------------------------------------


def _rank_in_row(tokens: torch.Tensor, candidates: torch.Tensor, top_k: int) -> torch.Tensor:
    """Rank of each token in ``candidates [B, D, K]``, or ``K`` when absent."""
    eq = tokens[..., None] == candidates[:, :, None, :]
    has = eq.any(dim=-1)
    first = eq.to(torch.int32).argmax(dim=-1).to(torch.int64)
    # Clamp guarantees [0, top_k] even on padded reduction lanes inside Inductor-fused gather kernels.
    return torch.where(has, first, top_k).clamp(0, top_k)


def _rms_norm_fp32(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _markov_head_vocab_size(markov_head) -> int:
    if isinstance(markov_head, torch.Tensor):
        return int(markov_head.shape[0])
    if hasattr(markov_head, "out_features"):
        return int(markov_head.out_features)
    if hasattr(markov_head, "values") and isinstance(markov_head.values, torch.Tensor):
        return int(markov_head.values.shape[0])
    raise TypeError(f"Unsupported markov_head type: {type(markov_head).__name__}")


def _gather_markov_head_rows(markov_head, indices: torch.Tensor) -> torch.Tensor:
    """Gather FP32 Markov head rows from dense tensors or row-scaled E4M3 weights."""
    if isinstance(markov_head, torch.Tensor):
        return F.embedding(indices, markov_head).float()
    if hasattr(markov_head, "values") and hasattr(markov_head, "scale"):
        vals = F.embedding(indices, markov_head.values).float()
        scales = F.embedding(indices, markov_head.scale.unsqueeze(-1)).float()
        return vals * scales
    raise TypeError(f"Unsupported markov_head type for row gather: {type(markov_head).__name__}")


def make_markov_logits_fn(
    markov_embed: torch.Tensor,
    markov_head,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a CUDA-graph-safe ``tokens [N] -> logits [N, V]`` FP32 callable for replicated Markov weights."""
    mk_vocab = int(markov_embed.shape[0])
    head_vocab = _markov_head_vocab_size(markov_head)
    if head_vocab != mk_vocab:
        raise ValueError(
            f"Replicated Markov projection requires matching embed/head vocab sizes, got {mk_vocab} vs {head_vocab}"
        )

    def _project(tokens: torch.Tensor) -> torch.Tensor:
        idx = tokens.to(torch.int64).clamp(0, mk_vocab - 1)
        emb = F.embedding(idx, markov_embed)
        if isinstance(markov_head, torch.Tensor):
            return F.linear(emb.to(markov_head.dtype), markov_head).float()
        if hasattr(markov_head, "values") and hasattr(markov_head, "scale"):
            w = markov_head.values.float() * markov_head.scale[:, None]
            return F.linear(emb.float(), w)
        raise TypeError(f"Unsupported markov_head type: {type(markov_head).__name__}")

    return _project


def build_markov_coupled_shortlists(
    base_logits: torch.Tensor,
    roots: torch.Tensor,
    *,
    top_k: int,
    markov_root_fn: Callable[[torch.Tensor], torch.Tensor],
    markov_mix_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    noise_token_id: int = DSPARK_NOISE_TOKEN_ID,
    parent_mix_k: int = 4,
    temperatures: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CUDA-graph-safe Markov-coupled top-K candidate log-probs and IDs ``([B, D, K], [B, D, K])``.

    DSpark's ``mtp.2`` backbone emits residual logits ``base_logits[d]`` that combine additively with
    ``mtp.2.markov_head(prev_token)``:
    - Depth ``0`` conditions directly on ``roots`` (``base_logits[:, 0] + markov_head(roots)``).
    - Depth ``d >= 1`` forms the probability-weighted mixture over the top ``parent_mix_k`` candidates
      from depth ``d - 1`` so both primary and alternate branches stay inside top-K.
    ``noise_token_id`` is masked out at every depth before softmax/top-K selection.
    """
    if base_logits.ndim != 3:
        raise ValueError(f"base_logits must have shape [B, D, V], got {tuple(base_logits.shape)}")
    batch, depth, vocab = (int(x) for x in base_logits.shape)
    if depth < 1:
        raise ValueError(f"base_logits depth must be >= 1, got {depth}")
    has_noise = 0 <= int(noise_token_id) < vocab
    k_eff = min(int(top_k), vocab - (1 if has_noise else 0))
    if k_eff < 1:
        raise ValueError(f"top_k={top_k} leaves no selectable tokens for vocab={vocab}")
    m_mix = min(max(1, int(parent_mix_k)), k_eff)
    mix_fn = markov_mix_fn if markov_mix_fn is not None else markov_root_fn

    temp_col: torch.Tensor | float | None = None
    if isinstance(temperatures, torch.Tensor):
        tf = temperatures.to(device=base_logits.device, dtype=torch.float32).reshape(batch)
        temp_col = torch.where(tf > 0.0, tf, torch.ones_like(tf)).view(batch, 1)
    elif temperatures is not None:
        t_val = float(temperatures)
        if t_val > 0.0 and t_val != 1.0:
            temp_col = t_val

    # Depth 0: exact conditioning on roots.
    mk0 = markov_root_fn(roots.to(torch.int64).reshape(batch).contiguous()).float()
    z0 = base_logits[:, 0, :].float() + mk0
    if has_noise:
        z0[:, int(noise_token_id)] = -float("inf")
    if temp_col is not None:
        z0 = z0 / temp_col
    lp0 = F.log_softmax(z0, dim=-1)
    vals0, ids0 = torch.topk(lp0, k=k_eff, dim=-1)

    lp_rows = [vals0]
    id_rows = [ids0.to(torch.int64)]
    for d in range(1, depth):
        prev_ids = id_rows[-1][:, :m_mix]
        prev_w = F.softmax(lp_rows[-1][:, :m_mix], dim=-1)
        mk_m = mix_fn(prev_ids.reshape(-1).contiguous()).float().view(batch, m_mix, vocab)
        zm = base_logits[:, d, None, :].float() + mk_m
        if has_noise:
            zm[:, :, int(noise_token_id)] = -float("inf")
        if isinstance(temp_col, torch.Tensor):
            zm = zm / temp_col[:, :, None]
        elif temp_col is not None:
            zm = zm / temp_col
        pm = F.softmax(zm, dim=-1)
        mix_p = (prev_w[:, :, None] * pm).sum(dim=1)
        lp_d = torch.log(mix_p.clamp_min(1e-30))
        vals_d, ids_d = torch.topk(lp_d, k=k_eff, dim=-1)
        lp_rows.append(vals_d)
        id_rows.append(ids_d.to(torch.int64))

    return torch.stack(lp_rows, dim=1).contiguous(), torch.stack(id_rows, dim=1).contiguous()


@dataclass(frozen=True)
class LiteTreeRootState:
    """Precomputed root-token LiteTree projections that depend only on ``roots``."""

    roots: torch.Tensor                  # [B] int64 clamped to embedding vocabulary
    u_root: torch.Tensor                 # [B, 1, R] fp32 layer-normed parent projection
    p_emb_root: torch.Tensor | None      # [B, 1, R_mk] fp32 Markov embedding (None when Markov disabled)


@dataclass(frozen=True)
class LiteTreeHiddenState:
    """Precomputed hidden-state LiteTree projections that depend only on ``normed_hidden``."""

    depth: int
    g_mix: torch.Tensor                  # [B, D, R] fp32: g[:D] + hp @ M^T
    gh_hp: torch.Tensor                  # [B, D, R] fp32: gh[:D] * hp
    mlp_h_term: torch.Tensor             # [B, D, MLP_DIM] fp32: hm @ mlp0_h_w^T + pos_t[:D] + mlp0_bias


def _launch_kernel_direct_or_wrapped(kernel, grid, *args, direct: bool = False, **kwargs):
    if direct:
        kernel[grid](*args, **kwargs)
    else:
        torch.library.wrap_triton(kernel)[grid](*args, **kwargs)


def _litetree_embed_rmsnorm_launch_cfg(h_dim: int) -> tuple[int, int]:
    """Return ``(block_h, num_warps)`` selecting single-pass register-resident RMSNorm for ``h_dim <= 8192``."""
    if h_dim == 5120:
        return 1024, 4
    if h_dim <= 8192:
        block_h = max(16, triton.next_power_of_2(h_dim))
        return block_h, 4 if block_h <= 2048 else 8
    return 1024, 8


def _litetree_run_prepare_root_into(
    roots64: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_proj_w: torch.Tensor,
    prior_w: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_buf: torch.Tensor,
    u_root_out: torch.Tensor,
    *,
    bf16_projections: bool,
    markov_embed: torch.Tensor | None = None,
    p_emb_root_out: torch.Tensor | None = None,
    mk_head_vals: torch.Tensor | None = None,
    mk_head_scale: torch.Tensor | None = None,
    mk_d0_out: torch.Tensor | None = None,
    mk_fp8: bool = False,
    direct: bool = False,
) -> None:
    """Populate ``u_root_out`` (plus optional ``p_emb_root_out`` and ``mk_d0_out``) with zero allocations."""
    batch = int(roots64.shape[0])
    vocab = int(embed_weight.shape[0])
    h_dim = int(embed_weight.shape[1])
    rank = int(wu_proj_w.shape[0])
    block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
    br = max(16, triton.next_power_of_2(rank))
    _launch_kernel_direct_or_wrapped(
        _litetree_embed_rmsnorm_prior_kernel,
        (batch,),
        embed_weight,
        roots64,
        prior_w,
        emb_buf,
        u_root_out,
        embed_weight.stride(0),
        VOCAB=vocab,
        H=h_dim,
        BLOCK_H=block_h,
        IS_EMBED=True,
        OUT_BF16=bf16_projections,
        COMPUTE_PRIOR=False,
        direct=direct,
        num_warps=emb_warps,
    )
    torch.mm(emb_buf, wu_proj_w.T, out=proj_buf)
    _launch_kernel_direct_or_wrapped(
        _litetree_layernorm_rows_kernel,
        (batch,),
        proj_buf,
        u_root_out,
        proj_buf.stride(0),
        rank,
        R=rank,
        BR=br,
        direct=direct,
        num_warps=4 if br >= 256 else 1,
    )
    if markov_embed is not None and p_emb_root_out is not None:
        mk_vocab = int(markov_embed.shape[0])
        mk_rank = int(markov_embed.shape[1])
        br_mk = max(16, triton.next_power_of_2(mk_rank))
        _launch_kernel_direct_or_wrapped(
            _litetree_gather_rows_f32_kernel,
            (batch,),
            markov_embed,
            roots64,
            p_emb_root_out,
            markov_embed.stride(0),
            VOCAB=mk_vocab,
            R=mk_rank,
            BR=br_mk,
            direct=direct,
            num_warps=2 if br_mk >= 128 else 1,
        )
    if markov_embed is not None and mk_head_vals is not None and mk_d0_out is not None:
        local_v = int(mk_d0_out.shape[1])
        mk_vocab = int(markov_embed.shape[0])
        mk_rank = int(markov_embed.shape[1])
        tile = 128
        num_chunks = triton.cdiv(local_v, tile)
        mk_chunk = min(64, max(16, triton.next_power_of_2(mk_rank)))
        vals_arg = mk_head_vals.view(torch.float8_e4m3fn) if (mk_fp8 and mk_head_vals.dtype == torch.uint8) else mk_head_vals
        scale_arg = mk_head_scale if (mk_fp8 and mk_head_scale is not None) else mk_d0_out
        _launch_kernel_direct_or_wrapped(
            _vp_markov_precompute_d0_kernel,
            (batch, num_chunks),
            roots64,
            markov_embed,
            vals_arg,
            scale_arg,
            mk_d0_out,
            LOCAL_V=local_v,
            VOCAB=mk_vocab,
            TILE=tile,
            FP8=mk_fp8,
            RANK=mk_rank,
            MARKOV_CHUNK=mk_chunk,
            direct=direct,
            num_warps=4,
        )


@triton.jit
def _litetree_gather_rows_f32_kernel(
    Table,
    Indices,
    Out,
    table_stride,
    VOCAB: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
):
    """Gather rows from a 2D table into contiguous FP32 storage with bounds clamping."""
    row = tl.program_id(0).to(tl.int64)
    idx = tl.minimum(tl.maximum(tl.load(Indices + row).to(tl.int64), 0), VOCAB - 1)
    r = tl.arange(0, BR)
    rm = r < R
    v = tl.load(Table + idx * table_stride + r, mask=rm, other=0.0).to(tl.float32)
    tl.store(Out + row * R + r, v, mask=rm)


def _litetree_run_prepare_hidden_into(
    hidden: torch.Tensor,
    wh_proj_w: torch.Tensor,
    m_wm_w: torch.Tensor,
    g_w: torch.Tensor,
    gh_w: torch.Tensor,
    mlp0_h_w_t: torch.Tensor,
    mlp0_pos_t: torch.Tensor,
    mlp0_bias: torch.Tensor,
    h_norm_buf: torch.Tensor,
    hp_raw_buf: torch.Tensor,
    hp_buf: torch.Tensor,
    m_wm_buf: torch.Tensor,
    g_mix_out: torch.Tensor,
    gh_hp_out: torch.Tensor,
    mlp_h_term_out: torch.Tensor,
    *,
    bf16_projections: bool,
    direct: bool = False,
) -> None:
    """Populate ``g_mix_out``, ``gh_hp_out``, and ``mlp_h_term_out`` with zero allocations."""
    batch, depth, h_dim = (int(x) for x in hidden.shape)
    rows = batch * depth
    rank = int(wh_proj_w.shape[0])
    m_h = int(mlp0_h_w_t.shape[0])
    mlp_dim = int(mlp0_h_w_t.shape[1])
    block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
    br = max(16, triton.next_power_of_2(rank))
    bm = max(16, triton.next_power_of_2(mlp_dim))

    hidden_2d = hidden.reshape(rows, h_dim)
    _launch_kernel_direct_or_wrapped(
        _litetree_embed_rmsnorm_prior_kernel,
        (rows,),
        hidden_2d,
        hidden_2d,
        mlp0_bias,
        h_norm_buf,
        mlp_h_term_out,
        hidden_2d.stride(0),
        VOCAB=1,
        H=h_dim,
        BLOCK_H=block_h,
        IS_EMBED=False,
        OUT_BF16=bf16_projections,
        COMPUTE_PRIOR=False,
        direct=direct,
        num_warps=emb_warps,
    )
    torch.mm(h_norm_buf, wh_proj_w.T, out=hp_raw_buf)
    _launch_kernel_direct_or_wrapped(
        _litetree_layernorm_rows_kernel,
        (rows,),
        hp_raw_buf,
        hp_buf,
        hp_raw_buf.stride(0),
        rank,
        R=rank,
        BR=br,
        direct=direct,
        num_warps=4 if br >= 256 else 1,
    )
    torch.mm(hp_buf, m_wm_w.T, out=m_wm_buf)
    _launch_kernel_direct_or_wrapped(
        _litetree_hidden_finalize_kernel,
        (rows,),
        hp_buf,
        m_wm_buf,
        g_w,
        gh_w,
        mlp0_h_w_t,
        mlp0_pos_t,
        mlp0_bias,
        g_mix_out,
        gh_hp_out,
        mlp_h_term_out,
        DEPTH=depth,
        R=rank,
        BR=br,
        M_H=m_h,
        MLP_DIM=mlp_dim,
        BM=bm,
        direct=direct,
        num_warps=4 if max(br, bm) >= 256 else 2,
    )


def _litetree_run_depth_wave_into(
    body_depth: int,
    epilogue_depth: int,
    total_depth: int,
    roots64: torch.Tensor,
    u_root: torch.Tensor,
    g_mix: torch.Tensor,
    gh_hp: torch.Tensor,
    mlp_h_term: torch.Tensor,
    lp: torch.Tensor,
    ids: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_wv_proj: torch.Tensor,
    wv_proj: torch.Tensor,
    prior_w: torch.Tensor,
    mlp0_lp_w_t: torch.Tensor,
    mlp0_prev_lp_w_t: torch.Tensor,
    mlp0_none_t: torch.Tensor,
    mlp0_slot_t: torch.Tensor,
    mlp0_parent_lp_t: torch.Tensor,
    mlp0_rank_t: torch.Tensor,
    mlp2_w: torch.Tensor,
    mlp2_bias: torch.Tensor,
    slot_table: torch.Tensor,
    prev_bias: torch.Tensor,
    next_bias: torch.Tensor,
    log_a: torch.Tensor,
    none_bias: torch.Tensor,
    repeat_bias: torch.Tensor,
    mk_embed: torch.Tensor,
    mk_head_vals: torch.Tensor,
    mk_head_scale: torch.Tensor,
    mk_gate_logits: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    temperatures: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_uv_buf: torch.Tensor,
    proj_v_buf: torch.Tensor,
    u_buf: torch.Tensor,
    tok_prior_buf: torch.Tensor,
    bilinear_buf: torch.Tensor,
    markov_bias_buf: torch.Tensor,
    none0_buf: torch.Tensor,
    mlp_out_buf: torch.Tensor,
    out_scores: torch.Tensor,
    out_none: torch.Tensor,
    out_hedged: torch.Tensor,
    *,
    bf16_projections: bool,
    has_markov: bool,
    mk_fp8: bool,
    has_mk_gate_logits: bool,
    default_mk_gate: float,
    scale_r: float,
    fuse_hedge: bool,
    hedge_w: float,
    hedge_top_p: float,
    has_temperatures: bool,
    fixed_temp: float,
    direct: bool = False,
) -> None:
    """Compute depth ``body_depth`` LiteTree tensors and depth ``epilogue_depth`` log-softmax in 3 launches."""
    batch = int(ids.shape[0])
    k = int(ids.shape[2])
    slots = k + 1
    out_dim = k + 2
    vocab = int(embed_weight.shape[0])
    h_dim = int(embed_weight.shape[1])
    rank = int(wv_proj.shape[0])
    mlp_dim = int(mlp0_lp_w_t.shape[1])
    block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
    bk = max(16, triton.next_power_of_2(k))
    bs = max(16, triton.next_power_of_2(slots))
    bo = max(16, triton.next_power_of_2(out_dim))
    br = max(16, triton.next_power_of_2(rank))
    bm = max(16, triton.next_power_of_2(mlp_dim))
    ot = 8 if out_dim >= 8 else max(1, triton.next_power_of_2(out_dim))
    split_r, chunk_r, split_m, chunk_m = _litetree_wave_splits(rank, mlp_dim, slots)
    block_r = min(64, max(16, triton.next_power_of_2(chunk_r)))
    tile_m = min(64, max(16, triton.next_power_of_2(chunk_m)))
    need_u = body_depth < (total_depth - 1)

    _launch_kernel_direct_or_wrapped(
        _litetree_embed_rmsnorm_prior_depth_kernel,
        (batch * k,),
        embed_weight,
        ids,
        prior_w,
        emb_buf,
        tok_prior_buf,
        embed_weight.stride(0),
        body_depth,
        TOTAL_DEPTH=total_depth,
        K=k,
        VOCAB=vocab,
        H=h_dim,
        BLOCK_H=block_h,
        OUT_BF16=bf16_projections,
        direct=direct,
        num_warps=emb_warps,
    )

    if need_u:
        torch.mm(emb_buf, wu_wv_proj.T, out=proj_uv_buf)
        v_src = proj_uv_buf[:, rank:]
        v_k_stride = int(proj_uv_buf.stride(0))
        v_batch_stride = k * v_k_stride
    else:
        torch.mm(emb_buf, wv_proj.T, out=proj_v_buf)
        v_src = proj_v_buf
        v_k_stride = rank
        v_batch_stride = k * rank

    if has_markov:
        mk_vocab = int(mk_embed.shape[0])
        mk_rank = int(mk_embed.shape[1])
        mk_block_r = min(64, max(16, triton.next_power_of_2(mk_rank)))
        vals_arg = mk_head_vals.view(torch.float8_e4m3fn) if (mk_fp8 and mk_head_vals.dtype == torch.uint8) else mk_head_vals
    else:
        mk_vocab = 1
        mk_rank = 16
        mk_block_r = 16
        vals_arg = mk_head_vals

    _launch_kernel_direct_or_wrapped(
        _litetree_post_proj_wave_kernel,
        (batch * slots, 5),
        roots64,
        u_root,
        u_buf,
        g_mix,
        gh_hp,
        proj_uv_buf,
        v_src,
        lp,
        ids,
        mlp_h_term,
        mlp0_lp_w_t,
        mlp0_prev_lp_w_t,
        mlp0_none_t,
        mlp0_slot_t,
        mlp0_parent_lp_t,
        mlp0_rank_t,
        mlp2_w,
        mlp2_bias,
        mk_embed,
        vals_arg,
        mk_head_scale,
        mk_gate_logits,
        slot_table,
        tok_prior_buf,
        prev_bias,
        next_bias,
        log_a,
        none_bias,
        repeat_bias,
        seeds,
        root_positions,
        temperatures,
        bilinear_buf,
        markov_bias_buf,
        mlp_out_buf,
        none0_buf,
        out_scores,
        out_none,
        out_hedged,
        u_buf.stride(0),
        u_buf.stride(1),
        proj_uv_buf.stride(0),
        v_batch_stride,
        v_k_stride,
        body_depth,
        epilogue_depth,
        TOTAL_DEPTH=total_depth,
        SLOTS=slots,
        K=k,
        BK=bk,
        R=rank,
        BR=br,
        BLOCK_R=block_r,
        SCALE_R=scale_r,
        MLP_DIM=mlp_dim,
        BM=bm,
        OUT_DIM=out_dim,
        OT=ot,
        MK_VOCAB=mk_vocab,
        MK_RANK=mk_rank,
        MK_BLOCK_R=mk_block_r,
        HAS_MARKOV=has_markov,
        FP8=mk_fp8,
        HAS_GATE_LOGITS=has_mk_gate_logits,
        DEFAULT_GATE=default_mk_gate,
        NEED_U=need_u,
        FUSE_HEDGE=fuse_hedge,
        HEDGE_W=float(hedge_w),
        HEDGE_TOP_P=float(hedge_top_p),
        HAS_TEMPERATURES=has_temperatures,
        FIXED_TEMP=float(fixed_temp),
        BS=bs,
        BO=bo,
        SPLIT_R=split_r,
        CHUNK_R=chunk_r,
        SPLIT_M=split_m,
        CHUNK_M=chunk_m,
        TILE_M=tile_m,
        direct=direct,
        num_warps=4,
    )


def _litetree_run_depth_epilogue_into(
    depth_idx: int,
    total_depth: int,
    roots64: torch.Tensor,
    lp: torch.Tensor,
    none0_buf: torch.Tensor,
    mlp_out_buf: torch.Tensor,
    slot_table: torch.Tensor,
    tok_prior_buf: torch.Tensor,
    prev_bias: torch.Tensor,
    next_bias: torch.Tensor,
    ids: torch.Tensor,
    bilinear_buf: torch.Tensor,
    markov_bias_buf: torch.Tensor,
    log_a: torch.Tensor,
    none_bias: torch.Tensor,
    repeat_bias: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    temperatures: torch.Tensor,
    out_scores: torch.Tensor,
    out_none: torch.Tensor,
    out_hedged: torch.Tensor,
    *,
    has_markov: bool,
    fuse_hedge: bool,
    hedge_w: float,
    hedge_top_p: float,
    has_temperatures: bool,
    fixed_temp: float,
    split_r: int = 1,
    split_m: int = 1,
    direct: bool = False,
) -> None:
    """Finish LiteTree log-softmax (and optional fused Gumbel Hedge) for depth ``depth_idx``."""
    batch = int(ids.shape[0])
    k = int(ids.shape[2])
    slots = k + 1
    bk = max(16, triton.next_power_of_2(k))
    _launch_kernel_direct_or_wrapped(
        _litetree_epilogue_logsoftmax_kernel,
        (batch * slots,),
        roots64,
        lp,
        none0_buf,
        mlp_out_buf,
        slot_table,
        tok_prior_buf,
        prev_bias,
        next_bias,
        ids,
        bilinear_buf,
        markov_bias_buf,
        log_a,
        none_bias,
        repeat_bias,
        seeds,
        root_positions,
        temperatures,
        out_scores,
        out_none,
        out_hedged,
        depth_idx,
        TOTAL_DEPTH=total_depth,
        SLOTS=slots,
        K=k,
        BK=bk,
        HAS_MARKOV=has_markov,
        SINGLE_DEPTH=True,
        FUSE_HEDGE=fuse_hedge,
        HEDGE_W=float(hedge_w),
        HEDGE_TOP_P=float(hedge_top_p),
        HAS_TEMPERATURES=has_temperatures,
        FIXED_TEMP=float(fixed_temp),
        SPLIT_R=split_r,
        SPLIT_M=split_m,
        direct=direct,
        num_warps=1,
    )


@triton.jit
def _litetree_embed_rmsnorm_prior_depth_kernel(
    Embed,
    Ids,
    PriorW,
    OutEmb,
    OutPrior,
    embed_stride,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    K: tl.constexpr,
    VOCAB: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    """Single-pass embedding gather, FP32 RMSNorm, and token prior dot for one depth's [B, K] candidates."""
    row = tl.program_id(0).to(tl.int64)
    b = row // K
    c = row % K
    d = (b * 0 + depth_idx).to(tl.int64)
    bj = b * TOTAL_DEPTH + d
    tok = tl.minimum(tl.maximum(tl.load(Ids + bj * K + c).to(tl.int64), 0), VOCAB - 1)
    src_ptr = Embed + tok * embed_stride
    out_ptr = OutEmb + row * H

    if H == 5120:
        h = tl.arange(0, 1024)
        x0 = tl.load(src_ptr + h).to(tl.float32)
        x1 = tl.load(src_ptr + 1024 + h).to(tl.float32)
        x2 = tl.load(src_ptr + 2048 + h).to(tl.float32)
        x3 = tl.load(src_ptr + 3072 + h).to(tl.float32)
        x4 = tl.load(src_ptr + 4096 + h).to(tl.float32)

        w0 = tl.load(PriorW + h).to(tl.float32)
        w1 = tl.load(PriorW + 1024 + h).to(tl.float32)
        w2 = tl.load(PriorW + 2048 + h).to(tl.float32)
        w3 = tl.load(PriorW + 3072 + h).to(tl.float32)
        w4 = tl.load(PriorW + 4096 + h).to(tl.float32)

        sum_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4, axis=0)
        raw_prior = tl.sum(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + x4 * w4, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)

        if OUT_BF16:
            tl.store(out_ptr + h, (x0 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 1024 + h, (x1 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 2048 + h, (x2 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 3072 + h, (x3 * inv_rms).to(tl.bfloat16))
            tl.store(out_ptr + 4096 + h, (x4 * inv_rms).to(tl.bfloat16))
        else:
            tl.store(out_ptr + h, x0 * inv_rms)
            tl.store(out_ptr + 1024 + h, x1 * inv_rms)
            tl.store(out_ptr + 2048 + h, x2 * inv_rms)
            tl.store(out_ptr + 3072 + h, x3 * inv_rms)
            tl.store(out_ptr + 4096 + h, x4 * inv_rms)
        tl.store(OutPrior + bj * K + c, raw_prior * inv_rms)
    elif BLOCK_H >= H:
        h = tl.arange(0, BLOCK_H)
        hm = h < H
        x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
        wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=0)
        raw_prior = tl.sum(x * wp, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + 1e-5)
        xn = x * inv_rms
        if OUT_BF16:
            tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
        else:
            tl.store(out_ptr + h, xn, mask=hm)
        tl.store(OutPrior + bj * K + c, raw_prior * inv_rms)
    else:
        sq_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            sq_vec += x * x
        inv_rms = tl.rsqrt(tl.sum(sq_vec, axis=0) * (1.0 / H) + 1e-5)

        prior_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            x = tl.load(src_ptr + h, mask=hm, other=0.0).to(tl.float32)
            xn = x * inv_rms
            if OUT_BF16:
                tl.store(out_ptr + h, xn.to(tl.bfloat16), mask=hm)
            else:
                tl.store(out_ptr + h, xn, mask=hm)
            wp = tl.load(PriorW + h, mask=hm, other=0.0).to(tl.float32)
            prior_vec += xn * wp
        tl.store(OutPrior + bj * K + c, tl.sum(prior_vec, axis=0))


@triton.jit
def _litetree_layernorm_depth_rows_kernel(
    ProjUV,
    OutU,
    stride_x,
    depth_idx,
    TOTAL_DEPTH: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
):
    """Write layer-normalized parent projection rows for a single depth into ``OutU [B, D, K, R]``."""
    row = tl.program_id(0).to(tl.int64)
    b = row // K
    c = row % K
    d = (b * 0 + depth_idx).to(tl.int64)
    r = tl.arange(0, BR)
    rm = r < R
    x = tl.load(ProjUV + row * stride_x + r, mask=rm, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) * (1.0 / R)
    diff = tl.where(rm, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) * (1.0 / R)
    y = diff * tl.rsqrt(var + 1e-5)
    tl.store(OutU + ((b * TOTAL_DEPTH + d) * K + c) * R + r, y, mask=rm)


@torch.library.custom_op(
    "flare::litetree_fork_root",
    mutates_args=("emb_buf", "proj_buf", "u_root", "p_emb_root", "mk_d0_out"),
)
def _litetree_fork_root(
    roots64: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_proj_w: torch.Tensor,
    prior_w: torch.Tensor,
    mk_embed: torch.Tensor,
    mk_head_vals: torch.Tensor,
    mk_head_scale: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_buf: torch.Tensor,
    u_root: torch.Tensor,
    p_emb_root: torch.Tensor,
    mk_d0_out: torch.Tensor,
    bf16_projections: bool,
    has_markov_emb: bool,
    compute_mk_d0: bool,
    mk_fp8: bool,
    stream_handle: int,
) -> None:
    main = torch.cuda.current_stream(roots64.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=roots64.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _litetree_run_prepare_root_into(
            roots64,
            embed_weight,
            wu_proj_w,
            prior_w,
            emb_buf,
            proj_buf,
            u_root,
            bf16_projections=bf16_projections,
            markov_embed=mk_embed if (has_markov_emb or compute_mk_d0) else None,
            p_emb_root_out=p_emb_root if has_markov_emb else None,
            mk_head_vals=mk_head_vals if compute_mk_d0 else None,
            mk_head_scale=mk_head_scale if (compute_mk_d0 and mk_fp8) else None,
            mk_d0_out=mk_d0_out if compute_mk_d0 else None,
            mk_fp8=mk_fp8,
            direct=True,
        )


@_litetree_fork_root.register_fake
def _fake_litetree_fork_root(
    roots64, embed_weight, wu_proj_w, prior_w, mk_embed, mk_head_vals, mk_head_scale,
    emb_buf, proj_buf, u_root, p_emb_root, mk_d0_out,
    bf16_projections, has_markov_emb, compute_mk_d0, mk_fp8, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::litetree_fork_hidden",
    mutates_args=("h_norm_buf", "hp_raw_buf", "hp_buf", "m_wm_buf", "g_mix", "gh_hp", "mlp_h_term"),
)
def _litetree_fork_hidden(
    hidden: torch.Tensor,
    wh_proj_w: torch.Tensor,
    m_wm_w: torch.Tensor,
    g_w: torch.Tensor,
    gh_w: torch.Tensor,
    mlp0_h_w_t: torch.Tensor,
    mlp0_pos_t: torch.Tensor,
    mlp0_bias: torch.Tensor,
    h_norm_buf: torch.Tensor,
    hp_raw_buf: torch.Tensor,
    hp_buf: torch.Tensor,
    m_wm_buf: torch.Tensor,
    g_mix: torch.Tensor,
    gh_hp: torch.Tensor,
    mlp_h_term: torch.Tensor,
    bf16_projections: bool,
    stream_handle: int,
) -> None:
    main = torch.cuda.current_stream(hidden.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=hidden.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _litetree_run_prepare_hidden_into(
            hidden,
            wh_proj_w,
            m_wm_w,
            g_w,
            gh_w,
            mlp0_h_w_t,
            mlp0_pos_t,
            mlp0_bias,
            h_norm_buf,
            hp_raw_buf,
            hp_buf,
            m_wm_buf,
            g_mix,
            gh_hp,
            mlp_h_term,
            bf16_projections=bf16_projections,
            direct=True,
        )


@_litetree_fork_hidden.register_fake
def _fake_litetree_fork_hidden(
    hidden, wh_proj_w, m_wm_w, g_w, gh_w, mlp0_h_w_t, mlp0_pos_t, mlp0_bias,
    h_norm_buf, hp_raw_buf, hp_buf, m_wm_buf, g_mix, gh_hp, mlp_h_term,
    bf16_projections, stream_handle,
):
    pass


@torch.library.custom_op(
    "flare::litetree_pipelined_depth_step",
    mutates_args=(
        "emb_buf",
        "proj_uv_buf",
        "proj_v_buf",
        "u_buf",
        "tok_prior_buf",
        "bilinear_buf",
        "markov_bias_buf",
        "none0_buf",
        "mlp_out_buf",
        "out_scores",
        "out_none",
        "out_hedged",
    ),
)
def _litetree_pipelined_depth_step(
    body_depth: int,
    epilogue_depth: int,
    final_epilogue: bool,
    total_depth: int,
    roots64: torch.Tensor,
    u_root: torch.Tensor,
    g_mix: torch.Tensor,
    gh_hp: torch.Tensor,
    mlp_h_term: torch.Tensor,
    lp: torch.Tensor,
    ids: torch.Tensor,
    embed_weight: torch.Tensor,
    wu_wv_proj: torch.Tensor,
    wv_proj: torch.Tensor,
    prior_w: torch.Tensor,
    mlp0_lp_w_t: torch.Tensor,
    mlp0_prev_lp_w_t: torch.Tensor,
    mlp0_none_t: torch.Tensor,
    mlp0_slot_t: torch.Tensor,
    mlp0_parent_lp_t: torch.Tensor,
    mlp0_rank_t: torch.Tensor,
    mlp2_w: torch.Tensor,
    mlp2_bias: torch.Tensor,
    slot_table: torch.Tensor,
    prev_bias: torch.Tensor,
    next_bias: torch.Tensor,
    log_a: torch.Tensor,
    none_bias: torch.Tensor,
    repeat_bias: torch.Tensor,
    mk_embed: torch.Tensor,
    mk_head_vals: torch.Tensor,
    mk_head_scale: torch.Tensor,
    mk_gate_logits: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    temperatures: torch.Tensor,
    emb_buf: torch.Tensor,
    proj_uv_buf: torch.Tensor,
    proj_v_buf: torch.Tensor,
    u_buf: torch.Tensor,
    tok_prior_buf: torch.Tensor,
    bilinear_buf: torch.Tensor,
    markov_bias_buf: torch.Tensor,
    none0_buf: torch.Tensor,
    mlp_out_buf: torch.Tensor,
    out_scores: torch.Tensor,
    out_none: torch.Tensor,
    out_hedged: torch.Tensor,
    bf16_projections: bool,
    has_markov: bool,
    mk_fp8: bool,
    has_mk_gate_logits: bool,
    default_mk_gate: float,
    scale_r: float,
    fuse_hedge: bool,
    hedge_w: float,
    hedge_top_p: float,
    has_temperatures: bool,
    fixed_temp: float,
    stream_handle: int,
) -> None:
    main = torch.cuda.current_stream(ids.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=ids.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        if body_depth >= 0:
            _litetree_run_depth_wave_into(
                body_depth,
                epilogue_depth,
                total_depth,
                roots64,
                u_root,
                g_mix,
                gh_hp,
                mlp_h_term,
                lp,
                ids,
                embed_weight,
                wu_wv_proj,
                wv_proj,
                prior_w,
                mlp0_lp_w_t,
                mlp0_prev_lp_w_t,
                mlp0_none_t,
                mlp0_slot_t,
                mlp0_parent_lp_t,
                mlp0_rank_t,
                mlp2_w,
                mlp2_bias,
                slot_table,
                prev_bias,
                next_bias,
                log_a,
                none_bias,
                repeat_bias,
                mk_embed,
                mk_head_vals,
                mk_head_scale,
                mk_gate_logits,
                seeds,
                root_positions,
                temperatures,
                emb_buf,
                proj_uv_buf,
                proj_v_buf,
                u_buf,
                tok_prior_buf,
                bilinear_buf,
                markov_bias_buf,
                none0_buf,
                mlp_out_buf,
                out_scores,
                out_none,
                out_hedged,
                bf16_projections=bf16_projections,
                has_markov=has_markov,
                mk_fp8=mk_fp8,
                has_mk_gate_logits=has_mk_gate_logits,
                default_mk_gate=default_mk_gate,
                scale_r=scale_r,
                fuse_hedge=fuse_hedge,
                hedge_w=hedge_w,
                hedge_top_p=hedge_top_p,
                has_temperatures=has_temperatures,
                fixed_temp=fixed_temp,
                direct=True,
            )
        elif epilogue_depth >= 0:
            split_r, _, split_m, _ = _litetree_wave_splits(
                int(wv_proj.shape[0]), int(mlp0_lp_w_t.shape[1]), int(ids.shape[2]) + 1
            )
            _litetree_run_depth_epilogue_into(
                epilogue_depth,
                total_depth,
                roots64,
                lp,
                none0_buf,
                mlp_out_buf,
                slot_table,
                tok_prior_buf,
                prev_bias,
                next_bias,
                ids,
                bilinear_buf,
                markov_bias_buf,
                log_a,
                none_bias,
                repeat_bias,
                seeds,
                root_positions,
                temperatures,
                out_scores,
                out_none,
                out_hedged,
                has_markov=has_markov,
                fuse_hedge=fuse_hedge,
                hedge_w=hedge_w,
                hedge_top_p=hedge_top_p,
                has_temperatures=has_temperatures,
                fixed_temp=fixed_temp,
                split_r=split_r,
                split_m=split_m,
                direct=True,
            )
        if final_epilogue and body_depth >= 0:
            split_r, _, split_m, _ = _litetree_wave_splits(
                int(wv_proj.shape[0]), int(mlp0_lp_w_t.shape[1]), int(ids.shape[2]) + 1
            )
            _litetree_run_depth_epilogue_into(
                body_depth,
                total_depth,
                roots64,
                lp,
                none0_buf,
                mlp_out_buf,
                slot_table,
                tok_prior_buf,
                prev_bias,
                next_bias,
                ids,
                bilinear_buf,
                markov_bias_buf,
                log_a,
                none_bias,
                repeat_bias,
                seeds,
                root_positions,
                temperatures,
                out_scores,
                out_none,
                out_hedged,
                has_markov=has_markov,
                fuse_hedge=fuse_hedge,
                hedge_w=hedge_w,
                hedge_top_p=hedge_top_p,
                has_temperatures=has_temperatures,
                fixed_temp=fixed_temp,
                split_r=split_r,
                split_m=split_m,
                direct=True,
            )


@_litetree_pipelined_depth_step.register_fake
def _fake_litetree_pipelined_depth_step(
    body_depth, epilogue_depth, final_epilogue, total_depth,
    roots64, u_root, g_mix, gh_hp, mlp_h_term, lp, ids,
    embed_weight, wu_wv_proj, wv_proj, prior_w,
    mlp0_lp_w_t, mlp0_prev_lp_w_t, mlp0_none_t, mlp0_slot_t, mlp0_parent_lp_t, mlp0_rank_t,
    mlp2_w, mlp2_bias, slot_table, prev_bias, next_bias, log_a, none_bias, repeat_bias,
    mk_embed, mk_head_vals, mk_head_scale, mk_gate_logits, seeds, root_positions, temperatures,
    emb_buf, proj_uv_buf, proj_v_buf, u_buf, tok_prior_buf, bilinear_buf, markov_bias_buf,
    none0_buf, mlp_out_buf, out_scores, out_none, out_hedged,
    bf16_projections, has_markov, mk_fp8, has_mk_gate_logits, default_mk_gate, scale_r,
    fuse_hedge, hedge_w, hedge_top_p, has_temperatures, fixed_temp, stream_handle,
):
    pass


@torch.library.custom_op("flare::litetree_join_stream", mutates_args=("outputs",))
def _litetree_join_stream(outputs: list[torch.Tensor], dependencies: list[torch.Tensor], stream_handle: int) -> None:
    dev = outputs[0].device
    torch.cuda.current_stream(dev).wait_stream(torch.cuda.ExternalStream(stream_handle, device=dev))


@_litetree_join_stream.register_fake
def _fake_litetree_join_stream(outputs, dependencies, stream_handle):
    pass


class PreparedLiteTreeScorer:
    """CUDA-graph-safe LiteTree transition scorer with optional DSpark Markov fusion."""

    def __init__(
        self,
        weights: LiteTreeWeights,
        embed_weight: torch.Tensor,
        *,
        markov_embed: torch.Tensor | None = None,
        markov_head=None,
        markov_gate_logits: torch.Tensor | None = None,
        default_markov_gate: float = 1.0,
        bf16_projections: bool = False,
    ):
        self.weights = weights
        self.config = weights.config
        self.head = weights.head
        self.embed_weight = embed_weight
        self.top_k = self.config.top_k
        self.depth = self.config.depth
        self.rank = self.config.rank
        self.mask_token_id = self.config.mask_token_id
        self.markov_fusion = weights.markov_fusion
        self._default_markov_gate = float(default_markov_gate)
        if self.markov_fusion is not None:
            self.markov_embed = self.markov_fusion.markov_embed
            self.markov_head = self.markov_fusion.markov_head
            self.markov_gate_logits = self.markov_fusion.gate_logits
        elif markov_embed is not None and markov_head is not None:
            mk_vocab = int(markov_embed.shape[0])
            head_vocab = _markov_head_vocab_size(markov_head)
            if head_vocab != mk_vocab:
                raise ValueError(
                    f"PreparedLiteTreeScorer requires full-vocab markov_head matching markov_embed "
                    f"({mk_vocab} rows), got {head_vocab} rows"
                )
            self.markov_embed = markov_embed
            self.markov_head = markov_head
            self.markov_gate_logits = markov_gate_logits
        else:
            self.markov_embed = self.markov_head = self.markov_gate_logits = None

        # Pre-split mlp.0.weight statically (zero dynamic slicing during Dynamo/graph capture).
        k, d, slots, m_h = self.top_k, self.depth, self.top_k + 1, self.config.hidden_features
        w0 = self.head["mlp.0.weight"]
        splits = (k, k, 1, d, slots, 1, slots, m_h)
        lp_w, prev_lp_w, none_w, pos_w, slot_w, parent_lp_w, rank_w, h_w = w0.split(splits, dim=1)
        self._mlp0_lp_w = persistent_copy(lp_w.contiguous())
        self._mlp0_prev_lp_w = persistent_copy(prev_lp_w.contiguous())
        self._mlp0_lp_w_t = persistent_copy(lp_w.T.contiguous())
        self._mlp0_prev_lp_w_t = persistent_copy(prev_lp_w.T.contiguous())
        self._mlp0_none_t = persistent_copy(none_w.T.contiguous())
        self._mlp0_pos_t = persistent_copy(pos_w.T.contiguous())
        self._mlp0_slot_t = persistent_copy(slot_w.T.contiguous())
        self._mlp0_parent_lp_t = persistent_copy(parent_lp_w.T.contiguous())
        self._mlp0_rank_t = persistent_copy(rank_w.T.contiguous())
        self._mlp0_h_w = persistent_copy(h_w.contiguous())
        self._mlp0_h_w_t = persistent_copy(h_w.T.contiguous())
        self._mlp2_w = persistent_copy(self.head["mlp.2.weight"].contiguous())
        self._mlp2_w_t = persistent_copy(self.head["mlp.2.weight"].T.contiguous())
        self._m_wm = persistent_copy(torch.cat((self.head["M.weight"], self.head["Wm.weight"]), dim=0).contiguous())
        self._prior_w = persistent_copy(self.head["w.weight"].reshape(-1).contiguous())
        next_b, prev_b = self.head["q.weight"][0].split(slots)
        self._next_bias = persistent_copy(next_b.contiguous())
        self._prev_bias = persistent_copy(prev_b.contiguous())
        self._wu_wv = persistent_copy(
            torch.cat((self.head["Wu.weight"], self.head["Wv.weight"]), dim=0).contiguous()
        )
        self._bf16_projections = bool(bf16_projections)
        self._wu_wv_bf16 = (
            persistent_copy(self._wu_wv.to(torch.bfloat16).contiguous()) if self._bf16_projections else None
        )
        self._wu_bf16 = (
            persistent_copy(self.head["Wu.weight"].to(torch.bfloat16).contiguous()) if self._bf16_projections else None
        )
        self._wv_bf16 = (
            persistent_copy(self.head["Wv.weight"].to(torch.bfloat16).contiguous()) if self._bf16_projections else None
        )
        self._wh_bf16 = (
            persistent_copy(self.head["Wh.weight"].to(torch.bfloat16).contiguous()) if self._bf16_projections else None
        )
        self._scale_r = 1.0 / math.sqrt(float(self.rank))
        self._has_markov = bool(self.markov_embed is not None and self.markov_head is not None)
        self._mk_fp8 = bool(
            self._has_markov
            and hasattr(self.markov_head, "values")
            and hasattr(self.markov_head, "scale")
        )
        self._mk_head_vals_u8 = (
            self.markov_head.values.view(torch.uint8)
            if self._mk_fp8
            else (self.markov_head if self._has_markov else None)
        )
        self._mk_head_scale = self.markov_head.scale if self._mk_fp8 else None
        for t in (
            self._mlp0_lp_w,
            self._mlp0_prev_lp_w,
            self._mlp0_lp_w_t,
            self._mlp0_prev_lp_w_t,
            self._mlp0_none_t,
            self._mlp0_pos_t,
            self._mlp0_slot_t,
            self._mlp0_parent_lp_t,
            self._mlp0_rank_t,
            self._mlp0_h_w,
            self._mlp0_h_w_t,
            self._mlp2_w,
            self._mlp2_w_t,
            self._m_wm,
            self._prior_w,
            self._next_bias,
            self._prev_bias,
            self._wu_wv,
            *(
                (self._wu_wv_bf16, self._wu_bf16, self._wv_bf16, self._wh_bf16)
                if self._bf16_projections
                else ()
            ),
        ):
            record_numeric_tensor(t)

    def prepare_root(self, roots: torch.Tensor) -> LiteTreeRootState:
        """Precompute root-only projections ``(u_root, p_emb_root)`` before draft shortlists arrive."""
        batch = int(roots.numel())
        vocab = int(self.embed_weight.shape[0])
        roots64 = roots.to(torch.int64).reshape(batch).clamp(0, vocab - 1).contiguous()
        device = roots64.device
        r = self.rank
        if roots64.is_cuda:
            proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
            wu_proj = self._wu_bf16 if self._bf16_projections else self.head["Wu.weight"]
            emb_buf = torch.empty((batch, int(self.embed_weight.shape[1])), dtype=proj_dtype, device=device)
            proj_buf = torch.empty((batch, r), dtype=proj_dtype, device=device)
            u_root = torch.empty((batch, 1, r), dtype=torch.float32, device=device)
            p_emb_root = (
                torch.empty((batch, 1, int(self.markov_embed.shape[1])), dtype=torch.float32, device=device)
                if (self._has_markov and self.markov_embed is not None)
                else None
            )
            _litetree_run_prepare_root_into(
                roots64,
                self.embed_weight,
                wu_proj,
                self._prior_w,
                emb_buf,
                proj_buf,
                u_root.view(batch, r),
                bf16_projections=self._bf16_projections,
                markov_embed=self.markov_embed if p_emb_root is not None else None,
                p_emb_root_out=p_emb_root.view(batch, -1) if p_emb_root is not None else None,
                direct=False,
            )
            return LiteTreeRootState(roots=roots64, u_root=u_root, p_emb_root=p_emb_root)

        root_emb = _rms_norm_fp32(F.embedding(roots64, self.embed_weight))
        if self._bf16_projections:
            u_raw = F.linear(root_emb.to(torch.bfloat16), self._wu_bf16).float()
        else:
            u_raw = F.linear(root_emb, self.head["Wu.weight"])
        u_root = F.layer_norm(u_raw, (r,)).unsqueeze(1)
        p_emb_root = None
        if self._has_markov and self.markov_embed is not None:
            mk_vocab = int(self.markov_embed.shape[0])
            p_emb_root = F.embedding(roots64.clamp(0, mk_vocab - 1), self.markov_embed).float().unsqueeze(1)
        return LiteTreeRootState(roots=roots64, u_root=u_root, p_emb_root=p_emb_root)

    def start_prepare_root(
        self,
        roots: torch.Tensor,
        *,
        auxiliary_stream_handle: int,
        vp_shortlist: "PreparedVPMarkovShortlists | None" = None,
        anchors: tuple[torch.Tensor, ...] = (),
    ) -> tuple[LiteTreeRootState, torch.Tensor | None, list[torch.Tensor]]:
        """Fork ``prepare_root`` (plus optional ``vp_shortlist`` depth-0 Markov logits) onto an auxiliary stream."""
        batch = int(roots.numel())
        vocab = int(self.embed_weight.shape[0])
        roots64 = roots.to(torch.int64).reshape(batch).clamp(0, vocab - 1).contiguous()
        device = roots64.device
        r = self.rank
        proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
        wu_proj = self._wu_bf16 if self._bf16_projections else self.head["Wu.weight"]
        emb_buf = torch.empty((batch, int(self.embed_weight.shape[1])), dtype=proj_dtype, device=device)
        proj_buf = torch.empty((batch, r), dtype=proj_dtype, device=device)
        u_root = torch.empty((batch, 1, r), dtype=torch.float32, device=device)

        has_mk_emb = bool(self._has_markov and self.markov_embed is not None)
        compute_mk_d0 = bool(vp_shortlist is not None and vp_shortlist.has_markov)
        p_emb_root = (
            torch.empty((batch, 1, int(self.markov_embed.shape[1])), dtype=torch.float32, device=device)
            if has_mk_emb
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        mk_d0_out = (
            torch.empty((batch, vp_shortlist.local_vocab), dtype=torch.float32, device=device)
            if compute_mk_d0
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        mk_embed_arg = (
            vp_shortlist.markov_embed
            if compute_mk_d0
            else (self.markov_embed if has_mk_emb else self._prior_w)
        )
        mk_head_vals_arg = (
            (
                vp_shortlist.markov_values.view(torch.uint8)
                if vp_shortlist.fp8
                else vp_shortlist.markov_values
            )
            if compute_mk_d0
            else self._prior_w
        )
        mk_head_scale_arg = (
            vp_shortlist.markov_scale
            if (compute_mk_d0 and vp_shortlist.fp8 and vp_shortlist.markov_scale is not None)
            else self._prior_w
        )
        mk_fp8_d0 = bool(compute_mk_d0 and vp_shortlist.fp8)

        _litetree_fork_root(
            roots64,
            self.embed_weight,
            wu_proj,
            self._prior_w,
            mk_embed_arg,
            mk_head_vals_arg,
            mk_head_scale_arg,
            emb_buf,
            proj_buf,
            u_root.view(batch, r),
            p_emb_root.view(batch, -1) if has_mk_emb else p_emb_root,
            mk_d0_out,
            self._bf16_projections,
            has_mk_emb,
            compute_mk_d0,
            mk_fp8_d0,
            auxiliary_stream_handle,
        )
        pending = [emb_buf, proj_buf, u_root, p_emb_root, mk_d0_out]
        order_barrier(roots64, pending)
        for anchor in anchors:
            order_barrier(anchor, pending)
        root_state = LiteTreeRootState(
            roots=roots64,
            u_root=u_root,
            p_emb_root=p_emb_root if has_mk_emb else None,
        )
        return root_state, (mk_d0_out if compute_mk_d0 else None), pending

    def prepare_hidden(self, hidden: torch.Tensor) -> LiteTreeHiddenState:
        """Precompute hidden-dependent LiteTree terms ``(g_mix, gh_hp, mlp_h_term)``."""
        batch, depth, h_dim = (int(x) for x in hidden.shape)
        if depth > self.depth:
            raise ValueError(f"Expected hidden depth <= {self.depth}, got {depth}")
        device = hidden.device
        r = self.rank
        m_h = self.config.hidden_features
        mlp_dim = self.config.mlp_dim
        if hidden.is_cuda:
            rows = batch * depth
            proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
            wh_proj = self._wh_bf16 if self._bf16_projections else self.head["Wh.weight"]
            h_norm_buf = torch.empty((rows, h_dim), dtype=proj_dtype, device=device)
            hp_raw_buf = torch.empty((rows, r), dtype=proj_dtype, device=device)
            hp_buf = torch.empty((rows, r), dtype=torch.float32, device=device)
            m_wm_buf = torch.empty((rows, r + m_h), dtype=torch.float32, device=device)
            g_mix = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
            gh_hp = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
            mlp_h_term = torch.empty((batch, depth, mlp_dim), dtype=torch.float32, device=device)
            _litetree_run_prepare_hidden_into(
                hidden.contiguous(),
                wh_proj,
                self._m_wm,
                self.head["g"],
                self.head["gh"],
                self._mlp0_h_w_t,
                self._mlp0_pos_t,
                self.head["mlp.0.bias"],
                h_norm_buf,
                hp_raw_buf,
                hp_buf,
                m_wm_buf,
                g_mix,
                gh_hp,
                mlp_h_term,
                bf16_projections=self._bf16_projections,
                direct=False,
            )
            return LiteTreeHiddenState(depth=depth, g_mix=g_mix, gh_hp=gh_hp, mlp_h_term=mlp_h_term)

        w = self.head
        h_norm = _rms_norm_fp32(hidden)
        if self._bf16_projections:
            hp = F.layer_norm(F.linear(h_norm.to(torch.bfloat16), self._wh_bf16).float(), (r,))
        else:
            hp = F.layer_norm(F.linear(h_norm, w["Wh.weight"]), (r,))
        hm = F.linear(hp, w["Wm.weight"])
        g_mix = w["g"][:depth][None, :, :] + F.linear(hp, w["M.weight"])
        gh_hp = w["gh"][:depth][None, :, :] * hp
        mlp_h_term = (
            F.linear(hm, self._mlp0_h_w)
            + self._mlp0_pos_t[:depth][None, :, :]
            + w["mlp.0.bias"][None, None, :]
        ).contiguous()
        return LiteTreeHiddenState(depth=depth, g_mix=g_mix.contiguous(), gh_hp=gh_hp.contiguous(), mlp_h_term=mlp_h_term)

    def start_prepare_hidden(
        self,
        hidden: torch.Tensor,
        *,
        auxiliary_stream_handle: int,
        anchors: tuple[torch.Tensor, ...] = (),
    ) -> tuple[LiteTreeHiddenState, list[torch.Tensor]]:
        """Fork ``prepare_hidden`` onto an auxiliary stream to overlap behind ``draft_head``."""
        batch, depth, h_dim = (int(x) for x in hidden.shape)
        if depth > self.depth:
            raise ValueError(f"Expected hidden depth <= {self.depth}, got {depth}")
        device = hidden.device
        rows = batch * depth
        r = self.rank
        m_h = self.config.hidden_features
        mlp_dim = self.config.mlp_dim
        proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
        wh_proj = self._wh_bf16 if self._bf16_projections else self.head["Wh.weight"]
        hidden_c = hidden.contiguous()
        h_norm_buf = torch.empty((rows, h_dim), dtype=proj_dtype, device=device)
        hp_raw_buf = torch.empty((rows, r), dtype=proj_dtype, device=device)
        hp_buf = torch.empty((rows, r), dtype=torch.float32, device=device)
        m_wm_buf = torch.empty((rows, r + m_h), dtype=torch.float32, device=device)
        g_mix = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
        gh_hp = torch.empty((batch, depth, r), dtype=torch.float32, device=device)
        mlp_h_term = torch.empty((batch, depth, mlp_dim), dtype=torch.float32, device=device)
        _litetree_fork_hidden(
            hidden_c,
            wh_proj,
            self._m_wm,
            self.head["g"],
            self.head["gh"],
            self._mlp0_h_w_t,
            self._mlp0_pos_t,
            self.head["mlp.0.bias"],
            h_norm_buf,
            hp_raw_buf,
            hp_buf,
            m_wm_buf,
            g_mix,
            gh_hp,
            mlp_h_term,
            self._bf16_projections,
            auxiliary_stream_handle,
        )
        pending = [h_norm_buf, hp_raw_buf, hp_buf, m_wm_buf, g_mix, gh_hp, mlp_h_term]
        order_barrier(hidden_c, pending)
        for anchor in anchors:
            order_barrier(anchor, pending)
        return LiteTreeHiddenState(depth=depth, g_mix=g_mix, gh_hp=gh_hp, mlp_h_term=mlp_h_term), pending

    @staticmethod
    def join_auxiliary(
        outputs: list[torch.Tensor],
        dependencies: list[torch.Tensor],
        *,
        auxiliary_stream_handle: int,
    ) -> None:
        """Join an auxiliary stream back onto the current CUDA stream via a Heliopause-safe custom op."""
        _litetree_join_stream(outputs, dependencies, auxiliary_stream_handle)

    def prepare_shortlists(
        self,
        draft_logits: torch.Tensor,
        *,
        roots: torch.Tensor | None = None,
        markov_root_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        markov_mix_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        noise_token_id: int | None = None,
        parent_mix_k: int = 4,
        temperatures: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract top-K candidate log-probs and token IDs from draft logits ``[B, D, V]``."""
        if draft_logits.ndim != 3:
            raise ValueError(f"draft_logits must have shape [B, D, V], got {tuple(draft_logits.shape)}")
        mask_id = self.mask_token_id if noise_token_id is None else int(noise_token_id)
        if roots is not None and (markov_root_fn is not None or self._has_markov):
            root_fn = (
                markov_root_fn
                if markov_root_fn is not None
                else make_markov_logits_fn(self.markov_embed, self.markov_head)
            )
            return build_markov_coupled_shortlists(
                draft_logits,
                roots,
                top_k=self.top_k,
                markov_root_fn=root_fn,
                markov_mix_fn=markov_mix_fn,
                noise_token_id=mask_id,
                parent_mix_k=parent_mix_k,
                temperatures=temperatures,
            )
        z = draft_logits.float().clone()
        if 0 <= mask_id < z.shape[-1]:
            z[:, :, mask_id] = -float("inf")
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        vals, ids = torch.topk(z, k=self.top_k, dim=-1)
        return (vals - lse).contiguous(), ids.to(torch.int64).contiguous()

    def _score_cuda_impl(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        log_p: torch.Tensor,
        ids: torch.Tensor,
        *,
        root_state: LiteTreeRootState | None,
        hidden_state: LiteTreeHiddenState | None,
        fuse_hedge: bool,
        seeds: torch.Tensor | None,
        root_positions: torch.Tensor | None,
        hedge_w: float,
        hedge_top_p: float,
        temperatures: torch.Tensor | float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        batch, depth, k = (int(x) for x in ids.shape)
        slots = k + 1
        w = self.head
        device = ids.device
        r = self.rank
        h_dim = int(self.embed_weight.shape[1])
        vocab = int(self.embed_weight.shape[0])
        mlp_dim = int(self.config.mlp_dim)

        lp_c = log_p.float().contiguous()
        ids64 = ids.to(torch.int64).contiguous()
        r_state = self.prepare_root(roots) if root_state is None else root_state
        h_state = self.prepare_hidden(hidden) if hidden_state is None else hidden_state
        roots64 = r_state.roots

        proj_dtype = torch.bfloat16 if self._bf16_projections else torch.float32
        wu_wv_proj = self._wu_wv_bf16 if self._bf16_projections else self._wu_wv
        total_cand = batch * depth * k
        block_h, emb_warps = _litetree_embed_rmsnorm_launch_cfg(h_dim)
        bk = max(16, triton.next_power_of_2(k))
        br = max(16, triton.next_power_of_2(r))
        block_r = min(64, br)
        bm = max(16, triton.next_power_of_2(mlp_dim))

        cand_emb = torch.empty((total_cand, h_dim), dtype=proj_dtype, device=device)
        tok_prior = torch.empty((batch, depth, k), dtype=torch.float32, device=device)
        torch.library.wrap_triton(_litetree_embed_rmsnorm_prior_kernel)[(total_cand,)](
            self.embed_weight,
            ids64.reshape(-1),
            self._prior_w,
            cand_emb,
            tok_prior.reshape(-1),
            self.embed_weight.stride(0),
            VOCAB=vocab,
            H=h_dim,
            BLOCK_H=block_h,
            IS_EMBED=True,
            OUT_BF16=self._bf16_projections,
            COMPUTE_PRIOR=True,
            num_warps=emb_warps,
        )
        proj_uv = torch.empty((total_cand, 2 * r), dtype=proj_dtype, device=device)
        torch.mm(cand_emb, wu_wv_proj.T, out=proj_uv)

        if depth > 1:
            u_prev = torch.empty((batch, depth, k, r), dtype=torch.float32, device=device)
            torch.library.wrap_triton(_litetree_layernorm_rows_kernel)[(total_cand,)](
                proj_uv,
                u_prev.reshape(total_cand, r),
                proj_uv.stride(0),
                r,
                R=r,
                BR=br,
                num_warps=4 if br >= 256 else 1,
            )
        else:
            u_prev = r_state.u_root

        bilinear = torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
        v_src = proj_uv[:, r:]
        torch.library.wrap_triton(_litetree_query_bilinear_kernel)[(batch * depth * slots,)](
            r_state.u_root,
            u_prev,
            h_state.g_mix,
            h_state.gh_hp,
            v_src,
            bilinear,
            u_prev.stride(0) if depth > 1 else 0,
            u_prev.stride(1) if depth > 1 else 0,
            depth * k * proj_uv.stride(0),
            k * proj_uv.stride(0),
            proj_uv.stride(0),
            0,
            TOTAL_DEPTH=depth,
            SLOTS=slots,
            K=k,
            BK=bk,
            R=r,
            BLOCK_R=block_r,
            SCALE_R=self._scale_r,
            SINGLE_DEPTH=False,
            num_warps=4 if block_r >= 64 else 2,
        )

        if self._has_markov and self.markov_embed is not None and self.markov_head is not None:
            markov_bias = torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
            mk_vocab = int(self.markov_embed.shape[0])
            mk_rank = int(self.markov_embed.shape[1])
            mk_block_r = min(64, max(16, triton.next_power_of_2(mk_rank)))
            mk_vals = self.markov_head.values if self._mk_fp8 else self.markov_head
            mk_scale = self.markov_head.scale if self._mk_fp8 else tok_prior
            mk_gate = self.markov_gate_logits if self.markov_gate_logits is not None else tok_prior
            torch.library.wrap_triton(_litetree_markov_bias_kernel)[(batch * depth * slots,)](
                roots64,
                ids64,
                self.markov_embed,
                mk_vals,
                mk_scale,
                mk_gate,
                markov_bias,
                0,
                TOTAL_DEPTH=depth,
                SLOTS=slots,
                K=k,
                BK=bk,
                MK_VOCAB=mk_vocab,
                MK_RANK=mk_rank,
                BLOCK_R=mk_block_r,
                FP8=self._mk_fp8,
                HAS_GATE_LOGITS=self.markov_gate_logits is not None,
                DEFAULT_GATE=self._default_markov_gate,
                SINGLE_DEPTH=False,
                num_warps=4 if mk_block_r >= 64 else 2,
            )
            mk_arg = markov_bias
        else:
            mk_arg = bilinear

        none0 = torch.empty((batch, depth), dtype=torch.float32, device=device)
        out_dim = k + 2
        ot = 8 if out_dim >= 8 else max(1, triton.next_power_of_2(out_dim))
        mlp_out = torch.empty((batch, depth, slots, out_dim), dtype=torch.float32, device=device)
        torch.library.wrap_triton(_litetree_fused_mlp_kernel)[(batch * depth * slots,)](
            roots64,
            lp_c,
            ids64,
            h_state.mlp_h_term,
            self._mlp0_lp_w_t,
            self._mlp0_prev_lp_w_t,
            self._mlp0_none_t,
            self._mlp0_slot_t,
            self._mlp0_parent_lp_t,
            self._mlp0_rank_t,
            self._mlp2_w,
            w["mlp.2.bias"],
            mlp_out,
            none0,
            0,
            TOTAL_DEPTH=depth,
            SLOTS=slots,
            K=k,
            BK=bk,
            MLP_DIM=mlp_dim,
            BM=bm,
            OUT_DIM=out_dim,
            OT=ot,
            SINGLE_DEPTH=False,
            num_warps=8 if bm >= 256 else 4,
        )

        out_scores = torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
        out_none = torch.empty((batch, depth, slots), dtype=torch.float32, device=device)
        out_hedged = (
            torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
            if fuse_hedge
            else out_scores
        )
        has_temps = isinstance(temperatures, torch.Tensor)
        temps_arg = (
            temperatures.to(device=device, dtype=torch.float32).reshape(batch).contiguous()
            if has_temps
            else tok_prior
        )
        fixed_temp = 1.0 if (has_temps or temperatures is None) else float(temperatures)
        seeds_arg = seeds.to(device=device, dtype=torch.int64).reshape(batch).contiguous() if fuse_hedge else roots64
        rpos_arg = (
            root_positions.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
            if fuse_hedge
            else roots64
        )
        torch.library.wrap_triton(_litetree_epilogue_logsoftmax_kernel)[(batch * depth * slots,)](
            roots64,
            lp_c,
            none0,
            mlp_out,
            w["T"],
            tok_prior,
            self._prev_bias,
            self._next_bias,
            ids64,
            bilinear,
            mk_arg,
            w["log_a"],
            w["bn"],
            w["eq"],
            seeds_arg,
            rpos_arg,
            temps_arg,
            out_scores,
            out_none,
            out_hedged,
            0,
            TOTAL_DEPTH=depth,
            SLOTS=slots,
            K=k,
            BK=bk,
            HAS_MARKOV=self._has_markov,
            SINGLE_DEPTH=False,
            FUSE_HEDGE=fuse_hedge,
            HEDGE_W=float(hedge_w),
            HEDGE_TOP_P=float(hedge_top_p),
            HAS_TEMPERATURES=has_temps,
            FIXED_TEMP=fixed_temp,
            SPLIT_R=1,
            SPLIT_M=1,
            num_warps=1,
        )
        return out_scores, out_none, (out_hedged if fuse_hedge else None)

    def score(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        log_p: torch.Tensor,
        ids: torch.Tensor,
        *,
        root_state: LiteTreeRootState | None = None,
        hidden_state: LiteTreeHiddenState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score ``[B, D, K]`` candidates conditioned on ``roots [B]`` -> ``(scores [B, D, K+1, K], none [B, D, K+1])``."""
        batch, depth, k = (int(x) for x in ids.shape)
        if k != self.top_k or depth > self.depth:
            raise ValueError(f"Expected depth <= {self.depth} and K == {self.top_k}, got depth={depth}, K={k}")
        if ids.is_cuda:
            out_scores, out_none, _ = self._score_cuda_impl(
                roots,
                hidden,
                log_p,
                ids,
                root_state=root_state,
                hidden_state=hidden_state,
                fuse_hedge=False,
                seeds=None,
                root_positions=None,
                hedge_w=0.0,
                hedge_top_p=0.95,
                temperatures=None,
            )
            return out_scores, out_none

        slots = k + 1
        w = self.head
        lp = log_p.float()
        ids64 = ids.to(torch.int64)
        roots64 = roots.to(torch.int64).reshape(batch)

        previous = F.pad(ids64[:, :-1], (0, 0, 1, 0), value=-1)
        following = F.pad(ids64[:, 1:], (0, 0, 0, 1), value=-1)
        previous_lp = F.pad(lp[:, :-1], (0, 0, 1, 0), value=0.0)
        root_col = roots64[:, None, None].expand(batch, depth, 1)
        parent_ids = torch.cat((torch.where(previous < 0, root_col, previous), root_col), dim=-1)

        parent_rank = _rank_in_row(parent_ids, ids64, k)
        nb_next = self._next_bias[_rank_in_row(ids64, following, k)]
        nb_prev = self._prev_bias[_rank_in_row(ids64, previous, k)]
        neighbors = (nb_next + nb_prev).contiguous()

        mass = torch.logsumexp(lp, dim=-1, keepdim=True).clamp_max(0.0)
        none0 = (-torch.expm1(mass)).clamp_min(NONE_FLOOR).log()

        vocab = int(self.embed_weight.shape[0])
        r = self.rank
        cand_emb = _rms_norm_fp32(F.embedding(ids64.reshape(batch, depth * k).clamp(0, vocab - 1), self.embed_weight))
        if self._bf16_projections:
            proj_uv = F.linear(cand_emb.to(torch.bfloat16), self._wu_wv_bf16).float()
        else:
            proj_uv = F.linear(cand_emb, self._wu_wv)
        r_state = self.prepare_root(roots64) if root_state is None else root_state
        u_root = r_state.u_root
        if depth > 1:
            u_prev = F.layer_norm(proj_uv[:, : (depth - 1) * k, :r], (r,)).view(batch, depth - 1, k, r)
            u_d0 = u_root[:, None, :, :].expand(batch, 1, slots, r)
            u_rest = torch.cat((u_prev, u_root[:, None, :, :].expand(batch, depth - 1, 1, r)), dim=-2)
            parents_u = torch.cat((u_d0, u_rest), dim=1)
        else:
            parents_u = u_root[:, None, :, :].expand(batch, 1, slots, r)
        children_v = proj_uv[:, :, r:].view(batch, depth, k, r)
        tok_prior = (cand_emb * w["w.weight"]).sum(dim=-1).view(batch, depth, k).contiguous()

        h_state = self.prepare_hidden(hidden) if hidden_state is None else hidden_state
        query = parents_u * h_state.g_mix[:, :, None, :] + h_state.gh_hp[:, :, None, :]
        bilinear = torch.matmul(query, children_v.transpose(-1, -2)) * self._scale_r

        ctx = (
            F.linear(lp, self._mlp0_lp_w)
            + F.linear(previous_lp, self._mlp0_prev_lp_w)
            + none0 * self._mlp0_none_t[None, :, :]
            + h_state.mlp_h_term
        ).contiguous()
        plp_pad = F.pad(previous_lp, (0, 1), value=0.0)
        pre = (
            ctx[:, :, None, :]
            + self._mlp0_slot_t[None, None, :, :]
            + plp_pad[..., None] * self._mlp0_parent_lp_t[None, None, :, :]
            + self._mlp0_rank_t[parent_rank]
        )
        mlp_h = F.silu(pre)
        mlp_out = F.linear(mlp_h, w["mlp.2.weight"], w["mlp.2.bias"]).contiguous()

        markov_bias = None
        if self._has_markov and self.markov_embed is not None and self.markov_head is not None:
            mk_vocab = int(self.markov_embed.shape[0])
            p_emb = F.embedding(parent_ids.clamp(0, mk_vocab - 1), self.markov_embed).float()
            c_emb = _gather_markov_head_rows(self.markov_head, ids64.clamp(0, mk_vocab - 1))
            raw_mk = torch.matmul(p_emb, c_emb.transpose(-1, -2))
            if self.markov_gate_logits is not None:
                gate = torch.sigmoid(self.markov_gate_logits[:depth]).view(1, depth, 1, 1)
                markov_bias = (gate * raw_mk).contiguous()
            else:
                markov_bias = (self._default_markov_gate * raw_mk).contiguous()

        bias_c, bias_none, t_val = mlp_out[..., :k], mlp_out[..., k], mlp_out[..., k + 1]
        temp = torch.exp(w["log_a"][None, :depth, None] + t_val)
        z = temp[..., None] * lp[:, :, None, :] + bias_c + w["T"][None, :depth]
        z = z + (neighbors + tok_prior)[:, :, None, :]
        z = z + w["eq"][None, :depth, None, None] * (parent_ids[..., None] == ids64[:, :, None, :]) + bilinear
        if markov_bias is not None:
            z = z + markov_bias
        zn = none0 + w["bn"][None, :depth, None] + bias_none
        full = F.log_softmax(torch.cat((z, zn[..., None]), dim=-1), dim=-1)
        return full[..., :k], full[..., k]

    def score_with_hedge(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        log_p: torch.Tensor,
        ids: torch.Tensor,
        *,
        seeds: torch.Tensor,
        root_positions: torch.Tensor,
        hedge_w: float = 0.5,
        hedge_top_p: float = 0.95,
        temperatures: torch.Tensor | float | None = None,
        root_state: LiteTreeRootState | None = None,
        hidden_state: LiteTreeHiddenState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute unhedged and Gumbel-hedged LiteTree scores in one fused epilogue launch."""
        batch, depth, k = (int(x) for x in ids.shape)
        if k != self.top_k or depth > self.depth:
            raise ValueError(f"Expected depth <= {self.depth} and K == {self.top_k}, got depth={depth}, K={k}")
        if ids.is_cuda and float(hedge_w) > 0.0:
            out_scores, out_none, out_hedged = self._score_cuda_impl(
                roots,
                hidden,
                log_p,
                ids,
                root_state=root_state,
                hidden_state=hidden_state,
                fuse_hedge=True,
                seeds=seeds,
                root_positions=root_positions,
                hedge_w=float(hedge_w),
                hedge_top_p=float(hedge_top_p),
                temperatures=temperatures,
            )
            assert out_hedged is not None
            return out_scores, out_none, out_hedged

        unhedged, out_none = self.score(
            roots, hidden, log_p, ids, root_state=root_state, hidden_state=hidden_state
        )
        if float(hedge_w) <= 0.0:
            return unhedged, out_none, unhedged
        hedged = hedge_scores_batched(
            unhedged,
            ids,
            log_p,
            seeds,
            root_positions,
            w=float(hedge_w),
            top_p=float(hedge_top_p),
        )
        if isinstance(temperatures, torch.Tensor):
            use_h = (temperatures.to(device=unhedged.device, dtype=torch.float32).reshape(batch) > 0.0).view(
                batch, 1, 1, 1
            )
            hedged = torch.where(use_h, hedged, unhedged)
        elif temperatures is not None and float(temperatures) <= 0.0:
            hedged = unhedged
        return unhedged, out_none, hedged

    scores = score
    __call__ = score


def hedge_scores_batched(
    scores: torch.Tensor,
    ids: torch.Tensor,
    log_p: torch.Tensor,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    *,
    w: float = 0.5,
    top_p: float = 0.95,
) -> torch.Tensor:
    """Apply CUDA-graph-safe batched MurmurHash3 Gumbel Hedge to LiteTree transition scores."""
    if scores.ndim != 4:
        raise ValueError(f"scores must have shape [B, D, K+1, K], got {tuple(scores.shape)}")
    batch, rows, ns, k = (int(x) for x in scores.shape)
    if scores.is_cuda and ids.is_cuda and log_p.is_cuda:
        out = torch.empty_like(scores, dtype=torch.float32)
        torch.library.wrap_triton(_hedge_rows_batched_kernel)[(batch, rows, ns)](
            scores.float().contiguous(),
            ids.contiguous(),
            log_p.float().contiguous(),
            seeds.to(torch.int64).contiguous(),
            root_positions.to(torch.int64).contiguous(),
            out,
            ROWS=rows,
            NS=ns,
            K=k,
            BK=max(16, triton.next_power_of_2(k)),
            W=float(w),
            TOP_P=float(top_p),
            num_warps=1,
        )
        return out

    # Exact PyTorch fallback for CPU tests.
    s32 = scores.float()
    lp32 = log_p.float()
    t = ids.to(torch.int64)
    p = torch.softmax(lp32, dim=-1)
    before = (lp32.unsqueeze(-2) > lp32.unsqueeze(-1)) | (
        (lp32.unsqueeze(-2) == lp32.unsqueeze(-1)) & (t.unsqueeze(-2) < t.unsqueeze(-1))
    )
    excl = (p.unsqueeze(-2) * before).sum(dim=-1)
    kept = (excl < float(top_p)).unsqueeze(-2)
    pos = root_positions.to(torch.int64)[:, None, None] + torch.arange(1, rows + 1, device=scores.device)[None, :, None]
    g = gumbel32_cpu(seeds.to(torch.int64)[:, None, None], pos, t).unsqueeze(-2)
    q = torch.exp(s32)
    mass = torch.where(kept, q, torch.zeros_like(q)).sum(dim=-1, keepdim=True)
    z = torch.where(kept, s32 + g, torch.full_like(s32, -float("inf")))
    mz = z.max(dim=-1, keepdim=True).values
    mz = torch.where(mz == -float("inf"), torch.zeros_like(mz), mz)
    ez = torch.where(kept, torch.exp(z - mz), torch.zeros_like(s32))
    den = ez.sum(dim=-1, keepdim=True)
    cc = torch.where(den > 0, ez / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(ez))
    h = torch.log(((1.0 - float(w)) * q + float(w) * mass * cc).clamp_min(1e-38))
    return torch.where(kept & (seeds.to(torch.int64)[:, None, None, None] >= 0), h, s32)


def _mul32_cpu(a: torch.Tensor, b: int | torch.Tensor) -> torch.Tensor:
    a_lo, a_hi = a & 0xFFFF, (a >> 16) & 0xFFFF
    if isinstance(b, torch.Tensor):
        b_lo, b_hi = b & 0xFFFF, (b >> 16) & 0xFFFF
    else:
        b_lo, b_hi = b & 0xFFFF, (b >> 16) & 0xFFFF
    return ((a_lo * b_lo) + (((a_lo * b_hi + a_hi * b_lo) & 0xFFFF) << 16)) & 0xFFFFFFFF


def _rotl32_cpu(x: torch.Tensor, s: int) -> torch.Tensor:
    return ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF


def _mix32_cpu(h: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    k = _mul32_cpu(k, 0xCC9E2D51)
    k = _rotl32_cpu(k, 15)
    k = _mul32_cpu(k, 0x1B873593)
    h = _rotl32_cpu(h ^ k, 13)
    return (_mul32_cpu(h, 5) + 0xE6546B64) & 0xFFFFFFFF


def murmur3_hash32_cpu(seed: torch.Tensor, pos: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    s, p, t = torch.broadcast_tensors(seed.to(torch.int64), pos.to(torch.int64), tok.to(torch.int64))
    h = torch.zeros_like(s)
    h = _mix32_cpu(h, s & 0xFFFFFFFF)
    h = _mix32_cpu(h, (s >> 32) & 0xFFFFFFFF)
    h = _mix32_cpu(h, p & 0xFFFFFFFF)
    h = _mix32_cpu(h, t & 0xFFFFFFFF)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = _mul32_cpu(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul32_cpu(h, 0xC2B2AE35)
    return h ^ (h >> 16)


def gumbel32_cpu(seed: torch.Tensor, pos: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    r = murmur3_hash32_cpu(seed, pos, tok)
    hi = ((r >> 16) & 0xFFFF).to(torch.float32)
    lo = (r & 0xFFFF).to(torch.float32)
    u = hi * 1.52587890625e-05 + (lo + 0.5) * 2.3283064365386963e-10
    poly = torch.full_like(u, 0.125)
    for coeff in (0.14285714285714285, 0.16666666666666666, 0.2, 0.25, 0.3333333333333333, 0.5, 1.0):
        poly = u * poly + coeff
    series = (-u) * poly
    one_m = torch.clamp(1.0 - u, min=5.960464477539063e-08)
    x = torch.where(u < 0.25, series, torch.log(one_m))
    return -torch.log(-x)


DEFAULT_COST_OPTIMAL_WIDTHS: tuple[int, ...] = (4, 6, 8, 16)
DEFAULT_SM120_TP4_COST_MS: tuple[float, ...] = (5.66, 6.55, 7.56, 10.95)


@dataclass(frozen=True)
class DraftTreeBatch:
    """Device-resident drafted speculative trees for one verification round."""

    tokens: torch.Tensor      # [B, N] int64
    parents: torch.Tensor     # [B, N] int32 (-1 for root/unused)
    depths: torch.Tensor      # [B, N] int32 (0 for root, -1 for unused)
    positions: torch.Tensor   # [B, N] int64 (-1 for unused)
    lengths: torch.Tensor     # [B] int32 (1..N)
    reach_probs: torch.Tensor | None = None             # [B, N] fp32 calibrated path reach probabilities
    selected_budget: torch.Tensor | None = None         # [B] int32 cost-optimal verify width V*
    confidence_reach_probs: torch.Tensor | None = None  # [B, W_conf] fp32 full-width reach probabilities
    confidence_depths: torch.Tensor | None = None       # [B, W_conf] int32 full-width depths


def compute_tree_depth_survival_confidence(
    reach_probs: torch.Tensor,
    depths: torch.Tensor,
    active: torch.Tensor | None = None,
    max_drafts: int = 7,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact per-depth conditional survival ratios ``c_0..c_{max_drafts-1}`` for Helios.

    For a speculative tree with mutually exclusive nodes at each depth ``d``, the probability
    of surviving to depth ``d`` is the depth-summed reach probability:

        S_d = sum_{depth(v) == d} P(reach v),   S_0 = 1.0,   E[AL] = 1 + sum_{d=1}^{max_drafts} S_d.

    Adjacent survival ratios ``c_{d-1} = clamp(S_d / max(S_{d-1}, eps), 0, 1)`` ensure that
    the cumulative prefix product ``prod_{i=0}^{d-1} c_i`` reproduces ``S_d`` and aligns with
    Helios's per-depth prefix-survival calibration.
    """
    if reach_probs.ndim != 2 or depths.ndim != 2 or reach_probs.shape != depths.shape:
        raise ValueError(
            f"reach_probs and depths must have matching shape [B, N], got {tuple(reach_probs.shape)} vs {tuple(depths.shape)}"
        )
    batch, nodes = (int(x) for x in reach_probs.shape)
    md = int(max_drafts)
    if md < 1:
        return torch.empty((batch, 0), dtype=torch.float32, device=reach_probs.device)
    eps_f = max(float(eps), 1e-12)
    device = reach_probs.device

    if reach_probs.is_cuda and depths.is_cuda:
        out = torch.empty((batch, md), dtype=torch.float32, device=device)
        has_active = active is not None
        act_arg = active.to(device=device, dtype=torch.bool).reshape(batch).contiguous() if has_active else depths
        torch.library.wrap_triton(_tree_depth_survival_confidence_kernel)[(batch,)](
            reach_probs.float().contiguous(),
            depths.to(torch.int32).contiguous(),
            act_arg,
            out,
            NODES=nodes,
            NODE_BLOCK=max(16, triton.next_power_of_2(nodes)),
            MAX_DRAFTS=md,
            EPS=eps_f,
            HAS_ACTIVE=has_active,
            num_warps=1,
        )
        return out

    rp = torch.nan_to_num(reach_probs.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    dep = depths.to(torch.int32)
    act_b = (
        torch.ones((batch,), dtype=torch.bool, device=device)
        if active is None
        else active.to(device=device, dtype=torch.bool).reshape(batch)
    )
    prev_s = torch.ones((batch,), dtype=torch.float32, device=device)
    cols: list[torch.Tensor] = []
    for d in range(1, md + 1):
        s_d = torch.where(dep == d, rp, torch.zeros_like(rp)).sum(dim=-1)
        s_d = torch.minimum(s_d.clamp(0.0, 1.0), prev_s)
        c_d = torch.where(
            act_b & (prev_s > eps_f),
            (s_d / prev_s.clamp_min(eps_f)).clamp(0.0, 1.0),
            torch.zeros_like(prev_s),
        )
        cols.append(c_d)
        prev_s = s_d
    return torch.stack(cols, dim=-1).contiguous()


def select_cost_optimal_tree_budget(
    reach_probs: torch.Tensor,
    *,
    candidate_widths: tuple[int, ...] = DEFAULT_COST_OPTIMAL_WIDTHS,
    cost_ms: tuple[float, ...] = DEFAULT_SM120_TP4_COST_MS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select per-request SM120 cost-optimal verify width ``V*`` cleanly on device.

    Computes exact expected committed tokens from LiteTree's calibrated per-node reach
    probabilities (node 0 is the root with guaranteed base contribution 1.0 and draft nodes
    ``1..V-1`` contribute ``reach_probs[:, u]``):

        E[tokens(V)] = 1.0 + sum_{u=1}^{V-1} reach_probs[:, u] = sum_{u=0}^{V-1} reach_probs[:, u]

    and selects ``V* = argmax_V E[tokens(V)] / cost_ms[V]`` with deterministic tie-breaking
    toward the smallest ``V``, zero host synchronization, and zero H2D copies during CUDA
    graph capture.
    """
    if reach_probs.ndim != 2:
        raise ValueError(f"reach_probs must have shape [B, N], got {tuple(reach_probs.shape)}")
    if len(candidate_widths) == 0 or len(candidate_widths) != len(cost_ms):
        raise ValueError("candidate_widths and cost_ms must be non-empty tuples of equal length")
    pairs = sorted(
        zip((int(v) for v in candidate_widths), (float(c) for c in cost_ms)),
        key=lambda item: item[0],
    )
    if any(v < 1 or c <= 0.0 for v, c in pairs):
        raise ValueError(f"candidate widths must be >= 1 and costs > 0, got {pairs}")
    widths = tuple(v for v, _ in pairs)
    costs = tuple(c for _, c in pairs)
    if len(set(widths)) != len(widths):
        raise ValueError(f"candidate_widths must be unique, got {candidate_widths}")

    n_nodes = int(reach_probs.shape[1])
    batch = int(reach_probs.shape[0])
    device = reach_probs.device
    rp = reach_probs.float().clamp(0.0, 1.0)
    prefix_draft = torch.cumsum(rp[:, 1:], dim=-1) if n_nodes > 1 else None

    expected_cols: list[torch.Tensor] = []
    for v in widths:
        if v <= 1 or prefix_draft is None:
            expected_cols.append(torch.ones((batch,), dtype=torch.float32, device=device))
        else:
            col_idx = min(v, n_nodes) - 2
            expected_cols.append(1.0 + prefix_draft[:, col_idx])

    rate_cols = [exp_col * (1.0 / cost) for exp_col, cost in zip(expected_cols, costs)]
    expected_tokens = torch.stack(expected_cols, dim=-1)
    tok_per_ms = torch.stack(rate_cols, dim=-1)

    best_rate = rate_cols[0]
    optimal_budgets = torch.full((batch,), min(widths[0], n_nodes), dtype=torch.int32, device=device)
    for v, rate in zip(widths[1:], rate_cols[1:]):
        better = rate > best_rate
        best_rate = torch.where(better, rate, best_rate)
        optimal_budgets = torch.where(
            better,
            torch.full_like(optimal_budgets, min(v, n_nodes)),
            optimal_budgets,
        )
    return optimal_budgets, expected_tokens, tok_per_ms


def truncate_draft_trees_batched(tree: DraftTreeBatch, budgets: torch.Tensor) -> DraftTreeBatch:
    """Truncate best-first ``DraftTreeBatch`` cleanly to per-request prefix budgets on device."""
    n_nodes = int(tree.tokens.shape[1])
    device = tree.tokens.device
    bud = budgets.to(device=device, dtype=torch.int32).clamp(1, n_nodes)
    new_len = torch.minimum(tree.lengths.to(torch.int32), bud)
    keep = torch.arange(n_nodes, device=device, dtype=torch.int32)[None, :] < new_len[:, None]
    return DraftTreeBatch(
        tokens=torch.where(keep, tree.tokens, torch.zeros_like(tree.tokens)),
        parents=torch.where(keep, tree.parents, torch.full_like(tree.parents, -1)),
        depths=torch.where(keep, tree.depths, torch.full_like(tree.depths, -1)),
        positions=torch.where(keep, tree.positions, torch.full_like(tree.positions, -1)),
        lengths=new_len,
        reach_probs=(
            None
            if tree.reach_probs is None
            else torch.where(keep, tree.reach_probs, torch.zeros_like(tree.reach_probs))
        ),
        selected_budget=bud,
        confidence_reach_probs=tree.confidence_reach_probs,
        confidence_depths=tree.confidence_depths,
    )


def build_best_first_trees_batched(
    scores: torch.Tensor,
    ids: torch.Tensor,
    roots: torch.Tensor,
    root_positions: torch.Tensor,
    *,
    max_budget: int = 16,
    budgets: torch.Tensor | None = None,
    max_odd_nodes: torch.Tensor | None = None,
    top1_log_bonus: float = 0.0,
    edge_log_bonus: float = 0.0,
    sizing_scores: torch.Tensor | None = None,
    candidate_widths: tuple[int, ...] | None = None,
    cost_ms: tuple[float, ...] | None = None,
    confidence_width: int | None = None,
) -> DraftTreeBatch:
    """Build deterministic FP64 best-first trees ``[B, max_budget]`` cleanly on GPU without host sync.

    When ``sizing_scores`` is provided (for example, unhedged LiteTree log-probabilities while
    ``scores`` carries Gumbel-hedged build scores), node ``reach_probs`` and cost-optimal width
    ``V*`` are computed from ``sizing_scores`` rather than the hedged build scores.

    When ``confidence_width`` exceeds ``max_budget``, a single best-first expansion up to
    ``confidence_width`` runs without extra kernel launches: because greedy best-first expansion
    preserves ``parent[i] < i``, the first ``max_budget`` nodes are identical to a direct
    ``max_budget`` tree, while ``confidence_reach_probs`` and ``confidence_depths`` expose all
    ``confidence_width`` nodes for full-depth survival confidence updates.
    """
    if scores.ndim != 4 or ids.ndim != 3:
        raise ValueError("Expected scores [B, D, K+1, K] and ids [B, D, K]")
    batch, rows, nslot, k = (int(x) for x in scores.shape)
    if nslot != k + 1 or tuple(ids.shape) != (batch, rows, k):
        raise ValueError("scores and ids geometry mismatch")
    if sizing_scores is not None and tuple(sizing_scores.shape) != tuple(scores.shape):
        raise ValueError(
            f"sizing_scores shape {tuple(sizing_scores.shape)} must match scores shape {tuple(scores.shape)}"
        )
    if not 1 <= max_budget <= 64:
        raise ValueError(f"max_budget must be in [1, 64], got {max_budget}")
    conf_w = int(confidence_width) if confidence_width is not None else int(max_budget)
    if not 1 <= conf_w <= 64:
        raise ValueError(f"confidence_width must be in [1, 64], got {conf_w}")
    build_budget = max(int(max_budget), conf_w)
    wide_conf = build_budget > int(max_budget)
    device = scores.device

    if scores.is_cuda and ids.is_cuda:
        scores_c = scores.float().contiguous()
        raw_scores_c = scores_c if sizing_scores is None else sizing_scores.float().contiguous()
        ids_c = ids.to(torch.int64).contiguous()
        ranks = torch.empty_like(scores_c, dtype=torch.int32)
        ordered = torch.empty_like(scores_c, dtype=torch.float32)
        bs = max(16, triton.next_power_of_2(nslot))
        bc = max(16, triton.next_power_of_2(k))
        torch.library.wrap_triton(_lattice_sort_batched_kernel)[(batch, rows)](
            scores_c,
            ranks,
            ordered,
            ROWS=rows,
            K=k,
            NSLOT=nslot,
            BS=bs,
            BC=bc,
            TOP1_LOG_BONUS=float(top1_log_bonus),
            EDGE_LOG_BONUS=float(edge_log_bonus),
            num_warps=4,
        )
        fb = max(8, triton.next_power_of_2(build_budget))
        max_dep = min(rows, build_budget - 1)
        out_tokens = torch.empty((batch, build_budget), dtype=torch.int64, device=device)
        out_parents = torch.empty((batch, build_budget), dtype=torch.int32, device=device)
        out_depths = torch.empty((batch, build_budget), dtype=torch.int32, device=device)
        out_positions = torch.empty((batch, build_budget), dtype=torch.int64, device=device)
        out_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
        out_reach = torch.empty((batch, build_budget), dtype=torch.float32, device=device)
        roots_c = roots.to(torch.int64).contiguous()
        root_pos_c = root_positions.to(torch.int64).contiguous()
        dummy_i32 = roots_c.to(torch.int32)
        has_budgets = (budgets is not None) and (not wide_conf)
        budgets_arg = budgets.to(torch.int32).contiguous() if has_budgets else dummy_i32
        has_max_odd = max_odd_nodes is not None
        max_odd_arg = max_odd_nodes.to(torch.int32).contiguous() if has_max_odd else dummy_i32
        torch.library.wrap_triton(_lattice_tree_lazy_batched_kernel)[(batch,)](
            ranks,
            ordered,
            raw_scores_c,
            ids_c,
            roots_c,
            root_pos_c,
            budgets_arg,
            max_odd_arg,
            out_tokens,
            out_parents,
            out_depths,
            out_positions,
            out_lengths,
            out_reach,
            ROWS=rows,
            K=k,
            NSLOT=nslot,
            MAX_BUDGET=build_budget,
            VERIFY_BUDGET=int(max_budget),
            FB=fb,
            HAS_BUDGETS=has_budgets,
            HAS_MAX_ODD=has_max_odd,
            MAX_DEPTH=max_dep,
            num_warps=1,
        )
        if wide_conf:
            v_len = out_lengths.clamp(max=int(max_budget))
            tree = DraftTreeBatch(
                out_tokens[:, :max_budget].contiguous(),
                out_parents[:, :max_budget].contiguous(),
                out_depths[:, :max_budget].contiguous(),
                out_positions[:, :max_budget].contiguous(),
                v_len,
                reach_probs=out_reach[:, :max_budget].contiguous(),
                selected_budget=budgets.to(torch.int32) if budgets is not None else None,
                confidence_reach_probs=out_reach,
                confidence_depths=out_depths,
            )
            if budgets is not None:
                tree = truncate_draft_trees_batched(tree, budgets)
        else:
            tree = DraftTreeBatch(
                out_tokens,
                out_parents,
                out_depths,
                out_positions,
                out_lengths,
                reach_probs=out_reach,
                selected_budget=budgets.to(torch.int32) if budgets is not None else None,
                confidence_reach_probs=out_reach if confidence_width is not None else None,
                confidence_depths=out_depths if confidence_width is not None else None,
            )
        if candidate_widths is not None and budgets is None:
            opt_bud, _, _ = select_cost_optimal_tree_budget(
                tree.reach_probs,
                candidate_widths=candidate_widths,
                cost_ms=DEFAULT_SM120_TP4_COST_MS if cost_ms is None else cost_ms,
            )
            return truncate_draft_trees_batched(tree, opt_bud)
        return tree

    # Exact CPU fallback matching Triton tie-breaking.
    out_tokens = torch.zeros((batch, build_budget), dtype=torch.int64, device=device)
    out_parents = torch.full((batch, build_budget), -1, dtype=torch.int32, device=device)
    out_depths = torch.full((batch, build_budget), -1, dtype=torch.int32, device=device)
    out_positions = torch.full((batch, build_budget), -1, dtype=torch.int64, device=device)
    out_lengths = torch.ones((batch,), dtype=torch.int32, device=device)
    out_reach = torch.zeros((batch, build_budget), dtype=torch.float32, device=device)
    raw_scores_list = (scores if sizing_scores is None else sizing_scores).float().cpu().tolist()
    adj = scores.float() + float(edge_log_bonus)
    adj = adj.clone()
    adj[..., 0] = adj[..., 0] + float(top1_log_bonus)
    c_idx = torch.arange(k, device=device, dtype=torch.int64)
    bits = adj.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    s32 = torch.where(bits >= 0x80000000, bits - 0x100000000, bits)
    o = torch.where(s32 >= 0, s32, s32 ^ 0x7FFFFFFF)
    key = o * 64 + (63 - c_idx)
    sorted_key, _ = torch.sort(key, dim=-1, descending=True)
    ranks = (63 - (sorted_key & 63)).to(torch.int32).cpu().tolist()
    o2 = torch.div(sorted_key, 64, rounding_mode="floor")
    o2_back = torch.where(o2 >= 0, o2, o2 ^ 0x7FFFFFFF)
    ordered = o2_back.to(torch.int32).contiguous().view(torch.float32).cpu().tolist()
    ids_list = ids.cpu().to(torch.int64).tolist()
    roots_list = roots.cpu().to(torch.int64).tolist()
    rpos_list = root_positions.cpu().to(torch.int64).tolist()
    bud_list = (
        [build_budget] * batch
        if (budgets is None or wide_conf)
        else [max(1, min(build_budget, int(v))) for v in budgets.cpu().tolist()]
    )
    odd_cap_list = (
        [build_budget] * batch
        if max_odd_nodes is None
        else [max(0, int(v)) for v in max_odd_nodes.cpu().tolist()]
    )

    neg_inf = -float("inf")
    for b in range(batch):
        bud = bud_list[b]
        odd_cap = odd_cap_list[b]
        rpos_b = rpos_list[b]
        out_tokens[b, 0] = roots_list[b]
        out_parents[b, 0] = -1
        out_depths[b, 0] = 0
        out_positions[b, 0] = rpos_b
        out_reach[b, 0] = 1.0
        odd_count = 1 if (rpos_b & 1) == 1 else 0
        sc = [neg_inf] * build_budget
        cum = [0.0] * build_budget
        raw_cum = [0.0] * build_budget
        r_arr = [0] * build_budget
        s_arr = [0] * build_budget
        p_arr = [0] * build_budget
        rk_arr = [0] * build_budget
        sc[0] = float(ordered[b][0][nslot - 1][0])
        rk_arr[0] = int(ranks[b][0][nslot - 1][0])
        s_arr[0] = nslot - 1
        actual = 1
        for node in range(1, bud):
            enforce_odd = node < int(max_budget)
            eff_sc = [
                sc[ei]
                if not (enforce_odd and ((rpos_b + r_arr[ei] + 1) & 1) == 1 and odd_count >= odd_cap)
                else neg_inf
                for ei in range(node)
            ]
            mx = max(eff_sc)
            if mx == neg_inf:
                break
            best_off = build_budget * k + k
            w_idx = 0
            for ei in range(node):
                if eff_sc[ei] == mx:
                    off = ei * k + rk_arr[ei]
                    if off < best_off:
                        best_off = off
                        w_idx = ei
            rank = rk_arr[w_idx]
            r_w, s_w, p_w, c_w = r_arr[w_idx], s_arr[w_idx], p_arr[w_idx], cum[w_idx]
            depth = r_w + 1
            node_raw_cum = raw_cum[w_idx] + float(raw_scores_list[b][r_w][s_w][rank])
            out_tokens[b, node] = ids_list[b][r_w][rank]
            out_parents[b, node] = w_idx
            out_depths[b, node] = depth
            out_positions[b, node] = rpos_b + depth
            out_reach[b, node] = min(1.0, max(0.0, math.exp(node_raw_cum))) if node_raw_cum > -700.0 else 0.0
            if ((rpos_b + depth) & 1) == 1:
                odd_count += 1
            actual += 1
            nxt = p_w + 1
            if nxt < k:
                sc[w_idx] = c_w + float(ordered[b][r_w][s_w][nxt])
                rk_arr[w_idx] = int(ranks[b][r_w][s_w][nxt])
            else:
                sc[w_idx] = neg_inf
                rk_arr[w_idx] = 0
            p_arr[w_idx] = nxt
            if depth < rows:
                sc[node] = mx + float(ordered[b][depth][rank][0])
                rk_arr[node] = int(ranks[b][depth][rank][0])
            else:
                sc[node] = neg_inf
                rk_arr[node] = 0
            cum[node] = mx
            raw_cum[node] = node_raw_cum
            r_arr[node] = depth
            s_arr[node] = rank
            p_arr[node] = 0
        out_lengths[b] = actual
    if wide_conf:
        v_len = out_lengths.clamp(max=int(max_budget))
        tree = DraftTreeBatch(
            out_tokens[:, :max_budget].contiguous(),
            out_parents[:, :max_budget].contiguous(),
            out_depths[:, :max_budget].contiguous(),
            out_positions[:, :max_budget].contiguous(),
            v_len,
            reach_probs=out_reach[:, :max_budget].contiguous(),
            selected_budget=budgets.to(torch.int32) if budgets is not None else None,
            confidence_reach_probs=out_reach,
            confidence_depths=out_depths,
        )
        if budgets is not None:
            tree = truncate_draft_trees_batched(tree, budgets)
    else:
        tree = DraftTreeBatch(
            out_tokens,
            out_parents,
            out_depths,
            out_positions,
            out_lengths,
            reach_probs=out_reach,
            selected_budget=budgets.to(torch.int32) if budgets is not None else None,
            confidence_reach_probs=out_reach if confidence_width is not None else None,
            confidence_depths=out_depths if confidence_width is not None else None,
        )
    if candidate_widths is not None and budgets is None:
        opt_bud, _, _ = select_cost_optimal_tree_budget(
            tree.reach_probs,
            candidate_widths=candidate_widths,
            cost_ms=DEFAULT_SM120_TP4_COST_MS if cost_ms is None else cost_ms,
        )
        return truncate_draft_trees_batched(tree, opt_bud)
    return tree


@dataclass(frozen=True)
class TreeVerificationResult:
    """Device-resident outputs of sample-and-match tree verification."""

    path_len: torch.Tensor            # [B] int32 (emitted count = accepted_drafts + 1)
    path_nodes: torch.Tensor          # [B, N] int32 (local tree node indices along accepted path)
    emitted_tokens: torch.Tensor      # [B, N] int64 (accepted draft tokens + bonus at path_len-1)
    path_input_tokens: torch.Tensor   # [B, N] int64 (root + accepted draft tokens; feeds Helios commit)
    terminal_node: torch.Tensor       # [B] int32 (final accepted tree node index)
    bonus_tokens: torch.Tensor        # [B] int64
    carry_top8_ids: torch.Tensor | None      # [B, N, 8] int32
    carry_top8_probs: torch.Tensor | None    # [B, N, 8] float16
    carry_src_rows: torch.Tensor      # [B, carry_block] int32
    acceptance: SpeculativeAcceptance
    raw_lse: torch.Tensor | None = None       # [B, N] fp32 per-node raw log-sum-exp
    path_raw_lse: torch.Tensor | None = None  # [B, N] fp32 raw_lse gathered along path_nodes


def sample_and_match_tree_verify(
    tree: DraftTreeBatch,
    *,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    active: torch.Tensor,
    target_logits: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
    target_weights: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 1.0,
    token_limits: torch.Tensor | None = None,
    row_slot_ids: torch.Tensor | None = None,
    eos_ids: torch.Tensor | None = None,
    eos_counts: torch.Tensor | None = None,
    carry_block: int = 8,
    carry_topk: int = DEFAULT_CARRY_TOPK,
    mask_token_id: int = DSPARK_NOISE_TOKEN_ID,
    compute_carry_top8: bool = True,
) -> TreeVerificationResult:
    """Device-resident sample-and-match tree verification returning Helios-ready acceptance and carry."""
    if (target_logits is None) == (target_ids is None):
        raise ValueError("provide exactly one of target_logits or (target_ids, target_weights)")
    batch, nodes = (int(x) for x in tree.tokens.shape)
    device = tree.tokens.device
    if not 1 <= nodes <= 64:
        raise ValueError(f"tree nodes must be in [1, 64], got {nodes}")

    carry_top8_ids = carry_top8_probs = None
    if target_logits is not None:
        if target_logits.ndim != 3 or target_logits.shape[:2] != (batch, nodes):
            raise ValueError(f"target_logits must have shape {(batch, nodes, -1)}, got {tuple(target_logits.shape)}")
        vocab = int(target_logits.shape[2])
        if target_logits.is_cuda:
            logits_flat = target_logits.reshape(batch * nodes, vocab).contiguous()
            block_v = 2048
            blocks = triton.cdiv(vocab, block_v)
            blk_val = torch.empty((batch * nodes, blocks), dtype=torch.float32, device=device)
            blk_tok = torch.empty((batch * nodes, blocks), dtype=torch.int64, device=device)
            has_temps = isinstance(temperature, torch.Tensor)
            temps_t = temperature.to(device=device, dtype=torch.float32).contiguous() if has_temps else logits_flat
            fixed_temp = 1.0 if has_temps else float(temperature)
            torch.library.wrap_triton(_vocab_gumbel_argmax_pass1_kernel)[(batch * nodes, blocks)](
                logits_flat,
                tree.depths.reshape(-1).contiguous(),
                seeds.to(torch.int64).contiguous(),
                root_positions.to(torch.int64).contiguous(),
                temps_t,
                blk_val,
                blk_tok,
                logits_flat.stride(0),
                NODES=nodes,
                VOCAB=vocab,
                BLOCK_V=block_v,
                BLOCKS=blocks,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                num_warps=4,
            )
            sampled = torch.empty((batch * nodes,), dtype=torch.int64, device=device)
            torch.library.wrap_triton(_vocab_gumbel_argmax_pass2_kernel)[(batch * nodes,)](
                blk_val,
                blk_tok,
                sampled,
                BLOCKS=blocks,
                BLOCK_B=max(16, triton.next_power_of_2(blocks)),
                num_warps=1,
            )
            sampled_tokens = sampled.view(batch, nodes)
        else:
            temp_val = temperature.float().view(batch, 1, 1) if isinstance(temperature, torch.Tensor) else float(temperature)
            z = target_logits.float()
            pos = root_positions.to(torch.int64)[:, None] + tree.depths.to(torch.int64).clamp_min(0) + 1
            tok_grid = torch.arange(vocab, device=device, dtype=torch.int64)[None, None, :]
            g = gumbel32_cpu(seeds.to(torch.int64)[:, None, None], pos[:, :, None], tok_grid)
            if isinstance(temp_val, torch.Tensor):
                use_g = (temp_val > 0.0) & (seeds.to(torch.int64)[:, None, None] >= 0)
                scaled = torch.where(temp_val > 0.0, z / temp_val.clamp_min(1e-6), z)
                sampled_tokens = (scaled + torch.where(use_g, g, torch.zeros_like(g))).argmax(dim=-1)
            elif temp_val > 0.0:
                use_g = seeds.to(torch.int64)[:, None, None] >= 0
                sampled_tokens = (z / temp_val + torch.where(use_g, g, torch.zeros_like(g))).argmax(dim=-1)
            else:
                sampled_tokens = z.argmax(dim=-1)

        if compute_carry_top8:
            t_carry = float(temperature) if not isinstance(temperature, torch.Tensor) else 1.0
            c_ids, c_probs = extract_topk_carry_from_logits(
                target_logits,
                topk=carry_topk,
                temperature=t_carry if t_carry > 0.0 else 1.0,
                mask_id=mask_token_id,
            )
            carry_top8_ids = c_ids
            carry_top8_probs = c_probs.to(torch.float16)
    else:
        if target_weights is None or target_ids.ndim != 3 or target_weights.shape != target_ids.shape:
            raise ValueError("target_ids and target_weights must have matching shape [B, N, S]")
        support = int(target_ids.shape[2])
        if target_ids.is_cuda:
            sampled = torch.empty((batch * nodes,), dtype=torch.int64, device=device)
            torch.library.wrap_triton(_support_gumbel_argmax_batched_kernel)[(batch * nodes,)](
                target_ids.reshape(batch * nodes, support).contiguous(),
                target_weights.reshape(batch * nodes, support).contiguous(),
                tree.depths.reshape(-1).contiguous(),
                seeds.to(torch.int64).contiguous(),
                root_positions.to(torch.int64).contiguous(),
                sampled,
                NODES=nodes,
                SUPPORT=support,
                SUPPORT_BLOCK=max(16, triton.next_power_of_2(support)),
                num_warps=1,
            )
            sampled_tokens = sampled.view(batch, nodes)
        else:
            pos = root_positions.to(torch.int64)[:, None, None] + tree.depths.to(torch.int64).clamp_min(0)[:, :, None] + 1
            w = target_weights.double()
            ok = (w > 0.0) & (tree.depths[:, :, None] >= 0)
            g = gumbel32_cpu(seeds.to(torch.int64)[:, None, None], pos, torch.where(ok, target_ids.long(), 0)).double()
            g = torch.where(seeds.to(torch.int64)[:, None, None] >= 0, g, torch.zeros_like(g))
            sc = torch.where(ok, torch.log(torch.where(ok, w, torch.ones_like(w))) + g, torch.full_like(w, -float("inf")))
            best_idx = sc.argmax(dim=-1, keepdim=True)
            sampled_tokens = target_ids.long().gather(-1, best_idx).squeeze(-1)

        if compute_carry_top8:
            k_take = min(carry_topk, support)
            c_probs_f, c_idx = torch.topk(target_weights.float(), k=k_take, dim=-1)
            c_ids = target_ids.to(torch.int32).gather(-1, c_idx)
            if k_take < carry_topk:
                pad_k = carry_topk - k_take
                c_ids = F.pad(c_ids, (0, pad_k), value=mask_token_id)
                c_probs_f = F.pad(c_probs_f, (0, pad_k), value=0.0)
            carry_top8_ids = c_ids.contiguous()
            carry_top8_probs = c_probs_f.to(torch.float16).contiguous()

    return _run_tree_walk_accept(
        tree,
        sampled_tokens=sampled_tokens,
        active=active,
        token_limits=token_limits,
        row_slot_ids=row_slot_ids,
        eos_ids=eos_ids,
        eos_counts=eos_counts,
        carry_block=carry_block,
        carry_top8_ids=carry_top8_ids,
        carry_top8_probs=carry_top8_probs,
    )


def _run_tree_walk_accept(
    tree: DraftTreeBatch,
    *,
    sampled_tokens: torch.Tensor,
    active: torch.Tensor,
    token_limits: torch.Tensor | None = None,
    row_slot_ids: torch.Tensor | None = None,
    eos_ids: torch.Tensor | None = None,
    eos_counts: torch.Tensor | None = None,
    carry_block: int = 8,
    carry_top8_ids: torch.Tensor | None = None,
    carry_top8_probs: torch.Tensor | None = None,
    dist_valid: torch.Tensor | None = None,
    dist_ok_per_node: torch.Tensor | None = None,
    raw_lse: torch.Tensor | None = None,
) -> TreeVerificationResult:
    """Shared device-resident tree walk acceptance and Helios SpeculativeAcceptance packaging."""
    batch, nodes = (int(x) for x in tree.tokens.shape)
    device = tree.tokens.device
    has_limits = token_limits is not None
    has_eos = eos_ids is not None and eos_counts is not None and row_slot_ids is not None and eos_ids.shape[1] > 0
    eos_width = int(eos_ids.shape[1]) if has_eos else 0
    capacity = int(eos_ids.shape[0]) if has_eos else 1
    has_raw_lse = raw_lse is not None
    path_raw_lse: torch.Tensor | None = None

    if tree.tokens.is_cuda:
        path_len = torch.empty((batch,), dtype=torch.int32, device=device)
        path_nodes = torch.empty((batch, nodes), dtype=torch.int32, device=device)
        emitted_tokens = torch.empty((batch, nodes), dtype=torch.int64, device=device)
        path_input_tokens = torch.empty((batch, nodes), dtype=torch.int64, device=device)
        terminal_node = torch.empty((batch,), dtype=torch.int32, device=device)
        bonus_tokens = torch.empty((batch,), dtype=torch.int64, device=device)
        offered_drafts = torch.empty((batch,), dtype=torch.int32, device=device)
        accepted_drafts = torch.empty((batch,), dtype=torch.int32, device=device)
        carry_src_rows = torch.empty((batch, carry_block), dtype=torch.int32, device=device)
        valid = torch.empty((batch,), dtype=torch.bool, device=device)
        write_survival = nodes > 1
        survival = (
            torch.empty((batch, nodes - 1), dtype=torch.float32, device=device)
            if write_survival
            else torch.empty((batch, 0), dtype=torch.float32, device=device)
        )
        if has_raw_lse:
            raw_lse_c = raw_lse.to(device=device, dtype=torch.float32).reshape(batch, nodes).contiguous()
            path_raw_lse = torch.empty((batch, nodes), dtype=torch.float32, device=device)
        else:
            raw_lse_c = survival
        has_dist_node = dist_ok_per_node is not None
        has_dist_row = (dist_valid is not None) and (not has_dist_node)
        dist_arg = (
            dist_ok_per_node.to(device=device, dtype=torch.bool).contiguous()
            if has_dist_node
            else (dist_valid.to(device=device, dtype=torch.bool).contiguous() if has_dist_row else valid)
        )
        torch.library.wrap_triton(_tree_walk_accept_kernel)[(batch,)](
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            tree.depths.contiguous(),
            sampled_tokens.contiguous(),
            active.to(torch.bool).contiguous(),
            token_limits.to(torch.int32).contiguous() if has_limits else path_len,
            row_slot_ids.to(torch.int32).contiguous() if has_eos else path_len,
            eos_ids.contiguous() if has_eos else path_len,
            eos_counts.contiguous() if has_eos else path_len,
            dist_arg,
            raw_lse_c,
            path_len,
            path_nodes,
            emitted_tokens,
            path_input_tokens,
            terminal_node,
            bonus_tokens,
            offered_drafts,
            accepted_drafts,
            carry_src_rows,
            valid,
            survival,
            path_raw_lse if has_raw_lse else survival,
            NODES=nodes,
            NODE_BLOCK=max(16, triton.next_power_of_2(nodes)),
            CARRY_BLOCK=int(carry_block),
            CAPACITY=capacity,
            EOS_WIDTH=eos_width,
            HAS_LIMITS=has_limits,
            HAS_EOS=has_eos,
            HAS_DIST_OK_PER_NODE=has_dist_node,
            HAS_DIST_OK_PER_ROW=has_dist_row,
            HAS_RAW_LSE=has_raw_lse,
            WRITE_SURVIVAL=write_survival,
            num_warps=1,
        )
        rng_increment = torch.zeros((batch,), dtype=torch.int64, device=device)
        acceptance = SpeculativeAcceptance(
            token_ids=emitted_tokens,
            proposed_count=path_len,
            accepted_drafts=accepted_drafts,
            offered_drafts=offered_drafts,
            valid=valid,
            rng_increment=rng_increment,
            survival=survival,
        )
        return TreeVerificationResult(
            path_len=path_len,
            path_nodes=path_nodes,
            emitted_tokens=emitted_tokens,
            path_input_tokens=path_input_tokens,
            terminal_node=terminal_node,
            bonus_tokens=bonus_tokens,
            carry_top8_ids=carry_top8_ids,
            carry_top8_probs=carry_top8_probs,
            carry_src_rows=carry_src_rows,
            acceptance=acceptance,
            raw_lse=raw_lse_c if has_raw_lse else None,
            path_raw_lse=path_raw_lse,
        )

    path_len = torch.zeros((batch,), dtype=torch.int32, device=device)
    path_nodes = torch.zeros((batch, nodes), dtype=torch.int32, device=device)
    emitted_tokens = torch.full((batch, nodes), -1, dtype=torch.int64, device=device)
    path_input_tokens = torch.zeros((batch, nodes), dtype=torch.int64, device=device)
    terminal_node = torch.zeros((batch,), dtype=torch.int32, device=device)
    bonus_tokens = torch.zeros((batch,), dtype=torch.int64, device=device)
    offered_drafts = torch.zeros((batch,), dtype=torch.int32, device=device)
    accepted_drafts = torch.zeros((batch,), dtype=torch.int32, device=device)
    carry_src_rows = torch.full((batch, carry_block), -1, dtype=torch.int32, device=device)
    valid = torch.zeros((batch,), dtype=torch.bool, device=device)
    for b in range(batch):
        if not bool(active[b].item()):
            continue
        lim = int(token_limits[b].item()) if has_limits else nodes
        lim = max(1, min(nodes, lim))
        toks_b = tree.tokens[b].tolist()
        pars_b = tree.parents[b].tolist()
        deps_b = tree.depths[b].tolist()
        samp_b = sampled_tokens[b].tolist()
        max_d = max(0, max(deps_b))
        cur = 0
        p_nodes = [0]
        em = []
        for _ in range(max_d):
            if len(p_nodes) >= lim:
                break
            prop = samp_b[cur]
            em.append(prop)
            nxt = None
            for v in range(nodes):
                if pars_b[v] == cur and toks_b[v] == prop:
                    nxt = v
                    break
            if nxt is None:
                break
            p_nodes.append(nxt)
            cur = nxt
        else:
            em.append(samp_b[cur])
        if len(em) < len(p_nodes):
            em.append(samp_b[cur])
        hit_eos_b = False
        if has_eos:
            sl = int(row_slot_ids[b].item())
            if 0 <= sl < capacity:
                ecnt = int(eos_counts[sl].item())
                eset = set(eos_ids[sl, :ecnt].tolist())
                for idx_e, tok_e in enumerate(em):
                    if tok_e in eset:
                        p_nodes = p_nodes[: idx_e + 1]
                        em = em[: idx_e + 1]
                        hit_eos_b = True
                        break
        plen = len(p_nodes)
        path_len[b] = plen
        path_nodes[b, :plen] = torch.tensor(p_nodes, dtype=torch.int32, device=device)
        emitted_tokens[b, :plen] = torch.tensor(em, dtype=torch.int64, device=device)
        path_input_tokens[b, :plen] = torch.tensor([toks_b[n] for n in p_nodes], dtype=torch.int64, device=device)
        terminal_node[b] = p_nodes[-1]
        bonus_tokens[b] = em[-1]
        offered_drafts[b] = min(max_d, max(lim - 1, 0))
        accepted_drafts[b] = plen - 1
        valid[b] = True
        cur_c = p_nodes[-1]
        want_tok = em[-1]
        carry_ok_b = not hit_eos_b
        for m_i in range(1, carry_block):
            nxt_c = -1
            if carry_ok_b and cur_c >= 0:
                for v in range(nodes):
                    if pars_b[v] == cur_c and toks_b[v] == want_tok:
                        nxt_c = v
                        break
            carry_src_rows[b, m_i] = nxt_c
            if nxt_c >= 0:
                cur_c = nxt_c
                want_tok = samp_b[nxt_c]
            else:
                carry_ok_b = False
                cur_c = -1

    if dist_ok_per_node is not None:
        valid = valid & dist_ok_per_node.to(device=device, dtype=torch.bool).view(batch, nodes).all(dim=1)
    elif dist_valid is not None:
        valid = valid & dist_valid.to(device=device, dtype=torch.bool)
    if has_raw_lse:
        raw_lse_c = raw_lse.to(device=device, dtype=torch.float32).reshape(batch, nodes).contiguous()
        path_raw_lse = raw_lse_c.gather(1, path_nodes.clamp(0, nodes - 1).to(torch.int64)).contiguous()
    else:
        raw_lse_c = None

    survival = torch.full((batch, max(nodes - 1, 1)), -1.0, dtype=torch.float32, device=device)
    if nodes > 1:
        pos_s = torch.arange(nodes - 1, device=device)[None, :]
        obs_s = valid[:, None] & (pos_s < offered_drafts[:, None])
        survival = torch.where(obs_s, (pos_s < accepted_drafts[:, None]).to(torch.float32), survival)
    rng_increment = torch.zeros((batch,), dtype=torch.int64, device=device)
    acceptance = SpeculativeAcceptance(
        token_ids=emitted_tokens,
        proposed_count=path_len,
        accepted_drafts=accepted_drafts,
        offered_drafts=offered_drafts,
        valid=valid,
        rng_increment=rng_increment,
        survival=survival if nodes > 1 else torch.empty((batch, 0), dtype=torch.float32, device=device),
    )
    return TreeVerificationResult(
        path_len=path_len,
        path_nodes=path_nodes,
        emitted_tokens=emitted_tokens,
        path_input_tokens=path_input_tokens,
        terminal_node=terminal_node,
        bonus_tokens=bonus_tokens,
        carry_top8_ids=carry_top8_ids,
        carry_top8_probs=carry_top8_probs,
        carry_src_rows=carry_src_rows,
        acceptance=acceptance,
        raw_lse=raw_lse_c,
        path_raw_lse=path_raw_lse,
    )


# ---------------------------------------------------------------------------
# Vocabulary-Parallel Fused Sharded Markov Shortlists (parent_mix_k = 1, 2, 4+)
# ---------------------------------------------------------------------------


@triton.jit
def _vp_markov_precompute_d0_kernel(
    Roots,
    MarkEmbed,
    MarkHead,
    MarkScale,
    OutMk,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    TILE: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
):
    """Precompute depth-0 local Markov logits [B, LOCAL_V] from ``roots`` before draft logits arrive."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    root_tok = tl.minimum(tl.maximum(tl.load(Roots + b).to(tl.int64), 0), VOCAB - 1)
    local_col = (chunk * TILE).to(tl.int32) + tl.arange(0, TILE)
    in_local = local_col < LOCAL_V

    if MARKOV_CHUNK >= RANK:
        col_r = tl.arange(0, MARKOV_CHUNK)
        r_ok = col_r < RANK
        w = tl.load(
            MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
            mask=in_local[:, None] & r_ok[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        e = tl.load(MarkEmbed + root_tok * RANK + col_r, mask=r_ok, other=0.0).to(tl.float32)
        bias = tl.sum(w * e[None, :], axis=1)
    else:
        bias = tl.full((TILE,), 0.0, dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            col_r = r0 + tl.arange(0, MARKOV_CHUNK)
            r_ok = col_r < RANK
            w = tl.load(
                MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
                mask=in_local[:, None] & r_ok[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            e = tl.load(MarkEmbed + root_tok * RANK + col_r, mask=r_ok, other=0.0).to(tl.float32)
            bias += tl.sum(w * e[None, :], axis=1)
    if FP8:
        bias *= tl.load(MarkScale + local_col, mask=in_local, other=0.0).to(tl.float32)
    tl.store(OutMk + b * LOCAL_V + local_col, bias, mask=in_local)


@triton.jit
def _vp_markov_shortlist_tree_reduce_kernel(
    InKeys,
    OutKeys,
    NUM_CHUNKS: tl.constexpr,
    K_PER: tl.constexpr,
    K_PAD: tl.constexpr,
    CHUNKS_PER_GRP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Parallel group top-K reduction over [FAMILIES, NUM_CHUNKS * K_PER] -> [FAMILIES, NUM_GROUPS * K_PER]."""
    fam = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    total_in = NUM_CHUNKS * K_PER
    start = grp * (CHUNKS_PER_GRP * K_PER)
    end = tl.minimum(start + CHUNKS_PER_GRP * K_PER, total_in)
    offs = tl.arange(0, BLOCK_G)
    valid = (start + offs) < end
    keys = tl.load(InKeys + fam * total_in + start + offs, mask=valid, other=-1)
    top_keys = tl.topk(keys, K_PAD, descending=True)
    k_offs = tl.arange(0, K_PAD)
    tl.store(OutKeys + (fam * NUM_GROUPS + grp) * K_PER + k_offs, top_keys, mask=k_offs < K_PER)


@triton.jit
def _vp_markov_shortlist_stage1_kernel(
    BaseLogits,
    VocabOffset,
    PrevTok,
    MarkEmbed,
    MarkHead,
    MarkScale,
    PrecompMk,
    Temperatures,
    OutKeys,
    OutChunkMax,
    OutChunkSum,
    base_batch_stride,
    base_depth_stride,
    depth_idx,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
    HAS_MARKOV: tl.constexpr,
    PRECOMPUTED_MARKOV: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
    PREV_STRIDE: tl.constexpr,
):
    """Fused single-pass sharded base_logits + Markov dot product -> chunk LSE and bitonic top-K keys."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    base_row_ptr = BaseLogits + b * base_batch_stride + (b * 0 + depth_idx) * base_depth_stride
    if HAS_MARKOV and (not PRECOMPUTED_MARKOV):
        prev_tok = tl.minimum(tl.maximum(tl.load(PrevTok + b * PREV_STRIDE).to(tl.int64), 0), VOCAB - 1)
        if MARKOV_CHUNK >= RANK:
            col_r0 = tl.arange(0, MARKOV_CHUNK)
            r_ok0 = col_r0 < RANK
            e_hoisted = tl.load(MarkEmbed + prev_tok * RANK + col_r0, mask=r_ok0, other=0.0).to(tl.float32)
    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP
    safe_t = tl.where(temp > 0.0, temp, 1.0)

    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    chunk_max = tl.full((), -float("inf"), dtype=tl.float32)
    chunk_sum = tl.full((), 0.0, dtype=tl.float32)
    top_keys = tl.full((K_PAD,), -1, dtype=tl.int64)

    for t in tl.static_range(TILES_PER_CHUNK):
        local_col = chunk_base + t * TILE + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        z = tl.load(base_row_ptr + local_col, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_MARKOV:
            if PRECOMPUTED_MARKOV:
                bias = tl.load(PrecompMk + b * LOCAL_V + local_col, mask=valid, other=0.0).to(tl.float32)
            else:
                if MARKOV_CHUNK >= RANK:
                    w = tl.load(
                        MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r0[None, :],
                        mask=valid[:, None] & r_ok0[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    bias = tl.sum(w * e_hoisted[None, :], axis=1)
                else:
                    bias = tl.full((TILE,), 0.0, dtype=tl.float32)
                    for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
                        col_r = r0 + tl.arange(0, MARKOV_CHUNK)
                        r_ok = col_r < RANK
                        w = tl.load(
                            MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
                            mask=valid[:, None] & r_ok[None, :],
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        e = tl.load(MarkEmbed + prev_tok * RANK + col_r, mask=r_ok, other=0.0).to(tl.float32)
                        bias += tl.sum(w * e[None, :], axis=1)
                if FP8:
                    bias *= tl.load(MarkScale + local_col, mask=valid, other=0.0).to(tl.float32)
            z += bias
        z = tl.where(valid, tl.div_rn(z, safe_t), -float("inf"))

        tile_max = tl.max(z, axis=0)
        new_max = tl.maximum(chunk_max, tile_max)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        rescale = tl.where(chunk_max == -float("inf"), 0.0, tl.exp(chunk_max - safe_max))
        chunk_sum = chunk_sum * rescale + tl.sum(tl.where(valid, tl.exp(z - safe_max), 0.0), axis=0)
        chunk_max = new_max

        ord_u32 = f32_u32_to_ord(z.to(tl.uint32, bitcast=True))
        key64 = tl.where(valid, (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64), -1)
        t_top = tl.topk(key64, K_PAD, descending=True)
        if t == 0:
            top_keys = t_top
        else:
            top_keys = tl.topk(tl.join(top_keys, t_top).reshape(2 * K_PAD), K_PAD, descending=True)

    chunk_idx = b * NUM_CHUNKS + chunk
    tl.store(OutKeys + chunk_idx * K + k_offs, top_keys, mask=k_offs < K)
    tl.store(OutChunkMax + chunk_idx, chunk_max)
    tl.store(OutChunkSum + chunk_idx, chunk_sum)


@triton.jit
def _vp_markov_shortlist_stage2_kernel(
    InKeys,
    InChunkMax,
    InChunkSum,
    VocabOffset,
    OutA,
    OutB,
    NextPrev,
    NextPrevLogP,
    depth_idx,
    DEPTH: tl.constexpr,
    TOTAL_CANDS: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    BLOCK_C: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    MIX_K: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    PACK: tl.constexpr,
    PRE_NORMALIZED: tl.constexpr,
):
    """Merge local chunk keys and LSE stats into a gather packet (PACK=True) or final outputs (PACK=False)."""
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_S2)
    keys = tl.load(InKeys + b * TOTAL_CANDS + offs, mask=offs < TOTAL_CANDS, other=-1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    if PRE_NORMALIZED:
        row_max = tl.full((), 0.0, dtype=tl.float32)
        row_sum = tl.full((), 1.0, dtype=tl.float32)
    else:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < NUM_CHUNKS
        c_base = b * NUM_CHUNKS + c_offs
        c_max = tl.load(InChunkMax + c_base, mask=c_mask, other=-float("inf"))
        c_sum = tl.load(InChunkSum + c_base, mask=c_mask, other=0.0)
        row_max = tl.max(c_max, axis=0)
        safe_row_max = tl.where(row_max == -float("inf"), 0.0, row_max)
        row_sum = tl.sum(tl.where(c_mask & (c_max != -float("inf")), c_sum * tl.exp(c_max - safe_row_max), 0.0), axis=0)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    valid_k = k_mask & (top_keys >= 0)
    win_ord = ((top_keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    val_f32 = tl.where(valid_k, _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True), -float("inf"))
    global_id = tl.where(valid_k, (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32) + vocab_off, 0)

    if PACK:
        p_base = b * PACKET_WORDS
        tl.store(OutA + p_base, row_max)
        tl.store(OutA + p_base + 1, row_sum)
        tl.store(OutA + p_base + 2 + k_offs, val_f32, mask=k_mask)
        out_i32 = OutA.to(tl.pointer_type(tl.int32))
        tl.store(out_i32 + p_base + 2 + K + k_offs, global_id, mask=k_mask)
    else:
        if PRE_NORMALIZED:
            final_lp = val_f32
        else:
            row_lse = tl.where(row_max == -float("inf"), -float("inf"), row_max + tl.log(row_sum))
            final_lp = val_f32 - row_lse
        out_base = (b * DEPTH + depth_idx) * K
        tl.store(OutA + out_base + k_offs, final_lp, mask=k_mask)
        tl.store(OutB + out_base + k_offs, global_id.to(tl.int64), mask=k_mask)
        m_mask = k_offs < MIX_K
        tl.store(NextPrev + b * MIX_K + k_offs, global_id.to(tl.int64), mask=m_mask)
        tl.store(NextPrevLogP + b * MIX_K + k_offs, final_lp, mask=m_mask)


@triton.jit
def _vp_markov_shortlist_merge_global_kernel(
    Gathered,
    OutLogP,
    OutIds,
    NextPrev,
    NextPrevLogP,
    depth_idx,
    DEPTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    MIX_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PRE_NORMALIZED: tl.constexpr,
):
    """Combine all-gathered per-rank (max, sum_exp, top-K scores, top-K global IDs) into exact global top-K."""
    b = tl.program_id(0).to(tl.int64)
    if PRE_NORMALIZED:
        g_lse = tl.full((), 0.0, dtype=tl.float32)
    else:
        r_offs = tl.arange(0, RANK_PAD)
        r_mask = r_offs < WORLD
        r_base = (b * WORLD + r_offs) * PACKET_WORDS
        r_max = tl.load(Gathered + r_base, mask=r_mask, other=-float("inf"))
        r_sum = tl.load(Gathered + r_base + 1, mask=r_mask, other=0.0)
        g_max = tl.max(r_max, axis=0)
        safe_g_max = tl.where(g_max == -float("inf"), 0.0, g_max)
        g_sum = tl.sum(tl.where(r_mask & (r_max != -float("inf")), r_sum * tl.exp(r_max - safe_g_max), 0.0), axis=0)
        g_lse = tl.where(g_max == -float("inf"), -float("inf"), g_max + tl.log(g_sum))

    idx = tl.arange(0, BLOCK_M)
    valid = idx < (WORLD * K)
    rk = idx // K
    sl = idx % K
    pkt_base = (b * WORLD + rk.to(tl.int64)) * PACKET_WORDS
    g_i32 = Gathered.to(tl.pointer_type(tl.int32))
    val_u32 = tl.load(g_i32 + pkt_base + 2 + sl, mask=valid, other=0).to(tl.uint32, bitcast=True)
    gid = tl.load(g_i32 + pkt_base + 2 + K + sl, mask=valid, other=0)
    ord_u32 = f32_u32_to_ord(val_u32)
    keys = tl.where(valid, (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - gid).to(tl.int64), -1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    win_ord = ((top_keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    win_val = _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True)
    win_gid = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32)
    final_lp = win_val - g_lse

    out_base = (b * DEPTH + depth_idx) * K
    tl.store(OutLogP + out_base + k_offs, final_lp, mask=k_mask)
    tl.store(OutIds + out_base + k_offs, win_gid.to(tl.int64), mask=k_mask)
    m_mask = k_offs < MIX_K
    tl.store(NextPrev + b * MIX_K + k_offs, win_gid.to(tl.int64), mask=m_mask)
    tl.store(NextPrevLogP + b * MIX_K + k_offs, final_lp, mask=m_mask)


@triton.jit
def _vp_markov_shortlist_mix2_stage1_kernel(
    BaseLogits,
    VocabOffset,
    PrevIds,
    MarkEmbed,
    MarkHead,
    MarkScale,
    Temperatures,
    OutZ0,
    OutZ1,
    OutKeysAll,
    OutChunkStats,
    base_batch_stride,
    base_depth_stride,
    depth_idx,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    K_PER: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Single-weight-load stage1 for parent_mix_k=2 using bitonic top-K over z0, z1, and 0.5*(z0+z1)."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    base_row_ptr = BaseLogits + b * base_batch_stride + (b * 0 + depth_idx) * base_depth_stride
    tok0 = tl.minimum(tl.maximum(tl.load(PrevIds + b * 2).to(tl.int64), 0), VOCAB - 1)
    tok1 = tl.minimum(tl.maximum(tl.load(PrevIds + b * 2 + 1).to(tl.int64), 0), VOCAB - 1)
    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP
    safe_t = tl.where(temp > 0.0, temp, 1.0)

    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    cmax0 = tl.full((), -float("inf"), dtype=tl.float32)
    csum0 = tl.full((), 0.0, dtype=tl.float32)
    cmax1 = tl.full((), -float("inf"), dtype=tl.float32)
    csum1 = tl.full((), 0.0, dtype=tl.float32)
    top0 = tl.full((K_PAD,), -1, dtype=tl.int64)
    top1 = tl.full((K_PAD,), -1, dtype=tl.int64)
    top01 = tl.full((K_PAD,), -1, dtype=tl.int64)

    for t in tl.static_range(TILES_PER_CHUNK):
        local_col = chunk_base + t * TILE + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        base_z = tl.load(base_row_ptr + local_col, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)

        bias0 = tl.full((TILE,), 0.0, dtype=tl.float32)
        bias1 = tl.full((TILE,), 0.0, dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            col_r = r0 + tl.arange(0, MARKOV_CHUNK)
            r_ok = col_r < RANK
            w = tl.load(
                MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
                mask=valid[:, None] & r_ok[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            e0 = tl.load(MarkEmbed + tok0 * RANK + col_r, mask=r_ok, other=0.0).to(tl.float32)
            e1 = tl.load(MarkEmbed + tok1 * RANK + col_r, mask=r_ok, other=0.0).to(tl.float32)
            bias0 += tl.sum(w * e0[None, :], axis=1)
            bias1 += tl.sum(w * e1[None, :], axis=1)
        if FP8:
            sc = tl.load(MarkScale + local_col, mask=valid, other=0.0).to(tl.float32)
            bias0 *= sc
            bias1 *= sc

        z0 = tl.where(valid, tl.div_rn(base_z + bias0, safe_t), -float("inf"))
        z1 = tl.where(valid, tl.div_rn(base_z + bias1, safe_t), -float("inf"))
        z01 = tl.where(valid, 0.5 * (z0 + z1), -float("inf"))
        tl.store(OutZ0 + b * LOCAL_V + local_col, z0, mask=in_local)
        tl.store(OutZ1 + b * LOCAL_V + local_col, z1, mask=in_local)

        tmax0 = tl.max(z0, axis=0)
        nmax0 = tl.maximum(cmax0, tmax0)
        smax0 = tl.where(nmax0 == -float("inf"), 0.0, nmax0)
        rsc0 = tl.where(cmax0 == -float("inf"), 0.0, tl.exp(cmax0 - smax0))
        csum0 = csum0 * rsc0 + tl.sum(tl.where(valid, tl.exp(z0 - smax0), 0.0), axis=0)
        cmax0 = nmax0

        tmax1 = tl.max(z1, axis=0)
        nmax1 = tl.maximum(cmax1, tmax1)
        smax1 = tl.where(nmax1 == -float("inf"), 0.0, nmax1)
        rsc1 = tl.where(cmax1 == -float("inf"), 0.0, tl.exp(cmax1 - smax1))
        csum1 = csum1 * rsc1 + tl.sum(tl.where(valid, tl.exp(z1 - smax1), 0.0), axis=0)
        cmax1 = nmax1

        ord0 = f32_u32_to_ord(z0.to(tl.uint32, bitcast=True))
        key0 = tl.where(valid, (ord0.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64), -1)
        ord1 = f32_u32_to_ord(z1.to(tl.uint32, bitcast=True))
        key1 = tl.where(valid, (ord1.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64), -1)
        ord01 = f32_u32_to_ord(z01.to(tl.uint32, bitcast=True))
        key01 = tl.where(valid, (ord01.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64), -1)

        t0 = tl.topk(key0, K_PAD, descending=True)
        t1 = tl.topk(key1, K_PAD, descending=True)
        t01 = tl.topk(key01, K_PAD, descending=True)
        if t == 0:
            top0 = t0
            top1 = t1
            top01 = t01
        else:
            top0 = tl.topk(tl.join(top0, t0).reshape(2 * K_PAD), K_PAD, descending=True)
            top1 = tl.topk(tl.join(top1, t1).reshape(2 * K_PAD), K_PAD, descending=True)
            top01 = tl.topk(tl.join(top01, t01).reshape(2 * K_PAD), K_PAD, descending=True)

    total_per = NUM_CHUNKS * K_PER
    km = k_offs < K_PER
    tl.store(OutKeysAll + (b * 3 + 0) * total_per + chunk * K_PER + k_offs, top0, mask=km)
    tl.store(OutKeysAll + (b * 3 + 1) * total_per + chunk * K_PER + k_offs, top1, mask=km)
    tl.store(OutKeysAll + (b * 3 + 2) * total_per + chunk * K_PER + k_offs, top01, mask=km)
    s_base = (b * NUM_CHUNKS + chunk) * 4
    tl.store(OutChunkStats + s_base, cmax0)
    tl.store(OutChunkStats + s_base + 1, csum0)
    tl.store(OutChunkStats + s_base + 2, cmax1)
    tl.store(OutChunkStats + s_base + 3, csum1)


@triton.jit
def _vp_markov_shortlist_mix2_stage2_pack_kernel(
    InKeysAll,
    InChunkStats,
    Z0,
    Z1,
    VocabOffset,
    Packet,
    LOCAL_V: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    K_PER: tl.constexpr,
    K_PAD: tl.constexpr,
    TOTAL_PER: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    N_CAND: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
):
    """Pack exact local (max0, sum0, max1, sum1) and deduplicated union of top(z0), top(z1), top((z0+z1)/2)."""
    b = tl.program_id(0).to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < NUM_CHUNKS
    cs_base = (b * NUM_CHUNKS + c_offs) * 4
    cm0 = tl.load(InChunkStats + cs_base, mask=c_mask, other=-float("inf"))
    cs0 = tl.load(InChunkStats + cs_base + 1, mask=c_mask, other=0.0)
    cm1 = tl.load(InChunkStats + cs_base + 2, mask=c_mask, other=-float("inf"))
    cs1 = tl.load(InChunkStats + cs_base + 3, mask=c_mask, other=0.0)

    rmax0 = tl.max(cm0, axis=0)
    srmax0 = tl.where(rmax0 == -float("inf"), 0.0, rmax0)
    rsum0 = tl.sum(tl.where(c_mask & (cm0 != -float("inf")), cs0 * tl.exp(cm0 - srmax0), 0.0), axis=0)
    rmax1 = tl.max(cm1, axis=0)
    srmax1 = tl.where(rmax1 == -float("inf"), 0.0, rmax1)
    rsum1 = tl.sum(tl.where(c_mask & (cm1 != -float("inf")), cs1 * tl.exp(cm1 - srmax1), 0.0), axis=0)

    o0 = tl.arange(0, BLOCK_S2)
    om = o0 < TOTAL_PER
    top0 = tl.topk(tl.load(InKeysAll + (b * 3 + 0) * TOTAL_PER + o0, mask=om, other=-1), K_PAD, descending=True)
    top1 = tl.topk(tl.load(InKeysAll + (b * 3 + 1) * TOTAL_PER + o0, mask=om, other=-1), K_PAD, descending=True)
    top01 = tl.topk(tl.load(InKeysAll + (b * 3 + 2) * TOTAL_PER + o0, mask=om, other=-1), K_PAD, descending=True)

    k_idx = tl.arange(0, K_PAD)
    km = k_idx < K_PER

    lid0 = tl.where(km & (top0 >= 0), (0x7FFFFFFF - (top0 & 0x7FFFFFFF)).to(tl.int32), -1)
    lid1_raw = tl.where(km & (top1 >= 0), (0x7FFFFFFF - (top1 & 0x7FFFFFFF)).to(tl.int32), -1)
    dup1 = tl.sum(((lid1_raw[:, None] == lid0[None, :]) & (lid0[None, :] >= 0)).to(tl.int32), axis=1) > 0
    lid1 = tl.where(dup1, -1, lid1_raw)

    lid01_raw = tl.where(km & (top01 >= 0), (0x7FFFFFFF - (top01 & 0x7FFFFFFF)).to(tl.int32), -1)
    dup01 = (
        tl.sum(((lid01_raw[:, None] == lid0[None, :]) & (lid0[None, :] >= 0)).to(tl.int32), axis=1)
        + tl.sum(((lid01_raw[:, None] == lid1[None, :]) & (lid1[None, :] >= 0)).to(tl.int32), axis=1)
    ) > 0
    lid01 = tl.where(dup01, -1, lid01_raw)

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    p_base = b * PACKET_WORDS
    pkt_i32 = Packet.to(tl.pointer_type(tl.int32))
    tl.store(Packet + p_base, rmax0)
    tl.store(Packet + p_base + 1, rsum0)
    tl.store(Packet + p_base + 2, rmax1)
    tl.store(Packet + p_base + 3, rsum1)

    z0_ptr = Z0 + b * LOCAL_V
    z1_ptr = Z1 + b * LOCAL_V

    ok0 = km & (lid0 >= 0)
    safe0 = tl.maximum(lid0, 0)
    tl.store(pkt_i32 + p_base + 4 + k_idx, tl.where(ok0, lid0 + vocab_off, -1), mask=km)
    tl.store(Packet + p_base + 4 + N_CAND + k_idx, tl.load(z0_ptr + safe0, mask=ok0, other=-float("inf")), mask=km)
    tl.store(Packet + p_base + 4 + 2 * N_CAND + k_idx, tl.load(z1_ptr + safe0, mask=ok0, other=-float("inf")), mask=km)

    ok1 = km & (lid1 >= 0)
    safe1 = tl.maximum(lid1, 0)
    tl.store(pkt_i32 + p_base + 4 + K_PER + k_idx, tl.where(ok1, lid1 + vocab_off, -1), mask=km)
    tl.store(Packet + p_base + 4 + N_CAND + K_PER + k_idx, tl.load(z0_ptr + safe1, mask=ok1, other=-float("inf")), mask=km)
    tl.store(Packet + p_base + 4 + 2 * N_CAND + K_PER + k_idx, tl.load(z1_ptr + safe1, mask=ok1, other=-float("inf")), mask=km)

    ok01 = km & (lid01 >= 0)
    safe01 = tl.maximum(lid01, 0)
    tl.store(pkt_i32 + p_base + 4 + 2 * K_PER + k_idx, tl.where(ok01, lid01 + vocab_off, -1), mask=km)
    tl.store(Packet + p_base + 4 + N_CAND + 2 * K_PER + k_idx, tl.load(z0_ptr + safe01, mask=ok01, other=-float("inf")), mask=km)
    tl.store(Packet + p_base + 4 + 2 * N_CAND + 2 * K_PER + k_idx, tl.load(z1_ptr + safe01, mask=ok01, other=-float("inf")), mask=km)


@triton.jit
def _vp_markov_shortlist_mix2_merge_global_kernel(
    Gathered,
    PrevLogP,
    OutLogP,
    OutIds,
    NextPrev,
    NextPrevLogP,
    depth_idx,
    DEPTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    N_CAND: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Combine all-gathered per-rank exact LSE_0/LSE_1 and union candidates into exact global mix2 top-K."""
    b = tl.program_id(0).to(tl.int64)
    lp0 = tl.load(PrevLogP + b * 2).to(tl.float32)
    lp1 = tl.load(PrevLogP + b * 2 + 1).to(tl.float32)
    mx_w = tl.maximum(lp0, lp1)
    ew0 = tl.exp(lp0 - mx_w)
    ew1 = tl.exp(lp1 - mx_w)
    inv_w = 1.0 / (ew0 + ew1)
    w0 = ew0 * inv_w
    w1 = ew1 * inv_w

    r_offs = tl.arange(0, RANK_PAD)
    r_mask = r_offs < WORLD
    r_base = (b * WORLD + r_offs) * PACKET_WORDS
    rm0 = tl.load(Gathered + r_base, mask=r_mask, other=-float("inf"))
    rs0 = tl.load(Gathered + r_base + 1, mask=r_mask, other=0.0)
    rm1 = tl.load(Gathered + r_base + 2, mask=r_mask, other=-float("inf"))
    rs1 = tl.load(Gathered + r_base + 3, mask=r_mask, other=0.0)

    gm0 = tl.max(rm0, axis=0)
    sgm0 = tl.where(gm0 == -float("inf"), 0.0, gm0)
    gs0 = tl.sum(tl.where(r_mask & (rm0 != -float("inf")), rs0 * tl.exp(rm0 - sgm0), 0.0), axis=0)
    lse0 = tl.where(gm0 == -float("inf"), -float("inf"), gm0 + tl.log(gs0))

    gm1 = tl.max(rm1, axis=0)
    sgm1 = tl.where(gm1 == -float("inf"), 0.0, gm1)
    gs1 = tl.sum(tl.where(r_mask & (rm1 != -float("inf")), rs1 * tl.exp(rm1 - sgm1), 0.0), axis=0)
    lse1 = tl.where(gm1 == -float("inf"), -float("inf"), gm1 + tl.log(gs1))

    idx = tl.arange(0, BLOCK_M)
    valid = idx < (WORLD * N_CAND)
    rk = idx // N_CAND
    sl = idx % N_CAND
    pkt_base = (b * WORLD + rk.to(tl.int64)) * PACKET_WORDS
    g_i32 = Gathered.to(tl.pointer_type(tl.int32))
    gid = tl.load(g_i32 + pkt_base + 4 + sl, mask=valid, other=-1)
    z0 = tl.load(Gathered + pkt_base + 4 + N_CAND + sl, mask=valid, other=-float("inf"))
    z1 = tl.load(Gathered + pkt_base + 4 + 2 * N_CAND + sl, mask=valid, other=-float("inf"))
    ok = valid & (gid >= 0)

    p0 = tl.where(ok & (z0 > -float("inf")), tl.exp(z0 - lse0), 0.0)
    p1 = tl.where(ok & (z1 > -float("inf")), tl.exp(z1 - lse1), 0.0)
    lp_mix = tl.where(ok, tl.log(tl.maximum(w0 * p0 + w1 * p1, 1e-30)), -float("inf"))
    ord_u32 = f32_u32_to_ord(lp_mix.to(tl.uint32, bitcast=True))
    keys = tl.where(ok, (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - gid).to(tl.int64), -1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K
    win_ord = ((top_keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    win_lp = _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True)
    win_gid = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32)

    out_base = (b * DEPTH + depth_idx) * K
    tl.store(OutLogP + out_base + k_offs, win_lp, mask=k_mask)
    tl.store(OutIds + out_base + k_offs, win_gid.to(tl.int64), mask=k_mask)
    m_mask = k_offs < 2
    tl.store(NextPrev + b * 2 + k_offs, win_gid.to(tl.int64), mask=m_mask)
    tl.store(NextPrevLogP + b * 2 + k_offs, win_lp, mask=m_mask)


@triton.jit
def _vp_markov_shortlist_mixM_stage1_kernel(
    BaseLogits,
    VocabOffset,
    PrevIds,
    MarkEmbed,
    MarkHead,
    MarkScale,
    Temperatures,
    OutZM,
    OutChunkMax,
    OutChunkSum,
    base_batch_stride,
    base_depth_stride,
    depth_idx,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    MIX_K: tl.constexpr,
    MIX_DOT_N: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
    FP8: tl.constexpr,
    RANK: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Single-weight-load stage1 for general parent_mix_k=M emitting L2-resident z_m and chunk LSE stats."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    base_row_ptr = BaseLogits + b * base_batch_stride + (b * 0 + depth_idx) * base_depth_stride
    if HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP
    safe_t = tl.where(temp > 0.0, temp, 1.0)

    offs = tl.arange(0, TILE)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    m_offs = tl.arange(0, MIX_DOT_N)
    m_mask = m_offs < MIX_K
    toks_m = tl.minimum(
        tl.maximum(tl.load(PrevIds + b * MIX_K + m_offs, mask=m_mask, other=0).to(tl.int64), 0),
        VOCAB - 1,
    )
    cmax = tl.full((MIX_DOT_N,), -float("inf"), dtype=tl.float32)
    csum = tl.full((MIX_DOT_N,), 0.0, dtype=tl.float32)

    for t in range(TILES_PER_CHUNK):
        local_col = chunk_base + t * TILE + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        base_z = tl.load(base_row_ptr + local_col, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if FP8:
            sc = tl.load(MarkScale + local_col, mask=valid, other=0.0).to(tl.float32)

        bias_mat = tl.zeros((TILE, MIX_DOT_N), dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            col_r = r0 + tl.arange(0, MARKOV_CHUNK)
            r_ok = col_r < RANK
            w = tl.load(
                MarkHead + local_col[:, None].to(tl.int64) * RANK + col_r[None, :],
                mask=valid[:, None] & r_ok[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            e_mat = tl.load(
                MarkEmbed + toks_m[:, None] * RANK + col_r[None, :],
                mask=m_mask[:, None] & r_ok[None, :],
                other=0.0,
            ).to(tl.float32)
            bias_mat += tl.dot(w, tl.trans(e_mat), allow_tf32=False)
        if FP8:
            bias_mat *= sc[:, None]

        z_mat = tl.where(valid[:, None] & m_mask[None, :], tl.div_rn(base_z[:, None] + bias_mat, safe_t), -float("inf"))
        tl.store(
            OutZM + (b * MIX_K + m_offs[None, :].to(tl.int64)) * LOCAL_V + local_col[:, None],
            z_mat,
            mask=in_local[:, None] & m_mask[None, :],
        )
        tmax = tl.max(z_mat, axis=0)
        nmax = tl.maximum(cmax, tmax)
        smax = tl.where(nmax == -float("inf"), 0.0, nmax)
        rsc = tl.where(cmax == -float("inf"), 0.0, tl.exp(cmax - smax))
        csum = csum * rsc + tl.sum(tl.where(valid[:, None] & m_mask[None, :], tl.exp(z_mat - smax[None, :]), 0.0), axis=0)
        cmax = nmax

    tl.store(OutChunkMax + (b * MIX_K + m_offs.to(tl.int64)) * NUM_CHUNKS + chunk, cmax, mask=m_mask)
    tl.store(OutChunkSum + (b * MIX_K + m_offs.to(tl.int64)) * NUM_CHUNKS + chunk, csum, mask=m_mask)


@triton.jit
def _vp_markov_shortlist_mixM_lse_local_kernel(
    InChunkMax,
    InChunkSum,
    OutBuf,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    MIX_K: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    PACK: tl.constexpr,
):
    """Reduce chunk LSE stats per parent component into either an AllGather packet or global LSE."""
    bm = tl.program_id(0).to(tl.int64)
    b = bm // MIX_K
    m = bm % MIX_K
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < NUM_CHUNKS
    c_base = bm * NUM_CHUNKS + c_offs
    cm = tl.load(InChunkMax + c_base, mask=c_mask, other=-float("inf"))
    cs = tl.load(InChunkSum + c_base, mask=c_mask, other=0.0)
    rmax = tl.max(cm, axis=0)
    srmax = tl.where(rmax == -float("inf"), 0.0, rmax)
    rsum = tl.sum(tl.where(c_mask & (cm != -float("inf")), cs * tl.exp(cm - srmax), 0.0), axis=0)
    if PACK:
        tl.store(OutBuf + b * PACKET_WORDS + 2 * m, rmax)
        tl.store(OutBuf + b * PACKET_WORDS + 2 * m + 1, rsum)
    else:
        lse = tl.where(rmax == -float("inf"), -float("inf"), rmax + tl.log(rsum))
        tl.store(OutBuf + bm, lse)


@triton.jit
def _vp_markov_shortlist_mixM_lse_global_kernel(
    Gathered,
    OutGlobalLse,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    MIX_K: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
):
    """Reduce all-gathered per-rank (max_m, sum_m) into exact global LSE_m."""
    bm = tl.program_id(0).to(tl.int64)
    b = bm // MIX_K
    m = bm % MIX_K
    r_offs = tl.arange(0, RANK_PAD)
    r_mask = r_offs < WORLD
    r_base = (b * WORLD + r_offs) * PACKET_WORDS + 2 * m
    rm = tl.load(Gathered + r_base, mask=r_mask, other=-float("inf"))
    rs = tl.load(Gathered + r_base + 1, mask=r_mask, other=0.0)
    gm = tl.max(rm, axis=0)
    sgm = tl.where(gm == -float("inf"), 0.0, gm)
    gs = tl.sum(tl.where(r_mask & (rm != -float("inf")), rs * tl.exp(rm - sgm), 0.0), axis=0)
    lse = tl.where(gm == -float("inf"), -float("inf"), gm + tl.log(gs))
    tl.store(OutGlobalLse + bm, lse)


@triton.jit
def _vp_markov_shortlist_mixM_l2_topk_kernel(
    ZM,
    GlobalLse,
    PrevLogP,
    VocabOffset,
    OutKeys,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    MIX_K: tl.constexpr,
    MIX_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NOISE_TOKEN_ID: tl.constexpr,
):
    """L2-only exact probability-space mixture over z_m [B, MIX_K, LOCAL_V] -> chunk top-K keys."""
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    vocab_off = tl.load(VocabOffset).to(tl.int32)

    m_offs = tl.arange(0, MIX_PAD)
    m_mask = m_offs < MIX_K
    plp = tl.load(PrevLogP + b * MIX_K + m_offs, mask=m_mask, other=-float("inf")).to(tl.float32)
    mx_p = tl.max(plp, axis=0)
    ew = tl.where(m_mask, tl.exp(plp - mx_p), 0.0)
    w_m = ew / tl.maximum(tl.sum(ew, axis=0), 1e-30)
    lse_m = tl.load(GlobalLse + b * MIX_K + m_offs, mask=m_mask, other=0.0).to(tl.float32)

    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)
    chunk_base = (chunk * (TILES_PER_CHUNK * TILE)).to(tl.int32)
    top_keys = tl.full((K_PAD,), -1, dtype=tl.int64)

    for t in tl.static_range(TILES_PER_CHUNK):
        local_col = chunk_base + t * TILE + offs
        in_local = local_col < LOCAL_V
        global_id = vocab_off + local_col
        valid = in_local & (global_id < VOCAB) & (global_id != NOISE_TOKEN_ID)
        zm = tl.load(
            ZM + (b * MIX_K + m_offs[None, :].to(tl.int64)) * LOCAL_V + local_col[:, None],
            mask=valid[:, None] & m_mask[None, :],
            other=-float("inf"),
        ).to(tl.float32)
        pm = tl.where(valid[:, None] & m_mask[None, :] & (zm > -float("inf")), tl.exp(zm - lse_m[None, :]), 0.0)
        mix_p = tl.sum(pm * w_m[None, :], axis=1)
        lp_mix = tl.where(valid, tl.log(tl.maximum(mix_p, 1e-30)), -float("inf"))

        ord_u32 = f32_u32_to_ord(lp_mix.to(tl.uint32, bitcast=True))
        key64 = tl.where(valid, (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - local_col).to(tl.int64), -1)
        t_top = tl.topk(key64, K_PAD, descending=True)
        if t == 0:
            top_keys = t_top
        else:
            top_keys = tl.topk(tl.join(top_keys, t_top).reshape(2 * K_PAD), K_PAD, descending=True)

    chunk_idx = b * NUM_CHUNKS + chunk
    tl.store(OutKeys + chunk_idx * K + k_offs, top_keys, mask=k_offs < K)


class PreparedVPMarkovShortlists:
    """Vocabulary-parallel fused sharded Markov shortlist builder supporting ``parent_mix_k >= 1``.

    Eliminates full-vocabulary draft logit AllGathers and replicated full-vocabulary Markov
    projections by fusing ``base_logits_shard + sharded_markov_head(prev_tokens)`` against a
    single HBM load of the sharded Markov head per depth:

    - ``parent_mix_k = 1``: single-pass top-K with one compact AllGather per depth.
    - ``parent_mix_k = 2`` (default): probability-space marginal mixture over top-2 parents from
      depth ``d - 1`` computed in registers against the single sharded ``markov_head`` load,
      exchanging exact local ``(max, sum_exp)`` and candidate tuples within the same single
      256-word AllGather packet (zero extra collectives or HBM weight reads).
    - ``parent_mix_k >= 3`` (for example, ``parent_mix_k = 4``): single-weight-load L2-resident
      exact probability-space marginal mixture across all ``parent_mix_k`` parents.
    """

    def __init__(
        self,
        *,
        batch: int,
        depth: int,
        local_vocab: int,
        vocab_size: int,
        top_k: int,
        start: int,
        world_size: int,
        device: torch.device | str,
        markov_embed: torch.Tensor | None = None,
        markov_head=None,
        noise_token_id: int = DSPARK_NOISE_TOKEN_ID,
        parent_mix_k: int = 2,
        exact_two_pass: bool = False,
        runtime=None,
        session=None,
        coordinator=None,
        name: str = "vp_markov_shortlist",
        gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        shared_gather=None,
    ) -> None:
        dev = torch.device(device)
        self.batch = int(batch)
        self.depth = int(depth)
        self.local_vocab = int(local_vocab)
        self.vocab_size = int(vocab_size)
        self.top_k = int(top_k)
        self.world_size = int(world_size)
        self.noise_token_id = int(noise_token_id)
        self.packet_words = _VP_SHORTLIST_PACKET_WORDS
        if 2 + 2 * self.top_k > self.packet_words:
            raise ValueError(f"top_k={self.top_k} exceeds VP shortlist packet capacity ({self.packet_words} words)")
        self.vocab_offset = persistent_copy(torch.tensor([int(start)], dtype=torch.int32, device=dev))
        record_numeric_tensor(self.vocab_offset)

        self.has_markov = markov_embed is not None and markov_head is not None
        self.parent_mix_k = min(max(1, int(parent_mix_k)), self.top_k) if self.has_markov else 1
        self.exact_two_pass = bool(exact_two_pass)
        if self.has_markov:
            self.markov_embed = markov_embed
            if isinstance(markov_head, RowScaledFP8MarkovWeight):
                self.fp8 = True
                self.markov_values = markov_head.values
                self.markov_scale = markov_head.scale
                self.rank = int(markov_head.in_features)
                head_rows = int(markov_head.out_features)
            elif isinstance(markov_head, torch.Tensor):
                self.fp8 = False
                self.markov_values = markov_head
                self.markov_scale = None
                self.rank = int(markov_head.shape[1])
                head_rows = int(markov_head.shape[0])
            else:
                raise TypeError(f"Unsupported sharded markov_head type: {type(markov_head).__name__}")
            if head_rows != self.local_vocab:
                raise ValueError(
                    f"Sharded markov_head rows ({head_rows}) must match local_vocab ({self.local_vocab})"
                )
        else:
            self.markov_embed = self.markov_values = self.markov_scale = None
            self.fp8 = False
            self.rank = 64

        max_mix2_per = (self.packet_words - 4) // 9
        self._use_mix2_single_gather = bool(
            self.has_markov
            and self.parent_mix_k == 2
            and self.world_size > 1
            and (not self.exact_two_pass)
            and (self.top_k <= max_mix2_per)
        )
        if self._use_mix2_single_gather:
            self.mix2_k_per = max_mix2_per
            self.mix2_k_pad = max(16, triton.next_power_of_2(self.mix2_k_per))
            self.mix2_n_cand = 3 * self.mix2_k_per
            self.mix2_block_m = max(32, triton.next_power_of_2(self.world_size * self.mix2_n_cand))
        else:
            self.mix2_k_per = self.mix2_k_pad = self.mix2_n_cand = self.mix2_block_m = 0

        self.tile = 128
        self.tiles_per_chunk = 1 if self.local_vocab <= 65536 else 2
        self.num_chunks = triton.cdiv(self.local_vocab, self.tile * self.tiles_per_chunk)
        self.k_pad = max(2, triton.next_power_of_2(self.top_k))
        self.total_cands = self.num_chunks * self.top_k
        self._use_tree_s2 = self.total_cands > 512
        if self._use_tree_s2:
            self.s2_chunks_per_grp = max(2, 512 // self.top_k)
            self.s2_num_groups = triton.cdiv(self.num_chunks, self.s2_chunks_per_grp)
            self.s2_block_g = max(32, self.k_pad, triton.next_power_of_2(self.s2_chunks_per_grp * self.top_k))
            self.s2_reduced_cands = self.s2_num_groups * self.top_k
        else:
            self.s2_chunks_per_grp = self.num_chunks
            self.s2_num_groups = 1
            self.s2_block_g = 32
            self.s2_reduced_cands = self.total_cands
        self.block_s2 = max(32, self.k_pad, triton.next_power_of_2(self.s2_reduced_cands))
        self.block_c = max(16, triton.next_power_of_2(self.num_chunks))
        self.rank_pad = max(2, triton.next_power_of_2(self.world_size))
        self.block_m = max(32, self.k_pad, triton.next_power_of_2(self.world_size * self.top_k))
        self.markov_chunk = min(32, max(16, triton.next_power_of_2(self.rank)))
        self.mix_pad = max(2, triton.next_power_of_2(self.parent_mix_k))
        if self._use_mix2_single_gather:
            self.mix2_total_per = self.num_chunks * self.mix2_k_per
            self._use_mix2_tree = self.mix2_total_per > 512
            if self._use_mix2_tree:
                self.mix2_chunks_per_grp = max(2, 512 // self.mix2_k_per)
                self.mix2_num_groups = triton.cdiv(self.num_chunks, self.mix2_chunks_per_grp)
                self.mix2_block_g = max(32, self.mix2_k_pad, triton.next_power_of_2(self.mix2_chunks_per_grp * self.mix2_k_per))
                self.mix2_reduced_per = self.mix2_num_groups * self.mix2_k_per
            else:
                self.mix2_chunks_per_grp = self.num_chunks
                self.mix2_num_groups = 1
                self.mix2_block_g = 32
                self.mix2_reduced_per = self.mix2_total_per
            self.mix2_block_s2 = max(32, self.mix2_k_pad, triton.next_power_of_2(self.mix2_reduced_per))
        else:
            self.mix2_total_per = self.mix2_chunks_per_grp = self.mix2_num_groups = 0
            self.mix2_block_g = self.mix2_reduced_per = self.mix2_block_s2 = 0
            self._use_mix2_tree = False

        self._use_gather_fn = gather_fn is not None
        self._gather_fn = gather_fn
        self.gather = None
        if self.world_size > 1 and not self._use_gather_fn:
            if shared_gather is not None:
                self.gather = shared_gather
            else:
                if runtime is None:
                    raise ValueError("PreparedVPMarkovShortlists requires runtime when world_size > 1")
                from .collectives import PreparedAllGather

                pkt_ex = torch.zeros((self.batch, self.packet_words), dtype=torch.float32, device=dev)
                out_ex = torch.zeros((self.batch, self.world_size * self.packet_words), dtype=torch.float32, device=dev)
                self.gather = PreparedAllGather(
                    pkt_ex,
                    out_ex,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name}.gather",
                ).functional(session=session)

    def precompute_markov_d0(
        self,
        roots: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Precompute depth-0 local Markov logits ``[B, LOCAL_V]`` FP32 from ``roots``."""
        if not self.has_markov or self.markov_embed is None or self.markov_values is None:
            return None
        roots64 = roots.to(device=self.vocab_offset.device, dtype=torch.int64).reshape(self.batch).contiguous()
        dst = (
            torch.empty((self.batch, self.local_vocab), dtype=torch.float32, device=roots64.device)
            if out is None
            else out
        )
        tile = 128
        num_chunks = triton.cdiv(self.local_vocab, tile)
        scale_arg = self.markov_scale if (self.fp8 and self.markov_scale is not None) else dst
        torch.library.wrap_triton(_vp_markov_precompute_d0_kernel)[(self.batch, num_chunks)](
            roots64,
            self.markov_embed,
            self.markov_values,
            scale_arg,
            dst,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            TILE=tile,
            FP8=self.fp8,
            RANK=self.rank,
            MARKOV_CHUNK=self.markov_chunk,
            num_warps=4,
        )
        return dst

    def _allocate_state(self, depth: int, device: torch.device) -> dict[str, torch.Tensor | None]:
        batch = self.batch
        mix_k = self.parent_mix_k
        state: dict[str, torch.Tensor | None] = {
            "out_lp": torch.empty((batch, depth, self.top_k), dtype=torch.float32, device=device),
            "out_ids": torch.empty((batch, depth, self.top_k), dtype=torch.int64, device=device),
            "stage1_keys": torch.empty((batch, self.total_cands), dtype=torch.int64, device=device),
            "stage1_keys_red": (
                torch.empty((batch, self.s2_reduced_cands), dtype=torch.int64, device=device)
                if self._use_tree_s2
                else None
            ),
            "stage1_max": torch.empty((batch, self.num_chunks), dtype=torch.float32, device=device),
            "stage1_sum": torch.empty((batch, self.num_chunks), dtype=torch.float32, device=device),
            "packet": (
                torch.empty((batch, self.packet_words), dtype=torch.float32, device=device)
                if self.world_size > 1
                else None
            ),
            "next_prev": torch.empty((batch, mix_k), dtype=torch.int64, device=device),
            "next_prev_lp": torch.empty((batch, mix_k), dtype=torch.float32, device=device),
        }
        if self._use_mix2_single_gather and depth > 1:
            state["z0"] = torch.empty((batch, self.local_vocab), dtype=torch.float32, device=device)
            state["z1"] = torch.empty((batch, self.local_vocab), dtype=torch.float32, device=device)
            state["mix2_keys_all"] = torch.empty((batch * 3, self.mix2_total_per), dtype=torch.int64, device=device)
            state["mix2_keys_red"] = (
                torch.empty((batch * 3, self.mix2_reduced_per), dtype=torch.int64, device=device)
                if self._use_mix2_tree
                else None
            )
            state["mix2_stats"] = torch.empty((batch, self.num_chunks, 4), dtype=torch.float32, device=device)
        elif mix_k > 1 and depth > 1:
            state["zm"] = torch.empty((batch, mix_k, self.local_vocab), dtype=torch.float32, device=device)
            state["mixm_max"] = torch.empty((batch, mix_k, self.num_chunks), dtype=torch.float32, device=device)
            state["mixm_sum"] = torch.empty((batch, mix_k, self.num_chunks), dtype=torch.float32, device=device)
            state["global_lse"] = torch.empty((batch, mix_k), dtype=torch.float32, device=device)
        return state

    def _run_depth(
        self,
        d: int,
        depth: int,
        base_logits_shard: torch.Tensor,
        roots64: torch.Tensor,
        *,
        state: dict[str, torch.Tensor | None],
        has_temps: bool,
        temps_t: torch.Tensor,
        fixed_temp: float,
        precomputed_markov_d0: torch.Tensor | None,
    ) -> None:
        batch = self.batch
        out_lp = state["out_lp"]
        out_ids = state["out_ids"]
        stage1_keys = state["stage1_keys"]
        stage1_max = state["stage1_max"]
        stage1_sum = state["stage1_sum"]
        packet = state["packet"]
        next_prev = state["next_prev"]
        next_prev_lp = state["next_prev_lp"]
        assert (
            out_lp is not None
            and out_ids is not None
            and stage1_keys is not None
            and stage1_max is not None
            and stage1_sum is not None
            and next_prev is not None
            and next_prev_lp is not None
        )

        mk_embed = self.markov_embed if self.has_markov else base_logits_shard
        mk_vals = self.markov_values if self.has_markov else base_logits_shard
        mk_scale = self.markov_scale if (self.has_markov and self.fp8) else stage1_max
        s2_warps = 2 if self.block_s2 <= 256 else (4 if self.block_s2 <= 1024 else 8)
        m_warps = 2 if self.block_m <= 256 else 4

        use_single_parent = (d == 0) or (self.parent_mix_k == 1) or (not self.has_markov)
        if use_single_parent:
            prev_arg = roots64 if d == 0 else next_prev
            prev_stride = 1 if d == 0 else self.parent_mix_k
            use_precomp = bool(d == 0 and self.has_markov and precomputed_markov_d0 is not None)
            precomp_arg = precomputed_markov_d0.contiguous() if use_precomp else stage1_max
            torch.library.wrap_triton(_vp_markov_shortlist_stage1_kernel)[(batch, self.num_chunks)](
                base_logits_shard,
                self.vocab_offset,
                prev_arg,
                mk_embed,
                mk_vals,
                mk_scale,
                precomp_arg,
                temps_t,
                stage1_keys,
                stage1_max,
                stage1_sum,
                base_logits_shard.stride(0),
                base_logits_shard.stride(1),
                d,
                LOCAL_V=self.local_vocab,
                VOCAB=self.vocab_size,
                K=self.top_k,
                K_PAD=self.k_pad,
                TILE=self.tile,
                TILES_PER_CHUNK=self.tiles_per_chunk,
                NUM_CHUNKS=self.num_chunks,
                NOISE_TOKEN_ID=self.noise_token_id,
                HAS_MARKOV=self.has_markov,
                PRECOMPUTED_MARKOV=use_precomp,
                FP8=self.fp8,
                RANK=self.rank,
                MARKOV_CHUNK=self.markov_chunk,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                PREV_STRIDE=prev_stride,
                num_warps=4,
            )
            if self._use_tree_s2:
                s2_keys_in = state["stage1_keys_red"]
                assert s2_keys_in is not None
                torch.library.wrap_triton(_vp_markov_shortlist_tree_reduce_kernel)[(batch, self.s2_num_groups)](
                    stage1_keys,
                    s2_keys_in,
                    NUM_CHUNKS=self.num_chunks,
                    K_PER=self.top_k,
                    K_PAD=self.k_pad,
                    CHUNKS_PER_GRP=self.s2_chunks_per_grp,
                    NUM_GROUPS=self.s2_num_groups,
                    BLOCK_G=self.s2_block_g,
                    num_warps=4 if self.s2_block_g >= 512 else 2,
                )
            else:
                s2_keys_in = stage1_keys
            if self.world_size == 1:
                torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                    s2_keys_in,
                    stage1_max,
                    stage1_sum,
                    self.vocab_offset,
                    out_lp,
                    out_ids,
                    next_prev,
                    next_prev_lp,
                    d,
                    DEPTH=depth,
                    TOTAL_CANDS=self.s2_reduced_cands,
                    NUM_CHUNKS=self.num_chunks,
                    BLOCK_S2=self.block_s2,
                    BLOCK_C=self.block_c,
                    K=self.top_k,
                    K_PAD=self.k_pad,
                    MIX_K=self.parent_mix_k,
                    PACKET_WORDS=self.packet_words,
                    PACK=False,
                    PRE_NORMALIZED=False,
                    num_warps=s2_warps,
                )
            else:
                assert packet is not None
                torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                    s2_keys_in,
                    stage1_max,
                    stage1_sum,
                    self.vocab_offset,
                    packet,
                    out_ids,
                    next_prev,
                    next_prev_lp,
                    d,
                    DEPTH=depth,
                    TOTAL_CANDS=self.s2_reduced_cands,
                    NUM_CHUNKS=self.num_chunks,
                    BLOCK_S2=self.block_s2,
                    BLOCK_C=self.block_c,
                    K=self.top_k,
                    K_PAD=self.k_pad,
                    MIX_K=self.parent_mix_k,
                    PACKET_WORDS=self.packet_words,
                    PACK=True,
                    PRE_NORMALIZED=False,
                    num_warps=s2_warps,
                )
                gathered = self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
                torch.library.wrap_triton(_vp_markov_shortlist_merge_global_kernel)[(batch,)](
                    gathered,
                    out_lp,
                    out_ids,
                    next_prev,
                    next_prev_lp,
                    d,
                    DEPTH=depth,
                    WORLD=self.world_size,
                    RANK_PAD=self.rank_pad,
                    PACKET_WORDS=self.packet_words,
                    K=self.top_k,
                    K_PAD=self.k_pad,
                    MIX_K=self.parent_mix_k,
                    BLOCK_M=self.block_m,
                    PRE_NORMALIZED=False,
                    num_warps=m_warps,
                )
            return

        if self._use_mix2_single_gather:
            z0 = state["z0"]
            z1 = state["z1"]
            keys_all = state["mix2_keys_all"]
            stats = state["mix2_stats"]
            assert (
                z0 is not None
                and z1 is not None
                and keys_all is not None
                and stats is not None
                and packet is not None
            )
            torch.library.wrap_triton(_vp_markov_shortlist_mix2_stage1_kernel)[(batch, self.num_chunks)](
                base_logits_shard,
                self.vocab_offset,
                next_prev,
                mk_embed,
                mk_vals,
                mk_scale,
                temps_t,
                z0,
                z1,
                keys_all,
                stats,
                base_logits_shard.stride(0),
                base_logits_shard.stride(1),
                d,
                LOCAL_V=self.local_vocab,
                VOCAB=self.vocab_size,
                K_PER=self.mix2_k_per,
                K_PAD=self.mix2_k_pad,
                TILE=self.tile,
                TILES_PER_CHUNK=self.tiles_per_chunk,
                NUM_CHUNKS=self.num_chunks,
                NOISE_TOKEN_ID=self.noise_token_id,
                FP8=self.fp8,
                RANK=self.rank,
                MARKOV_CHUNK=self.markov_chunk,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                num_warps=4,
            )
            if self._use_mix2_tree:
                mix2_s2_in = state["mix2_keys_red"]
                assert mix2_s2_in is not None
                torch.library.wrap_triton(_vp_markov_shortlist_tree_reduce_kernel)[(batch * 3, self.mix2_num_groups)](
                    keys_all,
                    mix2_s2_in,
                    NUM_CHUNKS=self.num_chunks,
                    K_PER=self.mix2_k_per,
                    K_PAD=self.mix2_k_pad,
                    CHUNKS_PER_GRP=self.mix2_chunks_per_grp,
                    NUM_GROUPS=self.mix2_num_groups,
                    BLOCK_G=self.mix2_block_g,
                    num_warps=4 if self.mix2_block_g >= 512 else 2,
                )
            else:
                mix2_s2_in = keys_all
            s2_mix2_warps = 2 if self.mix2_block_s2 <= 256 else (4 if self.mix2_block_s2 <= 1024 else 8)
            torch.library.wrap_triton(_vp_markov_shortlist_mix2_stage2_pack_kernel)[(batch,)](
                mix2_s2_in,
                stats,
                z0,
                z1,
                self.vocab_offset,
                packet,
                LOCAL_V=self.local_vocab,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_C=self.block_c,
                K_PER=self.mix2_k_per,
                K_PAD=self.mix2_k_pad,
                TOTAL_PER=self.mix2_reduced_per,
                BLOCK_S2=self.mix2_block_s2,
                N_CAND=self.mix2_n_cand,
                PACKET_WORDS=self.packet_words,
                num_warps=s2_mix2_warps,
            )
            gathered = self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
            m2_warps = 2 if self.mix2_block_m <= 256 else 4
            torch.library.wrap_triton(_vp_markov_shortlist_mix2_merge_global_kernel)[(batch,)](
                gathered,
                next_prev_lp,
                out_lp,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                DEPTH=depth,
                WORLD=self.world_size,
                RANK_PAD=self.rank_pad,
                PACKET_WORDS=self.packet_words,
                N_CAND=self.mix2_n_cand,
                K=self.top_k,
                K_PAD=self.k_pad,
                BLOCK_M=self.mix2_block_m,
                num_warps=m2_warps,
            )
            return

        # General exact probability-space mixture over parent_mix_k = M parents (single W_mk load + L2 pass).
        zm = state["zm"]
        mixm_max = state["mixm_max"]
        mixm_sum = state["mixm_sum"]
        global_lse = state["global_lse"]
        assert zm is not None and mixm_max is not None and mixm_sum is not None and global_lse is not None
        mix_k = self.parent_mix_k
        torch.library.wrap_triton(_vp_markov_shortlist_mixM_stage1_kernel)[(batch, self.num_chunks)](
            base_logits_shard,
            self.vocab_offset,
            next_prev,
            mk_embed,
            mk_vals,
            mk_scale,
            temps_t,
            zm,
            mixm_max,
            mixm_sum,
            base_logits_shard.stride(0),
            base_logits_shard.stride(1),
            d,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            MIX_K=mix_k,
            MIX_DOT_N=max(16, triton.next_power_of_2(mix_k)),
            TILE=self.tile,
            TILES_PER_CHUNK=self.tiles_per_chunk,
            NUM_CHUNKS=self.num_chunks,
            NOISE_TOKEN_ID=self.noise_token_id,
            FP8=self.fp8,
            RANK=self.rank,
            MARKOV_CHUNK=self.markov_chunk,
            HAS_TEMPERATURES=has_temps,
            FIXED_TEMP=fixed_temp,
            num_warps=4,
            num_stages=1,
        )
        if self.world_size == 1:
            torch.library.wrap_triton(_vp_markov_shortlist_mixM_lse_local_kernel)[(batch * mix_k,)](
                mixm_max,
                mixm_sum,
                global_lse,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_C=self.block_c,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=False,
                num_warps=1,
            )
        else:
            assert packet is not None
            torch.library.wrap_triton(_vp_markov_shortlist_mixM_lse_local_kernel)[(batch * mix_k,)](
                mixm_max,
                mixm_sum,
                packet,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_C=self.block_c,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=True,
                num_warps=1,
            )
            gathered_lse = self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
            torch.library.wrap_triton(_vp_markov_shortlist_mixM_lse_global_kernel)[(batch * mix_k,)](
                gathered_lse,
                global_lse,
                WORLD=self.world_size,
                RANK_PAD=self.rank_pad,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                num_warps=1,
            )

        torch.library.wrap_triton(_vp_markov_shortlist_mixM_l2_topk_kernel)[(batch, self.num_chunks)](
            zm,
            global_lse,
            next_prev_lp,
            self.vocab_offset,
            stage1_keys,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            MIX_K=mix_k,
            MIX_PAD=self.mix_pad,
            K=self.top_k,
            K_PAD=self.k_pad,
            TILE=self.tile,
            TILES_PER_CHUNK=self.tiles_per_chunk,
            NUM_CHUNKS=self.num_chunks,
            NOISE_TOKEN_ID=self.noise_token_id,
            num_warps=4,
        )
        if self._use_tree_s2:
            s2_keys_in = state["stage1_keys_red"]
            assert s2_keys_in is not None
            torch.library.wrap_triton(_vp_markov_shortlist_tree_reduce_kernel)[(batch, self.s2_num_groups)](
                stage1_keys,
                s2_keys_in,
                NUM_CHUNKS=self.num_chunks,
                K_PER=self.top_k,
                K_PAD=self.k_pad,
                CHUNKS_PER_GRP=self.s2_chunks_per_grp,
                NUM_GROUPS=self.s2_num_groups,
                BLOCK_G=self.s2_block_g,
                num_warps=4 if self.s2_block_g >= 512 else 2,
            )
        else:
            s2_keys_in = stage1_keys
        if self.world_size == 1:
            torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                s2_keys_in,
                stage1_max,
                stage1_sum,
                self.vocab_offset,
                out_lp,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                DEPTH=depth,
                TOTAL_CANDS=self.s2_reduced_cands,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_S2=self.block_s2,
                BLOCK_C=self.block_c,
                K=self.top_k,
                K_PAD=self.k_pad,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=False,
                PRE_NORMALIZED=True,
                num_warps=s2_warps,
            )
        else:
            assert packet is not None
            torch.library.wrap_triton(_vp_markov_shortlist_stage2_kernel)[(batch,)](
                s2_keys_in,
                stage1_max,
                stage1_sum,
                self.vocab_offset,
                packet,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                DEPTH=depth,
                TOTAL_CANDS=self.s2_reduced_cands,
                NUM_CHUNKS=self.num_chunks,
                BLOCK_S2=self.block_s2,
                BLOCK_C=self.block_c,
                K=self.top_k,
                K_PAD=self.k_pad,
                MIX_K=mix_k,
                PACKET_WORDS=self.packet_words,
                PACK=True,
                PRE_NORMALIZED=True,
                num_warps=s2_warps,
            )
            gathered = self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
            torch.library.wrap_triton(_vp_markov_shortlist_merge_global_kernel)[(batch,)](
                gathered,
                out_lp,
                out_ids,
                next_prev,
                next_prev_lp,
                d,
                DEPTH=depth,
                WORLD=self.world_size,
                RANK_PAD=self.rank_pad,
                PACKET_WORDS=self.packet_words,
                K=self.top_k,
                K_PAD=self.k_pad,
                MIX_K=mix_k,
                BLOCK_M=self.block_m,
                PRE_NORMALIZED=True,
                num_warps=m_warps,
            )

    def __call__(
        self,
        base_logits_shard: torch.Tensor,
        roots: torch.Tensor,
        *,
        temperatures: torch.Tensor | float | None = None,
        precomputed_markov_d0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, depth, local_v = (int(x) for x in base_logits_shard.shape)
        if batch != self.batch or depth > self.depth or local_v != self.local_vocab:
            raise ValueError(
                f"Expected base_logits_shard [{self.batch}, <= {self.depth}, {self.local_vocab}], "
                f"got {tuple(base_logits_shard.shape)}"
            )
        device = base_logits_shard.device
        roots64 = roots.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
        has_temps = isinstance(temperatures, torch.Tensor)
        temps_t = (
            temperatures.to(device=device, dtype=torch.float32).reshape(batch).contiguous()
            if has_temps
            else roots64
        )
        fixed_temp = 1.0 if (has_temps or temperatures is None) else float(temperatures)
        state = self._allocate_state(depth, device)

        for d in range(depth):
            self._run_depth(
                d,
                depth,
                base_logits_shard,
                roots64,
                state=state,
                has_temps=has_temps,
                temps_t=temps_t,
                fixed_temp=fixed_temp,
                precomputed_markov_d0=precomputed_markov_d0,
            )

        out_lp = state["out_lp"]
        out_ids = state["out_ids"]
        assert out_lp is not None and out_ids is not None
        return out_lp, out_ids


def run_shortlists_and_score_pipelined(
    vp_shortlist: PreparedVPMarkovShortlists,
    scorer: PreparedLiteTreeScorer,
    base_logits_shard: torch.Tensor,
    roots: torch.Tensor,
    hidden: torch.Tensor,
    *,
    auxiliary_stream: torch.cuda.Stream | None = None,
    auxiliary_stream_handle: int | None = None,
    temperatures: torch.Tensor | float | None = None,
    seeds: torch.Tensor | None = None,
    root_positions: torch.Tensor | None = None,
    hedge_w: float = 0.0,
    hedge_top_p: float = 0.95,
    root_state: LiteTreeRootState | None = None,
    hidden_state: LiteTreeHiddenState | None = None,
    precomputed_markov_d0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Overlap per-depth LiteTree scoring and Gumbel Hedge on ``auxiliary_stream`` behind VP shortlists.

    While the main stream runs ``vp_shortlist`` depth ``d`` (including its vocabulary-parallel
    AllGather), ``auxiliary_stream`` computes depth ``d - 1`` embeddings, ``Wu_Wv`` projection,
    bilinear scores, Markov bias, split-MLP, and depth ``d - 2`` neighbor lookahead + epilogue
    log-softmax + optional Gumbel Hedge using Heliopause-safe stream fork/join custom ops and
    ``order_barrier``.
    """
    batch, depth, local_v = (int(x) for x in base_logits_shard.shape)
    if batch != vp_shortlist.batch or depth > vp_shortlist.depth or local_v != vp_shortlist.local_vocab:
        raise ValueError(
            f"Expected base_logits_shard [{vp_shortlist.batch}, <= {vp_shortlist.depth}, {vp_shortlist.local_vocab}], "
            f"got {tuple(base_logits_shard.shape)}"
        )
    if vp_shortlist.top_k != scorer.top_k or depth > scorer.depth:
        raise ValueError(
            f"Shortlist (K={vp_shortlist.top_k}, D={depth}) incompatible with LiteTree (K={scorer.top_k}, D={scorer.depth})"
        )

    fuse_hedge = bool(float(hedge_w) > 0.0 and seeds is not None and root_positions is not None)
    stream_handle: int | None = None
    if auxiliary_stream_handle is not None:
        stream_handle = auxiliary_stream_handle
    elif auxiliary_stream is not None:
        stream_handle = int(auxiliary_stream.cuda_stream)

    if stream_handle is None or not base_logits_shard.is_cuda:
        top_lp, top_ids = vp_shortlist(
            base_logits_shard,
            roots,
            temperatures=temperatures,
            precomputed_markov_d0=precomputed_markov_d0,
        )
        if fuse_hedge:
            assert seeds is not None and root_positions is not None
            unhedged, out_none, hedged = scorer.score_with_hedge(
                roots,
                hidden,
                top_lp,
                top_ids,
                seeds=seeds,
                root_positions=root_positions,
                hedge_w=float(hedge_w),
                hedge_top_p=float(hedge_top_p),
                temperatures=temperatures,
                root_state=root_state,
                hidden_state=hidden_state,
            )
            return top_lp, top_ids, unhedged, out_none, hedged
        unhedged, out_none = scorer.score(
            roots,
            hidden,
            top_lp,
            top_ids,
            root_state=root_state,
            hidden_state=hidden_state,
        )
        return top_lp, top_ids, unhedged, out_none, None

    device = base_logits_shard.device
    k = scorer.top_k
    slots = k + 1
    r = scorer.rank
    h_dim = int(scorer.embed_weight.shape[1])
    mlp_dim = int(scorer.config.mlp_dim)
    w = scorer.head
    roots64 = roots.to(device=device, dtype=torch.int64).reshape(batch).contiguous()

    pending_prep: list[torch.Tensor] = []
    if root_state is None:
        r_state, _mk_d0_unused, pending_root = scorer.start_prepare_root(
            roots64,
            auxiliary_stream_handle=stream_handle,
            anchors=(base_logits_shard,),
        )
        pending_prep.extend(pending_root)
    else:
        r_state = root_state
    if hidden_state is None:
        h_state, pending_hidden = scorer.start_prepare_hidden(
            hidden,
            auxiliary_stream_handle=stream_handle,
            anchors=(base_logits_shard,),
        )
        pending_prep.extend(pending_hidden)
    else:
        h_state = hidden_state

    has_temps = isinstance(temperatures, torch.Tensor)
    temps_t = (
        temperatures.to(device=device, dtype=torch.float32).reshape(batch).contiguous()
        if has_temps
        else roots64
    )
    fixed_temp = 1.0 if (has_temps or temperatures is None) else float(temperatures)
    sl_state = vp_shortlist._allocate_state(depth, device)
    out_lp = sl_state["out_lp"]
    out_ids = sl_state["out_ids"]
    assert out_lp is not None and out_ids is not None

    proj_dtype = torch.bfloat16 if scorer._bf16_projections else torch.float32
    wu_wv_proj = scorer._wu_wv_bf16 if scorer._bf16_projections else scorer._wu_wv
    wv_proj = scorer._wv_bf16 if scorer._bf16_projections else w["Wv.weight"]

    split_r, _, split_m, _ = _litetree_wave_splits(r, mlp_dim, slots)
    emb_buf = torch.empty((batch * k, h_dim), dtype=proj_dtype, device=device)
    proj_uv_buf = torch.empty((batch * k, 2 * r), dtype=proj_dtype, device=device)
    proj_v_buf = torch.empty((batch * k, r), dtype=proj_dtype, device=device)
    u_buf = torch.empty((batch, depth, k, r), dtype=torch.float32, device=device)
    tok_prior_buf = torch.empty((batch, depth, k), dtype=torch.float32, device=device)
    bilinear_buf = torch.empty((batch, depth, split_r, slots, k), dtype=torch.float32, device=device)
    markov_bias_buf = (
        torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
        if scorer._has_markov
        else bilinear_buf
    )
    none0_buf = torch.empty((batch, depth), dtype=torch.float32, device=device)
    mlp_out_buf = torch.empty((batch, depth, split_m, slots, k + 2), dtype=torch.float32, device=device)
    out_scores = torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
    out_none = torch.empty((batch, depth, slots), dtype=torch.float32, device=device)
    out_hedged = (
        torch.empty((batch, depth, slots, k), dtype=torch.float32, device=device)
        if fuse_hedge
        else out_scores
    )

    mk_embed_arg = scorer.markov_embed if (scorer._has_markov and scorer.markov_embed is not None) else scorer._prior_w
    mk_vals_arg = scorer._mk_head_vals_u8 if (scorer._has_markov and scorer._mk_head_vals_u8 is not None) else scorer._prior_w
    mk_scale_arg = scorer._mk_head_scale if (scorer._has_markov and scorer._mk_fp8 and scorer._mk_head_scale is not None) else scorer._prior_w
    mk_gate_arg = (
        scorer.markov_gate_logits
        if (scorer._has_markov and scorer.markov_gate_logits is not None)
        else scorer._prior_w
    )
    has_mk_gate_logits = bool(scorer._has_markov and scorer.markov_gate_logits is not None)
    seeds_arg = seeds.to(device=device, dtype=torch.int64).reshape(batch).contiguous() if fuse_hedge else roots64
    rpos_arg = root_positions.to(device=device, dtype=torch.int64).reshape(batch).contiguous() if fuse_hedge else roots64
    aux_state_tensors = [
        emb_buf,
        proj_uv_buf,
        proj_v_buf,
        u_buf,
        tok_prior_buf,
        bilinear_buf,
        markov_bias_buf,
        none0_buf,
        mlp_out_buf,
        out_scores,
        out_none,
        out_hedged,
        *pending_prep,
    ]

    for d in range(depth):
        if d > 0:
            _litetree_pipelined_depth_step(
                d - 1,
                d - 2,
                False,
                depth,
                r_state.roots,
                r_state.u_root,
                h_state.g_mix,
                h_state.gh_hp,
                h_state.mlp_h_term,
                out_lp,
                out_ids,
                scorer.embed_weight,
                wu_wv_proj,
                wv_proj,
                scorer._prior_w,
                scorer._mlp0_lp_w_t,
                scorer._mlp0_prev_lp_w_t,
                scorer._mlp0_none_t,
                scorer._mlp0_slot_t,
                scorer._mlp0_parent_lp_t,
                scorer._mlp0_rank_t,
                scorer._mlp2_w,
                w["mlp.2.bias"],
                w["T"],
                scorer._prev_bias,
                scorer._next_bias,
                w["log_a"],
                w["bn"],
                w["eq"],
                mk_embed_arg,
                mk_vals_arg,
                mk_scale_arg,
                mk_gate_arg,
                seeds_arg,
                rpos_arg,
                temps_t,
                emb_buf,
                proj_uv_buf,
                proj_v_buf,
                u_buf,
                tok_prior_buf,
                bilinear_buf,
                markov_bias_buf,
                none0_buf,
                mlp_out_buf,
                out_scores,
                out_none,
                out_hedged,
                scorer._bf16_projections,
                scorer._has_markov,
                scorer._mk_fp8,
                has_mk_gate_logits,
                scorer._default_markov_gate,
                scorer._scale_r,
                fuse_hedge,
                float(hedge_w),
                float(hedge_top_p),
                has_temps,
                fixed_temp,
                stream_handle,
            )
            order_barrier(out_ids, aux_state_tensors)

        vp_shortlist._run_depth(
            d,
            depth,
            base_logits_shard,
            roots64,
            state=sl_state,
            has_temps=has_temps,
            temps_t=temps_t,
            fixed_temp=fixed_temp,
            precomputed_markov_d0=precomputed_markov_d0,
        )

    # Launch final depth body + trailing epilogues on auxiliary stream and join back to main stream.
    _litetree_pipelined_depth_step(
        depth - 1,
        depth - 2,
        True,
        depth,
        r_state.roots,
        r_state.u_root,
        h_state.g_mix,
        h_state.gh_hp,
        h_state.mlp_h_term,
        out_lp,
        out_ids,
        scorer.embed_weight,
        wu_wv_proj,
        wv_proj,
        scorer._prior_w,
        scorer._mlp0_lp_w_t,
        scorer._mlp0_prev_lp_w_t,
        scorer._mlp0_none_t,
        scorer._mlp0_slot_t,
        scorer._mlp0_parent_lp_t,
        scorer._mlp0_rank_t,
        scorer._mlp2_w,
        w["mlp.2.bias"],
        w["T"],
        scorer._prev_bias,
        scorer._next_bias,
        w["log_a"],
        w["bn"],
        w["eq"],
        mk_embed_arg,
        mk_vals_arg,
        mk_scale_arg,
        mk_gate_arg,
        seeds_arg,
        rpos_arg,
        temps_t,
        emb_buf,
        proj_uv_buf,
        proj_v_buf,
        u_buf,
        tok_prior_buf,
        bilinear_buf,
        markov_bias_buf,
        none0_buf,
        mlp_out_buf,
        out_scores,
        out_none,
        out_hedged,
        scorer._bf16_projections,
        scorer._has_markov,
        scorer._mk_fp8,
        has_mk_gate_logits,
        scorer._default_markov_gate,
        scorer._scale_r,
        fuse_hedge,
        float(hedge_w),
        float(hedge_top_p),
        has_temps,
        fixed_temp,
        stream_handle,
    )
    join_outputs = [out_scores, out_none, out_hedged] if fuse_hedge else [out_scores, out_none]
    _litetree_join_stream(join_outputs, aux_state_tensors, stream_handle)
    return out_lp, out_ids, out_scores, out_none, (out_hedged if fuse_hedge else None)


class PreparedPipelinedShortlistLiteTree:
    """Dynamo/Heliopause-safe stateful wrapper binding a static auxiliary stream to VP shortlists + LiteTree."""

    def __init__(
        self,
        vp_shortlist: PreparedVPMarkovShortlists,
        scorer: PreparedLiteTreeScorer,
        *,
        auxiliary_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.vp_shortlist = vp_shortlist
        self.scorer = scorer
        self._has_aux_stream = auxiliary_stream is not None
        self._stream_handle = int(auxiliary_stream.cuda_stream) if auxiliary_stream is not None else 0

    def __call__(
        self,
        base_logits_shard: torch.Tensor,
        roots: torch.Tensor,
        hidden: torch.Tensor,
        *,
        temperatures: torch.Tensor | float | None = None,
        seeds: torch.Tensor | None = None,
        root_positions: torch.Tensor | None = None,
        hedge_w: float = 0.0,
        hedge_top_p: float = 0.95,
        root_state: LiteTreeRootState | None = None,
        hidden_state: LiteTreeHiddenState | None = None,
        precomputed_markov_d0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return run_shortlists_and_score_pipelined(
            self.vp_shortlist,
            self.scorer,
            base_logits_shard,
            roots,
            hidden,
            auxiliary_stream_handle=self._stream_handle if self._has_aux_stream else None,
            temperatures=temperatures,
            seeds=seeds,
            root_positions=root_positions,
            hedge_w=hedge_w,
            hedge_top_p=hedge_top_p,
            root_state=root_state,
            hidden_state=hidden_state,
            precomputed_markov_d0=precomputed_markov_d0,
        )


# ---------------------------------------------------------------------------
# Vocabulary-Parallel Exact Lossless Gumbel-Max Tree Verification
# ---------------------------------------------------------------------------


@triton.jit
def _vp_tree_gumbel_score_kernel(
    Logits,
    VocabOffset,
    TreeTokens,
    TreeParents,
    TreeDepths,
    Active,
    Seeds,
    RootPos,
    Slots,
    Params,
    TopK,
    Histogram,
    GrammarMask,
    GrammarEnabled,
    Temperatures,
    Scores,
    Partials,
    RawPartials,
    logit_row_stride,
    hist_stride,
    mask_stride,
    NODES: tl.constexpr,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCKS: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
    APPLY_FILTERS: tl.constexpr,
    WRITE_SCORES: tl.constexpr,
    COMPUTE_RAW_LSE: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Pass 1: score local vocab shard, exact MurmurHash3 Gumbel-max, and raw unmodified logit LSE stats."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    b = row // NODES
    node = (row % NODES).to(tl.int32)
    act = tl.load(Active + b) != 0
    depth = tl.load(TreeDepths + row).to(tl.int64)
    valid_node = act & (depth >= 0)

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    local_id = (blk * BLOCK_V).to(tl.int32) + tl.arange(0, BLOCK_V)
    in_local = local_id < LOCAL_V
    global_id = vocab_off + local_id
    in_raw = in_local & (global_id < VOCAB)
    present = valid_node & in_raw

    z_raw = tl.load(Logits + row * logit_row_stride + local_id, mask=in_raw, other=-float("inf")).to(tl.float32)
    z = tl.where(present, z_raw, 0.0)
    has_penalty = tl.full((), False, tl.int1)
    has_grammar = tl.full((), False, tl.int1)

    if HAS_REQUESTS:
        slot = tl.minimum(tl.maximum(tl.load(Slots + b).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Params + slot * 6).to(tl.float32)
        rep = tl.load(Params + slot * 6 + 3).to(tl.float32)
        pres = tl.load(Params + slot * 6 + 4).to(tl.float32)
        freq = tl.load(Params + slot * 6 + 5).to(tl.float32)
        has_penalty = (rep != 1.0) | (pres.to(tl.int32, bitcast=True) != 0) | (freq.to(tl.int32, bitcast=True) != 0)
        if has_penalty:
            count = tl.load(Histogram + slot * hist_stride + global_id, mask=present, other=0)
            cur = node
            for _ in tl.static_range(NODES - 1):
                if cur > 0:
                    anc_tok = tl.load(TreeTokens + b * NODES + cur).to(tl.int32)
                    count += (global_id == anc_tok).to(tl.int32)
                    cur = tl.load(TreeParents + b * NODES + cur).to(tl.int32)
            repeated = tl.where(z > 0.0, tl.div_rn(z, rep), z * rep)
            z = tl.where(count > 0, repeated, z)
            z = z - (count > 0).to(tl.float32) * pres - count.to(tl.float32) * freq
        z = tl.div_rn(z, tl.where(temp > 0.0, temp, 1.0))
        has_grammar = tl.load(GrammarEnabled + slot) != 0
        if has_grammar:
            allowed = tl.load(GrammarMask + slot * mask_stride + global_id // 32, mask=present, other=0)
            present = present & (((allowed >> (global_id % 32)) & 1) != 0)
    else:
        if HAS_TEMPERATURES:
            temp = tl.load(Temperatures + b).to(tl.float32)
        else:
            temp = FIXED_TEMP
        z = tl.div_rn(z, tl.where(temp > 0.0, temp, 1.0))

    score = tl.where(present, z, -float("inf"))
    if WRITE_SCORES:
        tl.store(Scores + row * LOCAL_V + local_id, score, mask=in_local)

    bad = tl.sum((present & ((score != score) | (score == float("inf")))).to(tl.int32), axis=0) != 0
    if HAS_REQUESTS and (not APPLY_FILTERS):
        if blk == 0:
            tk = tl.load(TopK + slot)
            tp = tl.load(Params + slot * 6 + 1)
            mp = tl.load(Params + slot * 6 + 2)
            bad = bad | (valid_node & (((tk > 0) & (tk < VOCAB)) | (tp != 1.0) | (mp != 0.0)))

    p_base = row * PARTIAL_WORDS * BLOCKS + blk
    if APPLY_FILTERS:
        tile_max = tl.max(score, axis=0)
        stable_max = tl.where(tl.abs(tile_max) < float("inf"), tile_max, 0.0)
        tile_mass = tl.sum(tl.where(present, tl.exp(score - stable_max), 0.0), axis=0)
        tl.store(Partials + p_base, tile_max)
        tl.store(Partials + p_base + BLOCKS, tile_mass)
        if COMPUTE_RAW_LSE:
            is_raw_identity = valid_node & (temp == 1.0) & (~has_penalty) & (~has_grammar)
            if is_raw_identity:
                raw_max = tile_max
                raw_mass = tile_mass
            else:
                raw_max = tl.max(z_raw, axis=0)
                raw_safe = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
                raw_mass = tl.sum(tl.where(in_raw, tl.exp(z_raw - raw_safe), 0.0), axis=0)
            rp_base = row * 2 * BLOCKS + blk
            tl.store(RawPartials + rp_base, raw_max)
            tl.store(RawPartials + rp_base + BLOCKS, raw_mass)
    else:
        # Unfiltered fast path skips filtered score softmax-mass reductions; only raw_lse stats run if enabled.
        if COMPUTE_RAW_LSE:
            raw_max = tl.max(z_raw, axis=0)
            raw_safe = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
            raw_mass = tl.sum(tl.where(in_raw, tl.exp(z_raw - raw_safe), 0.0), axis=0)
            tl.store(Partials + p_base, raw_max)
            tl.store(Partials + p_base + BLOCKS, raw_mass)
        else:
            tl.store(Partials + p_base, -float("inf"))
            tl.store(Partials + p_base + BLOCKS, 0.0)

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    use_gumbel = (temp > 0.0) & (seed >= 0)
    g = tl.where(use_gumbel, gumbel32(seed + local_id * 0, pos + local_id * 0, global_id.to(tl.int64)), 0.0)
    g_score = tl.where(present, score + g, -float("inf"))
    best_g = tl.max(g_score, axis=0)
    is_best = present & (g_score == best_g)
    best_local = tl.min(tl.where(is_best, local_id, LOCAL_V + 1), axis=0)
    best_gid = tl.where(valid_node & (best_local < LOCAL_V), vocab_off + best_local, 0).to(tl.int32)

    tl.store(Partials + p_base + 2 * BLOCKS, best_g)
    tl.store(Partials.to(tl.pointer_type(tl.int32)) + p_base + 3 * BLOCKS, best_gid)
    tl.store(Partials + p_base + 4 * BLOCKS, bad.to(tl.float32))
    if PARTIAL_WORDS == 6:
        tl.store(Partials + p_base + 5 * BLOCKS, 0.0)


@triton.jit
def _vp_tree_post_filter_gumbel_kernel(
    Scores,
    VocabOffset,
    TreeDepths,
    Active,
    Seeds,
    RootPos,
    Slots,
    Params,
    Temperatures,
    Partials,
    Gate,
    NODES: tl.constexpr,
    LOCAL_V: tl.constexpr,
    VOCAB: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCKS: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
    HAS_TEMPERATURES: tl.constexpr,
    FIXED_TEMP: tl.constexpr,
):
    """Gated post-filter Pass 2: recompute local Gumbel-max over masked scores when filters are active."""
    if tl.load(Gate) == 0:
        return
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    b = row // NODES
    act = tl.load(Active + b) != 0
    depth = tl.load(TreeDepths + row).to(tl.int64)
    valid_node = act & (depth >= 0)

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    local_id = (blk * BLOCK_V).to(tl.int32) + tl.arange(0, BLOCK_V)
    in_local = local_id < LOCAL_V
    global_id = vocab_off + local_id
    present = valid_node & in_local & (global_id < VOCAB)

    score = tl.load(Scores + row * LOCAL_V + local_id, mask=present, other=-float("inf")).to(tl.float32)
    alive = present & (score > -float("inf"))

    if HAS_REQUESTS:
        slot = tl.minimum(tl.maximum(tl.load(Slots + b).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Params + slot * 6).to(tl.float32)
    elif HAS_TEMPERATURES:
        temp = tl.load(Temperatures + b).to(tl.float32)
    else:
        temp = FIXED_TEMP

    seed = tl.load(Seeds + b).to(tl.int64)
    pos = tl.load(RootPos + b).to(tl.int64) + tl.maximum(depth, 0) + 1
    use_gumbel = (temp > 0.0) & (seed >= 0)
    g = tl.where(use_gumbel, gumbel32(seed + local_id * 0, pos + local_id * 0, global_id.to(tl.int64)), 0.0)
    g_score = tl.where(alive, score + g, -float("inf"))
    best_g = tl.max(g_score, axis=0)
    is_best = alive & (g_score == best_g)
    best_local = tl.min(tl.where(is_best, local_id, LOCAL_V + 1), axis=0)
    best_gid = tl.where(valid_node & (best_local < LOCAL_V), vocab_off + best_local, 0).to(tl.int32)

    p_base = row * PARTIAL_WORDS * BLOCKS + blk
    tl.store(Partials + p_base + 2 * BLOCKS, best_g)
    tl.store(Partials.to(tl.pointer_type(tl.int32)) + p_base + 3 * BLOCKS, best_gid)


@triton.jit
def _vp_tree_reduce_summary_kernel(
    Partials,
    RawPartials,
    Summary,
    Gate,
    BLOCKS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr,
    SUMMARY_WORDS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    APPLY_FILTERS: tl.constexpr,
    COMPUTE_RAW_LSE: tl.constexpr,
):
    """Reduce per-tile partials into a 32-word vocabulary_filter-compatible record with raw LSE stats in words 5..6."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    tiles = tl.arange(0, BLOCK_T)
    tm = tiles < BLOCKS
    base = row * PARTIAL_WORDS * BLOCKS + tiles

    if APPLY_FILTERS:
        maxima = tl.load(Partials + base, mask=tm, other=-float("inf"))
        masses = tl.load(Partials + base + BLOCKS, mask=tm, other=0.0)
        maximum = tl.max(maxima, axis=0)
        origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
        mass = tl.sum(masses * tl.exp(maxima - origin), axis=0)
        if COMPUTE_RAW_LSE and (not HAS_GATE):
            r_base = row * 2 * BLOCKS + tiles
            rmaxima = tl.load(RawPartials + r_base, mask=tm, other=-float("inf"))
            rmasses = tl.load(RawPartials + r_base + BLOCKS, mask=tm, other=0.0)
            raw_max = tl.max(rmaxima, axis=0)
            raw_origin = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
            raw_mass = tl.sum(rmasses * tl.exp(rmaxima - raw_origin), axis=0)
        else:
            raw_max = tl.full((), -float("inf"), dtype=tl.float32)
            raw_mass = tl.full((), 0.0, dtype=tl.float32)
    else:
        maximum = tl.full((), -float("inf"), dtype=tl.float32)
        mass = tl.full((), 0.0, dtype=tl.float32)
        if COMPUTE_RAW_LSE:
            rmaxima = tl.load(Partials + base, mask=tm, other=-float("inf"))
            rmasses = tl.load(Partials + base + BLOCKS, mask=tm, other=0.0)
            raw_max = tl.max(rmaxima, axis=0)
            raw_origin = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
            raw_mass = tl.sum(rmasses * tl.exp(rmaxima - raw_origin), axis=0)
        else:
            raw_max = tl.full((), -float("inf"), dtype=tl.float32)
            raw_mass = tl.full((), 0.0, dtype=tl.float32)

    cands = tl.load(Partials + base + 2 * BLOCKS, mask=tm, other=-float("inf"))
    cand_max = tl.max(cands, axis=0)
    best_tile = tl.min(tl.where(tm & (cands == cand_max), tiles, BLOCK_T), axis=0)
    gids = tl.load(Partials.to(tl.pointer_type(tl.int32)) + base + 3 * BLOCKS, mask=tm, other=0)
    best_gid = tl.sum(tl.where(tiles == best_tile, gids, 0), axis=0)
    bad = tl.sum(tl.load(Partials + base + 4 * BLOCKS, mask=tm, other=0.0), axis=0)

    s_base = row * SUMMARY_WORDS
    w = tl.arange(0, SUMMARY_WORDS)
    rec = tl.where(
        w == 0,
        maximum,
        tl.where(
            w == 1,
            mass,
            tl.where(
                w == 2,
                cand_max,
                tl.where(
                    w == 4,
                    bad,
                    tl.where(w == 5, raw_max, tl.where(w == 6, raw_mass, 0.0)),
                ),
            ),
        ),
    )
    tl.store(Summary + s_base + w, rec)
    tl.store(Summary.to(tl.pointer_type(tl.int32)) + s_base + 3, best_gid)


@triton.jit
def _vp_tree_pick_winner_kernel(
    Gathered1,
    Gathered2,
    TreeDepths,
    Active,
    Gate,
    OutSampled,
    OutDistOk,
    OutRawLse,
    NODES: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    SUMMARY_WORDS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    COMPUTE_RAW_LSE: tl.constexpr,
):
    """Select exact global Gumbel-max winner across TP ranks and reduce exact global raw_lse."""
    row = tl.program_id(0).to(tl.int64)
    b = row // NODES
    act = tl.load(Active + b) != 0
    valid_node = act & (tl.load(TreeDepths + row) >= 0)

    r = tl.arange(0, RANK_PAD)
    rm = r < WORLD
    r_base = (row * WORLD + r.to(tl.int64)) * SUMMARY_WORDS

    c1 = tl.load(Gathered1 + r_base + 2, mask=rm, other=-float("inf"))
    g1 = tl.load(Gathered1.to(tl.pointer_type(tl.int32)) + r_base + 3, mask=rm, other=0)
    b1 = tl.load(Gathered1 + r_base + 4, mask=rm, other=0.0)
    if HAS_GATE:
        use_second = tl.load(Gate) != 0
        c2 = tl.load(Gathered2 + r_base + 2, mask=rm, other=-float("inf"))
        g2 = tl.load(Gathered2.to(tl.pointer_type(tl.int32)) + r_base + 3, mask=rm, other=0)
        b2 = tl.load(Gathered2 + r_base + 4, mask=rm, other=0.0)
        cands = tl.where(use_second, c2, c1)
        gids = tl.where(use_second, g2, g1)
        bads = tl.where(use_second, b2, b1)
    else:
        cands = c1
        gids = g1
        bads = b1

    mx = tl.max(cands, axis=0)
    best_r = tl.min(tl.where(rm & (cands == mx), r, RANK_PAD), axis=0)
    winner = tl.sum(tl.where(r == best_r, gids, 0), axis=0)
    winner = tl.where(valid_node & (mx > -float("inf")), winner, 0)
    dist_ok = (tl.sum(bads, axis=0) == 0.0) & ((~valid_node) | (mx > -float("inf")))

    tl.store(OutSampled + row, winner.to(tl.int64))
    tl.store(OutDistOk + row, dist_ok)

    if COMPUTE_RAW_LSE:
        raw_max_r = tl.load(Gathered1 + r_base + 5, mask=rm, other=-float("inf"))
        raw_mass_r = tl.load(Gathered1 + r_base + 6, mask=rm, other=0.0)
        g_raw_max = tl.max(raw_max_r, axis=0)
        g_raw_safe = tl.where(tl.abs(g_raw_max) < float("inf"), g_raw_max, 0.0)
        g_raw_mass = tl.sum(
            tl.where(rm & (raw_max_r > -float("inf")), raw_mass_r * tl.exp(raw_max_r - g_raw_safe), 0.0),
            axis=0,
        )
        g_raw_lse = tl.where(g_raw_max == -float("inf"), -float("inf"), g_raw_max + tl.log(g_raw_mass))
        tl.store(OutRawLse + row, g_raw_lse)


class PreparedVPTreeVerifier:
    """Vocabulary-parallel lossless Gumbel-Max tree verifier eliminating full-vocab logits AllGather.

    Computes exact MurmurHash3 Gumbel-Max and exact unmodified ``raw_lse [B, W]`` over each
    rank's local ``[B, W, V_local]`` FP32 shard and exchanges only 32 FP32 words per tree node
    via ``sampling_runtime`` (zero extra collectives for ``PreparedVocabularyParallelLogprobs``).
    When ``apply_filters=True``, integrates ``vocabulary_filter.filter_scores`` for exact
    distributed ``top_k``, ``top_p`` (including boundary ties across ranks), and ``min_p``
    filtering. When ``apply_filters=False``, skips unused filtered softmax-mass reductions.
    """

    def __init__(
        self,
        *,
        batch: int,
        nodes: int,
        local_vocab: int,
        vocab_size: int,
        start: int,
        world_size: int,
        device: torch.device | str,
        requests=None,
        apply_filters: bool = False,
        compute_raw_lse: bool = True,
        runtime=None,
        session=None,
        coordinator=None,
        name: str = "vp_tree_verify",
        gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        filter_gather_fn: Callable[..., torch.Tensor] | None = None,
        foresight_beta: float = 0.0,
        foresight_config: Any = None,
    ) -> None:
        self.foresight_beta = foresight_beta
        self.foresight_config = foresight_config
        dev = torch.device(device)
        self.batch = int(batch)
        self.nodes = int(nodes)
        self.rows = self.batch * self.nodes
        self.local_vocab = int(local_vocab)
        self.vocab_size = int(vocab_size)
        self.world_size = int(world_size)
        self.requests = requests
        self.has_requests = requests is not None
        self.apply_filters = bool(apply_filters and self.has_requests)
        self.compute_raw_lse = bool(compute_raw_lse)
        self.summary_words = _VP_SUMMARY_WORDS
        self.vocab_offset = persistent_copy(torch.tensor([int(start)], dtype=torch.int32, device=dev))
        record_numeric_tensor(self.vocab_offset)

        # vocabulary_filter._mask updates 6-word partials with BLOCK=256; unfiltered runs use 1024-col tiles.
        self.score_block = 256 if self.apply_filters else 1024
        self.score_blocks = triton.cdiv(self.local_vocab, self.score_block)
        self.block_t = max(16, triton.next_power_of_2(self.score_blocks))
        self.partial_words = 6 if self.apply_filters else 5
        self.rank_pad = max(2, triton.next_power_of_2(self.world_size))

        self._use_gather_fn = gather_fn is not None
        self._gather_fn = gather_fn
        self._filter_gather_fn = filter_gather_fn
        self.gather = None
        self.filter_gather = None
        if self.world_size > 1 and not self._use_gather_fn:
            if runtime is None:
                raise ValueError("PreparedVPTreeVerifier requires runtime when world_size > 1")
            from .collectives import PreparedAllGather

            sum_ex = torch.zeros((self.rows, self.summary_words), dtype=torch.float32, device=dev)
            gat_ex = torch.zeros((self.rows, self.world_size * self.summary_words), dtype=torch.float32, device=dev)
            self.gather = PreparedAllGather(
                sum_ex,
                gat_ex,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.gather",
            ).functional(session=session)
            if self.apply_filters:
                self.filter_gather = PreparedAllGather(
                    sum_ex,
                    gat_ex,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name}.filter_gather",
                    has_gate=True,
                ).functional(session=session)

    def __call__(
        self,
        tree: DraftTreeBatch,
        local_logits: torch.Tensor,
        *,
        seeds: torch.Tensor,
        root_positions: torch.Tensor,
        active: torch.Tensor,
        slots: torch.Tensor | None = None,
        temperature: float | torch.Tensor = 1.0,
        token_limits: torch.Tensor | None = None,
        eos_ids: torch.Tensor | None = None,
        eos_counts: torch.Tensor | None = None,
        carry_block: int = 1,
        foresight_beta: float = 0.0,
        foresight_config: Any = None,
        phase: str = "OTHER",
        hidden_last: torch.Tensor | None = None,
        code_prototype: torch.Tensor | None = None,
        target_edge_log_probs: torch.Tensor | None = None,
        draft_probs: torch.Tensor | None = None,
        target_probs: torch.Tensor | None = None,
    ) -> TreeVerificationResult:
        """Opt in with stochastic draft rows or a positive beta and post-think phase.

        For sharded logits supply already replicated incoming edge log probabilities
        for fixed-tree guidance, or full post-filter target rows for stochastic
        traversal. Never infer either from calibrated reach probabilities. A call
        config overrides the prepared config; pass a zero config to disable tilting.
        """
        cfg = self.foresight_config if foresight_config is None else foresight_config
        beta = foresight_beta or (self.foresight_beta if foresight_config is None else 0.0)
        if beta:
            from dataclasses import replace
            from .foresight_gsi import ForesightGSIConfig

            cfg = replace(cfg or ForesightGSIConfig(), foresight_beta=beta)
        guide = cfg is not None and cfg.enabled(phase)
        stochastic = draft_probs is not None
        need_scores = (stochastic and target_probs is None) or (
            guide and not stochastic and target_edge_log_probs is None
        )
        if need_scores and self.world_size != 1:
            raise ValueError("sharded traversal needs replicated target_probs; guidance needs target_edge_log_probs")
        batch, nodes = (int(x) for x in tree.tokens.shape)
        if batch != self.batch or nodes != self.nodes:
            raise ValueError(f"Expected tree [{self.batch}, {self.nodes}], got {(batch, nodes)}")
        if local_logits.ndim == 3:
            logits_flat = local_logits.reshape(self.rows, self.local_vocab).contiguous()
        else:
            logits_flat = local_logits.contiguous()
        if logits_flat.shape != (self.rows, self.local_vocab):
            raise ValueError(f"Expected local_logits {(self.rows, self.local_vocab)}, got {tuple(logits_flat.shape)}")

        device = logits_flat.device
        active_b = active.to(device=device, dtype=torch.bool).contiguous()
        depths_flat = tree.depths.reshape(-1).contiguous()
        seeds_c = seeds.to(device=device, dtype=torch.int64).contiguous()
        root_pos_c = root_positions.to(device=device, dtype=torch.int64).contiguous()

        has_temps = isinstance(temperature, torch.Tensor)
        temps_t = (
            temperature.to(device=device, dtype=torch.float32).reshape(batch).contiguous()
            if has_temps
            else logits_flat
        )
        fixed_temp = 1.0 if has_temps else float(temperature)

        if self.has_requests:
            if slots is None:
                raise ValueError("PreparedVPTreeVerifier with requests requires runtime slots")
            slots_c = slots.to(device=device, dtype=torch.int32).contiguous()
            params = self.requests.parameters
            top_k_t = self.requests.top_k
            histogram = self.requests.histogram
            grammar_mask = self.requests.grammar_mask
            grammar_enabled = self.requests.grammar_enabled
            capacity = int(self.requests.capacity)
            hist_stride = int(histogram.stride(0))
            mask_stride = int(grammar_mask.stride(0))
        else:
            slots_c = depths_flat
            params = logits_flat
            top_k_t = depths_flat
            histogram = depths_flat
            grammar_mask = depths_flat
            grammar_enabled = depths_flat
            capacity = 1
            hist_stride = 0
            mask_stride = 0

        scores = (
            torch.empty((self.rows, self.local_vocab), dtype=torch.float32, device=device)
            if self.apply_filters or need_scores
            else logits_flat
        )
        partials = torch.empty((self.rows, self.partial_words, self.score_blocks), dtype=torch.float32, device=device)
        raw_partials = (
            torch.empty((self.rows, 2, self.score_blocks), dtype=torch.float32, device=device)
            if (self.apply_filters and self.compute_raw_lse)
            else partials
        )
        summary1 = torch.empty((self.rows, self.summary_words), dtype=torch.float32, device=device)

        score_warps = 8 if self.score_block >= 1024 else 4
        torch.library.wrap_triton(_vp_tree_gumbel_score_kernel)[(self.rows, self.score_blocks)](
            logits_flat,
            self.vocab_offset,
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            depths_flat,
            active_b,
            seeds_c,
            root_pos_c,
            slots_c,
            params,
            top_k_t,
            histogram,
            grammar_mask,
            grammar_enabled,
            temps_t,
            scores,
            partials,
            raw_partials,
            logits_flat.stride(0),
            hist_stride,
            mask_stride,
            NODES=nodes,
            LOCAL_V=self.local_vocab,
            VOCAB=self.vocab_size,
            CAPACITY=capacity,
            BLOCK_V=self.score_block,
            BLOCKS=self.score_blocks,
            PARTIAL_WORDS=self.partial_words,
            HAS_REQUESTS=self.has_requests,
            APPLY_FILTERS=self.apply_filters,
            WRITE_SCORES=self.apply_filters or need_scores,
            COMPUTE_RAW_LSE=self.compute_raw_lse,
            HAS_TEMPERATURES=has_temps,
            FIXED_TEMP=fixed_temp,
            num_warps=score_warps,
        )
        torch.library.wrap_triton(_vp_tree_reduce_summary_kernel)[(self.rows,)](
            partials,
            raw_partials,
            summary1,
            slots_c,
            BLOCKS=self.score_blocks,
            BLOCK_T=self.block_t,
            PARTIAL_WORDS=self.partial_words,
            SUMMARY_WORDS=self.summary_words,
            HAS_GATE=False,
            APPLY_FILTERS=self.apply_filters,
            COMPUTE_RAW_LSE=self.compute_raw_lse,
            num_warps=1,
        )
        if guide:
            from .foresight_gsi import compute_target_topk_entropy_and_proto_score, pack_vp_summary_foresight_slots

            local_ids = self.vocab_offset + torch.arange(self.local_vocab, device=device)
            entropy, cosine = compute_target_topk_entropy_and_proto_score(
                logits_flat.masked_fill(local_ids >= self.vocab_size, -torch.inf), hidden_last, code_prototype,
            )
            pack_vp_summary_foresight_slots(summary1, entropy, cosine, cfg=cfg)
        if self.world_size == 1:
            gathered1 = summary1
        elif self._use_gather_fn:
            gathered1 = self._gather_fn(summary1)
        else:
            gathered1 = self.gather(summary1)

        active_gate = None
        gathered2 = gathered1
        if self.apply_filters:
            from .vocabulary_filter import filter_scores

            def _single_gather(src, output=None, gate=None):
                if output is None:
                    return src.clone()
                output.copy_(src)
                return output

            f_gather = (
                _single_gather
                if self.world_size == 1
                else (self._filter_gather_fn if self._use_gather_fn else self.filter_gather)
            )
            active_gate = filter_scores(
                scores,
                None,
                partials,
                gathered1,
                slots_c,
                params,
                top_k_t,
                f_gather,
                width=nodes,
                vocabulary=self.vocab_size,
                world=self.world_size,
            )
            torch.library.wrap_triton(_vp_tree_post_filter_gumbel_kernel)[(self.rows, self.score_blocks)](
                scores,
                self.vocab_offset,
                depths_flat,
                active_b,
                seeds_c,
                root_pos_c,
                slots_c,
                params,
                temps_t,
                partials,
                active_gate,
                NODES=nodes,
                LOCAL_V=self.local_vocab,
                VOCAB=self.vocab_size,
                CAPACITY=capacity,
                BLOCK_V=self.score_block,
                BLOCKS=self.score_blocks,
                PARTIAL_WORDS=self.partial_words,
                HAS_REQUESTS=self.has_requests,
                HAS_TEMPERATURES=has_temps,
                FIXED_TEMP=fixed_temp,
                num_warps=score_warps,
            )
            summary2 = torch.empty((self.rows, self.summary_words), dtype=torch.float32, device=device)
            torch.library.wrap_triton(_vp_tree_reduce_summary_kernel)[(self.rows,)](
                partials,
                raw_partials,
                summary2,
                active_gate,
                BLOCKS=self.score_blocks,
                BLOCK_T=self.block_t,
                PARTIAL_WORDS=self.partial_words,
                SUMMARY_WORDS=self.summary_words,
                HAS_GATE=True,
                APPLY_FILTERS=True,
                COMPUTE_RAW_LSE=False,
                num_warps=1,
            )
            if self.world_size == 1:
                gathered2 = summary2
            elif self._use_gather_fn:
                gathered2 = f_gather(summary2, gate=active_gate)
            else:
                gathered2 = self.filter_gather(summary2, gate=active_gate)

        sampled_flat = torch.empty((self.rows,), dtype=torch.int64, device=device)
        dist_ok_flat = torch.empty((self.rows,), dtype=torch.bool, device=device)
        raw_lse_flat = (
            torch.empty((self.rows,), dtype=torch.float32, device=device)
            if self.compute_raw_lse
            else summary1
        )
        torch.library.wrap_triton(_vp_tree_pick_winner_kernel)[(self.rows,)](
            gathered1,
            gathered2,
            depths_flat,
            active_b,
            active_gate if active_gate is not None else slots_c,
            sampled_flat,
            dist_ok_flat,
            raw_lse_flat,
            NODES=nodes,
            WORLD=self.world_size,
            RANK_PAD=self.rank_pad,
            SUMMARY_WORDS=self.summary_words,
            HAS_GATE=active_gate is not None,
            COMPUTE_RAW_LSE=self.compute_raw_lse,
            num_warps=1,
        )
        sampled_tokens = sampled_flat.view(batch, nodes)
        if guide or stochastic:
            from .foresight_gsi import guide_vp_samples, traversal_vp_samples

            enabled = active_b & (seeds_c >= 0)
            if self.has_requests:
                enabled &= params.reshape(-1, 6)[slots_c.long().clamp(0, capacity - 1), 0] > 0
            else:
                enabled &= (temps_t if has_temps else fixed_temp) > 0
            # Negative stream ids are disjoint from the stock vocabulary Gumbels.
            streams = -1 - torch.arange(2 if stochastic else nodes, device=device)
            uniforms = (murmur3_hash32_cpu(seeds_c[:, None], root_pos_c[:, None], streams).double() + 0.5) / 2**32
            if stochastic:
                if target_probs is None:
                    target_probs = scores[:, :self.vocab_size].view(batch, nodes, -1).softmax(-1).nan_to_num(0.0)
                sampled_tokens = traversal_vp_samples(
                    tree, sampled_tokens, target_probs, draft_probs, uniforms, enabled, cfg, phase, gathered1,
                )
            else:
                if target_edge_log_probs is None:
                    local = scores.view(batch, nodes, -1)
                    parent = tree.parents.long().clamp_min(0)
                    rows = torch.arange(batch, device=device)[:, None]
                    incoming = local[rows, parent, tree.tokens.long().clamp(0, self.vocab_size - 1)]
                    target_edge_log_probs = incoming - local.logsumexp(-1).gather(1, parent)
                sampled_tokens = guide_vp_samples(
                    tree, sampled_tokens, gathered1, target_edge_log_probs, uniforms, enabled, cfg,
                )

        return _run_tree_walk_accept(
            tree,
            sampled_tokens=sampled_tokens,
            active=active_b,
            token_limits=token_limits,
            row_slot_ids=slots_c if (self.has_requests or eos_ids is not None) else None,
            eos_ids=eos_ids,
            eos_counts=eos_counts,
            carry_block=carry_block,
            dist_ok_per_node=dist_ok_flat.view(batch, nodes),
            raw_lse=raw_lse_flat.view(batch, nodes) if self.compute_raw_lse else None,
        )


# ---------------------------------------------------------------------------
# Rank-0 Authoritative Speculative Tree Broadcast (TP Consensus)
# ---------------------------------------------------------------------------


def tree_broadcast_words_per_row(width: int, confidence_width: int = 0) -> int:
    """Return packed 32-bit word count per batch row for ``PreparedTreeBroadcast``."""
    w = int(width)
    cw = max(0, int(confidence_width))
    if w < 1:
        raise ValueError(f"Tree broadcast width must be >= 1, got {w}")
    # Layout per batch row: [length, selected_budget, root_pos_lo, root_pos_hi,
    # tokens(W), parents(W), depths(W), reach_probs(W), conf_reach_probs(CW), conf_depths(CW)].
    return 4 + 4 * w + 2 * cw


def create_tree_broadcast_runtime(
    group,
    device,
    *,
    max_batch: int = 2,
    max_width: int = 16,
    max_confidence_width: int = 16,
    ipc=None,
):
    """Allocate a dedicated PCIe all-gather channel sized for ``PreparedTreeBroadcast``."""
    import torch.distributed as dist

    from .collectives import create_all_gather_runtime

    world_size = dist.get_world_size(group)
    words = int(max_batch) * tree_broadcast_words_per_row(max_width, max_confidence_width)
    # DcpAllToAll column partitions require 64-BF16-column alignment per rank (32 FP32 words).
    bf16_per_rank = triton.cdiv(words * 2, 64) * 64
    return create_all_gather_runtime(
        group,
        device,
        max_rows=1,
        columns=bf16_per_rank * world_size,
        ipc=ipc,
    )


@triton.jit
def _rank0_gather_word_offset(flat_idx, PACKET_ROW_WORDS: tl.constexpr, WORLD: tl.constexpr):
    """Map logical flat word index into rank 0's slice of a ``[rows, WORLD * PACKET_ROW_WORDS]`` gather buffer."""
    return (flat_idx // PACKET_ROW_WORDS) * (WORLD * PACKET_ROW_WORDS) + (flat_idx % PACKET_ROW_WORDS)


@triton.jit
def _tree_broadcast_pack_kernel(
    Tokens,
    Parents,
    Depths,
    Positions,
    Lengths,
    ReachProbs,
    SelectedBudget,
    ConfReachProbs,
    ConfDepths,
    Packet,
    W: tl.constexpr,
    BW: tl.constexpr,
    CW: tl.constexpr,
    BCW: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TOTAL_WORDS: tl.constexpr,
    PACKET_TOTAL_WORDS: tl.constexpr,
    HAS_REACH: tl.constexpr,
    HAS_SEL_BUDGET: tl.constexpr,
    HAS_CONF: tl.constexpr,
):
    """Pack a ``DraftTreeBatch`` into a contiguous 32-bit word slab inside an FP32 transport buffer."""
    b = tl.program_id(0).to(tl.int64)
    pkt_i32 = Packet.to(tl.pointer_type(tl.int32))
    base = b * ROW_STRIDE

    length = tl.load(Lengths + b).to(tl.int32)
    sel_bud = tl.load(SelectedBudget + b).to(tl.int32) if HAS_SEL_BUDGET else tl.full((), 0, dtype=tl.int32)
    root_pos = tl.load(Positions + b * W).to(tl.int64)
    rp_lo = (root_pos & 0xFFFFFFFF).to(tl.uint32).to(tl.int32, bitcast=True)
    rp_hi = ((root_pos >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.int32, bitcast=True)

    tl.store(pkt_i32 + base + 0, length)
    tl.store(pkt_i32 + base + 1, sel_bud)
    tl.store(pkt_i32 + base + 2, rp_lo)
    tl.store(pkt_i32 + base + 3, rp_hi)

    n = tl.arange(0, BW)
    nm = n < W
    tok = tl.load(Tokens + b * W + n, mask=nm, other=0).to(tl.int32)
    par = tl.load(Parents + b * W + n, mask=nm, other=-1).to(tl.int32)
    dep = tl.load(Depths + b * W + n, mask=nm, other=-1).to(tl.int32)
    tl.store(pkt_i32 + base + 4 + n, tok, mask=nm)
    tl.store(pkt_i32 + base + 4 + W + n, par, mask=nm)
    tl.store(pkt_i32 + base + 4 + 2 * W + n, dep, mask=nm)

    if HAS_REACH:
        rp = tl.load(ReachProbs + b * W + n, mask=nm, other=0.0).to(tl.float32).to(tl.int32, bitcast=True)
        tl.store(pkt_i32 + base + 4 + 3 * W + n, rp, mask=nm)
    else:
        tl.store(pkt_i32 + base + 4 + 3 * W + n, 0, mask=nm)

    if HAS_CONF:
        cn = tl.arange(0, BCW)
        cnm = cn < CW
        crp = tl.load(ConfReachProbs + b * CW + cn, mask=cnm, other=0.0).to(tl.float32).to(tl.int32, bitcast=True)
        cdep = tl.load(ConfDepths + b * CW + cn, mask=cnm, other=-1).to(tl.int32)
        tl.store(pkt_i32 + base + 4 + 4 * W + cn, crp, mask=cnm)
        tl.store(pkt_i32 + base + 4 + 4 * W + CW + cn, cdep, mask=cnm)

    if PACKET_TOTAL_WORDS > TOTAL_WORDS:
        if b == 0:
            for p0 in tl.static_range(TOTAL_WORDS, PACKET_TOTAL_WORDS, 64):
                pi = p0 + tl.arange(0, 64)
                tl.store(pkt_i32 + pi, 0, mask=pi < PACKET_TOTAL_WORDS)


@triton.jit
def _tree_broadcast_unpack_kernel(
    Gathered,
    Starts,
    OutTokens,
    OutParents,
    OutDepths,
    OutPositions,
    OutLengths,
    OutReachProbs,
    OutSelectedBudget,
    OutConfReachProbs,
    OutConfDepths,
    W: tl.constexpr,
    BW: tl.constexpr,
    CW: tl.constexpr,
    BCW: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    PACKET_ROW_WORDS: tl.constexpr,
    WORLD: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    HAS_REACH: tl.constexpr,
    HAS_SEL_BUDGET: tl.constexpr,
    HAS_CONF: tl.constexpr,
):
    """Unpack rank 0's gathered words into bit-identical ``DraftTreeBatch`` buffers across all TP ranks."""
    b = tl.program_id(0).to(tl.int64)
    g_i32 = Gathered.to(tl.pointer_type(tl.int32))
    base = b * ROW_STRIDE

    length = tl.load(g_i32 + _rank0_gather_word_offset(base + 0, PACKET_ROW_WORDS, WORLD))
    tl.store(OutLengths + b, length)
    if HAS_SEL_BUDGET:
        sel_bud = tl.load(g_i32 + _rank0_gather_word_offset(base + 1, PACKET_ROW_WORDS, WORLD))
        tl.store(OutSelectedBudget + b, sel_bud)

    if HAS_STARTS:
        root_pos = tl.load(Starts + b).to(tl.int64)
    else:
        rp_lo = (
            tl.load(g_i32 + _rank0_gather_word_offset(base + 2, PACKET_ROW_WORDS, WORLD))
            .to(tl.uint32, bitcast=True)
            .to(tl.uint64)
            .to(tl.int64)
        )
        rp_hi = tl.load(g_i32 + _rank0_gather_word_offset(base + 3, PACKET_ROW_WORDS, WORLD)).to(tl.int64)
        root_pos = (rp_hi << 32) | rp_lo

    n = tl.arange(0, BW)
    nm = n < W
    tok_i32 = tl.load(g_i32 + _rank0_gather_word_offset(base + 4 + n, PACKET_ROW_WORDS, WORLD), mask=nm, other=0)
    par_i32 = tl.load(g_i32 + _rank0_gather_word_offset(base + 4 + W + n, PACKET_ROW_WORDS, WORLD), mask=nm, other=-1)
    dep_i32 = tl.load(
        g_i32 + _rank0_gather_word_offset(base + 4 + 2 * W + n, PACKET_ROW_WORDS, WORLD), mask=nm, other=-1
    )
    pos_i64 = tl.where(dep_i32 >= 0, root_pos + dep_i32.to(tl.int64), -1)

    tl.store(OutTokens + b * W + n, tok_i32.to(tl.int64), mask=nm)
    tl.store(OutParents + b * W + n, par_i32, mask=nm)
    tl.store(OutDepths + b * W + n, dep_i32, mask=nm)
    tl.store(OutPositions + b * W + n, pos_i64, mask=nm)

    if HAS_REACH:
        rp_i32 = tl.load(
            g_i32 + _rank0_gather_word_offset(base + 4 + 3 * W + n, PACKET_ROW_WORDS, WORLD), mask=nm, other=0
        )
        tl.store(OutReachProbs + b * W + n, rp_i32.to(tl.float32, bitcast=True), mask=nm)

    if HAS_CONF:
        cn = tl.arange(0, BCW)
        cnm = cn < CW
        crp_i32 = tl.load(
            g_i32 + _rank0_gather_word_offset(base + 4 + 4 * W + cn, PACKET_ROW_WORDS, WORLD), mask=cnm, other=0
        )
        cdep_i32 = tl.load(
            g_i32 + _rank0_gather_word_offset(base + 4 + 4 * W + CW + cn, PACKET_ROW_WORDS, WORLD), mask=cnm, other=-1
        )
        tl.store(OutConfReachProbs + b * CW + cn, crp_i32.to(tl.float32, bitcast=True), mask=cnm)
        tl.store(OutConfDepths + b * CW + cn, cdep_i32, mask=cnm)


class PreparedTreeBroadcast:
    """Broadcast rank 0's ``DraftTreeBatch`` to all TP ranks through one prepared word AllGather.

    Eliminates cross-rank speculative tree divergence caused by near-tie flips in replicated
    LiteTree scoring or best-first tree construction. On every rank, ``pack`` serializes the
    local ``DraftTreeBatch`` into a compact 32-bit word slab, one prepared ``PreparedAllGather``
    exchanges slabs over a caller-owned channel (PCIe ``DcpAllToAll``, RoCE, or mock ``gather_fn``),
    and ``unpack`` reconstructs a bit-identical ``DraftTreeBatch`` exclusively from rank 0's slice.
    When ``world_size <= 1`` without ``gather_fn``, calls are a zero-cost no-op.
    """

    def __init__(
        self,
        *,
        batch: int,
        width: int,
        confidence_width: int | None = None,
        world_size: int,
        device: torch.device | str,
        runtime=None,
        session=None,
        coordinator=None,
        name: str = "tree_broadcast",
        gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        packet_row_words: int | None = None,
    ) -> None:
        dev = torch.device(device)
        self.batch = int(batch)
        self.width = int(width)
        self.confidence_width = self.width if confidence_width is None else max(0, int(confidence_width))
        self.world_size = int(world_size)
        if self.batch < 1 or self.width < 1:
            raise ValueError(f"PreparedTreeBroadcast requires positive batch and width, got {(self.batch, self.width)}")
        self.row_stride = tree_broadcast_words_per_row(self.width, self.confidence_width)
        self.total_words = self.batch * self.row_stride
        self._bw = max(16, triton.next_power_of_2(self.width))
        self._bcw = max(16, triton.next_power_of_2(max(1, self.confidence_width)))

        self._use_gather_fn = gather_fn is not None
        self._gather_fn = gather_fn
        self._noop = (self.world_size <= 1) and (not self._use_gather_fn)
        self.gather = None

        if self._noop:
            self._gather_rows = 1
            self._packet_row_words = ((self.total_words + 3) // 4) * 4
            self._packet_total_words = self._packet_row_words
            return

        if self._use_gather_fn:
            if packet_row_words is not None:
                prw = int(packet_row_words)
                if prw < 4:
                    raise ValueError(f"packet_row_words must be >= 4, got {prw}")
                self._packet_row_words = prw
                self._gather_rows = triton.cdiv(self.total_words, prw)
            else:
                self._gather_rows = 1
                self._packet_row_words = ((self.total_words + 3) // 4) * 4
            self._packet_total_words = self._gather_rows * self._packet_row_words
            return

        if runtime is None:
            raise ValueError("PreparedTreeBroadcast requires runtime when world_size > 1")
        from .collectives import PreparedAllGather, _roce

        if _roce(runtime):
            self._packet_row_words = ((self.total_words + 3) // 4) * 4
            self._gather_rows = 1
        else:
            bf16_cols = int(runtime.heads_per_rank) * int(runtime.query_head_dim)
            if bf16_cols < 2 or (bf16_cols % 2) != 0:
                raise ValueError(f"PreparedTreeBroadcast requires even BF16 channel columns, got {bf16_cols}")
            self._packet_row_words = bf16_cols // 2
            self._gather_rows = triton.cdiv(self.total_words, self._packet_row_words)
            if self._gather_rows > int(runtime.max_batch_size):
                raise ValueError(
                    f"PreparedTreeBroadcast needs {self._gather_rows} rows of {self._packet_row_words} words, "
                    f"exceeding runtime.max_batch_size={runtime.max_batch_size}"
                )
        self._packet_total_words = self._gather_rows * self._packet_row_words
        pkt_ex = torch.zeros((self._gather_rows, self._packet_row_words), dtype=torch.float32, device=dev)
        out_ex = torch.zeros(
            (self._gather_rows, self.world_size * self._packet_row_words), dtype=torch.float32, device=dev
        )
        self.gather = PreparedAllGather(
            pkt_ex,
            out_ex,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.gather",
        ).functional(session=session)

    def __call__(
        self,
        tree: DraftTreeBatch,
        starts: torch.Tensor | None = None,
    ) -> DraftTreeBatch:
        if self._noop:
            return tree
        batch, width = (int(x) for x in tree.tokens.shape)
        if batch != self.batch or width != self.width:
            raise ValueError(f"Expected tree [{self.batch}, {self.width}], got {(batch, width)}")

        has_reach = tree.reach_probs is not None
        has_sel = tree.selected_budget is not None
        has_conf = (tree.confidence_reach_probs is not None) and (tree.confidence_depths is not None)
        if has_conf:
            assert tree.confidence_reach_probs is not None and tree.confidence_depths is not None
            cw = int(tree.confidence_reach_probs.shape[1])
            if cw != self.confidence_width or tuple(tree.confidence_depths.shape) != (batch, cw):
                raise ValueError(
                    f"Expected confidence tensors [{batch}, {self.confidence_width}], got "
                    f"{tuple(tree.confidence_reach_probs.shape)} and {tuple(tree.confidence_depths.shape)}"
                )

        device = tree.tokens.device
        tokens_c = tree.tokens.contiguous()
        parents_c = tree.parents.to(torch.int32).contiguous()
        depths_c = tree.depths.to(torch.int32).contiguous()
        positions_c = tree.positions.to(torch.int64).contiguous()
        lengths_c = tree.lengths.to(torch.int32).contiguous()

        if tokens_c.is_cuda:
            packet = torch.empty((self._gather_rows, self._packet_row_words), dtype=torch.float32, device=device)
            reach_in = tree.reach_probs.float().contiguous() if has_reach else packet
            sel_in = tree.selected_budget.to(torch.int32).contiguous() if has_sel else lengths_c
            conf_rp_in = tree.confidence_reach_probs.float().contiguous() if has_conf else packet
            conf_dep_in = tree.confidence_depths.to(torch.int32).contiguous() if has_conf else depths_c

            torch.library.wrap_triton(_tree_broadcast_pack_kernel)[(batch,)](
                tokens_c,
                parents_c,
                depths_c,
                positions_c,
                lengths_c,
                reach_in,
                sel_in,
                conf_rp_in,
                conf_dep_in,
                packet,
                W=width,
                BW=self._bw,
                CW=self.confidence_width,
                BCW=self._bcw,
                ROW_STRIDE=self.row_stride,
                TOTAL_WORDS=self.total_words,
                PACKET_TOTAL_WORDS=self._packet_total_words,
                HAS_REACH=has_reach,
                HAS_SEL_BUDGET=has_sel,
                HAS_CONF=has_conf,
                num_warps=1,
            )

            gathered = self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)

            out_tokens = torch.empty((batch, width), dtype=torch.int64, device=device)
            out_parents = torch.empty((batch, width), dtype=torch.int32, device=device)
            out_depths = torch.empty((batch, width), dtype=torch.int32, device=device)
            out_positions = torch.empty((batch, width), dtype=torch.int64, device=device)
            out_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
            out_reach = torch.empty((batch, width), dtype=torch.float32, device=device) if has_reach else packet
            out_sel = torch.empty((batch,), dtype=torch.int32, device=device) if has_sel else out_lengths
            out_conf_rp = (
                torch.empty((batch, self.confidence_width), dtype=torch.float32, device=device) if has_conf else packet
            )
            out_conf_dep = (
                torch.empty((batch, self.confidence_width), dtype=torch.int32, device=device)
                if has_conf
                else out_depths
            )
            has_starts = starts is not None
            starts_arg = starts.to(device=device, dtype=torch.int64).reshape(batch).contiguous() if has_starts else positions_c

            torch.library.wrap_triton(_tree_broadcast_unpack_kernel)[(batch,)](
                gathered,
                starts_arg,
                out_tokens,
                out_parents,
                out_depths,
                out_positions,
                out_lengths,
                out_reach,
                out_sel,
                out_conf_rp,
                out_conf_dep,
                W=width,
                BW=self._bw,
                CW=self.confidence_width,
                BCW=self._bcw,
                ROW_STRIDE=self.row_stride,
                PACKET_ROW_WORDS=self._packet_row_words,
                WORLD=self.world_size,
                HAS_STARTS=has_starts,
                HAS_REACH=has_reach,
                HAS_SEL_BUDGET=has_sel,
                HAS_CONF=has_conf,
                num_warps=1,
            )

            return DraftTreeBatch(
                tokens=out_tokens,
                parents=out_parents,
                depths=out_depths,
                positions=out_positions,
                lengths=out_lengths,
                reach_probs=out_reach if has_reach else None,
                selected_budget=out_sel if has_sel else None,
                confidence_reach_probs=out_conf_rp if has_conf else None,
                confidence_depths=out_conf_dep if has_conf else None,
            )

        # CPU fallback preserving exact packet layout and rank-0 selection for unit tests.
        pkt_i32 = torch.zeros((self._packet_total_words,), dtype=torch.int32, device=device)
        for b in range(batch):
            base = b * self.row_stride
            pkt_i32[base + 0] = lengths_c[b]
            pkt_i32[base + 1] = tree.selected_budget[b].to(torch.int32) if has_sel else 0
            rpos_val = int(positions_c[b, 0].item())
            lo_u32 = rpos_val & 0xFFFFFFFF
            hi_u32 = (rpos_val >> 32) & 0xFFFFFFFF
            pkt_i32[base + 2] = lo_u32 - 0x100000000 if lo_u32 >= 0x80000000 else lo_u32
            pkt_i32[base + 3] = hi_u32 - 0x100000000 if hi_u32 >= 0x80000000 else hi_u32
            pkt_i32[base + 4 : base + 4 + width] = tokens_c[b].to(torch.int32)
            pkt_i32[base + 4 + width : base + 4 + 2 * width] = parents_c[b]
            pkt_i32[base + 4 + 2 * width : base + 4 + 3 * width] = depths_c[b]
            if has_reach:
                pkt_i32[base + 4 + 3 * width : base + 4 + 4 * width] = tree.reach_probs[b].float().contiguous().view(torch.int32)
            if has_conf:
                cw = self.confidence_width
                pkt_i32[base + 4 + 4 * width : base + 4 + 4 * width + cw] = (
                    tree.confidence_reach_probs[b].float().contiguous().view(torch.int32)
                )
                pkt_i32[base + 4 + 4 * width + cw : base + 4 + 4 * width + 2 * cw] = (
                    tree.confidence_depths[b].to(torch.int32).contiguous()
                )
        packet = pkt_i32.view(self._gather_rows, self._packet_row_words).view(torch.float32)
        gathered = self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
        r0_words = gathered.view(self._gather_rows, self.world_size, self._packet_row_words)[:, 0, :].reshape(-1).view(torch.int32)

        out_tokens = torch.empty((batch, width), dtype=torch.int64, device=device)
        out_parents = torch.empty((batch, width), dtype=torch.int32, device=device)
        out_depths = torch.empty((batch, width), dtype=torch.int32, device=device)
        out_positions = torch.empty((batch, width), dtype=torch.int64, device=device)
        out_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
        out_reach = torch.empty((batch, width), dtype=torch.float32, device=device) if has_reach else None
        out_sel = torch.empty((batch,), dtype=torch.int32, device=device) if has_sel else None
        out_conf_rp = torch.empty((batch, self.confidence_width), dtype=torch.float32, device=device) if has_conf else None
        out_conf_dep = torch.empty((batch, self.confidence_width), dtype=torch.int32, device=device) if has_conf else None

        for b in range(batch):
            base = b * self.row_stride
            out_lengths[b] = r0_words[base + 0]
            if out_sel is not None:
                out_sel[b] = r0_words[base + 1]
            if starts is not None:
                root_pos = int(starts.reshape(batch)[b].item())
            else:
                lo = int(r0_words[base + 2].item()) & 0xFFFFFFFF
                hi = int(r0_words[base + 3].item())
                root_pos = (hi << 32) | lo
            out_tokens[b] = r0_words[base + 4 : base + 4 + width].to(torch.int64)
            out_parents[b] = r0_words[base + 4 + width : base + 4 + 2 * width]
            out_depths[b] = r0_words[base + 4 + 2 * width : base + 4 + 3 * width]
            out_positions[b] = torch.where(out_depths[b] >= 0, root_pos + out_depths[b].to(torch.int64), -1)
            if out_reach is not None:
                out_reach[b] = r0_words[base + 4 + 3 * width : base + 4 + 4 * width].contiguous().view(torch.float32)
            if out_conf_rp is not None and out_conf_dep is not None:
                cw = self.confidence_width
                out_conf_rp[b] = r0_words[base + 4 + 4 * width : base + 4 + 4 * width + cw].contiguous().view(torch.float32)
                out_conf_dep[b] = r0_words[base + 4 + 4 * width + cw : base + 4 + 4 * width + 2 * cw]
        return DraftTreeBatch(
            tokens=out_tokens,
            parents=out_parents,
            depths=out_depths,
            positions=out_positions,
            lengths=out_lengths,
            reach_probs=out_reach,
            selected_budget=out_sel,
            confidence_reach_probs=out_conf_rp,
            confidence_depths=out_conf_dep,
        )


def map_tree_sample_indices_to_accepted_path(
    base_sample_indices: torch.Tensor,
    path_nodes: torch.Tensor,
    *,
    batch: int,
    width: int,
) -> torch.Tensor:
    """Remap verification sample_indices along accepted tree path nodes for Helios logprob commit."""
    grid = base_sample_indices.view(batch, width)
    safe_nodes = path_nodes.to(torch.int64).clamp(0, width - 1)
    return grid.gather(1, safe_nodes).reshape(-1).contiguous()


__all__ = [
    "TREEHEAD_TO_HYPERFLARE_MAP",
    "LiteTreeConfig",
    "MarkovFusionSidecar",
    "LiteTreeWeights",
    "LiteTreeRootState",
    "LiteTreeHiddenState",
    "DraftTreeBatch",
    "TreeVerificationResult",
    "make_markov_logits_fn",
    "build_markov_coupled_shortlists",
    "PreparedVPMarkovShortlists",
    "PreparedPipelinedShortlistLiteTree",
    "run_shortlists_and_score_pipelined",
    "PreparedVPTreeVerifier",
    "PreparedTreeBroadcast",
    "tree_broadcast_words_per_row",
    "create_tree_broadcast_runtime",
    "PreparedLiteTreeScorer",
    "litetree_expected_head_shapes",
    "murmur3_hash32",
    "gumbel32",
    "murmur3_hash32_cpu",
    "gumbel32_cpu",
    "hedge_scores_batched",
    "compute_tree_depth_survival_confidence",
    "build_best_first_trees_batched",
    "sample_and_match_tree_verify",
    "map_tree_sample_indices_to_accepted_path",
]
