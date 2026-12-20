#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 DP2 x TP4 trainable model core, Engram CPU offload, and SoloSpec data/loss.

Implements the exact DeepSeek-V4.1-Flash-1214 architecture (`dsv41_meta/inference/model.py`)
for frozen-base LoRA training on 8x NVIDIA B200 (`DP2 x TP4` or `DP8`) and CPU smoke tests:

- `ProcessMesh`: constructs `DP x TP` communicators cleanly with single-process fallback.
- `DSV41Config`: parses HF `config.json`, `inference/config.json`, or synthetic tiny configs.
- `CPUOffloadedEngramEmbedding` & `DSV41Engram`: keeps FP8+UE8M0 n-gram hash tables
  (`188.83 GiB / DP replica`) sharded in pinned host RAM and disables the Engram gate cleanly on
  noisy draft rows (`engram_mask=False`) with zero hash-state mutation.
- `DSV41Attention` & `DSV41DSparkAttention`: out-of-place differentiable RoPE (supporting per-window
  positions `[W, L]`), sliding-window KV (`128`), CSA2 compressed KV (`compress_ratios`,
  `kv_source_layers`, `index_source_layers`, `candidate_source_layer`), learnable `attn_sink`,
  block-diagonal `wo_a`, and row-selective LoRA on `wq_a`, `wq_b`, `wkv`, `wo_b`.
- `DSV41MoE`: frozen MXFP4 routed experts + FP8 shared expert with exact `sqrtsoftplus` + `noaux_tc`
  routing, supporting exact verifier `top_k=6` alongside draft `shared_topk` (SoloSpec weighted
  block voting) or `pvd_truncated` (`truncate_pvd_draft_topk_inplace` semantics).
- `DSV41Block` & `DSV41DSparkBlock`: differentiable `mHC` (`hc_mult=4`, Sinkhorn) with per-layer
  activation checkpointing and independent `[V | P' | D]` residual lanes.
- `DSV41Model`: unified clean-prefix verifier pass, packed One-Pass `[V | P' | D]` draft pass,
  native `DSpark` MTP forward, and zero-copy streaming HF safetensors loader.
- Shared SoloSpec data utilities (`SoloSpecCorpusDataset`, `LengthWeightedSampler`, `collate_solospec`)
  and exact loss primitives (`solospec_el_loss`, `solospec_ce_decay_loss`, `solospec_tv_ce`).
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import re
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import safe_open
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from fp4_fp8_frozen_autograd import (
    FP4_BLOCK_SIZE,
    FP8_BLOCK_SIZE,
    FP8_E4M3_MAX,
    FrozenGroupedMXFP4MoEFn,
    FrozenQuantLinear,
    FullParamMXFP8Linear,
    RowSelectiveLoRALinear,
    TrainableMXFP8Linear,
    _bf16_default_dtype,
    _encode_e2m1_nibbles,
    _fp4_lut,
    _try_load_native_kernels,
    default_dequant_chunk_n,
    dequant_fp8_e8m0,
    dequant_mxfp8_1x32,
    e8m0_to_float32,
    fake_act_quant_fp8_e8m0,
    fused_hc_split_sinkhorn_triton,
    grouped_moe_forward_no_grad,
    quantize_fp8_e8m0,
    quantize_mxfp4_e8m0,
    quantize_mxfp8_1x32,
    quantize_mxfp8_1x32_ste,
    set_module_fp8_qat,
    set_module_lora_enabled,
    set_module_qat_granularity,
    set_qat_freeze_scales,
    tp_copy_to_region,
    tp_gather_from_region,
    tp_reduce_from_region,
)

DraftRoutingMode = Literal["none", "verifier_pool", "shared_topk", "pvd_truncated"]
_NATIVE_SPARSE_ATTN_FAILED = False
_COMPILED_OPS_ENABLED = False

# Exact SoloSpec author vote weights for draft rows 1, 2, ... (Model-Optimizer qwen3_5_moe/modeling_solospec.py:50).
SOLOSPEC_ROW_VOTES = (
    10.0,
    8.0,
    7.0,
    6.0,
    5.0,
    4.0,
    3.0,
    2.5,
    2.0,
    1.5,
    *([1.0] * 10),
    *([0.5] * 12),
)


# ---------------------------------------------------------------------------
# DP x TP Process Mesh & Distributed Helpers
# ---------------------------------------------------------------------------


@dataclass
class ProcessMesh:
    """2D Data-Parallel x Tensor-Parallel communicator mesh."""

    global_rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    dp_rank: int = 0
    dp_size: int = 1
    tp_rank: int = 0
    tp_size: int = 1
    dp_group: Any = None
    tp_group: Any = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @property
    def is_main(self) -> bool:
        return self.global_rank == 0

    @property
    def is_dp_main(self) -> bool:
        return self.dp_rank == 0

    @property
    def is_tp_main(self) -> bool:
        return self.tp_rank == 0

    @classmethod
    def setup(cls, tp_size: int = 1, device_override: str | None = None) -> "ProcessMesh":
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            global_rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            local_rank = int(os.environ.get("LOCAL_RANK", global_rank))
            use_cuda = torch.cuda.is_available() and device_override != "cpu"
            backend = "nccl" if use_cuda else "gloo"
            if use_cuda:
                torch.cuda.set_device(local_rank)
                device = torch.device(f"cuda:{local_rank}")
            else:
                device = torch.device(device_override or "cpu")
            if not dist.is_initialized():
                dist.init_process_group(backend=backend)
        else:
            global_rank, world_size, local_rank = 0, 1, 0
            if device_override:
                device = torch.device(device_override)
            else:
                device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        if world_size % tp_size != 0:
            raise ValueError(f"world_size={world_size} must be divisible by tp_size={tp_size}")
        dp_size = world_size // tp_size
        dp_rank = global_rank // tp_size
        tp_rank = global_rank % tp_size

        tp_group = None
        dp_group = None
        if dist.is_initialized() and world_size > 1:
            for d in range(dp_size):
                ranks = list(range(d * tp_size, (d + 1) * tp_size))
                grp = dist.new_group(ranks)
                if d == dp_rank:
                    tp_group = grp
            for t in range(tp_size):
                ranks = [d * tp_size + t for d in range(dp_size)]
                grp = dist.new_group(ranks)
                if t == tp_rank:
                    dp_group = grp

        return cls(
            global_rank=global_rank,
            world_size=world_size,
            local_rank=local_rank,
            dp_rank=dp_rank,
            dp_size=dp_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            dp_group=dp_group,
            tp_group=tp_group,
            device=device,
        )

    def sync_dp_grads_and_scale(self, params: list[nn.Parameter], local_units: float) -> float:
        """All-reduce gradients across DP replicas and divide by global `(window, pass)` units."""
        units_t = torch.tensor([float(local_units)], dtype=torch.float64, device=self.device)
        if self.dp_group is not None and dist.is_initialized() and self.dp_size > 1:
            dist.all_reduce(units_t, op=dist.ReduceOp.SUM, group=self.dp_group)
            for p in params:
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    # Materialize zero gradient so ranks with empty/skipped paths never NCCL-deadlock.
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=self.dp_group)
        global_units = max(float(units_t.item()), 1.0)
        inv = 1.0 / global_units
        for p in params:
            if p.grad is not None:
                p.grad.mul_(inv)
        return global_units

    def sync_replicated_grads_tp(self, replicated_params: list[nn.Parameter]) -> None:
        """Average gradients of TP-replicated parameters across TP ranks to prevent numerical drift."""
        if self.tp_group is None or not dist.is_initialized() or self.tp_size <= 1:
            return
        inv = 1.0 / float(self.tp_size)
        for p in replicated_params:
            if not p.requires_grad:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=self.tp_group)
            p.grad.mul_(inv)

    def clip_grad_norm_tp(
        self,
        all_params: list[nn.Parameter],
        replicated_params: list[nn.Parameter],
        max_norm: float,
    ) -> float:
        """Compute exact global L2 grad norm across TP shards (without double-counting replicated params)."""
        rep_ids = {id(p) for p in replicated_params}
        sq_sharded = torch.zeros(1, dtype=torch.float64, device=self.device)
        sq_rep = torch.zeros(1, dtype=torch.float64, device=self.device)
        for p in all_params:
            if p.grad is None:
                continue
            g2 = p.grad.detach().float().pow(2).sum().double()
            if id(p) in rep_ids:
                sq_rep += g2
            else:
                sq_sharded += g2
        if self.tp_group is not None and dist.is_initialized() and self.tp_size > 1:
            dist.all_reduce(sq_sharded, op=dist.ReduceOp.SUM, group=self.tp_group)
        total_norm = float(torch.sqrt((sq_sharded + sq_rep).clamp_min(0.0)).item())
        if max_norm > 0.0 and total_norm > max_norm:
            coef = max_norm / (total_norm + 1e-12)
            for p in all_params:
                if p.grad is not None:
                    p.grad.mul_(coef)
        return total_norm

    def all_reduce_dp_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.dp_group is not None and dist.is_initialized() and self.dp_size > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.dp_group)
        return tensor


# ---------------------------------------------------------------------------
# Model Configuration (Matches DeepSeek-V4.1-Flash-1214 config.json & inference/config.json)
# ---------------------------------------------------------------------------


@dataclass
class DSV41Config:
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_mtp_layers: int = 3
    n_heads: int = 64
    head_dim: int = 512
    rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    norm_eps: float = 1e-20
    window_size: int = 128
    compress_ratios: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0)
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    original_seq_len: int = 65536
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    max_seq_len: int = 65536
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    n_activated_experts: int = 6
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3
    global_kv_tap_heads: int = 16
    global_kv_tap_rank: int = 256
    solospec_mask_token_id: int = 128798
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    weight_dtype: Literal["fp8", "bf16", "fp32"] = "fp8"
    expert_dtype: Literal["fp4", "fp8", "bf16", "fp32"] = "fp4"

    def get_moe_config(self, layer_id: int) -> tuple[int, int]:
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_n_activated_experts or self.n_activated_experts,
        )

    @classmethod
    def from_checkpoint_dir(cls, model_dir: str | Path, max_seq_len: int = 65536) -> "DSV41Config":
        root = Path(model_dir)
        inf_cfg_path = root / "inference" / "config.json"
        hf_cfg_path = root / "config.json"
        if inf_cfg_path.is_file():
            raw = json.loads(inf_cfg_path.read_text(encoding="utf-8"))
            return cls(
                vocab_size=int(raw["vocab_size"]),
                dim=int(raw["dim"]),
                moe_inter_dim=int(raw["moe_inter_dim"]),
                n_layers=int(raw["n_layers"]),
                n_mtp_layers=int(raw.get("n_mtp_layers", 3)),
                n_heads=int(raw["n_heads"]),
                head_dim=int(raw["head_dim"]),
                rope_head_dim=int(raw["rope_head_dim"]),
                q_lora_rank=int(raw["q_lora_rank"]),
                o_lora_rank=int(raw["o_lora_rank"]),
                o_groups=int(raw["o_groups"]),
                norm_eps=float(raw.get("norm_eps", 1e-20)),
                window_size=int(raw.get("window_size", 128)),
                compress_ratios=tuple(raw["compress_ratios"]),
                kv_source_layers=tuple(raw.get("kv_source_layers", ())),
                index_source_layers=tuple(raw.get("index_source_layers", ())),
                candidate_source_layer=int(raw.get("candidate_source_layer", -1)),
                candidate_topk_blocks=int(raw.get("candidate_topk_blocks", 0)),
                candidate_block_size=int(raw.get("candidate_block_size", 0)),
                index_n_heads=int(raw.get("index_n_heads", 32)),
                index_head_dim=int(raw.get("index_head_dim", 128)),
                index_topk=int(raw.get("index_topk", 512)),
                original_seq_len=int(raw.get("original_seq_len", 65536)),
                rope_theta=float(raw.get("rope_theta", 10000.0)),
                compress_rope_theta=float(raw.get("compress_rope_theta", 160000.0)),
                rope_factor=float(raw.get("rope_factor", 16.0)),
                beta_fast=float(raw.get("beta_fast", 32.0)),
                beta_slow=float(raw.get("beta_slow", 1.0)),
                max_seq_len=max_seq_len,
                n_routed_experts=int(raw["n_routed_experts"]),
                n_shared_experts=int(raw.get("n_shared_experts", 1)),
                n_activated_experts=int(raw["n_activated_experts"]),
                score_func=raw.get("score_func", "sqrtsoftplus"),
                route_scale=float(raw.get("route_scale", 1.5)),
                swiglu_limit=float(raw.get("swiglu_limit", 10.0)),
                hc_mult=int(raw.get("hc_mult", 4)),
                hc_sinkhorn_iters=int(raw.get("hc_sinkhorn_iters", 20)),
                hc_eps=float(raw.get("hc_eps", 1e-6)),
                engram_layer_ids=tuple(raw.get("engram_layer_ids", ())),
                engram_num_embeddings=tuple(raw.get("engram_num_embeddings", ())),
                engram_max_ngram_size=int(raw.get("engram_max_ngram_size", 4)),
                engram_vocab_size=int(raw.get("engram_vocab_size", 16000000)),
                engram_n_heads=int(raw.get("engram_n_heads", 8)),
                engram_head_dim=int(raw.get("engram_head_dim", 256)),
                engram_pad_id=int(raw.get("engram_pad_id", 2)),
                engram_compressed_vocab_size=int(raw.get("engram_compressed_vocab_size", 99092)),
                dspark_block_size=int(raw.get("dspark_block_size", 5)),
                dspark_noise_token_id=int(raw.get("dspark_noise_token_id", 128799)),
                dspark_target_layer_ids=tuple(raw.get("dspark_target_layer_ids", (37, 38, 39))),
                dspark_markov_rank=int(raw.get("dspark_markov_rank", 256)),
                dspark_n_routed_experts=int(raw.get("dspark_n_routed_experts", 128)),
                dspark_n_activated_experts=int(raw.get("dspark_n_activated_experts", 3)),
                weight_dtype=raw.get("dtype", "fp8"),
                expert_dtype=raw.get("expert_dtype", "fp4") or "fp8",
            )
        raw_root = json.loads(hf_cfg_path.read_text(encoding="utf-8"))
        tc = raw_root.get("text_config", raw_root)
        qc = raw_root.get("quantization_config", {})
        rs = tc.get("rope_scaling") or {}
        return cls(
            vocab_size=int(tc["vocab_size"]),
            dim=int(tc["hidden_size"]),
            moe_inter_dim=int(tc["moe_intermediate_size"]),
            n_layers=int(tc["num_hidden_layers"]),
            n_mtp_layers=int(tc.get("num_nextn_predict_layers", 3)),
            n_heads=int(tc["num_attention_heads"]),
            head_dim=int(tc["head_dim"]),
            rope_head_dim=int(tc["qk_rope_head_dim"]),
            q_lora_rank=int(tc["q_lora_rank"]),
            o_lora_rank=int(tc["o_lora_rank"]),
            o_groups=int(tc["o_groups"]),
            norm_eps=float(tc.get("rms_norm_eps", 1e-20)),
            window_size=int(tc.get("sliding_window", 128)),
            compress_ratios=tuple(tc["compress_ratios"]),
            kv_source_layers=tuple(tc.get("kv_source_layer_ids", ())),
            index_source_layers=tuple(tc.get("index_source_layer_ids", ())),
            candidate_source_layer=int(tc.get("candidate_source_layer_id", -1)),
            candidate_topk_blocks=int(tc.get("candidate_topk_blocks", 0)),
            candidate_block_size=int(tc.get("candidate_block_size", 0)),
            index_n_heads=int(tc.get("index_n_heads", 32)),
            index_head_dim=int(tc.get("index_head_dim", 128)),
            index_topk=int(tc.get("index_topk", 512)),
            original_seq_len=int(rs.get("original_max_position_embeddings", 65536)),
            rope_theta=float(tc.get("rope_theta", 10000.0)),
            compress_rope_theta=float(tc.get("compress_rope_theta", 160000.0)),
            rope_factor=float(rs.get("factor", 16.0)),
            beta_fast=float(rs.get("beta_fast", 32.0)),
            beta_slow=float(rs.get("beta_slow", 1.0)),
            max_seq_len=max_seq_len,
            n_routed_experts=int(tc["n_routed_experts"]),
            n_shared_experts=int(tc.get("n_shared_experts", 1)),
            n_activated_experts=int(tc["num_experts_per_tok"]),
            score_func=tc.get("scoring_func", "sqrtsoftplus"),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            route_scale=float(tc.get("routed_scaling_factor", 1.5)),
            swiglu_limit=float(tc.get("swiglu_limit", 10.0)),
            hc_mult=int(tc.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(tc.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            engram_layer_ids=tuple(tc.get("engram_layer_ids", ())),
            engram_num_embeddings=tuple(tc.get("engram_num_embeddings", ())),
            engram_max_ngram_size=int(tc.get("engram_max_ngram_size", 4)),
            engram_vocab_size=int(tc.get("engram_vocab_size", 16000000)),
            engram_n_heads=int(tc.get("engram_n_heads", 8)),
            engram_head_dim=int(tc.get("engram_head_dim", 256)),
            engram_pad_id=int(tc.get("engram_pad_token_id", 2)),
            engram_compressed_vocab_size=int(tc.get("engram_compressed_vocab_size", 99092)),
            dspark_block_size=int(tc.get("dspark_block_size", 5)),
            dspark_noise_token_id=int(tc.get("dspark_noise_token_id", 128799)),
            dspark_target_layer_ids=tuple(tc.get("dspark_target_layer_ids", (37, 38, 39))),
            dspark_markov_rank=int(tc.get("dspark_markov_rank", 256)),
            dspark_n_routed_experts=int(tc.get("dspark_n_routed_experts", 128)),
            dspark_n_activated_experts=int(tc.get("dspark_num_experts_per_tok", 3)),
            bos_token_id=int(raw_root.get("bos_token_id", 0)),
            eos_token_id=int(raw_root.get("eos_token_id", 1)),
            pad_token_id=int(raw_root.get("pad_token_id", 2)),
            weight_dtype="fp8" if qc.get("quant_method") == "fp8" else "bf16",
            expert_dtype=qc.get("expert_dtype", "fp4") or "fp8",
        )

    @classmethod
    def tiny_synthetic(
        cls,
        *,
        n_layers: int = 2,
        n_mtp_layers: int = 2,
        vocab_size: int = 256,
        dim: int = 64,
        with_engram: bool = True,
        weight_dtype: Literal["fp8", "bf16", "fp32"] = "fp8",
        expert_dtype: Literal["fp4", "fp8", "bf16", "fp32"] = "fp4",
    ) -> "DSV41Config":
        """2-layer synthetic DeepSeek-V4.1 config exercising CSA2, mHC, Engram, MXFP4 MoE, and DSpark."""
        assert n_layers >= 2 and dim % 32 == 0 and vocab_size % 8 == 0
        compress_ratios = (0, 2) + (1,) * max(0, n_layers - 2) + (0,) * n_mtp_layers
        kv_sources = (1,) if n_layers == 2 else (1, 2)
        idx_sources = kv_sources
        engram_layers = (1,) if with_engram else ()
        engram_rows = (512,) if with_engram else ()
        return cls(
            vocab_size=vocab_size,
            dim=dim,
            moe_inter_dim=64,
            n_layers=n_layers,
            n_mtp_layers=n_mtp_layers,
            n_heads=4,
            head_dim=32,
            rope_head_dim=8,
            q_lora_rank=32,
            o_lora_rank=32,
            o_groups=2,
            norm_eps=1e-6,
            window_size=32,
            compress_ratios=compress_ratios,
            kv_source_layers=kv_sources,
            index_source_layers=idx_sources,
            candidate_source_layer=-1,
            candidate_topk_blocks=0,
            candidate_block_size=0,
            index_n_heads=2,
            index_head_dim=32,
            index_topk=16,
            original_seq_len=0,
            rope_theta=10000.0,
            compress_rope_theta=40000.0,
            max_seq_len=256,
            n_routed_experts=8,
            n_shared_experts=1,
            n_activated_experts=4,
            score_func="sqrtsoftplus",
            route_scale=1.5,
            swiglu_limit=10.0,
            hc_mult=4,
            hc_sinkhorn_iters=6,
            hc_eps=1e-6,
            engram_layer_ids=engram_layers,
            engram_num_embeddings=engram_rows,
            engram_max_ngram_size=3,
            engram_vocab_size=32,
            engram_n_heads=2,
            engram_head_dim=32,
            engram_pad_id=2,
            engram_compressed_vocab_size=vocab_size,
            dspark_block_size=8,
            dspark_noise_token_id=vocab_size - 1,
            dspark_target_layer_ids=tuple(range(n_layers)),
            dspark_markov_rank=16,
            dspark_n_routed_experts=8,
            dspark_n_activated_experts=2,
            global_kv_tap_heads=min(4, 4),
            global_kv_tap_rank=min(32, dim // 2),
            solospec_mask_token_id=vocab_size - 2,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=2,
            weight_dtype=weight_dtype,
            expert_dtype=expert_dtype,
        )


# ---------------------------------------------------------------------------
# Differentiable Math Primitives (RMSNorm, RoPE, Sinkhorn mHC, Sparse Attn)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-20, device=None):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16, device=device), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        var = xf.square().mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + self.eps)
        return (self.weight.float() * xf).to(dtype)


def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device=None,
) -> torch.Tensor:
    """YaRN-aware RoPE complex frequencies matching `dsv41_meta/inference/model.py:369-389`."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _gather_freqs_checked(
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    ctx_name: str = "RoPE",
) -> torch.Tensor:
    """Gather RoPE `freqs_cis[positions]`, rejecting out-of-range valid positions instead of silently clamping."""
    table_len = int(freqs_cis.size(0))
    if positions.numel() > 0:
        if valid_mask is not None:
            active = valid_mask.to(device=positions.device, dtype=torch.bool) & (positions >= 0)
        else:
            active = positions >= 0
        if bool((active & (positions >= table_len)).any().item()):
            max_valid = int(positions.masked_fill(~active, -1).amax().item())
            raise IndexError(
                f"{ctx_name} position {max_valid} exceeds freqs_cis length {table_len} "
                f"(increase DSV41Config.max_seq_len above {max_valid})"
            )
    safe_pos = positions.clamp(0, table_len - 1)
    return freqs_cis[safe_pos]


def apply_rotary_emb_outplace(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    rope_head_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Out-of-place differentiable RoPE on the trailing `rope_head_dim` slice of `x`.

    Supports `x` of shape `[B, S, D]` or `[B, S, H, D]` and `freqs_cis` of shape
    `[S, rd//2]` or `[B, S, rd//2]`.
    """
    nope = x[..., :-rope_head_dim]
    rope = x[..., -rope_head_dim:]
    xc = torch.view_as_complex(rope.float().contiguous().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if fc.ndim == 2:
        if xc.ndim == 3:
            fc = fc.view(1, xc.size(1), xc.size(-1))
        else:
            fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    else:  # [B, S, rd//2]
        if xc.ndim == 4:
            fc = fc.unsqueeze(2)
    rot = torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)
    return torch.cat((nope, rot), dim=-1)


def hc_split_sinkhorn_torch(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable mHC Sinkhorn matching `dsv41_meta/inference/kernel.py:426-460` (fused Triton on CUDA)."""
    if hc_mult == 4:
        triton_out = fused_hc_split_sinkhorn_triton(mixes, hc_scale, hc_base, sinkhorn_iters=sinkhorn_iters, eps=eps)
        if triton_out is not None:
            return triton_out
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb_raw = mixes[..., 2 * hc :].unflatten(-1, (hc, hc)) * hc_scale[2] + hc_base[2 * hc :].view(hc, hc)
    comb = comb_raw.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn_with_sink(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    q_chunk_size: int | None = None,
) -> torch.Tensor:
    """Differentiable sparse attention with learnable `attn_sink` matching `kernel.py:328-389`.

    Args:
        q: `[B, M, H, D]`
        kv: `[B, N, D]`
        attn_sink: `[H]` float32
        topk_idxs: `[B, M, K]` int32/int64 (`-1` marks unreachable/invalid slots)
    """
    bsz, m, h, d = q.shape
    k_width = topk_idxs.shape[-1]
    if k_width == 0:
        return torch.zeros_like(q)

    if q_chunk_size is None:
        q_chunk_size = 256 if default_dequant_chunk_n(q.device) >= 8192 else 64

    out_chunks = []
    sink_col = attn_sink.float().view(1, 1, h, 1)
    use_bf16_tc = q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
    for m0 in range(0, m, q_chunk_size):
        m1 = min(m0 + q_chunk_size, m)
        qc = q[:, m0:m1]  # [B, mc, H, D]
        mc = m1 - m0
        idx_c = topk_idxs[:, m0:m1].long()  # [B, mc, K]
        valid = idx_c >= 0
        safe_idx = idx_c.clamp_min(0)
        # Gather KV: kv [B, N, D] -> [B, mc, K, D]
        flat_idx = safe_idx.reshape(bsz, mc * k_width)
        kv_g = torch.gather(kv, 1, flat_idx.unsqueeze(-1).expand(-1, -1, d)).view(bsz, mc, k_width, d)
        if use_bf16_tc:
            scores = torch.matmul(qc, kv_g.transpose(-1, -2)).float() * softmax_scale
        else:
            scores = torch.einsum("bmhd,bmkd->bmhk", qc.float(), kv_g.float()) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
        # Append virtual sink key with value 0 so all-(-1) rows yield exact 0 with zero NaN.
        scores_ext = torch.cat((scores, sink_col.expand(bsz, mc, h, 1)), dim=-1)
        probs = torch.softmax(scores_ext, dim=-1)[..., :k_width]
        if use_bf16_tc:
            oc = torch.matmul(probs.to(kv_g.dtype), kv_g).to(q.dtype)
        else:
            oc = torch.einsum("bmhk,bmkd->bmhd", probs, kv_g.float()).to(q.dtype)
        out_chunks.append(oc)
    return torch.cat(out_chunks, dim=1) if len(out_chunks) > 1 else out_chunks[0]


def dense_masked_attn_with_sink(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    attn_mask: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Differentiable masked attention with `attn_sink` for `[B, M, H, D]` over `[B, N, D]`.

    `attn_mask`: `[B, M, N]` boolean (`True` = attend).
    """
    bsz, m, h, d = q.shape
    n = kv.shape[1]
    use_bf16_tc = q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
    if use_bf16_tc:
        q_2d = q.reshape(bsz, m * h, d)
        scores = torch.bmm(q_2d, kv.transpose(-1, -2)).view(bsz, m, h, n).float() * softmax_scale
    else:
        scores = torch.einsum("bmhd,bnd->bmhn", q.float(), kv.float()) * softmax_scale
    scores = scores.masked_fill(~attn_mask.unsqueeze(2), float("-inf"))
    sink_col = attn_sink.float().view(1, 1, h, 1).expand(bsz, m, h, 1)
    probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :n]
    if use_bf16_tc:
        return torch.bmm(probs.to(kv.dtype).reshape(bsz, m * h, n), kv).view(bsz, m, h, d).to(q.dtype)
    return torch.einsum("bmhn,bnd->bmhd", probs, kv.float()).to(q.dtype)


def enable_compiled_hot_ops(mode: str = "default") -> bool:
    """Optionally `torch.compile` graph-break-free pure tensor ops (dense attn; Sinkhorn uses Triton on CUDA)."""
    global _COMPILED_OPS_ENABLED, dense_masked_attn_with_sink
    if _COMPILED_OPS_ENABLED or not hasattr(torch, "compile"):
        return _COMPILED_OPS_ENABLED
    dense_masked_attn_with_sink = torch.compile(dense_masked_attn_with_sink, mode=mode, dynamic=True)
    _COMPILED_OPS_ENABLED = True
    return True


# ---------------------------------------------------------------------------
# CPU-Offloaded Engram Conditional Memory (`188.83 GiB / DP replica` on host RAM)
# ---------------------------------------------------------------------------


def build_engram_token_map(model_dir: str | Path | None, cfg: DSV41Config) -> list[int] | None:
    """Build DeepSeek-V4.1's exact NFKC/lowercased compressed Engram token map from `model_dir`."""
    if not cfg.engram_layer_ids or not model_dir:
        return None
    mroot = Path(model_dir)
    if not (mroot / "tokenizer.json").is_file():
        return None
    import sys as _sys
    from transformers import AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(str(mroot))
    inf_dir = mroot / "inference"
    if (inf_dir / "engram.py").is_file():
        if str(inf_dir) not in _sys.path:
            _sys.path.insert(0, str(inf_dir))
        from engram import build_compressed_token_map  # type: ignore

        token_map, comp_vocab = build_compressed_token_map(tokenizer)
    else:
        from tokenizers import Regex, normalizers  # type: ignore

        sentinel = "\ue000"
        normalizer = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(),
                normalizers.Replace(sentinel, " "),
            ]
        )
        backend = tokenizer.backend_tokenizer
        key_to_new: dict[str, int] = {}
        token_map = [0] * len(tokenizer)
        for tid in range(len(tokenizer)):
            text = backend.decode([tid], skip_special_tokens=False)
            if "\ufffd" in text:
                key = backend.id_to_token(tid)
            else:
                normed = normalizer.normalize_str(text)
                key = normed if normed else text
            nid = key_to_new.get(key)
            if nid is None:
                nid = len(key_to_new)
                key_to_new[key] = nid
            token_map[tid] = nid
        comp_vocab = len(key_to_new)
    if len(token_map) != cfg.vocab_size or comp_vocab != cfg.engram_compressed_vocab_size:
        raise ValueError(
            f"Engram token map mismatch: got len={len(token_map)} comp_vocab={comp_vocab}, "
            f"expected vocab={cfg.vocab_size} comp_vocab={cfg.engram_compressed_vocab_size}"
        )
    return token_map


class SimpleNgramHasher(nn.Module):
    """N-gram hash generator supporting both official DeepSeek tokenizer compression and synthetic vocab."""

    DEAD = -1

    def __init__(
        self,
        cfg: DSV41Config,
        token_map: list[int] | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.layer_ids = tuple(cfg.engram_layer_ids)
        self.max_ngram_size = cfg.engram_max_ngram_size
        self.n_heads = cfg.engram_n_heads
        self.num_embeddings = tuple(cfg.engram_num_embeddings)

        if token_map is None:
            token_map = list(range(cfg.vocab_size))
            comp_vocab = cfg.vocab_size
        else:
            comp_vocab = cfg.engram_compressed_vocab_size

        self.pad_id = token_map[cfg.engram_pad_id]
        # Build prime bucket moduli matching engram.py when sympy is available, else deterministic strides.
        primes_all = []
        offsets_all = []
        seen: set[int] = set()
        for li, table_rows in enumerate(self.num_embeddings):
            per_ngram = []
            # Ensure primes fit inside table_rows (important for tiny synthetic tables).
            n_cols = (self.max_ngram_size - 1) * self.n_heads
            base_start = min(cfg.engram_vocab_size - 1, max(3, table_rows // max(n_cols, 1) - 10))
            for _ in range(self.max_ngram_size - 1):
                sizes = []
                cand = base_start
                for _ in range(self.n_heads):
                    cand = _next_prime(cand, seen)
                    seen.add(cand)
                    sizes.append(cand)
                per_ngram.append(sizes)
            flat = [p for grp in per_ngram for p in grp]
            total = sum(flat)
            if total > table_rows:
                # Synthetic tiny table fallback: evenly partition buckets within table_rows.
                bucket = max(2, table_rows // max(n_cols, 1))
                per_ngram = [[bucket] * self.n_heads for _ in range(self.max_ngram_size - 1)]
                flat = [bucket] * n_cols
            offsets = np.cumsum([0, *flat[:-1]]).tolist()
            primes_all.append(per_ngram)
            offsets_all.append(offsets)

        max_long = np.iinfo(np.int64).max
        mult_bound = max(1, (max_long // max(comp_vocab, 1)) // 2)
        mult_rows = []
        for lid in self.layer_ids:
            gen = np.random.default_rng(10007 * lid)
            vals = gen.integers(low=0, high=mult_bound, size=(self.max_ngram_size,), dtype=np.int64)
            mult_rows.append(torch.tensor(vals * 2 + 1, dtype=torch.int64))

        self.register_buffer("primes", torch.tensor(primes_all, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets_all, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("multipliers", torch.stack(mult_rows).to(device=device), persistent=False)
        self.register_buffer("token_map", torch.tensor(token_map, dtype=torch.int64, device=device), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute hash IDs `[B, L, n_engram_layers, n_hash_cols]` statelessly over full sequences."""
        batch, seqlen = input_ids.shape
        device = input_ids.device
        compressed = self.token_map.to(device)[input_ids.long()]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, torch.full_like(compressed, self.DEAD))

        pos = torch.arange(seqlen, device=device).unsqueeze(0).expand(batch, seqlen)
        tokens = []
        blocked = torch.zeros_like(pos, dtype=torch.bool)
        for shift in range(self.max_ngram_size):
            src = compressed.gather(1, (pos - shift).clamp_min(0))
            blocked = blocked | (pos < shift) | (src == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, src))
        tok_stack = torch.stack(tokens, dim=-1)  # [B, L, max_ngram_size]

        mult = self.multipliers.to(device)
        primes = self.primes.to(device)
        offsets = self.offsets.to(device)
        products = tok_stack.unsqueeze(2) * mult  # [B, L, n_layers, max_ngram]
        rolling = products[..., 0]
        hashes = []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(torch.remainder(rolling.unsqueeze(-1), primes[:, i - 1]))
        return torch.cat(hashes, dim=-1) + offsets


def _next_prime(start: int, seen: set[int]) -> int:
    cand = max(2, start + 1)
    while True:
        if cand not in seen and _is_prime(cand):
            return cand
        cand += 1


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


class CPUOffloadedEngramEmbedding(nn.Module):
    """Sharded FP8+UE8M0 Engram hash table resident in CPU host RAM (zero GPU VRAM)."""

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group=None,
        block_size: int = FP8_BLOCK_SIZE,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.block_size = block_size
        self.part_num_embeddings = (num_embeddings + tp_size - 1) // tp_size
        self.vocab_start_idx = tp_rank * self.part_num_embeddings
        self.vocab_end_idx = self.vocab_start_idx + self.part_num_embeddings

        scale_dtype = torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.float32
        # Always allocated on CPU so 188.83 GiB table never enters GPU HBM3e.
        self.register_buffer(
            "weight",
            torch.zeros(self.part_num_embeddings, dim, dtype=torch.float8_e4m3fn, device="cpu"),
            persistent=True,
        )
        self.register_buffer(
            "scale",
            torch.ones(self.part_num_embeddings, dim // block_size, dtype=scale_dtype, device="cpu"),
            persistent=True,
        )

    def _apply(self, fn):
        # Keep the massive hash table pinned on CPU even when `.to(cuda)` is called on the parent model.
        return self

    @torch.no_grad()
    def forward(self, indices: torch.Tensor, target_device: torch.device) -> torch.Tensor:
        idx_cpu = indices.to("cpu", dtype=torch.long)
        mask = (idx_cpu < self.vocab_start_idx) | (idx_cpu >= self.vocab_end_idx)
        local_idx = (idx_cpu - self.vocab_start_idx).masked_fill(mask, 0).clamp(0, self.part_num_embeddings - 1)

        vals_q = F.embedding(local_idx, self.weight)
        scales_q = F.embedding(local_idx, self.scale)
        vals = vals_q.float().unflatten(-1, (-1, self.block_size)) * e8m0_to_float32(scales_q).unsqueeze(-1)
        vals = vals.flatten(-2).to(torch.bfloat16)
        vals = vals.masked_fill(mask.unsqueeze(-1), 0)

        out = vals.to(target_device, non_blocking=(target_device.type == "cuda"))
        if self.tp_group is not None and dist.is_initialized() and self.tp_size > 1:
            dist.all_reduce(out, group=self.tp_group)
        return out


class DSV41Engram(nn.Module):
    """DeepSeek-V4.1 Engram module with CPU-offloaded table and clean `token_mask=False` bypass."""

    def __init__(
        self,
        cfg: DSV41Config,
        layer_id: int,
        mesh: ProcessMesh,
        use_native_kernels: bool = True,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = cfg.engram_layer_ids.index(layer_id)
        self.dim = cfg.dim
        self.hc_mult = cfg.hc_mult
        self.eps = cfg.norm_eps
        self.clamp_value = 1e-6

        self.embed = CPUOffloadedEngramEmbedding(
            cfg.engram_num_embeddings[self.layer_hash_index],
            cfg.engram_head_dim,
            tp_rank=mesh.tp_rank,
            tp_size=mesh.tp_size,
            tp_group=mesh.tp_group,
        )
        n_hash_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
        self.wkv = FrozenQuantLinear(
            n_hash_cols * cfg.engram_head_dim,
            cfg.dim * (cfg.hc_mult + 1),
            quant_type=cfg.weight_dtype,
            use_native_kernels=use_native_kernels,
            device=mesh.device,
        )
        self.q_weight = nn.Parameter(
            torch.ones(cfg.hc_mult, cfg.dim, dtype=torch.bfloat16, device=mesh.device),
            requires_grad=False,
        )
        self.k_weight = nn.Parameter(
            torch.ones(cfg.hc_mult, cfg.dim, dtype=torch.bfloat16, device=mesh.device),
            requires_grad=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor | None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply Engram residual strictly on `token_mask=True` rows; skip CPU lookup on False rows."""
        if hash_ids is None:
            return x
        if token_mask is not None:
            active_idx = token_mask.nonzero(as_tuple=False)
            if active_idx.numel() == 0:
                return x
            sel_hashes = hash_ids[active_idx[:, 0], active_idx[:, 1]]  # [N_act, n_hash_cols]
            sel_x = x[active_idx[:, 0], active_idx[:, 1]]              # [N_act, hc_mult, dim]
            emb = self.embed(sel_hashes, x.device).flatten(-2).to(x.dtype)
            with torch.no_grad():
                kv = self.wkv(emb)
                key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
                key = key.float().unflatten(-1, (self.hc_mult, self.dim))
                weight = self.q_weight.float() * self.k_weight.float()
                value_f = value.float().unsqueeze(-2)
            h = sel_x.float()
            rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
            dot = (h * weight * key).sum(-1) * rstd * (self.dim**-0.5)
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
            delta_sel = (gate.unsqueeze(-1) * value_f).to(x.dtype)
            delta = torch.zeros_like(x)
            delta[active_idx[:, 0], active_idx[:, 1]] = delta_sel
            return x + delta

        if not torch.is_grad_enabled() and x.size(0) * x.size(1) > 4096:
            # Chunk along sequence length by total token budget (`B * S <= 4096`) to keep Engram scratch < 2 GiB (0.0 ULP exact).
            bsz, seqlen = x.shape[0], x.shape[1]
            out = torch.empty_like(x)
            weight = self.q_weight.float() * self.k_weight.float()
            s_chunk = max(1, 4096 // max(bsz, 1))
            for s0 in range(0, seqlen, s_chunk):
                s1 = min(seqlen, s0 + s_chunk)
                emb_c = self.embed(hash_ids[:, s0:s1], x.device).flatten(-2).to(x.dtype)
                kv_c = self.wkv(emb_c)
                key_c, val_c = kv_c.split([self.hc_mult * self.dim, self.dim], dim=-1)
                key_c = key_c.float().unflatten(-1, (self.hc_mult, self.dim))
                val_f = val_c.float().unsqueeze(-2)
                h_c = x[:, s0:s1].float()
                rstd_c = torch.rsqrt(h_c.square().mean(-1) + self.eps) * torch.rsqrt(
                    key_c.square().mean(-1) + self.eps
                )
                dot_c = (h_c * weight * key_c).sum(-1) * rstd_c * (self.dim**-0.5)
                gate_c = torch.sigmoid(torch.copysign(dot_c.abs().clamp_min(self.clamp_value).sqrt(), dot_c))
                out[:, s0:s1] = (h_c + gate_c.unsqueeze(-1) * val_f).to(x.dtype)
                del emb_c, kv_c, key_c, val_c, val_f, h_c, rstd_c, dot_c, gate_c
            return out

        emb = self.embed(hash_ids, x.device).flatten(-2).to(x.dtype)
        with torch.no_grad():
            kv = self.wkv(emb)
            key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
            key = key.float().unflatten(-1, (self.hc_mult, self.dim))
            weight = self.q_weight.float() * self.k_weight.float()
            value_f = value.float().unsqueeze(-2)
        h = x.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * weight * key).sum(-1) * rstd * (self.dim**-0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        return (h + gate.unsqueeze(-1) * value_f).to(x.dtype)


# ---------------------------------------------------------------------------
# CSA2 Compressor, Indexer, Attention, DSparkAttention, MoE, and mHC Block
# ---------------------------------------------------------------------------


class DSV41Compressor(nn.Module):
    """Pools `compress_ratio` prefix tokens into one pre-RoPE latent (read-only during draft)."""

    def __init__(self, cfg: DSV41Config, layer_id: int, device=None):
        super().__init__()
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.head_dim = cfg.head_dim
        self.norm = RMSNorm(cfg.head_dim, cfg.norm_eps, device=device)
        qt: Literal["fp32", "bf16"] = "fp32" if self.compress_ratio > 1 else "bf16"
        self.wkv = FrozenQuantLinear(cfg.dim, cfg.head_dim, quant_type=qt, device=device)
        self.wgate = (
            FrozenQuantLinear(cfg.dim, cfg.head_dim, quant_type="fp32", device=device)
            if self.compress_ratio > 1
            else None
        )

    @torch.no_grad()
    def forward_prefix(self, x: torch.Tensor) -> torch.Tensor | None:
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        if ratio == 1:
            return self.norm(self.wkv(x))
        if seqlen < ratio:
            return None
        cutoff = seqlen - (seqlen % ratio)
        xf = x[:, :cutoff].float()
        kv = self.wkv(xf).unflatten(1, (-1, ratio))
        score = self.wgate(xf).unflatten(1, (-1, ratio))
        pooled = (kv * score.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(x.dtype))


# ---------------------------------------------------------------------------
# Exact Flare v0.7.5 Serving-Parity Fake Quantizers (Zero-ULP Alignment)
# ---------------------------------------------------------------------------

_NVFP4_E2M1_BOUNDS_CPU = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), dtype=torch.float32)
_NVFP4_BOUNDS_CACHE: dict[torch.device, torch.Tensor] = {}


def _nvfp4_bounds(device: torch.device) -> torch.Tensor:
    b = _NVFP4_BOUNDS_CACHE.get(device)
    if b is None:
        b = _NVFP4_E2M1_BOUNDS_CPU.to(device)
        _NVFP4_BOUNDS_CACHE[device] = b
    return b


@torch.no_grad()
def pack_global_kv_nvfp4_288(x: torch.Tensor) -> torch.Tensor:
    """Pack `[..., 512]` Layer-20 global KV into Flare's exact 288-byte NVFP4 record format.

    Matches `hr-v075/hyperflare_recipes/recipes/deepseek41/attention.py:3053-3088`
    (`_quantize_paged_latent_nvfp4_cpu`): `group_size=16`, E2M1 nibbles packed into the first
    `D // 2` bytes (`256` B for `D=512`), followed by `D // 16` (`32` B) `float8_e4m3fn` per-16
    scales with zero global scale and `amax.clamp_min(6.0 * 2^-9) / 6.0`.
    """
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    if dim % 16 != 0:
        raise ValueError(f"NVFP4 global_kv requires last dim divisible by 16, got {dim}")
    dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        rows = x.numel() // dim
        vals = x.detach().to(torch.float32).reshape(rows, dim // 16, 16)
        amax = vals.abs().amax(dim=-1).clamp_min(6.0 * (2.0**-9))
        scale_f32 = (amax / 6.0).clamp_max(FP8_E4M3_MAX)
        scale_fp8 = scale_f32.to(torch.float8_e4m3fn)
        scale_u8 = scale_fp8.view(torch.uint8)
        decoded = scale_fp8.to(torch.float32)
        nz = decoded != 0.0
        safe_ds = torch.where(nz, decoded, torch.ones_like(decoded))
        q = torch.where(nz.unsqueeze(-1), vals / safe_ds.unsqueeze(-1), torch.zeros_like(vals))
        nibbles = _encode_e2m1_nibbles(q)
        packed_vals = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).reshape(rows, dim // 2)
        rec = torch.cat((packed_vals, scale_u8.reshape(rows, dim // 16)), dim=-1).contiguous()
    return rec.reshape(*orig_shape[:-1], dim // 2 + dim // 16)


@torch.no_grad()
def unpack_global_kv_nvfp4_288(
    packed: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize Flare's 288-byte NVFP4 global KV records matching `dspark.py:1253-1303, 1436-1479`."""
    orig_shape = packed.shape
    rec_bytes = int(orig_shape[-1])
    if rec_bytes % 9 != 0:
        raise ValueError(f"NVFP4 packed record size must be a multiple of 9 bytes (288 for D=512), got {rec_bytes}")
    groups = rec_bytes // 9
    dim = groups * 16
    half_dim = groups * 8
    dev_type = packed.device.type if packed.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        rows = packed.numel() // rec_bytes
        rec = packed.reshape(rows, rec_bytes)
        p_bytes = rec[:, :half_dim]
        scales_u8 = rec[:, half_dim:]
        scales = scales_u8.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        scales = torch.where(torch.isfinite(scales), scales, torch.zeros_like(scales))
        lut = _fp4_lut(packed.device)
        lo = lut[(p_bytes & 0x0F).long()]
        hi = lut[((p_bytes >> 4) & 0x0F).long()]
        vals = torch.stack((lo, hi), dim=-1).reshape(rows, groups, 16) * scales.unsqueeze(-1)
        out = vals.reshape(*orig_shape[:-1], dim).to(out_dtype)
    return out


def fake_quantize_global_kv_nvfp4(x: torch.Tensor) -> torch.Tensor:
    """Apply Flare's 288-byte NVFP4 (`group_size=16`, zero global scale) round-trip to `global_kv`."""
    packed = pack_global_kv_nvfp4_288(x)
    deq = unpack_global_kv_nvfp4_288(packed, out_dtype=x.dtype)
    if torch.is_grad_enabled() and x.requires_grad:
        return x + (deq - x).detach()
    return deq


@torch.no_grad()
def quantize_markov_head_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric FP8-E4M3 quantizer matching `hr-v075/.../markov_sampling.py:64-79`."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D markov head weight, got shape {tuple(weight.shape)}")
    dev_type = weight.device.type if weight.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        w = weight.detach().to(torch.float32)
        scale = w.abs().amax(dim=1).clamp_min(1e-12) / FP8_E4M3_MAX
        values = (w / scale[:, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return values, scale.contiguous()


class _MarkovHeadFP8STEFn(torch.autograd.Function):
    """Per-row FP8-E4M3 STE matching `hr-v075/.../markov_sampling.py:64-79` (`fp8_markov_head`)."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ctx.in_dtype = weight.dtype
        dev_type = weight.device.type if weight.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            values, scale = quantize_markov_head_fp8(weight)
            deq = (values.to(torch.float32) * scale[:, None]).to(out_dtype)
        return deq

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.to(dtype=ctx.in_dtype), None


def fake_quantize_markov_head_fp8_ste(
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply Flare-exact per-row FP8-E4M3 STE to `markov_head.head.weight`."""
    dt = weight.dtype if out_dtype is None else out_dtype
    return _MarkovHeadFP8STEFn.apply(weight, dt)


@torch.no_grad()
def quantize_dequantize_nvfp4_draft_head_weight(
    weight: torch.Tensor,
    *,
    tp_shards: int = 4,
    rows_per_chunk: int = 4096,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Quantize-dequantize `[V, D]` LM head weight matching `hr-v075/.../vocabulary.py:236-285` to 0 ULP.

    Respects exact TP shard boundaries (`tp_shards=4` -> `32,320` rows/shard on `V=129,280`) with
    shard-local `global_scale = (6 * 448) / max_abs`, `group_size = 16`, E4M3 block scales, and
    bucketized E2M1 codes.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D head weight, got shape {tuple(weight.shape)}")
    rows, cols = weight.shape
    if cols % 16 != 0:
        raise ValueError(f"NVFP4 draft head requires columns divisible by 16, got {cols}")
    n_shards = int(tp_shards) if (int(tp_shards) > 0 and rows % int(tp_shards) == 0) else 1
    shard_rows = rows // n_shards
    dev = weight.device
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    out = torch.empty((rows, cols), dtype=out_dtype, device=dev)
    bounds = _nvfp4_bounds(dev)
    lut = _fp4_lut(dev)

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        for s_idx in range(n_shards):
            r0 = s_idx * shard_rows
            r1 = r0 + shard_rows
            shard_bf16 = weight[r0:r1].detach().to(torch.bfloat16)
            max_abs = shard_bf16.abs().amax()
            global_scale = (6.0 * FP8_E4M3_MAX) / max_abs.to(torch.float32).clamp_min(1e-8)
            for c0 in range(0, shard_rows, rows_per_chunk):
                c1 = min(c0 + rows_per_chunk, shard_rows)
                block = shard_bf16[c0:c1].to(torch.float32).reshape(-1, cols // 16, 16)
                scale = (block.abs().amax(dim=-1) / 6.0 * global_scale).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                effective = scale.to(torch.float32) / global_scale
                quantized = block / torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
                codes = (
                    torch.bucketize(quantized.abs(), bounds, out_int32=True).to(torch.uint8)
                    | ((quantized < 0).to(torch.uint8) << 3)
                )
                deq = lut[codes.long()] * effective.unsqueeze(-1)
                out[r0 + c0 : r0 + c1] = deq.reshape(-1, cols).to(out_dtype)
    return out


class _NVFP4ActSTEFn(torch.autograd.Function):
    """Per-16 NVFP4 activation fake-quantization STE matching Flare's `draft_head_act_scale=1.0` W4A4 path."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, act_global_scale: float) -> torch.Tensor:
        ctx.in_dtype = x.dtype
        orig_shape = x.shape
        cols = int(orig_shape[-1])
        if cols % 16 != 0:
            raise ValueError(f"NVFP4 activation fake-quant requires last dim divisible by 16, got {cols}")
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        gs = float(act_global_scale)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            sliced = x.detach().to(torch.float32).reshape(-1, cols // 16, 16)
            block_max = sliced.abs().amax(dim=-1, keepdim=True)
            scale = (gs * (block_max / 6.0)).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
            eff = scale / gs if gs != 0.0 else torch.zeros_like(scale)
            q = torch.where(eff > 0, sliced / eff, torch.zeros_like(sliced)).clamp(-6.0, 6.0)
            nibbles = _encode_e2m1_nibbles(q)
            deq = (_fp4_lut(x.device)[nibbles.long()] * eff).reshape(orig_shape).to(x.dtype)
        return deq

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.to(dtype=ctx.in_dtype), None


def fake_quantize_nvfp4_act_ste(x: torch.Tensor, *, act_global_scale: float = 1.0) -> torch.Tensor:
    """Apply NVFP4 activation fake-quantization STE matching Flare `dspark.py:3149-3165` (`act_scale=1.0`)."""
    return _NVFP4ActSTEFn.apply(x, float(act_global_scale))


class _SWAMainKVFP8STEFn(torch.autograd.Function):
    """Exact 528-byte SWA `main_kv` FP8-E4M3 + per-32 UE8M0 fake-quant STE matching `components/dspark.py:187-224`."""

    @staticmethod
    def forward(ctx, kv: torch.Tensor) -> torch.Tensor:
        ctx.in_dtype = kv.dtype
        orig_shape = kv.shape
        dim = int(orig_shape[-1])
        if dim % 32 != 0:
            raise ValueError(f"SWA main_kv FP8 fake-quant requires last dim divisible by 32, got {dim}")
        dev_type = kv.device.type if kv.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            v = kv.detach().to(torch.float32).reshape(-1, dim // 32, 32)
            g_amax = v.abs().amax(dim=-1)
            raw_scale = g_amax.clamp_min(1e-4) * (1.0 / FP8_E4M3_MAX)
            raw_bits = raw_scale.contiguous().view(torch.int32)
            rounded_bits = torch.where((raw_bits & 0x007FFFFF) != 0, (raw_bits + 0x00800000) & 0x7F800000, raw_bits)
            scale = rounded_bits.view(torch.float32)
            inv_scale = 1.0 / scale
            q = (v * inv_scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            deq = (q.to(torch.float32) * scale.unsqueeze(-1)).reshape(orig_shape).to(kv.dtype)
        return deq

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.to(dtype=ctx.in_dtype)


def fake_quantize_swa_main_kv_fp8_ste(kv: torch.Tensor) -> torch.Tensor:
    """Apply Flare's 528-byte SWA `main_kv` FP8-E4M3 + per-32 UE8M0 fake-quant STE (`components/dspark.py:187-224`)."""
    return _SWAMainKVFP8STEFn.apply(kv)


def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    *,
    return_block_mask: bool = False,
) -> torch.Tensor:
    width = logits.size(-1)
    if width == 0 or topk_blocks <= 0 or block_size <= 0:
        return torch.ones_like(logits, dtype=torch.bool)
    scores = F.pad(logits, (0, (-width) % block_size), value=float("-inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1).clamp_min(0) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, float("inf"))
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    if return_block_mask:
        return keep
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class DSV41Indexer(nn.Module):
    """Sparse compressed-KV position selector (`index_source_layers`). Runs frozen under no_grad."""

    def __init__(self, cfg: DSV41Config, layer_id: int, mesh: ProcessMesh, use_native_kernels: bool = True):
        super().__init__()
        self.owns_k = layer_id in cfg.kv_source_layers
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == cfg.candidate_source_layer
        self.uses_candidates = 0 <= cfg.candidate_source_layer < layer_id
        self.candidate_topk_blocks = cfg.candidate_topk_blocks
        self.candidate_block_size = cfg.candidate_block_size
        self.n_heads = cfg.index_n_heads
        self.n_local_heads = cfg.index_n_heads // mesh.tp_size
        self.index_head_dim = cfg.index_head_dim
        self.rope_head_dim = cfg.rope_head_dim
        self.index_topk = cfg.index_topk
        self.softmax_scale = self.index_head_dim**-0.5
        self.tp_group = mesh.tp_group

        self.wq_b = FrozenQuantLinear(
            cfg.q_lora_rank,
            cfg.index_n_heads * cfg.index_head_dim,
            quant_type=cfg.weight_dtype,
            parallel_mode="column",
            tp_group=mesh.tp_group,
            tp_size=mesh.tp_size,
            use_native_kernels=use_native_kernels,
            device=mesh.device,
        )
        self.weights_proj = FrozenQuantLinear(
            cfg.dim,
            cfg.index_n_heads,
            quant_type="bf16",
            parallel_mode="column",
            tp_group=mesh.tp_group,
            tp_size=mesh.tp_size,
            device=mesh.device,
        )
        if self.owns_k:
            self.wk = FrozenQuantLinear(cfg.head_dim, cfg.index_head_dim, quant_type="bf16", device=mesh.device)
            self.k_norm = RMSNorm(cfg.index_head_dim, cfg.norm_eps, device=mesh.device)
        else:
            self.wk = None
            self.k_norm = None

    @torch.no_grad()
    def build_index_k(self, latent: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        k = self.k_norm(self.wk(latent))
        ratio = self.compress_ratio
        n_comp = k.size(1)
        freqs = freqs_cis[torch.arange(n_comp, device=k.device) * ratio]
        return apply_rotary_emb_outplace(k, freqs, self.rope_head_dim)

    @torch.no_grad()
    def select_topk(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        index_k: torch.Tensor,
        positions: torch.Tensor,
        freqs_cis: torch.Tensor,
        offset: int,
        candidates_in: torch.Tensor | None = None,
        *,
        q_chunk_size: int = 1024,
        return_score_sorted: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Chunked sparse top-k indexer avoiding `[B, S, H_loc, S]` FP32 OOM at `32K`/`64K`.

        Stores `candidates_out` at compact block granularity `[B, S, ceil(n_comp / block_size)]`
        (`0.5 GiB` vs `4.0 GiB` at `S=65536`) and accepts either compact block-granularity or
        legacy expanded `[B, S, n_comp]` masks in `candidates_in`, producing bit-exact identical
        indices to unchunked evaluation.

        When `return_score_sorted=True`, also returns `score_sorted_out [B, S, topk]` (`int32`)
        preserving descending indexer score rank (invalid entries `-1`) while keeping `idxs_out`
        sorted ascending by token position for exact backbone attention parity.
        """
        bsz, seqlen, _ = x.shape
        n_comp = index_k.size(1)
        if n_comp == 0:
            empty = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
            if return_score_sorted:
                return empty, candidates_in, empty.clone()
            return empty, candidates_in

        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
        q_freqs = _gather_freqs_checked(freqs_cis, positions, ctx_name="DSV41Indexer.select_topk")
        q = apply_rotary_emb_outplace(q, q_freqs, self.rope_head_dim)
        weights = self.weights_proj(x).float() * (self.softmax_scale * (self.n_heads**-0.5))
        index_k_f32 = index_k.float()
        comp_pos = torch.arange(n_comp, device=x.device).view(1, 1, n_comp)

        topk = min(self.index_topk, n_comp)
        idxs_out = torch.empty((bsz, seqlen, topk), dtype=torch.int32, device=x.device)
        score_sorted_out = (
            torch.empty((bsz, seqlen, topk), dtype=torch.int32, device=x.device)
            if return_score_sorted
            else None
        )

        emit_candidates = (
            self.is_candidate_source and self.candidate_topk_blocks > 0 and self.candidate_block_size > 0
        )
        if emit_candidates:
            num_blocks = (n_comp + self.candidate_block_size - 1) // self.candidate_block_size
            candidates_out: torch.Tensor | None = torch.empty(
                (bsz, seqlen, num_blocks), dtype=torch.bool, device=x.device
            )
        else:
            candidates_out = candidates_in

        use_tp = self.tp_group is not None and dist.is_initialized() and dist.get_world_size(self.tp_group) > 1
        chunk = max(1, int(q_chunk_size))
        cand_is_block = (
            candidates_in is not None
            and self.candidate_block_size > 0
            and candidates_in.size(-1) != n_comp
            and candidates_in.size(-1) == (n_comp + self.candidate_block_size - 1) // self.candidate_block_size
        )

        for q0 in range(0, seqlen, chunk):
            q1 = min(seqlen, q0 + chunk)
            q_c = q[:, q0:q1].float()
            w_c = weights[:, q0:q1]
            # In-place relu & scale multiply keeps peak buffer at 1x `[B, chunk, H_loc, n_comp]`.
            sc_h = torch.einsum("bshd,btd->bsht", q_c, index_k_f32)
            sc_h.relu_()
            sc_h.mul_(w_c.unsqueeze(-1))
            sc = sc_h.sum(dim=2)
            del sc_h
            if use_tp:
                dist.all_reduce(sc, group=self.tp_group)

            comp_lens_c = ((positions[:, q0:q1] + 1) // self.compress_ratio).unsqueeze(-1)
            sc.masked_fill_(comp_pos >= comp_lens_c, float("-inf"))

            if emit_candidates and candidates_out is not None:
                candidates_out[:, q0:q1] = select_candidate_blocks(
                    sc,
                    comp_lens_c,
                    self.candidate_topk_blocks,
                    self.candidate_block_size,
                    return_block_mask=True,
                )
            elif self.uses_candidates and candidates_in is not None:
                cand_c = candidates_in[:, q0:q1]
                if cand_is_block:
                    cand_c = cand_c.repeat_interleave(self.candidate_block_size, dim=-1)[..., :n_comp]
                sc.masked_fill_(~cand_c, float("-inf"))

            top_c = sc.topk(topk, dim=-1, sorted=False)
            valid_top = torch.isfinite(top_c.values) & (top_c.indices < comp_lens_c)
            # Replace masked/out-of-range slots with sentinel `n_comp` before ascending sort so
            # valid indices stay strictly sorted and all `-1` entries sit cleanly at the tail.
            sentinel = torch.full_like(top_c.indices, n_comp)
            idxs_c = torch.where(valid_top, top_c.indices, sentinel).sort(dim=-1).values
            idxs_out[:, q0:q1] = torch.where(idxs_c < n_comp, idxs_c + offset, -1).int()
            if score_sorted_out is not None:
                # Re-sort the exact selected position-sorted slots stably in descending score order
                # (breaking exact 0.0 ReLU ties deterministically by ascending token position!).
                valid_asc = idxs_c < n_comp
                safe_asc = idxs_c.clamp(0, n_comp - 1)
                vals_asc = torch.where(valid_asc, sc.gather(-1, safe_asc), torch.full_like(top_c.values, float("-inf")))
                ss_order = vals_asc.sort(dim=-1, descending=True, stable=True).indices
                ss_idx = idxs_c.gather(-1, ss_order)
                score_sorted_out[:, q0:q1] = torch.where(ss_idx < n_comp, ss_idx + offset, -1).int()
            del sc, top_c, valid_top, sentinel, idxs_c

        if score_sorted_out is not None:
            return idxs_out, candidates_out, score_sorted_out
        return idxs_out, candidates_out


@dataclass
class PrefixCache:
    """Read-only verifier context captured during the clean prefix pass under `torch.no_grad()`."""

    window_kv: dict[int, torch.Tensor]       # layer_id -> [B, S, head_dim]
    compress_kv: dict[int, torch.Tensor]     # kv_source_layer_id -> [B, S // ratio, head_dim]
    index_k: dict[int, torch.Tensor]         # kv_source_layer_id -> [B, S // ratio, index_head_dim]
    layer_kv_source: dict[int, int]          # layer_id -> kv_source_layer_id
    layer_index_source: dict[int, int]       # layer_id -> index_source_layer_id
    prefix_topk: dict[int, torch.Tensor]     # index_source_layer_id -> [B, S, K] (zero-based into compress_kv)
    hidden: torch.Tensor                     # [B, S, dim] final post-norm hidden states
    target_taps: list[torch.Tensor]          # list of [B, S, dim] at dspark_target_layer_ids
    seq_len: int
    prefix_topk_score_sorted: dict[int, torch.Tensor] = field(default_factory=dict)


class DSV41Attention(nn.Module):
    """DeepSeek-V4.1 MLA + CSA2 attention with row-selective LoRA and One-Pass `[V|P'|D]` support."""

    def __init__(
        self,
        layer_id: int,
        cfg: DSV41Config,
        mesh: ProcessMesh,
        *,
        lora_targets: set[str] | None = None,
        lora_rank: int = 256,
        lora_alpha: float = 512.0,
        fp8_qat: bool = False,
        qat_granularity: Literal["1x32", "32x32"] = "1x32",
        use_native_kernels: bool = True,
        shared_freqs_cis: torch.Tensor | None = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.n_local_heads = cfg.n_heads // mesh.tp_size
        self.q_lora_rank = cfg.q_lora_rank
        self.o_lora_rank = cfg.o_lora_rank
        self.head_dim = cfg.head_dim
        self.rope_head_dim = cfg.rope_head_dim
        self.n_groups = cfg.o_groups
        self.n_local_groups = cfg.o_groups // mesh.tp_size
        self.window_size = cfg.window_size
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.softmax_scale = self.head_dim**-0.5
        self.tp_group = mesh.tp_group
        self.tp_size = mesh.tp_size
        self.use_native_kernels = use_native_kernels

        targets = lora_targets or set()
        prefix = f"layers.{layer_id}.attn" if layer_id < cfg.n_layers else f"mtp.{layer_id - cfg.n_layers}.attn"

        def maybe_lora(name: str, base: FrozenQuantLinear):
            if name in targets:
                return RowSelectiveLoRALinear(
                    base,
                    rank=lora_rank,
                    alpha=lora_alpha,
                    adapter_name=f"{prefix}.{name}",
                    fp8_qat=fp8_qat,
                    qat_granularity=qat_granularity,
                )
            return base

        self.attn_sink = nn.Parameter(
            torch.zeros(self.n_local_heads, dtype=torch.float32, device=mesh.device),
            requires_grad=False,
        )
        self.wq_a = maybe_lora(
            "wq_a",
            FrozenQuantLinear(
                cfg.dim,
                cfg.q_lora_rank,
                quant_type=cfg.weight_dtype,
                use_native_kernels=use_native_kernels,
                device=mesh.device,
            ),
        )
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.norm_eps, device=mesh.device)
        self.wq_b = maybe_lora(
            "wq_b",
            FrozenQuantLinear(
                cfg.q_lora_rank,
                cfg.n_heads * cfg.head_dim,
                quant_type=cfg.weight_dtype,
                parallel_mode="column",
                tp_group=mesh.tp_group,
                tp_size=mesh.tp_size,
                use_native_kernels=use_native_kernels,
                device=mesh.device,
            ),
        )
        self.wkv = maybe_lora(
            "wkv",
            FrozenQuantLinear(
                cfg.dim,
                cfg.head_dim,
                quant_type=cfg.weight_dtype,
                use_native_kernels=use_native_kernels,
                device=mesh.device,
            ),
        )
        self.kv_norm = RMSNorm(cfg.head_dim, cfg.norm_eps, device=mesh.device)
        # wo_a is dequantized to BF16 on load (matching inference/convert.py:157-173).
        self.wo_a = FrozenQuantLinear(
            cfg.n_heads * cfg.head_dim // cfg.o_groups,
            cfg.o_groups * cfg.o_lora_rank,
            quant_type="bf16",
            parallel_mode="column",
            tp_group=mesh.tp_group,
            tp_size=mesh.tp_size,
            device=mesh.device,
        )
        self.wo_b = maybe_lora(
            "wo_b",
            FrozenQuantLinear(
                cfg.o_groups * cfg.o_lora_rank,
                cfg.dim,
                quant_type=cfg.weight_dtype,
                parallel_mode="row",
                tp_group=mesh.tp_group,
                tp_size=mesh.tp_size,
                use_native_kernels=use_native_kernels,
                device=mesh.device,
            ),
        )

        is_backbone = layer_id < cfg.n_layers
        self.is_kv_source = is_backbone and layer_id in cfg.kv_source_layers
        self.is_index_source = is_backbone and layer_id in cfg.index_source_layers
        self.compressor = DSV41Compressor(cfg, layer_id, device=mesh.device) if self.is_kv_source else None
        self.indexer = (
            DSV41Indexer(cfg, layer_id, mesh, use_native_kernels=use_native_kernels)
            if self.is_index_source
            else None
        )

        if shared_freqs_cis is not None:
            freqs_cis = shared_freqs_cis
        else:
            if self.compress_ratio:
                orig_len, theta = cfg.original_seq_len, cfg.compress_rope_theta
            else:
                orig_len, theta = 0, cfg.rope_theta
            freqs_cis = precompute_freqs_cis(
                self.rope_head_dim,
                cfg.max_seq_len,
                orig_len,
                theta,
                cfg.rope_factor,
                cfg.beta_fast,
                cfg.beta_slow,
                device=mesh.device,
            )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def _call_proj(self, mod, x, lora_row_mask=None, grad_row_mask=None):
        if isinstance(mod, (RowSelectiveLoRALinear, FullParamMXFP8Linear)):
            return mod(x, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask)
        return mod(x, active_row_mask=grad_row_mask)

    def _project_output(self, o: torch.Tensor, lora_row_mask=None, grad_row_mask=None) -> torch.Tensor:
        bsz, seqlen = o.shape[:2]
        o_grp = o.reshape(bsz, seqlen, self.n_local_groups, -1)
        wo_a_raw = (
            self.wo_a.effective_weight(o.dtype)
            if hasattr(self.wo_a, "effective_weight")
            else self.wo_a.weight.to(o.dtype)
        )
        wo_a_w = wo_a_raw.view(self.n_local_groups, self.o_lora_rank, -1)
        o_proj = torch.einsum("bsgd,grd->bsgr", o_grp, wo_a_w).flatten(2)
        return self._call_proj(self.wo_b, o_proj, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask)

    @torch.no_grad()
    def forward_clean_prefix(
        self,
        x: torch.Tensor,
        runtime_state: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Causal clean prefix forward (LoRA OFF); returns `(attn_out, window_kv, prefix_topk)`."""
        bsz, seqlen, _ = x.shape
        if seqlen > self.freqs_cis.size(0):
            raise IndexError(
                f"DSV41Attention.forward_clean_prefix seqlen={seqlen} exceeds freqs_cis length "
                f"{self.freqs_cis.size(0)} (increase DSV41Config.max_seq_len)"
            )
        pos = torch.arange(seqlen, device=x.device).unsqueeze(0).expand(bsz, seqlen)
        freqs = self.freqs_cis[:seqlen]

        qr = self.q_norm(self._call_proj(self.wq_a, x))
        q = self._call_proj(self.wq_b, qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        q = apply_rotary_emb_outplace(q, freqs, self.rope_head_dim)

        win_kv = self.kv_norm(self._call_proj(self.wkv, x))
        win_kv = apply_rotary_emb_outplace(win_kv, freqs, self.rope_head_dim)

        # Sliding-window causal indices over [0..seqlen-1].
        win = min(seqlen, self.window_size)
        end = torch.arange(seqlen, device=x.device).unsqueeze(1)
        win_idxs = (end - self.window_size + 1).clamp_min(0) + torch.arange(win, device=x.device)
        win_idxs = torch.where(win_idxs > end, -1, win_idxs).int().unsqueeze(0).expand(bsz, -1, -1)

        kv_cat = win_kv
        topk_cat = win_idxs
        prefix_topk = None

        if self.compress_ratio:
            latent = None
            if self.is_kv_source and self.compressor is not None:
                latent = self.compressor.forward_prefix(x)
                runtime_state["kv_source_id"] = self.layer_id
                if latent is not None:
                    ratio = self.compress_ratio
                    n_comp = latent.size(1)
                    cfreqs = self.freqs_cis[torch.arange(n_comp, device=x.device) * ratio]
                    comp_kv = apply_rotary_emb_outplace(latent, cfreqs, self.rope_head_dim)
                    runtime_state["compress_kv"][self.layer_id] = comp_kv
                    assert self.indexer is not None
                    runtime_state["index_k"][self.layer_id] = self.indexer.build_index_k(latent, self.freqs_cis)
                else:
                    runtime_state["compress_kv"][self.layer_id] = win_kv.new_empty(bsz, 0, self.head_dim)
                    runtime_state["index_k"][self.layer_id] = win_kv.new_empty(bsz, 0, self.indexer.index_head_dim)

            kv_src_id = runtime_state["kv_source_id"]
            comp_kv = runtime_state["compress_kv"][kv_src_id]
            if self.is_index_source and self.indexer is not None:
                idx_k = runtime_state["index_k"][kv_src_id]
                want_score_sorted = bool(runtime_state.get("capture_score_sorted_all", False)) or (
                    runtime_state.get("capture_score_sorted_layer") == self.layer_id
                )
                if want_score_sorted:
                    raw_comp_idxs, cand, raw_score_sorted = self.indexer.select_topk(
                        x,
                        qr,
                        idx_k,
                        pos,
                        self.freqs_cis,
                        offset=0,
                        candidates_in=runtime_state.get("candidates"),
                        return_score_sorted=True,
                    )
                    runtime_state["topk_idxs_score_sorted"] = raw_score_sorted
                else:
                    raw_comp_idxs, cand = self.indexer.select_topk(
                        x, qr, idx_k, pos, self.freqs_cis, offset=0, candidates_in=runtime_state.get("candidates")
                    )
                runtime_state["candidates"] = cand
                runtime_state["topk_idxs"] = raw_comp_idxs
                runtime_state["index_source_id"] = self.layer_id
            raw_comp_idxs = runtime_state["topk_idxs"]
            prefix_topk = raw_comp_idxs
            if comp_kv.size(1) > 0 and raw_comp_idxs.size(-1) > 0:
                shifted = torch.where(raw_comp_idxs >= 0, raw_comp_idxs + win_kv.size(1), -1)
                kv_cat = torch.cat((win_kv, comp_kv), dim=1)
                topk_cat = torch.cat((win_idxs, shifted), dim=-1)

        o = None
        global _NATIVE_SPARSE_ATTN_FAILED
        if (
            self.use_native_kernels
            and not _NATIVE_SPARSE_ATTN_FAILED
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and kv_cat.dtype == torch.bfloat16
            and topk_cat.size(-1) > 0
        ):
            kernels = _try_load_native_kernels()
            fn = kernels.get("sparse_attn") if kernels is not None else None
            if fn is not None:
                try:
                    with _bf16_default_dtype():
                        o = fn(
                            q.contiguous(),
                            kv_cat.contiguous(),
                            self.attn_sink.contiguous(),
                            topk_cat.int().contiguous(),
                            self.softmax_scale,
                        )
                except Exception as exc:
                    _NATIVE_SPARSE_ATTN_FAILED = True
                    warnings.warn(
                        f"TileLang sparse_attn failed ({type(exc).__name__}: {exc}); "
                        "falling back to chunked PyTorch sparse_attn_with_sink.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    o = None
        if o is None:
            o = sparse_attn_with_sink(q, kv_cat, self.attn_sink, topk_cat, self.softmax_scale)
        o = apply_rotary_emb_outplace(o, freqs, self.rope_head_dim, inverse=True)
        return self._project_output(o), win_kv, prefix_topk

    def forward_window_block(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        prefix_win_kv: torch.Tensor,
        prefix_valid_mask: torch.Tensor,
        block_attn_mask: torch.Tensor,
        *,
        prefix_comp_kv: torch.Tensor | None = None,
        prefix_comp_valid_mask: torch.Tensor | None = None,
        lora_row_mask: torch.Tensor | None = None,
        grad_row_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable window forward reading frozen prefix sliding-window + CSA2 compressed KV.

        Args:
            x: `[W, M, dim]` packed block inputs (e.g. `[V | P' | D]` or `[block_len]`).
            positions: `[W, M]` integer token positions.
            prefix_win_kv: `[W, P_win, head_dim]` frozen sliding-window prefix KV (detached).
            prefix_valid_mask: `[W, M, P_win]` bool mask into `prefix_win_kv`.
            block_attn_mask: `[W, M, M]` bool mask over block rows (e.g. `[V | P' | D]` tail mask).
            prefix_comp_kv: optional `[W, P_comp, head_dim]` frozen CSA2 compressed KV selected for anchor.
            prefix_comp_valid_mask: optional `[W, M, P_comp]` bool mask into `prefix_comp_kv`.
        """
        freqs = self.freqs_cis[positions.clamp(0, self.freqs_cis.size(0) - 1)]
        qr = self.q_norm(self._call_proj(self.wq_a, x, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask))
        q = self._call_proj(self.wq_b, qr, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask)
        q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
        q = apply_rotary_emb_outplace(q, freqs, self.rope_head_dim)

        block_kv = self.kv_norm(self._call_proj(self.wkv, x, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask))
        block_kv = apply_rotary_emb_outplace(block_kv, freqs, self.rope_head_dim)
        # Replicated KV feeds local heads -> TP all-reduce d_kv in backward.
        block_kv = tp_copy_to_region(block_kv, self.tp_group)

        kv_parts = [prefix_win_kv, block_kv]
        mask_parts = [prefix_valid_mask, block_attn_mask]
        if prefix_comp_kv is not None and prefix_comp_kv.size(1) > 0:
            kv_parts.append(prefix_comp_kv)
            if prefix_comp_valid_mask is None:
                prefix_comp_valid_mask = torch.ones(
                    x.size(0), x.size(1), prefix_comp_kv.size(1), dtype=torch.bool, device=x.device
                )
            mask_parts.append(prefix_comp_valid_mask)

        full_kv = torch.cat(kv_parts, dim=1)
        full_mask = torch.cat(mask_parts, dim=-1)
        o = dense_masked_attn_with_sink(q, full_kv, self.attn_sink, full_mask, self.softmax_scale)
        o = apply_rotary_emb_outplace(o, freqs, self.rope_head_dim, inverse=True)
        return self._project_output(o, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask)


class DSV41DSparkAttention(DSV41Attention):
    """Sliding-window bidirectional DSpark MTP attention attending to projected backbone `main_x`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parity_fp8_main_kv: bool = False

    def forward_dspark_windows(
        self,
        x: torch.Tensor,
        block_positions: torch.Tensor,
        main_x_win: torch.Tensor,
        main_positions: torch.Tensor,
        main_valid: torch.Tensor,
        block_valid: torch.Tensor,
        *,
        lora_row_mask: torch.Tensor | None = None,
        grad_row_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward for `W` DSpark draft windows of length `block_len`.

        `main_x_win`: `[W, P_win, dim]` frozen backbone features projected by `mtp.0.main_proj`,
        sitting at `main_positions [W, P_win]` (the sliding window `[max(0, anchor-win), anchor)`).
        Draft block rows `x [W, block_len, dim]` sit at `block_positions [W, block_len]` and attend
        to all valid `main_x_win` keys plus bidirectionally across all valid block rows.
        """
        main_freqs = _gather_freqs_checked(
            self.freqs_cis, main_positions, main_valid, ctx_name="DSV41DSparkAttention.main_positions"
        )
        block_freqs = _gather_freqs_checked(
            self.freqs_cis, block_positions, block_valid, ctx_name="DSV41DSparkAttention.block_positions"
        )

        main_kv = self.kv_norm(self._call_proj(self.wkv, main_x_win, lora_row_mask=None, grad_row_mask=None))
        main_kv = apply_rotary_emb_outplace(main_kv, main_freqs, self.rope_head_dim)
        if self.parity_fp8_main_kv:
            main_kv = fake_quantize_swa_main_kv_fp8_ste(main_kv)
        main_kv = tp_copy_to_region(main_kv, self.tp_group)

        qr = self.q_norm(self._call_proj(self.wq_a, x, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask))
        q = self._call_proj(self.wq_b, qr, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask)
        q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
        q = apply_rotary_emb_outplace(q, block_freqs, self.rope_head_dim)

        blk_kv = self.kv_norm(self._call_proj(self.wkv, x, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask))
        blk_kv = apply_rotary_emb_outplace(blk_kv, block_freqs, self.rope_head_dim)
        blk_kv = tp_copy_to_region(blk_kv, self.tp_group)

        full_kv = torch.cat((main_kv, blk_kv), dim=1)
        m_len = x.size(1)
        m_mask = main_valid.unsqueeze(1).expand(-1, m_len, -1)
        b_mask = block_valid.unsqueeze(1).expand(-1, m_len, -1)
        full_mask = torch.cat((m_mask, b_mask), dim=-1)

        o = dense_masked_attn_with_sink(q, full_kv, self.attn_sink, full_mask, self.softmax_scale)
        o = apply_rotary_emb_outplace(o, block_freqs, self.rope_head_dim, inverse=True)
        return self._project_output(o, lora_row_mask=lora_row_mask, grad_row_mask=grad_row_mask)


class DSV41Gate(nn.Module):
    """DeepSeek-V4.1 MoE router supporting exact verifier routing + SoloSpec draft routing."""

    def __init__(self, layer_id: int, cfg: DSV41Config, device=None):
        super().__init__()
        n_routed, n_act = cfg.get_moe_config(layer_id)
        self.n_routed_experts = n_routed
        self.topk = n_act
        self.score_func = cfg.score_func
        self.gate_temp = cfg.gate_temp
        self.norm_topk_prob = cfg.norm_topk_prob
        self.route_scale = cfg.route_scale
        self.weight = nn.Parameter(
            torch.empty(n_routed, cfg.dim, dtype=torch.float32, device=device), requires_grad=False
        )
        self.bias = nn.Parameter(
            torch.zeros(n_routed, dtype=torch.float32, device=device), requires_grad=False
        )
        # Vision-language router bias remains strictly frozen during text-only MTP training.
        self.bias_vl = nn.Parameter(
            torch.zeros(n_routed, dtype=torch.float32, device=device), requires_grad=False
        )
        self.register_buffer("_base_weight", None, persistent=False)
        self.register_buffer("_base_bias", None, persistent=False)
        self._track_router_kl: bool = False
        self._last_router_kl: torch.Tensor | None = None

    @torch.no_grad()
    def snapshot_base_router(self, *, track_kl: bool = True) -> None:
        """Snapshot frozen initial router weights/bias for KL anchoring during full-param training."""
        self._base_weight = self.weight.detach().float().clone()
        self._base_bias = self.bias.detach().float().clone()
        self._track_router_kl = bool(track_kl)
        self._last_router_kl = None

    def compute_router_kl(self, x: torch.Tensor) -> torch.Tensor:
        """Compute mean forward KL `D_KL(softmax(r_base) || softmax(r_curr))` over unbiased router weight logits."""
        if self._base_weight is None:
            return x.new_zeros((), dtype=torch.float32)
        xf = x.detach().reshape(-1, self.weight.shape[1]).float()
        if xf.numel() == 0:
            return x.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            r_base = F.linear(xf, self._base_weight.float()) / self.gate_temp
            log_p = F.log_softmax(r_base, dim=-1)
            p = log_p.exp()
        r_curr = F.linear(xf, self.weight.float()) / self.gate_temp
        log_q = F.log_softmax(r_curr, dim=-1)
        kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0).mean()
        return kl

    def _raw_scores(self, x_flat: torch.Tensor) -> torch.Tensor:
        logits = F.linear(x_flat.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            return logits.softmax(dim=-1)
        if self.score_func == "sigmoid":
            return logits.sigmoid()
        return torch.sqrt(F.softplus(logits) + 1e-12)

    def forward(
        self,
        x: torch.Tensor,
        *,
        draft_routing_mode: DraftRoutingMode = "none",
        draft_row_mask: torch.Tensor | None = None,
        draft_topk: int | None = None,
        draft_min_retained_mass: float = 0.0,
        valid_draft_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(weights [B*S, K], indices [B*S, K])` (`-1` marks dropped truncated experts).

        When `draft_routing_mode != "none"` and `draft_row_mask` (`[B, S]`) is provided:
        - Non-draft rows (`~draft_row_mask`, i.e., verifier `V` and anchor `P'`) keep exact
          full `self.topk` routing.
        - Draft rows (`draft_row_mask`) use one of:
          - `verifier_pool` (`pvd_pool_k6`): each draft row selects its own top-`draft_topk`
            experts strictly from the active expert pool of `~draft_row_mask` (`V + P'`),
            adding zero extra MoE experts loaded from HBM while preserving per-row routing.
          - `shared_topk`: block-shared top-k voted across draft rows using `SOLOSPEC_ROW_VOTES`.
          - `pvd_truncated`: row-selective truncation to top `draft_topk` (including `0` for shared-only).
        """
        bsz, seqlen, dim = x.shape
        x_flat = x.reshape(-1, dim)
        scores = self._raw_scores(x_flat)  # [N, E]
        biased = scores + self.bias

        # Default exact per-token top-k routing.
        indices = biased.topk(self.topk, dim=-1).indices  # [N, K]
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale

        if draft_routing_mode == "none" or draft_row_mask is None:
            return weights, indices

        d_mask = draft_row_mask.to(device=x.device, dtype=torch.bool)
        if draft_routing_mode != "verifier_pool" and not bool(d_mask.any()):
            return weights, indices

        k_eff = max(0, min(self.topk, self.topk if draft_topk is None else int(draft_topk), self.n_routed_experts))
        scores_3d = scores.view(bsz, seqlen, -1)
        biased_3d = biased.view(bsz, seqlen, -1)
        w_out = weights.view(bsz, seqlen, self.topk).clone()
        i_out = indices.view(bsz, seqlen, self.topk).clone()

        if draft_routing_mode == "verifier_pool":
            # Build exact per-window active expert pool strictly from non-draft rows (V + P').
            if k_eff == 0:
                w_out = torch.where(d_mask.unsqueeze(-1), torch.zeros_like(w_out), w_out)
                i_out = torch.where(d_mask.unsqueeze(-1), torch.full_like(i_out, -1), i_out)
            else:
                pool_cnt = torch.zeros(bsz, self.n_routed_experts, dtype=torch.int32, device=x.device)
                src_ids = i_out.masked_fill(d_mask.unsqueeze(-1), -1).reshape(bsz, -1)
                valid_src = src_ids >= 0
                pool_cnt.scatter_add_(1, src_ids.clamp_min(0), valid_src.to(torch.int32))
                pool = pool_cnt > 0  # [B, E]

                masked_biased = biased_3d.masked_fill(~pool.unsqueeze(1), float("-inf"))
                top_vals, top_idx = masked_biased.topk(k_eff, dim=-1)  # [B, S, k_eff]
                keep_valid = torch.isfinite(top_vals)
                row_scores = scores_3d.gather(-1, top_idx).masked_fill(~keep_valid, 0.0)
                if self.norm_topk_prob and k_eff > 1:
                    row_w = row_scores / (row_scores.sum(dim=-1, keepdim=True) + 1e-20)
                else:
                    row_w = row_scores
                row_w = (row_w * self.route_scale).masked_fill(~keep_valid, 0.0)
                top_idx = top_idx.masked_fill(~keep_valid, -1)
                if k_eff < self.topk:
                    row_w = F.pad(row_w, (0, self.topk - k_eff), value=0.0)
                    top_idx = F.pad(top_idx, (0, self.topk - k_eff), value=-1)
                w_out = torch.where(d_mask.unsqueeze(-1), row_w, w_out)
                i_out = torch.where(d_mask.unsqueeze(-1), top_idx, i_out)
        elif draft_routing_mode == "shared_topk":
            # Vote over the draft rows of each window using SoloSpec author row weights.
            if k_eff == 0:
                w_out = torch.where(d_mask.unsqueeze(-1), torch.zeros_like(w_out), w_out)
                i_out = torch.where(d_mask.unsqueeze(-1), torch.full_like(i_out, -1), i_out)
            else:
                n_draft = int(d_mask[0].sum().item())
                if n_draft > 0 and bool((d_mask.sum(dim=1) == n_draft).all()):
                    row_idx = torch.arange(n_draft, device=x.device).clamp_max(len(SOLOSPEC_ROW_VOTES) - 1)
                    base_votes = torch.tensor(SOLOSPEC_ROW_VOTES, dtype=torch.float32, device=x.device)[row_idx]
                    d_scores = scores_3d[d_mask].view(bsz, n_draft, -1)
                    d_biased = biased_3d[d_mask].view(bsz, n_draft, -1)
                    votes = base_votes.unsqueeze(0).expand(bsz, n_draft)
                    if valid_draft_mask is not None:
                        votes = votes * valid_draft_mask[d_mask].view(bsz, n_draft).float()
                    denom = votes.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    pooled = (d_biased * votes.unsqueeze(-1)).sum(dim=1) / denom  # [B, E]
                    shared = pooled.argsort(dim=-1, descending=True, stable=True)[:, :k_eff]  # [B, k_eff]
                    shared_exp = shared.unsqueeze(1).expand(bsz, n_draft, k_eff)
                    row_scores = d_scores.gather(-1, shared_exp)  # [B, n_draft, k_eff]
                    if self.norm_topk_prob and k_eff > 1:
                        row_w = row_scores / (row_scores.sum(dim=-1, keepdim=True) + 1e-20)
                    else:
                        row_w = row_scores
                    row_w = row_w * self.route_scale
                    if k_eff < self.topk:
                        row_w = F.pad(row_w, (0, self.topk - k_eff), value=0.0)
                        shared_exp = F.pad(shared_exp, (0, self.topk - k_eff), value=-1)
                    w_out[d_mask] = row_w.reshape(-1, self.topk)
                    i_out[d_mask] = shared_exp.reshape(-1, self.topk)
                else:
                    # Irregular mask fallback: per-batch pooled voting.
                    for b in range(bsz):
                        cols = d_mask[b].nonzero(as_tuple=False).squeeze(-1)
                        if cols.numel() == 0:
                            continue
                        row_idx = torch.arange(cols.numel(), device=x.device).clamp_max(len(SOLOSPEC_ROW_VOTES) - 1)
                        votes = torch.tensor(SOLOSPEC_ROW_VOTES, dtype=torch.float32, device=x.device)[row_idx]
                        pooled = (biased_3d[b, cols] * votes[:, None]).sum(dim=0) / votes.sum().clamp_min(1e-6)
                        shared = pooled.argsort(dim=-1, descending=True, stable=True)[:k_eff]
                        row_scores = scores_3d[b, cols][:, shared]
                        row_w = (row_scores / (row_scores.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale
                        w_out[b, cols] = F.pad(row_w, (0, self.topk - k_eff), value=0.0)
                        i_out[b, cols] = F.pad(
                            shared.unsqueeze(0).expand(cols.numel(), -1), (0, self.topk - k_eff), value=-1
                        )
        elif draft_routing_mode == "pvd_truncated":
            # Row-selective truncation matching SoloSpec's `truncate_pvd_draft_topk_inplace`.
            if 0 <= k_eff < self.topk:
                d_flat = d_mask.reshape(-1)
                dw = weights[d_flat]  # [Nd, K]
                di = indices[d_flat]
                if k_eff == 0:
                    new_w = torch.zeros_like(dw)
                    new_i = torch.full_like(di, -1)
                else:
                    total_mass = dw.sum(dim=-1, keepdim=True).clamp_min(1e-20)
                    kept_w = dw[:, :k_eff]
                    retained_frac = kept_w.sum(dim=-1, keepdim=True) / total_mass
                    do_trunc = retained_frac >= draft_min_retained_mass
                    renorm_w = F.pad(
                        kept_w / kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-20) * self.route_scale,
                        (0, self.topk - k_eff),
                        value=0.0,
                    )
                    trunc_i = F.pad(di[:, :k_eff], (0, self.topk - k_eff), value=-1)
                    new_w = torch.where(do_trunc, renorm_w, dw)
                    new_i = torch.where(do_trunc, trunc_i, di)
                w_out = w_out.reshape(-1, self.topk)
                i_out = i_out.reshape(-1, self.topk)
                w_out[d_flat] = new_w
                i_out[d_flat] = new_i
                w_out = w_out.view(bsz, seqlen, self.topk)
                i_out = i_out.view(bsz, seqlen, self.topk)

        return w_out.reshape(-1, self.topk), i_out.reshape(-1, self.topk)


class DSV41Expert(nn.Module):
    """Frozen SwiGLU expert with DeepSeek-V4.1 `swiglu_limit` clamping."""

    def __init__(
        self,
        dim: int,
        inter_dim: int,
        *,
        quant_type: Literal["fp4", "fp8", "bf16", "fp32"],
        swiglu_limit: float = 10.0,
        use_native_kernels: bool = True,
        device=None,
    ):
        super().__init__()
        self.w1 = FrozenQuantLinear(
            dim, inter_dim, quant_type=quant_type, use_native_kernels=use_native_kernels, device=device
        )
        self.w2 = FrozenQuantLinear(
            inter_dim, dim, quant_type=quant_type, use_native_kernels=use_native_kernels, device=device
        )
        self.w3 = FrozenQuantLinear(
            dim, inter_dim, quant_type=quant_type, use_native_kernels=use_native_kernels, device=device
        )
        self.swiglu_limit = swiglu_limit

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor | None = None,
        active_row_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x, active_row_mask=active_row_mask).float()
        up = self.w3(x, active_row_mask=active_row_mask).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        act = F.silu(gate) * up
        if weights is not None:
            act = weights * act
        return self.w2(act.to(dtype), active_row_mask=active_row_mask)


class _PackedExpertProjView:
    """Zero-copy read/write view of one projection inside `DSV41MoE`'s packed 3D tensors."""

    __slots__ = ("weight", "scale")

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor | None):
        self.weight = weight
        self.scale = scale


class _PackedExpertView:
    """Zero-copy view of one local expert (`w1`, `w2`, `w3`) inside `DSV41MoE`."""

    __slots__ = ("w1", "w2", "w3")

    def __init__(self, moe: "DSV41MoE", global_idx: int):
        self.w1 = _PackedExpertProjView(
            moe.resolve_expert_slice(global_idx, "w1", "weight"),
            moe.resolve_expert_slice(global_idx, "w1", "scale"),
        )
        self.w2 = _PackedExpertProjView(
            moe.resolve_expert_slice(global_idx, "w2", "weight"),
            moe.resolve_expert_slice(global_idx, "w2", "scale"),
        )
        self.w3 = _PackedExpertProjView(
            moe.resolve_expert_slice(global_idx, "w3", "weight"),
            moe.resolve_expert_slice(global_idx, "w3", "scale"),
        )


class _PackedExpertsProxy:
    """Indexable lightweight view over `DSV41MoE`'s packed 3D routed experts (zero extra parameters)."""

    __slots__ = ("_moe",)

    def __init__(self, moe: "DSV41MoE"):
        self._moe = moe

    def __len__(self) -> int:
        return self._moe.n_routed_experts

    def __getitem__(self, idx: int) -> _PackedExpertView | None:
        if idx < 0:
            idx += self._moe.n_routed_experts
        if not (0 <= idx < self._moe.n_routed_experts):
            raise IndexError(idx)
        if not (self._moe.experts_start_idx <= idx < self._moe.experts_end_idx):
            return None
        return _PackedExpertView(self._moe, idx)


class DSV41MoE(nn.Module):
    """TP-sharded packed-3D MXFP4/FP8 routed experts (`F.grouped_mm`) + replicated FP8 shared expert."""

    def __init__(self, layer_id: int, cfg: DSV41Config, mesh: ProcessMesh, use_native_kernels: bool = True):
        super().__init__()
        n_routed, n_act = cfg.get_moe_config(layer_id)
        assert n_routed % mesh.tp_size == 0
        self.layer_id = layer_id
        self.dim = cfg.dim
        self.inter_dim = cfg.moe_inter_dim
        self.n_routed_experts = n_routed
        self.n_local_experts = n_routed // mesh.tp_size
        self.n_activated_experts = n_act
        self.experts_start_idx = mesh.tp_rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.tp_group = mesh.tp_group
        self.expert_dtype: Literal["fp4", "fp8", "bf16", "fp32"] = cfg.expert_dtype
        self.block_size = FP4_BLOCK_SIZE if cfg.expert_dtype == "fp4" else FP8_BLOCK_SIZE
        self.swiglu_limit = float(cfg.swiglu_limit)

        self.gate = DSV41Gate(layer_id, cfg, device=mesh.device)

        # Packed 3D local expert storage: w13 fuses [w1; w3] along dim 1 (`[E_local, 2*I, H_packed]`).
        e_loc = self.n_local_experts
        inter = self.inter_dim
        dim = self.dim
        bs = self.block_size
        scale_dtype = torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.float32
        if self.expert_dtype == "fp4":
            fp4_dt = torch.float4_e2m1fn_x2 if hasattr(torch, "float4_e2m1fn_x2") else torch.int8
            self.w13_weight = nn.Parameter(
                torch.empty(e_loc, 2 * inter, dim // 2, dtype=fp4_dt, device=mesh.device),
                requires_grad=False,
            )
            self.w13_scale = nn.Parameter(
                torch.empty(e_loc, 2 * inter, dim // bs, dtype=scale_dtype, device=mesh.device),
                requires_grad=False,
            )
            self.w2_weight = nn.Parameter(
                torch.empty(e_loc, dim, inter // 2, dtype=fp4_dt, device=mesh.device),
                requires_grad=False,
            )
            self.w2_scale = nn.Parameter(
                torch.empty(e_loc, dim, inter // bs, dtype=scale_dtype, device=mesh.device),
                requires_grad=False,
            )
        elif self.expert_dtype == "fp8":
            if inter % bs != 0:
                raise ValueError(f"FP8 packed 3D MoE requires moe_inter_dim={inter} divisible by block_size={bs}")
            self.w13_weight = nn.Parameter(
                torch.empty(e_loc, 2 * inter, dim, dtype=torch.float8_e4m3fn, device=mesh.device),
                requires_grad=False,
            )
            self.w13_scale = nn.Parameter(
                torch.empty(e_loc, (2 * inter) // bs, (dim + bs - 1) // bs, dtype=scale_dtype, device=mesh.device),
                requires_grad=False,
            )
            self.w2_weight = nn.Parameter(
                torch.empty(e_loc, dim, inter, dtype=torch.float8_e4m3fn, device=mesh.device),
                requires_grad=False,
            )
            self.w2_scale = nn.Parameter(
                torch.empty(e_loc, (dim + bs - 1) // bs, (inter + bs - 1) // bs, dtype=scale_dtype, device=mesh.device),
                requires_grad=False,
            )
        elif self.expert_dtype == "bf16":
            self.w13_weight = nn.Parameter(
                torch.empty(e_loc, 2 * inter, dim, dtype=torch.bfloat16, device=mesh.device),
                requires_grad=False,
            )
            self.register_parameter("w13_scale", None)
            self.w2_weight = nn.Parameter(
                torch.empty(e_loc, dim, inter, dtype=torch.bfloat16, device=mesh.device),
                requires_grad=False,
            )
            self.register_parameter("w2_scale", None)
        elif self.expert_dtype == "fp32":
            self.w13_weight = nn.Parameter(
                torch.empty(e_loc, 2 * inter, dim, dtype=torch.float32, device=mesh.device),
                requires_grad=False,
            )
            self.register_parameter("w13_scale", None)
            self.w2_weight = nn.Parameter(
                torch.empty(e_loc, dim, inter, dtype=torch.float32, device=mesh.device),
                requires_grad=False,
            )
            self.register_parameter("w2_scale", None)
        else:
            raise ValueError(f"Unsupported expert_dtype={self.expert_dtype!r}")

        self.shared_experts = DSV41Expert(
            cfg.dim,
            cfg.moe_inter_dim,
            quant_type=cfg.weight_dtype,
            swiglu_limit=cfg.swiglu_limit,
            use_native_kernels=use_native_kernels,
            device=mesh.device,
        )

    @property
    def experts(self) -> _PackedExpertsProxy:
        """Zero-memory compatibility view indexing individual routed experts into packed 3D buffers."""
        return _PackedExpertsProxy(self)

    def resolve_expert_slice(self, global_expert_idx: int, proj: str, field: str) -> torch.Tensor | None:
        """Return contiguous zero-copy 2D slice inside packed 3D buffers for HF per-expert loading."""
        if not (self.experts_start_idx <= global_expert_idx < self.experts_end_idx):
            return None
        local_idx = global_expert_idx - self.experts_start_idx
        inter = self.inter_dim
        if proj == "w1":
            if field == "weight":
                return self.w13_weight[local_idx, :inter]
            if field == "scale":
                if self.w13_scale is None:
                    return None
                s_half = inter if self.expert_dtype == "fp4" else (inter // self.block_size)
                return self.w13_scale[local_idx, :s_half]
        elif proj == "w3":
            if field == "weight":
                return self.w13_weight[local_idx, inter:]
            if field == "scale":
                if self.w13_scale is None:
                    return None
                s_half = inter if self.expert_dtype == "fp4" else (inter // self.block_size)
                return self.w13_scale[local_idx, s_half:]
        elif proj == "w2":
            if field == "weight":
                return self.w2_weight[local_idx]
            if field == "scale":
                return None if self.w2_scale is None else self.w2_scale[local_idx]
        return None

    @torch.no_grad()
    def load_float_expert_weights(
        self,
        local_idx: int,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w3: torch.Tensor,
    ) -> None:
        """Quantize and copy float `(w1 [I, H], w2 [H, I], w3 [I, H])` into packed slot `local_idx`."""
        dev = self.w13_weight.device
        w13 = torch.cat((w1.to(dev), w3.to(dev)), dim=0)
        w2_d = w2.to(dev)
        if self.expert_dtype == "fp4":
            as_fp4 = hasattr(torch, "float4_e2m1fn_x2") and self.w13_weight.dtype == torch.float4_e2m1fn_x2
            q13, s13 = quantize_mxfp4_e8m0(w13, block_size=self.block_size, as_fp4_dtype=as_fp4)
            q2, s2 = quantize_mxfp4_e8m0(w2_d, block_size=self.block_size, as_fp4_dtype=as_fp4)
            self.w13_weight.data[local_idx].view(torch.uint8).copy_(q13.view(torch.uint8))
            self.w13_scale.data[local_idx].copy_(s13.to(self.w13_scale.dtype))
            self.w2_weight.data[local_idx].view(torch.uint8).copy_(q2.view(torch.uint8))
            self.w2_scale.data[local_idx].copy_(s2.to(self.w2_scale.dtype))
        elif self.expert_dtype == "fp8":
            q13, s13 = quantize_fp8_e8m0(w13, block_size=self.block_size)
            q2, s2 = quantize_fp8_e8m0(w2_d, block_size=self.block_size)
            self.w13_weight.data[local_idx].copy_(q13)
            self.w13_scale.data[local_idx].copy_(s13.to(self.w13_scale.dtype))
            self.w2_weight.data[local_idx].copy_(q2)
            self.w2_scale.data[local_idx].copy_(s2.to(self.w2_scale.dtype))
        else:
            self.w13_weight.data[local_idx].copy_(w13.to(self.w13_weight.dtype))
            self.w2_weight.data[local_idx].copy_(w2_d.to(self.w2_weight.dtype))

    @torch.no_grad()
    def init_random_weights(self, gen: torch.Generator, std: float = 0.04) -> None:
        """Deterministically quantize & populate all local experts for synthetic tests."""
        for li in range(self.n_local_experts):
            w1 = torch.randn((self.inter_dim, self.dim), generator=gen, dtype=torch.float32) * std
            w2 = torch.randn((self.dim, self.inter_dim), generator=gen, dtype=torch.float32) * std
            w3 = torch.randn((self.inter_dim, self.dim), generator=gen, dtype=torch.float32) * std
            self.load_float_expert_weights(li, w1, w2, w3)

    @torch.no_grad()
    def fast_gpu_init_weights(self) -> None:
        """Vectorized 1-shot GPU initialization of packed 3D routed expert buffers for benchmarking."""
        if self.expert_dtype == "fp4":
            self.w13_weight.data.view(torch.uint8).random_(0, 256)
            self.w2_weight.data.view(torch.uint8).random_(0, 256)
            if hasattr(torch, "float8_e8m0fnu") and self.w13_scale.dtype == torch.float8_e8m0fnu:
                self.w13_scale.data.view(torch.uint8).fill_(121)
                self.w2_scale.data.view(torch.uint8).fill_(121)
            else:
                self.w13_scale.data.fill_(2.0**-6)
                self.w2_scale.data.fill_(2.0**-6)
        elif self.expert_dtype == "fp8":
            r13 = torch.randn(self.w13_weight.shape, device=self.w13_weight.device, dtype=torch.bfloat16) * 0.5
            r2 = torch.randn(self.w2_weight.shape, device=self.w2_weight.device, dtype=torch.bfloat16) * 0.5
            self.w13_weight.data.copy_(r13.to(torch.float8_e4m3fn))
            self.w2_weight.data.copy_(r2.to(torch.float8_e4m3fn))
            if hasattr(torch, "float8_e8m0fnu") and self.w13_scale.dtype == torch.float8_e8m0fnu:
                self.w13_scale.data.view(torch.uint8).fill_(122)
                self.w2_scale.data.view(torch.uint8).fill_(122)
            else:
                self.w13_scale.data.fill_(2.0**-5)
                self.w2_scale.data.fill_(2.0**-5)
        else:
            self.w13_weight.data.normal_(std=0.02)
            self.w2_weight.data.normal_(std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        *,
        draft_routing_mode: DraftRoutingMode = "none",
        draft_row_mask: torch.Tensor | None = None,
        draft_topk: int | None = None,
        draft_min_retained_mass: float = 0.0,
        valid_draft_mask: torch.Tensor | None = None,
        grad_row_mask: torch.Tensor | None = None,
        grad_row_slice: slice | None = None,
    ) -> torch.Tensor:
        shape = x.shape
        gate_trainable = bool(self.gate.weight.requires_grad or self.gate.bias.requires_grad)
        if self.gate._track_router_kl and self.gate._base_weight is not None:
            self.gate._last_router_kl = self.gate.compute_router_kl(x)
        # Keep frozen backbone router detached; pass live activations when MTP router is trainable.
        weights, indices = self.gate(
            x if gate_trainable else x.detach(),
            draft_routing_mode=draft_routing_mode,
            draft_row_mask=draft_row_mask,
            draft_topk=draft_topk,
            draft_min_retained_mass=draft_min_retained_mass,
            valid_draft_mask=valid_draft_mask,
        )
        x_flat = x.reshape(-1, self.dim)
        if grad_row_mask is not None:
            g_flat = grad_row_mask.reshape(-1)
        elif grad_row_slice is not None and x.ndim >= 2:
            g_mask = torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device)
            g_mask[..., grad_row_slice] = True
            g_flat = g_mask.reshape(-1)
        else:
            g_flat = None

        # TP-partitioned routed experts need TP all-reduce on dX in backward (`tp_copy_to_region`)
        # and TP all-reduce on Y in forward (`tp_reduce_from_region`).
        x_mp = tp_copy_to_region(x_flat, self.tp_group)
        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        y_local = x_flat.new_zeros(x_flat.shape, dtype=acc_dtype)

        k_slots = indices.shape[1]
        flat_e = indices.reshape(-1)
        if flat_e.numel() > 0:
            # Restrict routing dispatch strictly to this TP rank's local experts (automatically excludes -1).
            local_mask = (flat_e >= self.experts_start_idx) & (flat_e < self.experts_end_idx)
            local_assign = torch.nonzero(local_mask, as_tuple=False).squeeze(-1)
            if local_assign.numel() > 0:
                local_e = flat_e.index_select(0, local_assign) - self.experts_start_idx
                sort_idx = torch.argsort(local_e, stable=False)
                sorted_assign = local_assign.index_select(0, sort_idx)
                sorted_e = local_e.index_select(0, sort_idx)
                local_tok = torch.div(sorted_assign, k_slots, rounding_mode="floor")
                sorted_w = weights.reshape(-1).index_select(0, sorted_assign)

                counts = torch.bincount(sorted_e, minlength=self.n_local_experts)
                active_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1).to(torch.int32)
                offs = counts.index_select(0, active_ids.long()).cumsum(0, dtype=torch.int32)
                x_sorted = x_mp.index_select(0, local_tok)

                if torch.is_grad_enabled() and (x_sorted.requires_grad or sorted_w.requires_grad):
                    grad_mask_sorted = g_flat.index_select(0, local_tok) if g_flat is not None else None
                    y_sorted = FrozenGroupedMXFP4MoEFn.apply(
                        x_sorted,
                        sorted_w,
                        self.w13_weight,
                        self.w13_scale,
                        self.w2_weight,
                        self.w2_scale,
                        active_ids,
                        offs,
                        sorted_e,
                        grad_mask_sorted,
                        self.expert_dtype,
                        self.block_size,
                        self.swiglu_limit,
                    )
                else:
                    y_sorted = grouped_moe_forward_no_grad(
                        x_sorted,
                        sorted_w,
                        self.w13_weight,
                        self.w13_scale,
                        self.w2_weight,
                        self.w2_scale,
                        active_ids,
                        offs,
                        quant_type=self.expert_dtype,
                        block_size=self.block_size,
                        swiglu_limit=self.swiglu_limit,
                    )
                y_local = y_local.index_add(0, local_tok, y_sorted.to(acc_dtype))

        y_routed = tp_reduce_from_region(y_local, self.tp_group).view(shape)
        if grad_row_slice is not None:
            y_shared = self.shared_experts(x, active_row_mask=grad_row_slice).to(acc_dtype)
        else:
            y_shared = self.shared_experts(x_flat, active_row_mask=g_flat).to(acc_dtype).view(shape)
        return (y_routed + y_shared).to(x.dtype)


class DSV41Block(nn.Module):
    """DeepSeek-V4.1 mHC (`hc_mult=4`) transformer block with optional Engram and checkpointing."""

    attention_cls = DSV41Attention

    def __init__(
        self,
        layer_id: int,
        cfg: DSV41Config,
        mesh: ProcessMesh,
        *,
        lora_targets: set[str] | None = None,
        lora_rank: int = 256,
        lora_alpha: float = 512.0,
        fp8_qat: bool = False,
        qat_granularity: Literal["1x32", "32x32"] = "1x32",
        use_native_kernels: bool = True,
        shared_freqs_cis: torch.Tensor | None = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = cfg.norm_eps
        self.hc_mult = cfg.hc_mult
        self.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters
        self.hc_eps = cfg.hc_eps

        self.attn = self.attention_cls(
            layer_id,
            cfg,
            mesh,
            lora_targets=lora_targets,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            fp8_qat=fp8_qat,
            qat_granularity=qat_granularity,
            use_native_kernels=use_native_kernels,
            shared_freqs_cis=shared_freqs_cis,
        )
        self.ffn = DSV41MoE(layer_id, cfg, mesh, use_native_kernels=use_native_kernels)
        self.engram = (
            DSV41Engram(cfg, layer_id, mesh, use_native_kernels=use_native_kernels)
            if (layer_id < cfg.n_layers and layer_id in cfg.engram_layer_ids)
            else None
        )
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps, device=mesh.device)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps, device=mesh.device)

        mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult
        hc_dim = cfg.hc_mult * cfg.dim
        self.hc_attn_fn = nn.Parameter(
            torch.zeros(mix_hc, hc_dim, dtype=torch.float32, device=mesh.device), requires_grad=False
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.zeros(mix_hc, hc_dim, dtype=torch.float32, device=mesh.device), requires_grad=False
        )
        self.hc_attn_base = nn.Parameter(
            torch.zeros(mix_hc, dtype=torch.float32, device=mesh.device), requires_grad=False
        )
        self.hc_ffn_base = nn.Parameter(
            torch.zeros(mix_hc, dtype=torch.float32, device=mesh.device), requires_grad=False
        )
        self.hc_attn_scale = nn.Parameter(
            torch.ones(3, dtype=torch.float32, device=mesh.device), requires_grad=False
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.ones(3, dtype=torch.float32, device=mesh.device), requires_grad=False
        )

    def hc_mixes(self, x: torch.Tensor, hc_fn, hc_scale, hc_base):
        if not torch.is_grad_enabled() and x.size(0) * x.size(1) > 4096:
            # Chunk along sequence length by total token budget (`B * S <= 4096`) to avoid FP32 scratch spikes (0.0 ULP exact).
            bsz, seqlen = x.shape[0], x.shape[1]
            mixes = x.new_empty((bsz, seqlen, hc_fn.size(0)), dtype=torch.float32)
            s_chunk = max(1, 4096 // max(bsz, 1))
            for s0 in range(0, seqlen, s_chunk):
                s1 = min(seqlen, s0 + s_chunk)
                xf_c = x[:, s0:s1].flatten(2).float()
                rsqrt_c = torch.rsqrt(xf_c.square().mean(-1, keepdim=True) + self.norm_eps)
                mixes[:, s0:s1] = F.linear(xf_c, hc_fn) * rsqrt_c
                del xf_c, rsqrt_c
            return hc_split_sinkhorn_torch(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, hc_fn) * rsqrt
        return hc_split_sinkhorn_torch(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() and x.size(0) * x.size(1) > 4096:
            # Chunk 5D `[B, S, hc_mult, hc_mult, dim]` FP32 broadcast by token budget (`B * S <= 4096`) to cap working scratch.
            bsz, seqlen = x.shape[0], x.shape[1]
            out = torch.empty_like(residual)
            s_chunk = max(1, 4096 // max(bsz, 1))
            for s0 in range(0, seqlen, s_chunk):
                s1 = min(seqlen, s0 + s_chunk)
                y_c = post[:, s0:s1].unsqueeze(-1) * x[:, s0:s1].float().unsqueeze(-2) + torch.sum(
                    comb[:, s0:s1].unsqueeze(-1) * residual[:, s0:s1].float().unsqueeze(-2), dim=2
                )
                out[:, s0:s1] = y_c.to(residual.dtype)
                del y_c
            return out
        y = post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.sum(
            comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2
        )
        return y.to(x.dtype)

    @torch.no_grad()
    def forward_clean_prefix(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        runtime_state: dict[str, Any],
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if self.engram is not None and engram_hashes is not None:
            x = self.engram(x, engram_hashes[:, :, self.engram.layer_hash_index, :], engram_mask)
        tap_in = x.mean(dim=2)
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        h_in = self.attn_norm(self.hc_pre(x, pre_mix))
        h_attn, win_kv, prefix_topk = self.attn.forward_clean_prefix(h_in, runtime_state)
        x = self.hc_post(h_attn, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        h_ffn = self.ffn(self.ffn_norm(self.hc_pre(x, attn_pre)))
        x = self.hc_post(h_ffn, residual, ffn_post, ffn_comb)
        return x, ffn_pre, win_kv, prefix_topk, tap_in

    def forward_window_block(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        positions: torch.Tensor,
        prefix_win_kv: torch.Tensor,
        prefix_valid_mask: torch.Tensor,
        block_attn_mask: torch.Tensor,
        *,
        prefix_comp_kv: torch.Tensor | None = None,
        prefix_comp_valid_mask: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        lora_row_mask: torch.Tensor | slice | None = None,
        grad_row_mask: torch.Tensor | None = None,
        grad_row_slice: slice | None = None,
        draft_row_mask: torch.Tensor | None = None,
        draft_routing_mode: DraftRoutingMode = "none",
        draft_topk: int | None = None,
        draft_min_retained_mass: float = 0.0,
        valid_draft_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.engram is not None and engram_hashes is not None:
            x = self.engram(x, engram_hashes[:, :, self.engram.layer_hash_index, :], engram_mask)
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        h_in = self.attn_norm(self.hc_pre(x, pre_mix))
        attn_grad_mask = grad_row_slice if grad_row_slice is not None else grad_row_mask
        h_attn = self.attn.forward_window_block(
            h_in,
            positions,
            prefix_win_kv,
            prefix_valid_mask,
            block_attn_mask,
            prefix_comp_kv=prefix_comp_kv,
            prefix_comp_valid_mask=prefix_comp_valid_mask,
            lora_row_mask=lora_row_mask,
            grad_row_mask=attn_grad_mask,
        )
        x = self.hc_post(h_attn, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        h_ffn_in = self.ffn_norm(self.hc_pre(x, attn_pre))
        moe_draft_mask = (
            draft_row_mask
            if draft_row_mask is not None
            else (lora_row_mask if isinstance(lora_row_mask, torch.Tensor) else None)
        )
        h_ffn = self.ffn(
            h_ffn_in,
            draft_routing_mode=draft_routing_mode,
            draft_row_mask=moe_draft_mask,
            draft_topk=draft_topk,
            draft_min_retained_mass=draft_min_retained_mass,
            valid_draft_mask=valid_draft_mask,
            grad_row_mask=grad_row_mask,
            grad_row_slice=grad_row_slice,
        )
        x = self.hc_post(h_ffn, residual, ffn_post, ffn_comb)
        return x, ffn_pre


class DSV41ParallelEmbedding(nn.Module):
    """Vocab-sharded embedding supporting both hard token IDs and soft-carry weighted embeddings."""

    def __init__(self, vocab_size: int, dim: int, mesh: ProcessMesh, trainable: bool = False):
        super().__init__()
        assert vocab_size % mesh.tp_size == 0
        self.vocab_size = vocab_size
        self.dim = dim
        self.tp_size = mesh.tp_size
        self.tp_group = mesh.tp_group
        self.part_vocab_size = vocab_size // mesh.tp_size
        self.vocab_start_idx = mesh.tp_rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        dtype = torch.float32 if trainable else torch.bfloat16
        self.weight = nn.Parameter(
            torch.zeros(self.part_vocab_size, dim, dtype=dtype, device=mesh.device),
            requires_grad=trainable,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            mask = (token_ids < self.vocab_start_idx) | (token_ids >= self.vocab_end_idx)
            local_ids = (token_ids - self.vocab_start_idx).masked_fill(mask, 0)
            y = F.embedding(local_ids, self.weight)
            y = y.masked_fill(mask.unsqueeze(-1), 0.0)
            return tp_reduce_from_region(y, self.tp_group)
        return F.embedding(token_ids, self.weight)

    @torch.no_grad()
    def full_weight(self) -> torch.Tensor:
        w = self.weight.detach()
        if self.tp_size > 1 and self.tp_group is not None and dist.is_initialized():
            return tp_gather_from_region(w, self.tp_group, dim=0)
        return w


class DSV41ParallelHead(nn.Module):
    """Vocab-sharded FP32 linear head with exact TP4 forward/backward."""

    def __init__(self, vocab_size: int, dim: int, mesh: ProcessMesh, trainable: bool = False):
        super().__init__()
        assert vocab_size % mesh.tp_size == 0
        self.vocab_size = vocab_size
        self.dim = dim
        self.tp_size = mesh.tp_size
        self.tp_group = mesh.tp_group
        self.part_vocab_size = vocab_size // mesh.tp_size
        self.weight = nn.Parameter(
            torch.zeros(self.part_vocab_size, dim, dtype=torch.float32, device=mesh.device),
            requires_grad=trainable,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = tp_copy_to_region(x.float(), self.tp_group)
        logits_local = F.linear(xf, self.weight.float())
        return tp_gather_from_region(logits_local, self.tp_group, dim=-1)


class DSparkMarkovHead(nn.Module):
    """Trainable FP32 rank-256 Markov transition head (`mtp.2.markov_head`)."""

    def __init__(
        self,
        vocab_size: int,
        rank: int,
        mesh: ProcessMesh,
        trainable: bool = True,
        *,
        fp8_head_qat: bool = False,
    ):
        super().__init__()
        self.embed = DSV41ParallelEmbedding(vocab_size, rank, mesh, trainable=trainable)
        self.head = DSV41ParallelHead(vocab_size, rank, mesh, trainable=trainable)
        self.fp8_head_qat: bool = bool(fp8_head_qat)

    def forward(self, prev_token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(prev_token_ids)
        if self.fp8_head_qat:
            xf = tp_copy_to_region(emb.float(), self.head.tp_group)
            w_q = fake_quantize_markov_head_fp8_ste(self.head.weight, out_dtype=torch.float32)
            logits_local = F.linear(xf, w_q)
            logits = tp_gather_from_region(logits_local, self.head.tp_group, dim=-1)
        else:
            logits = self.head(emb)
        return logits, emb


class DSparkConfidenceHead(nn.Module):
    """Trainable FP32 per-position acceptance confidence head (`mtp.2.confidence_head`)."""

    def __init__(self, input_dim: int, device=None, trainable: bool = True):
        super().__init__()
        self.proj = nn.Linear(input_dim, 1, bias=False, dtype=torch.float32, device=device)
        self.proj.weight.requires_grad_(trainable)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat((hidden.float(), markov_embed.float()), dim=-1)).squeeze(-1)


GlobalKVTapPlacement = Literal["post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"]
GLOBAL_KV_TAP_PLACEMENTS: tuple[GlobalKVTapPlacement, ...] = ("post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn")
GLOBAL_KV_TAP_INDEX_POLICIES: tuple[str, ...] = ("L36_step0", "L36_widen3", "L36_widen8")


def parse_global_kv_index_policy(index_policy: str) -> tuple[str, int]:
    """Validate global KV index policy and return `(policy_name, widen_width)`."""
    if index_policy == "L36_step0":
        return "L36_step0", 1
    if index_policy == "L36_widen3":
        return "L36_widen3", 3
    if index_policy == "L36_widen8":
        return "L36_widen8", 8
    raise ValueError(
        f"Unsupported global KV index_policy={index_policy!r}; expected one of {GLOBAL_KV_TAP_INDEX_POLICIES}"
    )


def widen_score_sorted_indices(
    score_sorted_idx: torch.Tensor,
    committed_comp: torch.Tensor,
    *,
    width: int,
    cap: int = 512,
) -> torch.Tensor:
    """Vectorized score-priority right-widening `[p .. p+width-1]`, deduplicated & capped at `cap`, sorted ascending.

    Expands each valid peak `p` from descending indexer-score order into `[p, p+1, ..., min(committed-1, p+width-1)]`,
    retains the first `<= cap` unique positions in peak-score priority order, then sorts valid indices
    ascending by position with `-1` padding at the tail.
    """
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")
    dev = score_sorted_idx.device
    bsz, k_in = score_sorted_idx.shape
    if bsz == 0 or k_in == 0:
        return torch.full((bsz, cap), -1, dtype=torch.int32, device=dev)

    peaks = score_sorted_idx.to(dtype=torch.int64)
    lim = committed_comp.to(device=dev, dtype=torch.int64).clamp_min(0).view(bsz, 1)
    p_valid = (peaks >= 0) & (peaks < lim)

    offs = torch.arange(width, device=dev, dtype=torch.int64).view(1, 1, width)
    exp_pos = peaks.unsqueeze(-1) + offs  # [W, K, width]
    exp_valid = p_valid.unsqueeze(-1) & (exp_pos >= 0) & (exp_pos < lim.unsqueeze(-1))

    l_tot = k_in * width
    flat_pos = exp_pos.reshape(bsz, l_tot)
    flat_valid = exp_valid.reshape(bsz, l_tot)

    # Sync-free sentinel safely above any valid sequence length while `sent * l_tot + l_tot < int64_max`.
    sent = 1 << 30
    flat_pos_sent = torch.where(flat_valid, flat_pos, torch.full_like(flat_pos, sent))

    # Strictly unique composite key `pos * l_tot + priority_rank` groups duplicates in priority order.
    ranks = torch.arange(l_tot, device=dev, dtype=torch.int64).view(1, l_tot)
    keys = flat_pos_sent * l_tot + ranks
    sorted_keys = torch.sort(keys, dim=-1).values
    sorted_pos = torch.div(sorted_keys, l_tot, rounding_mode="floor")
    sorted_rank = sorted_keys - sorted_pos * l_tot

    is_valid_s = sorted_pos < sent
    if l_tot > 1:
        is_new = torch.ones_like(is_valid_s)
        is_new[:, 1:] = sorted_pos[:, 1:] != sorted_pos[:, :-1]
        is_first = is_valid_s & is_new
    else:
        is_first = is_valid_s

    first_rank = torch.where(is_first, sorted_rank, torch.full_like(sorted_rank, l_tot))
    k_take = min(cap, l_tot)
    top_ranks, top_loc = torch.topk(first_rank, k=k_take, dim=-1, largest=False, sorted=False)
    sel_valid = top_ranks < l_tot
    sel_pos = sorted_pos.gather(1, top_loc)
    sel_pos_sent = torch.where(sel_valid, sel_pos, torch.full_like(sel_pos, sent))
    sel_pos_asc = torch.sort(sel_pos_sent, dim=-1).values
    out_k = torch.where(sel_pos_asc < sent, sel_pos_asc, torch.full_like(sel_pos_asc, -1)).to(torch.int32)
    if k_take < cap:
        out_k = F.pad(out_k, (0, cap - k_take), value=-1)
    return out_k


class GlobalKVTap(nn.Module):
    """Stabilized read-only cross-attention bridge from an MTP block into target layer 20 global KV.

    Consumes target layer 20's frozen compressed KV slots (`ratio=1`, `head_dim=512`,
    `qk_rope_head_dim=64`, YaRN `compress_rope_theta=160000` at uncompressed raw token positions)
    selected by target layer 36's top-512 sparse indices (or score-sorted right-widened `L36_widen8`).
    Replicated across tensor-parallel ranks.

    Stabilization features (all folding to the exact 7 Flare keys on export):
    - Positive `attn_sink` initialization (`attn_sink_init=2.5`) so irrelevant queries drain safely.
    - Optional foldable per-head scalar gate (`use_head_gate=True`) folding into `o_down.weight`.
    - Optional foldable Flamingo `tanh(tap_gate_alpha)` residual gate (`use_tanh_gate=True`) with
      `fold_gate_into_o_up()` folding `o_up.weight * tanh(alpha)` so export emits zero extra keys.
    - Optional training-only bottleneck dropout (`inner_dropout_p`) on `q_low` and `o_low`.
    - Stochastic per-window tap dropout (`tap_dropout_p`, exempting long contexts `>= threshold`)
      matching Flare's `batch >= 16` GlobalKVTap bypass.
    - Optional Layer-36 staleness masking (`max_lag`) and Flare 288-byte NVFP4 `global_kv` parity.
    """

    def __init__(
        self,
        cfg: DSV41Config,
        *,
        num_heads: int | None = None,
        rank: int | None = None,
        device=None,
        trainable: bool = True,
        attn_sink_init: float = 2.5,
        use_tanh_gate: bool = False,
        use_head_gate: bool = False,
        head_gate_init: float = 0.15,
        inner_dropout_p: float = 0.0,
        o_up_init_std: float = 0.01,
        tap_dropout_p: float = 0.0,
        tap_dropout_long_ctx_threshold: int = 16384,
        max_lag: int = 0,
        parity_nvfp4_global_kv: bool = False,
        shared_freqs_cis: torch.Tensor | None = None,
    ):
        super().__init__()
        self.dim = int(cfg.dim)
        self.head_dim = int(cfg.head_dim)
        self.rope_head_dim = int(cfg.rope_head_dim)
        self.num_heads = int(cfg.global_kv_tap_heads if num_heads is None else num_heads)
        self.q_rank = int(cfg.global_kv_tap_rank if rank is None else rank)
        self.o_rank = self.q_rank
        self.norm_eps = float(cfg.norm_eps)
        self.softmax_scale = self.head_dim**-0.5
        self.kv_source_layer = int(cfg.kv_source_layers[-1]) if cfg.kv_source_layers else -1
        self.index_source_layer = int(cfg.index_source_layers[-1]) if cfg.index_source_layers else -1
        self.attn_sink_init = float(attn_sink_init)
        self.use_tanh_gate = bool(use_tanh_gate)
        self.use_head_gate = bool(use_head_gate)
        self.head_gate_init = float(head_gate_init)
        self.inner_dropout_p = float(inner_dropout_p)
        self.o_up_init_std = float(o_up_init_std)
        self.tap_dropout_p = float(tap_dropout_p)
        self.tap_dropout_long_ctx_threshold = int(tap_dropout_long_ctx_threshold)
        self.max_lag = int(max_lag)
        self.parity_nvfp4_global_kv = bool(parity_nvfp4_global_kv)

        self.in_norm = RMSNorm(self.dim, self.norm_eps, device=device)
        self.in_norm.weight = nn.Parameter(
            torch.ones(self.dim, dtype=torch.float32, device=device), requires_grad=trainable
        )
        self.q_down = nn.Linear(self.dim, self.q_rank, bias=False, dtype=torch.float32, device=device)
        self.q_norm = RMSNorm(self.q_rank, self.norm_eps, device=device)
        self.q_norm.weight = nn.Parameter(
            torch.ones(self.q_rank, dtype=torch.float32, device=device), requires_grad=trainable
        )
        self.q_up = nn.Linear(
            self.q_rank, self.num_heads * self.head_dim, bias=False, dtype=torch.float32, device=device
        )
        self.attn_sink = nn.Parameter(
            torch.full((self.num_heads,), self.attn_sink_init, dtype=torch.float32, device=device),
            requires_grad=trainable,
        )
        self.o_down = nn.Linear(
            self.num_heads * self.head_dim, self.o_rank, bias=False, dtype=torch.float32, device=device
        )
        self.o_up = nn.Linear(self.o_rank, self.dim, bias=False, dtype=torch.float32, device=device)
        if self.use_head_gate:
            self.head_gate: nn.Parameter | None = nn.Parameter(
                torch.full((self.num_heads,), self.head_gate_init, dtype=torch.float32, device=device),
                requires_grad=trainable,
            )
        else:
            self.register_parameter("head_gate", None)
        if self.use_tanh_gate:
            self.tap_gate_alpha: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, dtype=torch.float32, device=device), requires_grad=trainable
            )
        else:
            self.register_parameter("tap_gate_alpha", None)

        with torch.no_grad():
            nn.init.normal_(self.q_down.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.q_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.o_down.weight, mean=0.0, std=0.02)
            if self.use_tanh_gate:
                nn.init.normal_(self.o_up.weight, mean=0.0, std=self.o_up_init_std)
            else:
                nn.init.zeros_(self.o_up.weight)

        for p in (self.q_down.weight, self.q_up.weight, self.o_down.weight, self.o_up.weight):
            p.requires_grad_(trainable)

        # Layer-20 uses compress_ratios[20]=1 (uncompressed raw token positions) with YaRN theta=160000.0.
        if shared_freqs_cis is not None:
            freqs_cis = shared_freqs_cis
        else:
            freqs_cis = precompute_freqs_cis(
                self.rope_head_dim,
                cfg.max_seq_len,
                cfg.original_seq_len,
                cfg.compress_rope_theta,
                cfg.rope_factor,
                cfg.beta_fast,
                cfg.beta_slow,
                device=device,
            )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    @torch.no_grad()
    def fold_head_gate_into_o_down(self, *, in_place: bool = False) -> torch.Tensor:
        """Return effective per-head-scaled `o_down.weight` folding away `head_gate`.

        When `in_place=True`, writes the folded matrix back into `self.o_down.weight` and disables
        `use_head_gate` so subsequent inference calls produce bit-equivalent outputs using only
        the 7 canonical Flare tensors.
        """
        w = self.o_down.weight.detach().float()
        if self.use_head_gate and self.head_gate is not None:
            hg = self.head_gate.detach().float().view(1, self.num_heads, 1)
            eff = (w.view(self.o_rank, self.num_heads, self.head_dim) * hg).reshape_as(w).contiguous()
        else:
            eff = w.contiguous()
        if in_place:
            self.o_down.weight.data.copy_(eff.to(device=self.o_down.weight.device, dtype=self.o_down.weight.dtype))
            self.use_head_gate = False
            self.register_parameter("head_gate", None)
        return eff

    @torch.no_grad()
    def fold_gate_into_o_up(self, *, in_place: bool = False) -> torch.Tensor:
        """Return effective `o_up.weight * tanh(tap_gate_alpha)` (folding away the scalar gate).

        When `in_place=True`, writes the folded matrix back into `self.o_up.weight` and disables
        `use_tanh_gate` so subsequent inference calls produce bit-equivalent outputs using only
        the 7 canonical Flare tensors.
        """
        w = self.o_up.weight.detach().float()
        if self.use_tanh_gate and self.tap_gate_alpha is not None:
            eff = (w * torch.tanh(self.tap_gate_alpha.detach().float())).contiguous()
        else:
            eff = w.contiguous()
        if in_place:
            self.o_up.weight.data.copy_(eff.to(device=self.o_up.weight.device, dtype=self.o_up.weight.dtype))
            self.use_tanh_gate = False
            self.register_parameter("tap_gate_alpha", None)
        return eff

    def forward(
        self,
        x: torch.Tensor,
        block_positions: torch.Tensor,
        global_kv: torch.Tensor,
        global_kv_valid: torch.Tensor,
        *,
        block_valid: torch.Tensor | None = None,
        tap_dropout_p: float | None = None,
        tap_dropout_mask: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        global_kv_positions: torch.Tensor | None = None,
        max_lag: int | None = None,
        return_log_probs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Cross-attend `[W, M, dim]` draft states to read-only `[W, K, head_dim]` layer-20 global KV.

        Args:
            tap_dropout_p: optional per-window dropout probability during `self.training` (overrides
                `self.tap_dropout_p` when not `None`).
            tap_dropout_mask: optional `[W]` bool mask where `True` zeroes the tap residual for that
                window during `self.training`.
            prefix_lens: optional `[W]` integer prefix/total lengths; windows with
                `prefix_lens >= self.tap_dropout_long_ctx_threshold` are exempt from
                stochastic tap dropout (`p_drop = 0.0`).
            global_kv_positions: optional `[W, K]` integer token positions of `global_kv` slots for
                exact `rand_lag in [0, max_lag]` staleness masking.
            max_lag: optional staleness lag upper bound during `self.training` (overrides `self.max_lag`).
            return_log_probs: when `True`, returns `(delta, log_probs_ext)` where `log_probs_ext`
                has shape `[W, M, H, K+1]` (over valid KV slots plus the trailing sink logit).
        """
        if global_kv.size(1) == 0:
            z = torch.zeros_like(x)
            if return_log_probs:
                lp0 = torch.zeros((x.size(0), x.size(1), self.num_heads, 1), dtype=torch.float32, device=x.device)
                return z, lp0
            return z
        work_dtype = x.dtype
        bsz, m_len, _ = x.shape
        n_kv = global_kv.size(1)
        kv_in = global_kv
        if self.parity_nvfp4_global_kv:
            kv_in = fake_quantize_global_kv_nvfp4(kv_in)
        kv_valid = global_kv_valid

        eff_lag = self.max_lag if max_lag is None else int(max_lag)
        if self.training and eff_lag > 0 and kv_valid.size(1) > 0:
            # 50% exact lag=0 (fresh KV), 50% uniform lag in [1..eff_lag] for staleness robustness.
            use_lag = torch.rand((bsz,), device=x.device) < 0.5
            rand_lag = torch.where(
                use_lag,
                torch.randint(1, eff_lag + 1, (bsz,), device=x.device),
                torch.zeros((bsz,), dtype=torch.long, device=x.device),
            )
            if global_kv_positions is not None:
                anchor_pos = block_positions[:, :1].to(device=x.device)
                kv_valid = kv_valid & (global_kv_positions.to(device=x.device) < (anchor_pos - rand_lag[:, None]))
            else:
                # `select_topk` sorts Layer-20 slot indices ascending, so the highest valid positions
                # occupy the trailing valid entries in each window.
                n_valid = kv_valid.long().sum(dim=-1)
                keep_count = (n_valid - rand_lag).clamp_min(0)
                valid_rank = kv_valid.long().cumsum(dim=-1)
                kv_valid = kv_valid & (valid_rank <= keep_count[:, None])

        x_norm = self.in_norm(x)
        q_low = self.q_norm(F.linear(x_norm, self.q_down.weight.to(work_dtype)))
        if self.training and self.inner_dropout_p > 0.0:
            q_low = F.dropout(q_low, p=self.inner_dropout_p, training=True)
        q = F.linear(q_low, self.q_up.weight.to(work_dtype)).unflatten(-1, (self.num_heads, self.head_dim))

        live_q = block_positions >= 0
        if block_valid is not None:
            live_q = live_q & block_valid.to(device=block_positions.device, dtype=torch.bool)
        freqs = _gather_freqs_checked(
            self.freqs_cis, block_positions, live_q, ctx_name="GlobalKVTap.block_positions"
        )
        q = apply_rotary_emb_outplace(q, freqs, self.rope_head_dim)

        attn_mask = kv_valid[:, None, :] & live_q[:, :, None]
        kv_w = kv_in.to(work_dtype)
        log_probs_ext: torch.Tensor | None = None
        if return_log_probs:
            q_2d = q.reshape(bsz, m_len * self.num_heads, self.head_dim)
            scores = (
                torch.bmm(q_2d, kv_w.transpose(-1, -2)).view(bsz, m_len, self.num_heads, n_kv).float()
                * self.softmax_scale
            )
            scores_valid = scores.masked_fill(~attn_mask.unsqueeze(2), -1e4)
            sink_col = self.attn_sink.float().view(1, 1, self.num_heads, 1).expand(bsz, m_len, self.num_heads, 1)
            log_probs_ext = F.log_softmax(torch.cat((scores_valid, sink_col), dim=-1), dim=-1)
            probs = log_probs_ext.exp()[..., :n_kv].masked_fill(~attn_mask.unsqueeze(2), 0.0)
            o = torch.bmm(probs.to(kv_w.dtype).reshape(bsz, m_len * self.num_heads, n_kv), kv_w)
            o = o.view(bsz, m_len, self.num_heads, self.head_dim).to(work_dtype)
        else:
            o = dense_masked_attn_with_sink(q, kv_w, self.attn_sink, attn_mask, self.softmax_scale)
        o = apply_rotary_emb_outplace(o, freqs, self.rope_head_dim, inverse=True)

        if self.use_head_gate and self.head_gate is not None:
            gated_o_down = (
                self.o_down.weight.view(self.o_rank, self.num_heads, self.head_dim)
                * self.head_gate.to(self.o_down.weight.dtype).view(1, self.num_heads, 1)
            ).reshape_as(self.o_down.weight)
        else:
            gated_o_down = self.o_down.weight
        o_low = F.linear(o.flatten(2), gated_o_down.to(work_dtype))
        if self.training and self.inner_dropout_p > 0.0:
            o_low = F.dropout(o_low, p=self.inner_dropout_p, training=True)
        delta = F.linear(o_low, self.o_up.weight.to(work_dtype))
        if self.use_tanh_gate and self.tap_gate_alpha is not None:
            delta = delta * torch.tanh(self.tap_gate_alpha).to(delta.dtype)
        delta = torch.where(live_q.unsqueeze(-1), delta, torch.zeros_like(delta))

        if self.training:
            drop_mask: torch.Tensor | None = None
            if tap_dropout_mask is not None:
                drop_mask = tap_dropout_mask.to(device=x.device, dtype=torch.bool).reshape(bsz)
            else:
                p_drop = self.tap_dropout_p if tap_dropout_p is None else float(tap_dropout_p)
                if p_drop > 0.0:
                    drop_mask = torch.rand(bsz, device=x.device) < p_drop
                    if prefix_lens is not None and self.tap_dropout_long_ctx_threshold > 0:
                        drop_mask = drop_mask & (
                            prefix_lens.to(device=x.device).reshape(bsz) < self.tap_dropout_long_ctx_threshold
                        )
            if drop_mask is not None:
                # Active windows keep exact 1.0x scale (matching Flare's binary batch < 16 gate).
                keep = (~drop_mask).to(delta.dtype).view(bsz, 1, 1)
                delta = delta * keep
        if return_log_probs:
            assert log_probs_ext is not None
            return delta, log_probs_ext
        return delta

    def export_state_dict(self, prefix: str = "mtp.2.global_kv_tap") -> dict[str, torch.Tensor]:
        """Export the exact 7 Flare keys with `head_gate` and `tanh(tap_gate_alpha)` cleanly folded."""
        return {
            f"{prefix}.in_norm.weight": self.in_norm.weight.detach().float().cpu().contiguous(),
            f"{prefix}.q_down.weight": self.q_down.weight.detach().float().cpu().contiguous(),
            f"{prefix}.q_norm.weight": self.q_norm.weight.detach().float().cpu().contiguous(),
            f"{prefix}.q_up.weight": self.q_up.weight.detach().float().cpu().contiguous(),
            f"{prefix}.attn_sink": self.attn_sink.detach().float().cpu().contiguous(),
            f"{prefix}.o_down.weight": self.fold_head_gate_into_o_down(in_place=False).cpu().contiguous(),
            f"{prefix}.o_up.weight": self.fold_gate_into_o_up(in_place=False).cpu().contiguous(),
        }

    def load_state_dict_from_flat(self, state: dict[str, torch.Tensor], prefix: str = "mtp.2.global_kv_tap") -> None:
        dev = self.o_up.weight.device
        with torch.no_grad():
            self.in_norm.weight.copy_(state[f"{prefix}.in_norm.weight"].to(device=dev, dtype=self.in_norm.weight.dtype))
            self.q_down.weight.copy_(state[f"{prefix}.q_down.weight"].to(device=dev, dtype=self.q_down.weight.dtype))
            self.q_norm.weight.copy_(state[f"{prefix}.q_norm.weight"].to(device=dev, dtype=self.q_norm.weight.dtype))
            self.q_up.weight.copy_(state[f"{prefix}.q_up.weight"].to(device=dev, dtype=self.q_up.weight.dtype))
            self.attn_sink.copy_(state[f"{prefix}.attn_sink"].to(device=dev, dtype=torch.float32))
            o_down_src = state[f"{prefix}.o_down.weight"].to(device=dev, dtype=self.o_down.weight.dtype)
            hg_key = f"{prefix}.head_gate"
            if self.use_head_gate and self.head_gate is not None:
                self.o_down.weight.copy_(o_down_src)
                if hg_key in state:
                    self.head_gate.copy_(state[hg_key].to(device=dev, dtype=torch.float32).reshape_as(self.head_gate))
                else:
                    # Preserve exact forward equivalence when loading a folded 7-key checkpoint.
                    self.head_gate.fill_(1.0)
            else:
                if hg_key in state:
                    hg = state[hg_key].to(device=dev, dtype=torch.float32).view(1, self.num_heads, 1)
                    folded_od = (
                        o_down_src.float().view(self.o_rank, self.num_heads, self.head_dim) * hg
                    ).reshape_as(o_down_src)
                    self.o_down.weight.copy_(folded_od.to(self.o_down.weight.dtype))
                else:
                    self.o_down.weight.copy_(o_down_src)

            o_up_src = state[f"{prefix}.o_up.weight"].to(device=dev, dtype=self.o_up.weight.dtype)
            alpha_key = f"{prefix}.tap_gate_alpha"
            if self.use_tanh_gate and self.tap_gate_alpha is not None:
                if alpha_key in state:
                    self.o_up.weight.copy_(o_up_src)
                    self.tap_gate_alpha.copy_(
                        state[alpha_key].to(device=dev, dtype=torch.float32).reshape_as(self.tap_gate_alpha)
                    )
                elif float(o_up_src.abs().max().item()) > 0.0:
                    # Preserve exact forward equivalence when loading a folded 7-key checkpoint.
                    inv_t = 1.0 / math.tanh(1.0)
                    self.o_up.weight.copy_((o_up_src.float() * inv_t).to(self.o_up.weight.dtype))
                    self.tap_gate_alpha.fill_(1.0)
                else:
                    # Break `(o_up=0, alpha=0)` dead saddle point while preserving exact zero step-0 output.
                    nn.init.normal_(self.o_up.weight, mean=0.0, std=self.o_up_init_std)
                    self.tap_gate_alpha.zero_()
            else:
                if alpha_key in state:
                    alpha_val = state[alpha_key].to(device=dev, dtype=torch.float32).reshape(())
                    folded = (o_up_src.float() * torch.tanh(alpha_val)).to(self.o_up.weight.dtype)
                    self.o_up.weight.copy_(folded)
                else:
                    self.o_up.weight.copy_(o_up_src)


class DSV41DSparkBlock(DSV41Block):
    """DeepSeek-V4.1 native DSpark MTP block (`mtp.0..2`) with trainable LoRA + Markov/Confidence heads."""

    attention_cls = DSV41DSparkAttention

    def __init__(
        self,
        layer_id: int,
        cfg: DSV41Config,
        mesh: ProcessMesh,
        *,
        lora_targets: set[str] | None = None,
        lora_rank: int = 256,
        lora_alpha: float = 512.0,
        fp8_qat: bool = False,
        qat_granularity: Literal["1x32", "32x32"] = "1x32",
        train_markov_and_conf: bool = True,
        enable_global_kv_tap: bool = False,
        attach_global_kv_tap: bool | None = None,
        global_kv_tap_heads: int | None = None,
        global_kv_tap_rank: int | None = None,
        global_kv_tap_attn_sink_init: float = 2.5,
        global_kv_tap_use_tanh_gate: bool = False,
        global_kv_tap_use_head_gate: bool = False,
        global_kv_tap_head_gate_init: float = 0.15,
        global_kv_tap_inner_dropout_p: float = 0.0,
        global_kv_tap_dropout_p: float = 0.0,
        global_kv_tap_long_ctx_threshold: int = 16384,
        global_kv_tap_max_lag: int = 0,
        use_native_kernels: bool = True,
        shared_freqs_cis: torch.Tensor | None = None,
        shared_comp_freqs_cis: torch.Tensor | None = None,
    ):
        super().__init__(
            layer_id,
            cfg,
            mesh,
            lora_targets=lora_targets,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            fp8_qat=fp8_qat,
            qat_granularity=qat_granularity,
            use_native_kernels=use_native_kernels,
            shared_freqs_cis=shared_freqs_cis,
        )
        self.stage_id = layer_id - cfg.n_layers
        targets = lora_targets or set()
        if self.stage_id == 0:
            base_mp = FrozenQuantLinear(
                cfg.dim * len(cfg.dspark_target_layer_ids),
                cfg.dim,
                quant_type=cfg.weight_dtype,
                use_native_kernels=use_native_kernels,
                device=mesh.device,
            )
            self.main_proj = (
                RowSelectiveLoRALinear(
                    base_mp,
                    rank=lora_rank,
                    alpha=lora_alpha,
                    adapter_name="mtp.0.main_proj",
                    fp8_qat=fp8_qat,
                    qat_granularity=qat_granularity,
                )
                if "main_proj" in targets
                else base_mp
            )
            self.main_norm = RMSNorm(cfg.dim, cfg.norm_eps, device=mesh.device)
        else:
            self.main_proj = None
            self.main_norm = None

        if self.stage_id == cfg.n_mtp_layers - 1:
            self.norm = RMSNorm(cfg.dim, cfg.norm_eps, device=mesh.device)
            self.markov_head = DSparkMarkovHead(
                cfg.vocab_size, cfg.dspark_markov_rank, mesh, trainable=train_markov_and_conf
            )
            self.confidence_head = DSparkConfidenceHead(
                cfg.dim + cfg.dspark_markov_rank, device=mesh.device, trainable=train_markov_and_conf
            )
        else:
            self.norm = None
            self.markov_head = None
            self.confidence_head = None

        should_attach_tap = (
            (enable_global_kv_tap and self.stage_id == cfg.n_mtp_layers - 1)
            if attach_global_kv_tap is None
            else bool(attach_global_kv_tap)
        )
        self.global_kv_tap = (
            GlobalKVTap(
                cfg,
                num_heads=global_kv_tap_heads,
                rank=global_kv_tap_rank,
                device=mesh.device,
                trainable=train_markov_and_conf,
                attn_sink_init=global_kv_tap_attn_sink_init,
                use_tanh_gate=global_kv_tap_use_tanh_gate,
                use_head_gate=global_kv_tap_use_head_gate,
                head_gate_init=global_kv_tap_head_gate_init,
                inner_dropout_p=global_kv_tap_inner_dropout_p,
                tap_dropout_p=global_kv_tap_dropout_p,
                tap_dropout_long_ctx_threshold=global_kv_tap_long_ctx_threshold,
                max_lag=global_kv_tap_max_lag,
                shared_freqs_cis=shared_comp_freqs_cis,
            )
            if should_attach_tap
            else None
        )

    def project_main_hidden(self, main_hidden: torch.Tensor) -> torch.Tensor:
        assert self.main_proj is not None and self.main_norm is not None
        return self.main_norm(self.main_proj(main_hidden))

    def forward_dspark_windows(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        block_positions: torch.Tensor,
        main_x_win: torch.Tensor,
        main_positions: torch.Tensor,
        main_valid: torch.Tensor,
        block_valid: torch.Tensor,
        *,
        lora_row_mask: torch.Tensor | None = None,
        grad_row_mask: torch.Tensor | None = None,
        pre_ffn_tap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        h_in = self.attn_norm(self.hc_pre(x, pre_mix))
        h_attn = self.attn.forward_dspark_windows(
            h_in,
            block_positions,
            main_x_win,
            main_positions,
            main_valid,
            block_valid,
            lora_row_mask=lora_row_mask,
            grad_row_mask=grad_row_mask,
        )
        x = self.hc_post(h_attn, residual, attn_post, attn_comb)

        if pre_ffn_tap_fn is not None:
            c_mid = self.hc_pre(x, attn_pre)
            delta = pre_ffn_tap_fn(c_mid)
            x = x + delta.unsqueeze(2)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        h_ffn = self.ffn(self.ffn_norm(self.hc_pre(x, attn_pre)), grad_row_mask=grad_row_mask)
        x = self.hc_post(h_ffn, residual, ffn_post, ffn_comb)
        return x, ffn_pre


def make_identity_pre_mix(bsz: int, seqlen: int, hc_mult: int, device) -> torch.Tensor:
    pre = torch.zeros(bsz, seqlen, hc_mult, dtype=torch.float32, device=device)
    pre[:, :, 0] = 1.0
    return pre


# ---------------------------------------------------------------------------
# Unified DeepSeek-V4.1 Model (Backbone + MTP + Clean Prefix + One-Pass + DSpark)
# ---------------------------------------------------------------------------


def build_onepass_pvd_mask(
    v_len: int,
    *,
    tree_ancestry: torch.Tensor | None = None,
    valid_v: torch.Tensor | None = None,
    valid_d: torch.Tensor | None = None,
    device=None,
) -> torch.Tensor:
    """Build exact One-Pass `[V | P' | D]` block attention mask of shape `[B, 2*V, 2*V]`.

    Matches `SoloSpec/serving/sglang_qwen38_onepass/qwen_onepass_runtime.py:44-53`:
    - Rows `0 .. V-1` (`V`, verifier): causal (or `tree_ancestry`) over `0 .. V-1`, zero on `V .. 2V-1`.
    - Row `V` (`P'`, duplicated pending anchor): attends ONLY to itself (`tail[V, V] = True`),
      zero on `V` and `D` (plus committed prefix via prefix mask).
    - Rows `V+1 .. 2V-1` (`D`, noisy draft): attends to ALL valid verifier rows `0 .. V-1`,
      NOT to `P'` (`tail[V+1:, V] = False`), and bidirectionally over all valid `D` rows.
    """
    m = 2 * v_len
    bsz = 1
    if tree_ancestry is not None:
        bsz = tree_ancestry.shape[0]
        device = tree_ancestry.device
    elif valid_v is not None:
        bsz = valid_v.shape[0]
        device = valid_v.device
    elif valid_d is not None:
        bsz = valid_d.shape[0]
        device = valid_d.device

    mask = torch.zeros(bsz, m, m, dtype=torch.bool, device=device)
    if tree_ancestry is not None:
        mask[:, :v_len, :v_len] = tree_ancestry.bool()
    else:
        causal = torch.tril(torch.ones(v_len, v_len, dtype=torch.bool, device=device))
        mask[:, :v_len, :v_len] = causal.unsqueeze(0)

    # Pending anchor P' at row V sees committed prefix + itself.
    mask[:, v_len, v_len] = True
    # Draft rows D at rows V+1..2V-1 see committed prefix + all V + bidirectional D (never P').
    mask[:, v_len + 1 :, :v_len] = True
    mask[:, v_len + 1 :, v_len + 1 :] = True

    if valid_v is not None:
        mask[:, :, :v_len] &= valid_v.unsqueeze(1)
        # Keep diagonal of V rows True to avoid empty rows on padded entries.
        v_idx = torch.arange(v_len, device=device)
        mask[:, v_idx, v_idx] = True
    if valid_d is not None:
        mask[:, :, v_len + 1 :] &= valid_d.unsqueeze(1)
        d_idx = torch.arange(v_len + 1, m, device=device)
        mask[:, d_idx, d_idx] = True
    return mask


class DSV41Model(nn.Module):
    """DeepSeek-V4.1-Flash-1214 model supporting Stage 1 (SoloDSpark) and Stage 2 (One-Pass SoloSpec)."""

    def __init__(
        self,
        cfg: DSV41Config,
        mesh: ProcessMesh,
        *,
        build_backbone: bool = True,
        build_mtp: bool = True,
        backbone_lora_targets: set[str] | None = None,
        mtp_lora_targets: set[str] | None = None,
        lora_rank: int = 256,
        lora_alpha: float = 512.0,
        fp8_qat: bool = False,
        qat_granularity: Literal["1x32", "32x32"] = "1x32",
        train_mtp_heads: bool = False,
        enable_global_kv_tap: bool = False,
        global_kv_tap_placement: GlobalKVTapPlacement = "post_mtp2",
        global_kv_tap_heads: int | None = None,
        global_kv_tap_rank: int | None = None,
        global_kv_tap_attn_sink_init: float = 2.5,
        global_kv_tap_use_tanh_gate: bool = False,
        global_kv_tap_use_head_gate: bool = False,
        global_kv_tap_head_gate_init: float = 0.15,
        global_kv_tap_inner_dropout_p: float = 0.0,
        global_kv_tap_dropout_p: float = 0.0,
        global_kv_tap_long_ctx_threshold: int = 16384,
        global_kv_tap_max_lag: int = 0,
        use_native_kernels: bool = True,
        engram_token_map: list[int] | None = None,
    ):
        super().__init__()
        if global_kv_tap_placement not in GLOBAL_KV_TAP_PLACEMENTS:
            raise ValueError(
                f"Unsupported global_kv_tap_placement={global_kv_tap_placement!r}; "
                f"expected one of {GLOBAL_KV_TAP_PLACEMENTS}"
            )
        self.cfg = cfg
        self.mesh = mesh
        self.hc_mult = cfg.hc_mult
        self.target_layer_ids = tuple(cfg.dspark_target_layer_ids)
        self.global_kv_tap_placement: GlobalKVTapPlacement = global_kv_tap_placement
        self.parity_nvfp4_draft_head: bool = False
        self.parity_draft_head_w4a4_prob: float = 0.0
        self.parity_draft_head_act_scale: float = 1.0
        self.parity_draft_head_tp_shards: int = 4
        self.register_buffer("_nvfp4_draft_head_weight", None, persistent=False)

        self.embed = DSV41ParallelEmbedding(cfg.vocab_size, cfg.dim, mesh, trainable=False)
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps, device=mesh.device)
        self.head = DSV41ParallelHead(cfg.vocab_size, cfg.dim, mesh, trainable=False)

        self.engram_hash = (
            SimpleNgramHasher(cfg, token_map=engram_token_map, device=mesh.device)
            if (build_backbone and len(cfg.engram_layer_ids) > 0)
            else None
        )

        # Share at most two distinct RoPE tables (`theta=10000` plain vs `theta=160000` YaRN compressed)
        # across all backbone, MTP, and GlobalKVTap consumers (saving ~670 MiB HBM at 64K).
        freqs_plain = precompute_freqs_cis(
            cfg.rope_head_dim,
            cfg.max_seq_len,
            0,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
            device=mesh.device,
        )
        need_comp_freqs = bool(enable_global_kv_tap) or (
            build_backbone and any(cfg.compress_ratios[i] for i in range(cfg.n_layers))
        )
        freqs_comp = (
            precompute_freqs_cis(
                cfg.rope_head_dim,
                cfg.max_seq_len,
                cfg.original_seq_len,
                cfg.compress_rope_theta,
                cfg.rope_factor,
                cfg.beta_fast,
                cfg.beta_slow,
                device=mesh.device,
            )
            if need_comp_freqs
            else None
        )

        self.layers = nn.ModuleList()
        if build_backbone:
            for layer_id in range(cfg.n_layers):
                self.layers.append(
                    DSV41Block(
                        layer_id,
                        cfg,
                        mesh,
                        lora_targets=backbone_lora_targets,
                        lora_rank=lora_rank,
                        lora_alpha=lora_alpha,
                        fp8_qat=fp8_qat,
                        qat_granularity=qat_granularity,
                        use_native_kernels=use_native_kernels,
                        shared_freqs_cis=freqs_comp if cfg.compress_ratios[layer_id] else freqs_plain,
                    )
                )

        self.mtp = nn.ModuleList()
        if build_mtp and cfg.n_mtp_layers > 0:
            tap_stage_target = (
                max(0, cfg.n_mtp_layers - 2)
                if global_kv_tap_placement == "pre_mtp1_ffn"
                else (cfg.n_mtp_layers - 1)
            )
            for stage_id in range(cfg.n_mtp_layers):
                mtp_layer_id = cfg.n_layers + stage_id
                self.mtp.append(
                    DSV41DSparkBlock(
                        mtp_layer_id,
                        cfg,
                        mesh,
                        lora_targets=mtp_lora_targets,
                        lora_rank=lora_rank,
                        lora_alpha=lora_alpha,
                        fp8_qat=fp8_qat,
                        qat_granularity=qat_granularity,
                        train_markov_and_conf=train_mtp_heads,
                        enable_global_kv_tap=enable_global_kv_tap,
                        attach_global_kv_tap=(enable_global_kv_tap and stage_id == tap_stage_target),
                        global_kv_tap_heads=global_kv_tap_heads,
                        global_kv_tap_rank=global_kv_tap_rank,
                        global_kv_tap_attn_sink_init=global_kv_tap_attn_sink_init,
                        global_kv_tap_use_tanh_gate=global_kv_tap_use_tanh_gate,
                        global_kv_tap_use_head_gate=global_kv_tap_use_head_gate,
                        global_kv_tap_head_gate_init=global_kv_tap_head_gate_init,
                        global_kv_tap_inner_dropout_p=global_kv_tap_inner_dropout_p,
                        global_kv_tap_dropout_p=global_kv_tap_dropout_p,
                        global_kv_tap_long_ctx_threshold=global_kv_tap_long_ctx_threshold,
                        global_kv_tap_max_lag=global_kv_tap_max_lag,
                        use_native_kernels=use_native_kernels,
                        shared_freqs_cis=freqs_comp if cfg.compress_ratios[mtp_layer_id] else freqs_plain,
                        shared_comp_freqs_cis=freqs_comp,
                    )
                )

    def get_global_kv_tap(self) -> tuple[GlobalKVTap | None, int, str]:
        """Return `(tap_module_or_none, stage_idx, placement)` for the active MTP `GlobalKVTap`."""
        for stage_idx, blk in enumerate(self.mtp):
            tap = getattr(blk, "global_kv_tap", None)
            if tap is not None:
                return tap, stage_idx, self.global_kv_tap_placement
        return None, -1, self.global_kv_tap_placement

    def init_random_for_test(self, seed: int = 0) -> None:
        """Initialize all frozen base weights with small random values for synthetic smoke tests."""
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def randn(shape, std=0.02):
            return torch.randn(shape, generator=gen, dtype=torch.float32) * std

        with torch.no_grad():
            self.embed.weight.copy_(randn(self.embed.weight.shape, 0.05).to(self.embed.weight.device, self.embed.weight.dtype))
            self.head.weight.copy_(randn(self.head.weight.shape, 0.05).to(self.head.weight.device, self.head.weight.dtype))
            for mod in self.modules():
                if isinstance(mod, FrozenQuantLinear):
                    mod.load_float_weight(randn((mod.out_features, mod.in_features), 0.04))
                elif isinstance(mod, FullParamMXFP8Linear):
                    mod.weight.copy_(randn((mod.out_features, mod.in_features), 0.04).to(mod.weight.device))
                elif isinstance(mod, DSV41MoE):
                    mod.init_random_weights(gen, std=0.04)
                elif isinstance(mod, DSV41Gate):
                    mod.weight.copy_(randn(mod.weight.shape, 0.04).to(mod.weight.device))
                    mod.bias.zero_()
                    mod.bias_vl.zero_()
                elif isinstance(mod, DSV41Block):
                    mod.hc_attn_fn.copy_(randn(mod.hc_attn_fn.shape, 0.02).to(mod.hc_attn_fn.device))
                    mod.hc_ffn_fn.copy_(randn(mod.hc_ffn_fn.shape, 0.02).to(mod.hc_ffn_fn.device))
                    mod.hc_attn_base.zero_()
                    mod.hc_ffn_base.zero_()
                    mod.hc_attn_scale.fill_(0.1)
                    mod.hc_ffn_scale.fill_(0.1)
                elif isinstance(mod, DSparkMarkovHead):
                    mod.embed.weight.copy_(randn(mod.embed.weight.shape, 0.04).to(mod.embed.weight.device))
                    mod.head.weight.copy_(randn(mod.head.weight.shape, 0.04).to(mod.head.weight.device))
                elif isinstance(mod, DSparkConfidenceHead):
                    mod.proj.weight.copy_(randn(mod.proj.weight.shape, 0.04).to(mod.proj.weight.device))
                elif isinstance(mod, GlobalKVTap):
                    mod.in_norm.weight.fill_(1.0)
                    mod.q_norm.weight.fill_(1.0)
                    mod.q_down.weight.copy_(randn(mod.q_down.weight.shape, 0.04).to(mod.q_down.weight.device))
                    mod.q_up.weight.copy_(randn(mod.q_up.weight.shape, 0.04).to(mod.q_up.weight.device))
                    mod.o_down.weight.copy_(randn(mod.o_down.weight.shape, 0.04).to(mod.o_down.weight.device))
                    if mod.use_tanh_gate and mod.tap_gate_alpha is not None:
                        mod.o_up.weight.copy_(
                            randn(mod.o_up.weight.shape, mod.o_up_init_std).to(mod.o_up.weight.device)
                        )
                        mod.tap_gate_alpha.zero_()
                    else:
                        mod.o_up.weight.zero_()
                    mod.attn_sink.fill_(mod.attn_sink_init)
                    if mod.use_head_gate and mod.head_gate is not None:
                        mod.head_gate.fill_(mod.head_gate_init)
                elif isinstance(mod, CPUOffloadedEngramEmbedding):
                    q = randn(mod.weight.shape, 0.05).to(torch.float8_e4m3fn)
                    mod.weight.copy_(q)
                    mod.scale.fill_(1.0)

    def lora_modules(self) -> list[RowSelectiveLoRALinear]:
        return [m for m in self.modules() if isinstance(m, RowSelectiveLoRALinear)]

    def full_param_mxfp8_modules(self) -> list[FullParamMXFP8Linear]:
        return [m for m in self.modules() if isinstance(m, FullParamMXFP8Linear)]

    def trainable_parameters(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return `(all_trainable_params, tp_replicated_trainable_params)`."""
        all_p: list[nn.Parameter] = []
        rep_p: list[nn.Parameter] = []
        sharded_ids: set[int] = set()
        for mod in self.modules():
            if isinstance(mod, RowSelectiveLoRALinear):
                if mod.base.parallel_mode == "column":
                    sharded_ids.add(id(mod.lora_B))
                elif mod.base.parallel_mode == "row":
                    sharded_ids.add(id(mod.lora_A))
            elif isinstance(mod, FullParamMXFP8Linear):
                if mod.parallel_mode in ("column", "row") and mod.tp_size > 1:
                    sharded_ids.add(id(mod.weight))
            elif isinstance(mod, DSV41Attention):
                if mod.tp_size > 1:
                    sharded_ids.add(id(mod.attn_sink))
            elif isinstance(mod, (DSV41ParallelEmbedding, DSV41ParallelHead)):
                sharded_ids.add(id(mod.weight))
        for p in self.parameters():
            if p.requires_grad:
                all_p.append(p)
                if id(p) not in sharded_ids:
                    rep_p.append(p)
        return all_p, rep_p

    def soft_embed(self, ids: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        """Weighted embedding over top-k carry tokens: `ids [..., k]`, `probs [..., k]`."""
        emb = self.embed(ids)
        return (emb.float() * probs.float().unsqueeze(-1)).sum(dim=-2).to(emb.dtype)

    @torch.no_grad()
    def clean_prefix_pass(
        self,
        input_ids: torch.Tensor,
        *,
        capture_only: bool = False,
        capture_score_sorted_topk: bool = True,
    ) -> PrefixCache:
        """Run frozen 40-layer backbone causally (LoRA OFF) and capture KV + taps + hidden states.

        When `capture_only=True`, skips retaining unused `window_kv[0..39]`, earlier `compress_kv`
        layers, non-final `prefix_topk` layers, and `candidates` / `index_k` past the final index
        source layer (Layer 36) so `32K`/`64K` tap capture fits cleanly in HBM with bit-exact
        identical outputs for `target_taps`, `hidden`, `compress_kv[final]`, and `prefix_topk[final]`.
        """
        set_module_lora_enabled(self, False)
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        engram_hashes = self.engram_hash(input_ids) if self.engram_hash is not None else None
        h = self.embed(input_ids).unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = make_identity_pre_mix(bsz, seqlen, self.hc_mult, device)

        final_kv_src = int(self.cfg.kv_source_layers[-1]) if self.cfg.kv_source_layers else -1
        final_idx_src = int(self.cfg.index_source_layers[-1]) if self.cfg.index_source_layers else -1

        runtime_state: dict[str, Any] = {
            "compress_kv": {},
            "index_k": {},
            "capture_score_sorted_layer": final_idx_src if (capture_score_sorted_topk and final_idx_src >= 0) else -1,
        }
        window_kv: dict[int, torch.Tensor] = {}
        prefix_topk: dict[int, torch.Tensor] = {}
        prefix_topk_score_sorted: dict[int, torch.Tensor] = {}
        layer_kv_source: dict[int, int] = {}
        layer_index_source: dict[int, int] = {}
        taps: dict[int, torch.Tensor] = {}

        for i, layer in enumerate(self.layers):
            h, pre_mix, wkv, p_topk, tap_in = layer.forward_clean_prefix(
                h, pre_mix, runtime_state, engram_hashes=engram_hashes
            )
            if not capture_only:
                window_kv[i] = wkv
            else:
                del wkv
            if layer.attn.compress_ratio:
                layer_kv_source[i] = runtime_state["kv_source_id"]
                layer_index_source[i] = runtime_state["index_source_id"]
                if layer.attn.is_index_source and p_topk is not None:
                    if (not capture_only) or (i == final_idx_src):
                        prefix_topk[i] = p_topk
                    if i == final_idx_src and "topk_idxs_score_sorted" in runtime_state:
                        prefix_topk_score_sorted[i] = runtime_state["topk_idxs_score_sorted"]
                if capture_only and layer.attn.is_kv_source:
                    for old_k in [k for k in list(runtime_state["compress_kv"].keys()) if k < i]:
                        del runtime_state["compress_kv"][old_k]
                    for old_k in [k for k in list(runtime_state["index_k"].keys()) if k < i]:
                        del runtime_state["index_k"][old_k]
                if capture_only and i == final_idx_src:
                    runtime_state.pop("candidates", None)
                    runtime_state["index_k"].clear()
            if i in self.target_layer_ids:
                taps[i] = tap_in

        h_out = self.norm(self.layers[-1].hc_pre(h, pre_mix))
        ordered_taps = [taps[i] for i in self.target_layer_ids if i in taps]
        if capture_only:
            comp_kv_out = (
                {final_kv_src: runtime_state["compress_kv"][final_kv_src]}
                if final_kv_src in runtime_state["compress_kv"]
                else {}
            )
            index_k_out: dict[int, torch.Tensor] = {}
        else:
            comp_kv_out = runtime_state["compress_kv"]
            index_k_out = runtime_state["index_k"]
        return PrefixCache(
            window_kv=window_kv,
            compress_kv=comp_kv_out,
            index_k=index_k_out,
            layer_kv_source=layer_kv_source,
            layer_index_source=layer_index_source,
            prefix_topk=prefix_topk,
            hidden=h_out,
            target_taps=ordered_taps,
            seq_len=seqlen,
            prefix_topk_score_sorted=prefix_topk_score_sorted,
        )

    def _gather_prefix_window_kv(
        self,
        cache: PrefixCache,
        layer_id: int,
        anchors: torch.Tensor,
        sequence: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Slice `[W, P_win, D]` sliding-window KV and `[W, P_comp, D]` committed-only CSA2 KV."""
        device = anchors.device
        num_w, m_len = positions.shape
        win = self.cfg.window_size
        full_win_kv = cache.window_kv[layer_id]  # [B, S, D]
        seq_len = full_win_kv.shape[1]
        p_win = min(win, seq_len)

        # Sliding window keys `[anchor - p_win .. anchor - 1]`, gated per query row by global window distance.
        offsets = torch.arange(-p_win, 0, device=device)  # [p_win]
        win_pos = anchors[:, None] + offsets[None, :]  # [W, p_win]
        win_valid = (win_pos >= 0) & (win_pos < seq_len)
        safe_pos = win_pos.clamp(0, seq_len - 1)
        pref_kv = full_win_kv[sequence[:, None], safe_pos]  # [W, p_win, D]
        in_window = win_pos[:, None, :] >= (positions[:, :, None] - win + 1)
        pref_mask = win_valid[:, None, :] & in_window  # [W, M, p_win]

        comp_kv = None
        comp_mask = None
        if layer_id in cache.layer_kv_source:
            kv_src = cache.layer_kv_source[layer_id]
            idx_src = cache.layer_index_source[layer_id]
            src_comp = cache.compress_kv[kv_src]
            ratio = self.cfg.compress_ratios[layer_id]
            committed_comp = anchors // max(ratio, 1)  # complete prefix groups only (handles odd anchors)
            if src_comp.size(1) > 0 and idx_src in cache.prefix_topk:
                anchor_prev = (anchors - 1).clamp_min(0)
                sel_idx = cache.prefix_topk[idx_src][sequence, anchor_prev].long()  # [W, K]
                if sel_idx.size(-1) > 0:
                    c_valid = (sel_idx >= 0) & (sel_idx < committed_comp[:, None]) & (sel_idx < src_comp.size(1))
                    safe_c = sel_idx.clamp(0, src_comp.size(1) - 1)
                    comp_kv = src_comp[sequence[:, None], safe_c]  # [W, K, D]
                    comp_mask = c_valid[:, None, :].expand(num_w, m_len, sel_idx.size(-1))
        return pref_kv, pref_mask, comp_kv, comp_mask

    def forward_onepass_pvd(
        self,
        cache: PrefixCache,
        anchors: torch.Tensor,
        sequence: torch.Tensor,
        verify_ids: torch.Tensor,
        draft_embeds: torch.Tensor,
        *,
        valid_v: torch.Tensor | None = None,
        valid_d: torch.Tensor | None = None,
        tree_ancestry: torch.Tensor | None = None,
        draft_routing_mode: DraftRoutingMode = "verifier_pool",
        draft_topk: int | None = None,
        draft_min_retained_mass: float = 0.0,
        supervise_anchor: bool = True,
        lora_on_anchor: bool = False,
        use_checkpointing: bool = True,
        checkpoint_every: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run packed One-Pass `[V | P' | D]` forward over all 40 layers with configurable checkpointing.

        Args:
            verify_ids: `[W, V]` verifier token IDs (`verify_ids[:, 0]` is the pending anchor token).
            draft_embeds: `[W, V - 1, dim]` noisy / soft-carry embeddings for `D` rows.
            checkpoint_every: optional layer stride for activation checkpointing (`0` = disabled,
                `1` = every layer, `N` = checkpoint layer `i` when `i % N == 0`). When `None`,
                resolves to `1` if `use_checkpointing=True` else `0`.

        Returns:
            `(verify_hidden [W, V, dim], anchor_hidden [W, dim], draft_hidden [W, V - 1, dim])`
            post-final-norm hidden states. Gradients flow strictly through `D` (and `P'` when
            `supervise_anchor=True`); verifier rows `V` receive zero LoRA and zero gradient.
        """
        num_w, v_len = verify_ids.shape
        d_len = draft_embeds.shape[1]
        assert d_len == v_len - 1, f"Expected draft_embeds len V-1={v_len - 1}, got {d_len}"
        m_len = 2 * v_len
        device = verify_ids.device

        ckpt_stride = (1 if use_checkpointing else 0) if checkpoint_every is None else int(checkpoint_every)
        if ckpt_stride < 0:
            raise ValueError(f"checkpoint_every must be >= 0, got {ckpt_stride}")

        with torch.no_grad():
            v_emb = self.embed(verify_ids)  # [W, V, dim]
            p_prime_emb = v_emb[:, :1, :].clone()   # storage-independent duplicated pending anchor P'
        packed_emb = torch.cat((v_emb, p_prime_emb, draft_embeds.to(v_emb.dtype)), dim=1)  # [W, 2V, dim]
        h = packed_emb.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        # mHC guard: V lane and [P'|D] lane start independently from identity pre_mix.
        pre_mix = make_identity_pre_mix(num_w, m_len, self.hc_mult, device)

        # Positions: V sits at [anchor .. anchor + V - 1]; P' at anchor; D at [anchor + 1 .. anchor + V - 1].
        rel_v = torch.arange(v_len, device=device)
        positions = torch.cat(
            (
                anchors[:, None] + rel_v[None, :],
                anchors[:, None],
                anchors[:, None] + rel_v[1:][None, :],
            ),
            dim=1,
        )  # [W, 2V]

        # Row masks:
        # - Draft routing (`verifier_pool`/`shared_topk`/`pvd_truncated`) applies STRICTLY to D rows
        #   (`V+1 .. 2V-1`); both V and P' retain exact unconstrained top-6 routing.
        # - LoRA ON strictly for D rows (`V+1 .. 2V-1`), and optionally on P' when `lora_on_anchor=True`.
        # - Gradients ON for D rows (and P' row V if `supervise_anchor=True`); strictly OFF for V rows `0..V-1`.
        draft_only_mask = torch.zeros(num_w, m_len, dtype=torch.bool, device=device)
        draft_only_mask[:, v_len + 1 :] = True
        lora_row_slice = slice(v_len, None) if lora_on_anchor else slice(v_len + 1, None)
        grad_row_slice = slice(v_len, None) if supervise_anchor else slice(v_len + 1, None)
        grad_row_mask = draft_only_mask.clone()
        if supervise_anchor:
            grad_row_mask[:, v_len] = True

        # Engram guard: live on V and P' (text verifier rows), strictly disabled (False) on D rows!
        engram_mask = ~draft_only_mask
        engram_hashes = None
        if self.engram_hash is not None:
            packed_ids = torch.cat(
                (verify_ids, verify_ids[:, :1], verify_ids.new_full((num_w, d_len), self.cfg.pad_token_id)),
                dim=1,
            )
            engram_hashes = self.engram_hash(packed_ids, token_mask=engram_mask)

        block_attn_mask = build_onepass_pvd_mask(
            v_len, tree_ancestry=tree_ancestry, valid_v=valid_v, valid_d=valid_d, device=device
        )
        valid_draft_full = None
        if valid_d is not None:
            valid_draft_full = torch.zeros(num_w, m_len, dtype=torch.bool, device=device)
            valid_draft_full[:, v_len + 1 :] = valid_d

        # Ensure input leaf triggers checkpointing cleanly when any LoRA parameter requires grad.
        if ckpt_stride > 0 and torch.is_grad_enabled() and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        set_module_lora_enabled(self, True)
        for i, layer in enumerate(self.layers):
            pref_kv, pref_mask, comp_kv, comp_mask = self._gather_prefix_window_kv(
                cache, i, anchors, sequence, positions
            )

            def _run_layer(h_in, pm_in, _layer=layer, _pkv=pref_kv, _pmask=pref_mask, _ckv=comp_kv, _cmask=comp_mask):
                return _layer.forward_window_block(
                    h_in,
                    pm_in,
                    positions,
                    _pkv,
                    _pmask,
                    block_attn_mask,
                    prefix_comp_kv=_ckv,
                    prefix_comp_valid_mask=_cmask,
                    engram_hashes=engram_hashes,
                    engram_mask=engram_mask,
                    lora_row_mask=lora_row_slice,
                    grad_row_mask=grad_row_mask,
                    grad_row_slice=grad_row_slice,
                    draft_row_mask=draft_only_mask,
                    draft_routing_mode=draft_routing_mode,
                    draft_topk=draft_topk,
                    draft_min_retained_mass=draft_min_retained_mass,
                    valid_draft_mask=valid_draft_full,
                )

            if ckpt_stride > 0 and (i % ckpt_stride == 0) and torch.is_grad_enabled():
                h, pre_mix = grad_checkpoint(_run_layer, h, pre_mix, use_reentrant=False)
            else:
                h, pre_mix = _run_layer(h, pre_mix)

        h_final = self.norm(self.layers[-1].hc_pre(h, pre_mix))
        return h_final[:, :v_len], h_final[:, v_len], h_final[:, v_len + 1 :]

    @torch.no_grad()
    def gather_mtp_global_kv(
        self,
        cache: PrefixCache,
        anchors: torch.Tensor,
        sequence: torch.Tensor,
        *,
        max_lag: int = 0,
        parity_nvfp4: bool = False,
        generator: torch.Generator | None = None,
        index_policy: str = "L36_step0",
        return_positions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather frozen target layer-20 global KV slots selected by target layer-36 indices.

        Supports `index_policy in ("L36_step0", "L36_widen3", "L36_widen8")`. For `L36_widen3`
        and `L36_widen8`, expands score-sorted Layer-36 peaks `[p .. p+w-1]` in descending peak-score
        priority order, deduplicates, caps at `min(512, cfg.index_topk)` slots, and sorts ascending by
        position (with `-1` padding) strictly clamped `< committed_comp`.

        Returns read-only `(global_kv [W, K, head_dim], global_kv_valid [W, K])` (or
        `(global_kv, global_kv_valid, sel_positions_int32)` when `return_positions=True`).
        """
        pol_name, widen_w = parse_global_kv_index_policy(index_policy)
        device = anchors.device
        num_w = anchors.shape[0]
        if not self.cfg.kv_source_layers or not self.cfg.index_source_layers:
            empty_kv = cache.hidden.new_empty(num_w, 0, self.cfg.head_dim)
            empty_v = torch.zeros(num_w, 0, dtype=torch.bool, device=device)
            if return_positions:
                return empty_kv, empty_v, torch.empty(num_w, 0, dtype=torch.int32, device=device)
            return empty_kv, empty_v
        kv_src = int(self.cfg.kv_source_layers[-1])
        idx_src = int(self.cfg.index_source_layers[-1])
        src_comp = cache.compress_kv.get(kv_src)
        prefix_topk = cache.prefix_topk.get(idx_src)
        if src_comp is None or prefix_topk is None or src_comp.size(1) == 0 or prefix_topk.size(-1) == 0:
            empty_kv = cache.hidden.new_empty(num_w, 0, self.cfg.head_dim)
            empty_v = torch.zeros(num_w, 0, dtype=torch.bool, device=device)
            if return_positions:
                return empty_kv, empty_v, torch.empty(num_w, 0, dtype=torch.int32, device=device)
            return empty_kv, empty_v

        ratio = max(int(self.cfg.compress_ratios[kv_src]), 1)
        if int(max_lag) > 0:
            rand_lag = torch.randint(0, int(max_lag) + 1, (num_w,), device=device, generator=generator)
            committed_comp = (anchors - rand_lag).clamp_min(0) // ratio
        else:
            committed_comp = anchors // ratio
        committed_bound = committed_comp.clamp_max(src_comp.size(1))
        anchor_prev = (anchors - 1).clamp_min(0)

        if pol_name == "L36_step0":
            sel_idx = prefix_topk[sequence, anchor_prev].long()
        else:
            ss_topk = cache.prefix_topk_score_sorted.get(idx_src)
            if ss_topk is None:
                raise RuntimeError(
                    f"index_policy={pol_name!r} requires score-sorted top-k indices in "
                    f"cache.prefix_topk_score_sorted[{idx_src}] (run clean_prefix_pass with capture_score_sorted_topk=True)"
                )
            cap = min(512, int(self.cfg.index_topk))
            peaks = ss_topk[sequence, anchor_prev]
            sel_idx = widen_score_sorted_indices(peaks, committed_bound, width=widen_w, cap=cap).long()

        valid = (sel_idx >= 0) & (sel_idx < committed_bound[:, None]) & (sel_idx < src_comp.size(1))
        safe_idx = sel_idx.clamp(0, src_comp.size(1) - 1)
        global_kv = src_comp[sequence[:, None], safe_idx]
        if parity_nvfp4:
            global_kv = fake_quantize_global_kv_nvfp4(global_kv)
        if return_positions:
            sel_pos_out = torch.where(valid, sel_idx.to(torch.int32), torch.full_like(sel_idx, -1, dtype=torch.int32))
            return global_kv, valid, sel_pos_out
        return global_kv, valid

    @torch.no_grad()
    def build_nvfp4_draft_head_weight(self, *, tp_shards: int | None = None) -> torch.Tensor:
        """Precompute frozen NVFP4-quantized-dequantized draft LM head weight (leaving `self.head` exact)."""
        n_shards = self.parity_draft_head_tp_shards if tp_shards is None else int(tp_shards)
        # When model.head is itself TP-sharded, each rank holds one shard of `head.weight`.
        local_shards = 1 if self.head.tp_size > 1 else n_shards
        w_q = quantize_dequantize_nvfp4_draft_head_weight(
            self.head.weight,
            tp_shards=local_shards,
            out_dtype=torch.bfloat16,
        )
        self._nvfp4_draft_head_weight = w_q
        return w_q

    def compute_draft_logits(
        self,
        normed_h: torch.Tensor,
        *,
        use_nvfp4_head: bool | None = None,
        w4a4_act_prob: float | None = None,
        act_global_scale: float | None = None,
    ) -> torch.Tensor:
        """Compute student `q_draft` logits with optional Flare NVFP4 W4A16 / W4A4 draft-head parity.

        Never alters `self.head.weight`, keeping `teacher_logits = self.head(teacher_hidden)` exact.
        """
        use_nvfp4 = self.parity_nvfp4_draft_head if use_nvfp4_head is None else bool(use_nvfp4_head)
        if not use_nvfp4:
            return self.head(normed_h)
        if self._nvfp4_draft_head_weight is None:
            self.build_nvfp4_draft_head_weight()
        assert self._nvfp4_draft_head_weight is not None
        x_in = normed_h
        p_w4a4 = self.parity_draft_head_w4a4_prob if w4a4_act_prob is None else float(w4a4_act_prob)
        a_scale = self.parity_draft_head_act_scale if act_global_scale is None else float(act_global_scale)
        if p_w4a4 >= 1.0:
            apply_w4a4 = True
        elif p_w4a4 > 0.0 and self.training:
            # Draw on CPU to avoid CUDA->CPU `.item()` sync; broadcast across TP when tp_size > 1.
            if self.head.tp_group is not None and dist.is_initialized() and dist.get_world_size(self.head.tp_group) > 1:
                flag = torch.tensor(
                    [1 if random.random() < p_w4a4 else 0], dtype=torch.int32, device=x_in.device
                )
                dist.broadcast(flag, src=dist.get_process_group_ranks(self.head.tp_group)[0], group=self.head.tp_group)
                apply_w4a4 = bool(flag.item())
            else:
                apply_w4a4 = random.random() < p_w4a4
        else:
            apply_w4a4 = False
        if apply_w4a4:
            x_in = fake_quantize_nvfp4_act_ste(x_in, act_global_scale=a_scale)
        w_draft = self._nvfp4_draft_head_weight
        if w_draft.device != x_in.device:
            w_draft = w_draft.to(device=x_in.device)
        # Keep GEMM in cached BF16 weight dtype to avoid pinning a transient +2.46 GiB FP32 head copy.
        x_proj = tp_copy_to_region(x_in.to(w_draft.dtype), self.head.tp_group)
        logits_local = F.linear(x_proj, w_draft).float()
        return tp_gather_from_region(logits_local, self.head.tp_group, dim=-1)

    def forward_dspark_mtp(
        self,
        main_hidden_win: torch.Tensor,
        main_positions: torch.Tensor,
        main_valid: torch.Tensor,
        block_embeds: torch.Tensor,
        block_positions: torch.Tensor,
        block_valid: torch.Tensor,
        *,
        global_kv: torch.Tensor | None = None,
        global_kv_valid: torch.Tensor | None = None,
        global_kv_positions: torch.Tensor | None = None,
        tap_dropout_p: float | None = None,
        tap_dropout_mask: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        tap_max_lag: int | None = None,
        use_checkpointing: bool = False,
        return_router_kl: bool = False,
        return_tap_logprobs: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]
    ):
        """Run 3-layer DSpark MTP (`mtp.0..2`) over `W` draft windows.

        Supports all three `GlobalKVTap` placements (`post_mtp2`, `pre_mtp2_ffn`, `pre_mtp1_ffn`).
        Returns `(pre_norm_hidden, normed_hidden)` (or appends `router_kl` when `return_router_kl=True`,
        and/or `extras = {"tap_log_probs": ...}` when `return_tap_logprobs=True`):
        - `pre_norm_hidden` feeds `mtp[-1].confidence_head` (matching `model.py:1147-1158`).
        - `normed_hidden` (`mtp[-1].norm(pre_norm_hidden)`) feeds `self.head` (or `compute_draft_logits`)
          for parallel backbone logits.
        """
        assert len(self.mtp) > 0, "Model built without MTP layers"
        num_w, block_len, _ = block_embeds.shape
        device = block_embeds.device

        main_x_win = self.mtp[0].project_main_hidden(main_hidden_win)
        h = block_embeds.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = make_identity_pre_mix(num_w, block_len, self.hc_mult, device)

        if use_checkpointing and torch.is_grad_enabled() and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        tap, tap_stage_idx, tap_placement = self.get_global_kv_tap()
        tap_active = tap is not None and global_kv is not None and global_kv_valid is not None
        tap_is_pre_ffn = tap_active and tap_placement in ("pre_mtp2_ffn", "pre_mtp1_ffn")
        tap_log_probs_out: torch.Tensor | None = None

        def _invoke_tap(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            assert tap is not None and global_kv is not None and global_kv_valid is not None
            res = tap(
                x_in,
                block_positions,
                global_kv,
                global_kv_valid,
                block_valid=block_valid,
                tap_dropout_p=tap_dropout_p,
                tap_dropout_mask=tap_dropout_mask,
                prefix_lens=prefix_lens,
                global_kv_positions=global_kv_positions,
                max_lag=tap_max_lag,
                return_log_probs=return_tap_logprobs,
            )
            if return_tap_logprobs:
                delta_t, lp_t = res  # type: ignore[misc]
                return delta_t, lp_t
            return res, None  # type: ignore[return-value]

        router_kl_terms: list[torch.Tensor] = []
        for stage_idx, layer in enumerate(self.mtp):
            use_pre_ffn_here = tap_is_pre_ffn and (stage_idx == tap_stage_idx)
            if return_router_kl and use_pre_ffn_here and return_tap_logprobs:
                def _run_kl_lp(h_in, pm_in, mx_in, _layer=layer):
                    lp_box: list[torch.Tensor] = []

                    def _tap_fn(c_mid: torch.Tensor) -> torch.Tensor:
                        d_t, lp_t = _invoke_tap(c_mid)
                        assert lp_t is not None
                        lp_box.append(lp_t)
                        return d_t

                    h_o, pm_o = _layer.forward_dspark_windows(
                        h_in,
                        pm_in,
                        block_positions,
                        mx_in,
                        main_positions,
                        main_valid,
                        block_valid,
                        pre_ffn_tap_fn=_tap_fn,
                    )
                    rkl = _layer.ffn.gate._last_router_kl
                    if rkl is None:
                        rkl = h_o.new_zeros((), dtype=torch.float32)
                    return h_o, pm_o, rkl, lp_box[0]

                if use_checkpointing and torch.is_grad_enabled():
                    h, pre_mix, rkl_l, tap_log_probs_out = grad_checkpoint(
                        _run_kl_lp, h, pre_mix, main_x_win, use_reentrant=False
                    )
                else:
                    h, pre_mix, rkl_l, tap_log_probs_out = _run_kl_lp(h, pre_mix, main_x_win)
                router_kl_terms.append(rkl_l)
            elif return_router_kl:
                def _run_with_kl(h_in, pm_in, mx_in, _layer=layer, _use_tap=use_pre_ffn_here):
                    tap_fn = (lambda c_mid: _invoke_tap(c_mid)[0]) if _use_tap else None
                    h_o, pm_o = _layer.forward_dspark_windows(
                        h_in,
                        pm_in,
                        block_positions,
                        mx_in,
                        main_positions,
                        main_valid,
                        block_valid,
                        pre_ffn_tap_fn=tap_fn,
                    )
                    rkl = _layer.ffn.gate._last_router_kl
                    if rkl is None:
                        rkl = h_o.new_zeros((), dtype=torch.float32)
                    return h_o, pm_o, rkl

                if use_checkpointing and torch.is_grad_enabled():
                    h, pre_mix, rkl_l = grad_checkpoint(_run_with_kl, h, pre_mix, main_x_win, use_reentrant=False)
                else:
                    h, pre_mix, rkl_l = _run_with_kl(h, pre_mix, main_x_win)
                router_kl_terms.append(rkl_l)
            elif use_pre_ffn_here and return_tap_logprobs:
                def _run_lp(h_in, pm_in, mx_in, _layer=layer):
                    lp_box: list[torch.Tensor] = []

                    def _tap_fn(c_mid: torch.Tensor) -> torch.Tensor:
                        d_t, lp_t = _invoke_tap(c_mid)
                        assert lp_t is not None
                        lp_box.append(lp_t)
                        return d_t

                    h_o, pm_o = _layer.forward_dspark_windows(
                        h_in,
                        pm_in,
                        block_positions,
                        mx_in,
                        main_positions,
                        main_valid,
                        block_valid,
                        pre_ffn_tap_fn=_tap_fn,
                    )
                    return h_o, pm_o, lp_box[0]

                if use_checkpointing and torch.is_grad_enabled():
                    h, pre_mix, tap_log_probs_out = grad_checkpoint(
                        _run_lp, h, pre_mix, main_x_win, use_reentrant=False
                    )
                else:
                    h, pre_mix, tap_log_probs_out = _run_lp(h, pre_mix, main_x_win)
            else:
                def _run(h_in, pm_in, mx_in, _layer=layer, _use_tap=use_pre_ffn_here):
                    tap_fn = (lambda c_mid: _invoke_tap(c_mid)[0]) if _use_tap else None
                    return _layer.forward_dspark_windows(
                        h_in,
                        pm_in,
                        block_positions,
                        mx_in,
                        main_positions,
                        main_valid,
                        block_valid,
                        pre_ffn_tap_fn=tap_fn,
                    )

                if use_checkpointing and torch.is_grad_enabled():
                    h, pre_mix = grad_checkpoint(_run, h, pre_mix, main_x_win, use_reentrant=False)
                else:
                    h, pre_mix = _run(h, pre_mix, main_x_win)

        pre_norm = self.mtp[-1].hc_pre(h, pre_mix)
        if tap_active and tap_placement == "post_mtp2":
            delta_post, lp_post = _invoke_tap(pre_norm)
            pre_norm = pre_norm + delta_post
            if return_tap_logprobs:
                tap_log_probs_out = lp_post
        normed = self.mtp[-1].norm(pre_norm)
        if return_router_kl and return_tap_logprobs:
            router_kl = (
                torch.stack(router_kl_terms).mean()
                if router_kl_terms
                else pre_norm.new_zeros((), dtype=torch.float32)
            )
            return pre_norm, normed, router_kl, {"tap_log_probs": tap_log_probs_out}
        if return_router_kl:
            router_kl = (
                torch.stack(router_kl_terms).mean()
                if router_kl_terms
                else pre_norm.new_zeros((), dtype=torch.float32)
            )
            return pre_norm, normed, router_kl
        if return_tap_logprobs:
            return pre_norm, normed, {"tap_log_probs": tap_log_probs_out}
        return pre_norm, normed


# ---------------------------------------------------------------------------
# Full-Parameter MTP Finetuning, Router-KL, Layer-39 SVD Warm-Start & Parity
# ---------------------------------------------------------------------------


@torch.no_grad()
def snapshot_mtp_base_routers(model: DSV41Model, *, track_kl: bool = True) -> int:
    """Snapshot frozen initial `mtp.{0..2}.ffn.gate.{weight,bias}` for MoE router-KL regularization."""
    count = 0
    for blk in model.mtp:
        blk.ffn.gate.snapshot_base_router(track_kl=track_kl)
        count += 1
    return count


def compute_mtp_router_kl_loss(model: DSV41Model) -> torch.Tensor:
    """Return mean differentiable router KL `D_KL(p_base || p_curr)` captured during latest MTP forward."""
    terms = [blk.ffn.gate._last_router_kl for blk in model.mtp if blk.ffn.gate._last_router_kl is not None]
    if not terms:
        dev = model.mesh.device
        return torch.zeros((), dtype=torch.float32, device=dev)
    return torch.stack(terms).mean()


def enable_full_mtp_finetune(
    model: DSV41Model,
    *,
    fp8_qat: bool = True,
    qat_granularity: Literal["1x32", "32x32"] = "1x32",
    include_markov: bool = True,
    include_confidence: bool = True,
    snapshot_base_routers: bool = True,
) -> dict[str, Any]:
    """Enable full-parameter non-expert MTP + `GlobalKVTap` fine-tuning (`~642.64M` active params).

    - Converts all 25 dense MTP linears (`mtp.0.main_proj`, `mtp.{0..2}.attn.{wq_a,wq_b,wkv,wo_a,wo_b}`,
      `mtp.{0..2}.ffn.shared_experts.{w1,w2,w3}`) into `FullParamMXFP8Linear` with FP32 masters
      initialized from exact dequantized base weights.
    - Unfreezes all 14 MTP RMSNorms (promoted to FP32), all 18 `hc_{attn,ffn}_{fn,base,scale}`,
      all 6 `ffn.gate.{weight,bias}` (keeping `ffn.gate.bias_vl` strictly frozen!), 3 `attn_sink`,
      `confidence_head.proj`, `markov_head.{embed,head}`, and `GlobalKVTap` (if present).
    - Keeps `embed`, `head`, backbone `layers.0..39`, and MTP MXFP4 routed `experts` strictly frozen.
    """
    if qat_granularity not in ("1x32", "32x32"):
        raise ValueError(f"Unsupported qat_granularity={qat_granularity!r}; expected '1x32' or '32x32'")
    if len(model.mtp) == 0:
        raise ValueError("Model has no MTP layers to unfreeze")

    # Freeze everything first so backbone, embed, head, and routed experts are guaranteed frozen.
    for p in model.parameters():
        p.requires_grad_(False)

    converted = 0

    def _convert_linear(parent: nn.Module, attr: str, full_name: str) -> None:
        nonlocal converted
        cur = getattr(parent, attr)
        if cur is None:
            return
        if isinstance(cur, FullParamMXFP8Linear):
            cur.fp8_qat = bool(fp8_qat)
            cur.qat_granularity = qat_granularity
            cur.weight.requires_grad_(True)
            converted += 1
            return
        if isinstance(cur, (FrozenQuantLinear, RowSelectiveLoRALinear)):
            wrapped = FullParamMXFP8Linear(
                cur,
                fp8_qat=fp8_qat,
                qat_granularity=qat_granularity,
                module_name=full_name,
            )
            setattr(parent, attr, wrapped)
            converted += 1
            return
        raise TypeError(f"Unexpected linear type at {full_name}: {type(cur).__name__}")

    def _unfreeze_norm_fp32(norm: RMSNorm | None) -> None:
        if norm is None:
            return
        if norm.weight.dtype != torch.float32:
            norm.weight = nn.Parameter(
                norm.weight.detach().to(dtype=torch.float32).contiguous(),
                requires_grad=True,
            )
        else:
            norm.weight.requires_grad_(True)

    for stage_idx, blk in enumerate(model.mtp):
        prefix = f"mtp.{stage_idx}"
        if blk.main_proj is not None:
            _convert_linear(blk, "main_proj", f"{prefix}.main_proj")
        _unfreeze_norm_fp32(blk.main_norm)

        for attn_attr in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            _convert_linear(blk.attn, attn_attr, f"{prefix}.attn.{attn_attr}")
        _unfreeze_norm_fp32(blk.attn.q_norm)
        _unfreeze_norm_fp32(blk.attn.kv_norm)
        blk.attn.attn_sink.requires_grad_(True)

        for exp_attr in ("w1", "w2", "w3"):
            _convert_linear(blk.ffn.shared_experts, exp_attr, f"{prefix}.ffn.shared_experts.{exp_attr}")

        _unfreeze_norm_fp32(blk.attn_norm)
        _unfreeze_norm_fp32(blk.ffn_norm)
        _unfreeze_norm_fp32(blk.norm)

        for hc_p in (
            blk.hc_attn_fn,
            blk.hc_attn_base,
            blk.hc_attn_scale,
            blk.hc_ffn_fn,
            blk.hc_ffn_base,
            blk.hc_ffn_scale,
        ):
            hc_p.requires_grad_(True)

        # Unfreeze router weight only; keep discrete-topk `bias` and vision-language `bias_vl` strictly frozen.
        blk.ffn.gate.weight.requires_grad_(True)
        blk.ffn.gate.bias.requires_grad_(False)
        blk.ffn.gate.bias_vl.requires_grad_(False)

        if blk.markov_head is not None:
            blk.markov_head.embed.weight.requires_grad_(bool(include_markov))
            blk.markov_head.head.weight.requires_grad_(bool(include_markov))
        if blk.confidence_head is not None:
            blk.confidence_head.proj.weight.requires_grad_(bool(include_confidence))
        if blk.global_kv_tap is not None:
            for p in blk.global_kv_tap.parameters():
                p.requires_grad_(True)

    if snapshot_base_routers:
        snapshot_mtp_base_routers(model, track_kl=True)

    all_p, rep_p = model.trainable_parameters()
    trainable_count = sum(p.numel() for p in all_p)
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "converted_linears": converted,
        "trainable_params": trainable_count,
        "replicated_trainable_params": sum(p.numel() for p in rep_p),
        "frozen_params": frozen_count,
        "fp8_qat": bool(fp8_qat),
        "qat_granularity": qat_granularity,
    }


def enable_tap_only_finetune(model: DSV41Model) -> dict[str, Any]:
    """Freeze 100% of backbone, embed, head, and MTP blocks; unfreeze ONLY the active `GlobalKVTap`."""
    if len(model.mtp) == 0:
        raise ValueError("Model has no MTP layers")
    tap, stage_idx, placement = model.get_global_kv_tap()
    if tap is None:
        raise ValueError("enable_tap_only_finetune requires GlobalKVTap to be enabled on the model")
    for p in model.parameters():
        p.requires_grad_(False)
    for p in tap.parameters():
        p.requires_grad_(True)
    all_p, rep_p = model.trainable_parameters()
    return {
        "train_mode": "tap_only",
        "tap_stage_idx": stage_idx,
        "tap_placement": placement,
        "trainable_params": sum(p.numel() for p in all_p),
        "replicated_trainable_params": sum(p.numel() for p in rep_p),
        "frozen_params": sum(p.numel() for p in model.parameters() if not p.requires_grad),
    }


def enable_tap_plus_mtp_ffn_finetune(
    model: DSV41Model,
    *,
    stage_indices: tuple[int, ...] = (2,),
    fp8_qat: bool = True,
    qat_granularity: Literal["1x32", "32x32"] = "32x32",
    snapshot_base_routers: bool = True,
) -> dict[str, Any]:
    """Unfreeze ONLY `GlobalKVTap` plus selected MTP FFN shared experts, FFN norms/mHC mixes, and router weights.

    Keeps `mtp.{0..2}.attn.*`, `mtp.0.main_proj`, `markov_head`, `confidence_head`, `embed`, `head`,
    routed MXFP4 experts, `ffn.gate.bias`, and `ffn.gate.bias_vl` strictly frozen (zero double-quantization
    of LoRA-merged attention projections).
    """
    if qat_granularity not in ("1x32", "32x32"):
        raise ValueError(f"Unsupported qat_granularity={qat_granularity!r}; expected '1x32' or '32x32'")
    if len(model.mtp) == 0:
        raise ValueError("Model has no MTP layers")
    tap, tap_stage_idx, tap_placement = model.get_global_kv_tap()

    for p in model.parameters():
        p.requires_grad_(False)

    converted = 0

    def _convert_linear(parent: nn.Module, attr: str, full_name: str) -> None:
        nonlocal converted
        cur = getattr(parent, attr)
        if cur is None:
            return
        if isinstance(cur, FullParamMXFP8Linear):
            cur.fp8_qat = bool(fp8_qat)
            cur.qat_granularity = qat_granularity
            cur.weight.requires_grad_(True)
            converted += 1
            return
        if isinstance(cur, (FrozenQuantLinear, RowSelectiveLoRALinear)):
            wrapped = FullParamMXFP8Linear(
                cur,
                fp8_qat=fp8_qat,
                qat_granularity=qat_granularity,
                module_name=full_name,
            )
            setattr(parent, attr, wrapped)
            converted += 1
            return
        raise TypeError(f"Unexpected linear type at {full_name}: {type(cur).__name__}")

    def _unfreeze_norm_fp32(norm: RMSNorm | None) -> None:
        if norm is None:
            return
        if norm.weight.dtype != torch.float32:
            norm.weight = nn.Parameter(
                norm.weight.detach().to(dtype=torch.float32).contiguous(),
                requires_grad=True,
            )
        else:
            norm.weight.requires_grad_(True)

    valid_stages = sorted({s if s >= 0 else (len(model.mtp) + s) for s in stage_indices})
    for stage_idx in valid_stages:
        if not (0 <= stage_idx < len(model.mtp)):
            raise IndexError(f"Invalid MTP stage_idx={stage_idx} for model with {len(model.mtp)} MTP layers")
        blk = model.mtp[stage_idx]
        prefix = f"mtp.{stage_idx}"
        for exp_attr in ("w1", "w2", "w3"):
            _convert_linear(blk.ffn.shared_experts, exp_attr, f"{prefix}.ffn.shared_experts.{exp_attr}")
        _unfreeze_norm_fp32(blk.ffn_norm)
        _unfreeze_norm_fp32(blk.norm)
        for hc_p in (blk.hc_ffn_fn, blk.hc_ffn_base, blk.hc_ffn_scale):
            hc_p.requires_grad_(True)
        blk.ffn.gate.weight.requires_grad_(True)
        blk.ffn.gate.bias.requires_grad_(False)
        blk.ffn.gate.bias_vl.requires_grad_(False)

    if tap is not None:
        for p in tap.parameters():
            p.requires_grad_(True)

    if snapshot_base_routers:
        for stage_idx in valid_stages:
            model.mtp[stage_idx].ffn.gate.snapshot_base_router(track_kl=True)

    all_p, rep_p = model.trainable_parameters()
    return {
        "converted_linears": converted,
        "unfrozen_ffn_stages": valid_stages,
        "tap_stage_idx": tap_stage_idx,
        "tap_placement": tap_placement,
        "trainable_params": sum(p.numel() for p in all_p),
        "replicated_trainable_params": sum(p.numel() for p in rep_p),
        "frozen_params": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "fp8_qat": bool(fp8_qat),
        "qat_granularity": qat_granularity,
    }


@torch.no_grad()
def init_global_kv_tap_from_layer39(
    model: DSV41Model,
    *,
    head_indices: list[int] | tuple[int, ...] | torch.Tensor | None = None,
    o_up_init_std: float | None = None,
    attn_sink_init: float | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Warm-start `GlobalKVTap` projections via rank-`q_rank` truncated SVD of `layers[-1].attn` (Layer 39).

    Aligns `in_norm`, `q_down`, `q_norm`, `q_up`, `o_down` (and small-norm `o_up` when
    `use_tanh_gate=True`) directly to `layers.39.attn.{wq_a, wq_b, wo_a, wo_b}` operating on the
    identical Layer-20 global KV + YaRN `160000.0` RoPE geometry. Skips overwriting if `GlobalKVTap`
    already appears trained/resumed unless `force=True`.
    """
    if len(model.mtp) == 0:
        raise ValueError("Model has no MTP layers")
    tap, _, _ = model.get_global_kv_tap()
    if tap is None:
        raise ValueError("Model does not have GlobalKVTap enabled on any MTP layer")
    if len(model.layers) == 0:
        raise ValueError("init_global_kv_tap_from_layer39 requires backbone layers to be built")

    if not force:
        already_trained = (
            (tap.use_tanh_gate and tap.tap_gate_alpha is not None and float(tap.tap_gate_alpha.abs().max().item()) > 0.0)
            or ((not tap.use_tanh_gate) and float(tap.o_up.weight.abs().max().item()) > 0.0)
        )
        if already_trained:
            return {"skipped": True, "reason": "global_kv_tap_already_initialized"}

    src_layer = model.layers[-1]
    src_attn = src_layer.attn
    dev = tap.q_down.weight.device

    wq_a = src_attn.wq_a.effective_weight(torch.float32)  # [q_lora_rank, dim]
    wq_b = src_attn.wq_b.effective_weight(torch.float32)  # [n_local_heads * head_dim, q_lora_rank]
    wo_a = src_attn.wo_a.effective_weight(torch.float32)  # [n_local_groups * o_lora_rank, hpg * head_dim]
    wo_b = src_attn.wo_b.effective_weight(torch.float32)  # [dim, n_local_groups * o_lora_rank]
    tp_group = src_attn.tp_group
    if tp_group is not None and dist.is_initialized() and dist.get_world_size(tp_group) > 1:
        wq_b = tp_gather_from_region(wq_b.contiguous(), tp_group, dim=0)
        wo_a = tp_gather_from_region(wo_a.contiguous(), tp_group, dim=0)
        wo_b = tp_gather_from_region(wo_b.contiguous(), tp_group, dim=1)

    n_heads = int(src_attn.n_heads)
    head_dim = int(src_attn.head_dim)
    n_groups = int(src_attn.n_groups)
    o_lora_rank = int(src_attn.o_lora_rank)
    heads_per_group = n_heads // n_groups

    q_norm_w = src_attn.q_norm.weight.detach().to(device=wq_a.device, dtype=torch.float32)
    wq_a_scaled = q_norm_w.unsqueeze(-1) * wq_a
    wq_b_heads = wq_b.reshape(n_heads, head_dim, -1)

    if head_indices is None:
        head_norms = wq_b_heads.reshape(n_heads, -1).norm(dim=-1)
        k_sel = min(tap.num_heads, n_heads)
        sel = torch.topk(head_norms, k=k_sel, largest=True, sorted=True).indices.tolist()
        if k_sel < tap.num_heads:
            sel = (sel * ((tap.num_heads + k_sel - 1) // k_sel))[: tap.num_heads]
    else:
        sel = [int(i) for i in (head_indices.tolist() if isinstance(head_indices, torch.Tensor) else head_indices)]
        if len(sel) != tap.num_heads:
            raise ValueError(f"Expected {tap.num_heads} head_indices, got {len(sel)}")

    sel_idx_t = torch.tensor(sel, dtype=torch.long, device=wq_b_heads.device)
    wq_b_sel = wq_b_heads.index_select(0, sel_idx_t).reshape(tap.num_heads * head_dim, -1)
    wq_sel = wq_b_sel @ wq_a_scaled
    u_q, s_q, vh_q = torch.linalg.svd(wq_sel.float(), full_matrices=False)
    rq = min(tap.q_rank, s_q.numel())

    # Place unit-RMS right singular vectors in `q_down` and full singular spectrum in `q_up`,
    # then match Layer-39 selected query norm through `tap.q_norm` so step-0 attention sharpness
    # matches Layer 39 against `attn_sink = +2.5` (eliminating `q_norm` 0.43x attenuation).
    q_down_init = torch.zeros_like(tap.q_down.weight, dtype=torch.float32, device=wq_sel.device)
    q_up_init = torch.zeros_like(tap.q_up.weight, dtype=torch.float32, device=wq_sel.device)
    q_down_init[:rq] = vh_q[:rq, :]
    q_up_init[:, :rq] = u_q[:, :rq] * s_q[:rq].unsqueeze(0)
    q_explained = float((s_q[:rq].pow(2).sum() / s_q.pow(2).sum().clamp_min(1e-12)).item())

    probe_gen = torch.Generator(device="cpu").manual_seed(0)
    z_probe = torch.randn((64, tap.dim), generator=probe_gen, dtype=torch.float32).to(wq_sel.device)
    in_norm_w = src_layer.attn_norm.weight.detach().to(device=wq_sel.device, dtype=torch.float32)
    in_norm_unit = in_norm_w / in_norm_w.pow(2).mean().sqrt().clamp_min(1e-6)
    z_rms = torch.rsqrt(z_probe.square().mean(-1, keepdim=True) + tap.norm_eps)
    x_probe = z_probe * z_rms * in_norm_w
    q39_low = F.linear(x_probe, wq_a)
    q39_low = q39_low * torch.rsqrt(q39_low.square().mean(-1, keepdim=True) + src_attn.q_norm.eps) * q_norm_w
    q39_norm = F.linear(q39_low, wq_b_sel).reshape(64, tap.num_heads, head_dim).norm(dim=-1).mean()
    x_probe_tap = z_probe * z_rms * in_norm_unit
    qtap_low = F.linear(x_probe_tap, q_down_init)
    qtap_low = qtap_low * torch.rsqrt(qtap_low.square().mean(-1, keepdim=True) + tap.q_norm.eps)
    qtap_norm = F.linear(qtap_low, q_up_init).reshape(64, tap.num_heads, head_dim).norm(dim=-1).mean()
    if float(qtap_norm.item()) > 1e-12 and float(q39_norm.item()) > 1e-12:
        q_up_init.mul_(q39_norm / qtap_norm)

    # Assemble output projection slices for the exact same selected heads from block-diagonal wo_a & wo_b.
    wo_a_grp = wo_a.reshape(n_groups, o_lora_rank, heads_per_group, head_dim)
    wo_b_grp = wo_b.reshape(tap.dim, n_groups, o_lora_rank)
    wo_slices = []
    for h_i in sel:
        g = h_i // heads_per_group
        lh = h_i % heads_per_group
        wo_slices.append(wo_b_grp[:, g, :] @ wo_a_grp[g, :, lh, :])  # [dim, head_dim]
    wo_sel = torch.cat(wo_slices, dim=1)  # [dim, tap.num_heads * head_dim]
    u_o, s_o, vh_o = torch.linalg.svd(wo_sel.float(), full_matrices=False)
    ro = min(tap.o_rank, s_o.numel())
    sqrt_so = torch.sqrt(s_o[:ro].clamp_min(1e-12))

    o_down_init = torch.zeros_like(tap.o_down.weight, dtype=torch.float32, device=wo_sel.device)
    o_down_init[:ro] = sqrt_so.unsqueeze(1) * vh_o[:ro, :]
    o_explained = float((s_o[:ro].pow(2).sum() / s_o.pow(2).sum().clamp_min(1e-12)).item())

    tap.in_norm.weight.copy_(in_norm_unit.detach().to(device=dev, dtype=tap.in_norm.weight.dtype))
    tap.q_norm.weight.fill_(1.0)
    tap.q_down.weight.copy_(q_down_init.to(device=dev, dtype=tap.q_down.weight.dtype))
    tap.q_up.weight.copy_(q_up_init.to(device=dev, dtype=tap.q_up.weight.dtype))
    tap.o_down.weight.copy_(o_down_init.to(device=dev, dtype=tap.o_down.weight.dtype))

    sink_val = tap.attn_sink_init if attn_sink_init is None else float(attn_sink_init)
    tap.attn_sink.fill_(sink_val)

    if tap.use_tanh_gate and tap.tap_gate_alpha is not None:
        o_up_raw = torch.zeros_like(tap.o_up.weight, dtype=torch.float32, device=wo_sel.device)
        o_up_raw[:, :ro] = u_o[:, :ro] * sqrt_so.unsqueeze(0)
        target_std = tap.o_up_init_std if o_up_init_std is None else float(o_up_init_std)
        cur_std = float(o_up_raw.std().clamp_min(1e-12).item())
        o_up_raw.mul_(target_std / cur_std)
        tap.o_up.weight.copy_(o_up_raw.to(device=dev, dtype=tap.o_up.weight.dtype))
        tap.tap_gate_alpha.zero_()
    else:
        tap.o_up.weight.zero_()

    return {
        "skipped": False,
        "selected_heads": sel,
        "q_svd_explained_var": q_explained,
        "o_svd_explained_var": o_explained,
        "q_down_norm": float(tap.q_down.weight.float().norm().item()),
        "q_up_norm": float(tap.q_up.weight.float().norm().item()),
        "o_down_norm": float(tap.o_down.weight.float().norm().item()),
        "o_up_norm": float(tap.o_up.weight.float().norm().item()),
        "attn_sink_mean": float(tap.attn_sink.float().mean().item()),
    }


def set_serving_parity_quantizers(
    model: DSV41Model,
    *,
    nvfp4_global_kv: bool = False,
    fp8_markov_head: bool = False,
    nvfp4_draft_head: bool = False,
    draft_head_w4a4_prob: float = 0.0,
    draft_head_act_scale: float = 1.0,
    draft_head_tp_shards: int = 4,
    fp8_main_kv: bool = False,
) -> dict[str, Any]:
    """Configure Flare v0.7.5 serving-alignment fake quantizers across `model.mtp` and draft head."""
    for blk in model.mtp:
        if isinstance(blk.attn, DSV41DSparkAttention):
            blk.attn.parity_fp8_main_kv = bool(fp8_main_kv)
        if blk.markov_head is not None:
            blk.markov_head.fp8_head_qat = bool(fp8_markov_head)
        if blk.global_kv_tap is not None:
            blk.global_kv_tap.parity_nvfp4_global_kv = bool(nvfp4_global_kv)

    model.parity_nvfp4_draft_head = bool(nvfp4_draft_head)
    model.parity_draft_head_w4a4_prob = float(draft_head_w4a4_prob)
    model.parity_draft_head_act_scale = float(draft_head_act_scale)
    model.parity_draft_head_tp_shards = int(draft_head_tp_shards)
    if model.parity_nvfp4_draft_head:
        model.build_nvfp4_draft_head_weight(tp_shards=draft_head_tp_shards)
    else:
        model._nvfp4_draft_head_weight = None

    return {
        "nvfp4_global_kv": bool(nvfp4_global_kv),
        "fp8_markov_head": bool(fp8_markov_head),
        "nvfp4_draft_head": bool(nvfp4_draft_head),
        "draft_head_w4a4_prob": float(draft_head_w4a4_prob),
        "draft_head_act_scale": float(draft_head_act_scale),
        "fp8_main_kv": bool(fp8_main_kv),
    }


# ---------------------------------------------------------------------------
# Zero-Copy Streaming Raw HF Safetensors Loader (TP4-sharded + CPU Engram)
# ---------------------------------------------------------------------------

_SHARD_DIM_MAP = {
    "embed": 0,
    "wq_b": 0,
    "wo_a": 0,
    "wo_b": 1,
    "head": 0,
    "attn_sink": 0,
    "weights_proj": 0,
}


def _normalize_hf_key(raw_key: str) -> str:
    """Normalize HuggingFace or DeepSeek inference checkpoint keys to `DSV41Model` parameter paths."""
    name = raw_key[len("model.") :] if raw_key.startswith("model.") else raw_key
    name = name.replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    name = name.replace("weight_scale_inv", "scale")
    name = name.replace("e_score_correction_bias", "bias")
    return name


def _resolve_target_param_or_buffer(
    params: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    norm_name: str,
) -> tuple[torch.Tensor | None, str]:
    """Map normalized checkpoint tensor name to the matching `DSV41Model` tensor (handling LoRA `.base.`)."""
    if norm_name in params:
        return params[norm_name], norm_name
    if norm_name in buffers:
        return buffers[norm_name], norm_name
    # Check LoRA-wrapped linear modules (`...wq_a.weight` -> `...wq_a.base.weight`).
    parts = norm_name.rsplit(".", 1)
    if len(parts) == 2:
        alt = f"{parts[0]}.base.{parts[1]}"
        if alt in params:
            return params[alt], alt
        if alt in buffers:
            return buffers[alt], alt
    return None, norm_name


_EXPERT_KEY_RE = re.compile(r"^(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$")


def resolve_moe_expert_tensor(model: DSV41Model, norm_name: str) -> tuple[torch.Tensor | None, bool]:
    """Map normalized HF expert key (`...ffn.experts.{e}.w{1,2,3}.{weight,scale}`) to packed 3D slice.

    Returns `(target_slice_or_none, matched_expert_pattern)` so callers can skip non-local experts
    in O(1) before reading tensor bytes from disk and load local experts directly into packed 3D
    buffers with zero peak VRAM duplication.
    """
    m = _EXPERT_KEY_RE.match(norm_name)
    if m is None:
        return None, False
    kind, layer_s, exp_s, proj, field = m.groups()
    layer_idx = int(layer_s)
    exp_idx = int(exp_s)
    blocks = model.layers if kind == "layers" else model.mtp
    if layer_idx < 0 or layer_idx >= len(blocks):
        return None, True
    return blocks[layer_idx].ffn.resolve_expert_slice(exp_idx, proj, field), True


@torch.no_grad()
def load_dsv41_hf_checkpoint(
    model: DSV41Model,
    checkpoint_dir: str | Path,
    *,
    mtp_only: bool = False,
    strict: bool = False,
) -> dict[str, int]:
    """Stream raw HF safetensors shards directly into `DSV41Model` with TP2/TP4 sharding & CPU Engram.

    - Zero SSD duplication: reads raw `*.safetensors` shards directly via mmap slicing.
    - Uses `safe_open.get_slice` for Engram and dim-0 TP-sharded tensors so each rank reads only
      its own slice (avoiding 8x redundant 98.3 GiB Engram copies in host RAM).
    - Skips non-MTP shards entirely when `mtp_only=True` and `model.safetensors.index.json` exists.
    - Dequantizes `wo_a.{weight,scale}` on-the-fly into BF16 (matching `convert.py:157-173`).
    - Views `int8` routed expert weights as `float4_e2m1fn_x2` (matching `convert.py:181`).
    """
    root = Path(checkpoint_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        if mtp_only:
            shard_names = {
                fname
                for raw_k, fname in wm.items()
                if _normalize_hf_key(raw_k).startswith("mtp.")
                or _normalize_hf_key(raw_k) in ("embed.weight", "head.weight", "norm.weight")
            }
            shard_files = sorted(root / fname for fname in shard_names)
        else:
            shard_files = sorted({root / fname for fname in wm.values()})
    else:
        shard_files = sorted(root.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {root}")

    tp_rank = model.mesh.tp_rank
    tp_size = model.mesh.tp_size
    n_experts = model.cfg.n_routed_experts
    mtp_n_experts = model.cfg.dspark_n_routed_experts or n_experts

    # Build lookup dicts ONCE (O(1) per key across 96K checkpoint keys instead of O(N^2)).
    params_map: dict[str, torch.Tensor] = dict(model.named_parameters())
    buffers_map: dict[str, torch.Tensor] = dict(model.named_buffers())

    wo_a_pending: dict[str, dict[str, torch.Tensor]] = {}
    loaded = 0
    skipped = 0

    for shard_path in shard_files:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                norm = _normalize_hf_key(raw_key)
                if norm.startswith("vision.") or norm.startswith("aligner.") or norm.startswith("image_"):
                    skipped += 1
                    continue
                if norm.startswith("mtp.") and norm.split(".", 2)[-1] in ("embed.weight", "head.weight"):
                    skipped += 1
                    continue
                if mtp_only and not (
                    norm.startswith("mtp.") or norm in ("embed.weight", "head.weight", "norm.weight")
                ):
                    skipped += 1
                    continue

                # Direct zero-copy routing of HF per-expert weights into packed 3D `DSV41MoE` buffers.
                if ".ffn.experts." in norm:
                    target, is_exp = resolve_moe_expert_tensor(model, norm)
                    if is_exp:
                        if target is None:
                            skipped += 1
                            continue
                        tensor = f.get_tensor(raw_key)
                        if hasattr(torch, "float4_e2m1fn_x2") and target.dtype == torch.float4_e2m1fn_x2:
                            if tensor.dtype in (torch.int8, torch.uint8):
                                tensor = tensor.view(torch.float4_e2m1fn_x2)
                            target.view(torch.uint8).copy_(tensor.view(torch.uint8).to(target.device))
                        elif target.dtype == tensor.dtype:
                            target.copy_(tensor.to(target.device))
                        else:
                            target.copy_(tensor.to(device=target.device, dtype=target.dtype))
                        loaded += 1
                        continue

                # Special case: `wo_a` needs both `.weight` and `.scale` for BF16 dequantization.
                if ".wo_a." in norm:
                    base_key = norm.rsplit(".", 1)[0]
                    field_name = norm.rsplit(".", 1)[1]
                    if tp_size > 1:
                        sl = f.get_slice(raw_key)
                        shard_sz = sl.get_shape()[0] // tp_size
                        tensor = sl[tp_rank * shard_sz : (tp_rank + 1) * shard_sz].contiguous()
                    else:
                        tensor = f.get_tensor(raw_key)
                    slot = wo_a_pending.setdefault(base_key, {})
                    slot[field_name] = tensor
                    if "weight" in slot and "scale" in slot:
                        w_deq = dequant_fp8_e8m0(
                            slot["weight"], slot["scale"], block_size=FP8_BLOCK_SIZE, out_dtype=torch.bfloat16
                        )
                        target, _ = _resolve_target_param_or_buffer(params_map, buffers_map, f"{base_key}.weight")
                        if target is not None:
                            target.data.copy_(w_deq.to(device=target.device, dtype=target.dtype))
                            loaded += 1
                        del wo_a_pending[base_key]
                    continue

                target, resolved_name = _resolve_target_param_or_buffer(params_map, buffers_map, norm)
                if target is None:
                    skipped += 1
                    continue

                # Apply TP sharding via mmap get_slice where possible (critical for 98.3 GiB Engram tables!).
                if ".engram.embed." in norm:
                    sl = f.get_slice(raw_key)
                    total_rows = sl.get_shape()[0]
                    shard_sz = (total_rows + tp_size - 1) // tp_size
                    r0 = tp_rank * shard_sz
                    r1 = min(total_rows, r0 + shard_sz)
                    part = sl[r0:r1].contiguous() if r0 < total_rows else target.data[:0]
                    if part.size(0) > 0:
                        if target.dtype == part.dtype:
                            target.data[: part.size(0)].copy_(part)
                        else:
                            target.data[: part.size(0)].copy_(part.to(dtype=target.dtype))
                    # Tail padding rows (if total_rows % tp_size != 0) remain 0 (weight) / 1.0 (scale).
                    loaded += 1
                    continue

                last_tok = norm.split(".")[-1]
                if last_tok in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
                    sdim = 0
                else:
                    key_tok = last_tok if ("hc" in norm or "attn_sink" in norm) else norm.split(".")[-2]
                    sdim = None if "global_kv_tap" in norm else _SHARD_DIM_MAP.get(key_tok)
                if sdim == 0 and tp_size > 1:
                    sl = f.get_slice(raw_key)
                    shard_sz = sl.get_shape()[0] // tp_size
                    tensor = sl[tp_rank * shard_sz : (tp_rank + 1) * shard_sz].contiguous()
                elif sdim is not None and tp_size > 1:
                    tensor = f.get_tensor(raw_key)
                    shard_sz = tensor.size(sdim) // tp_size
                    tensor = tensor.narrow(sdim, tp_rank * shard_sz, shard_sz).contiguous()
                else:
                    tensor = f.get_tensor(raw_key)

                # Auto-adapt `FrozenQuantLinear.scale` when loading `1x32` MXFP8 merged checkpoints.
                if resolved_name.endswith(".scale") and tuple(tensor.shape) != tuple(target.shape):
                    parent_path = resolved_name.rsplit(".", 1)[0]
                    parent_mod = model.get_submodule(parent_path)
                    if (
                        isinstance(parent_mod, FrozenQuantLinear)
                        and parent_mod.quant_type == "fp8"
                        and tuple(tensor.shape)
                        == (
                            parent_mod.out_features,
                            (parent_mod.in_features + parent_mod.block_size - 1) // parent_mod.block_size,
                        )
                    ):
                        new_scale = nn.Parameter(
                            tensor.to(device=target.device, dtype=target.dtype).contiguous(),
                            requires_grad=False,
                        )
                        parent_mod.scale = new_scale
                        parent_mod.scale_granularity = "1x32"
                        params_map[resolved_name] = new_scale
                        loaded += 1
                        continue

                # Copy with exact FP4 view handling.
                if hasattr(torch, "float4_e2m1fn_x2") and target.dtype == torch.float4_e2m1fn_x2:
                    if tensor.dtype == torch.int8 or tensor.dtype == torch.uint8:
                        tensor = tensor.view(torch.float4_e2m1fn_x2)
                    target.data.view(torch.uint8).copy_(tensor.view(torch.uint8).to(target.device))
                elif target.dtype == tensor.dtype:
                    target.data.copy_(tensor.to(target.device))
                else:
                    target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
                loaded += 1

    # Flush any unquantized BF16 `wo_a.weight` tensors that had no `.scale`.
    for base_key, slot in wo_a_pending.items():
        if "weight" in slot:
            target, _ = _resolve_target_param_or_buffer(params_map, buffers_map, f"{base_key}.weight")
            if target is not None:
                target.data.copy_(slot["weight"].to(device=target.device, dtype=target.dtype))
                loaded += 1

    if strict and loaded == 0:
        raise RuntimeError(f"Loaded 0 tensors from {checkpoint_dir}")
    return {"loaded": loaded, "skipped": skipped}


# ---------------------------------------------------------------------------
# SoloSpec Dataset, Length-Weighted Sampler, and Exact Loss Primitives
# ---------------------------------------------------------------------------


class SoloSpecCorpusDataset(torch.utils.data.Dataset):
    """Pre-tokenized SoloSpec JSONL corpus (`prompt_ids`, `completion_ids`) with mask filtering.

    Filters out completions containing `forbidden_completion_ids` (e.g. `128799` for Stage 1,
    `128798` for Stage 2) while leaving prompts intact (so `<|System|>=128799` in prompts is kept!).
    """

    def __init__(
        self,
        data_path: str | Path,
        *,
        windows: int = 8,
        min_remaining: int = 2,
        reach: int = 48,
        seed: int = 42,
        max_completion_tokens: int | None = None,
        forbidden_completion_ids: tuple[int, ...] = (),
        max_records: int | None = None,
    ):
        self.windows = windows
        self.min_remaining = min_remaining
        self.reach = reach
        self.seed = seed
        self.max_completion_tokens = max_completion_tokens
        self.records: list[tuple[list[int], list[int]]] = []
        self.filtered_mask_count = 0
        temps_list: list[float] = []
        wmult_list: list[float] = []
        tiers_list: list[int] = []

        path = Path(data_path)
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"No .jsonl files found at {data_path}")
        forbid = set(forbidden_completion_ids)

        for fp in files:
            with fp.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    p_ids = row["prompt_ids"]
                    c_ids = row["completion_ids"]
                    if max_completion_tokens is not None:
                        c_ids = c_ids[:max_completion_tokens]
                    if len(p_ids) == 0 or len(c_ids) < min_remaining:
                        continue
                    if forbid and any(t in forbid for t in c_ids):
                        self.filtered_mask_count += 1
                        continue
                    self.records.append((p_ids, c_ids))
                    temps_list.append(float(row.get("temperature", 1.0)))
                    wmult_list.append(float(row.get("record_weight_mult", 1.0)))
                    tot_l = len(p_ids) + len(c_ids)
                    raw_tier = row.get("tier")
                    if isinstance(raw_tier, int):
                        t_id = raw_tier
                    elif isinstance(raw_tier, str) and ("long" in raw_tier or "swe" in raw_tier or tot_l >= 16384):
                        t_id = 2
                    elif isinstance(raw_tier, str) and ("tool" in raw_tier or "agent" in raw_tier):
                        t_id = 1
                    elif tot_l >= 16384:
                        t_id = 2
                    elif bool(row.get("has_tools", False)):
                        t_id = 1
                    else:
                        t_id = 0
                    tiers_list.append(t_id)
                    if max_records is not None and len(self.records) >= max_records:
                        break
            if max_records is not None and len(self.records) >= max_records:
                break

        if not self.records:
            raise ValueError(f"No valid training records found in {data_path}")
        self.prompt_lens = np.array([len(p) for p, _ in self.records], dtype=np.int32)
        self.comp_lens = np.array([len(c) for _, c in self.records], dtype=np.int32)
        self.temperatures = np.array(temps_list, dtype=np.float32)
        self.weight_mults = np.array(wmult_list, dtype=np.float32)
        self.tiers = np.array(tiers_list, dtype=np.uint8)
        self.anchor_positions = np.array(
            [max(len(c) - min_remaining + 1, 0) for _, c in self.records], dtype=np.int64
        )
        self.max_length = int(max(len(p) + len(c) for p, c in self.records))

    def __len__(self) -> int:
        return len(self.records)

    def sample_draw(self, index: int, draw_id: int, *, windows_override: int | None = None) -> dict[str, torch.Tensor]:
        p_ids, c_ids = self.records[index]
        positions = int(self.anchor_positions[index])
        n_win = self.windows if windows_override is None else int(windows_override)
        n_win = max(1, min(n_win, positions))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, draw_id], spawn_key=(1,)))
        offsets = np.sort(rng.choice(positions, size=n_win, replace=False))
        anchors = len(p_ids) + offsets
        full = p_ids + c_ids
        end = min(len(full), int(anchors[-1]) + self.reach)
        return {
            "input_ids": torch.tensor(full[:end], dtype=torch.long),
            "anchors": torch.as_tensor(anchors, dtype=torch.long),
        }


def make_length_weighted_draws(
    anchor_positions: np.ndarray,
    num_draws: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic length-weighted record indices matching `LengthWeightedRandomSampler`."""
    probs = anchor_positions.astype(np.float64)
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    return rng.choice(len(anchor_positions), size=num_draws, replace=True, p=probs)


def make_length_bucketed_draws(
    dataset: SoloSpecCorpusDataset,
    num_draws: int,
    *,
    dp_size: int,
    seqs_per_microbatch: int,
    max_seq_len: int = 8192,
    pool_size: int = 2048,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build DP-synchronized length-bucketed superbatch draws with exact length-weighted marginal distribution.

    Draws `num_draws` record indices with exact completion-length weighting (`make_length_weighted_draws`),
    sorts each `pool_size` chunk by `min(max_seq_len, prompt_len + completion_len)`, packs contiguous
    `sb_size = dp_size * seqs_per_microbatch` superbatches interleaved across DP ranks so every DP rank
    processes virtually identical sequence lengths in lockstep (eliminating padding waste and DP stragglers),
    and deterministically shuffles superbatch order across all ranks.
    """
    seq_lens = np.array(
        [min(int(max_seq_len), len(p) + len(c)) for p, c in dataset.records],
        dtype=np.int32,
    )
    raw = make_length_weighted_draws(dataset.anchor_positions, num_draws, seed=seed)
    sb_size = max(1, int(dp_size) * int(seqs_per_microbatch))
    if pool_size <= sb_size or num_draws < sb_size:
        return raw, seq_lens

    eff_pool = max(sb_size, (int(pool_size) // sb_size) * sb_size)
    rng = np.random.default_rng(int(seed) + 104729)
    out = np.empty_like(raw)

    for p0 in range(0, num_draws, eff_pool):
        p1 = min(num_draws, p0 + eff_pool)
        chunk = raw[p0:p1]
        n_full = (len(chunk) // sb_size) * sb_size
        if n_full > 0:
            full_part = chunk[:n_full]
            order = np.argsort(seq_lens[full_part], kind="mergesort")
            sbs = full_part[order].reshape(-1, sb_size)
            if dp_size > 1 and seqs_per_microbatch > 0:
                sbs_interleaved = np.empty_like(sbs)
                for r in range(dp_size):
                    sbs_interleaved[:, r * seqs_per_microbatch : (r + 1) * seqs_per_microbatch] = sbs[:, r::dp_size]
                sbs = sbs_interleaved
            perm = rng.permutation(sbs.shape[0])
            out[p0 : p0 + n_full] = sbs[perm].reshape(-1)
        if n_full < len(chunk):
            out[p0 + n_full : p1] = chunk[n_full:]

    return out, seq_lens


def collate_solospec_batch(items: list[dict[str, torch.Tensor]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    return {
        "input_ids": pad_sequence([x["input_ids"] for x in items], batch_first=True, padding_value=pad_id),
        "anchors": pad_sequence([x["anchors"] for x in items], batch_first=True, padding_value=-1),
        "lengths": torch.tensor([len(x["input_ids"]) for x in items], dtype=torch.long),
    }


def solospec_tv_ce(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-vocab per-row TV distance and cross-entropy (FP32)."""
    s = student_logits.float()
    t = teacher_logits.float().detach()
    log_q = F.log_softmax(s / temperature, dim=-1)
    log_p = F.log_softmax(t / temperature, dim=-1)
    # Exact 1 - sum_v min(q, p) = 0.5 * sum_v |q - p| computed stably.
    accept = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)
    tv = (1.0 - accept).clamp(0.0, 1.0)
    ce = F.cross_entropy(s, targets.long(), reduction="none")
    return tv, ce


def solospec_window_el_ce_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    supervised: torch.Tensor,
    *,
    el_weight: float = 2.7,
    ce_weight: float = 0.3,
    ce_pos_decay: float = 0.043,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-window SoloSpec `el_weight * L_EL + ce_weight * L_CE_decay` loss.

    Args:
        student_logits, teacher_logits: `[W, R, V]`
        targets: `[W, R]`
        supervised: `[W, R]` bool contiguous active prefix per window.

    Returns:
        `(unit_loss [W], unit_el [W], unit_tv [W], unit_ce [W])`.
    """
    num_w = supervised.shape[0]
    w_idx, r_idx = supervised.nonzero(as_tuple=True)
    if w_idx.numel() == 0:
        z = student_logits.new_zeros(num_w, dtype=torch.float32)
        return z, z, z, z

    tv, ce = solospec_tv_ce(
        student_logits[w_idx, r_idx],
        teacher_logits[w_idx, r_idx],
        targets[w_idx, r_idx],
        temperature=temperature,
    )
    accept = (1.0 - tv).clamp(0.0, 1.0)
    chance = torch.ones(supervised.shape, dtype=torch.float32, device=supervised.device)
    chance = chance.index_put((w_idx, r_idx), accept)
    expected = (chance.cumprod(dim=-1) * supervised.float()).sum(dim=-1)
    counts = supervised.sum(dim=-1)
    unit_el = (1.0 - expected / counts.clamp_min(1).float()) * (counts > 0).float()

    # Position-decayed CE (position j = r_idx + 1, matching Model-Optimizer hf_solospec.py:148-153).
    ce_w = torch.exp(-ce_pos_decay * (r_idx.float() + 1.0))
    den_ce = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, ce_w)
    num_ce = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, ce_w * ce)
    unit_ce = num_ce / den_ce.masked_fill(den_ce == 0, 1.0)

    den_tv = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(
        0, w_idx, torch.ones_like(tv)
    )
    num_tv = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, tv)
    unit_tv = num_tv / den_tv.masked_fill(den_tv == 0, 1.0)

    unit_loss = el_weight * unit_el + ce_weight * unit_ce
    return unit_loss, unit_el, unit_tv, unit_ce


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.0) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(denom))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    *,
    min_ratio: float = 0.05,
    decay_style: Literal["1_minus_sqrt", "cosine", "linear"] = "1_minus_sqrt",
) -> float:
    """Single-horizon Warmup-Stable-Decay (WSD) schedule multiplier (`arXiv:2405.18392`)."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = max(warmup_steps, total_steps - max(0, decay_steps))
    if decay_steps <= 0 or step < decay_start:
        return 1.0
    progress = min(1.0, max(0.0, float(step - decay_start) / float(max(1, total_steps - decay_start))))
    if decay_style == "1_minus_sqrt":
        factor = 1.0 - math.sqrt(progress)
    elif decay_style == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    elif decay_style == "linear":
        factor = 1.0 - progress
    else:
        raise ValueError(f"Unsupported decay_style={decay_style!r}")
    return float(min_ratio) + (1.0 - float(min_ratio)) * factor


def _chunked_local_distill_metrics(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    local_kind: Literal["lk", "renyi", "tv_kl"],
    temperature: float,
    lk_eta: float,
    lk_lambda: float | None,
    targets: torch.Tensor | None,
    compute_target_log_ratio: bool,
    chunk_size: int,
    use_checkpointing: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Chunked, checkpointed FP32 local divergence & exact overlap over `[N, V]` active rows.

    Returns `(local_div [N], alpha_det [N], target_log_ratio_det [N] | None)` with bounded peak
    VRAM even for `V = 129,280` and `N = 256+`.
    """
    n = student_logits.shape[0]
    dev = student_logits.device
    if n == 0:
        z = student_logits.new_zeros(0, dtype=torch.float32)
        return z, z, (z if compute_target_log_ratio else None)

    inv_t = 1.0 / float(temperature)
    fixed_lam = None if lk_lambda is None else float(lk_lambda)

    def _chunk_div(s_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        log_q = F.log_softmax(s_c.float() * inv_t, dim=-1)
        log_p = F.log_softmax(t_c.float() * inv_t, dim=-1)
        if local_kind == "renyi":
            # Smooth Renyi-1/2 divergence: D_{1/2}(p || q) = -2 * log(sum_v sqrt(p_v * q_v)).
            return (-2.0 * torch.logsumexp(0.5 * (log_p + log_q), dim=-1)).clamp_min(0.0)
        p = log_p.exp()
        q = log_q.exp()
        alpha = torch.minimum(p, q).sum(dim=-1).clamp(0.0, 1.0)
        tv = (1.0 - alpha).clamp(0.0, 1.0)
        pos_p = p > 0.0
        safe_log_p = torch.where(pos_p, log_p, torch.zeros_like(log_p))
        safe_log_q = torch.where(pos_p, log_q, torch.zeros_like(log_q))
        fkl = torch.where(pos_p, p * (safe_log_p - safe_log_q), torch.zeros_like(p)).sum(dim=-1).clamp_min(0.0)
        if local_kind == "lk":
            lam = torch.exp(-float(lk_eta) * alpha.detach()) if fixed_lam is None else fixed_lam
        else:  # tv_kl
            lam = 0.5 if fixed_lam is None else fixed_lam
        return lam * fkl + (1.0 - lam) * tv

    div_parts: list[torch.Tensor] = []
    alpha_parts: list[torch.Tensor] = []
    ratio_parts: list[torch.Tensor] = []

    step_c = max(1, int(chunk_size))
    for i0 in range(0, n, step_c):
        i1 = min(n, i0 + step_c)
        s_c = student_logits[i0:i1]
        t_c = teacher_logits[i0:i1].detach()
        if use_checkpointing and torch.is_grad_enabled() and s_c.requires_grad:
            d_c = grad_checkpoint(_chunk_div, s_c, t_c, use_reentrant=False)
        else:
            d_c = _chunk_div(s_c, t_c)
        div_parts.append(d_c)

        with torch.no_grad():
            log_q = F.log_softmax(s_c.detach().float() * inv_t, dim=-1)
            log_p = F.log_softmax(t_c.float() * inv_t, dim=-1)
            a_c = torch.minimum(log_p.exp(), log_q.exp()).sum(dim=-1).clamp(0.0, 1.0)
            alpha_parts.append(a_c)
            if compute_target_log_ratio:
                assert targets is not None
                y_c = targets[i0:i1].long().unsqueeze(-1)
                lq_y = log_q.gather(-1, y_c).squeeze(-1)
                lp_y = log_p.gather(-1, y_c).squeeze(-1)
                ratio_parts.append((lq_y - lp_y).clamp_max(0.0))

    div_all = torch.cat(div_parts, dim=0)
    alpha_all = torch.cat(alpha_parts, dim=0)
    ratio_all = torch.cat(ratio_parts, dim=0) if compute_target_log_ratio else None
    return div_all, alpha_all, ratio_all


def _dpal_survival_weights(
    alpha_det: torch.Tensor,
    valid: torch.Tensor,
    *,
    path_prefix_override: torch.Tensor | None = None,
    override_mask: torch.Tensor | None = None,
    override_blend: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute stop-grad normalized D-PAL expected-length survival weights `w_k` and expected `E[L]`.

    Uses exact backward recurrence `T_k = 1 + valid_{k+1} * a_{k+1} * T_{k+1}` (division-free)
    paired with prefix survival `P_k = prod_{j < k} a_j` (optionally replaced by `D-REAL` path
    weights strictly on `override_mask` rows), normalized per valid window so loss scale stays
    O(1) and monotonically non-increasing as `q -> p`.
    """
    bsz, k_len = alpha_det.shape
    valid_f = valid.to(dtype=torch.float32)
    a_v = torch.where(valid, alpha_det.detach().clamp(0.0, 1.0), torch.ones_like(alpha_det))

    prefix = torch.ones_like(a_v)
    if k_len > 1:
        prefix[:, 1:] = torch.cumprod(a_v[:, :-1], dim=-1)

    # Expected accepted draft tokens (excluding guaranteed bonus token): sum_{k=0}^{K-1} prod_{j<=k} a_j
    cum_accept = torch.cumprod(a_v, dim=-1) * valid_f
    expected_draft_acc = cum_accept.sum(dim=-1)

    if path_prefix_override is not None and override_mask is not None:
        m = override_mask.to(device=alpha_det.device, dtype=torch.bool).view(bsz, 1)
        blend = float(override_blend)
        blended = (1.0 - blend) * prefix + blend * path_prefix_override.detach()
        prefix = torch.where(m, blended, prefix)

    tail = torch.ones_like(a_v)
    for k in range(k_len - 2, -1, -1):
        tail[:, k] = 1.0 + valid_f[:, k + 1] * a_v[:, k + 1] * tail[:, k + 1]

    w_raw = prefix * tail * valid_f
    denom = w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    w_norm = (w_raw / denom) * valid.any(dim=-1, keepdim=True).to(dtype=torch.float32)
    return w_norm.detach(), expected_draft_acc.detach()


def localspark_v3_distill_loss(
    q_markov_logits: torch.Tensor,
    q_draft_logits: torch.Tensor | None,
    teacher_logits: torch.Tensor,
    valid: torch.Tensor,
    *,
    targets: torch.Tensor | None = None,
    conf_logits: torch.Tensor | None = None,
    is_t1_mask: torch.Tensor | None = None,
    loss_type: Literal["dpal_lk", "dpal_renyi", "dpal_tv_kl", "dreal_lk"] = "dpal_lk",
    temperature: float = 1.0,
    lk_eta: float = 3.0,
    lk_lambda: float | None = None,
    beta_base: float = 0.35,
    lambda_conf: float = 0.5,
    enable_dreal: bool = False,
    dreal_weight: float = 1.0,
    dreal_clip_min: float = 0.05,
    chunk_size: int = 32,
    use_checkpointing: bool = True,
) -> dict[str, torch.Tensor]:
    """Publication-grade LocalSpark v3 speculative distillation objective fixing defects D1, D2, D3, D5, D6.

    - Fixes `D1` & `D2`: supervises ALL `valid` block rows (`0..K-1`, zero greedy `argmax` truncation)
      with fixed valid-horizon normalization and stop-gradient D-PAL (`arXiv:2610.28355`) survival
      weights (never dividing by dynamic `accepted + 1`).
    - Fixes `D5`: smooth distributional losses (`dpal_lk` adaptive `LK_lambda` `arXiv:2602.23881`,
      `dpal_renyi` Rényi-1/2 `arXiv:2610.28355`, `dpal_tv_kl`, and `dreal_lk` with `D-REAL`
      `arXiv:2611.14399` path-importance weighting STRICTLY gated on `is_t1_mask == True` rows).
    - Fixes `D3`: `Domino` (`arXiv:2605.29707`) standalone `q_draft_logits` anchor (`beta_base=0.35`)
      providing direct parallel-backbone gradients independent of `markov_head`.
    - Fixes `D6-conf`: unconditional `BCEWithLogitsLoss` on `conf_logits` against exact overlap
      `alpha_k = sum_v min(p_k(v), q_k(v))` across ALL valid rows.
    - Chunked + checkpointed over active rows for low peak VRAM at `V = 129,280`.

    Returns dict with keys:
      `loss` (scalar mean over active windows), `unit_loss` (`[W]`), `unit_markov_loss` (`[W]`),
      `unit_draft_loss` (`[W]`), `unit_conf_loss` (`[W]`), `alpha_markov` (`[W, K]`),
      `expected_accept_len` (`[W]`, `1 + E[accepted_draft]`), `weights_markov` (`[W, K]`),
      `active_windows` (`[W]` bool).
    """
    if loss_type not in ("dpal_lk", "dpal_renyi", "dpal_tv_kl", "dreal_lk"):
        raise ValueError(
            f"Unsupported loss_type={loss_type!r}; expected one of 'dpal_lk', 'dpal_renyi', 'dpal_tv_kl', 'dreal_lk'"
        )
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    num_w, block_len, _ = q_markov_logits.shape
    device = q_markov_logits.device
    valid_b = valid.to(device=device, dtype=torch.bool)
    active_w = valid_b.any(dim=-1)

    zero_w = q_markov_logits.new_zeros(num_w, dtype=torch.float32)
    zero_wk = q_markov_logits.new_zeros((num_w, block_len), dtype=torch.float32)
    w_idx, r_idx = valid_b.nonzero(as_tuple=True)
    if w_idx.numel() == 0:
        # Attach zero-valued graph node to all differentiable inputs so `.backward()` never crashes on DP8.
        zero_scalar = q_markov_logits.float().sum() * 0.0
        if q_draft_logits is not None:
            zero_scalar = zero_scalar + q_draft_logits.float().sum() * 0.0
        if conf_logits is not None:
            zero_scalar = zero_scalar + conf_logits.float().sum() * 0.0
        return {
            "loss": zero_scalar,
            "unit_loss": zero_w + zero_scalar,
            "unit_markov_loss": zero_w,
            "unit_draft_loss": zero_w,
            "unit_conf_loss": zero_w,
            "alpha_markov": zero_wk,
            "expected_accept_len": torch.ones(num_w, dtype=torch.float32, device=device),
            "weights_markov": zero_wk,
            "active_windows": active_w,
            "dreal_active_frac": torch.zeros((), dtype=torch.float32, device=device),
        }

    local_kind: Literal["lk", "renyi", "tv_kl"] = (
        "renyi" if loss_type == "dpal_renyi" else ("tv_kl" if loss_type == "dpal_tv_kl" else "lk")
    )
    use_dreal = bool(
        (loss_type == "dreal_lk" or enable_dreal)
        and (is_t1_mask is not None)
        and (targets is not None)
    )
    t1_mask = is_t1_mask.to(device=device, dtype=torch.bool).reshape(num_w) if is_t1_mask is not None else None
    if use_dreal and t1_mask is not None and not bool(t1_mask.any()):
        use_dreal = False

    t_flat = teacher_logits[w_idx, r_idx]
    y_flat = targets[w_idx, r_idx] if targets is not None else None

    # 1. Markov-coupled distribution `q_markov` vs teacher `p`.
    div_mk_flat, alpha_mk_flat, log_ratio_flat = _chunked_local_distill_metrics(
        q_markov_logits[w_idx, r_idx],
        t_flat,
        local_kind=local_kind,
        temperature=float(temperature),
        lk_eta=float(lk_eta),
        lk_lambda=lk_lambda,
        targets=y_flat,
        compute_target_log_ratio=use_dreal,
        chunk_size=chunk_size,
        use_checkpointing=use_checkpointing,
    )
    div_mk = torch.zeros((num_w, block_len), dtype=torch.float32, device=device)
    div_mk = div_mk.index_put((w_idx, r_idx), div_mk_flat)
    alpha_mk = torch.zeros((num_w, block_len), dtype=torch.float32, device=device)
    alpha_mk = alpha_mk.index_put((w_idx, r_idx), alpha_mk_flat)

    dreal_prefix: torch.Tensor | None = None
    if use_dreal and log_ratio_flat is not None:
        lr_grid = torch.zeros((num_w, block_len), dtype=torch.float32, device=device)
        lr_grid = lr_grid.index_put((w_idx, r_idx), log_ratio_flat)
        dreal_prefix = torch.ones((num_w, block_len), dtype=torch.float32, device=device)
        if block_len > 1:
            cum_lr = torch.cumsum(lr_grid[:, :-1], dim=-1)
            dreal_prefix[:, 1:] = cum_lr.exp().clamp(min=float(dreal_clip_min), max=1.0)

    w_mk, exp_draft_acc = _dpal_survival_weights(
        alpha_mk,
        valid_b,
        path_prefix_override=dreal_prefix,
        override_mask=t1_mask,
        override_blend=float(dreal_weight),
    )
    unit_markov_loss = (w_mk * div_mk).sum(dim=-1)

    # 2. Domino standalone `q_draft` anchor (`D3` fix).
    unit_draft_loss = zero_w
    if q_draft_logits is not None and float(beta_base) > 0.0:
        div_dr_flat, alpha_dr_flat, _ = _chunked_local_distill_metrics(
            q_draft_logits[w_idx, r_idx],
            t_flat,
            local_kind=local_kind,
            temperature=float(temperature),
            lk_eta=float(lk_eta),
            lk_lambda=lk_lambda,
            targets=None,
            compute_target_log_ratio=False,
            chunk_size=chunk_size,
            use_checkpointing=use_checkpointing,
        )
        div_dr = torch.zeros((num_w, block_len), dtype=torch.float32, device=device)
        div_dr = div_dr.index_put((w_idx, r_idx), div_dr_flat)
        alpha_dr = torch.zeros((num_w, block_len), dtype=torch.float32, device=device)
        alpha_dr = alpha_dr.index_put((w_idx, r_idx), alpha_dr_flat)
        w_dr, _ = _dpal_survival_weights(alpha_dr, valid_b)
        unit_draft_loss = (w_dr * div_dr).sum(dim=-1)

    # 3. Unconditional confidence calibration BCE across ALL valid rows (`D6-conf` fix).
    unit_conf_loss = zero_w
    if conf_logits is not None and float(lambda_conf) > 0.0:
        bce_flat = F.binary_cross_entropy_with_logits(
            conf_logits[w_idx, r_idx].float(),
            alpha_mk_flat.detach(),
            reduction="none",
        )
        bce_grid = torch.zeros((num_w, block_len), dtype=torch.float32, device=device)
        bce_grid = bce_grid.index_put((w_idx, r_idx), bce_flat)
        valid_counts = valid_b.sum(dim=-1).clamp_min(1).to(dtype=torch.float32)
        unit_conf_loss = (bce_grid.sum(dim=-1) / valid_counts) * active_w.to(dtype=torch.float32)

    unit_loss = (
        unit_markov_loss
        + float(beta_base) * unit_draft_loss
        + float(lambda_conf) * unit_conf_loss
    )
    active_f = active_w.to(dtype=torch.float32)
    scalar_loss = (unit_loss * active_f).sum() / active_f.sum().clamp_min(1.0)
    if use_dreal and t1_mask is not None:
        dreal_active_frac = (t1_mask.to(dtype=torch.float32) * active_f).sum() / active_f.sum().clamp_min(1.0)
    else:
        dreal_active_frac = torch.zeros((), dtype=torch.float32, device=device)
    return {
        "loss": scalar_loss,
        "unit_loss": unit_loss,
        "unit_markov_loss": unit_markov_loss,
        "unit_draft_loss": unit_draft_loss,
        "unit_conf_loss": unit_conf_loss,
        "alpha_markov": alpha_mk.detach(),
        "expected_accept_len": (1.0 + exp_draft_acc).detach(),
        "weights_markov": w_mk,
        "active_windows": active_w,
        "dreal_active_frac": dreal_active_frac.detach(),
    }


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_torch_atomic(obj: Any, path: str | Path) -> None:
    """Write a PyTorch checkpoint atomically (`tmp` + `fsync` + `os.replace`) for spot resilience."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    torch.save(obj, str(tmp))
    fd = os.open(str(tmp), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp), str(dst))


def dspark_l1_ce_chunked(
    student_logits: torch.Tensor,
    teacher_probs_or_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    teacher_is_probs: bool = False,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-lean DSpark L1 distance (`||q - p||_1 in [0, 2]`) and CE matching `dflash_losses.py:205-230`."""
    n = student_logits.shape[0]
    if n == 0:
        z = student_logits.new_zeros(0, dtype=torch.float32)
        return z, z

    def _chunk_l1(s_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        q = torch.softmax(s_c.float(), dim=-1)
        p = t_c.float() if teacher_is_probs else torch.softmax(t_c.float(), dim=-1)
        return (q - p).abs().sum(dim=-1)

    l1_parts = []
    ce_parts = []
    for s_c, t_c, y_c in zip(
        student_logits.split(chunk_size, dim=0),
        teacher_probs_or_logits.split(chunk_size, dim=0),
        targets.split(chunk_size, dim=0),
        strict=True,
    ):
        if torch.is_grad_enabled() and s_c.requires_grad:
            l1_c = grad_checkpoint(_chunk_l1, s_c, t_c.detach(), use_reentrant=False)
        else:
            l1_c = _chunk_l1(s_c, t_c.detach())
        l1_parts.append(l1_c)
        ce_parts.append(F.cross_entropy(s_c.float(), y_c.long(), reduction="none"))
    return torch.cat(l1_parts, dim=0), torch.cat(ce_parts, dim=0)


def embedding_raw_sha256(embedding: torch.Tensor) -> str:
    """Exact BF16 raw-byte SHA-256 matching `hyperflare_recipes` PR #432 `validate_embedding`."""
    emb = embedding.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    h = hashlib.sha256()
    for rows in emb.split(1024):
        h.update(memoryview(rows.contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()
