#!/usr/bin/env python3
"""Stage 1 (`SoloDSpark`) multi-GPU trainer for DeepSeek-V4.1-Flash-1214 `mtp.0..2`.

Supports both 8x GPU deployment topologies:
  1. `--mode live_dp2_tp4` / `live_dp4_tp2`: Runs frozen 40-layer DeepSeek-V4.1 backbone across TP
     under `torch.no_grad()` to compute exact live `[37, 38, 39]` attention-input taps and exact
     full-vocab FP32 verifier logits.
  2. `--mode cached_dp8`: Each GPU holds a full `mtp.0..2` replica plus frozen `embed`/`head`,
     running `DP8` directly over pre-captured per-group FP8 + BF16 `teacher_hidden` tap shards
     produced by `--mode capture_taps` (`capture_only=True` prefix pass for 32K/64K headroom).

Trainable scopes (`--train-mode full|lora`):
  - `full` (default, `642.64M` active non-expert parameters): all 25 dense MTP linears (`mtp.0.main_proj`,
    `mtp.{0..2}.attn.{wq_a,wq_b,wkv,wo_a,wo_b}`, `mtp.{0..2}.ffn.shared_experts.{w1,w2,w3}`) via
    `FullParamMXFP8Linear` with native `1x32` row-wise MXFP8 QAT STE, all 18 `mHC` tensors, 6 MoE
    router weights/biases (`bias_vl` strictly frozen, regularized with `--router-kl-weight`), 14
    RMSNorms, 3 `attn_sink`, `markov_head.{embed,head}`, `confidence_head.proj`, and `GlobalKVTap`,
    keeping `embed`, `head`, backbone `layers.0..39`, and 1,152 MXFP4 routed experts frozen.
  - `lora`: rank-256 LoRA on 13 dense MTP projections plus `markov_head`, `confidence_head`, and
    `GlobalKVTap` with optional `1x32` or `32x32` FP8 QAT STE.

Distillation objective (`--loss-type`, default `dpal_lk`):
  - Supervises all `valid` block rows (`0..block_len-1`, fixed valid-horizon normalization, enforcing
    `--block-len 8 --passes 1` in `cached_dp8` unless `--allow-unsafe-cached-passes` is passed).
  - Stop-gradient D-PAL survival weights paired with smooth `LK_lambda` (`dpal_lk`), Rényi-1/2
    (`dpal_renyi`), `dpal_tv_kl`, or `record_temperature == 1.0`-gated D-REAL (`dreal_lk`).
  - Domino standalone `q_draft` supervision (`--beta-base 0.35`), unconditional confidence BCE
    (`--lambda-conf 0.5`), optional MoE router-KL (`--router-kl-weight 0.02`), and Flare `v0.7.5`
    serving-parity quantizers.

Optimization:
  - Single-horizon WSD (`--lr-schedule wsd|cosine`) with `AdamW(betas=(0.9, 0.95))`.
  - Component-stratified optimizer groups (`markov_head` at `0.2x` LR, zero WD on norms/biases/sinks,
    higher WD on `GlobalKVTap.o_up`) with independent `GlobalKVTap` gradient clipping (`--tap-grad-clip`).
  - Online FP32 EMA shadow (`--ema-decay 0.997`) exported as `ema_full_non_expert.safetensors` /
    `ema_adapter_model.safetensors`, and periodic dual-context (`<8K` short + `>=16K` long) validation
    selecting `best_dual/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import os
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open, save_file

from dsv41_core import (
    GLOBAL_KV_TAP_INDEX_POLICIES,
    GLOBAL_KV_TAP_PLACEMENTS,
    DSV41Config,
    DSV41Model,
    GlobalKVTapPlacement,
    PrefixCache,
    ProcessMesh,
    SoloSpecCorpusDataset,
    apply_rotary_emb_outplace,
    build_engram_token_map,
    collate_solospec_batch,
    cosine_warmup_lr,
    dspark_l1_ce_chunked,
    enable_compiled_hot_ops,
    enable_full_mtp_finetune,
    enable_tap_only_finetune,
    enable_tap_plus_mtp_ffn_finetune,
    fake_quantize_global_kv_nvfp4,
    init_global_kv_tap_from_layer39,
    load_dsv41_hf_checkpoint,
    localspark_v3_distill_loss,
    make_length_bucketed_draws,
    make_length_weighted_draws,
    precompute_freqs_cis,
    save_torch_atomic,
    set_serving_parity_quantizers,
    solospec_window_el_ce_loss,
    tp_gather_from_region,
    wsd_lr_multiplier,
    _gather_freqs_checked,
)
from fp4_fp8_frozen_autograd import (
    FullParamMXFP8Linear,
    RowSelectiveLoRALinear,
    dequant_fp8_e8m0,
    dequant_mxfp8_1x32_e8m0,
    set_module_fp8_qat,
    set_module_lora_enabled,
    set_qat_freeze_scales,
)

STAGE1_MTP_LORA_TARGETS = {"wq_a", "wq_b", "wkv", "wo_b", "main_proj"}
LIVE_STAGE1_MODES = ("live", "live_dp2_tp4", "live_dp4_tp2")
CACHED_STAGE1_MODES = ("cached_dp8", "train_cached_dp")
V3_LOSS_TYPES = ("dpal_lk", "dpal_renyi", "dpal_tv_kl", "dreal_lk")
ALL_LOSS_TYPES = (*V3_LOSS_TYPES, "forward_kl", "legacy_l1_ce")
ALL_TRAIN_MODES = ("auto", "full", "lora", "tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn")

# Host-only sampling/metadata keys kept out of training H2D transfers except when explicitly requested.
_HOST_ONLY_TAP_KEYS = frozenset(
    {
        "anchor_weight",
        "record_anchor_positions",
        "record_num_windows",
        "record_weight_mult",
        "record_tier",
        "record_domain_id",
    }
)


@dataclass
class Stage1TrainConfig:
    mode: Literal["live", "live_dp2_tp4", "live_dp4_tp2", "cached_dp8", "train_cached_dp", "capture_taps"] = "live_dp4_tp2"
    model_dir: str = ""
    base_mtp_merged: str | None = None
    corpus_path: str = ""
    taps_dir: str = ""
    val_taps_dir: str = ""
    output_dir: str = "./runs/stage1_solodspark"
    resume: str | None = None
    init_from: str | None = None
    tp_size: int = 2
    block_len: int = 8
    passes: int = 1
    allow_unsafe_cached_passes: bool = False
    windows_per_seq: int | None = None
    capture_windows_per_seq: int | None = None
    capture_windows_short: int = 12
    capture_windows_tool: int = 16
    capture_windows_long: int = 64
    capture_long_threshold: int = 12288
    carry_topk: int = 8
    min_remaining: int = 2
    max_seq_len: int = 65536
    max_completion_tokens: int | None = None
    train_mode: Literal["auto", "full", "lora", "tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn"] = "auto"
    lora_rank: int = 256
    lora_alpha: float = 512.0
    fp8_qat: bool = True
    qat_granularity: Literal["1x32", "32x32"] = "1x32"
    freeze_scales_after_frac: float = 0.0
    enable_global_kv_tap: bool = False
    tap_placement: GlobalKVTapPlacement = "post_mtp2"
    global_kv_index_policy: str = "L36_step0"
    stage0_tap_init: str | None = None
    use_head_gate: bool = False
    head_gate_init: float = 0.15
    inner_dropout_p: float = 0.0
    global_kv_tap_heads: int | None = None
    global_kv_tap_rank: int | None = None
    global_kv_tap_svd_init: bool = True
    global_kv_tap_attn_sink_init: float = 2.5
    global_kv_tap_tanh_gate: bool | None = None
    global_kv_tap_dropout_p: float = 0.15
    global_kv_tap_max_lag: int = 7
    freeze_qo_steps: int = 0
    serving_parity_quantizers: bool = False
    parity_nvfp4_global_kv: bool | None = None
    parity_fp8_markov_head: bool | None = None
    parity_nvfp4_draft_head: bool | None = None
    parity_draft_head_w4a4_prob: float = 0.35
    parity_fp8_main_kv: bool | None = None
    loss_type: Literal["dpal_lk", "dpal_renyi", "dpal_tv_kl", "dreal_lk", "forward_kl", "legacy_l1_ce"] = "dpal_lk"
    attn_distill_weight_start: float = 0.0
    attn_distill_weight_end: float = 0.0
    attn_distill_anneal_steps: int = 800
    lk_eta: float = 3.0
    lk_lambda: float | None = None
    beta_base: float = 0.35
    enable_dreal: bool = False
    dreal_weight: float = 1.0
    router_kl_weight: float = 0.02
    el_weight: float = 2.7
    ce_weight: float = 0.3
    ce_pos_decay: float = 0.043
    lambda_markov: float = 0.5
    lambda_conf: float = 0.5
    temperature: float = 1.0
    lr: float | None = None
    tap_lr: float = 3.0e-5
    tap_lr_q: float | None = None
    tap_lr_q_up: float | None = None
    tap_lr_q_vec: float | None = None
    tap_lr_gate: float | None = None
    tap_lr_o_down: float | None = None
    tap_lr_o_up: float | None = None
    markov_lr_scale: float = 0.2
    weight_decay: float = 0.05
    tap_o_up_weight_decay: float = 0.10
    beta1: float = 0.9
    beta2: float = 0.95
    max_grad_norm: float = 1.0
    tap_grad_clip: float = 0.5
    lr_schedule: Literal["wsd", "cosine"] = "wsd"
    warmup_steps: int = -1
    warmup_frac: float = 0.05
    decay_frac: float = 0.15
    min_lr_ratio: float = 0.05
    wsd_decay_style: Literal["1_minus_sqrt", "cosine", "linear"] = "1_minus_sqrt"
    ema_decay: float = 0.997
    max_steps: int = 4000
    seqs_per_microbatch: int = 1
    grad_accum_steps: int = 32
    length_bucket_pool: int = 2048
    long_seq_split_threshold: int = 5632
    save_steps: int = 500
    log_steps: int = 10
    val_every: int = 500
    val_max_windows: int = 512
    val_short_max_len: int = 8192
    val_long_min_len: int = 16384
    seed: int = 20261214
    use_checkpointing: bool = False
    use_native_kernels: bool = True
    compile_ops: bool = False
    capture_topk: int = 32
    capture_save_hidden: bool = True
    capture_max_records: int = 0
    capture_dtype: Literal["bf16", "fp8"] = "bf16"
    capture_shard_seqs: int = 64
    capture_length_weighted: bool = True
    capture_min_windows: int = 2
    capture_max_windows: int = 32
    capture_stride_16k: int = 1
    capture_stride_32k: int = 1
    capture_copy_hit_frac: float = 0.0
    capture_copy_hit_min_len: int = 8192
    capture_copy_hit_min_stride: int = 8
    capture_v4_stage0_artifacts: bool = False
    capture_l37_attn_targets: bool = False
    l37_heads_json: str | None = None
    capture_reservoir_size: int = 4_000_000
    capture_align_windows: int = 4096
    capture_stage0_ckpt_every: int = 10
    tap_pool_shards: int = 8
    length_weighted_cache: bool = True
    length_weight_alpha: float = 0.5
    long_ctx_min_len: int = 16384
    long_16k_weight_mult: float = 4.0
    tool_tier_weight_mult: float = 1.5
    off_policy_short_mult: float = 1.0
    target_long_16k_frac: float | None = None
    device: str | None = None


def _resolve_train_mode(
    cfg: Stage1TrainConfig, model_override: DSV41Model | None
) -> Literal["full", "lora", "tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn"]:
    if cfg.train_mode in ("full", "lora", "tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn"):
        return cfg.train_mode
    if model_override is not None:
        has_full = any(isinstance(m, FullParamMXFP8Linear) for m in model_override.modules())
        has_lora = bool(model_override.lora_modules())
        if has_lora and not has_full:
            return "lora"
    return "full"


def _resolve_base_lr(cfg: Stage1TrainConfig, resolved_train_mode: str) -> float:
    if cfg.lr is not None:
        return float(cfg.lr)
    return 2.0e-5 if resolved_train_mode in ("full", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn") else 3.0e-5


def _current_attn_distill_weight(step: int, cfg: Stage1TrainConfig) -> float:
    w0 = float(cfg.attn_distill_weight_start)
    w1 = float(cfg.attn_distill_weight_end)
    if w0 <= 0.0 and w1 <= 0.0:
        return 0.0
    n_ann = max(1, int(cfg.attn_distill_anneal_steps))
    if step >= n_ann:
        return w1
    frac = float(step) / float(n_ann)
    return w0 + (w1 - w0) * frac


def sparse_l37_attn_distill_loss(
    log_probs_ext: torch.Tensor,
    l37_attn_idx: torch.Tensor,
    l37_attn_prob: torch.Tensor,
    l37_sink_prob: torch.Tensor,
    valid: torch.Tensor,
    *,
    window_mask: torch.Tensor | None = None,
    return_ce_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sparse top-K Layer-37 copy-head attention distillation KL/CE against `log_probs_ext [W, M, H, K+1]`.

    Matches dense `KL(p_L37 || q_tap)` / `CE(p_L37, q_tap)` when top-K captures the active support,
    and renormalizes `(p_top, p_sink)` onto the simplex when tail mass is truncated so KL >= 0.
    Returns `(unit_attn_kl [W], active_window_mask [W])`.
    """
    bsz, m_len, num_h, kp1 = log_probs_ext.shape
    n_kv = kp1 - 1
    if n_kv <= 0:
        z = log_probs_ext.new_zeros(bsz, dtype=torch.float32)
        return z, torch.zeros(bsz, dtype=torch.bool, device=log_probs_ext.device)

    lp_kv = log_probs_ext[..., :n_kv].float()
    lp_sink = log_probs_ext[..., n_kv].float()  # [W, M, H]
    idx = l37_attn_idx.to(device=log_probs_ext.device, dtype=torch.long)
    p_top = l37_attn_prob.to(device=log_probs_ext.device, dtype=torch.float32).clamp_min(0.0)
    p_sink = l37_sink_prob.to(device=log_probs_ext.device, dtype=torch.float32).clamp_min(0.0)

    valid_idx = (idx >= 0) & (idx < n_kv)
    safe_idx = idx.clamp(0, n_kv - 1)
    lp_top = lp_kv.gather(-1, safe_idx)  # [W, M, H, K_sp]
    # Exclude KV slots masked out to -1e4 (e.g. invalid KV or random max_lag) before simplex renormalization.
    valid_idx = valid_idx & (lp_top.detach() > -1e3)
    p_top = torch.where(valid_idx, p_top, torch.zeros_like(p_top))

    mass = p_top.sum(dim=-1) + p_sink  # [W, M, H]
    has_tgt = mass > 1e-6
    inv_mass = torch.where(has_tgt, 1.0 / mass.clamp_min(1e-8), torch.zeros_like(mass))
    p_top_n = p_top * inv_mass.unsqueeze(-1)
    p_sink_n = p_sink * inv_mass

    ce = -(p_top_n * lp_top).sum(dim=-1) - p_sink_n * lp_sink  # [W, M, H]
    if return_ce_only:
        per_tok_head = ce
    else:
        h_top = -torch.where(p_top_n > 0.0, p_top_n * torch.log(p_top_n.clamp_min(1e-12)), torch.zeros_like(p_top_n)).sum(dim=-1)
        h_sink = -torch.where(p_sink_n > 0.0, p_sink_n * torch.log(p_sink_n.clamp_min(1e-12)), torch.zeros_like(p_sink_n))
        per_tok_head = (ce - (h_top + h_sink)).clamp_min(0.0)

    row_ok = valid.unsqueeze(-1) & has_tgt  # [W, M, H]
    if window_mask is not None:
        row_ok = row_ok & window_mask.view(bsz, 1, 1)
    rf = row_ok.float()
    denom = rf.sum(dim=(1, 2))
    active = denom > 0.0
    unit_loss = (per_tok_head * rf).sum(dim=(1, 2)) / denom.clamp_min(1.0)
    unit_loss = torch.where(active, unit_loss, torch.zeros_like(unit_loss))
    return unit_loss, active


def compute_exact_forward_kl_loss(
    q_markov: torch.Tensor,
    teacher_logits: torch.Tensor,
    valid: torch.Tensor,
    *,
    noise_id: int,
    temperature: float = 1.0,
    chunk_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Exact full-vocab FP32 `KL(p_target || q_draft)` uniform over valid rows `d=1..block_len`.

    Matches GPU-3 placement lab `run_definitive_lab.py` bit-for-bit: zeros `p_clean[..., noise_id]`,
    expects `q_markov` masked to `-1e4` at `noise_id`, and computes exact Leviathan `alpha_markov`
    and expected acceptance length `1 + sum_d cumprod(alpha)`.
    """
    num_w, bl, vocab = q_markov.shape
    device = q_markov.device
    w_idx, r_idx = valid.nonzero(as_tuple=True)
    if w_idx.numel() == 0:
        z = q_markov.new_zeros(num_w, dtype=torch.float32)
        return {
            "unit_loss": z,
            "unit_markov_loss": z,
            "unit_draft_loss": z,
            "unit_conf_loss": z,
            "alpha_markov": q_markov.new_zeros((num_w, bl), dtype=torch.float32),
            "expected_accept_len": torch.ones(num_w, dtype=torch.float32, device=device),
            "dreal_active_frac": torch.zeros((), dtype=torch.float32, device=device),
        }

    inv_t = 1.0 / max(float(temperature), 1e-6)
    n_rows = int(w_idx.numel())
    kl_parts: list[torch.Tensor] = []
    alpha_parts: list[torch.Tensor] = []

    for i0 in range(0, n_rows, max(1, int(chunk_size))):
        i1 = min(n_rows, i0 + max(1, int(chunk_size)))
        wi = w_idx[i0:i1]
        ri = r_idx[i0:i1]
        with torch.no_grad():
            t_l = teacher_logits[wi, ri].float() * inv_t
            log_p = F.log_softmax(t_l, dim=-1)
            p = log_p.exp()
            p_clean = p.clone()
            if 0 <= noise_id < vocab:
                p_clean[:, noise_id] = 0.0
            h_p = -(torch.where(p > 0.0, p * log_p, torch.zeros_like(p))).sum(dim=-1)
        q_l = q_markov[wi, ri].float() * inv_t
        log_q = F.log_softmax(q_l, dim=-1)
        row_kl = (-(p_clean * log_q).sum(dim=-1) - h_p).clamp_min(0.0)
        kl_parts.append(row_kl)
        with torch.no_grad():
            q_p = log_q.exp()
            alpha_parts.append(torch.minimum(p, q_p).sum(dim=-1).clamp(0.0, 1.0))

    all_kl = torch.cat(kl_parts, dim=0)
    all_alpha = torch.cat(alpha_parts, dim=0)

    den = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, torch.ones_like(all_kl))
    num = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, all_kl)
    unit_kl = num / den.masked_fill(den == 0, 1.0)

    alpha_grid = torch.zeros((num_w, bl), dtype=torch.float32, device=device)
    alpha_grid[w_idx, r_idx] = all_alpha
    surv = (alpha_grid * valid.float()).cumprod(dim=-1)
    exp_al = 1.0 + surv.sum(dim=-1)

    z = q_markov.new_zeros(num_w, dtype=torch.float32)
    return {
        "unit_loss": unit_kl,
        "unit_markov_loss": unit_kl.detach(),
        "unit_draft_loss": z,
        "unit_conf_loss": z,
        "alpha_markov": alpha_grid.detach(),
        "expected_accept_len": exp_al.detach(),
        "dreal_active_frac": torch.zeros((), dtype=torch.float32, device=device),
    }


def _resolve_parity_flags(cfg: Stage1TrainConfig) -> dict[str, Any]:
    master = bool(cfg.serving_parity_quantizers)
    nvfp4_gkv = master if cfg.parity_nvfp4_global_kv is None else bool(cfg.parity_nvfp4_global_kv)
    fp8_mk = master if cfg.parity_fp8_markov_head is None else bool(cfg.parity_fp8_markov_head)
    nvfp4_dh = master if cfg.parity_nvfp4_draft_head is None else bool(cfg.parity_nvfp4_draft_head)
    fp8_mkv = master if cfg.parity_fp8_main_kv is None else bool(cfg.parity_fp8_main_kv)
    w4a4_prob = float(cfg.parity_draft_head_w4a4_prob) if nvfp4_dh else 0.0
    return {
        "nvfp4_global_kv": nvfp4_gkv,
        "fp8_markov_head": fp8_mk,
        "nvfp4_draft_head": nvfp4_dh,
        "draft_head_w4a4_prob": w4a4_prob,
        "fp8_main_kv": fp8_mkv,
    }


def _compute_lr_multiplier(step: int, cfg: Stage1TrainConfig) -> float:
    total = max(1, int(cfg.max_steps))
    warmup = (
        int(cfg.warmup_steps)
        if int(cfg.warmup_steps) >= 0
        else max(1, int(round(float(cfg.warmup_frac) * total)))
    )
    if cfg.lr_schedule == "cosine":
        return cosine_warmup_lr(step, total, warmup, min_ratio=float(cfg.min_lr_ratio))
    decay_steps = max(0, int(round(float(cfg.decay_frac) * total)))
    return wsd_lr_multiplier(
        step,
        total,
        warmup,
        decay_steps,
        min_ratio=float(cfg.min_lr_ratio),
        decay_style=cfg.wsd_decay_style,
    )


# ---------------------------------------------------------------------------
# Legacy Sparse / Full-Vocab Losses (Retained for Matrix-B4 Ablation & Fallback)
# ---------------------------------------------------------------------------


def _compute_stage1_sparse_loss(
    q_draft: torch.Tensor,
    q_markov: torch.Tensor,
    t_ids: torch.Tensor,
    t_probs: torch.Tensor,
    targets: torch.Tensor,
    conf_logit: torch.Tensor,
    supervised: torch.Tensor,
    *,
    el_weight: float,
    ce_weight: float,
    ce_pos_decay: float,
    lambda_markov: float,
    lambda_conf: float,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Residual-bucket Stage 1 loss fallback when cached teacher provides top-K probabilities only."""
    num_w = supervised.shape[0]
    w_idx, r_idx = supervised.nonzero(as_tuple=True)
    if w_idx.numel() == 0:
        z = q_draft.new_zeros(num_w, dtype=torch.float32)
        return z, z, z, z

    sm = q_markov[w_idx, r_idx].float()
    ti = t_ids[w_idx, r_idx].long()
    tp = t_probs[w_idx, r_idx].float().detach()
    y = targets[w_idx, r_idx].long()
    cl = conf_logit[w_idx, r_idx].float()

    p_rem = (1.0 - tp.sum(dim=-1)).clamp_min(0.0)

    qm = torch.softmax(sm / temperature, dim=-1)
    qm_top = qm.gather(-1, ti)
    qm_rem = (1.0 - qm_top.sum(dim=-1)).clamp_min(0.0)
    accept = (torch.minimum(qm_top, tp).sum(dim=-1) + torch.minimum(qm_rem, p_rem)).clamp(0.0, 1.0)
    chance = torch.ones(supervised.shape, dtype=torch.float32, device=supervised.device)
    chance = chance.index_put((w_idx, r_idx), accept)
    expected = (chance.cumprod(dim=-1) * supervised.float()).sum(dim=-1)
    counts = supervised.sum(dim=-1)
    unit_el = (1.0 - expected / counts.clamp_min(1).float()) * (counts > 0).float()

    ce_m = F.cross_entropy(sm, y, reduction="none")
    ce_w = torch.exp(-ce_pos_decay * (r_idx.float() + 1.0))
    den_ce = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, ce_w)
    num_ce = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, ce_w * ce_m)
    unit_ce = num_ce / den_ce.masked_fill(den_ce == 0, 1.0)

    l1_m = (qm_top - tp).abs().sum(dim=-1) + (qm_rem - p_rem).abs()
    conf_target = (1.0 - 0.5 * l1_m).clamp(0.0, 1.0).detach()
    bce_c = F.binary_cross_entropy_with_logits(cl, conf_target, reduction="none")

    row_aux = lambda_markov * (0.9 * l1_m + 0.1 * ce_m) + lambda_conf * bce_c
    ones = torch.ones_like(row_aux)
    den_m = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, ones)
    unit_aux = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, row_aux)
    unit_aux = unit_aux / den_m.masked_fill(den_m == 0, 1.0)
    unit_l1 = torch.zeros(num_w, dtype=torch.float32, device=supervised.device).index_add(0, w_idx, l1_m)
    unit_l1 = unit_l1 / den_m.masked_fill(den_m == 0, 1.0)

    unit_loss = el_weight * unit_el + ce_weight * unit_ce + unit_aux
    return unit_loss, unit_el, unit_l1, unit_ce


def compute_stage1_window_loss(
    q_draft: torch.Tensor,
    q_markov: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    conf_logit: torch.Tensor,
    valid: torch.Tensor,
    *,
    el_weight: float = 2.7,
    ce_weight: float = 0.3,
    ce_pos_decay: float = 0.043,
    lambda_markov: float = 0.5,
    lambda_conf: float = 0.5,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Legacy full-vocab L1+CE Stage 1 loss retained strictly for Matrix-B4 baseline ablation.

    Returns `(unit_loss [W], unit_el [W], unit_markov_l1 [W], unit_ce [W], accepted [W])`.
    """
    num_w, block_len, _ = q_draft.shape
    device = q_draft.device
    with torch.no_grad():
        proposals = q_markov.argmax(dim=-1)
        accepted = ((proposals == targets) & valid).long().cumprod(dim=-1).sum(dim=-1)
        row_idx = torch.arange(block_len, device=device)
        supervised = (row_idx[None, :] <= accepted[:, None]) & valid

    unit_base, unit_el, _, unit_ce = solospec_window_el_ce_loss(
        q_markov,
        teacher_logits,
        targets,
        supervised,
        el_weight=el_weight,
        ce_weight=ce_weight,
        ce_pos_decay=ce_pos_decay,
        temperature=temperature,
    )

    w_idx, r_idx = supervised.nonzero(as_tuple=True)
    if w_idx.numel() == 0:
        z = q_draft.new_zeros(num_w, dtype=torch.float32)
        return unit_base, unit_el, z, unit_ce, accepted

    l1_m, ce_m = dspark_l1_ce_chunked(
        q_markov[w_idx, r_idx],
        teacher_logits[w_idx, r_idx],
        targets[w_idx, r_idx],
        teacher_is_probs=False,
    )
    row_mk = lambda_markov * (0.9 * l1_m + 0.1 * ce_m)
    ones = torch.ones_like(row_mk)
    den = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, ones)
    unit_aux = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, row_mk)
    unit_aux = unit_aux / den.masked_fill(den == 0, 1.0)
    unit_l1 = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, l1_m)
    unit_l1 = unit_l1 / den.masked_fill(den == 0, 1.0)

    # Unconditional confidence calibration across all valid rows (prevents deep-depth bias).
    if float(lambda_conf) > 0.0:
        vw_idx, vr_idx = valid.nonzero(as_tuple=True)
        if vw_idx.numel() > 0:
            with torch.no_grad():
                l1_all, _ = dspark_l1_ce_chunked(
                    q_markov[vw_idx, vr_idx],
                    teacher_logits[vw_idx, vr_idx],
                    targets[vw_idx, vr_idx],
                    teacher_is_probs=False,
                )
                conf_target = (1.0 - 0.5 * l1_all).clamp(0.0, 1.0)
            bce_c = F.binary_cross_entropy_with_logits(
                conf_logit[vw_idx, vr_idx].float(), conf_target, reduction="none"
            )
            v_ones = torch.ones_like(bce_c)
            v_den = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, vw_idx, v_ones)
            unit_conf = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, vw_idx, bce_c)
            unit_conf = unit_conf / v_den.masked_fill(v_den == 0, 1.0)
            unit_aux = unit_aux + float(lambda_conf) * unit_conf
    return unit_base + unit_aux, unit_el, unit_l1, unit_ce, accepted


def _build_main_hidden_windows(
    main_hidden_full: torch.Tensor,
    anchors: torch.Tensor,
    sequence: torch.Tensor,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice `[W, P_win, 15360]` sliding-window prefix taps `[max(0, anchor - W), anchor)`."""
    device = anchors.device
    seq_len = main_hidden_full.shape[1]
    p_win = min(window_size, seq_len)
    offsets = torch.arange(-p_win, 0, device=device)
    main_pos = anchors[:, None] + offsets[None, :]
    main_valid = (main_pos >= 0) & (main_pos < seq_len)
    safe_pos = main_pos.clamp(0, seq_len - 1)
    main_win = main_hidden_full[sequence[:, None], safe_pos]
    return main_win, main_pos, main_valid


def _make_dspark_block_embeds(
    model: DSV41Model,
    pending_ids: torch.Tensor,
    block_len: int,
    noise_id: int,
    carry: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """Build `[W, block_len, dim]` block embeddings (row 0 = pending; rows 1.. = noise or soft carry)."""
    ids = pending_ids.new_full((pending_ids.shape[0], block_len), noise_id)
    ids[:, 0] = pending_ids
    embeds = model.embed(ids)
    if carry is not None:
        c_ids, c_probs, c_use = carry
        soft = model.soft_embed(c_ids, c_probs)
        embeds = torch.where(c_use.unsqueeze(-1), soft, embeds)
    return embeds


def _next_carry_from_logits(
    teacher_logits: torch.Tensor,
    anchors: torch.Tensor,
    committed: torch.Tensor,
    last_pos: torch.Tensor,
    *,
    block_len: int,
    carry_topk: int,
    noise_id: int,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Advance anchors by `committed` and build top-k soft Prediction Carry for the next pass."""
    device = anchors.device
    k_top = min(carry_topk, teacher_logits.shape[-1])
    top_l, top_ids = (teacher_logits.detach().float() / temperature).topk(k_top, dim=-1)
    top_p = F.softmax(top_l, dim=-1) * (top_ids != noise_id).float()
    top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    next_anchors = anchors + committed
    j = torch.arange(block_len, device=device)
    src = committed[:, None] + j[None, :] - 1
    use = (j[None, :] >= 1) & (src >= 0) & (src < block_len) & ((next_anchors[:, None] + j[None, :]) <= last_pos[:, None])
    src_clamped = src.clamp(0, block_len - 1)
    has_non_noise = (top_ids != noise_id).any(dim=-1).gather(1, src_clamped)
    use = use & has_non_noise
    src_exp = src_clamped.unsqueeze(-1).expand(-1, -1, k_top)
    carry = (top_ids.gather(1, src_exp), top_p.gather(1, src_exp), use)
    return next_anchors, carry


def _model_has_router_kl_snapshots(model: DSV41Model) -> bool:
    for blk in model.mtp:
        gate = getattr(blk.ffn, "gate", None)
        if gate is not None and getattr(gate, "_base_weight", None) is not None and bool(getattr(gate, "_track_router_kl", False)):
            return True
    return False


def _compute_pass_loss_and_stats(
    q_draft: torch.Tensor,
    q_markov: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    targets: torch.Tensor,
    conf_logit: torch.Tensor,
    valid: torch.Tensor,
    cfg: Stage1TrainConfig,
    *,
    noise_id: int = 128799,
    is_t1_mask: torch.Tensor | None = None,
    top_i: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Dispatch v3 `localspark_v3_distill_loss`, legacy `legacy_l1_ce`, or sparse top-K fallback."""
    if teacher_logits is None:
        assert top_i is not None and top_p is not None, "Missing both teacher_hidden and teacher_topk_ids"
        device = q_draft.device
        bl = q_draft.shape[1]
        with torch.no_grad():
            proposals = q_markov.argmax(dim=-1)
            accepted = ((proposals == targets) & valid).long().cumprod(dim=-1).sum(dim=-1)
            row_idx = torch.arange(bl, device=device)
            supervised = (row_idx[None, :] <= accepted[:, None]) & valid
        unit_loss, unit_el, unit_l1, unit_ce = _compute_stage1_sparse_loss(
            q_draft,
            q_markov,
            top_i,
            top_p,
            targets,
            conf_logit,
            supervised,
            el_weight=cfg.el_weight,
            ce_weight=cfg.ce_weight,
            ce_pos_decay=cfg.ce_pos_decay,
            lambda_markov=cfg.lambda_markov,
            lambda_conf=cfg.lambda_conf,
            temperature=cfg.temperature,
        )
        return {
            "unit_loss": unit_loss,
            "unit_markov_loss": unit_el,
            "unit_draft_loss": unit_l1,
            "unit_conf_loss": unit_ce,
            "expected_accept_len": (1.0 + accepted.float()).detach(),
            "greedy_accepted": accepted.detach(),
            "dreal_active_frac": torch.zeros((), dtype=torch.float32, device=device),
        }

    if cfg.loss_type == "forward_kl":
        fkl_out = compute_exact_forward_kl_loss(
            q_markov,
            teacher_logits,
            valid,
            noise_id=int(noise_id),
            temperature=cfg.temperature,
        )
        with torch.no_grad():
            proposals = q_markov.argmax(dim=-1)
            greedy_acc = ((proposals == targets) & valid).long().cumprod(dim=-1).sum(dim=-1)
        fkl_out["greedy_accepted"] = greedy_acc
        return fkl_out

    if cfg.loss_type == "legacy_l1_ce":
        unit_loss, unit_el, unit_l1, unit_ce, accepted = compute_stage1_window_loss(
            q_draft,
            q_markov,
            teacher_logits,
            targets,
            conf_logit,
            valid,
            el_weight=cfg.el_weight,
            ce_weight=cfg.ce_weight,
            ce_pos_decay=cfg.ce_pos_decay,
            lambda_markov=cfg.lambda_markov,
            lambda_conf=cfg.lambda_conf,
            temperature=cfg.temperature,
        )
        return {
            "unit_loss": unit_loss,
            "unit_markov_loss": unit_el,
            "unit_draft_loss": unit_l1,
            "unit_conf_loss": unit_ce,
            "expected_accept_len": (1.0 + accepted.float()).detach(),
            "greedy_accepted": accepted.detach(),
            "dreal_active_frac": torch.zeros((), dtype=torch.float32, device=q_draft.device),
        }

    v3_out = localspark_v3_distill_loss(
        q_markov,
        q_draft,
        teacher_logits,
        valid,
        targets=targets,
        conf_logits=conf_logit,
        is_t1_mask=is_t1_mask,
        loss_type=cfg.loss_type,
        temperature=cfg.temperature,
        lk_eta=cfg.lk_eta,
        lk_lambda=cfg.lk_lambda,
        beta_base=cfg.beta_base,
        lambda_conf=cfg.lambda_conf,
        enable_dreal=(cfg.enable_dreal or cfg.loss_type == "dreal_lk"),
        dreal_weight=cfg.dreal_weight,
        use_checkpointing=cfg.use_checkpointing,
    )
    with torch.no_grad():
        proposals = q_markov.argmax(dim=-1)
        greedy_acc = ((proposals == targets) & valid).long().cumprod(dim=-1).sum(dim=-1)
    v3_out["greedy_accepted"] = greedy_acc
    return v3_out


def stage1_live_forward_step(
    model: DSV41Model,
    batch: dict[str, torch.Tensor],
    cfg: Stage1TrainConfig,
    *,
    backward_per_pass: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run live frozen 40-layer backbone + `mtp.0..2` SoloDSpark loss on one microbatch."""
    device = model.mesh.device
    input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
    anchors_2d = batch["anchors"].to(device, non_blocking=(device.type == "cuda"))
    lengths = batch["lengths"].to(device, non_blocking=(device.type == "cuda"))
    rec_temps = batch.get("record_temperature")
    if rec_temps is not None:
        rec_temps = rec_temps.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))

    win_mask = anchors_2d >= 0
    anchors = anchors_2d[win_mask]
    sequence = win_mask.nonzero(as_tuple=False)[:, 0]

    with torch.no_grad():
        cache: PrefixCache = model.clean_prefix_pass(input_ids, capture_only=(cfg.passes == 1))
        main_hidden_full = torch.cat(cache.target_taps, dim=-1)

    noise_id = model.cfg.dspark_noise_token_id
    vocab_size = model.cfg.vocab_size
    noise_col = torch.arange(vocab_size, device=device) == noise_id
    bl = cfg.block_len
    use_router_kl = float(cfg.router_kl_weight) > 0.0 and _model_has_router_kl_snapshots(model)

    set_module_lora_enabled(model, True)
    total_loss: torch.Tensor | None = None
    loss_sum_val = 0.0
    total_units = 0.0
    sum_mk = 0.0
    sum_dr = 0.0
    sum_conf = 0.0
    sum_acc = 0.0
    sum_rkl = 0.0
    sum_dreal = 0.0

    carry = None
    cur_anchors = anchors
    cur_seq = sequence

    for p in range(cfg.passes):
        seq_len = lengths[cur_seq]
        last_pos = seq_len - 1
        rel_k = torch.arange(bl, device=device)
        block_pos = cur_anchors[:, None] + rel_k[None, :]
        target_pos = block_pos + 1
        valid = target_pos <= last_pos[:, None]
        if not bool(valid.any()):
            break

        safe_prev = block_pos.clamp_max(last_pos[:, None])
        safe_tgt = target_pos.clamp_max(last_pos[:, None])
        prev_tokens = input_ids[cur_seq[:, None], safe_prev]
        targets = input_ids[cur_seq[:, None], safe_tgt]
        is_t1_mask = (
            (rec_temps[cur_seq] - 1.0).abs() < 1e-3
            if rec_temps is not None
            else None
        )

        with torch.no_grad():
            teacher_hidden = cache.hidden[cur_seq[:, None], safe_prev]
            teacher_logits = model.head(teacher_hidden)

        main_win, main_pos, main_valid = _build_main_hidden_windows(
            main_hidden_full, cur_anchors, cur_seq, model.cfg.window_size
        )
        global_kv = global_kv_valid = None
        if model.get_global_kv_tap()[0] is not None:
            global_kv, global_kv_valid = model.gather_mtp_global_kv(
                cache, cur_anchors, cur_seq, index_policy=cfg.global_kv_index_policy
            )
        block_embeds = _make_dspark_block_embeds(model, prev_tokens[:, 0], bl, noise_id, carry)

        mtp_out = model.forward_dspark_mtp(
            main_win,
            main_pos,
            main_valid,
            block_embeds,
            block_pos,
            valid,
            global_kv=global_kv,
            global_kv_valid=global_kv_valid,
            prefix_lens=cur_anchors,
            use_checkpointing=cfg.use_checkpointing,
            return_router_kl=use_router_kl,
        )
        if use_router_kl:
            pre_norm_h, normed_h, router_kl = mtp_out  # type: ignore[misc]
        else:
            pre_norm_h, normed_h = mtp_out  # type: ignore[misc]
            router_kl = None

        q_draft = model.compute_draft_logits(normed_h).masked_fill(noise_col, -1e4)
        markov_bias, markov_embed = model.mtp[-1].markov_head(prev_tokens)
        q_markov = (q_draft + markov_bias).masked_fill(noise_col, -1e4)
        conf_logit = model.mtp[-1].confidence_head(pre_norm_h, markov_embed)

        out = _compute_pass_loss_and_stats(
            q_draft,
            q_markov,
            teacher_logits,
            targets,
            conf_logit,
            valid,
            cfg,
            noise_id=noise_id,
            is_t1_mask=is_t1_mask,
        )
        w_active = valid.any(dim=-1)
        active_f = w_active.float()
        n_u_t = active_f.sum()
        pass_loss = (out["unit_loss"] * active_f).sum()
        if router_kl is not None:
            pass_loss = pass_loss + float(cfg.router_kl_weight) * router_kl * n_u_t
            sum_rkl += float((router_kl.detach() * n_u_t).item())

        loss_sum_val += float(pass_loss.detach().item())
        n_u = float(n_u_t.item())
        total_units += n_u
        sum_mk += float((out["unit_markov_loss"].detach() * active_f).sum().item())
        sum_dr += float((out["unit_draft_loss"].detach() * active_f).sum().item())
        sum_conf += float((out["unit_conf_loss"].detach() * active_f).sum().item())
        sum_acc += float(((out["expected_accept_len"] - 1.0) * active_f).sum().item())
        sum_dreal += float(out["dreal_active_frac"].item()) * n_u
        greedy_accepted = out["greedy_accepted"]

        if backward_per_pass:
            if pass_loss.requires_grad:
                pass_loss.backward()
            del pass_loss, out, q_draft, q_markov, pre_norm_h, normed_h, markov_bias, markov_embed, conf_logit
        else:
            total_loss = pass_loss if total_loss is None else (total_loss + pass_loss)

        if p == cfg.passes - 1:
            break

        committed = greedy_accepted + 1
        keep = (seq_len - cur_anchors - committed) >= cfg.min_remaining
        if not bool(keep.any()):
            break
        next_anchors, next_carry = _next_carry_from_logits(
            teacher_logits,
            cur_anchors,
            committed,
            last_pos,
            block_len=bl,
            carry_topk=cfg.carry_topk,
            noise_id=noise_id,
            temperature=cfg.temperature,
        )
        idx = keep.nonzero(as_tuple=False).squeeze(-1)
        cur_anchors = next_anchors[idx]
        cur_seq = cur_seq[idx]
        carry = tuple(c[idx] for c in next_carry)

    if backward_per_pass:
        ret_loss = torch.tensor(loss_sum_val, dtype=torch.float32, device=device)
    elif total_loss is None:
        ret_loss = sum(p.sum() * 0.0 for p in model.parameters() if p.requires_grad)
    else:
        ret_loss = total_loss
    return ret_loss, {
        "units": total_units,
        "loss_sum": loss_sum_val,
        "el_sum": sum_mk,
        "l1_sum": sum_dr,
        "ce_sum": sum_conf,
        "acc_sum": sum_acc,
        "router_kl_sum": sum_rkl,
        "dreal_sum": sum_dreal,
    }


# ---------------------------------------------------------------------------
# Cached-Tap Capture (`--mode capture_taps`) & DP8 Cached Trainer (`--mode cached_dp8`)
# ---------------------------------------------------------------------------

_FP8_E4M3_MAX = 448.0


def _resolve_tap_fp8_group_size(dim: int, group_size: int) -> int:
    """Resolve effective quantization group size dividing `dim` (largest power-of-2 `<= group_size`, or 1 group if odd)."""
    if group_size <= 0 or dim <= 0:
        return max(dim, 1)
    if dim % group_size == 0:
        return group_size
    g = 1 << (min(dim, group_size).bit_length() - 1)
    while g > 1:
        if dim % g == 0:
            return g
        g >>= 1
    return dim


def _quantize_tap_fp8(t: torch.Tensor, *, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group symmetric FP8-E4M3 quantization for cached tap tensors (`[..., D]`)."""
    f = t.float()
    dim = f.shape[-1]
    eff_g = _resolve_tap_fp8_group_size(dim, int(group_size))
    num_groups = dim // eff_g
    fg = f.reshape(*f.shape[:-1], num_groups, eff_g)
    scale = (fg.abs().amax(dim=-1) / _FP8_E4M3_MAX).clamp_min(1e-12)
    q = (fg / scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.reshape_as(f).contiguous(), scale.to(torch.float32).contiguous()


def _dequantize_tap_fp8(q: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize legacy per-token (`[..., 1]`) or per-group (`[..., num_groups]`) FP8-E4M3 taps."""
    num_groups = scale.shape[-1]
    if num_groups == 1:
        return (q.to(torch.float32) * scale.to(torch.float32)).to(dtype=dtype)
    dim = q.shape[-1]
    if dim % num_groups != 0:
        raise ValueError(f"FP8 tap last dim {dim} is not divisible by scale group count {num_groups}")
    g = dim // num_groups
    qg = q.to(torch.float32).reshape(*q.shape[:-1], num_groups, g)
    return (qg * scale.to(torch.float32).unsqueeze(-1)).reshape_as(q).to(dtype=dtype)


def _pad_tap_dim1(t: torch.Tensor, pad_n: int, *, left: bool, fill_value: float | bool = 0) -> torch.Tensor:
    if pad_n <= 0:
        return t
    is_fp8 = hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn
    work = t.view(torch.uint8) if is_fp8 else t
    val: float | bool = 0 if is_fp8 else fill_value
    if work.ndim == 2:
        pad_spec = (pad_n, 0) if left else (0, pad_n)
    elif work.ndim == 3:
        pad_spec = (0, 0, pad_n, 0) if left else (0, 0, 0, pad_n)
    else:
        raise ValueError(f"Unsupported tap tensor rank {work.ndim} for dim-1 pad")
    out = F.pad(work, pad_spec, value=val)
    return out.view(torch.float8_e4m3fn) if is_fp8 else out


def compute_sublinear_window_weights(
    anchor_positions: np.ndarray,
    num_windows: np.ndarray,
    weight_mult: np.ndarray | None = None,
    *,
    alpha: float = 0.5,
    max_len_cap: float = 4096.0,
    record_total_len: np.ndarray | None = None,
    record_tier: np.ndarray | None = None,
    record_temperature: np.ndarray | None = None,
    long_16k_weight_mult: float = 4.0,
    tool_tier_weight_mult: float = 1.5,
    off_policy_short_mult: float = 1.0,
    long_min_len: int = 16384,
) -> np.ndarray:
    """Compute sublinear per-window sampling weights `mult * stratum_mult * min(L_i, 4096)^alpha / n_win_i`.

    When `record_total_len`, `record_tier`, and/or `record_temperature` are provided, scales each
    record's base `record_weight_mult` by `long_16k_weight_mult` when `record_total_len >= long_min_len`,
    by `tool_tier_weight_mult` when `record_tier == 1` and `< long_min_len`, and by
    `off_policy_short_mult` for `< long_min_len` windows with `|record_temperature - 1.0| >= 1e-3`.
    """
    l_eff = np.minimum(np.maximum(anchor_positions.astype(np.float64), 1.0), float(max_len_cap))
    n_win = np.maximum(num_windows.astype(np.float64), 1.0)
    mult = np.ones_like(l_eff, dtype=np.float64) if weight_mult is None else np.maximum(weight_mult.astype(np.float64), 0.0)
    tot = (
        record_total_len.astype(np.int64)
        if record_total_len is not None
        else np.zeros_like(l_eff, dtype=np.int64)
    )
    is_long = tot >= int(long_min_len)
    if record_total_len is not None or record_tier is not None:
        stratum = np.ones_like(l_eff, dtype=np.float64)
        if float(long_16k_weight_mult) != 1.0:
            stratum = np.where(is_long, float(long_16k_weight_mult), stratum)
        if record_tier is not None and float(tool_tier_weight_mult) != 1.0:
            is_tool_short = (record_tier.astype(np.int64) == 1) & (~is_long)
            stratum = np.where(is_tool_short, float(tool_tier_weight_mult), stratum)
        mult = mult * stratum
    if record_temperature is not None and float(off_policy_short_mult) != 1.0:
        is_offpol_short = (~is_long) & (np.abs(record_temperature.astype(np.float64) - 1.0) >= 1e-3)
        mult = np.where(is_offpol_short, mult * max(0.0, float(off_policy_short_mult)), mult)
    return (mult * np.power(l_eff, float(alpha))) / n_win


def _shard_stratum_weights(
    shard_path: Path,
    *,
    length_weight_alpha: float,
    tool_tier_weight_mult: float,
    off_policy_short_mult: float,
    long_min_len: int = 16384,
) -> tuple[int, float, float, float]:
    """Return `(num_windows, w_short_t1, w_short_offpol, w_long_base)` with `long_16k_weight_mult=1.0`."""
    meta_path = shard_path.with_suffix(".meta.json")
    if meta_path.is_file() and float(off_policy_short_mult) == 0.0:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            tier2 = int((meta.get("tier_counts") or {}).get("2", 0))
            long_cnt = (
                int(meta.get("long_16k_window_count", 0))
                if int(long_min_len) >= 16384
                else int(meta.get("long_8k_window_count", -1))
            )
            if (
                meta.get("has_v3_metadata", False)
                and int(meta.get("t1_window_count", 1)) == 0
                and long_cnt == 0
                and tier2 == 0
            ):
                return int(meta["num_windows"]), 0.0, 0.0, 0.0
        except Exception:
            pass
    sh = torch.load(str(shard_path), map_location="cpu", weights_only=True, mmap=True)
    n = int(sh["prev_tokens"].shape[0])
    if "record_anchor_positions" in sh and "record_num_windows" in sh:
        wm = sh["record_weight_mult"].detach().cpu().numpy() if "record_weight_mult" in sh else None
        tot_np = sh["record_total_len"].detach().cpu().numpy() if "record_total_len" in sh else np.zeros(n, dtype=np.int64)
        tier_np = sh["record_tier"].detach().cpu().numpy() if "record_tier" in sh else None
        temp_np = sh["record_temperature"].detach().cpu().numpy() if "record_temperature" in sh else None
        w = compute_sublinear_window_weights(
            sh["record_anchor_positions"].detach().cpu().numpy(),
            sh["record_num_windows"].detach().cpu().numpy(),
            wm,
            alpha=float(length_weight_alpha),
            record_total_len=tot_np,
            record_tier=tier_np,
            record_temperature=temp_np,
            long_16k_weight_mult=1.0,
            tool_tier_weight_mult=float(tool_tier_weight_mult),
            off_policy_short_mult=float(off_policy_short_mult),
            long_min_len=long_min_len,
        )
        is_long = tot_np >= int(long_min_len)
        is_t1 = (np.abs(temp_np.astype(np.float64) - 1.0) < 1e-3) if temp_np is not None else np.ones(n, dtype=bool)
        w_long = float(w[is_long].sum())
        w_st1 = float(w[(~is_long) & is_t1].sum())
        w_soff = float(w[(~is_long) & (~is_t1)].sum())
    else:
        w_st1, w_soff, w_long = float(n), 0.0, 0.0
    del sh
    return n, w_st1, w_soff, w_long


def _alpha_key(alpha: float) -> str:
    return f"{float(alpha):.4g}"


def _shard_meta_info(
    shard_path: Path,
    *,
    length_weight_alpha: float | None = None,
    long_16k_weight_mult: float = 4.0,
    tool_tier_weight_mult: float = 1.5,
) -> tuple[int, float | None]:
    """Return `(num_windows, total_weight_or_none)` from `.meta.json` or mmap fallback."""
    meta_path = shard_path.with_suffix(".meta.json")
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "num_windows" in meta:
                n = int(meta["num_windows"])
                if length_weight_alpha is not None:
                    by_alpha = meta.get("total_weight_by_alpha")
                    wp = meta.get("weight_policy")
                    ak = _alpha_key(length_weight_alpha)
                    tier2_cnt = int((meta.get("tier_counts") or {}).get("2", 0))
                    long_matches = (
                        (int(meta.get("long_16k_window_count", 0)) == 0 and tier2_cnt == 0)
                        or abs(float(wp.get("long_16k_weight_mult", 1.0)) - float(long_16k_weight_mult)) < 1e-6
                    )
                    policy_matches = (
                        isinstance(wp, dict)
                        and long_matches
                        and abs(float(wp.get("tool_tier_weight_mult", 1.0)) - float(tool_tier_weight_mult)) < 1e-6
                    )
                    if isinstance(by_alpha, dict) and ak in by_alpha and policy_matches:
                        return n, float(by_alpha[ak])
                    if not meta.get("has_v3_metadata", False) and "total_weight" in meta and meta.get("has_anchor_weight", True):
                        if abs(float(length_weight_alpha) - 1.0) < 1e-6:
                            return n, float(meta["total_weight"])
                        # Fall through to mmap calculation for custom alpha on v3 or legacy shards.
                    elif not meta.get("has_anchor_weight", False):
                        return n, None
                else:
                    if "total_weight" in meta and meta.get("has_anchor_weight", True):
                        return n, float(meta["total_weight"])
                    return n, None
        except Exception:
            pass
    sh = torch.load(str(shard_path), map_location="cpu", weights_only=True, mmap=True)
    n = int(sh["prev_tokens"].shape[0])
    if length_weight_alpha is not None and "record_anchor_positions" in sh and "record_num_windows" in sh:
        wm = sh["record_weight_mult"].detach().cpu().numpy() if "record_weight_mult" in sh else None
        tot_np = sh["record_total_len"].detach().cpu().numpy() if "record_total_len" in sh else None
        tier_np = sh["record_tier"].detach().cpu().numpy() if "record_tier" in sh else None
        w = compute_sublinear_window_weights(
            sh["record_anchor_positions"].detach().cpu().numpy(),
            sh["record_num_windows"].detach().cpu().numpy(),
            wm,
            alpha=float(length_weight_alpha),
            record_total_len=tot_np,
            record_tier=tier_np,
            long_16k_weight_mult=float(long_16k_weight_mult),
            tool_tier_weight_mult=float(tool_tier_weight_mult),
        )
        tw: float | None = float(w.sum())
    elif "anchor_weight" in sh:
        aw = sh["anchor_weight"].detach().cpu().numpy().astype(np.float64)
        if length_weight_alpha is not None and abs(float(length_weight_alpha) - 1.0) > 1e-6:
            tw = float(np.power(np.maximum(aw, 1e-12), float(length_weight_alpha)).sum())
        else:
            tw = float(aw.sum())
    else:
        tw = None
    del sh
    return n, tw


def _shard_window_count(shard_path: Path) -> int:
    return _shard_meta_info(shard_path)[0]


def _allocate_capture_windows(
    anchor_positions: np.ndarray,
    indices: list[int],
    *,
    target_mean: int,
    min_w: int,
    max_w: int,
) -> dict[int, int]:
    """Allocate per-record capture window counts proportional to `anchor_positions` clamped to `[min_w, max_w]`."""
    if not indices:
        return {}
    a = anchor_positions[indices].astype(np.float64)
    eff_max = max(1, int(target_mean), int(max_w))
    eff_min = max(1, min(int(min_w), int(target_mean)))
    upper = np.maximum(1, np.minimum(eff_max, a.astype(np.int64)))
    lower = np.minimum(eff_min, upper)
    target_total = float(target_mean) * float(len(indices))

    if float(upper.sum()) <= target_total:
        counts = upper
    elif float(lower.sum()) >= target_total:
        counts = lower
    else:
        pos_a = a[a > 0]
        min_pos = float(pos_a.min()) if pos_a.size > 0 else 1.0
        lo = 0.0
        hi = float(eff_max) / max(min_pos, 1.0)
        best_counts = lower
        best_err = abs(float(lower.sum()) - target_total)
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            cand = np.clip(np.rint(mid * a).astype(np.int64), lower, upper)
            s = float(cand.sum())
            err = abs(s - target_total)
            if err < best_err:
                best_err = err
                best_counts = cand
            if s < target_total:
                lo = mid
            else:
                hi = mid
        counts = best_counts
    return {int(idx): int(c) for idx, c in zip(indices, counts.tolist())}


def _load_corpus_capture_metadata(
    corpus_path: str | Path,
    *,
    expected_len: int,
    min_remaining: int,
    max_completion_tokens: int | None,
    forbidden_completion_ids: tuple[int, ...],
    long_threshold: int,
) -> dict[str, Any] | None:
    """Read optional `dataset_v3` metadata (`window_budget`, `domain`, `record_temperature`, `tier`, `record_weight_mult`)."""
    if not corpus_path:
        return None
    path = Path(corpus_path)
    if not path.exists():
        return None
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        return None

    forbid = set(forbidden_completion_ids)
    window_budgets: list[int] = []
    temperatures: list[float] = []
    weight_mults: list[float] = []
    tiers: list[int] = []
    domains: list[str] = []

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
                    continue
                tot_l = len(p_ids) + len(c_ids)
                wb = row.get("window_budget")
                window_budgets.append(int(wb) if wb is not None and int(wb) > 0 else 0)
                temperatures.append(float(row.get("record_temperature", row.get("temperature", 1.0))))
                weight_mults.append(float(row.get("record_weight_mult", 1.0)))
                raw_tier = row.get("tier")
                if isinstance(raw_tier, int):
                    t_id = raw_tier
                elif isinstance(raw_tier, str) and (
                    "long" in raw_tier.lower() or "swe" in raw_tier.lower() or tot_l >= 16384
                ):
                    t_id = 2
                elif isinstance(raw_tier, str) and ("tool" in raw_tier.lower() or "agent" in raw_tier.lower()):
                    t_id = 1
                elif tot_l >= long_threshold:
                    t_id = 2
                elif bool(row.get("has_tools", False)):
                    t_id = 1
                else:
                    t_id = 0
                tiers.append(t_id)
                domains.append(str(row.get("domain") or row.get("source_pool") or "unknown"))

    if len(window_budgets) != expected_len:
        return None
    domain_vocab = sorted(set(domains))
    dom_to_id = {d: i for i, d in enumerate(domain_vocab)}
    return {
        "window_budgets": np.array(window_budgets, dtype=np.int32),
        "temperatures": np.array(temperatures, dtype=np.float32),
        "weight_mults": np.array(weight_mults, dtype=np.float32),
        "tiers": np.array(tiers, dtype=np.uint8),
        "domain_ids": np.array([dom_to_id[d] for d in domains], dtype=np.int16),
        "domain_vocab": domain_vocab,
    }


def _allocate_tiered_capture_windows(
    dataset: SoloSpecCorpusDataset,
    indices: list[int],
    cfg: Stage1TrainConfig,
    *,
    tiers: np.ndarray,
    window_budgets: np.ndarray | None = None,
) -> dict[int, int]:
    """Resolve per-record window counts honoring legacy overrides, explicit `window_budget`, and dynamic tiers."""
    explicit_override = (
        cfg.capture_windows_per_seq
        if cfg.capture_windows_per_seq is not None
        else cfg.windows_per_seq
    )
    if explicit_override is not None:
        if cfg.capture_length_weighted:
            return _allocate_capture_windows(
                dataset.anchor_positions,
                indices,
                target_mean=int(explicit_override),
                min_w=int(cfg.capture_min_windows),
                max_w=int(cfg.capture_max_windows),
            )
        return {
            int(idx): max(1, min(int(explicit_override), int(dataset.anchor_positions[idx])))
            for idx in indices
        }

    alloc: dict[int, int] = {}
    tier0_idx: list[int] = []
    tier1_idx: list[int] = []
    tier2_idx: list[int] = []
    bl = max(1, int(cfg.block_len))
    for idx in indices:
        anc_n = max(1, int(dataset.anchor_positions[idx]))
        overlap_cap = anc_n if anc_n <= 8 else max(8, anc_n // bl)
        wb = int(window_budgets[idx]) if window_budgets is not None else 0
        if wb > 0:
            alloc[int(idx)] = max(1, min(wb, anc_n, overlap_cap))
            continue
        tot_l = int(dataset.prompt_lens[idx]) + int(dataset.comp_lens[idx])
        t_id = int(tiers[idx])
        if t_id >= 2 or tot_l >= int(cfg.capture_long_threshold):
            tier2_idx.append(idx)
        elif t_id == 1:
            tier1_idx.append(idx)
        else:
            tier0_idx.append(idx)

    # Long-context sequences (>= capture_long_threshold or tier 2): stratified 64 windows/seq capped by block_len capacity.
    for idx in tier2_idx:
        anc_n = max(1, int(dataset.anchor_positions[idx]))
        overlap_cap = anc_n if anc_n <= 8 else max(8, anc_n // bl)
        alloc[int(idx)] = max(1, min(int(cfg.capture_windows_long), anc_n, overlap_cap))

    if tier1_idx:
        if cfg.capture_length_weighted:
            alloc.update(
                _allocate_capture_windows(
                    dataset.anchor_positions,
                    tier1_idx,
                    target_mean=int(cfg.capture_windows_tool),
                    min_w=max(int(cfg.capture_min_windows), 4),
                    max_w=max(int(cfg.capture_max_windows), int(cfg.capture_windows_tool) * 2),
                )
            )
        else:
            for idx in tier1_idx:
                alloc[int(idx)] = max(1, min(int(cfg.capture_windows_tool), int(dataset.anchor_positions[idx])))

    if tier0_idx:
        if cfg.capture_length_weighted:
            alloc.update(
                _allocate_capture_windows(
                    dataset.anchor_positions,
                    tier0_idx,
                    target_mean=int(cfg.capture_windows_short),
                    min_w=int(cfg.capture_min_windows),
                    max_w=max(int(cfg.capture_max_windows), int(cfg.capture_windows_short) * 2),
                )
            )
        else:
            for idx in tier0_idx:
                alloc[int(idx)] = max(1, min(int(cfg.capture_windows_short), int(dataset.anchor_positions[idx])))
    return alloc


def _systematic_weighted_indices(
    valid_ids: np.ndarray,
    cdf: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stratified systematic weighted draws with exact marginal expectation `n_draws * p_i`, randomly permuted."""
    u = float(rng.random())
    pts = (u + np.arange(n_draws, dtype=np.float64)) / float(n_draws)
    pts = np.minimum(pts, np.nextafter(1.0, 0.0))
    pos = np.searchsorted(cdf, pts, side="right")
    np.clip(pos, 0, len(valid_ids) - 1, out=pos)
    return rng.permutation(valid_ids[pos])


def find_distant_4gram_copy_anchors(
    prompt_ids: list[int],
    completion_ids: list[int],
    *,
    min_remaining: int = 2,
    min_back_dist: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Find exact completion anchors `a` where `[a+1..a+4]` matches a 4-gram in `[0..a-min_back_dist]`.

    Returns `(hit_anchors_abs, hit_source_pos_abs)` where `hit_source_pos_abs` is the earliest
    start position `j` of the matching 4-gram (`ids[j : j+4] == ids[a+1 : a+5]`).
    """
    plen = len(prompt_ids)
    clen = len(completion_ids)
    positions = max(clen - int(min_remaining) + 1, 0)
    if positions <= 0 or clen < 5 or plen + clen <= int(min_back_dist) + 4:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    arr = np.asarray(prompt_ids + completion_ids, dtype=np.int64)
    n_tok = int(arr.shape[0])
    n_grams = n_tok - 3
    u = arr.astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (
            u[:-3] * np.uint64(0x9E3779B97F4A7C15)
            ^ u[1:-2] * np.uint64(0xBF58476D1CE4E5B9)
            ^ u[2:-1] * np.uint64(0x94D049BB133111EB)
            ^ u[3:] * np.uint64(0xD6E8FEB86659FD93)
        )
    order = np.argsort(h, kind="mergesort")
    h_s = h[order]
    is_new = np.empty(n_grams, dtype=np.bool_)
    is_new[0] = True
    is_new[1:] = h_s[1:] != h_s[:-1]
    uniq_h = h_s[is_new]
    first_idx = order[is_new]

    max_anc = min(plen + positions - 1, n_tok - 5)
    if max_anc < plen:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    c_anchors = np.arange(plen, max_anc + 1, dtype=np.int64)
    q_starts = c_anchors + 1
    pos_in_u = np.searchsorted(uniq_h, h[q_starts])
    f_j = first_idx[pos_in_u]
    cand_idx = np.flatnonzero(f_j <= (c_anchors - int(min_back_dist) - 3))
    if cand_idx.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    fj_c = f_j[cand_idx]
    qs_c = q_starts[cand_idx]
    exact = (
        (arr[fj_c] == arr[qs_c])
        & (arr[fj_c + 1] == arr[qs_c + 1])
        & (arr[fj_c + 2] == arr[qs_c + 2])
        & (arr[fj_c + 3] == arr[qs_c + 3])
    )
    keep = cand_idx[exact]
    return c_anchors[keep], f_j[keep]


def sample_copy_hit_and_uniform_draw(
    dataset: SoloSpecCorpusDataset,
    rec_idx: int,
    draw_id: int,
    *,
    windows_override: int,
    copy_hit_frac: float = 0.5,
    copy_hit_min_len: int = 8192,
    min_back_dist: int = 128,
    min_stride: int = 8,
) -> dict[str, torch.Tensor]:
    """Sample `50%` distant 4-gram copy-hit + `50%` uniform completion anchors on `>= copy_hit_min_len` seqs."""
    p_ids, c_ids = dataset.records[rec_idx]
    tot_len = len(p_ids) + len(c_ids)
    if copy_hit_frac <= 0.0 or tot_len < int(copy_hit_min_len):
        return dataset.sample_draw(rec_idx, draw_id=draw_id, windows_override=windows_override)

    positions = int(dataset.anchor_positions[rec_idx])
    n_win = max(1, min(int(windows_override), positions))
    rng = np.random.default_rng(np.random.SeedSequence([dataset.seed, draw_id], spawn_key=(2,)))

    hit_ancs, _ = find_distant_4gram_copy_anchors(
        p_ids, c_ids, min_remaining=dataset.min_remaining, min_back_dist=min_back_dist
    )
    n_copy_tgt = int(round(float(n_win) * float(copy_hit_frac)))
    chosen: list[int] = []
    if hit_ancs.size > 0 and n_copy_tgt > 0:
        perm_hits = hit_ancs[rng.permutation(hit_ancs.size)]
        for a_val in perm_hits.tolist():
            if len(chosen) >= n_copy_tgt:
                break
            if min_stride <= 1 or all(abs(a_val - prev) >= min_stride for prev in chosen):
                chosen.append(int(a_val))

    # Fill remainder uniformly from remaining completion anchors (preferring >= min_stride spacing).
    plen = len(p_ids)
    chosen_set = set(chosen)
    need_rem = n_win - len(chosen)
    if need_rem > 0:
        all_ancs = np.arange(plen, plen + positions, dtype=np.int64)
        rem_mask = np.ones(positions, dtype=np.bool_)
        for c_a in chosen:
            lo = max(0, c_a - plen - (min_stride - 1))
            hi = min(positions, c_a - plen + min_stride)
            rem_mask[lo:hi] = False
        spaced_pool = all_ancs[rem_mask]
        if spaced_pool.size > 0:
            perm_u = spaced_pool[rng.permutation(spaced_pool.size)]
            for a_val in perm_u.tolist():
                if len(chosen) >= n_win:
                    break
                if min_stride <= 1 or all(abs(a_val - prev) >= min_stride for prev in chosen):
                    chosen.append(int(a_val))
                    chosen_set.add(int(a_val))
        # Backfill without stride restriction if sequence completion is tight.
        if len(chosen) < n_win:
            unused = [int(a) for a in all_ancs.tolist() if int(a) not in chosen_set]
            if unused:
                extra = rng.choice(unused, size=min(n_win - len(chosen), len(unused)), replace=False).tolist()
                chosen.extend(int(x) for x in extra)

    anchors = np.sort(np.asarray(chosen[:n_win], dtype=np.int64))
    full = p_ids + c_ids
    end = min(len(full), int(anchors[-1]) + dataset.reach)
    return {
        "input_ids": torch.tensor(full[:end], dtype=torch.long),
        "anchors": torch.as_tensor(anchors, dtype=torch.long),
    }


@torch.no_grad()
def _gather_backbone_layer_q_tp(model: DSV41Model, layer_id: int) -> dict[str, torch.Tensor]:
    """Collectively gather Layer `layer_id` query-side FP32 weights across TP onto rank 0."""
    src_layer = model.layers[layer_id]
    src_attn = src_layer.attn
    wq_a = src_attn.wq_a.effective_weight(torch.float32).contiguous()
    wq_b = src_attn.wq_b.effective_weight(torch.float32).contiguous()
    attn_sink = src_attn.attn_sink.detach().float().contiguous()
    tp_group = src_attn.tp_group
    if tp_group is not None and dist.is_initialized() and dist.get_world_size(tp_group) > 1:
        wq_b = tp_gather_from_region(wq_b, tp_group, dim=0)
        attn_sink = tp_gather_from_region(attn_sink, tp_group, dim=0)
    return {
        "attn_norm": src_layer.attn_norm.weight.detach().float().contiguous(),
        "q_norm": src_attn.q_norm.weight.detach().float().contiguous(),
        "wq_a": wq_a,
        "wq_b": wq_b,
        "attn_sink": attn_sink,
    }


@torch.no_grad()
def _select_l37_copy_heads_precapture(
    model: DSV41Model,
    dataset: SoloSpecCorpusDataset,
    cfg: Stage1TrainConfig,
    out_dir: Path,
    *,
    num_select_seqs: int = 16,
) -> tuple[int, list[int], dict[str, torch.Tensor] | None]:
    """Select Layer 37's top-H copy heads via a fast 16-sequence pre-capture pass (or load JSON)
    and return `(l37_layer_id, sel_heads, l37_weights_on_tp_main_or_none)`."""
    mesh = model.mesh
    mcfg = model.cfg
    device = mesh.device
    l37_id = int(mcfg.dspark_target_layer_ids[0]) if mcfg.dspark_target_layer_ids else max(0, mcfg.n_layers - 3)
    num_heads = int(cfg.global_kv_tap_heads or mcfg.global_kv_tap_heads)
    num_heads = min(num_heads, int(mcfg.n_heads))

    # Collectively gather full Layer-37 query weights across TP first.
    w37_full = _gather_backbone_layer_q_tp(model, l37_id)

    heads_json_path = Path(cfg.l37_heads_json) if cfg.l37_heads_json else (out_dir / "l37_selected_heads.json")
    sel_heads: list[int] | None = None
    if heads_json_path.is_file():
        if mesh.is_main:
            loaded_j = json.loads(heads_json_path.read_text(encoding="utf-8"))
            sel_heads = [int(h) for h in loaded_j["sel_heads"]][:num_heads]
            print(f"[capture] Loaded Layer-{l37_id} copy heads from {heads_json_path}: {sel_heads}", flush=True)
        if dist.is_initialized():
            box = [sel_heads]
            dist.broadcast_object_list(box, src=0)
            sel_heads = box[0]

    if sel_heads is None:
        # Select up to 16 high-copy 16K-32K (or longest available) sequences deterministically.
        scored: list[tuple[int, float, int]] = []
        for idx in range(len(dataset)):
            p_ids, c_ids = dataset.records[idx]
            tot = len(p_ids) + len(c_ids)
            in_band = 1 if (16384 <= tot <= 32768) else (0 if tot >= 8192 else -1)
            scored.append((in_band, float(tot), idx))
        scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
        cand_pool = [t[2] for t in scored[: max(num_select_seqs * 4, 32)]]

        # Rank candidates by copy hit count on CPU (fast!).
        ranked_cands: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for idx in cand_pool:
            p_ids, c_ids = dataset.records[idx]
            hits, srcs = find_distant_4gram_copy_anchors(
                p_ids, c_ids, min_remaining=cfg.min_remaining, min_back_dist=128
            )
            ranked_cands.append((int(hits.size), idx, hits, srcs))
        ranked_cands.sort(key=lambda t: (-t[0], t[1]))
        chosen_cands = ranked_cands[: min(num_select_seqs, len(ranked_cands))]

        freqs_comp = precompute_freqs_cis(
            mcfg.rope_head_dim,
            mcfg.max_seq_len,
            mcfg.original_seq_len,
            mcfg.compress_rope_theta,
            mcfg.rope_factor,
            mcfg.beta_fast,
            mcfg.beta_slow,
            device=device,
        )
        p_src_sum = torch.zeros(mcfg.n_heads, dtype=torch.float64, device=device)
        n_anc_total = 0

        if mesh.dp_rank == 0:
            for n_h, rec_idx, hits, srcs in chosen_cands:
                if n_h == 0:
                    continue
                p_ids, c_ids = dataset.records[rec_idx]
                stride = max(1, hits.size // 16)
                pick_i = np.arange(0, hits.size, stride)[:16]
                anc_np = hits[pick_i]
                src_np = srcs[pick_i]
                full = p_ids + c_ids
                end = min(len(full), int(anc_np[-1]) + cfg.block_len + 2)
                inp = torch.tensor([full[:end]], dtype=torch.long, device=device)
                cache = model.clean_prefix_pass(inp, capture_only=True, capture_score_sorted_topk=True)
                anc_t = torch.as_tensor(anc_np, dtype=torch.long, device=device)
                seq_t = torch.zeros_like(anc_t)
                gkv, gv, spos = model.gather_mtp_global_kv(
                    cache, anc_t, seq_t, index_policy=cfg.global_kv_index_policy, return_positions=True
                )
                if mesh.is_tp_main and gkv.size(1) > 0:
                    x0 = cache.target_taps[0][0, anc_t].float()  # [M, dim]
                    xn = x0 * torch.rsqrt(x0.square().mean(-1, keepdim=True) + mcfg.norm_eps) * w37_full["attn_norm"]
                    ql = F.linear(xn, w37_full["wq_a"])
                    ql = ql * torch.rsqrt(ql.square().mean(-1, keepdim=True) + mcfg.norm_eps) * w37_full["q_norm"]
                    q0 = F.linear(ql, w37_full["wq_b"]).view(len(anc_np), 1, mcfg.n_heads, mcfg.head_dim)
                    f0 = _gather_freqs_checked(freqs_comp, anc_t.unsqueeze(1), ctx_name="precapture_l37")
                    q0_rot = apply_rotary_emb_outplace(q0, f0, mcfg.rope_head_dim).squeeze(1)
                    gkv_f = fake_quantize_global_kv_nvfp4(gkv).float()
                    sc = torch.einsum("mhd,mkd->mhk", q0_rot, gkv_f) * (mcfg.head_dim ** -0.5)
                    sc = sc.masked_fill(~gv.unsqueeze(1), float("-inf"))
                    sink = w37_full["attn_sink"].view(1, mcfg.n_heads, 1).expand(len(anc_np), mcfg.n_heads, 1)
                    probs = torch.softmax(torch.cat((sc, sink), dim=-1), dim=-1)[..., : gkv.size(1)]
                    src_t = torch.as_tensor(src_np, dtype=torch.int32, device=device).unsqueeze(1)
                    m_hit = spos == src_t
                    p_src_sum += (probs * m_hit.unsqueeze(1)).sum(dim=-1).double().sum(dim=0)
                    n_anc_total += int(anc_t.numel())
                del cache, inp

        if mesh.is_main:
            if n_anc_total > 0 and float(p_src_sum.max().item()) > 0.0:
                p_mean = (p_src_sum / float(n_anc_total)).float()
                sel_heads = torch.topk(p_mean, k=num_heads, largest=True, sorted=True).indices.tolist()
                mean_top = float(p_mean[sel_heads].mean().item())
                method = "copy_hit_src_mass"
            else:
                wq_b_h = w37_full["wq_b"].view(mcfg.n_heads, mcfg.head_dim, -1)
                h_norms = wq_b_h.reshape(mcfg.n_heads, -1).norm(dim=-1)
                sel_heads = torch.topk(h_norms, k=num_heads, largest=True, sorted=True).indices.tolist()
                mean_top = 0.0
                method = "wq_b_norm_fallback"
            sel_t = torch.tensor(sel_heads, dtype=torch.long, device=device)
            sink_sel_list = [round(float(x), 6) for x in w37_full["attn_sink"].index_select(0, sel_t).cpu().tolist()]
            payload = {
                "layer_id": l37_id,
                "method": method,
                "num_heads": num_heads,
                "sel_heads": sel_heads,
                "attn_sink_sel": sink_sel_list,
                "p_src_top_mean": round(mean_top, 6),
                "n_anchors": n_anc_total,
                "index_policy": cfg.global_kv_index_policy,
            }
            tmp_j = heads_json_path.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_j.replace(heads_json_path)
            print(
                f"[capture] Selected Layer-{l37_id} top-{num_heads} copy heads ({method}, n_anc={n_anc_total}, "
                f"mean_p_src={100*mean_top:.2f}%): {sel_heads} -> {heads_json_path}",
                flush=True,
            )
        if dist.is_initialized():
            box = [sel_heads]
            dist.broadcast_object_list(box, src=0)
            sel_heads = box[0]

    assert sel_heads is not None
    if mesh.is_tp_main:
        sel_t = torch.tensor(sel_heads, dtype=torch.long, device=device)
        wq_b_sel = (
            w37_full["wq_b"]
            .view(mcfg.n_heads, mcfg.head_dim, -1)
            .index_select(0, sel_t)
            .reshape(len(sel_heads) * mcfg.head_dim, -1)
            .contiguous()
        )
        l37_w_sel = {
            "attn_norm": w37_full["attn_norm"],
            "q_norm": w37_full["q_norm"],
            "wq_a": w37_full["wq_a"],
            "wq_b_sel": wq_b_sel,
            "attn_sink_sel": w37_full["attn_sink"].index_select(0, sel_t).contiguous(),
        }
        del w37_full
        return l37_id, sel_heads, l37_w_sel
    del w37_full
    return l37_id, sel_heads, None


@torch.no_grad()
def capture_stage1_taps(model: DSV41Model, dataset: SoloSpecCorpusDataset, cfg: Stage1TrainConfig) -> Path:
    """Capture frozen backbone taps `[37,38,39]` + exact `teacher_hidden` for `DP8` with `capture_only=True`.

    Supports `L36_widen8` score-sorted global KV capture, `global_kv_positions`, 50/50 copy-hit +
    uniform anchor sampling on `>= 8K` sequences, and v4 Stage-0 + sparse top-32 L37 attention
    distillation auxiliary captures (`l20_nope_reservoir.pt`, `l37_q_cov.pt`, `stage0_align_subset.pt`,
    `l37_selected_heads.json`).
    """
    if not cfg.capture_save_hidden and int(cfg.capture_topk) <= 0:
        raise ValueError("capture_taps requires either capture_save_hidden=True or capture_topk > 0")

    mesh = model.mesh
    out_dir = Path(cfg.taps_dir or (Path(cfg.output_dir) / "taps"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = mesh.device
    bl = cfg.block_len
    n_total = len(dataset) if cfg.capture_max_records <= 0 else min(len(dataset), cfg.capture_max_records)
    bs = max(1, int(cfg.seqs_per_microbatch))
    shard_seqs = max(bs, int(cfg.capture_shard_seqs))
    use_fp8 = cfg.capture_dtype == "fp8"
    want_l37_attn = bool(cfg.capture_l37_attn_targets)
    want_stage0 = bool(cfg.capture_v4_stage0_artifacts)
    want_l37_aux = want_l37_attn or want_stage0
    need_score_sorted = cfg.global_kv_index_policy != "L36_step0"

    extra_meta = _load_corpus_capture_metadata(
        cfg.corpus_path,
        expected_len=len(dataset),
        min_remaining=cfg.min_remaining,
        max_completion_tokens=cfg.max_completion_tokens,
        forbidden_completion_ids=(model.cfg.dspark_noise_token_id,),
        long_threshold=cfg.capture_long_threshold,
    )
    rec_temps = extra_meta["temperatures"] if extra_meta is not None else dataset.temperatures
    rec_wmults = extra_meta["weight_mults"] if extra_meta is not None else dataset.weight_mults
    rec_tiers = extra_meta["tiers"] if extra_meta is not None else dataset.tiers
    rec_wb = extra_meta["window_budgets"] if extra_meta is not None else None
    rec_dom_ids = extra_meta["domain_ids"] if extra_meta is not None else np.zeros(len(dataset), dtype=np.int16)
    domain_vocab = extra_meta["domain_vocab"] if extra_meta is not None else ["unknown"]

    # Optional pre-capture Layer-37 copy-head selection & weight gathering (collective across TP!).
    l37_id = -1
    sel_heads: list[int] = []
    l37_w: dict[str, torch.Tensor] | None = None
    freqs_comp_l37: torch.Tensor | None = None
    if want_l37_aux:
        l37_id, sel_heads, l37_w = _select_l37_copy_heads_precapture(model, dataset, cfg, out_dir)
        if mesh.is_tp_main:
            freqs_comp_l37 = precompute_freqs_cis(
                model.cfg.rope_head_dim,
                model.cfg.max_seq_len,
                model.cfg.original_seq_len,
                model.cfg.compress_rope_theta,
                model.cfg.rope_factor,
                model.cfg.beta_fast,
                model.cfg.beta_slow,
                device=device,
            )

    # Host-RAM stratified buffers for Stage-0 artifacts (rank 0 / dp_main only).
    res_cap = max(0, int(cfg.capture_reservoir_size)) if (want_stage0 and mesh.is_main) else 0
    nope_dim = int(model.cfg.head_dim) - int(model.cfg.rope_head_dim)
    res_kv_nope = torch.empty((res_cap, nope_dim), dtype=torch.bfloat16) if res_cap > 0 else None
    res_tok_id = torch.empty((res_cap,), dtype=torch.int32) if res_cap > 0 else None
    res_filled = 0
    res_seen = 0
    res_rng = np.random.default_rng(cfg.seed + 777)

    q_cov_fp64: torch.Tensor | None = None
    q_cov_count = 0
    if want_stage0 and mesh.is_main and l37_w is not None:
        q_dim = len(sel_heads) * int(model.cfg.head_dim)
        q_cov_fp64 = torch.zeros((q_dim, q_dim), dtype=torch.float64, device=device)

    align_cap = max(0, int(cfg.capture_align_windows)) if (want_stage0 and mesh.is_main) else 0
    align_cap_short = align_cap // 2
    align_cap_long = align_cap - align_cap_short
    align_short_seen = 0
    align_long_seen = 0
    align_short_buf: list[tuple[str, int, torch.Tensor, int]] = []
    align_long_buf: list[tuple[str, int, torch.Tensor, int]] = []
    align_rng = np.random.default_rng(cfg.seed + 888)
    final_kv_src = int(model.cfg.kv_source_layers[-1]) if model.cfg.kv_source_layers else -1

    perm = np.random.default_rng(cfg.seed).permutation(len(dataset))[:n_total].tolist()
    win_alloc = _allocate_tiered_capture_windows(
        dataset,
        perm,
        cfg,
        tiers=rec_tiers,
        window_budgets=rec_wb,
    )
    my_indices = perm[mesh.dp_rank :: mesh.dp_size]
    if bs > 1:
        my_indices.sort(key=lambda idx: (len(dataset.records[idx][0]) + len(dataset.records[idx][1]), idx))

    t_cap0 = time.perf_counter()
    n_shards = (len(my_indices) + shard_seqs - 1) // shard_seqs
    captured_windows = 0
    skipped_shards = 0
    skipped_stride = 0
    newly_captured_shards = 0
    n_16k_seen = 0
    n_32k_seen = 0
    stride_16k = max(1, int(cfg.capture_stride_16k))
    stride_32k = max(1, int(cfg.capture_stride_32k))

    # Stage-0 RAM accumulator checkpointing & fail-loud resume safety on rank 0.
    accum_ckpt_path = out_dir / "stage0_accum_ckpt.pt"
    stage0_final_paths = (
        out_dir / "l20_nope_reservoir.pt",
        out_dir / "l37_q_cov.pt",
        out_dir / "stage0_align_subset.pt",
    )
    all_final_stage0_exist = all(p.is_file() and p.stat().st_size > 0 for p in stage0_final_paths)
    accum_last_shard_idx = -1
    if want_stage0:
        resume_err_msg = ""
        if mesh.is_main:
            existing_sids = [
                si
                for si in range(n_shards)
                if (out_dir / f"taps_dp{mesh.dp_rank:02d}_{si:05d}.pt").is_file()
                and (out_dir / f"taps_dp{mesh.dp_rank:02d}_{si:05d}.pt").stat().st_size > 0
                and (out_dir / f"taps_dp{mesh.dp_rank:02d}_{si:05d}.meta.json").is_file()
            ]
            if accum_ckpt_path.is_file():
                ckpt_obj = torch.load(str(accum_ckpt_path), map_location="cpu", weights_only=False)
                accum_last_shard_idx = int(ckpt_obj.get("last_shard_idx", -1))
                if res_kv_nope is not None and res_tok_id is not None and "res_kv_nope" in ckpt_obj:
                    rk = ckpt_obj["res_kv_nope"]
                    rt = ckpt_obj["res_tok_id"]
                    rf = min(int(ckpt_obj.get("res_filled", rk.shape[0])), res_cap)
                    if rf > 0:
                        res_kv_nope[:rf].copy_(rk[:rf])
                        res_tok_id[:rf].copy_(rt[:rf])
                    res_filled = rf
                    res_seen = int(ckpt_obj.get("res_seen", rf))
                if q_cov_fp64 is not None and "q_cov_fp64" in ckpt_obj:
                    q_cov_fp64.copy_(ckpt_obj["q_cov_fp64"].to(device=device, dtype=torch.float64))
                    q_cov_count = int(ckpt_obj.get("q_cov_count", 0))
                if "align_short_buf" in ckpt_obj:
                    align_short_buf = list(ckpt_obj["align_short_buf"])
                    align_short_seen = int(ckpt_obj.get("align_short_seen", len(align_short_buf)))
                if "align_long_buf" in ckpt_obj:
                    align_long_buf = list(ckpt_obj["align_long_buf"])
                    align_long_seen = int(ckpt_obj.get("align_long_seen", len(align_long_buf)))
                if "res_rng_state" in ckpt_obj:
                    res_rng.bit_generator.state = ckpt_obj["res_rng_state"]
                if "align_rng_state" in ckpt_obj:
                    align_rng.bit_generator.state = ckpt_obj["align_rng_state"]
                print(
                    f"[capture] Restored Stage-0 accumulator ckpt from {accum_ckpt_path} "
                    f"(last_shard_idx={accum_last_shard_idx}, res_filled={res_filled}, "
                    f"q_cov_count={q_cov_count}, align={len(align_long_buf)}L+{len(align_short_buf)}S)",
                    flush=True,
                )
            elif existing_sids and not all_final_stage0_exist:
                resume_err_msg = (
                    f"Refusing to resume capture_stage1_taps with capture_v4_stage0_artifacts=True under {out_dir}: "
                    f"found {len(existing_sids)} existing shard(s) (e.g. shard {existing_sids[0]}) without "
                    f"stage0_accum_ckpt.pt or finalized Stage-0 .pt artifacts. Resuming would silently lose "
                    f"Stage-0 reservoir/Q-cov/align state from skipped shards. Remove stale shards or pass "
                    f"--no-capture-v4-stage0-artifacts."
                )
        err_flag = torch.tensor([1 if resume_err_msg else 0], dtype=torch.int32, device=device)
        if dist.is_initialized():
            dist.broadcast(err_flag, src=0)
        if int(err_flag.item()) == 1:
            raise RuntimeError(
                resume_err_msg or "Rank 0 aborted Stage-0 capture resume due to missing stage0_accum_ckpt.pt."
            )
        sync_last = torch.tensor(
            [accum_last_shard_idx if (not all_final_stage0_exist) else (n_shards - 1)],
            dtype=torch.int64,
            device=device,
        )
        if dist.is_initialized():
            dist.broadcast(sync_last, src=0)
        accum_last_shard_idx = int(sync_last.item())

    def _save_stage0_accum_ckpt(last_si: int) -> None:
        if not (want_stage0 and mesh.is_main):
            return
        payload: dict[str, Any] = {
            "last_shard_idx": int(last_si),
            "res_filled": int(res_filled),
            "res_seen": int(res_seen),
            "q_cov_count": int(q_cov_count),
            "align_short_seen": int(align_short_seen),
            "align_long_seen": int(align_long_seen),
            "align_short_buf": align_short_buf,
            "align_long_buf": align_long_buf,
            "res_rng_state": res_rng.bit_generator.state,
            "align_rng_state": align_rng.bit_generator.state,
        }
        if res_kv_nope is not None and res_tok_id is not None and res_filled > 0:
            payload["res_kv_nope"] = res_kv_nope[:res_filled].clone().contiguous()
            payload["res_tok_id"] = res_tok_id[:res_filled].clone().contiguous()
        if q_cov_fp64 is not None:
            payload["q_cov_fp64"] = q_cov_fp64.cpu().clone().contiguous()
        save_torch_atomic(payload, accum_ckpt_path)

    flush_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if mesh.is_tp_main else None
    pending_flush: concurrent.futures.Future | None = None

    try:
        for shard_idx, s0 in enumerate(range(0, len(my_indices), shard_seqs)):
            shard_indices = my_indices[s0 : s0 + shard_seqs]
            shard_path = out_dir / f"taps_dp{mesh.dp_rank:02d}_{shard_idx:05d}.pt"

            shard_lens = sorted(
                min(cfg.max_seq_len, len(dataset.records[idx][0]) + len(dataset.records[idx][1]))
                for idx in shard_indices
            )
            shard_med_len = shard_lens[len(shard_lens) // 2] if shard_lens else 0
            stride_skip = False
            if 16384 <= shard_med_len < 32768:
                if stride_16k > 1 and (n_16k_seen % stride_16k) != 0:
                    stride_skip = True
                n_16k_seen += 1
            elif shard_med_len >= 32768:
                if stride_32k > 1 and (n_32k_seen % stride_32k) != 0:
                    stride_skip = True
                n_32k_seen += 1

            shard_meta = shard_path.with_suffix(".meta.json")
            can_skip_stage0 = (not want_stage0) or all_final_stage0_exist or (shard_idx <= accum_last_shard_idx)
            ready = (
                can_skip_stage0
                and mesh.is_tp_main
                and shard_path.is_file()
                and shard_path.stat().st_size > 0
                and shard_meta.is_file()
            )
            exists_flag = torch.tensor([1 if ready else 0], dtype=torch.int32, device=device)
            if mesh.tp_size > 1 and mesh.tp_group is not None and dist.is_initialized():
                dist.all_reduce(exists_flag, op=dist.ReduceOp.MAX, group=mesh.tp_group)
            if int(exists_flag.item()) == 1:
                skipped_shards += 1
                if mesh.is_tp_main:
                    captured_windows += _shard_window_count(shard_path)
                continue
            if stride_skip:
                skipped_stride += 1
                continue

            shard_windows: list[dict[str, torch.Tensor]] = []
            shard_row_cursor = 0
            for b0 in range(0, len(shard_indices), bs):
                batch_indices = shard_indices[b0 : b0 + bs]
                max_seq = max(
                    min(cfg.max_seq_len, len(dataset.records[idx][0]) + len(dataset.records[idx][1]))
                    for idx in batch_indices
                )
                sub_bs = len(batch_indices)
                if sub_bs > 1:
                    if max_seq > 8192:
                        sub_bs = 1
                    else:
                        sub_bs = min(sub_bs, max(1, 8192 // max(max_seq, 1)))

                for sb0 in range(0, len(batch_indices), sub_bs):
                    sub_indices = batch_indices[sb0 : sb0 + sub_bs]
                    items = [
                        sample_copy_hit_and_uniform_draw(
                            dataset,
                            rec_idx,
                            draw_id=rec_idx,
                            windows_override=win_alloc[rec_idx],
                            copy_hit_frac=cfg.capture_copy_hit_frac,
                            copy_hit_min_len=cfg.capture_copy_hit_min_len,
                            min_stride=cfg.capture_copy_hit_min_stride,
                        )
                        for rec_idx in sub_indices
                    ]
                    win_weights: list[float] = []
                    win_anc_pos: list[int] = []
                    win_n_rec: list[int] = []
                    win_wmult: list[float] = []
                    win_temps: list[float] = []
                    win_tot_len: list[int] = []
                    win_tiers: list[int] = []
                    win_doms: list[int] = []
                    for rec_idx, item in zip(sub_indices, items):
                        n_win_rec = int(item["anchors"].numel())
                        anc_p = int(dataset.anchor_positions[rec_idx])
                        wm = float(rec_wmults[rec_idx])
                        w_per_win = (wm * float(anc_p)) / float(n_win_rec)
                        tot_l = int(dataset.prompt_lens[rec_idx]) + int(dataset.comp_lens[rec_idx])
                        win_weights.extend([w_per_win] * n_win_rec)
                        win_anc_pos.extend([anc_p] * n_win_rec)
                        win_n_rec.extend([n_win_rec] * n_win_rec)
                        win_wmult.extend([wm] * n_win_rec)
                        win_temps.extend([float(rec_temps[rec_idx])] * n_win_rec)
                        win_tot_len.extend([tot_l] * n_win_rec)
                        win_tiers.extend([int(rec_tiers[rec_idx])] * n_win_rec)
                        win_doms.extend([int(rec_dom_ids[rec_idx])] * n_win_rec)

                    batch = collate_solospec_batch(items, pad_id=model.cfg.pad_token_id)
                    input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
                    anchors_2d = batch["anchors"].to(device, non_blocking=(device.type == "cuda"))
                    lengths = batch["lengths"].to(device, non_blocking=(device.type == "cuda"))
                    win_mask = anchors_2d >= 0
                    anchors = anchors_2d[win_mask]
                    seq = win_mask.nonzero(as_tuple=False)[:, 0]
                    assert len(win_weights) == int(anchors.shape[0])

                    cache = (
                        model.clean_prefix_pass(input_ids, capture_only=True, capture_score_sorted_topk=True)
                        if need_score_sorted
                        else model.clean_prefix_pass(input_ids, capture_only=True)
                    )
                    main_hidden_full = torch.cat(cache.target_taps, dim=-1)
                    main_win, main_pos, main_valid = _build_main_hidden_windows(
                        main_hidden_full, anchors, seq, model.cfg.window_size
                    )
                    seq_len = lengths[seq]
                    last_pos = seq_len - 1
                    rel_k = torch.arange(bl, device=device)
                    block_pos = anchors[:, None] + rel_k[None, :]
                    target_pos = block_pos + 1
                    valid = target_pos <= last_pos[:, None]
                    safe_prev = block_pos.clamp_max(last_pos[:, None])
                    safe_tgt = target_pos.clamp_max(last_pos[:, None])
                    prev_tokens = input_ids[seq[:, None], safe_prev]
                    targets = input_ids[seq[:, None], safe_tgt]
                    teacher_h = cache.hidden[seq[:, None], safe_prev]

                    top_i = top_p = None
                    if int(cfg.capture_topk) > 0:
                        teacher_logits = model.head(teacher_h)
                        k_top = min(int(cfg.capture_topk), teacher_logits.shape[-1])
                        _, top_i = teacher_logits.float().topk(k_top, dim=-1)
                        top_p = F.softmax(teacher_logits.float(), dim=-1).gather(-1, top_i)

                    gkv_win = gkv_valid = gkv_pos = None
                    need_global_kv = bool(
                        cfg.enable_global_kv_tap
                        or cfg.capture_l37_attn_targets
                        or cfg.capture_v4_stage0_artifacts
                        or cfg.global_kv_index_policy != "L36_step0"
                    )
                    if need_global_kv:
                        gkv_win, gkv_valid, gkv_pos = model.gather_mtp_global_kv(
                            cache,
                            anchors,
                            seq,
                            index_policy=cfg.global_kv_index_policy,
                            return_positions=True,
                        )

                    if mesh.is_tp_main:
                        n_w_cur = int(prev_tokens.shape[0])

                        # 1. Stratified Layer-20 NoPE reservoir (post-NVFP4 fake quant!).
                        if (
                            res_kv_nope is not None
                            and res_tok_id is not None
                            and final_kv_src in cache.compress_kv
                        ):
                            src_ckv = cache.compress_kv[final_kv_src]
                            for b_i in range(int(input_ids.shape[0])):
                                s_lb = min(int(lengths[b_i].item()), int(src_ckv.shape[1]))
                                if s_lb <= 8:
                                    continue
                                # Stride long sequences slightly so reservoir covers all sequences evenly.
                                stride_tok = 4 if s_lb >= 8192 else 2
                                tok_idx = torch.arange(4, s_lb, stride_tok, device=device, dtype=torch.long)
                                kv_sub = fake_quantize_global_kv_nvfp4(src_ckv[b_i, tok_idx])
                                kv_np = kv_sub[:, :nope_dim].to(torch.bfloat16).cpu()
                                id_np = input_ids[b_i, tok_idx].to(torch.int32).cpu()
                                m_tok = int(tok_idx.numel())
                                if res_filled < res_cap:
                                    take = min(m_tok, res_cap - res_filled)
                                    res_kv_nope[res_filled : res_filled + take].copy_(kv_np[:take])
                                    res_tok_id[res_filled : res_filled + take].copy_(id_np[:take])
                                    res_filled += take
                                    res_seen += take
                                    rem_start = take
                                else:
                                    rem_start = 0
                                if rem_start < m_tok:
                                    rem_m = m_tok - rem_start
                                    ranks_r = res_rng.integers(
                                        0, res_seen + np.arange(1, rem_m + 1, dtype=np.int64)
                                    )
                                    rep_mask = ranks_r < res_cap
                                    if bool(rep_mask.any()):
                                        dst_slots = torch.from_numpy(ranks_r[rep_mask])
                                        src_slots = torch.from_numpy(np.flatnonzero(rep_mask) + rem_start)
                                        res_kv_nope[dst_slots] = kv_np[src_slots]
                                        res_tok_id[dst_slots] = id_np[src_slots]
                                    res_seen += rem_m

                        # 2. Layer-37 pre-RoPE Q_37 -> FP64 covariance + Stage-0 align subset + sparse top-32 attn.
                        l37_attn_idx_cpu = l37_attn_prob_cpu = l37_sink_prob_cpu = None
                        if want_l37_aux and l37_w is not None and len(cache.target_taps) > 0:
                            l37_blk_in = cache.target_taps[0][seq[:, None], safe_prev]  # [W, bl, dim]
                            xf = l37_blk_in.float()
                            xn = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + model.cfg.norm_eps) * l37_w["attn_norm"]
                            ql = F.linear(xn, l37_w["wq_a"])
                            ql = ql * torch.rsqrt(ql.square().mean(-1, keepdim=True) + model.cfg.norm_eps) * l37_w["q_norm"]
                            q_37 = F.linear(ql, l37_w["wq_b_sel"])  # [W, bl, H*D]

                            if q_cov_fp64 is not None:
                                q_v = q_37[valid]
                                if q_v.numel() > 0:
                                    q_cov_fp64.add_(q_v.double().T @ q_v.double())
                                    q_cov_count += int(q_v.shape[0])

                            if align_cap > 0:
                                l37_cpu = l37_blk_in.to(torch.bfloat16).cpu()
                                for j_w in range(n_w_cur):
                                    tot_j = int(win_tot_len[j_w])
                                    pl_j = int(anchors[j_w].item())
                                    entry = (shard_path.name, shard_row_cursor + j_w, l37_cpu[j_w].clone(), pl_j)
                                    if tot_j >= int(cfg.capture_copy_hit_min_len):
                                        align_long_seen += 1
                                        if len(align_long_buf) < align_cap_long:
                                            align_long_buf.append(entry)
                                        else:
                                            r_pos = int(align_rng.integers(0, align_long_seen))
                                            if r_pos < align_cap_long:
                                                align_long_buf[r_pos] = entry
                                    else:
                                        align_short_seen += 1
                                        if len(align_short_buf) < align_cap_short:
                                            align_short_buf.append(entry)
                                        else:
                                            r_pos = int(align_rng.integers(0, align_short_seen))
                                            if r_pos < align_cap_short:
                                                align_short_buf[r_pos] = entry

                            if want_l37_attn and gkv_win is not None and gkv_valid is not None and freqs_comp_l37 is not None:
                                n_kv_c = int(gkv_win.size(1))
                                num_h_l37 = len(sel_heads)
                                hd_l37 = int(model.cfg.head_dim)
                                if n_kv_c > 0:
                                    q_4d = q_37.view(n_w_cur, bl, num_h_l37, hd_l37)
                                    fq = _gather_freqs_checked(freqs_comp_l37, block_pos, valid, ctx_name="l37_sparse_tgt")
                                    q_r = apply_rotary_emb_outplace(q_4d, fq, model.cfg.rope_head_dim)
                                    gkv_f = fake_quantize_global_kv_nvfp4(gkv_win).float()
                                    sc = torch.einsum("bmhd,bkd->bmhk", q_r, gkv_f) * (hd_l37 ** -0.5)
                                    sc = sc.masked_fill(~gkv_valid[:, None, None, :], float("-inf"))
                                    sink_col = l37_w["attn_sink_sel"].view(1, 1, num_h_l37, 1).expand(n_w_cur, bl, num_h_l37, 1)
                                    probs_ext = torch.softmax(torch.cat((sc, sink_col), dim=-1), dim=-1)
                                    p_kv = probs_ext[..., :n_kv_c]
                                    sink_p = probs_ext[..., n_kv_c]
                                    k_sp = min(32, n_kv_c)
                                    top_p_a, top_i_a = p_kv.topk(k_sp, dim=-1, sorted=True)
                                    if k_sp < 32:
                                        top_i_a = F.pad(top_i_a, (0, 32 - k_sp), value=0)
                                        top_p_a = F.pad(top_p_a, (0, 32 - k_sp), value=0.0)
                                    l37_attn_idx_cpu = top_i_a.to(torch.int16).cpu()
                                    l37_attn_prob_cpu = top_p_a.to(torch.bfloat16).cpu()
                                    l37_sink_prob_cpu = sink_p.to(torch.bfloat16).cpu()
                                else:
                                    l37_attn_idx_cpu = torch.zeros((n_w_cur, bl, num_h_l37, 32), dtype=torch.int16)
                                    l37_attn_prob_cpu = torch.zeros((n_w_cur, bl, num_h_l37, 32), dtype=torch.bfloat16)
                                    l37_sink_prob_cpu = torch.ones((n_w_cur, bl, num_h_l37), dtype=torch.bfloat16)

                        rec_dict: dict[str, torch.Tensor] = {
                            "main_positions": main_pos.to(torch.int32).cpu(),
                            "main_valid": main_valid.cpu(),
                            "block_positions": block_pos.to(torch.int32).cpu(),
                            "prev_tokens": prev_tokens.to(torch.int32).cpu(),
                            "targets": targets.to(torch.int32).cpu(),
                            "valid": valid.cpu(),
                            "anchor_weight": torch.tensor(win_weights, dtype=torch.float32),
                            "record_anchor_positions": torch.tensor(win_anc_pos, dtype=torch.int32),
                            "record_num_windows": torch.tensor(win_n_rec, dtype=torch.int16),
                            "record_weight_mult": torch.tensor(win_wmult, dtype=torch.float32),
                            "record_temperature": torch.tensor(win_temps, dtype=torch.float32),
                            "prefix_len": anchors.to(torch.int32).cpu(),
                            "record_total_len": torch.tensor(win_tot_len, dtype=torch.int32),
                            "record_tier": torch.tensor(win_tiers, dtype=torch.uint8),
                            "record_domain_id": torch.tensor(win_doms, dtype=torch.int16),
                        }
                        if top_i is not None and top_p is not None:
                            rec_dict["teacher_topk_ids"] = top_i.to(torch.int32).cpu()
                            rec_dict["teacher_topk_probs"] = top_p.to(torch.float32).cpu()
                        if use_fp8:
                            mh_q, mh_s = _quantize_tap_fp8(main_win, group_size=128)
                            rec_dict["main_hidden_win"] = mh_q.cpu()
                            rec_dict["main_hidden_scale"] = mh_s.cpu()
                        else:
                            rec_dict["main_hidden_win"] = main_win.to(torch.bfloat16).cpu()
                        if cfg.capture_save_hidden:
                            rec_dict["teacher_hidden"] = teacher_h.to(torch.bfloat16).cpu()
                        if gkv_win is not None and gkv_valid is not None:
                            if use_fp8:
                                gk_q, gk_s = _quantize_tap_fp8(gkv_win, group_size=64)
                                rec_dict["global_kv"] = gk_q.cpu()
                                rec_dict["global_kv_scale"] = gk_s.cpu()
                            else:
                                rec_dict["global_kv"] = gkv_win.to(torch.bfloat16).cpu()
                            rec_dict["global_kv_valid"] = gkv_valid.cpu()
                            if gkv_pos is not None:
                                rec_dict["global_kv_positions"] = gkv_pos.to(torch.int32).cpu()
                        if l37_attn_idx_cpu is not None and l37_attn_prob_cpu is not None and l37_sink_prob_cpu is not None:
                            rec_dict["l37_attn_idx"] = l37_attn_idx_cpu
                            rec_dict["l37_attn_prob"] = l37_attn_prob_cpu
                            rec_dict["l37_sink_prob"] = l37_sink_prob_cpu
                        shard_windows.append(rec_dict)
                        shard_row_cursor += n_w_cur
                        captured_windows += n_w_cur

            if mesh.is_tp_main and shard_windows:
                if pending_flush is not None:
                    pending_flush.result()
                batch_to_flush = shard_windows
                shard_windows = []
                assert flush_pool is not None
                pending_flush = flush_pool.submit(
                    _flush_tap_shard,
                    out_dir,
                    mesh.dp_rank,
                    shard_idx,
                    batch_to_flush,
                    domain_vocab,
                    cfg.long_16k_weight_mult,
                    cfg.tool_tier_weight_mult,
                    cfg.global_kv_index_policy,
                )

                newly_captured_shards += 1

            ckpt_every = max(1, int(cfg.capture_stage0_ckpt_every))
            if want_stage0 and mesh.is_main and newly_captured_shards > 0 and (newly_captured_shards % ckpt_every == 0):
                if pending_flush is not None:
                    pending_flush.result()
                    pending_flush = None
                _save_stage0_accum_ckpt(shard_idx)

            if mesh.is_main and ((shard_idx + 1) % 5 == 0 or (shard_idx + 1) == n_shards):
                el = time.perf_counter() - t_cap0
                est_global_win = captured_windows * mesh.dp_size
                print(
                    f"[capture] shard {shard_idx + 1}/{n_shards} (skipped={skipped_shards} stride_skipped={skipped_stride}) "
                    f"dp0_win={captured_windows} est_global_win={est_global_win} dtype={cfg.capture_dtype} "
                    f"policy={cfg.global_kv_index_policy} elapsed={el:.1f}s ({est_global_win / max(el, 1e-6):.1f} win/s)",
                    flush=True,
                )

        if pending_flush is not None:
            pending_flush.result()
    finally:
        if flush_pool is not None:
            flush_pool.shutdown(wait=True)

    # Save Stage-0 auxiliary artifacts atomically on rank 0 (skip overwrite if already finalized & 0 new shards).
    if want_stage0 and mesh.is_main and (newly_captured_shards > 0 or not all_final_stage0_exist):
        if res_kv_nope is not None and res_tok_id is not None and res_filled > 0:
            save_torch_atomic(
                {
                    "kv_nope": res_kv_nope[:res_filled].contiguous(),
                    "token_id": res_tok_id[:res_filled].contiguous(),
                    "total_seen": int(res_seen),
                    "nope_dim": nope_dim,
                    "nvfp4_parity": True,
                },
                out_dir / "l20_nope_reservoir.pt",
            )
            print(f"[capture] Saved l20_nope_reservoir.pt ({res_filled} tokens from {res_seen} seen)", flush=True)

        if q_cov_fp64 is not None and q_cov_count > 0 and l37_w is not None:
            save_torch_atomic(
                {
                    "l37_q_cov_fp64": q_cov_fp64.cpu().contiguous(),
                    "q_count": int(q_cov_count),
                    "layer_id": int(l37_id),
                    "sel_heads": list(sel_heads),
                    "attn_sink_sel": l37_w["attn_sink_sel"].cpu().contiguous(),
                    "l37_weights": {k: v.cpu().contiguous() for k, v in l37_w.items()},
                },
                out_dir / "l37_q_cov.pt",
            )
            print(f"[capture] Saved l37_q_cov.pt (q_count={q_cov_count}, shape={tuple(q_cov_fp64.shape)})", flush=True)

        align_all = align_long_buf + align_short_buf
        if align_all:
            unique_shards: list[str] = []
            sh_to_id: dict[str, int] = {}
            sh_ids: list[int] = []
            row_ids: list[int] = []
            l37_list: list[torch.Tensor] = []
            pl_list: list[int] = []
            for sh_name, r_i, l37_t, pl_i in align_all:
                if sh_name not in sh_to_id:
                    sh_to_id[sh_name] = len(unique_shards)
                    unique_shards.append(sh_name)
                sh_ids.append(sh_to_id[sh_name])
                row_ids.append(r_i)
                l37_list.append(l37_t)
                pl_list.append(pl_i)
            save_torch_atomic(
                {
                    "shard_paths": unique_shards,
                    "shard_indices": torch.tensor(sh_ids, dtype=torch.int32),
                    "row_indices": torch.tensor(row_ids, dtype=torch.int32),
                    "l37_block_in": torch.stack(l37_list, dim=0).contiguous(),
                    "prefix_len": torch.tensor(pl_list, dtype=torch.int32),
                    "n_long": len(align_long_buf),
                    "n_short": len(align_short_buf),
                },
                out_dir / "stage0_align_subset.pt",
            )
            print(
                f"[capture] Saved stage0_align_subset.pt ({len(align_all)} windows: "
                f"{len(align_long_buf)} long + {len(align_short_buf)} short)",
                flush=True,
            )
        if all(p.is_file() and p.stat().st_size > 0 for p in stage0_final_paths) and accum_ckpt_path.is_file():
            accum_ckpt_path.unlink(missing_ok=True)

    if dist.is_initialized():
        dist.barrier()
    return out_dir


def _flush_tap_shard(
    out_dir: Path,
    dp_rank: int,
    shard_idx: int,
    windows: list[dict[str, torch.Tensor]],
    domain_vocab: list[str] | None = None,
    long_16k_weight_mult: float = 4.0,
    tool_tier_weight_mult: float = 1.5,
    global_kv_index_policy: str = "L36_step0",
) -> None:
    keys = windows[0].keys()
    max_p = max(w["main_hidden_win"].shape[1] for w in windows)
    max_g = max((w["global_kv"].shape[1] for w in windows if "global_kv" in w), default=0)
    merged: dict[str, torch.Tensor] = {}
    for k in keys:
        parts = []
        for w in windows:
            t = w[k]
            if k in ("main_hidden_win", "main_hidden_scale", "main_positions", "main_valid") and t.shape[1] < max_p:
                pad_n = max_p - t.shape[1]
                t = _pad_tap_dim1(t, pad_n, left=True, fill_value=(False if k == "main_valid" else 0))
            elif k in ("global_kv", "global_kv_scale", "global_kv_valid", "global_kv_positions") and t.shape[1] < max_g:
                pad_g = max_g - t.shape[1]
                fill_v: float | bool = False if k == "global_kv_valid" else (-1 if k == "global_kv_positions" else 0)
                t = _pad_tap_dim1(t, pad_g, left=False, fill_value=fill_v)
            parts.append(t)
        merged[k] = torch.cat(parts, dim=0)
    shard_path = out_dir / f"taps_dp{dp_rank:02d}_{shard_idx:05d}.pt"
    save_torch_atomic(merged, shard_path)
    meta: dict[str, Any] = {
        "num_windows": int(merged["prev_tokens"].shape[0]),
        "dtype": "fp8" if "main_hidden_scale" in merged else "bf16",
        "has_global_kv": "global_kv" in merged,
        "has_global_kv_positions": "global_kv_positions" in merged,
        "has_l37_attn_targets": "l37_attn_idx" in merged,
        "global_kv_index_policy": global_kv_index_policy,
        "has_teacher_hidden": "teacher_hidden" in merged,
        "has_anchor_weight": "anchor_weight" in merged,
        "has_v3_metadata": (
            "record_anchor_positions" in merged
            and "record_num_windows" in merged
            and "record_temperature" in merged
            and "prefix_len" in merged
        ),
    }
    if "main_hidden_scale" in merged:
        meta["fp8_scale_groups"] = int(merged["main_hidden_scale"].shape[-1])
    if "global_kv_scale" in merged:
        meta["global_kv_fp8_scale_groups"] = int(merged["global_kv_scale"].shape[-1])
    if "anchor_weight" in merged:
        aw = merged["anchor_weight"].double()
        total_w = float(aw.sum().item())
        meta["total_weight"] = total_w
        meta["window_weights"] = {
            "min": float(aw.min().item()) if aw.numel() > 0 else 0.0,
            "max": float(aw.max().item()) if aw.numel() > 0 else 0.0,
            "mean": float(aw.mean().item()) if aw.numel() > 0 else 0.0,
            "sum": total_w,
        }
    if meta["has_v3_metadata"]:
        anc_np = merged["record_anchor_positions"].numpy()
        nwin_np = merged["record_num_windows"].numpy()
        wmult_np = merged["record_weight_mult"].numpy() if "record_weight_mult" in merged else None
        tot_np = merged["record_total_len"].numpy() if "record_total_len" in merged else None
        tier_np = merged["record_tier"].numpy() if "record_tier" in merged else None
        meta["weight_policy"] = {
            "long_16k_weight_mult": float(long_16k_weight_mult),
            "tool_tier_weight_mult": float(tool_tier_weight_mult),
        }
        meta["total_weight_by_alpha"] = {
            _alpha_key(a): float(
                compute_sublinear_window_weights(
                    anc_np,
                    nwin_np,
                    wmult_np,
                    alpha=a,
                    record_total_len=tot_np,
                    record_tier=tier_np,
                    long_16k_weight_mult=float(long_16k_weight_mult),
                    tool_tier_weight_mult=float(tool_tier_weight_mult),
                ).sum()
            )
            for a in (0.0, 0.5, 1.0)
        }
        temps = merged["record_temperature"].float()
        meta["t1_window_count"] = int(((temps - 1.0).abs() < 1e-3).sum().item())
        plens = merged["prefix_len"].long()
        tot_l_t = merged["record_total_len"].long() if "record_total_len" in merged else plens
        eff_l_t = torch.maximum(plens, tot_l_t)
        meta["long_16k_window_count"] = int((eff_l_t >= 16384).sum().item())
        meta["long_8k_window_count"] = int((eff_l_t >= 8192).sum().item())
        meta["max_eff_len"] = int(eff_l_t.max().item()) if eff_l_t.numel() > 0 else 0
        meta["min_eff_len"] = int(eff_l_t.min().item()) if eff_l_t.numel() > 0 else 0
    if "record_tier" in merged:
        tiers_np = merged["record_tier"].numpy()
        meta["tier_counts"] = {str(int(k)): int(v) for k, v in zip(*np.unique(tiers_np, return_counts=True))}
    if "record_domain_id" in merged and domain_vocab:
        dom_np = merged["record_domain_id"].numpy()
        meta["domain_vocab"] = list(domain_vocab)
        meta["domain_counts"] = {
            domain_vocab[int(k)]: int(v)
            for k, v in zip(*np.unique(dom_np, return_counts=True))
            if 0 <= int(k) < len(domain_vocab)
        }
    meta_tmp = shard_path.with_suffix(".meta.json.tmp")
    meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
    meta_tmp.replace(shard_path.with_suffix(".meta.json"))


class CachedTapDataset:
    """Bounded-LRU shard loader for pre-captured Stage 1 `DP8` tap shards (BF16 or FP8).

    Supports parameterized sublinear length weighting (`length_weight_alpha` e.g. `0.5` for `L^0.5`,
    `0.0` for uniform-per-sequence, `1.0` for linear `L^1.0`, or `None` to consume stored
    `anchor_weight` directly for legacy compatibility), multiplied by `record_weight_mult`.
    """

    def __init__(
        self,
        taps_dir: str | Path,
        *,
        max_open_shards: int = 16,
        length_weight_alpha: float | None = None,
        long_16k_weight_mult: float = 4.0,
        tool_tier_weight_mult: float = 1.5,
        off_policy_short_mult: float = 1.0,
        target_long_16k_frac: float | None = None,
        long_min_len: int = 16384,
        use_dist_broadcast: bool = False,
    ):
        self.paths = sorted(Path(taps_dir).glob("taps_*.pt"))
        if not self.paths:
            raise FileNotFoundError(f"No taps_*.pt shards found in {taps_dir}")
        self.max_open_shards = max(1, int(max_open_shards))
        self.length_weight_alpha = None if length_weight_alpha is None else float(length_weight_alpha)
        self.long_16k_weight_mult = float(long_16k_weight_mult)
        self.tool_tier_weight_mult = float(tool_tier_weight_mult)
        self.off_policy_short_mult = float(off_policy_short_mult)
        self.target_long_16k_frac = None if target_long_16k_frac is None else float(target_long_16k_frac)
        self.long_min_len = int(long_min_len)
        self.mix_summary: dict[str, Any] | None = None

        if self.length_weight_alpha is not None and (
            abs(self.off_policy_short_mult - 1.0) > 1e-9
            or self.target_long_16k_frac is not None
            or self.long_min_len != 16384
        ):
            if use_dist_broadcast and dist.is_initialized():
                is_rank0 = dist.get_rank() == 0
                if is_rank0:
                    strat_rows = [
                        _shard_stratum_weights(
                            p,
                            length_weight_alpha=self.length_weight_alpha,
                            tool_tier_weight_mult=self.tool_tier_weight_mult,
                            off_policy_short_mult=self.off_policy_short_mult,
                            long_min_len=self.long_min_len,
                        )
                        for p in self.paths
                    ]
                else:
                    strat_rows = None
                box = [strat_rows]
                dist.broadcast_object_list(box, src=0)
                strat_rows = box[0]
            else:
                strat_rows = [
                    _shard_stratum_weights(
                        p,
                        length_weight_alpha=self.length_weight_alpha,
                        tool_tier_weight_mult=self.tool_tier_weight_mult,
                        off_policy_short_mult=self.off_policy_short_mult,
                        long_min_len=self.long_min_len,
                    )
                    for p in self.paths
                ]
            self.shard_sizes = [r[0] for r in strat_rows]
            st1_ws = [r[1] for r in strat_rows]
            soff_ws = [r[2] for r in strat_rows]
            long_ws = [r[3] for r in strat_rows]
            tot_st1 = sum(st1_ws)
            tot_soff = sum(soff_ws)
            tot_short = tot_st1 + tot_soff
            tot_long_base = sum(long_ws)
            if self.target_long_16k_frac is not None:
                p_long = float(self.target_long_16k_frac)
                if not (0.0 <= p_long < 1.0):
                    raise ValueError(f"target_long_16k_frac must be in [0, 1), got {p_long}")
                if p_long == 0.0:
                    self.long_16k_weight_mult = 0.0
                elif tot_short > 0.0 and tot_long_base > 0.0:
                    self.long_16k_weight_mult = (p_long / (1.0 - p_long)) * (tot_short / tot_long_base)
            self.shard_weights = [
                st + so + self.long_16k_weight_mult * lw
                for st, so, lw in zip(st1_ws, soff_ws, long_ws)
            ]
            self.has_anchor_weights = sum(self.shard_weights) > 0.0
            tot_all = max(sum(self.shard_weights), 1e-12)
            self.mix_summary = {
                "valid_shards": sum(1 for w in self.shard_weights if w > 0.0),
                "total_shards": len(self.paths),
                "eff_long_16k_weight_mult": round(self.long_16k_weight_mult, 6),
                "off_policy_short_mult": self.off_policy_short_mult,
                "short_t1_frac": round(tot_st1 / tot_all, 4),
                "short_off_policy_frac": round(tot_soff / tot_all, 4),
                "long_min_len": self.long_min_len,
                "long_16k_frac": round((self.long_16k_weight_mult * tot_long_base) / tot_all, 4),
            }
        else:
            meta_infos = [
                _shard_meta_info(
                    p,
                    length_weight_alpha=self.length_weight_alpha,
                    long_16k_weight_mult=self.long_16k_weight_mult,
                    tool_tier_weight_mult=self.tool_tier_weight_mult,
                )
                for p in self.paths
            ]
            self.shard_sizes = [m[0] for m in meta_infos]
            raw_weights = [m[1] for m in meta_infos]
            non_empty_present = [w for s, w in zip(self.shard_sizes, raw_weights) if s > 0]
            if non_empty_present and all(w is not None for w in non_empty_present):
                self.shard_weights = [float(w or 0.0) for w in raw_weights]
                self.has_anchor_weights = sum(self.shard_weights) > 0.0
            else:
                self.shard_weights = [float(s) for s in self.shard_sizes]
                self.has_anchor_weights = False
        self.offsets: list[tuple[int, int]] = []
        for si, n_win in enumerate(self.shard_sizes):
            for wi in range(n_win):
                self.offsets.append((si, wi))
        self._cache: dict[int, dict[str, torch.Tensor]] = {}
        self._lru: list[int] = []
        self._weight_cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.offsets)

    def _load_shard(self, si: int) -> dict[str, torch.Tensor]:
        if si in self._cache:
            self._lru.remove(si)
            self._lru.append(si)
            return self._cache[si]
        while len(self._lru) >= self.max_open_shards:
            evict = self._lru.pop(0)
            self._cache.pop(evict, None)
        p = self.paths[si]
        try:
            sh = torch.load(str(p), map_location="cpu", weights_only=True, mmap=True)
        except Exception:
            sh = torch.load(str(p), map_location="cpu", weights_only=True)
        self._cache[si] = sh
        self._lru.append(si)
        return sh

    def get_shard_row_weights(self, si: int) -> np.ndarray | None:
        """Return cached float64 per-window sampling weight array for shard `si`, or `None` on legacy shards."""
        if not self.has_anchor_weights:
            return None
        cached = self._weight_cache.get(si)
        if cached is not None:
            return cached
        sh = self._load_shard(si)
        if self.length_weight_alpha is not None and "record_anchor_positions" in sh and "record_num_windows" in sh:
            wm = sh["record_weight_mult"].detach().cpu().numpy() if "record_weight_mult" in sh else None
            tot_np = sh["record_total_len"].detach().cpu().numpy() if "record_total_len" in sh else None
            tier_np = sh["record_tier"].detach().cpu().numpy() if "record_tier" in sh else None
            temp_np = sh["record_temperature"].detach().cpu().numpy() if "record_temperature" in sh else None
            w = compute_sublinear_window_weights(
                sh["record_anchor_positions"].detach().cpu().numpy(),
                sh["record_num_windows"].detach().cpu().numpy(),
                wm,
                alpha=self.length_weight_alpha,
                record_total_len=tot_np,
                record_tier=tier_np,
                record_temperature=temp_np,
                long_16k_weight_mult=self.long_16k_weight_mult,
                tool_tier_weight_mult=self.tool_tier_weight_mult,
                off_policy_short_mult=self.off_policy_short_mult,
                long_min_len=self.long_min_len,
            )
        elif "anchor_weight" in sh:
            aw = sh["anchor_weight"].detach().cpu().numpy().astype(np.float64, copy=True)
            if self.length_weight_alpha is not None and abs(self.length_weight_alpha - 1.0) > 1e-6:
                w = np.power(np.maximum(aw, 1e-12), self.length_weight_alpha)
            else:
                w = aw
        else:
            return None
        self._weight_cache[si] = w
        return w

    def get_shard_rows(self, shard_rows: list[tuple[int, int]], device: torch.device) -> dict[str, torch.Tensor]:
        items = [self._load_shard(si) for si, _ in shard_rows]
        rows = [wi for _, wi in shard_rows]
        # Intersect keys across shards so mixed v3/legacy shard batches remain key-safe.
        common_keys = list(items[0].keys())
        if len(items) > 1:
            shared = set(common_keys)
            for it in items[1:]:
                shared.intersection_update(it.keys())
            common_keys = [k for k in common_keys if k in shared]
        max_p = max(it["main_hidden_win"].shape[1] for it in items)
        max_g = max((it["global_kv"].shape[1] for it in items if "global_kv" in it), default=0)
        use_cuda = device.type == "cuda"
        out: dict[str, torch.Tensor] = {}
        for k in common_keys:
            if k in _HOST_ONLY_TAP_KEYS:
                continue
            tensors = []
            for it, wi in zip(items, rows):
                t = it[k][wi : wi + 1]
                if k in ("main_hidden_win", "main_hidden_scale", "main_positions", "main_valid") and t.shape[1] < max_p:
                    pad_n = max_p - t.shape[1]
                    t = _pad_tap_dim1(t, pad_n, left=True, fill_value=(False if k == "main_valid" else 0))
                elif k in ("global_kv", "global_kv_scale", "global_kv_valid", "global_kv_positions") and t.shape[1] < max_g:
                    pad_g = max_g - t.shape[1]
                    fill_v: float | bool = False if k == "global_kv_valid" else (-1 if k == "global_kv_positions" else 0)
                    t = _pad_tap_dim1(t, pad_g, left=False, fill_value=fill_v)
                tensors.append(t)
            cat_cpu = torch.cat(tensors, dim=0)
            if use_cuda:
                cat_cpu = cat_cpu.pin_memory()
                out[k] = cat_cpu.to(device, non_blocking=True)
            else:
                out[k] = cat_cpu.to(device)
        return out

    def get_batch(self, indices: list[int], device: torch.device) -> dict[str, torch.Tensor]:
        return self.get_shard_rows([self.offsets[i] for i in indices], device)


class PooledShardSampler:
    """Streaming shard-pool sampler for multi-terabyte cached tap training with configurable `L^alpha` weighting."""

    def __init__(
        self,
        dataset: CachedTapDataset,
        *,
        dp_rank: int,
        dp_size: int,
        pool_shards: int = 8,
        seed: int = 20261214,
        length_weighted: bool = True,
        length_weight_alpha: float | None = None,
    ):
        if length_weight_alpha is not None and dataset.length_weight_alpha != float(length_weight_alpha):
            # Re-bind dataset weights cleanly if caller overrides alpha directly on PooledShardSampler.
            dataset.length_weight_alpha = float(length_weight_alpha)
            dataset._weight_cache.clear()
            meta_infos = [
                _shard_meta_info(
                    p,
                    length_weight_alpha=dataset.length_weight_alpha,
                    long_16k_weight_mult=dataset.long_16k_weight_mult,
                    tool_tier_weight_mult=dataset.tool_tier_weight_mult,
                )
                for p in dataset.paths
            ]
            raw_weights = [m[1] for m in meta_infos]
            non_empty_present = [w for s, w in zip(dataset.shard_sizes, raw_weights) if s > 0]
            if non_empty_present and all(w is not None for w in non_empty_present):
                dataset.shard_weights = [float(w or 0.0) for w in raw_weights]
                dataset.has_anchor_weights = sum(dataset.shard_weights) > 0.0

        self.ds = dataset
        self.dp_rank = dp_rank
        self.dp_size = max(1, dp_size)
        self.pool_shards = max(1, min(int(pool_shards), len(dataset.paths)))
        self.seed = seed
        self.length_weighted = bool(length_weighted) and dataset.has_anchor_weights
        self.epoch = 0
        self._rng = np.random.default_rng(seed + dp_rank * 100003)
        self._shard_queue: list[int] = []
        self._pool: list[tuple[int, list[int]]] = []

        if self.length_weighted:
            sw = np.array(dataset.shard_weights, dtype=np.float64)
            sizes = np.array(dataset.shard_sizes, dtype=np.int64)
            valid_mask = (sw > 0.0) & (sizes > 0)
            self._valid_shard_ids = np.flatnonzero(valid_mask)
            if self._valid_shard_ids.size == 0:
                self.length_weighted = False
            else:
                w_pos = sw[self._valid_shard_ids]
                self._shard_cdf = np.cumsum(w_pos / w_pos.sum())
                self._shard_cdf[-1] = 1.0
                non_empty_sizes = sizes[valid_mask]
                self._slot_quota = min(max(1, int(round(float(non_empty_sizes.mean())))), 512)

        self._refill_epoch()
        self._fill_pool()

    def _refill_epoch(self) -> None:
        ep_rng = np.random.default_rng(self.seed + self.epoch * 999983)
        if self.length_weighted:
            base_m = max(len(self.ds.paths), self.dp_size * self.pool_shards)
            n_ep = ((base_m + self.dp_size - 1) // self.dp_size) * self.dp_size
            draws = _systematic_weighted_indices(self._valid_shard_ids, self._shard_cdf, n_ep, ep_rng)
            mine = draws[self.dp_rank :: self.dp_size].tolist()
        else:
            perm = ep_rng.permutation(len(self.ds.paths)).tolist()
            if len(perm) >= self.dp_size:
                mine = perm[self.dp_rank :: self.dp_size]
            else:
                mine = perm
        self._shard_queue.extend(mine)
        self.epoch += 1

    def _fill_pool(self) -> None:
        while len(self._pool) < self.pool_shards:
            if not self._shard_queue:
                self._refill_epoch()
            si = self._shard_queue.pop(0)
            n = self.ds.shard_sizes[si]
            if n <= 0:
                continue
            if self.length_weighted:
                row_w = self.ds.get_shard_row_weights(si)
                if row_w is not None and len(row_w) == n and float(row_w.sum()) > 0.0:
                    valid_r = np.flatnonzero(row_w > 0.0)
                    w_pos = row_w[valid_r]
                    cdf_r = np.cumsum(w_pos / w_pos.sum())
                    cdf_r[-1] = 1.0
                    rows = _systematic_weighted_indices(valid_r, cdf_r, self._slot_quota, self._rng).tolist()
                else:
                    rows = self._rng.integers(0, n, size=self._slot_quota).tolist()
            else:
                rows = self._rng.permutation(n).tolist()
            self._pool.append((si, rows))

    def next_rows(self, batch_size: int) -> list[tuple[int, int]]:
        chosen: list[tuple[int, int]] = []
        while len(chosen) < batch_size:
            self._fill_pool()
            slot = int(self._rng.integers(0, len(self._pool)))
            si, rows = self._pool[slot]
            chosen.append((si, rows.pop()))
            if not rows:
                self._pool.pop(slot)
        return chosen

    def advance(self, n_rows: int) -> None:
        rem = int(n_rows)
        while rem > 0:
            chunk = min(rem, 4096)
            self.next_rows(chunk)
            rem -= chunk


def stage1_cached_forward_step(
    model: DSV41Model,
    tap_batch: dict[str, torch.Tensor],
    cfg: Stage1TrainConfig,
    *,
    backward_per_pass: bool = False,
    attn_distill_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run `DP8` cached-tap forward+loss over `mtp.0..2` with v3/v4 objective and serving-parity quantizers."""
    device = model.mesh.device
    noise_id = model.cfg.dspark_noise_token_id
    vocab_size = model.cfg.vocab_size
    noise_col = torch.arange(vocab_size, device=device) == noise_id
    use_router_kl = float(cfg.router_kl_weight) > 0.0 and _model_has_router_kl_snapshots(model)

    if "main_hidden_scale" in tap_batch:
        main_win = _dequantize_tap_fp8(
            tap_batch["main_hidden_win"].to(device=device),
            tap_batch["main_hidden_scale"].to(device=device),
            dtype=torch.bfloat16,
        )
    else:
        main_win = tap_batch["main_hidden_win"].to(device=device, dtype=torch.bfloat16)
    main_pos = tap_batch["main_positions"].long().to(device)
    main_valid = tap_batch["main_valid"].bool().to(device)
    block_pos = tap_batch["block_positions"].long().to(device)
    prev_tokens = tap_batch["prev_tokens"].long().to(device)
    targets = tap_batch["targets"].long().to(device)
    valid = tap_batch["valid"].bool().to(device)
    prefix_lens = (
        tap_batch["prefix_len"].long().to(device)
        if "prefix_len" in tap_batch
        else block_pos[:, 0].long()
    )
    record_total_len = (
        tap_batch["record_total_len"].long().to(device)
        if "record_total_len" in tap_batch
        else prefix_lens
    )
    eff_ctx_lens = torch.maximum(prefix_lens, record_total_len)
    is_t1_mask = (
        (tap_batch["record_temperature"].to(device=device, dtype=torch.float32) - 1.0).abs() < 1e-3
        if "record_temperature" in tap_batch
        else None
    )

    if "global_kv" in tap_batch:
        if "global_kv_scale" in tap_batch:
            global_kv = _dequantize_tap_fp8(
                tap_batch["global_kv"].to(device=device),
                tap_batch["global_kv_scale"].to(device=device),
                dtype=torch.bfloat16,
            )
        else:
            global_kv = tap_batch["global_kv"].to(device=device, dtype=torch.bfloat16)
    else:
        global_kv = None
    global_kv_valid = tap_batch["global_kv_valid"].bool().to(device) if "global_kv_valid" in tap_batch else None
    global_kv_positions = (
        tap_batch["global_kv_positions"].long().to(device) if "global_kv_positions" in tap_batch else None
    )
    want_attn_distill = (
        float(attn_distill_weight) > 0.0
        and "l37_attn_idx" in tap_batch
        and "l37_attn_prob" in tap_batch
        and "l37_sink_prob" in tap_batch
        and model.get_global_kv_tap()[0] is not None
        and global_kv is not None
        and global_kv_valid is not None
    )
    bl = prev_tokens.shape[1]

    has_hidden = "teacher_hidden" in tap_batch
    top_i = top_p = None
    if has_hidden:
        with torch.no_grad():
            teacher_logits = model.head(tap_batch["teacher_hidden"].to(device))
            if cfg.passes > 1:
                k_top = min(cfg.carry_topk, teacher_logits.shape[-1])
                top_l, top_i = (teacher_logits.float() / cfg.temperature).topk(k_top, dim=-1)
                top_p = F.softmax(top_l, dim=-1)
    else:
        teacher_logits = None
        top_i = tap_batch["teacher_topk_ids"].long().to(device)
        top_p = tap_batch["teacher_topk_probs"].float().to(device)

    set_module_lora_enabled(model, True)
    total_loss: torch.Tensor | None = None
    loss_sum_val = 0.0
    total_units = 0.0
    sum_mk = sum_dr = sum_conf = sum_acc = sum_rkl = sum_dreal = sum_attn_kl = 0.0

    prev_q_draft: torch.Tensor | None = None
    for p in range(cfg.passes):
        if p == 0:
            carry = None
        else:
            assert top_i is not None and top_p is not None
            if p == 1 or prev_q_draft is None:
                src_i, src_p = top_i, top_p
            else:
                k_d = min(cfg.carry_topk, prev_q_draft.shape[-1])
                dl, di = (prev_q_draft.float() / cfg.temperature).topk(k_d, dim=-1)
                dp = F.softmax(dl, dim=-1)
                src_i, src_p = di, dp
            k_c = min(cfg.carry_topk, src_i.shape[-1])
            ci = src_i[:, :-1, :k_c]
            cp = src_p[:, :-1, :k_c] * (ci != noise_id).float()
            cp = cp / cp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            ci_full = F.pad(ci, (0, 0, 1, 0), value=noise_id)
            cp_full = F.pad(cp, (0, 0, 1, 0), value=0.0)
            use = torch.zeros_like(valid)
            use[:, 1:] = valid[:, :-1] & (ci != noise_id).any(dim=-1)
            carry = (ci_full, cp_full, use)

        block_embeds = _make_dspark_block_embeds(model, prev_tokens[:, 0], bl, noise_id, carry)
        mtp_out = model.forward_dspark_mtp(
            main_win,
            main_pos,
            main_valid,
            block_embeds,
            block_pos,
            valid,
            global_kv=global_kv,
            global_kv_valid=global_kv_valid,
            global_kv_positions=global_kv_positions,
            prefix_lens=eff_ctx_lens,
            use_checkpointing=cfg.use_checkpointing,
            return_router_kl=use_router_kl,
            return_tap_logprobs=want_attn_distill,
        )
        tap_log_probs: torch.Tensor | None = None
        if use_router_kl and want_attn_distill:
            pre_norm_h, normed_h, router_kl, extras = mtp_out  # type: ignore[misc]
            tap_log_probs = extras.get("tap_log_probs")
        elif use_router_kl:
            pre_norm_h, normed_h, router_kl = mtp_out  # type: ignore[misc]
        elif want_attn_distill:
            pre_norm_h, normed_h, extras = mtp_out  # type: ignore[misc]
            router_kl = None
            tap_log_probs = extras.get("tap_log_probs")
        else:
            pre_norm_h, normed_h = mtp_out  # type: ignore[misc]
            router_kl = None

        q_draft = model.compute_draft_logits(normed_h).masked_fill(noise_col, -1e4)
        markov_bias, markov_embed = model.mtp[-1].markov_head(prev_tokens)
        q_markov = (q_draft + markov_bias).masked_fill(noise_col, -1e4)
        conf_logit = model.mtp[-1].confidence_head(pre_norm_h, markov_embed)

        out = _compute_pass_loss_and_stats(
            q_draft,
            q_markov,
            teacher_logits,
            targets,
            conf_logit,
            valid,
            cfg,
            noise_id=noise_id,
            is_t1_mask=is_t1_mask,
            top_i=top_i,
            top_p=top_p,
        )
        w_active = valid.any(dim=-1)
        active_f = w_active.float()
        n_u_t = active_f.sum()
        pass_loss = (out["unit_loss"] * active_f).sum()
        if want_attn_distill and tap_log_probs is not None:
            # Apply L37 attention distillation strictly on >= long_ctx_min_len (8K) windows.
            is_long_win = eff_ctx_lens >= int(cfg.long_ctx_min_len)
            unit_akl, _ = sparse_l37_attn_distill_loss(
                tap_log_probs,
                tap_batch["l37_attn_idx"],
                tap_batch["l37_attn_prob"],
                tap_batch["l37_sink_prob"],
                valid,
                window_mask=is_long_win,
            )
            pass_loss = pass_loss + (float(attn_distill_weight) * unit_akl * active_f).sum()
            sum_attn_kl += float((unit_akl.detach() * active_f).sum().item())
        if router_kl is not None:
            pass_loss = pass_loss + float(cfg.router_kl_weight) * router_kl * n_u_t
            sum_rkl += float((router_kl.detach() * n_u_t).item())

        loss_sum_val += float(pass_loss.detach().item())
        n_u = float(n_u_t.item())
        total_units += n_u
        sum_mk += float((out["unit_markov_loss"].detach() * active_f).sum().item())
        sum_dr += float((out["unit_draft_loss"].detach() * active_f).sum().item())
        sum_conf += float((out["unit_conf_loss"].detach() * active_f).sum().item())
        sum_acc += float(((out["expected_accept_len"] - 1.0) * active_f).sum().item())
        sum_dreal += float(out["dreal_active_frac"].item()) * n_u

        if p < cfg.passes - 1:
            prev_q_draft = q_draft.detach()
        if backward_per_pass:
            if pass_loss.requires_grad:
                pass_loss.backward()
            del pass_loss, out, q_draft, q_markov, pre_norm_h, normed_h, markov_bias, markov_embed, conf_logit
        else:
            total_loss = pass_loss if total_loss is None else (total_loss + pass_loss)

    if backward_per_pass:
        ret_loss = torch.tensor(loss_sum_val, dtype=torch.float32, device=device)
    else:
        assert total_loss is not None
        ret_loss = total_loss
    return ret_loss, {
        "units": total_units,
        "loss_sum": loss_sum_val,
        "el_sum": sum_mk,
        "l1_sum": sum_dr,
        "ce_sum": sum_conf,
        "acc_sum": sum_acc,
        "router_kl_sum": sum_rkl,
        "dreal_sum": sum_dreal,
        "attn_kl_sum": sum_attn_kl,
    }


# ---------------------------------------------------------------------------
# Layer-39 SVD Warm-Start for `cached_dp8` (Backbone-Free Model Loading)
# ---------------------------------------------------------------------------


def _normalize_hf_layer_key(raw_key: str) -> str:
    k = raw_key
    if k.startswith("model."):
        k = k[len("model.") :]
    k = k.replace(".self_attn.", ".attn.").replace(".mlp.", ".ffn.").replace(".weight_scale_inv", ".scale")
    return k


@torch.no_grad()
def init_global_kv_tap_from_checkpoint_layer39(
    model: DSV41Model,
    model_dir: str | Path,
    *,
    attn_sink_init: float | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Warm-start `GlobalKVTap` from Layer `n_layers-1` weights directly in HF safetensors (`cached_dp8`).

    Reads only the single shard containing `layers.{n_layers-1}.attn.*` (`~180 MB`) on CPU and
    computes the exact rank-`q_rank`/`o_rank` SVD initialization matching `init_global_kv_tap_from_layer39`.
    """
    if len(model.mtp) == 0:
        raise ValueError("Model has no MTP layers")
    tap, _, _ = model.get_global_kv_tap()
    if tap is None:
        raise ValueError("Model does not have GlobalKVTap enabled on any MTP layer")

    if not force:
        already_trained = (
            (tap.use_tanh_gate and tap.tap_gate_alpha is not None and float(tap.tap_gate_alpha.abs().max().item()) > 0.0)
            or ((not tap.use_tanh_gate) and float(tap.o_up.weight.abs().max().item()) > 0.0)
        )
        if already_trained:
            return {"skipped": True, "reason": "global_kv_tap_already_initialized"}

    base_dir = Path(model_dir)
    if not base_dir.is_dir():
        return {"skipped": True, "reason": "missing_model_dir"}

    layer_idx = int(model.cfg.n_layers) - 1
    prefix = f"layers.{layer_idx}."
    needed_weights = {
        f"{prefix}attn_norm.weight",
        f"{prefix}attn.q_norm.weight",
        f"{prefix}attn.wq_a.weight",
        f"{prefix}attn.wq_b.weight",
        f"{prefix}attn.wo_a.weight",
        f"{prefix}attn.wo_b.weight",
    }
    needed_scales = {
        f"{prefix}attn.wq_a.scale",
        f"{prefix}attn.wq_b.scale",
        f"{prefix}attn.wo_a.scale",
        f"{prefix}attn.wo_b.scale",
    }
    wanted = needed_weights | needed_scales

    loaded: dict[str, torch.Tensor] = {}
    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[Path, list[str]] = {}
        for raw_k, fname in wm.items():
            nk = _normalize_hf_layer_key(raw_k)
            if nk in wanted:
                shard_to_keys.setdefault(base_dir / fname, []).append(raw_k)
        for spath, rkeys in shard_to_keys.items():
            if not spath.is_file():
                continue
            with safe_open(str(spath), framework="pt", device="cpu") as f:
                for rk in rkeys:
                    loaded[_normalize_hf_layer_key(rk)] = f.get_tensor(rk)
    else:
        for spath in sorted(base_dir.glob("*.safetensors")):
            with safe_open(str(spath), framework="pt", device="cpu") as f:
                for rk in f.keys():
                    nk = _normalize_hf_layer_key(rk)
                    if nk in wanted:
                        loaded[nk] = f.get_tensor(rk)

    missing = sorted(needed_weights - set(loaded.keys()))
    if missing:
        return {"skipped": True, "reason": f"missing_layer_{layer_idx}_tensors:{missing[:3]}"}

    def _deq(mod_key: str) -> torch.Tensor:
        w = loaded[f"{mod_key}.weight"]
        s = loaded.get(f"{mod_key}.scale")
        if w.dtype == torch.float8_e4m3fn and s is not None:
            n, k = int(w.shape[0]), int(w.shape[1])
            if tuple(s.shape) == (n, (k + 31) // 32):
                return dequant_mxfp8_1x32_e8m0(w, s, out_dtype=torch.float32)
            return dequant_fp8_e8m0(w, s, block_size=32, out_dtype=torch.float32)
        return w.float()

    wq_a = _deq(f"{prefix}attn.wq_a")
    wq_b = _deq(f"{prefix}attn.wq_b")
    wo_a = _deq(f"{prefix}attn.wo_a")
    wo_b = _deq(f"{prefix}attn.wo_b")
    q_norm_w = loaded[f"{prefix}attn.q_norm.weight"].float()
    attn_norm_w = loaded[f"{prefix}attn_norm.weight"].float()

    n_heads = int(model.cfg.n_heads)
    head_dim = int(model.cfg.head_dim)
    n_groups = int(model.cfg.o_groups)
    o_lora_rank = int(model.cfg.o_lora_rank)
    heads_per_group = n_heads // n_groups

    wq_a_scaled = q_norm_w.unsqueeze(-1) * wq_a
    wq_b_heads = wq_b.reshape(n_heads, head_dim, -1)
    head_norms = wq_b_heads.reshape(n_heads, -1).norm(dim=-1)
    k_sel = min(tap.num_heads, n_heads)
    sel = torch.topk(head_norms, k=k_sel, largest=True, sorted=True).indices.tolist()
    if k_sel < tap.num_heads:
        sel = (sel * ((tap.num_heads + k_sel - 1) // k_sel))[: tap.num_heads]

    sel_idx_t = torch.tensor(sel, dtype=torch.long)
    wq_b_sel = wq_b_heads.index_select(0, sel_idx_t).reshape(tap.num_heads * head_dim, -1)
    wq_sel = wq_b_sel @ wq_a_scaled
    u_q, s_q, vh_q = torch.linalg.svd(wq_sel.float(), full_matrices=False)
    rq = min(tap.q_rank, s_q.numel())

    # Match `dsv41_core.init_global_kv_tap_from_layer39`: unit-RMS `in_norm`, right singular
    # vectors in `q_down`, full spectrum in `q_up`, rescaled to exact Layer-39 query norm.
    q_down_init = torch.zeros_like(tap.q_down.weight, dtype=torch.float32, device="cpu")
    q_up_init = torch.zeros_like(tap.q_up.weight, dtype=torch.float32, device="cpu")
    q_down_init[:rq] = vh_q[:rq, :]
    q_up_init[:, :rq] = u_q[:, :rq] * s_q[:rq].unsqueeze(0)
    q_explained = float((s_q[:rq].pow(2).sum() / s_q.pow(2).sum().clamp_min(1e-12)).item())

    in_norm_rms = attn_norm_w.pow(2).mean().sqrt().clamp_min(1e-6)
    in_norm_unit = attn_norm_w / in_norm_rms
    probe_gen = torch.Generator(device="cpu").manual_seed(0)
    z_probe = torch.randn((64, tap.dim), generator=probe_gen, dtype=torch.float32)
    z_rms = torch.rsqrt(z_probe.square().mean(-1, keepdim=True) + tap.norm_eps)
    x_probe_39 = z_probe * z_rms * attn_norm_w
    q39_low = F.linear(x_probe_39, wq_a)
    q39_low = q39_low * torch.rsqrt(q39_low.square().mean(-1, keepdim=True) + float(tap.norm_eps)) * q_norm_w
    q39_norm = F.linear(q39_low, wq_b_sel).reshape(64, tap.num_heads, head_dim).norm(dim=-1).mean()
    x_probe_tap = z_probe * z_rms * in_norm_unit
    qtap_low = F.linear(x_probe_tap, q_down_init)
    qtap_low = qtap_low * torch.rsqrt(qtap_low.square().mean(-1, keepdim=True) + tap.q_norm.eps)
    qtap_norm = F.linear(qtap_low, q_up_init).reshape(64, tap.num_heads, head_dim).norm(dim=-1).mean()
    if float(qtap_norm.item()) > 1e-12 and float(q39_norm.item()) > 1e-12:
        q_up_init.mul_(q39_norm / qtap_norm)

    wo_a_grp = wo_a.reshape(n_groups, o_lora_rank, heads_per_group, head_dim)
    wo_b_grp = wo_b.reshape(tap.dim, n_groups, o_lora_rank)
    wo_slices = []
    for h_i in sel:
        g = h_i // heads_per_group
        lh = h_i % heads_per_group
        wo_slices.append(wo_b_grp[:, g, :] @ wo_a_grp[g, :, lh, :])
    wo_sel = torch.cat(wo_slices, dim=1)
    u_o, s_o, vh_o = torch.linalg.svd(wo_sel.float(), full_matrices=False)
    ro = min(tap.o_rank, s_o.numel())
    sqrt_so = torch.sqrt(s_o[:ro].clamp_min(1e-12))

    o_down_init = torch.zeros_like(tap.o_down.weight, dtype=torch.float32, device="cpu")
    o_down_init[:ro] = sqrt_so.unsqueeze(1) * vh_o[:ro, :]
    o_explained = float((s_o[:ro].pow(2).sum() / s_o.pow(2).sum().clamp_min(1e-12)).item())

    dev = tap.q_down.weight.device
    tap.in_norm.weight.copy_(in_norm_unit.to(device=dev, dtype=tap.in_norm.weight.dtype))
    tap.q_norm.weight.fill_(1.0)
    tap.q_down.weight.copy_(q_down_init.to(device=dev, dtype=tap.q_down.weight.dtype))
    tap.q_up.weight.copy_(q_up_init.to(device=dev, dtype=tap.q_up.weight.dtype))
    tap.o_down.weight.copy_(o_down_init.to(device=dev, dtype=tap.o_down.weight.dtype))

    sink_val = tap.attn_sink_init if attn_sink_init is None else float(attn_sink_init)
    tap.attn_sink.fill_(sink_val)

    if tap.use_tanh_gate and tap.tap_gate_alpha is not None:
        o_up_raw = torch.zeros_like(tap.o_up.weight, dtype=torch.float32, device="cpu")
        o_up_raw[:, :ro] = u_o[:, :ro] * sqrt_so.unsqueeze(0)
        cur_std = float(o_up_raw.std().clamp_min(1e-12).item())
        o_up_raw.mul_(tap.o_up_init_std / cur_std)
        tap.o_up.weight.copy_(o_up_raw.to(device=dev, dtype=tap.o_up.weight.dtype))
        tap.tap_gate_alpha.zero_()
    else:
        tap.o_up.weight.zero_()

    return {
        "skipped": False,
        "source": "checkpoint_safetensors",
        "selected_heads": sel,
        "q_svd_explained_var": q_explained,
        "o_svd_explained_var": o_explained,
        "o_up_norm": float(tap.o_up.weight.float().norm().item()),
        "attn_sink_mean": float(tap.attn_sink.float().mean().item()),
    }


def _load_stage0_tap_init(model: DSV41Model, stage0_path: str | Path) -> dict[str, Any]:
    """Load Stage-0 Data-PCA + NoPE-decoder warm-start weights into the active `GlobalKVTap`."""
    tap, stage_idx, placement = model.get_global_kv_tap()
    if tap is None:
        raise ValueError("--stage0-tap-init specified, but model does not have GlobalKVTap enabled")
    obj = torch.load(str(stage0_path), map_location="cpu", weights_only=False)
    sd = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    src_prefix = obj.get("tap_prefix") if isinstance(obj, dict) else None
    if not src_prefix:
        cand = [k for k in sd if k.endswith(".o_up.weight")]
        if not cand:
            raise KeyError(f"Could not find *.o_up.weight in Stage-0 init file {stage0_path}")
        src_prefix = cand[0][: -len(".o_up.weight")]
    tap.load_state_dict_from_flat(sd, prefix=src_prefix)
    if dist.is_initialized():
        for p in tap.parameters():
            dist.broadcast(p.data, src=0)
    return {
        "source": str(stage0_path),
        "src_prefix": src_prefix,
        "target_stage_idx": stage_idx,
        "target_placement": placement,
        "meta": obj.get("meta") if isinstance(obj, dict) else None,
    }


def _maybe_svd_init_global_kv_tap(model: DSV41Model, cfg: Stage1TrainConfig) -> dict[str, Any] | None:
    if not cfg.enable_global_kv_tap:
        return None
    if cfg.resume or cfg.init_from:
        return {"skipped": True, "reason": "resume_or_init_from"}
    if cfg.stage0_tap_init:
        return _load_stage0_tap_init(model, cfg.stage0_tap_init)
    if not cfg.global_kv_tap_svd_init:
        return None
    tap, _, _ = model.get_global_kv_tap()
    if tap is None:
        return None
    if len(model.layers) > 0:
        info = init_global_kv_tap_from_layer39(
            model, attn_sink_init=cfg.global_kv_tap_attn_sink_init, force=False
        )
    elif cfg.model_dir:
        info = init_global_kv_tap_from_checkpoint_layer39(
            model, cfg.model_dir, attn_sink_init=cfg.global_kv_tap_attn_sink_init, force=False
        )
    else:
        return {"skipped": True, "reason": "no_backbone_or_model_dir"}

    # Broadcast GlobalKVTap weights from rank 0 so SVD singular vector signs match bit-for-bit across DP/TP.
    if dist.is_initialized() and not info.get("skipped", False):
        for p in tap.parameters():
            dist.broadcast(p.data, src=0)
    return info


# ---------------------------------------------------------------------------
# Component-Stratified Optimizer Param Groups & Online FP32 EMA
# ---------------------------------------------------------------------------


def build_stage1_optimizer_param_groups(
    model: DSV41Model,
    cfg: Stage1TrainConfig,
    resolved_train_mode: str,
    *,
    return_clip_buckets: bool = False,
):
    """Partition trainable parameters into stratified optimizer groups and decoupled main/tap clip buckets.

    GlobalKVTap parameters are partitioned into decoupled param groups (`tap_q_down`, `tap_q_up`,
    `tap_q_vec`, `tap_gate`, `tap_o_down`, `tap_o_up`) and 4 independent `clip_grad_norm` buckets
    (`q`, `gate`, `o_down`, `o_up`) so large `o_up` gradients can never starve `q_down` or `attn_sink`.
    """
    all_params, rep_params = model.trainable_parameters()
    rep_ids = {id(p) for p in rep_params}
    eff_lr = _resolve_base_lr(cfg, resolved_train_mode)
    mk_lr = eff_lr * float(cfg.markov_lr_scale)
    tap_lr = float(cfg.tap_lr)
    use_v4_tap_lrs = bool(
        cfg.use_head_gate
        or cfg.tap_lr_q is not None
        or cfg.tap_lr_gate is not None
        or cfg.tap_lr_o_down is not None
        or cfg.tap_lr_o_up is not None
    )
    lr_q = float(cfg.tap_lr_q) if cfg.tap_lr_q is not None else tap_lr
    lr_q_up = (
        float(cfg.tap_lr_q_up)
        if cfg.tap_lr_q_up is not None
        else (lr_q * 0.25 if int(cfg.freeze_qo_steps) > 0 else lr_q)
    )
    lr_q_vec = float(cfg.tap_lr_q_vec) if cfg.tap_lr_q_vec is not None else (lr_q * 4.0 if use_v4_tap_lrs else lr_q)
    lr_gate = float(cfg.tap_lr_gate) if cfg.tap_lr_gate is not None else (5.0e-3 if cfg.use_head_gate else lr_q)
    lr_o_down = float(cfg.tap_lr_o_down) if cfg.tap_lr_o_down is not None else (5.0e-5 if use_v4_tap_lrs else lr_q)
    lr_o_up = float(cfg.tap_lr_o_up) if cfg.tap_lr_o_up is not None else (5.0e-5 if use_v4_tap_lrs else lr_q)

    wd = float(cfg.weight_decay)
    tap_o_up_wd = float(cfg.tap_o_up_weight_decay)

    use_v4_tap_groups = bool(
        return_clip_buckets
        or use_v4_tap_lrs
        or resolved_train_mode in ("tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn")
    )
    buckets: dict[str, tuple[float, float, list[torch.nn.Parameter]]] = {
        "mtp_dense": (eff_lr, wd, []),
        "mtp_no_decay": (eff_lr, 0.0, []),
        "markov_head": (mk_lr, 0.0, []),
        "confidence_head": (eff_lr, 0.0, []),
        "tap_q_down": (lr_q, wd, []),
        "tap_q_up": (lr_q_up, wd, []),
        "tap_q_vec": (lr_q_vec, 0.0, []),
        "tap_gate": (lr_gate, 0.0, []),
        "tap_o_down": (lr_o_down, wd, []),
        "tap_o_up": (lr_o_up, tap_o_up_wd, []),
        "global_kv_tap_proj": (tap_lr, wd, []),
        "global_kv_tap_o_up": (tap_lr, tap_o_up_wd, []),
        "global_kv_tap_no_decay": (tap_lr, 0.0, []),
    }
    main_params: list[torch.nn.Parameter] = []
    main_rep_params: list[torch.nn.Parameter] = []
    tap_params: list[torch.nn.Parameter] = []
    tap_rep_params: list[torch.nn.Parameter] = []
    tap_clip_buckets: dict[str, tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]] = {
        "q": ([], []),
        "gate": ([], []),
        "o_down": ([], []),
        "o_up": ([], []),
    }

    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_rep = id(p) in rep_ids
        if ".global_kv_tap." in name:
            tap_params.append(p)
            if is_rep:
                tap_rep_params.append(p)
            if name.endswith(".q_down.weight"):
                clip_k = "q"
                grp_k = "tap_q_down" if use_v4_tap_groups else "global_kv_tap_proj"
            elif name.endswith(".q_up.weight"):
                clip_k = "q"
                grp_k = "tap_q_up" if use_v4_tap_groups else "global_kv_tap_proj"
            elif name.endswith(".o_down.weight"):
                clip_k = "o_down"
                grp_k = "tap_o_down" if use_v4_tap_groups else "global_kv_tap_proj"
            elif name.endswith(".o_up.weight"):
                clip_k = "o_up"
                grp_k = "tap_o_up" if use_v4_tap_groups else "global_kv_tap_o_up"
            elif name.endswith(".head_gate") or name.endswith(".tap_gate_alpha"):
                clip_k = "gate"
                grp_k = "tap_gate" if use_v4_tap_groups else "global_kv_tap_no_decay"
            else:
                clip_k = "q"
                grp_k = "tap_q_vec" if use_v4_tap_groups else "global_kv_tap_no_decay"
            buckets[grp_k][2].append(p)
            tap_clip_buckets[clip_k][0].append(p)
            if is_rep:
                tap_clip_buckets[clip_k][1].append(p)
        else:
            main_params.append(p)
            if is_rep:
                main_rep_params.append(p)
            if ".markov_head." in name:
                buckets["markov_head"][2].append(p)
            elif ".confidence_head." in name:
                buckets["confidence_head"][2].append(p)
            elif (
                p.ndim <= 1
                or "norm" in name
                or "attn_sink" in name
                or "tap_gate_alpha" in name
                or name.endswith(".bias")
                or "_base" in name
                or "_scale" in name
            ):
                buckets["mtp_no_decay"][2].append(p)
            else:
                buckets["mtp_dense"][2].append(p)

    # Catch any trainable param not matched via named_parameters (defensive).
    for p in all_params:
        if id(p) not in seen:
            seen.add(id(p))
            main_params.append(p)
            if id(p) in rep_ids:
                main_rep_params.append(p)
            buckets["mtp_dense"][2].append(p)

    param_groups: list[dict[str, Any]] = []
    for gname, (glr, gwd, plist) in buckets.items():
        if plist:
            param_groups.append(
                {
                    "name": gname,
                    "params": plist,
                    "lr": glr,
                    "base_lr": glr,
                    "weight_decay": gwd,
                }
            )
    if return_clip_buckets:
        return param_groups, main_params, main_rep_params, tap_clip_buckets
    return param_groups, main_params, main_rep_params, tap_params, tap_rep_params


class FP32EMAModel:
    """Online FP32 Exponential Moving Average shadow over trainable parameters."""

    def __init__(self, model: DSV41Model, decay: float):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {}
        if self.decay > 0.0:
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.shadow[name] = p.detach().to(dtype=torch.float32).clone()

    @property
    def enabled(self) -> bool:
        return self.decay > 0.0 and len(self.shadow) > 0

    @torch.no_grad()
    def update(self, model: DSV41Model) -> None:
        if not self.enabled:
            return
        self.num_updates += 1
        d = self.decay
        one_minus_d = 1.0 - d
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            buf = self.shadow.get(name)
            if buf is None:
                self.shadow[name] = p.detach().to(dtype=torch.float32).clone()
            else:
                buf.mul_(d).add_(p.detach().to(dtype=torch.float32), alpha=one_minus_d)

    @contextlib.contextmanager
    def apply_to(self, model: DSV41Model) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        backups: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.shadow:
                    backups[name] = p.detach().clone()
                    p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backups:
                        p.copy_(backups[name])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        if not state:
            return
        self.num_updates = int(state.get("num_updates", 0))
        saved_shadow = state.get("shadow") or {}
        for k, v in saved_shadow.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=device, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Checkpoint Save / Resume (Full-Param & LoRA + EMA + Dynamic MTP Layer Prefix)
# ---------------------------------------------------------------------------


def _extract_heads_and_tap_state(
    model: DSV41Model,
    *,
    fold_tap_gate: bool = False,
) -> dict[str, torch.Tensor]:
    """Gather `markov_head`, `confidence_head`, and active `GlobalKVTap` under canonical `mtp.*` keys."""
    mesh = model.mesh
    last_idx = len(model.mtp) - 1
    head_prefix = f"mtp.{last_idx}"
    mtp_last = model.mtp[-1]

    mk_embed = mtp_last.markov_head.embed.full_weight().float().cpu()
    mk_head = mtp_last.markov_head.head.weight.detach().float()
    if mesh.tp_size > 1 and mesh.tp_group is not None and dist.is_initialized():
        parts = [torch.empty_like(mk_head) for _ in range(mesh.tp_size)]
        dist.all_gather(parts, mk_head.contiguous(), group=mesh.tp_group)
        mk_head = torch.cat(parts, dim=0)
    mk_head = mk_head.cpu()
    conf_w = mtp_last.confidence_head.proj.weight.detach().float().cpu()

    heads_dict: dict[str, torch.Tensor] = {
        f"{head_prefix}.markov_head.embed.weight": mk_embed.clone().contiguous(),
        f"{head_prefix}.markov_head.head.weight": mk_head.clone().contiguous(),
        f"{head_prefix}.confidence_head.proj.weight": conf_w.clone().contiguous(),
    }
    tap_mod, tap_stage_idx, _ = model.get_global_kv_tap()
    if tap_mod is not None:
        tap_prefix = f"mtp.{tap_stage_idx}.global_kv_tap"
        has_unfolded = (tap_mod.use_tanh_gate and tap_mod.tap_gate_alpha is not None) or (
            tap_mod.use_head_gate and tap_mod.head_gate is not None
        )
        if fold_tap_gate or not has_unfolded:
            heads_dict.update({k: v.clone() for k, v in tap_mod.export_state_dict(prefix=tap_prefix).items()})
        else:
            # Preserve unfolded `o_down`/`head_gate` and `o_up`/`tap_gate_alpha` so resume matches AdamW state
            # and `merge_stage1_mtp.py` folds both cleanly into the exact 7 Flare keys.
            heads_dict[f"{tap_prefix}.in_norm.weight"] = tap_mod.in_norm.weight.detach().float().cpu().clone().contiguous()
            heads_dict[f"{tap_prefix}.q_down.weight"] = tap_mod.q_down.weight.detach().float().cpu().clone().contiguous()
            heads_dict[f"{tap_prefix}.q_norm.weight"] = tap_mod.q_norm.weight.detach().float().cpu().clone().contiguous()
            heads_dict[f"{tap_prefix}.q_up.weight"] = tap_mod.q_up.weight.detach().float().cpu().clone().contiguous()
            heads_dict[f"{tap_prefix}.attn_sink"] = tap_mod.attn_sink.detach().float().cpu().clone().contiguous()
            heads_dict[f"{tap_prefix}.o_down.weight"] = tap_mod.o_down.weight.detach().float().cpu().clone().contiguous()
            heads_dict[f"{tap_prefix}.o_up.weight"] = tap_mod.o_up.weight.detach().float().cpu().clone().contiguous()
            if tap_mod.use_head_gate and tap_mod.head_gate is not None:
                heads_dict[f"{tap_prefix}.head_gate"] = tap_mod.head_gate.detach().float().cpu().clone().contiguous()
            if tap_mod.use_tanh_gate and tap_mod.tap_gate_alpha is not None:
                heads_dict[f"{tap_prefix}.tap_gate_alpha"] = tap_mod.tap_gate_alpha.detach().float().cpu().clone().contiguous()
    return heads_dict


def _extract_full_mtp_state_dict(model: DSV41Model) -> dict[str, torch.Tensor]:
    """Gather all unsharded FP32 full-parameter non-expert `mtp.*` tensors (excluding experts & `bias_vl`)."""
    mesh = model.mesh
    out: dict[str, torch.Tensor] = {}

    full_linear_param_ids: set[int] = set()
    for mname, mod in model.named_modules():
        if isinstance(mod, FullParamMXFP8Linear) and mname.startswith("mtp."):
            full_linear_param_ids.add(id(mod.weight))
            w_full = mod.full_weight().detach().float().cpu().clone().contiguous()
            out[f"{mname}.weight"] = w_full

    for name, p in model.named_parameters():
        if not name.startswith("mtp.") or not p.requires_grad:
            continue
        if id(p) in full_linear_param_ids:
            continue
        if ".experts." in name or name.endswith(".bias_vl"):
            continue
        if ".markov_head." in name or ".confidence_head." in name or ".global_kv_tap." in name:
            continue
        t = p.detach().float()
        if name.endswith(".attn.attn_sink") and mesh.tp_size > 1 and mesh.tp_group is not None and dist.is_initialized():
            parts = [torch.empty_like(t) for _ in range(mesh.tp_size)]
            dist.all_gather(parts, t.contiguous(), group=mesh.tp_group)
            t = torch.cat(parts, dim=0)
        out[name] = t.cpu().clone().contiguous()

    out.update(_extract_heads_and_tap_state(model, fold_tap_gate=False))
    return out


def _extract_lora_state_dict(model: DSV41Model) -> dict[str, torch.Tensor]:
    lora_state: dict[str, torch.Tensor] = {}
    mesh = model.mesh
    for mod in model.lora_modules():
        a_full, b_full = mod.full_lora_ab()
        if mesh.is_main:
            lora_state[f"base_model.model.{mod.adapter_name}.lora_A.weight"] = a_full.cpu().clone().contiguous()
            lora_state[f"base_model.model.{mod.adapter_name}.lora_B.weight"] = b_full.cpu().clone().contiguous()
    return lora_state


def save_stage1_checkpoint(
    model: DSV41Model,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: Stage1TrainConfig,
    ckpt_dir: Path,
    *,
    ema: FP32EMAModel | None = None,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Save unsharded FP32 Stage 1 weights (full-param, tap_plus_ffn, tap_only, or LoRA), EMA shadow, and optimizer state."""
    mesh = model.mesh
    is_full = any(isinstance(m, FullParamMXFP8Linear) for m in model.modules())
    has_lora = bool(model.lora_modules())
    if cfg.train_mode in ("tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn"):
        resolved_mode = cfg.train_mode
    else:
        resolved_mode = "full" if is_full else ("lora" if has_lora else "tap_only")
    tap_mod, tap_stage_idx, tap_placement = model.get_global_kv_tap()

    if mesh.is_dp_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if is_full:
            full_state = _extract_full_mtp_state_dict(model)
            heads_dict = {
                k: v
                for k, v in full_state.items()
                if ".markov_head." in k or ".confidence_head." in k or ".global_kv_tap." in k
            }
            ema_full_state: dict[str, torch.Tensor] | None = None
            ema_heads_dict: dict[str, torch.Tensor] | None = None
            if ema is not None and ema.enabled and ema.num_updates > 0:
                with ema.apply_to(model):
                    ema_full_state = _extract_full_mtp_state_dict(model)
                ema_heads_dict = {
                    k: v
                    for k, v in ema_full_state.items()
                    if ".markov_head." in k or ".confidence_head." in k or ".global_kv_tap." in k
                }
            if mesh.is_main:
                save_file(full_state, str(ckpt_dir / "mtp_full_non_expert.safetensors"))
                save_file(heads_dict, str(ckpt_dir / "stage1_heads.safetensors"))
                if ema_full_state is not None:
                    save_file(ema_full_state, str(ckpt_dir / "ema_full_non_expert.safetensors"))
                if ema_heads_dict is not None:
                    save_file(ema_heads_dict, str(ckpt_dir / "ema_stage1_heads.safetensors"))
        elif has_lora:
            lora_state = _extract_lora_state_dict(model)
            heads_dict = _extract_heads_and_tap_state(model, fold_tap_gate=False)
            ema_lora_state: dict[str, torch.Tensor] | None = None
            ema_heads_dict = None
            if ema is not None and ema.enabled and ema.num_updates > 0:
                with ema.apply_to(model):
                    ema_lora_state = _extract_lora_state_dict(model)
                    ema_heads_dict = _extract_heads_and_tap_state(model, fold_tap_gate=False)
            if mesh.is_main:
                save_file(lora_state, str(ckpt_dir / "adapter_model.safetensors"))
                adapter_cfg = {
                    "base_model_name_or_path": cfg.model_dir or "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "r": cfg.lora_rank,
                    "lora_alpha": cfg.lora_alpha,
                    "target_modules": sorted(STAGE1_MTP_LORA_TARGETS),
                    "bias": "none",
                    "lora_dropout": 0.0,
                    "use_rslora": False,
                    "use_dora": False,
                    "fan_in_fan_out": False,
                    "inference_mode": True,
                }
                (ckpt_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
                save_file(heads_dict, str(ckpt_dir / "stage1_heads.safetensors"))
                if ema_lora_state is not None:
                    save_file(ema_lora_state, str(ckpt_dir / "ema_adapter_model.safetensors"))
                if ema_heads_dict is not None:
                    save_file(ema_heads_dict, str(ckpt_dir / "ema_stage1_heads.safetensors"))
        else:
            # tap_only mode: save GlobalKVTap + heads only (zero LoRA / full dense copies).
            heads_dict = _extract_heads_and_tap_state(model, fold_tap_gate=False)
            ema_heads_dict = None
            if ema is not None and ema.enabled and ema.num_updates > 0:
                with ema.apply_to(model):
                    ema_heads_dict = _extract_heads_and_tap_state(model, fold_tap_gate=False)
            if mesh.is_main:
                save_file(heads_dict, str(ckpt_dir / "stage1_heads.safetensors"))
                if ema_heads_dict is not None:
                    save_file(ema_heads_dict, str(ckpt_dir / "ema_stage1_heads.safetensors"))

    if mesh.is_main:
        state_payload: dict[str, Any] = {
            "step": step,
            "train_mode": resolved_mode,
            "tap_placement": tap_placement if tap_mod is not None else None,
            "tap_stage_idx": tap_stage_idx if tap_mod is not None else -1,
            "global_kv_index_policy": cfg.global_kv_index_policy,
            "ema_updates": ema.num_updates if ema is not None else 0,
            "config": asdict(cfg),
        }
        if extra_state:
            state_payload.update(extra_state)
        (ckpt_dir / "train_state.json").write_text(json.dumps(state_payload, indent=2), encoding="utf-8")

    if mesh.is_dp_main:
        opt_payload: dict[str, Any] = {
            "step": step,
            "train_mode": resolved_mode,
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if (ema is not None and ema.enabled) else None,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(mesh.device) if mesh.device.type == "cuda" else None,
        }
        save_torch_atomic(opt_payload, ckpt_dir / f"optimizer_tp{mesh.tp_rank}.pt")

    if dist.is_initialized():
        dist.barrier()


def _load_heads_and_tap_into_model(model: DSV41Model, heads: dict[str, torch.Tensor]) -> None:
    mesh = model.mesh
    mtp_last = model.mtp[-1]
    last_idx = len(model.mtp) - 1
    head_prefix = f"mtp.{last_idx}"

    def _pick_optional(suffix: str) -> torch.Tensor | None:
        k_exact = f"{head_prefix}.{suffix}"
        if k_exact in heads:
            return heads[k_exact]
        k_legacy = f"mtp.2.{suffix}"
        if k_legacy in heads:
            return heads[k_legacy]
        return None

    with torch.no_grad():
        mk_e = _pick_optional("markov_head.embed.weight")
        mk_h = _pick_optional("markov_head.head.weight")
        if mk_e is not None and mk_h is not None:
            if mesh.tp_size > 1:
                chunk = mk_e.shape[0] // mesh.tp_size
                mk_e = mk_e.narrow(0, mesh.tp_rank * chunk, chunk)
                mk_h = mk_h.narrow(0, mesh.tp_rank * chunk, chunk)
            mtp_last.markov_head.embed.weight.copy_(mk_e.to(device=mesh.device, dtype=torch.float32))
            mtp_last.markov_head.head.weight.copy_(mk_h.to(device=mesh.device, dtype=torch.float32))
        conf_w = _pick_optional("confidence_head.proj.weight")
        if conf_w is not None:
            mtp_last.confidence_head.proj.weight.copy_(conf_w.to(device=mesh.device, dtype=torch.float32))
        tap_mod, tap_stage_idx, _ = model.get_global_kv_tap()
        if tap_mod is not None:
            tap_prefix = f"mtp.{tap_stage_idx}.global_kv_tap"
            if f"{tap_prefix}.o_up.weight" in heads:
                tap_mod.load_state_dict_from_flat(heads, prefix=tap_prefix)
            else:
                alt = [k for k in heads if ".global_kv_tap.o_up.weight" in k]
                if alt:
                    tap_mod.load_state_dict_from_flat(heads, prefix=alt[0][: -len(".o_up.weight")])


def load_stage1_checkpoint(
    model: DSV41Model,
    optimizer: torch.optim.Optimizer,
    ckpt_dir: Path,
    *,
    load_optimizer: bool = True,
    ema: FP32EMAModel | None = None,
    use_ema_weights: bool = False,
) -> int:
    """Restore Stage 1 weights (full-parameter, tap_plus_ffn, tap_only, or LoRA), EMA shadow, and optimizer state."""
    mesh = model.mesh
    is_full_model = any(isinstance(m, FullParamMXFP8Linear) for m in model.modules())
    has_lora_model = bool(model.lora_modules())
    full_path = ckpt_dir / ("ema_full_non_expert.safetensors" if use_ema_weights else "mtp_full_non_expert.safetensors")
    if use_ema_weights and not full_path.is_file():
        full_path = ckpt_dir / "mtp_full_non_expert.safetensors"

    if is_full_model and full_path.is_file():
        full_state = load_file(str(full_path), device="cpu")
        full_linear_param_ids: set[int] = set()
        with torch.no_grad():
            for mname, mod in model.named_modules():
                if isinstance(mod, FullParamMXFP8Linear) and mname.startswith("mtp."):
                    full_linear_param_ids.add(id(mod.weight))
                    w_key = f"{mname}.weight"
                    if w_key not in full_state:
                        raise KeyError(f"Full checkpoint {full_path} missing {w_key!r}")
                    w_src = full_state[w_key]
                    if mod.tp_size > 1:
                        if mod.parallel_mode == "column":
                            chunk = w_src.shape[0] // mod.tp_size
                            w_src = w_src.narrow(0, mesh.tp_rank * chunk, chunk)
                        elif mod.parallel_mode == "row":
                            chunk = w_src.shape[1] // mod.tp_size
                            w_src = w_src.narrow(1, mesh.tp_rank * chunk, chunk)
                    mod.weight.copy_(w_src.to(device=mesh.device, dtype=mod.weight.dtype))
            for name, p in model.named_parameters():
                if not name.startswith("mtp.") or not p.requires_grad or id(p) in full_linear_param_ids:
                    continue
                if ".markov_head." in name or ".confidence_head." in name or ".global_kv_tap." in name:
                    continue
                if name in full_state:
                    t_src = full_state[name]
                    if name.endswith(".attn.attn_sink") and mesh.tp_size > 1:
                        chunk = t_src.shape[0] // mesh.tp_size
                        t_src = t_src.narrow(0, mesh.tp_rank * chunk, chunk)
                    p.copy_(t_src.to(device=mesh.device, dtype=p.dtype))
        _load_heads_and_tap_into_model(model, full_state)
    else:
        if has_lora_model:
            lora_path = ckpt_dir / ("ema_adapter_model.safetensors" if use_ema_weights else "adapter_model.safetensors")
            if use_ema_weights and not lora_path.is_file():
                lora_path = ckpt_dir / "adapter_model.safetensors"
            if lora_path.is_file():
                lora_state = load_file(str(lora_path), device="cpu")
                for mod in model.lora_modules():
                    a_key = f"base_model.model.{mod.adapter_name}.lora_A.weight"
                    b_key = f"base_model.model.{mod.adapter_name}.lora_B.weight"
                    mod.load_full_lora_ab(lora_state[a_key], lora_state[b_key])

        heads_path = ckpt_dir / ("ema_stage1_heads.safetensors" if use_ema_weights else "stage1_heads.safetensors")
        if use_ema_weights and not heads_path.is_file():
            heads_path = ckpt_dir / "stage1_heads.safetensors"
        heads = load_file(str(heads_path), device="cpu")
        _load_heads_and_tap_into_model(model, heads)

    opt_path = ckpt_dir / f"optimizer_tp{mesh.tp_rank}.pt"
    state_json = ckpt_dir / "train_state.json"
    step = int(json.loads(state_json.read_text(encoding="utf-8"))["step"]) if (load_optimizer and state_json.is_file()) else 0
    if load_optimizer and opt_path.is_file():
        payload = torch.load(str(opt_path), map_location="cpu", weights_only=False)
        saved_opt = payload["optimizer"]
        if len(optimizer.param_groups) == len(saved_opt.get("param_groups", [])):
            optimizer.load_state_dict(saved_opt)
        else:
            # Handle 1-group <-> component-stratified group count mismatch cleanly without crashing.
            cur_total = sum(len(g["params"]) for g in optimizer.param_groups)
            sav_total = sum(len(g["params"]) for g in saved_opt.get("param_groups", []))
            if cur_total == sav_total and cur_total > 0:
                saved_flat_ids = [pid for g in saved_opt["param_groups"] for pid in g["params"]]
                cur_flat_params = [p for g in optimizer.param_groups for p in g["params"]]
                saved_state = saved_opt.get("state", {})
                for pid, p in zip(saved_flat_ids, cur_flat_params):
                    st = saved_state.get(pid)
                    if st is None:
                        continue
                    ok_shapes = all(
                        (not isinstance(v, torch.Tensor)) or v.ndim == 0 or tuple(v.shape) == tuple(p.shape)
                        for v in st.values()
                    )
                    if ok_shapes:
                        optimizer.state[p] = {
                            k: (v.to(device=p.device) if isinstance(v, torch.Tensor) else v)
                            for k, v in st.items()
                        }
        if ema is not None and payload.get("ema"):
            ema.load_state_dict(payload["ema"], device=mesh.device)
        if mesh.is_dp_main:
            saved_cpu_rng = payload.get("cpu_rng")
            if isinstance(saved_cpu_rng, torch.Tensor):
                try:
                    torch.set_rng_state(saved_cpu_rng.cpu())
                except Exception:
                    pass
            saved_cuda_rng = payload.get("cuda_rng")
            if mesh.device.type == "cuda" and isinstance(saved_cuda_rng, torch.Tensor):
                try:
                    torch.cuda.set_rng_state(saved_cuda_rng.cpu(), device=mesh.device)
                except Exception:
                    pass
    elif ema is not None and ema.enabled:
        # Fresh warm-start from weights: re-sync EMA shadow to loaded weights.
        for name, p in model.named_parameters():
            if name in ema.shadow:
                ema.shadow[name].copy_(p.detach().to(dtype=torch.float32))
    return step


# ---------------------------------------------------------------------------
# Periodic Dual-Context Validation (`<8K` short & `>=16K` long, Uncond. S(1..7))
# ---------------------------------------------------------------------------


def _select_validation_rows(
    val_ds: CachedTapDataset,
    *,
    dp_rank: int,
    dp_size: int,
    max_windows: int,
    val_short_max_len: int = 8192,
    val_long_min_len: int = 16384,
    prefer_t1_short: bool = True,
) -> tuple[list[tuple[int, int]], bool]:
    """Stratified 50/50 selection of (<val_short_max_len [on-policy t1 if present], >=val_long_min_len) rows."""
    n_eval = min(len(val_ds), max(1, int(max_windows)))
    if n_eval == 0:
        return [], False

    if len(val_ds.paths) <= 16:
        scan_sids = list(range(len(val_ds.paths)))
    else:
        s_cands, l_cands = [], []
        long_thr = int(val_long_min_len)
        short_thr = int(val_short_max_len)
        for si, sp in enumerate(val_ds.paths):
            mp = sp.with_suffix(".meta.json")
            has_short = False
            has_long = False
            if mp.is_file():
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    t1 = int(m.get("t1_window_count", 0))
                    max_l = m.get("max_eff_len")
                    min_l = m.get("min_eff_len")
                    if long_thr <= 8192:
                        if "long_8k_window_count" in m:
                            has_long = int(m["long_8k_window_count"]) > 0
                        elif max_l is not None:
                            has_long = int(max_l) >= long_thr
                        else:
                            has_long = True
                    elif long_thr >= 16384:
                        if "long_16k_window_count" in m:
                            has_long = int(m["long_16k_window_count"]) > 0
                        elif max_l is not None:
                            has_long = int(max_l) >= long_thr
                        else:
                            has_long = True
                    else:
                        if max_l is not None:
                            has_long = int(max_l) >= long_thr
                        elif "long_8k_window_count" in m:
                            has_long = int(m["long_8k_window_count"]) > 0
                        else:
                            has_long = True
                    if min_l is not None:
                        has_short = int(min_l) < short_thr
                    elif t1 > 0:
                        has_short = True
                except Exception:
                    has_short = True
                    has_long = True
            else:
                has_short = True
                has_long = True
            if has_long:
                l_cands.append(si)
            if has_short:
                s_cands.append(si)
        if s_cands or l_cands:
            scan_sids = list(dict.fromkeys(s_cands[:8] + l_cands[:8]))
        else:
            scan_sids = list(range(min(16, len(val_ds.paths))))

    short_t1: list[tuple[int, int]] = []
    short_any: list[tuple[int, int]] = []
    long_rows: list[tuple[int, int]] = []
    other_rows: list[tuple[int, int]] = []
    for si in scan_sids:
        sh = val_ds._load_shard(si)
        pl = (
            sh["prefix_len"].detach().cpu().numpy()
            if "prefix_len" in sh
            else sh["block_positions"][:, 0].detach().cpu().numpy()
        )
        tl = sh["record_total_len"].detach().cpu().numpy() if "record_total_len" in sh else pl
        eff_l = np.maximum(pl, tl)
        rt = sh["record_temperature"].detach().cpu().numpy() if "record_temperature" in sh else None
        for wi in range(int(eff_l.shape[0])):
            p = int(eff_l[wi])
            if p < int(val_short_max_len):
                short_any.append((si, wi))
                if rt is not None and abs(float(rt[wi]) - 1.0) < 1e-3:
                    short_t1.append((si, wi))
            elif p >= int(val_long_min_len):
                long_rows.append((si, wi))
            else:
                other_rows.append((si, wi))

    use_t1_short = bool(prefer_t1_short and len(short_t1) > 0)
    short_pool = short_t1 if use_t1_short else short_any

    def _stride_take(pool: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        if k <= 0 or not pool:
            return []
        if len(pool) <= k:
            return list(pool)
        st = max(1, len(pool) // k)
        return [pool[i] for i in range(0, len(pool), st)][:k]

    if short_pool and long_rows:
        n_s = min(len(short_pool), max(1, n_eval // 2))
        n_l = min(len(long_rows), n_eval - n_s)
        n_s = min(len(short_pool), n_eval - n_l)
        chosen = _stride_take(short_pool, n_s) + _stride_take(long_rows, n_l)
    elif short_pool:
        chosen = _stride_take(short_pool, n_eval)
    elif long_rows:
        chosen = _stride_take(long_rows, n_eval)
    else:
        chosen = _stride_take(other_rows, n_eval)
    return chosen[dp_rank::dp_size], use_t1_short


@torch.no_grad()
def evaluate_dual_context_validation(
    model: DSV41Model,
    val_ds: CachedTapDataset,
    cfg: Stage1TrainConfig,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate active-QAT model on held-out short (`<8K`) and long (`>=16K`) cached validation windows.

    Computes validation loss, expected acceptance length (`val_short_al`, `val_long_al`,
    `val_dual_score = 0.5 * (val_short_al + val_long_al)`), and unconditional depth-wise
    survival `S(1..min(7, block_len))`.
    """
    mesh = model.mesh
    device = mesh.device
    was_training = model.training
    model.eval()
    noise_id = model.cfg.dspark_noise_token_id
    vocab_size = model.cfg.vocab_size
    noise_col = torch.arange(vocab_size, device=device) == noise_id
    eval_rows, use_t1_short = _select_validation_rows(
        val_ds,
        dp_rank=mesh.dp_rank,
        dp_size=mesh.dp_size,
        max_windows=cfg.val_max_windows,
        val_short_max_len=cfg.val_short_max_len,
        val_long_min_len=cfg.val_long_min_len,
        prefer_t1_short=True,
    )

    k_max = 7
    short_stats = torch.zeros(3 + k_max, dtype=torch.float64, device=device)  # [n, loss_sum, al_sum, S(1..7)...]
    long_stats = torch.zeros(3 + k_max, dtype=torch.float64, device=device)
    all_stats = torch.zeros(3 + k_max, dtype=torch.float64, device=device)
    # Tap diagnostics: [short_n, short_sink_sum, long_n, long_sink_sum, long_l37_top1_sum, long_l37_n]
    tap_diag = torch.zeros(6, dtype=torch.float64, device=device)
    tap_mod, _, _ = model.get_global_kv_tap()
    eff_k = min(k_max, cfg.block_len)

    try:
        for i0 in range(0, len(eval_rows), max(1, batch_size)):
            chunk = eval_rows[i0 : i0 + max(1, batch_size)]
            tb = val_ds.get_shard_rows(chunk, device)
            if "teacher_hidden" not in tb:
                continue
            if "main_hidden_scale" in tb:
                main_win = _dequantize_tap_fp8(tb["main_hidden_win"].to(device), tb["main_hidden_scale"].to(device), dtype=torch.bfloat16)
            else:
                main_win = tb["main_hidden_win"].to(device=device, dtype=torch.bfloat16)
            main_pos = tb["main_positions"].long().to(device)
            main_valid = tb["main_valid"].bool().to(device)
            block_pos = tb["block_positions"].long().to(device)
            prev_tokens = tb["prev_tokens"].long().to(device)
            targets = tb["targets"].long().to(device)
            valid = tb["valid"].bool().to(device)
            prefix_lens = tb["prefix_len"].long().to(device) if "prefix_len" in tb else block_pos[:, 0].long()
            record_total_len = tb["record_total_len"].long().to(device) if "record_total_len" in tb else prefix_lens
            eff_ctx_lens = torch.maximum(prefix_lens, record_total_len)
            is_t1_mask = (
                (tb["record_temperature"].to(device=device, dtype=torch.float32) - 1.0).abs() < 1e-3
                if "record_temperature" in tb
                else None
            )
            if "global_kv" in tb:
                if "global_kv_scale" in tb:
                    gkv = _dequantize_tap_fp8(tb["global_kv"].to(device), tb["global_kv_scale"].to(device), dtype=torch.bfloat16)
                else:
                    gkv = tb["global_kv"].to(device=device, dtype=torch.bfloat16)
            else:
                gkv = None
            gkv_valid = tb["global_kv_valid"].bool().to(device) if "global_kv_valid" in tb else None
            gkv_pos = tb["global_kv_positions"].long().to(device) if "global_kv_positions" in tb else None

            bl = prev_tokens.shape[1]
            eff_k = min(k_max, bl)
            teacher_logits = model.head(tb["teacher_hidden"].to(device))
            block_embeds = _make_dspark_block_embeds(model, prev_tokens[:, 0], bl, noise_id, None)
            want_lp = tap_mod is not None and gkv is not None and gkv_valid is not None
            mtp_res = model.forward_dspark_mtp(
                main_win,
                main_pos,
                main_valid,
                block_embeds,
                block_pos,
                valid,
                global_kv=gkv,
                global_kv_valid=gkv_valid,
                global_kv_positions=gkv_pos,
                prefix_lens=eff_ctx_lens,
                use_checkpointing=False,
                return_router_kl=False,
                return_tap_logprobs=want_lp,
            )
            if want_lp:
                pre_norm_h, normed_h, tap_extras = mtp_res  # type: ignore[misc]
                val_tap_lp = tap_extras.get("tap_log_probs")
            else:
                pre_norm_h, normed_h = mtp_res  # type: ignore[misc]
                val_tap_lp = None
            q_draft = model.compute_draft_logits(normed_h).masked_fill(noise_col, -1e4)
            markov_bias, markov_embed = model.mtp[-1].markov_head(prev_tokens)
            q_markov = (q_draft + markov_bias).masked_fill(noise_col, -1e4)
            conf_logit = model.mtp[-1].confidence_head(pre_norm_h, markov_embed)

            if cfg.loss_type == "forward_kl":
                v3 = compute_exact_forward_kl_loss(
                    q_markov, teacher_logits, valid, noise_id=noise_id, temperature=cfg.temperature
                )
            else:
                v_loss_type = cfg.loss_type if cfg.loss_type in V3_LOSS_TYPES else "dpal_lk"
                v3 = localspark_v3_distill_loss(
                    q_markov,
                    q_draft,
                    teacher_logits,
                    valid,
                    targets=targets,
                    conf_logits=conf_logit,
                    is_t1_mask=is_t1_mask,
                    loss_type=v_loss_type,
                    temperature=cfg.temperature,
                    lk_eta=cfg.lk_eta,
                    lk_lambda=cfg.lk_lambda,
                    beta_base=cfg.beta_base,
                    lambda_conf=cfg.lambda_conf,
                    enable_dreal=(cfg.enable_dreal or v_loss_type == "dreal_lk"),
                    dreal_weight=cfg.dreal_weight,
                    use_checkpointing=False,
                )
            active = valid.any(dim=-1)
            alpha_mk = v3["alpha_markov"]  # [W, bl]
            surv = (alpha_mk * valid.float()).cumprod(dim=-1)  # [W, bl] unconditional depth survival S(1..bl)
            unit_l = v3["unit_loss"].double()
            unit_al = v3["expected_accept_len"].double()

            def _accum(target_vec: torch.Tensor, mask: torch.Tensor) -> None:
                m = mask & active
                cnt = int(m.sum().item())
                if cnt == 0:
                    return
                mf = m.double()
                target_vec[0] += float(cnt)
                target_vec[1] += float((unit_l * mf).sum().item())
                target_vec[2] += float((unit_al * mf).sum().item())
                for d in range(eff_k):
                    target_vec[3 + d] += float((surv[:, d].double() * mf).sum().item())

            _accum(all_stats, active)
            short_mask = eff_ctx_lens < int(cfg.val_short_max_len)
            if use_t1_short and is_t1_mask is not None:
                short_mask = short_mask & is_t1_mask
            long_mask = eff_ctx_lens >= int(cfg.val_long_min_len)
            _accum(short_stats, short_mask)
            _accum(long_stats, long_mask)

            if val_tap_lp is not None and val_tap_lp.size(-1) > 1:
                probs_ext = val_tap_lp.float().exp()
                sink_win = (probs_ext[..., -1].mean(dim=-1) * valid.float()).sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)
                sm = short_mask & active
                lm = long_mask & active
                if bool(sm.any()):
                    tap_diag[0] += float(sm.sum().item())
                    tap_diag[1] += float((sink_win * sm.float()).sum().item())
                if bool(lm.any()):
                    tap_diag[2] += float(lm.sum().item())
                    tap_diag[3] += float((sink_win * lm.float()).sum().item())
                    if "l37_attn_idx" in tb:
                        n_kv_v = val_tap_lp.size(-1) - 1
                        top1_idx = tb["l37_attn_idx"][..., :1].to(device=device, dtype=torch.long).clamp(0, n_kv_v - 1)
                        p_on_top1 = probs_ext[..., :n_kv_v].gather(-1, top1_idx).squeeze(-1).mean(dim=-1)  # [W, bl]
                        top1_win = (p_on_top1 * valid.float()).sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)
                        tap_diag[4] += float((top1_win * lm.float()).sum().item())
                        tap_diag[5] += float(lm.sum().item())
    finally:
        if was_training:
            model.train()

    stacked = torch.stack([all_stats, short_stats, long_stats], dim=0)
    mesh.all_reduce_dp_tensor(stacked)
    mesh.all_reduce_dp_tensor(tap_diag)
    a_v, s_v, l_v = stacked[0].tolist(), stacked[1].tolist(), stacked[2].tolist()
    td_v = tap_diag.tolist()

    def _summarize(vec: list[float]) -> tuple[int, float | None, float | None, list[float]]:
        n = int(round(vec[0]))
        if n <= 0:
            return 0, None, None, []
        return n, vec[1] / n, vec[2] / n, [round(vec[3 + d] / n, 4) for d in range(eff_k)]

    n_all, val_loss, val_al, all_s = _summarize(a_v)
    n_short, short_loss, short_al, short_s = _summarize(s_v)
    n_long, long_loss, long_al, long_s = _summarize(l_v)

    if short_al is not None and long_al is not None:
        dual_score = 0.5 * (short_al + long_al)
    elif short_al is not None:
        dual_score = short_al
    elif long_al is not None:
        dual_score = long_al
    else:
        dual_score = val_al if val_al is not None else 0.0

    val_out: dict[str, Any] = {
        "val_n": n_all,
        "val_loss": val_loss,
        "val_al": val_al,
        "val_s1_7": all_s,
        "val_short_n": n_short,
        "val_short_loss": short_loss,
        "val_short_al": short_al,
        "val_short_s1_7": short_s,
        "val_long_n": n_long,
        "val_long_loss": long_loss,
        "val_long_al": long_al,
        "val_long_s1_7": long_s,
        "val_short_t1_only": use_t1_short,
        "val_dual_score": dual_score,
    }
    if td_v[0] > 0:
        val_out["val_short_sink_pct"] = round(100.0 * td_v[1] / td_v[0], 2)
    if td_v[2] > 0:
        val_out["val_long_sink_pct"] = round(100.0 * td_v[3] / td_v[2], 2)
    if td_v[5] > 0:
        val_out["val_long_l37_top1_mass_pct"] = round(100.0 * td_v[4] / td_v[5], 2)
    if tap_mod is not None and tap_mod.use_head_gate and tap_mod.head_gate is not None:
        hg = tap_mod.head_gate.detach().float()
        val_out["tap_head_gate_mean"] = round(float(hg.mean().item()), 4)
        val_out["tap_head_gate_abs_mean"] = round(float(hg.abs().mean().item()), 4)
    return val_out


# ---------------------------------------------------------------------------
# Main Training Entrypoint (Reusable Programmatically in Smoke & Integration Tests)
# ---------------------------------------------------------------------------


def run_stage1_training(
    cfg: Stage1TrainConfig,
    *,
    model_override: DSV41Model | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (`SoloDSpark`) training or tap capture; returns summary metrics."""
    is_cached = cfg.mode in CACHED_STAGE1_MODES
    # Hard D4 oracle-verifier leakage guard in cached_dp8 / train_cached_dp mode.
    if is_cached and int(cfg.passes) > 1 and not bool(cfg.allow_unsafe_cached_passes):
        raise ValueError(
            f"Blocked unsafe {cfg.mode} run with passes={cfg.passes} > 1 (D4 oracle verifier leakage). "
            "Use --block-len 8 --passes 1 for Flare parity, or pass --allow-unsafe-cached-passes explicitly."
        )

    if torch.cuda.is_available() and cfg.device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if cfg.compile_ops:
        enable_compiled_hot_ops()

    tp_size = 1 if is_cached else cfg.tp_size
    mesh = model_override.mesh if model_override is not None else ProcessMesh.setup(tp_size, cfg.device)
    resolved_train_mode = _resolve_train_mode(cfg, model_override)

    is_eval_only = (cfg.mode != "capture_taps") and (int(cfg.max_steps) == 0)
    eff_tap_tanh_gate = (
        (not bool(cfg.use_head_gate))
        if cfg.global_kv_tap_tanh_gate is None
        else bool(cfg.global_kv_tap_tanh_gate)
    )

    def _apply_train_mode(m: DSV41Model) -> dict[str, Any] | None:
        if cfg.mode == "capture_taps":
            set_module_fp8_qat(m, cfg.fp8_qat, qat_granularity=cfg.qat_granularity)
            return None
        if is_eval_only:
            for p in m.parameters():
                p.requires_grad_(False)
            return {"eval_only": True, "trainable_params": 0}
        if resolved_train_mode == "full":
            return enable_full_mtp_finetune(
                m,
                fp8_qat=cfg.fp8_qat,
                qat_granularity=cfg.qat_granularity,
                include_markov=True,
                include_confidence=True,
                snapshot_base_routers=True,
            )
        if resolved_train_mode == "tap_only":
            return enable_tap_only_finetune(m)
        if resolved_train_mode == "tap_plus_mtp2_ffn":
            return enable_tap_plus_mtp_ffn_finetune(
                m,
                stage_indices=(len(m.mtp) - 1,),
                fp8_qat=cfg.fp8_qat,
                qat_granularity=cfg.qat_granularity,
                snapshot_base_routers=True,
            )
        if resolved_train_mode == "tap_plus_mtp12_ffn":
            st_pair = (max(0, len(m.mtp) - 2), len(m.mtp) - 1)
            return enable_tap_plus_mtp_ffn_finetune(
                m,
                stage_indices=st_pair,
                fp8_qat=cfg.fp8_qat,
                qat_granularity=cfg.qat_granularity,
                snapshot_base_routers=True,
            )
        set_module_fp8_qat(m, cfg.fp8_qat, qat_granularity=cfg.qat_granularity)
        return None

    if model_override is not None:
        model = model_override
        mode_info = _apply_train_mode(model)
    else:
        mcfg = DSV41Config.from_checkpoint_dir(cfg.model_dir, max_seq_len=cfg.max_seq_len)
        engram_tmap = build_engram_token_map(cfg.model_dir, mcfg) if not is_cached else None
        use_lora_targets = (
            STAGE1_MTP_LORA_TARGETS if (resolved_train_mode == "lora" and not is_eval_only) else None
        )
        model = DSV41Model(
            mcfg,
            mesh,
            build_backbone=(not is_cached),
            build_mtp=(cfg.mode != "capture_taps"),
            backbone_lora_targets=None,
            mtp_lora_targets=use_lora_targets,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            fp8_qat=(cfg.fp8_qat and not is_eval_only),
            qat_granularity=cfg.qat_granularity,
            train_mtp_heads=(
                (not is_eval_only)
                and resolved_train_mode in ("full", "lora", "tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn")
            ),
            enable_global_kv_tap=cfg.enable_global_kv_tap,
            global_kv_tap_placement=cfg.tap_placement,
            global_kv_tap_heads=cfg.global_kv_tap_heads,
            global_kv_tap_rank=cfg.global_kv_tap_rank,
            global_kv_tap_attn_sink_init=cfg.global_kv_tap_attn_sink_init,
            global_kv_tap_use_tanh_gate=eff_tap_tanh_gate,
            global_kv_tap_use_head_gate=cfg.use_head_gate,
            global_kv_tap_head_gate_init=cfg.head_gate_init,
            global_kv_tap_inner_dropout_p=cfg.inner_dropout_p,
            global_kv_tap_dropout_p=cfg.global_kv_tap_dropout_p,
            global_kv_tap_long_ctx_threshold=cfg.long_ctx_min_len,
            global_kv_tap_max_lag=cfg.global_kv_tap_max_lag,
            use_native_kernels=cfg.use_native_kernels,
            engram_token_map=engram_tmap,
        )
        load_dsv41_hf_checkpoint(model, cfg.model_dir, mtp_only=is_cached)
        if cfg.base_mtp_merged and cfg.mode != "capture_taps":
            from eval_localspark_al import load_mtp_merged_into_model

            load_stats = load_mtp_merged_into_model(model, cfg.base_mtp_merged, skip_global_kv_tap=True)
            if mesh.is_main:
                print(f"[stage1] Loaded --base-mtp-merged ({cfg.base_mtp_merged}): {load_stats}", flush=True)
        mode_info = _apply_train_mode(model)
    if mode_info is not None and mesh.is_main:
        print(f"[stage1] Train mode ({resolved_train_mode}): {json.dumps(mode_info)}", flush=True)

    if cfg.mode == "capture_taps":
        default_win = (
            cfg.capture_windows_per_seq
            if cfg.capture_windows_per_seq is not None
            else (cfg.windows_per_seq if cfg.windows_per_seq is not None else cfg.capture_windows_short)
        )
        dataset = SoloSpecCorpusDataset(
            cfg.corpus_path,
            windows=int(default_win),
            min_remaining=cfg.min_remaining,
            reach=cfg.passes * cfg.block_len + 1,
            seed=cfg.seed,
            max_completion_tokens=cfg.max_completion_tokens,
            forbidden_completion_ids=(model.cfg.dspark_noise_token_id,),
        )
        out_taps = capture_stage1_taps(model, dataset, cfg)
        return {"mode": "capture_taps", "taps_dir": str(out_taps)}

    # Configure GlobalKVTap dropout/lag/threshold and optional Stage-0 or Layer-39 SVD warm-start.
    tap_mod, tap_stage_idx, tap_placement = model.get_global_kv_tap()
    if tap_mod is not None:
        tap_mod.tap_dropout_p = float(cfg.global_kv_tap_dropout_p)
        tap_mod.tap_dropout_long_ctx_threshold = int(cfg.long_ctx_min_len)
        tap_mod.inner_dropout_p = float(cfg.inner_dropout_p)
        tap_mod.max_lag = int(cfg.global_kv_tap_max_lag)
    svd_info = _maybe_svd_init_global_kv_tap(model, cfg)
    if svd_info is not None and mesh.is_main:
        print(f"[stage1] GlobalKVTap init ({tap_placement}, stage={tap_stage_idx}): {json.dumps(svd_info)}", flush=True)

    # Configure Flare v0.7.5+ serving-parity quantizers.
    parity_cfg = _resolve_parity_flags(cfg)
    dh_shards = 4 if (model.head.weight.shape[0] % 4 == 0) else 1
    parity_info = set_serving_parity_quantizers(
        model,
        nvfp4_global_kv=parity_cfg["nvfp4_global_kv"],
        fp8_markov_head=parity_cfg["fp8_markov_head"],
        nvfp4_draft_head=parity_cfg["nvfp4_draft_head"],
        draft_head_w4a4_prob=parity_cfg["draft_head_w4a4_prob"],
        draft_head_tp_shards=dh_shards,
        fp8_main_kv=parity_cfg["fp8_main_kv"],
    )
    if mesh.is_main and any(parity_cfg.values()):
        print(f"[stage1] Serving-parity quantizers: {json.dumps(parity_info)}", flush=True)

    param_groups, main_params, main_rep_params, tap_clip_buckets = build_stage1_optimizer_param_groups(
        model, cfg, resolved_train_mode, return_clip_buckets=True
    )
    tap_params = [p for plist, _ in tap_clip_buckets.values() for p in plist]
    tap_rep_params = [p for _, rlist in tap_clip_buckets.values() for p in rlist]
    all_params = main_params + tap_params
    rep_params = main_rep_params + tap_rep_params

    if int(cfg.max_steps) == 0 and is_cached and cfg.val_taps_dir:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        val_ds_only = CachedTapDataset(
            cfg.val_taps_dir,
            max_open_shards=4,
            length_weight_alpha=None,
            long_min_len=cfg.long_ctx_min_len,
        )
        if cfg.init_from:
            init_p = Path(cfg.init_from)
            init_ema = False
            if (init_p / "train_state.json").is_file():
                try:
                    init_ema = bool(json.loads((init_p / "train_state.json").read_text(encoding="utf-8")).get("best_dual_is_ema", False))
                except Exception:
                    init_ema = False
            dummy_opt = torch.optim.SGD([torch.zeros(1)], lr=0.0)
            load_stage1_checkpoint(model, dummy_opt, init_p, load_optimizer=False, ema=None, use_ema_weights=init_ema)
        val_res0 = evaluate_dual_context_validation(model, val_ds_only, cfg, batch_size=max(1, cfg.seqs_per_microbatch))
        if mesh.is_main:
            s0_row = {"step": 0, **val_res0}
            line0 = json.dumps(s0_row)
            print(line0, flush=True)
            (out_dir / "val_step0.json").write_text(json.dumps(s0_row, indent=2), encoding="utf-8")
            with (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(line0 + "\n")
        return {"steps": 0, "val_metrics": val_res0, "output_dir": str(out_dir)}

    use_fused = mesh.device.type == "cuda"
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(cfg.beta1, cfg.beta2),
        fused=use_fused,
    )
    ema = FP32EMAModel(model, decay=cfg.ema_decay)

    start_step = 0
    if cfg.resume:
        start_step = load_stage1_checkpoint(model, optimizer, Path(cfg.resume), load_optimizer=True, ema=ema)
    elif cfg.init_from:
        init_p = Path(cfg.init_from)
        init_use_ema = False
        if (init_p / "train_state.json").is_file():
            try:
                init_use_ema = bool(
                    json.loads((init_p / "train_state.json").read_text(encoding="utf-8")).get("best_dual_is_ema", False)
                )
            except Exception:
                init_use_ema = False
        load_stage1_checkpoint(
            model, optimizer, init_p, load_optimizer=False, ema=ema, use_ema_weights=init_use_ema
        )
        if mesh.is_main:
            print(f"[stage1] Initialized weights from {init_p} (use_ema_weights={init_use_ema})", flush=True)

    # Broadcast all trainable parameters and EMA shadow from DP rank 0 before step 1 so
    # randomly initialized modules (LoRA A, GlobalKVTap without SVD, heads) match across DP replicas.
    if mesh.dp_size > 1 and mesh.dp_group is not None and dist.is_initialized():
        dp_src = (
            dist.get_global_rank(mesh.dp_group, 0)
            if hasattr(dist, "get_global_rank")
            else int(mesh.tp_rank)
        )
        with torch.no_grad():
            for p in all_params:
                dist.broadcast(p.data, src=dp_src, group=mesh.dp_group)
            if ema.enabled:
                for k in sorted(ema.shadow.keys()):
                    dist.broadcast(ema.shadow[k], src=dp_src, group=mesh.dp_group)

    # Ensure deterministic per-rank stochasticity (tap dropout, lag sampling, serving-parity masks)
    # without clobbering DP-main RNG state restored on resume.
    if not (cfg.resume and mesh.is_dp_main):
        rank_seed = int(cfg.seed) + int(mesh.global_rank) * 1009 + int(start_step) * 97
        torch.manual_seed(rank_seed)
        if mesh.device.type == "cuda":
            torch.cuda.manual_seed(rank_seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preempted = {"flag": False}

    def _handle_sig(_signum, _frame):
        preempted["flag"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGUSR1, _handle_sig)

    is_live = cfg.mode in LIVE_STAGE1_MODES
    val_ds: CachedTapDataset | None = None
    if cfg.val_taps_dir and Path(cfg.val_taps_dir).is_dir() and list(Path(cfg.val_taps_dir).glob("taps_*.pt")):
        val_ds = CachedTapDataset(
            cfg.val_taps_dir,
            max_open_shards=4,
            length_weight_alpha=None,
            long_min_len=cfg.long_ctx_min_len,
        )

    if is_live:
        live_win = cfg.windows_per_seq if cfg.windows_per_seq is not None else 8
        dataset = SoloSpecCorpusDataset(
            cfg.corpus_path,
            windows=int(live_win),
            min_remaining=cfg.min_remaining,
            reach=cfg.passes * cfg.block_len + 1,
            seed=cfg.seed,
            max_completion_tokens=cfg.max_completion_tokens,
            forbidden_completion_ids=(model.cfg.dspark_noise_token_id,),
        )
        total_draws = cfg.max_steps * mesh.dp_size * cfg.grad_accum_steps * cfg.seqs_per_microbatch
        draws, seq_lens = make_length_bucketed_draws(
            dataset,
            total_draws,
            dp_size=mesh.dp_size,
            seqs_per_microbatch=cfg.seqs_per_microbatch,
            max_seq_len=cfg.max_seq_len,
            pool_size=cfg.length_bucket_pool,
            seed=cfg.seed,
        )
        tap_ds = None
        tap_sampler = None
    else:
        tap_ds = CachedTapDataset(
            cfg.taps_dir,
            max_open_shards=max(cfg.tap_pool_shards + 2, 10),
            length_weight_alpha=cfg.length_weight_alpha if cfg.length_weighted_cache else None,
            long_16k_weight_mult=cfg.long_16k_weight_mult,
            tool_tier_weight_mult=cfg.tool_tier_weight_mult,
            off_policy_short_mult=cfg.off_policy_short_mult,
            target_long_16k_frac=cfg.target_long_16k_frac,
            long_min_len=cfg.long_ctx_min_len,
            use_dist_broadcast=True,
        )
        if mesh.is_main and tap_ds.mix_summary is not None:
            print(f"[stage1] Cached tap sampling mix: {json.dumps(tap_ds.mix_summary)}", flush=True)
        tap_sampler = PooledShardSampler(
            tap_ds,
            dp_rank=mesh.dp_rank,
            dp_size=mesh.dp_size,
            pool_shards=cfg.tap_pool_shards,
            seed=cfg.seed,
            length_weighted=cfg.length_weighted_cache,
            length_weight_alpha=cfg.length_weight_alpha if cfg.length_weighted_cache else None,
        )
        if start_step > 0:
            tap_sampler.advance(start_step * cfg.grad_accum_steps * cfg.seqs_per_microbatch)
        draws = None
        seq_lens = None
        dataset = None

    freeze_step = (
        int(round(float(cfg.freeze_scales_after_frac) * int(cfg.max_steps)))
        if 0.0 < float(cfg.freeze_scales_after_frac) < 1.0
        else -1
    )
    scales_frozen = False
    qo_freeze_params = (
        [tap_mod.q_up.weight, tap_mod.o_down.weight, tap_mod.o_up.weight]
        if (tap_mod is not None and int(cfg.freeze_qo_steps) > 0)
        else []
    )
    qo_currently_frozen = False

    best_dual_score = -1.0
    best_dual_step = -1
    if cfg.resume:
        for state_cand in (Path(cfg.resume) / "train_state.json", out_dir / "best_dual" / "train_state.json"):
            if not state_cand.is_file():
                continue
            try:
                rs = json.loads(state_cand.read_text(encoding="utf-8"))
                cand_score = rs.get("best_dual_score")
                cand_step = rs.get("best_dual_step")
                if cand_step is None and state_cand.parent.name == "best_dual":
                    cand_step = rs.get("step")
                if cand_score is not None and float(cand_score) > best_dual_score:
                    best_dual_score = float(cand_score)
                    if cand_step is not None:
                        best_dual_step = int(cand_step)
            except Exception:
                pass
    if dist.is_initialized():
        bd_t = torch.tensor([float(best_dual_score), float(best_dual_step)], dtype=torch.float64, device=mesh.device)
        dist.broadcast(bd_t, src=0)
        best_dual_score = float(bd_t[0].item())
        best_dual_step = int(round(float(bd_t[1].item())))

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    base_lr = _resolve_base_lr(cfg, resolved_train_mode)
    step0_val: dict[str, Any] | None = None
    eval_ds = val_ds if val_ds is not None else (tap_ds if cfg.val_taps_dir == "__self__" else None)
    if start_step == 0 and int(cfg.val_every) > 0 and eval_ds is not None:
        step0_val = evaluate_dual_context_validation(model, eval_ds, cfg, batch_size=max(1, cfg.seqs_per_microbatch))
        if mesh.is_main:
            s0_row = {"step": 0, **step0_val}
            line0 = json.dumps(s0_row)
            print(line0, flush=True)
            with (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(line0 + "\n")
    model.train()

    for step in range(start_step, cfg.max_steps):
        if qo_freeze_params:
            want_qo_frozen = step < int(cfg.freeze_qo_steps)
            if want_qo_frozen != qo_currently_frozen:
                for qp in qo_freeze_params:
                    qp.requires_grad_(not want_qo_frozen)
                qo_currently_frozen = want_qo_frozen
                if mesh.is_main:
                    msg = (
                        f"[stage1] Phase 1: froze tap (q_up, o_down, o_up) for steps 1..{cfg.freeze_qo_steps}"
                        if want_qo_frozen
                        else f"[stage1] Phase 2: unfroze tap (q_up, o_down, o_up) at step {step + 1}"
                    )
                    print(msg, flush=True)

        if freeze_step > 0 and not scales_frozen and step >= freeze_step:
            n_frozen = set_qat_freeze_scales(model, True)
            scales_frozen = True
            if mesh.is_main:
                print(f"[stage1] Froze UE8M0 QAT scales on {n_frozen} modules at step {step}", flush=True)

        t_step0 = time.perf_counter()
        lr_mult = _compute_lr_multiplier(step, cfg)
        cur_lr = base_lr * lr_mult
        cur_attn_w = _current_attn_distill_weight(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_mult

        optimizer.zero_grad(set_to_none=True)
        local_units = 0.0
        step_metrics = {
            "loss_sum": 0.0,
            "el_sum": 0.0,
            "l1_sum": 0.0,
            "ce_sum": 0.0,
            "acc_sum": 0.0,
            "router_kl_sum": 0.0,
            "dreal_sum": 0.0,
            "attn_kl_sum": 0.0,
        }
        step_pad_lens: list[int] = []
        sb_size = mesh.dp_size * cfg.seqs_per_microbatch

        for micro in range(cfg.grad_accum_steps):
            if is_live:
                assert seq_lens is not None and draws is not None and dataset is not None
                sb_base = (step * cfg.grad_accum_steps + micro) * sb_size
                m_start = sb_base + mesh.dp_rank * cfg.seqs_per_microbatch
                m_draws = [int(draws[m_start + b]) for b in range(cfg.seqs_per_microbatch)]
                sb_max_len = int(seq_lens[draws[sb_base : sb_base + sb_size]].max())
                sub_bs = cfg.seqs_per_microbatch
                if (
                    sub_bs > 1
                    and cfg.long_seq_split_threshold > 0
                    and sb_max_len > cfg.long_seq_split_threshold
                ):
                    sub_bs = max(1, sub_bs // (4 if (sb_max_len > 7168 and sub_bs >= 4) else 2))
                for s0 in range(0, cfg.seqs_per_microbatch, sub_bs):
                    sub_ids = m_draws[s0 : s0 + sub_bs]
                    items = [
                        dataset.sample_draw(idx, draw_id=m_start + s0 + b)
                        for b, idx in enumerate(sub_ids)
                    ]
                    batch = collate_solospec_batch(items, pad_id=model.cfg.pad_token_id)
                    batch["record_temperature"] = torch.tensor(
                        [float(dataset.temperatures[idx]) for idx in sub_ids], dtype=torch.float32
                    )
                    step_pad_lens.append(int(batch["input_ids"].shape[1]))
                    _, m = stage1_live_forward_step(model, batch, cfg, backward_per_pass=True)
                    local_units += m["units"]
                    for k in step_metrics:
                        step_metrics[k] += m.get(k, 0.0)
            else:
                assert tap_sampler is not None and tap_ds is not None
                shard_rows = tap_sampler.next_rows(cfg.seqs_per_microbatch)
                tap_batch = tap_ds.get_shard_rows(shard_rows, mesh.device)
                _, m = stage1_cached_forward_step(
                    model, tap_batch, cfg, backward_per_pass=True, attn_distill_weight=cur_attn_w
                )
                local_units += m["units"]
                for k in step_metrics:
                    step_metrics[k] += m.get(k, 0.0)

        active_all_params = [p for p in all_params if p.requires_grad]
        active_rep_params = [p for p in rep_params if p.requires_grad]
        global_units = mesh.sync_dp_grads_and_scale(active_all_params, local_units)
        mesh.sync_replicated_grads_tp(active_rep_params)

        # Independent gradient clipping: main MTP + 4 independent GlobalKVTap buckets (`q`, `gate`, `o_down`, `o_up`).
        active_main = [p for p in main_params if p.requires_grad]
        active_main_rep = [p for p in main_rep_params if p.requires_grad]
        grad_norm = mesh.clip_grad_norm_tp(active_main, active_main_rep, cfg.max_grad_norm) if active_main else 0.0
        tap_bucket_gnorms: dict[str, float] = {}
        for bname, (b_all, b_rep) in tap_clip_buckets.items():
            act_b = [p for p in b_all if p.requires_grad and p.grad is not None]
            act_b_rep = [p for p in b_rep if p.requires_grad and p.grad is not None]
            tap_bucket_gnorms[bname] = (
                mesh.clip_grad_norm_tp(act_b, act_b_rep, cfg.tap_grad_clip) if act_b else 0.0
            )
        tap_grad_norm = max(tap_bucket_gnorms.values(), default=0.0)

        optimizer.step()
        if ema.enabled:
            ema.update(model)

        vec = torch.tensor(
            [
                step_metrics["loss_sum"],
                step_metrics["el_sum"],
                step_metrics["l1_sum"],
                step_metrics["ce_sum"],
                step_metrics["acc_sum"],
                step_metrics["router_kl_sum"],
                step_metrics["dreal_sum"],
                step_metrics["attn_kl_sum"],
            ],
            dtype=torch.float64,
            device=mesh.device,
        )
        mesh.all_reduce_dp_tensor(vec)
        loss_u, mk_u, dr_u, conf_u, acc_u, rkl_u, dreal_u, akl_u = (vec / global_units).tolist()
        step_s = max(time.perf_counter() - t_step0, 1e-6)
        row: dict[str, Any] = {
            "step": step + 1,
            "lr": cur_lr,
            "loss": loss_u,
            "el": mk_u,
            "markov_l1": dr_u,
            "ce": conf_u,
            "markov_loss": mk_u,
            "draft_loss": dr_u,
            "conf_loss": conf_u,
            "router_kl": rkl_u,
            "attn_kl": akl_u,
            "attn_distill_w": round(cur_attn_w, 5),
            "dreal_active_frac": dreal_u,
            "accept_len": 1.0 + acc_u,
            "units": global_units,
            "grad_norm": grad_norm,
            "scales_frozen": scales_frozen,
            "qo_frozen": qo_currently_frozen,
            "step_s": round(step_s, 3),
            "units_per_s": round(global_units / step_s, 1),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        if tap_mod is not None:
            row["tap_o_up_norm"] = round(float(tap_mod.o_up.weight.detach().float().norm().item()), 6)
            row["tap_attn_sink_mean"] = round(float(tap_mod.attn_sink.detach().float().mean().item()), 6)
            if tap_mod.use_head_gate and tap_mod.head_gate is not None:
                row["tap_head_gate_mean"] = round(float(tap_mod.head_gate.detach().float().mean().item()), 6)
                row["tap_head_gate_abs_mean"] = round(float(tap_mod.head_gate.detach().float().abs().mean().item()), 6)
            if tap_mod.use_tanh_gate and tap_mod.tap_gate_alpha is not None:
                row["tap_gate_alpha"] = round(float(tap_mod.tap_gate_alpha.detach().float().item()), 6)
            row["tap_grad_norm"] = round(tap_grad_norm, 6)
            for bname, gval in tap_bucket_gnorms.items():
                row[f"tap_grad_norm_{bname}"] = round(gval, 6)
        if step_pad_lens:
            row["mean_pad_len"] = round(sum(step_pad_lens) / len(step_pad_lens), 1)
        if mesh.device.type == "cuda":
            row["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(mesh.device) / (1024**3), 2)
        if not np.isfinite(loss_u):
            raise RuntimeError(f"Non-finite loss detected at step {step + 1}: loss={loss_u}")

        # Periodic dual-context validation and `best_dual/` tracking.
        eval_ds = val_ds if val_ds is not None else (tap_ds if cfg.val_taps_dir == "__self__" else None)
        if int(cfg.val_every) > 0 and ((step + 1) % int(cfg.val_every) == 0 or step + 1 == cfg.max_steps) and eval_ds is not None:
            val_res = evaluate_dual_context_validation(model, eval_ds, cfg, batch_size=max(1, cfg.seqs_per_microbatch))
            for vk in (
                "val_loss",
                "val_short_n",
                "val_long_n",
                "val_short_al",
                "val_long_al",
                "val_dual_score",
                "val_short_s1_7",
                "val_long_s1_7",
                "val_short_sink_pct",
                "val_long_sink_pct",
                "val_long_l37_top1_mass_pct",
            ):
                if vk in val_res:
                    row[vk] = val_res[vk]
            val_n = int(val_res["val_n"])
            candidate_score = float(val_res["val_dual_score"])
            candidate_is_ema = False
            ema_val: dict[str, Any] | None = None
            if ema.enabled and ema.num_updates > 0:
                with ema.apply_to(model):
                    ema_val = evaluate_dual_context_validation(model, eval_ds, cfg, batch_size=max(1, cfg.seqs_per_microbatch))
                row["ema_val_loss"] = ema_val["val_loss"]
                row["ema_val_short_al"] = ema_val["val_short_al"]
                row["ema_val_long_al"] = ema_val["val_long_al"]
                row["ema_val_short_s1_7"] = ema_val["val_short_s1_7"]
                row["ema_val_long_s1_7"] = ema_val["val_long_s1_7"]
                row["ema_val_dual_score"] = ema_val["val_dual_score"]
                if "val_long_sink_pct" in ema_val:
                    row["ema_val_long_sink_pct"] = ema_val["val_long_sink_pct"]
                if "val_long_l37_top1_mass_pct" in ema_val:
                    row["ema_val_long_l37_top1_mass_pct"] = ema_val["val_long_l37_top1_mass_pct"]
                if int(ema_val["val_n"]) > 0 and float(ema_val["val_dual_score"]) > candidate_score:
                    candidate_score = float(ema_val["val_dual_score"])
                    candidate_is_ema = True
            should_save_best = val_n > 0 and candidate_score > best_dual_score
            if dist.is_initialized():
                dec_t = torch.tensor(
                    [1.0 if should_save_best else 0.0, candidate_score, 1.0 if candidate_is_ema else 0.0],
                    dtype=torch.float64,
                    device=mesh.device,
                )
                dist.broadcast(dec_t, src=0)
                should_save_best = bool(dec_t[0].item() > 0.5)
                candidate_score = float(dec_t[1].item())
                candidate_is_ema = bool(dec_t[2].item() > 0.5)
            if should_save_best:
                best_dual_score = candidate_score
                best_dual_step = step + 1
                save_stage1_checkpoint(
                    model,
                    optimizer,
                    step + 1,
                    cfg,
                    out_dir / "best_dual",
                    ema=ema,
                    extra_state={
                        "best_dual_score": best_dual_score,
                        "best_dual_step": best_dual_step,
                        "best_dual_is_ema": candidate_is_ema,
                        "val_metrics": val_res,
                        "ema_val_metrics": ema_val,
                    },
                )

        history.append(row)
        if mesh.is_main and ((step + 1) % cfg.log_steps == 0 or step + 1 == cfg.max_steps or "val_dual_score" in row):
            line = json.dumps(row)
            print(line, flush=True)
            with (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(line + "\n")

        preempt_local = 1 if preempted["flag"] else 0
        if dist.is_initialized():
            preempt_t = torch.tensor([preempt_local], dtype=torch.int32, device=mesh.device)
            dist.all_reduce(preempt_t, op=dist.ReduceOp.MAX)
            global_preempted = int(preempt_t.item()) > 0
        else:
            global_preempted = preempt_local > 0

        if ((step + 1) % cfg.save_steps == 0) or global_preempted:
            save_stage1_checkpoint(
                model,
                optimizer,
                step + 1,
                cfg,
                out_dir / f"checkpoint-{step + 1:06d}",
                ema=ema,
                extra_state={"best_dual_score": best_dual_score, "best_dual_step": best_dual_step},
            )
            if global_preempted:
                break

    final_dir = out_dir / "final"
    save_stage1_checkpoint(
        model,
        optimizer,
        history[-1]["step"] if history else start_step,
        cfg,
        final_dir,
        ema=ema,
        extra_state={"best_dual_score": best_dual_score, "best_dual_step": best_dual_step},
    )
    return {
        "final_dir": str(final_dir),
        "best_dual_dir": str(out_dir / "best_dual") if best_dual_step > 0 else None,
        "best_dual_score": best_dual_score if best_dual_step > 0 else None,
        "train_mode": resolved_train_mode,
        "history": history,
        "trainable_params": sum(p.numel() for p in all_params),
        "scales_frozen": scales_frozen,
    }


def parse_args(argv: list[str] | None = None) -> Stage1TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--mode",
        choices=["live", "live_dp2_tp4", "live_dp4_tp2", "cached_dp8", "train_cached_dp", "capture_taps"],
        default="cached_dp8",
    )
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--base-mtp-merged", default=None, help="Optional base mtp_merged.safetensors (e.g. v3.1) loaded before wrapping.")
    ap.add_argument("--corpus-path", default="")
    ap.add_argument("--taps-dir", default="")
    ap.add_argument("--val-taps-dir", default="", help="Optional held-out validation tap shards directory for dual-context eval.")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument(
        "--init-from",
        "--init-from-stage1",
        dest="init_from",
        default=None,
        help="Load Stage 1 weights only (cross-TP warm start, fresh optimizer/step=0).",
    )
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--block-len", type=int, default=8)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument(
        "--allow-unsafe-cached-passes",
        action="store_true",
        default=False,
        help="Explicit opt-in allowing passes > 1 in cached_dp8 (disables D4 oracle leakage guard).",
    )
    ap.add_argument(
        "--capture-windows-per-seq",
        "--windows-per-seq",
        dest="capture_windows_per_seq",
        type=int,
        default=None,
        help="Legacy uniform/proportional window override per sequence (disables tiered 12/16/64 allocation).",
    )
    ap.add_argument("--capture-windows-short", type=int, default=12)
    ap.add_argument("--capture-windows-tool", type=int, default=16)
    ap.add_argument("--capture-windows-long", type=int, default=64)
    ap.add_argument("--capture-long-threshold", type=int, default=12288)
    ap.add_argument("--carry-topk", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=65536)

    ap.add_argument(
        "--train-mode",
        choices=["full", "lora", "tap_only", "tap_plus_mtp2_ffn", "tap_plus_mtp12_ffn"],
        default="full",
    )
    ap.add_argument("--lora-rank", type=int, default=256)
    ap.add_argument("--lora-alpha", type=float, default=512.0)
    ap.add_argument(
        "--fp8-qat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable MXFP8/FP8 QAT STE on dense MTP linears (default: True).",
    )
    ap.add_argument("--qat-granularity", choices=["1x32", "32x32"], default="1x32")
    ap.add_argument(
        "--freeze-scales-after-frac",
        type=float,
        default=0.0,
        help="Optional fraction of max_steps after which UE8M0 QAT scales freeze (0.0=disabled, e.g. 0.85).",
    )

    ap.add_argument("--enable-global-kv-tap", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--tap-placement", choices=list(GLOBAL_KV_TAP_PLACEMENTS), default="post_mtp2")
    ap.add_argument("--global-kv-index-policy", choices=list(GLOBAL_KV_TAP_INDEX_POLICIES), default="L36_step0")
    ap.add_argument("--stage0-tap-init", default=None, help="Path to Stage-0 Data-PCA + NoPE-decoder warm-start .pt file.")
    ap.add_argument("--use-head-gate", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--head-gate-init", type=float, default=0.15)
    ap.add_argument("--inner-dropout-p", type=float, default=0.0)
    ap.add_argument("--freeze-qo-steps", type=int, default=0, help="Steps 1..N freeze tap (q_up, o_down, o_up) then unfreeze.")
    ap.add_argument("--global-kv-tap-heads", type=int, default=None)
    ap.add_argument("--global-kv-tap-rank", type=int, default=None)
    ap.add_argument(
        "--global-kv-tap-svd-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm-start GlobalKVTap from Layer 39 SVD when training fresh from base weights (default: True).",
    )
    ap.add_argument("--global-kv-tap-attn-sink-init", type=float, default=2.5)
    ap.add_argument(
        "--global-kv-tap-tanh-gate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable foldable Flamingo tanh(alpha) gate on GlobalKVTap (default: False when --use-head-gate, else True).",
    )
    ap.add_argument("--global-kv-tap-dropout-p", type=float, default=0.15)
    ap.add_argument("--global-kv-tap-max-lag", type=int, default=7)

    ap.add_argument(
        "--serving-parity-quantizers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Flare v0.7.5 serving-parity fake quantizers (default: True).",
    )
    ap.add_argument("--parity-nvfp4-global-kv", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--parity-fp8-markov-head", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--parity-nvfp4-draft-head", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--parity-draft-head-w4a4-prob", type=float, default=0.35)
    ap.add_argument("--parity-fp8-main-kv", action=argparse.BooleanOptionalAction, default=None)

    ap.add_argument("--loss-type", choices=list(ALL_LOSS_TYPES), default="dpal_lk")
    ap.add_argument("--attn-distill-weight-start", type=float, default=0.0)
    ap.add_argument("--attn-distill-weight-end", type=float, default=0.0)
    ap.add_argument("--attn-distill-anneal-steps", type=int, default=800)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lk-eta", type=float, default=3.0)
    ap.add_argument("--lk-lambda", type=float, default=None)
    ap.add_argument("--beta-base", type=float, default=0.35)
    ap.add_argument("--lambda-markov", type=float, default=0.5)
    ap.add_argument("--lambda-conf", type=float, default=0.5)
    ap.add_argument("--enable-dreal", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--dreal-weight", type=float, default=1.0)
    ap.add_argument("--router-kl-weight", type=float, default=0.02)

    ap.add_argument("--lr", type=float, default=None, help="Base MTP LR (default: 2.0e-5 full, 3.0e-5 lora).")
    ap.add_argument("--tap-lr", type=float, default=3.0e-5)
    ap.add_argument("--tap-lr-q", type=float, default=None)
    ap.add_argument("--tap-lr-q-up", type=float, default=None)
    ap.add_argument("--tap-lr-q-vec", type=float, default=None)
    ap.add_argument("--tap-lr-gate", type=float, default=None)
    ap.add_argument("--tap-lr-o-down", type=float, default=None)
    ap.add_argument("--tap-lr-o-up", type=float, default=None)
    ap.add_argument("--markov-lr-scale", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--tap-o-up-weight-decay", type=float, default=0.10)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--grad-clip", "--max-grad-norm", dest="max_grad_norm", type=float, default=1.0)
    ap.add_argument("--tap-grad-clip", type=float, default=0.5)
    ap.add_argument("--lr-schedule", choices=["wsd", "cosine"], default="wsd")
    ap.add_argument("--warmup-steps", type=int, default=-1, help="Explicit warmup steps (>=0 overrides --warmup-frac).")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--wsd-decay-style", choices=["1_minus_sqrt", "cosine", "linear"], default="1_minus_sqrt")
    ap.add_argument("--ema-decay", type=float, default=0.997)

    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--seqs-per-microbatch", type=int, default=32)
    ap.add_argument("--grad-accum-steps", type=int, default=2)
    ap.add_argument("--length-bucket-pool", type=int, default=2048)
    ap.add_argument("--long-seq-split-threshold", type=int, default=5632)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--log-steps", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-max-windows", type=int, default=512)
    ap.add_argument("--val-short-max-len", type=int, default=8192)
    ap.add_argument("--val-long-min-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--use-checkpointing", action="store_true")
    ap.add_argument("--no-native-kernels", action="store_true")
    ap.add_argument("--compile", action="store_true")

    ap.add_argument("--capture-topk", type=int, default=32)
    ap.add_argument("--capture-max-records", type=int, default=0)
    ap.add_argument("--capture-dtype", choices=["bf16", "fp8"], default="fp8")
    ap.add_argument("--capture-shard-seqs", type=int, default=64)
    ap.add_argument("--no-capture-length-weighted", action="store_true")
    ap.add_argument("--capture-min-windows", type=int, default=2)
    ap.add_argument("--capture-max-windows", type=int, default=32)
    ap.add_argument("--capture-stride-16k", type=int, default=1, help="Subsample stride for 16K-32K shards (1=all, 4=every 4th shard).")
    ap.add_argument("--capture-stride-32k", type=int, default=1, help="Subsample stride for >=32K shards (1=all, 3=every 3rd shard).")
    ap.add_argument("--capture-copy-hit-frac", type=float, default=0.0, help="Fraction of copy-hit anchors on >=8K sequences (e.g. 0.5).")
    ap.add_argument("--capture-copy-hit-min-len", type=int, default=8192)
    ap.add_argument("--capture-copy-hit-min-stride", type=int, default=8)
    ap.add_argument("--capture-v4-stage0-artifacts", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--capture-l37-attn-targets", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--l37-heads-json", default=None)
    ap.add_argument("--capture-reservoir-size", type=int, default=4_000_000)
    ap.add_argument("--capture-align-windows", type=int, default=4096)
    ap.add_argument("--tap-pool-shards", type=int, default=8)
    ap.add_argument("--no-length-weighted-cache", action="store_true")
    ap.add_argument("--length-weight-alpha", type=float, default=0.5)
    ap.add_argument("--long-ctx-min-len", type=int, default=16384, help="Min length classifying long-context stratum (8192 for v4, 16384 legacy).")
    ap.add_argument(
        "--long-16k-weight-mult",
        type=float,
        default=4.0,
        help="Sampling weight multiplier for long-context records with total_tokens >= long_ctx_min_len (default: 4.0).",
    )
    ap.add_argument(
        "--tool-tier-weight-mult",
        type=float,
        default=1.5,
        help="Sampling weight multiplier for tool-tier (tier == 1) records with total_tokens < long_ctx_min_len (default: 1.5).",
    )
    ap.add_argument(
        "--off-policy-short-mult",
        type=float,
        default=1.0,
        help="Sampling weight multiplier for short windows with record_temperature != 1.0 (0.0 drops off-policy short rows).",
    )
    ap.add_argument(
        "--target-long-16k-frac",
        "--target-long-frac",
        dest="target_long_16k_frac",
        type=float,
        default=None,
        help="Analytically solve long weight multiplier across cached shards to hit this exact long-context sampling fraction (e.g. 0.50).",
    )
    ap.add_argument("--device", default=None)

    ns = ap.parse_args(argv)
    return Stage1TrainConfig(
        mode=ns.mode,
        model_dir=ns.model_dir,
        base_mtp_merged=ns.base_mtp_merged,
        corpus_path=ns.corpus_path,
        taps_dir=ns.taps_dir,
        val_taps_dir=ns.val_taps_dir,
        output_dir=ns.output_dir,
        resume=ns.resume,
        init_from=ns.init_from,
        tp_size=ns.tp_size,
        block_len=ns.block_len,
        passes=ns.passes,
        allow_unsafe_cached_passes=ns.allow_unsafe_cached_passes,
        windows_per_seq=ns.capture_windows_per_seq,
        capture_windows_per_seq=ns.capture_windows_per_seq,
        capture_windows_short=ns.capture_windows_short,
        capture_windows_tool=ns.capture_windows_tool,
        capture_windows_long=ns.capture_windows_long,
        capture_long_threshold=ns.capture_long_threshold,
        carry_topk=ns.carry_topk,
        max_seq_len=ns.max_seq_len,
        train_mode=ns.train_mode,
        lora_rank=ns.lora_rank,
        lora_alpha=ns.lora_alpha,
        fp8_qat=ns.fp8_qat,
        qat_granularity=ns.qat_granularity,
        freeze_scales_after_frac=ns.freeze_scales_after_frac,
        enable_global_kv_tap=ns.enable_global_kv_tap,
        tap_placement=ns.tap_placement,
        global_kv_index_policy=ns.global_kv_index_policy,
        stage0_tap_init=ns.stage0_tap_init,
        use_head_gate=ns.use_head_gate,
        head_gate_init=ns.head_gate_init,
        inner_dropout_p=ns.inner_dropout_p,
        freeze_qo_steps=ns.freeze_qo_steps,
        global_kv_tap_heads=ns.global_kv_tap_heads,
        global_kv_tap_rank=ns.global_kv_tap_rank,
        global_kv_tap_svd_init=ns.global_kv_tap_svd_init,
        global_kv_tap_attn_sink_init=ns.global_kv_tap_attn_sink_init,
        global_kv_tap_tanh_gate=(
            (not bool(ns.use_head_gate))
            if ns.global_kv_tap_tanh_gate is None
            else bool(ns.global_kv_tap_tanh_gate)
        ),
        global_kv_tap_dropout_p=ns.global_kv_tap_dropout_p,
        global_kv_tap_max_lag=ns.global_kv_tap_max_lag,
        serving_parity_quantizers=ns.serving_parity_quantizers,
        parity_nvfp4_global_kv=ns.parity_nvfp4_global_kv,
        parity_fp8_markov_head=ns.parity_fp8_markov_head,
        parity_nvfp4_draft_head=ns.parity_nvfp4_draft_head,
        parity_draft_head_w4a4_prob=ns.parity_draft_head_w4a4_prob,
        parity_fp8_main_kv=ns.parity_fp8_main_kv,
        loss_type=ns.loss_type,
        attn_distill_weight_start=ns.attn_distill_weight_start,
        attn_distill_weight_end=ns.attn_distill_weight_end,
        attn_distill_anneal_steps=ns.attn_distill_anneal_steps,
        temperature=ns.temperature,
        lk_eta=ns.lk_eta,
        lk_lambda=ns.lk_lambda,
        beta_base=ns.beta_base,
        lambda_markov=ns.lambda_markov,
        lambda_conf=ns.lambda_conf,
        enable_dreal=ns.enable_dreal,
        dreal_weight=ns.dreal_weight,
        router_kl_weight=ns.router_kl_weight,
        lr=ns.lr,
        tap_lr=ns.tap_lr,
        tap_lr_q=ns.tap_lr_q,
        tap_lr_q_up=ns.tap_lr_q_up,
        tap_lr_q_vec=ns.tap_lr_q_vec,
        tap_lr_gate=ns.tap_lr_gate,
        tap_lr_o_down=ns.tap_lr_o_down,
        tap_lr_o_up=ns.tap_lr_o_up,
        markov_lr_scale=ns.markov_lr_scale,
        weight_decay=ns.weight_decay,
        tap_o_up_weight_decay=ns.tap_o_up_weight_decay,
        beta1=ns.beta1,
        beta2=ns.beta2,
        max_grad_norm=ns.max_grad_norm,
        tap_grad_clip=ns.tap_grad_clip,
        lr_schedule=ns.lr_schedule,
        warmup_steps=ns.warmup_steps,
        warmup_frac=ns.warmup_frac,
        decay_frac=ns.decay_frac,
        min_lr_ratio=ns.min_lr_ratio,
        wsd_decay_style=ns.wsd_decay_style,
        ema_decay=ns.ema_decay,
        max_steps=ns.max_steps,
        seqs_per_microbatch=ns.seqs_per_microbatch,
        grad_accum_steps=ns.grad_accum_steps,
        length_bucket_pool=ns.length_bucket_pool,
        long_seq_split_threshold=ns.long_seq_split_threshold,
        save_steps=ns.save_steps,
        log_steps=ns.log_steps,
        val_every=ns.val_every,
        val_max_windows=ns.val_max_windows,
        val_short_max_len=ns.val_short_max_len,
        val_long_min_len=ns.val_long_min_len,
        seed=ns.seed,
        use_checkpointing=ns.use_checkpointing,
        use_native_kernels=not ns.no_native_kernels,
        compile_ops=ns.compile,
        capture_topk=ns.capture_topk,
        capture_max_records=ns.capture_max_records,
        capture_dtype=ns.capture_dtype,
        capture_shard_seqs=ns.capture_shard_seqs,
        capture_length_weighted=not ns.no_capture_length_weighted,
        capture_min_windows=ns.capture_min_windows,
        capture_max_windows=ns.capture_max_windows,
        capture_stride_16k=ns.capture_stride_16k,
        capture_stride_32k=ns.capture_stride_32k,
        capture_copy_hit_frac=ns.capture_copy_hit_frac,
        capture_copy_hit_min_len=ns.capture_copy_hit_min_len,
        capture_copy_hit_min_stride=ns.capture_copy_hit_min_stride,
        capture_v4_stage0_artifacts=ns.capture_v4_stage0_artifacts,
        capture_l37_attn_targets=ns.capture_l37_attn_targets,
        l37_heads_json=ns.l37_heads_json,
        capture_reservoir_size=ns.capture_reservoir_size,
        capture_align_windows=ns.capture_align_windows,
        tap_pool_shards=ns.tap_pool_shards,
        length_weighted_cache=not ns.no_length_weighted_cache,
        length_weight_alpha=ns.length_weight_alpha,
        long_ctx_min_len=ns.long_ctx_min_len,
        long_16k_weight_mult=ns.long_16k_weight_mult,
        tool_tier_weight_mult=ns.tool_tier_weight_mult,
        off_policy_short_mult=ns.off_policy_short_mult,
        target_long_16k_frac=ns.target_long_16k_frac,
        device=ns.device,
    )


if __name__ == "__main__":
    run_stage1_training(parse_args())
