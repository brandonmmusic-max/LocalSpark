#!/usr/bin/env python3
"""Stage 1 (`SoloDSpark`) multi-GPU trainer for DeepSeek-V4.1-Flash-1214 `mtp.0..2`.

Supports both 8x NVIDIA B200 deployment topologies:
  1. `--mode live_dp2_tp4`: Runs frozen 40-layer DeepSeek-V4.1 backbone across TP4 (`~73.4 GiB/GPU`
     HBM3e + CPU-offloaded Engram `188.8 GiB/DP replica`) under `torch.no_grad()` to compute exact
     live `[37, 38, 39]` attention-input taps and exact full-vocab FP32 verifier logits.
  2. `--mode cached_dp8`: Each B200 GPU holds a full `mtp.0..2` replica (`7.39 GiB` + frozen
     `embed`/`head`) running `DP8` directly over pre-captured tap shards (`--capture-taps` writes
     either exact `teacher_hidden` BF16 or compact top-32 verifier distributions to `/dev/shm` or disk).

Trainable FP32 parameters (`117.05M` params = `1.31 GiB` FP32 + AdamW):
  - `mtp.{0..2}.attn.{wq_a, wq_b, wkv, wo_b}` LoRA (`r=256, alpha=512`, `45.61M`)
  - `mtp.0.main_proj` LoRA (`15360 -> 5120`, `r=256, alpha=512`, `5.24M`)
  - `mtp.2.markov_head.{embed, head}` (`rank=256`, `66.19M`, initialized from native checkpoint)
  - `mtp.2.confidence_head.proj` (`5376 -> 1`, `5,376`, initialized from native checkpoint)

Objective (native DSpark shift-1 alignment on online active rows = accepted prefix + first rejection):
    L_Stage1 = 2.7 * L_EL(q_draft, p_verify)
             + 0.3 * L_CE_decay(q_draft, y; gamma=0.043)
             + lambda_markov * (0.9 * L1(q_markov, p_verify) + 0.1 * CE(q_markov, y))
             + lambda_conf * BCE(conf_logit, clamp(1 - 0.5 * L1(q_markov, p_verify), 0, 1).detach())

Mask token policy:
  - Preserves DeepSeek's native `dspark_noise_token_id = 128799` (`<|System|>`).
  - Filters out records ONLY if `128799` appears in `completion_ids` (never in `prompt_ids`).
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from dsv41_core import (
    DSV41Config,
    DSV41Model,
    ModelEMA,
    PrefixCache,
    ProcessMesh,
    SoloSpecCorpusDataset,
    build_engram_token_map,
    build_stage1_param_groups,
    collate_solospec_batch,
    compute_lr_multiplier,
    compute_tap_health_telemetry,
    compute_tap_sink_anti_collapse_loss,
    dspark_l1_ce_chunked,
    enable_compiled_hot_ops,
    load_dsv41_hf_checkpoint,
    make_length_bucketed_draws,
    save_torch_atomic,
    solospec_window_el_ce_loss,
)
from fp4_fp8_frozen_autograd import set_module_lora_enabled
from safetensors.torch import load_file, save_file

STAGE1_MTP_LORA_TARGETS = {"wq_a", "wq_b", "wkv", "wo_b", "main_proj"}
LIVE_STAGE1_MODES = ("live", "live_dp2_tp4", "live_dp4_tp2")


@dataclass
class Stage1TrainConfig:
    mode: Literal["live", "live_dp2_tp4", "live_dp4_tp2", "cached_dp8", "capture_taps"] = "live_dp4_tp2"
    model_dir: str = ""
    corpus_path: str = ""
    taps_dir: str = ""
    output_dir: str = "./runs/stage1_solodspark"
    resume: str | None = None
    init_from: str | None = None
    tp_size: int = 2
    block_len: int = 16
    passes: int = 3
    windows_per_seq: int = 8
    carry_topk: int = 8
    min_remaining: int = 2
    max_seq_len: int = 8192
    max_completion_tokens: int | None = None
    lora_rank: int = 256
    lora_alpha: float = 512.0
    enable_global_kv_tap: bool = False
    global_kv_tap_heads: int | None = None
    global_kv_tap_rank: int | None = None
    el_weight: float = 2.7
    ce_weight: float = 0.3
    ce_pos_decay: float = 0.043
    lambda_markov: float = 0.5
    lambda_conf: float = 0.5
    temperature: float = 1.0
    lr: float = 1.0e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    max_steps: int = 15000
    seqs_per_microbatch: int = 1
    grad_accum_steps: int = 32
    length_bucket_pool: int = 2048
    long_seq_split_threshold: int = 5632
    save_steps: int = 500
    log_steps: int = 10
    seed: int = 20261214
    use_checkpointing: bool = False
    use_native_kernels: bool = True
    compile_ops: bool = False
    capture_topk: int = 32
    capture_save_hidden: bool = True
    capture_max_records: int = 0
    device: str | None = None
    lr_schedule: Literal["cosine", "wsd"] = "cosine"
    min_lr_ratio: float = 0.0
    wsd_decay_steps: int = 0
    wsd_decay_type: Literal["cosine", "linear", "sqrt"] = "cosine"
    ema_decay: float = 0.0
    tap_lr_mult: float = 1.0
    head_lr_mult: float = 1.0
    lambda_tap_sink_reg: float = 0.0
    tap_sink_low: float = 0.15
    tap_sink_high: float = 0.85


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
    """Exact residual-bucket Stage 1 loss when cached teacher provides top-K probabilities."""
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

    # Markov-coupled EL + CE_decay with explicit residual bucket (preserves DSpark `q_draft + markov_head` factorization).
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

    # Markov L1 + CE + Confidence BCE with residual bucket.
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
    """Exact full-vocab Stage 1 combined loss on online active rows (`accepted prefix + 1st rejection`).

    Returns `(unit_loss [W], unit_el [W], unit_markov_l1 [W], unit_ce [W], accepted [W])`.
    """
    num_w, block_len, _ = q_draft.shape
    device = q_draft.device
    with torch.no_grad():
        # Online acceptance is determined by the final Markov-corrected draft distribution.
        proposals = q_markov.argmax(dim=-1)  # [W, K]
        accepted = ((proposals == targets) & valid).long().cumprod(dim=-1).sum(dim=-1)  # [W]
        row_idx = torch.arange(block_len, device=device)
        supervised = (row_idx[None, :] <= accepted[:, None]) & valid  # accepted prefix + first rejection

    # Compute EL + CE on Markov-coupled logits (`q_draft + markov_head`) so Stage 1
    # preserves DeepSeek-V4.1's pretrained residual factorization from step 0.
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
    # Analytical accept rate = 1 - 0.5 * L1 (matching hf_dspark.py:179).
    conf_target = (1.0 - 0.5 * l1_m).clamp(0.0, 1.0).detach()
    bce_c = F.binary_cross_entropy_with_logits(
        conf_logit[w_idx, r_idx].float(), conf_target, reduction="none"
    )
    row_aux = lambda_markov * (0.9 * l1_m + 0.1 * ce_m) + lambda_conf * bce_c
    ones = torch.ones_like(row_aux)
    den = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, ones)
    unit_aux = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, row_aux)
    unit_aux = unit_aux / den.masked_fill(den == 0, 1.0)
    unit_l1 = torch.zeros(num_w, dtype=torch.float32, device=device).index_add(0, w_idx, l1_m)
    unit_l1 = unit_l1 / den.masked_fill(den == 0, 1.0)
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
    main_pos = anchors[:, None] + offsets[None, :]  # [W, p_win]
    main_valid = (main_pos >= 0) & (main_pos < seq_len)
    safe_pos = main_pos.clamp(0, seq_len - 1)
    main_win = main_hidden_full[sequence[:, None], safe_pos]  # [W, p_win, 15360]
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
    """Advance anchors by `committed` and build top-k soft Prediction Carry for the next pass.

    Under DSpark shift-1 alignment, previous pass verifier row `r` (at `anchor + r`) predicts
    token `anchor + r + 1`. For the next window starting at `next_anchor = anchor + committed`:
    next block row `j` (`j >= 1`) holds position `next_anchor + j = anchor + committed + j`,
    which was predicted by previous pass row `src = committed + j - 1` (valid if `src < block_len`).
    """
    device = anchors.device
    k_top = min(carry_topk, teacher_logits.shape[-1])
    top_l, top_ids = (teacher_logits.detach().float() / temperature).topk(k_top, dim=-1)  # [W, K, topk]
    top_p = F.softmax(top_l, dim=-1) * (top_ids != noise_id).float()
    top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    next_anchors = anchors + committed
    j = torch.arange(block_len, device=device)
    src = committed[:, None] + j[None, :] - 1  # [W, K]
    use = (j[None, :] >= 1) & (src >= 0) & (src < block_len) & ((next_anchors[:, None] + j[None, :]) <= last_pos[:, None])
    src_clamped = src.clamp(0, block_len - 1)
    has_non_noise = (top_ids != noise_id).any(dim=-1).gather(1, src_clamped)
    use = use & has_non_noise
    src_exp = src_clamped.unsqueeze(-1).expand(-1, -1, k_top)
    carry = (top_ids.gather(1, src_exp), top_p.gather(1, src_exp), use)
    return next_anchors, carry


def _stage1_pass_loss(
    model: DSV41Model, cfg: Stage1TrainConfig, unit_loss: torch.Tensor, active: torch.Tensor
) -> torch.Tensor:
    # Gradients are divided by the global active window count after accumulation.
    if cfg.lambda_tap_sink_reg > 0:
        tap = model.mtp[-1].global_kv_tap
        if tap is None:
            raise ValueError("--lambda-tap-sink-reg requires --enable-global-kv-tap")
        unit_loss = unit_loss + cfg.lambda_tap_sink_reg * compute_tap_sink_anti_collapse_loss(
            tap.attn_sink, target_low=cfg.tap_sink_low, target_high=cfg.tap_sink_high
        )
    return (unit_loss * active.float()).sum()


def stage1_live_forward_step(
    model: DSV41Model,
    batch: dict[str, torch.Tensor],
    cfg: Stage1TrainConfig,
    *,
    backward_per_pass: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run live frozen 40-layer backbone + multi-pass `mtp.0..2` SoloDSpark loss on one microbatch."""
    device = model.mesh.device
    input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
    anchors_2d = batch["anchors"].to(device, non_blocking=(device.type == "cuda"))
    lengths = batch["lengths"].to(device, non_blocking=(device.type == "cuda"))

    win_mask = anchors_2d >= 0
    anchors = anchors_2d[win_mask]
    sequence = win_mask.nonzero(as_tuple=False)[:, 0]

    # 1. Clean frozen 40-layer backbone pass under torch.no_grad().
    with torch.no_grad():
        cache: PrefixCache = model.clean_prefix_pass(input_ids)
        main_hidden_full = torch.cat(cache.target_taps, dim=-1)  # [B, S, 15360]

    noise_id = model.cfg.dspark_noise_token_id
    vocab_size = model.cfg.vocab_size
    noise_col = torch.arange(vocab_size, device=device) == noise_id
    bl = cfg.block_len

    set_module_lora_enabled(model, True)
    total_loss: torch.Tensor | None = None
    loss_sum_val = 0.0
    total_units = 0.0
    sum_el = 0.0
    sum_l1 = 0.0
    sum_ce = 0.0
    sum_acc = 0.0

    carry = None
    cur_anchors = anchors
    cur_seq = sequence

    for p in range(cfg.passes):
        seq_len = lengths[cur_seq]
        last_pos = seq_len - 1
        rel_k = torch.arange(bl, device=device)
        block_pos = cur_anchors[:, None] + rel_k[None, :]  # [W, bl]
        target_pos = block_pos + 1                          # shift-1 alignment: row k predicts anchor+k+1
        valid = target_pos <= last_pos[:, None]
        if not bool(valid.any()):
            break

        safe_prev = block_pos.clamp_max(last_pos[:, None])
        safe_tgt = target_pos.clamp_max(last_pos[:, None])
        prev_tokens = input_ids[cur_seq[:, None], safe_prev]  # c[a .. a+K-1]
        targets = input_ids[cur_seq[:, None], safe_tgt]       # c[a+1 .. a+K]

        with torch.no_grad():
            teacher_hidden = cache.hidden[cur_seq[:, None], safe_prev]
            teacher_logits = model.head(teacher_hidden)       # [W, K, V] exact FP32

        main_win, main_pos, main_valid = _build_main_hidden_windows(
            main_hidden_full, cur_anchors, cur_seq, model.cfg.window_size
        )
        global_kv = global_kv_valid = None
        if getattr(model.mtp[-1], "global_kv_tap", None) is not None:
            global_kv, global_kv_valid = model.gather_mtp_global_kv(cache, cur_anchors, cur_seq)
        block_embeds = _make_dspark_block_embeds(model, prev_tokens[:, 0], bl, noise_id, carry)

        pre_norm_h, normed_h = model.forward_dspark_mtp(
            main_win,
            main_pos,
            main_valid,
            block_embeds,
            block_pos,
            valid,
            global_kv=global_kv,
            global_kv_valid=global_kv_valid,
            use_checkpointing=cfg.use_checkpointing,
        )
        q_draft = model.head(normed_h).masked_fill(noise_col, -1e4)
        markov_bias, markov_embed = model.mtp[-1].markov_head(prev_tokens)
        q_markov = (q_draft + markov_bias).masked_fill(noise_col, -1e4)
        conf_logit = model.mtp[-1].confidence_head(pre_norm_h, markov_embed)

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
        w_active = valid.any(dim=-1)
        pass_loss = _stage1_pass_loss(model, cfg, unit_loss, w_active)
        loss_sum_val += float(pass_loss.detach().item())

        n_u = float(w_active.sum().item())
        total_units += n_u
        sum_el += float((unit_el * w_active.float()).sum().item())
        sum_l1 += float((unit_l1 * w_active.float()).sum().item())
        sum_ce += float((unit_ce * w_active.float()).sum().item())
        sum_acc += float((accepted.float() * w_active.float()).sum().item())

        if backward_per_pass:
            if pass_loss.requires_grad:
                pass_loss.backward()
            del pass_loss, unit_loss, q_draft, q_markov, pre_norm_h, normed_h, markov_bias, markov_embed, conf_logit
        else:
            total_loss = pass_loss if total_loss is None else (total_loss + pass_loss)

        if p == cfg.passes - 1:
            break

        committed = accepted + 1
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
        "el_sum": sum_el,
        "l1_sum": sum_l1,
        "ce_sum": sum_ce,
        "acc_sum": sum_acc,
    }


# ---------------------------------------------------------------------------
# Cached-Tap Capture (`--mode capture_taps`) & DP8 Cached Trainer (`--mode cached_dp8`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def capture_stage1_taps(model: DSV41Model, dataset: SoloSpecCorpusDataset, cfg: Stage1TrainConfig) -> Path:
    """Capture frozen backbone taps `[37,38,39]` + exact `teacher_hidden` / top-32 logits for `DP8`.

    Batches `cfg.seqs_per_microbatch` length-sorted sequences per forward pass across each DP
    replica (deterministic across TP ranks) for high B300 HBM3e utilization and minimal padding.
    """
    mesh = model.mesh
    out_dir = Path(cfg.taps_dir or (Path(cfg.output_dir) / "taps"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = mesh.device
    bl = cfg.block_len
    n_total = len(dataset) if cfg.capture_max_records <= 0 else min(len(dataset), cfg.capture_max_records)
    bs = max(1, int(cfg.seqs_per_microbatch))

    # Deterministic stratified shuffle across all corpus shards (T=0.0 + T=1.0), then
    # length-sorted within each DP replica so padding is minimal and all TP ranks stay lockstep.
    perm = np.random.default_rng(cfg.seed).permutation(len(dataset))[:n_total].tolist()
    my_indices = perm[mesh.dp_rank :: mesh.dp_size]
    if bs > 1:
        my_indices.sort(key=lambda idx: (len(dataset.records[idx][0]) + len(dataset.records[idx][1]), idx))

    shard_windows: list[dict[str, torch.Tensor]] = []
    shard_seq_count = 0
    shard_idx = 0
    t_cap0 = time.perf_counter()
    n_batches = (len(my_indices) + bs - 1) // bs
    captured_windows = 0

    for b_idx, b0 in enumerate(range(0, len(my_indices), bs)):
        batch_indices = my_indices[b0 : b0 + bs]
        items = [dataset.sample_draw(rec_idx, draw_id=rec_idx) for rec_idx in batch_indices]
        batch = collate_solospec_batch(items, pad_id=model.cfg.pad_token_id)
        input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
        anchors_2d = batch["anchors"].to(device, non_blocking=(device.type == "cuda"))
        lengths = batch["lengths"].to(device, non_blocking=(device.type == "cuda"))
        win_mask = anchors_2d >= 0
        anchors = anchors_2d[win_mask]
        seq = win_mask.nonzero(as_tuple=False)[:, 0]

        cache = model.clean_prefix_pass(input_ids)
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
        teacher_logits = model.head(teacher_h)
        k_top = min(cfg.capture_topk, teacher_logits.shape[-1])
        _top_l, top_i = teacher_logits.float().topk(k_top, dim=-1)
        top_p = F.softmax(teacher_logits.float(), dim=-1).gather(-1, top_i)
        gkv_win = gkv_valid = None
        if cfg.enable_global_kv_tap:
            gkv_win, gkv_valid = model.gather_mtp_global_kv(cache, anchors, seq)

        if mesh.is_tp_main:
            rec_dict = {
                "main_hidden_win": main_win.to(torch.bfloat16).cpu(),
                "main_positions": main_pos.to(torch.int32).cpu(),
                "main_valid": main_valid.cpu(),
                "block_positions": block_pos.to(torch.int32).cpu(),
                "prev_tokens": prev_tokens.to(torch.int32).cpu(),
                "targets": targets.to(torch.int32).cpu(),
                "valid": valid.cpu(),
                "teacher_topk_ids": top_i.to(torch.int32).cpu(),
                "teacher_topk_probs": top_p.to(torch.float32).cpu(),
            }
            if cfg.capture_save_hidden:
                rec_dict["teacher_hidden"] = teacher_h.to(torch.bfloat16).cpu()
            if gkv_win is not None and gkv_valid is not None:
                rec_dict["global_kv"] = gkv_win.to(torch.bfloat16).cpu()
                rec_dict["global_kv_valid"] = gkv_valid.cpu()
            shard_windows.append(rec_dict)
            shard_seq_count += len(batch_indices)
            captured_windows += int(prev_tokens.shape[0])
            if shard_seq_count >= 64:
                _flush_tap_shard(out_dir, mesh.dp_rank, shard_idx, shard_windows)
                shard_windows.clear()
                shard_seq_count = 0
                shard_idx += 1
            if mesh.is_main and ((b_idx + 1) % 10 == 0 or (b_idx + 1) == n_batches):
                el = time.perf_counter() - t_cap0
                est_global_win = captured_windows * mesh.dp_size
                print(
                    f"[capture] batch {b_idx + 1}/{n_batches} dp0_win={captured_windows} "
                    f"est_global_win={est_global_win} shards={shard_idx} elapsed={el:.1f}s "
                    f"({est_global_win / max(el, 1e-6):.1f} win/s)",
                    flush=True,
                )

    if mesh.is_tp_main and shard_windows:
        _flush_tap_shard(out_dir, mesh.dp_rank, shard_idx, shard_windows)
    return out_dir


def _flush_tap_shard(out_dir: Path, dp_rank: int, shard_idx: int, windows: list[dict[str, torch.Tensor]]) -> None:
    keys = windows[0].keys()
    # Pad `main_hidden_win` / `main_positions` / `main_valid` to max P_win and `global_kv*` to max K_sel in the shard.
    max_p = max(w["main_hidden_win"].shape[1] for w in windows)
    max_g = max((w["global_kv"].shape[1] for w in windows if "global_kv" in w), default=0)
    merged: dict[str, torch.Tensor] = {}
    for k in keys:
        parts = []
        for w in windows:
            t = w[k]
            if k in ("main_hidden_win", "main_positions", "main_valid") and t.shape[1] < max_p:
                pad_n = max_p - t.shape[1]
                if k == "main_hidden_win":
                    t = F.pad(t, (0, 0, pad_n, 0), value=0)
                elif k == "main_positions":
                    t = F.pad(t, (pad_n, 0), value=0)
                else:
                    t = F.pad(t, (pad_n, 0), value=False)
            elif k in ("global_kv", "global_kv_valid") and t.shape[1] < max_g:
                pad_g = max_g - t.shape[1]
                if k == "global_kv":
                    t = F.pad(t, (0, 0, 0, pad_g), value=0)
                else:
                    t = F.pad(t, (0, pad_g), value=False)
            parts.append(t)
        merged[k] = torch.cat(parts, dim=0)
    save_torch_atomic(merged, out_dir / f"taps_dp{dp_rank:02d}_{shard_idx:05d}.pt")


class CachedTapDataset:
    """Shared-memory mmap loader for pre-captured Stage 1 `DP8` tap shards on `/dev/shm` or SSD."""

    def __init__(self, taps_dir: str | Path):
        paths = sorted(Path(taps_dir).glob("taps_*.pt"))
        if not paths:
            raise FileNotFoundError(f"No taps_*.pt shards found in {taps_dir}")
        self.shards = []
        for p in paths:
            try:
                self.shards.append(torch.load(str(p), map_location="cpu", weights_only=True, mmap=True))
            except Exception:
                logging.getLogger(__name__).debug("Cannot map tap shard; retrying buffered load", exc_info=True)
                self.shards.append(torch.load(str(p), map_location="cpu", weights_only=True))
        self.offsets: list[tuple[int, int]] = []
        for si, sh in enumerate(self.shards):
            for wi in range(sh["prev_tokens"].shape[0]):
                self.offsets.append((si, wi))

    def __len__(self) -> int:
        return len(self.offsets)

    def get_batch(self, indices: list[int], device: torch.device) -> dict[str, torch.Tensor]:
        items = [self.shards[si] for si, _ in (self.offsets[i] for i in indices)]
        rows = [wi for _, wi in (self.offsets[i] for i in indices)]
        keys = items[0].keys()
        max_p = max(it["main_hidden_win"].shape[1] for it in items)
        max_g = max((it["global_kv"].shape[1] for it in items if "global_kv" in it), default=0)
        use_cuda = device.type == "cuda"
        out: dict[str, torch.Tensor] = {}
        for k in keys:
            tensors = []
            for it, wi in zip(items, rows):
                t = it[k][wi : wi + 1]
                if k in ("main_hidden_win", "main_positions", "main_valid") and t.shape[1] < max_p:
                    pad_n = max_p - t.shape[1]
                    if k == "main_hidden_win":
                        t = F.pad(t, (0, 0, pad_n, 0), value=0)
                    elif k == "main_positions":
                        t = F.pad(t, (pad_n, 0), value=0)
                    else:
                        t = F.pad(t, (pad_n, 0), value=False)
                elif k in ("global_kv", "global_kv_valid") and t.shape[1] < max_g:
                    pad_g = max_g - t.shape[1]
                    if k == "global_kv":
                        t = F.pad(t, (0, 0, 0, pad_g), value=0)
                    else:
                        t = F.pad(t, (0, pad_g), value=False)
                tensors.append(t)
            cat_cpu = torch.cat(tensors, dim=0)
            if use_cuda:
                cat_cpu = cat_cpu.pin_memory()
                out[k] = cat_cpu.to(device, non_blocking=True)
            else:
                out[k] = cat_cpu.to(device)
        return out


def stage1_cached_forward_step(
    model: DSV41Model,
    tap_batch: dict[str, torch.Tensor],
    cfg: Stage1TrainConfig,
    *,
    backward_per_pass: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run `DP8` cached-tap forward+loss over `mtp.0..2` (supports both exact hidden and top-K teacher)."""
    device = model.mesh.device
    noise_id = model.cfg.dspark_noise_token_id
    vocab_size = model.cfg.vocab_size
    noise_col = torch.arange(vocab_size, device=device) == noise_id

    main_win = tap_batch["main_hidden_win"].to(device=device, dtype=torch.bfloat16)
    main_pos = tap_batch["main_positions"].long().to(device)
    main_valid = tap_batch["main_valid"].bool().to(device)
    block_pos = tap_batch["block_positions"].long().to(device)
    prev_tokens = tap_batch["prev_tokens"].long().to(device)
    targets = tap_batch["targets"].long().to(device)
    valid = tap_batch["valid"].bool().to(device)
    global_kv = tap_batch["global_kv"].to(device=device, dtype=torch.bfloat16) if "global_kv" in tap_batch else None
    global_kv_valid = tap_batch["global_kv_valid"].bool().to(device) if "global_kv_valid" in tap_batch else None
    bl = prev_tokens.shape[1]

    has_hidden = "teacher_hidden" in tap_batch
    if has_hidden:
        with torch.no_grad():
            teacher_logits = model.head(tap_batch["teacher_hidden"].to(device))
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
    sum_el = sum_l1 = sum_ce = sum_acc = 0.0

    # Multi-pass within the cached block:
    #   pass 0: cold-start `noise_id`
    #   pass 1: verifier `teacher_logits` top-k soft carry (matches tree-spliced verifier carry)
    #   pass >=2: previous pass `q_draft` top-k soft carry (matches self-conditioned draft carry)
    prev_q_draft: torch.Tensor | None = None
    for p in range(cfg.passes):
        if p == 0:
            carry = None
        else:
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
            # Pad slot 0 (unused since use[:, 0] = False)
            ci_full = F.pad(ci, (0, 0, 1, 0), value=noise_id)
            cp_full = F.pad(cp, (0, 0, 1, 0), value=0.0)
            use = torch.zeros_like(valid)
            use[:, 1:] = valid[:, :-1] & (ci != noise_id).any(dim=-1)
            carry = (ci_full, cp_full, use)

        block_embeds = _make_dspark_block_embeds(model, prev_tokens[:, 0], bl, noise_id, carry)
        pre_norm_h, normed_h = model.forward_dspark_mtp(
            main_win,
            main_pos,
            main_valid,
            block_embeds,
            block_pos,
            valid,
            global_kv=global_kv,
            global_kv_valid=global_kv_valid,
            use_checkpointing=cfg.use_checkpointing,
        )
        q_draft = model.head(normed_h).masked_fill(noise_col, -1e4)
        markov_bias, markov_embed = model.mtp[-1].markov_head(prev_tokens)
        q_markov = (q_draft + markov_bias).masked_fill(noise_col, -1e4)
        conf_logit = model.mtp[-1].confidence_head(pre_norm_h, markov_embed)

        if teacher_logits is not None:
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
        else:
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

        w_active = valid.any(dim=-1)
        pass_loss = _stage1_pass_loss(model, cfg, unit_loss, w_active)
        loss_sum_val += float(pass_loss.detach().item())
        total_units += float(w_active.sum().item())
        sum_el += float((unit_el * w_active.float()).sum().item())
        sum_l1 += float((unit_l1 * w_active.float()).sum().item())
        sum_ce += float((unit_ce * w_active.float()).sum().item())
        sum_acc += float((accepted.float() * w_active.float()).sum().item())

        if p < cfg.passes - 1:
            prev_q_draft = q_draft.detach()
        if backward_per_pass:
            if pass_loss.requires_grad:
                pass_loss.backward()
            del pass_loss, unit_loss, q_draft, q_markov, pre_norm_h, normed_h, markov_bias, markov_embed, conf_logit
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
        "el_sum": sum_el,
        "l1_sum": sum_l1,
        "ce_sum": sum_ce,
        "acc_sum": sum_acc,
    }


# ---------------------------------------------------------------------------
# Checkpoint Save / Resume (Spot-Resilient, Full Unsharded Export + Sharded Optimizer)
# ---------------------------------------------------------------------------


def _export_stage1_weights(model: DSV41Model, cfg: Stage1TrainConfig, ckpt_dir: Path) -> None:
    mesh = model.mesh
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Gather full unsharded FP32 LoRA tensors and full markov/confidence heads across TP group.
    lora_state: dict[str, torch.Tensor] = {}
    for mod in model.lora_modules():
        a_full, b_full = mod.full_lora_ab()
        if mesh.is_main:
            lora_state[f"base_model.model.{mod.adapter_name}.lora_A.weight"] = a_full.cpu()
            lora_state[f"base_model.model.{mod.adapter_name}.lora_B.weight"] = b_full.cpu()

    mtp_last = model.mtp[-1]
    mk_embed = mtp_last.markov_head.embed.full_weight().float().cpu()
    mk_head = mtp_last.markov_head.head.weight.detach().float()
    if mesh.tp_size > 1 and mesh.tp_group is not None and dist.is_initialized():
        parts = [torch.empty_like(mk_head) for _ in range(mesh.tp_size)]
        dist.all_gather(parts, mk_head.contiguous(), group=mesh.tp_group)
        mk_head = torch.cat(parts, dim=0)
    mk_head = mk_head.cpu()
    conf_w = mtp_last.confidence_head.proj.weight.detach().float().cpu()
    tap_mod = getattr(mtp_last, "global_kv_tap", None)
    tap_prefix = f"mtp.{model.cfg.n_mtp_layers - 1}.global_kv_tap"
    tap_state = tap_mod.export_state_dict(prefix=tap_prefix) if tap_mod is not None else {}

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
        heads_dict = {
            "mtp.2.markov_head.embed.weight": mk_embed.contiguous(),
            "mtp.2.markov_head.head.weight": mk_head.contiguous(),
            "mtp.2.confidence_head.proj.weight": conf_w.contiguous(),
            **tap_state,
        }
        save_file(heads_dict, str(ckpt_dir / "stage1_heads.safetensors"))


def save_stage1_checkpoint(
    model: DSV41Model,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: Stage1TrainConfig,
    ckpt_dir: Path,
    *,
    ema: ModelEMA | None = None,
) -> None:
    """Keep resume weights at the root and export a separate unsharded EMA adapter and heads."""
    mesh = model.mesh
    _export_stage1_weights(model, cfg, ckpt_dir)
    if ema is not None:
        with ema.apply_shadow():
            _export_stage1_weights(model, cfg, ckpt_dir / "ema")
        if mesh.is_dp_main:
            save_torch_atomic(ema.state_dict(), ema.checkpoint_path(ckpt_dir, mesh.tp_rank))
    if mesh.is_main:
        (ckpt_dir / "train_state.json").write_text(
            json.dumps({"step": step, "config": asdict(cfg)}, indent=2), encoding="utf-8"
        )

    # Save per-TP-rank optimizer state on DP rank 0 (identical across DP replicas).
    if mesh.is_dp_main:
        opt_payload = {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(mesh.device) if mesh.device.type == "cuda" else None,
        }
        save_torch_atomic(opt_payload, ckpt_dir / f"optimizer_tp{mesh.tp_rank}.pt")

    if dist.is_initialized():
        dist.barrier()


def _restore_stage1_optimizer(model: DSV41Model, optimizer: torch.optim.Optimizer, state: dict[str, Any]) -> None:
    """Match Adam moments by name across grouped and legacy model-order checkpoints."""
    saved = state["param_groups"]
    names = {p: name for name, p in model.named_parameters() if p.requires_grad}
    if "param_names" in saved[0]:
        ids = {name: i for group in saved for name, i in zip(group["param_names"], group["params"], strict=True)}
    else:
        ids = dict(zip(names.values(), saved[0]["params"], strict=True))
    if ids.keys() != set(names.values()):
        raise ValueError("Stage 1 optimizer checkpoint does not match trainable parameters")
    # Keep current group membership, decay exclusions and LR multipliers even on resume.
    groups = [dict(group, params=[ids[names[p]] for p in group["params"]]) for group in optimizer.param_groups]
    optimizer.load_state_dict({"state": state["state"], "param_groups": groups})


def load_stage1_checkpoint(
    model: DSV41Model,
    optimizer: torch.optim.Optimizer,
    ckpt_dir: Path,
    *,
    load_optimizer: bool = True,
    ema: ModelEMA | None = None,
) -> int:
    """Restore Stage 1 LoRA, Markov/Confidence heads, and optimizer state; returns resumed step."""
    mesh = model.mesh
    lora_state = load_file(str(ckpt_dir / "adapter_model.safetensors"), device="cpu")
    for mod in model.lora_modules():
        a_key = f"base_model.model.{mod.adapter_name}.lora_A.weight"
        b_key = f"base_model.model.{mod.adapter_name}.lora_B.weight"
        mod.load_full_lora_ab(lora_state[a_key], lora_state[b_key])

    heads = load_file(str(ckpt_dir / "stage1_heads.safetensors"), device="cpu")
    mtp_last = model.mtp[-1]
    with torch.no_grad():
        mk_e = heads["mtp.2.markov_head.embed.weight"]
        mk_h = heads["mtp.2.markov_head.head.weight"]
        if mesh.tp_size > 1:
            chunk = mk_e.shape[0] // mesh.tp_size
            mk_e = mk_e.narrow(0, mesh.tp_rank * chunk, chunk)
            mk_h = mk_h.narrow(0, mesh.tp_rank * chunk, chunk)
        mtp_last.markov_head.embed.weight.copy_(mk_e.to(device=mesh.device, dtype=torch.float32))
        mtp_last.markov_head.head.weight.copy_(mk_h.to(device=mesh.device, dtype=torch.float32))
        mtp_last.confidence_head.proj.weight.copy_(
            heads["mtp.2.confidence_head.proj.weight"].to(device=mesh.device, dtype=torch.float32)
        )
        tap_mod = getattr(mtp_last, "global_kv_tap", None)
        if tap_mod is not None:
            tap_prefix = f"mtp.{model.cfg.n_mtp_layers - 1}.global_kv_tap"
            if f"{tap_prefix}.o_up.weight" in heads:
                tap_mod.load_state_dict_from_flat(heads, prefix=tap_prefix)
            elif "mtp.2.global_kv_tap.o_up.weight" in heads:
                tap_mod.load_state_dict_from_flat(heads, prefix="mtp.2.global_kv_tap")

    opt_path = ckpt_dir / f"optimizer_tp{mesh.tp_rank}.pt"
    step = int(json.loads((ckpt_dir / "train_state.json").read_text(encoding="utf-8"))["step"]) if load_optimizer else 0
    if load_optimizer and opt_path.is_file():
        payload = torch.load(str(opt_path), map_location="cpu", weights_only=False)
        _restore_stage1_optimizer(model, optimizer, payload["optimizer"])
    if ema is not None:
        ema.restore(ckpt_dir, mesh.tp_rank)
    return step


# ---------------------------------------------------------------------------
# Main Training Entrypoint (Reusable Programmatically in Smoke Tests)
# ---------------------------------------------------------------------------


def run_stage1_training(
    cfg: Stage1TrainConfig,
    *,
    model_override: DSV41Model | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (`SoloDSpark`) training or tap capture; returns summary metrics."""
    if torch.cuda.is_available() and cfg.device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if cfg.compile_ops:
        enable_compiled_hot_ops()

    tp_size = 1 if cfg.mode == "cached_dp8" else cfg.tp_size
    mesh = model_override.mesh if model_override is not None else ProcessMesh.setup(tp_size, cfg.device)

    if model_override is not None:
        model = model_override
    else:
        mcfg = DSV41Config.from_checkpoint_dir(cfg.model_dir, max_seq_len=cfg.max_seq_len)
        engram_tmap = build_engram_token_map(cfg.model_dir, mcfg) if cfg.mode != "cached_dp8" else None
        model = DSV41Model(
            mcfg,
            mesh,
            build_backbone=(cfg.mode != "cached_dp8"),
            build_mtp=True,
            backbone_lora_targets=None,
            mtp_lora_targets=STAGE1_MTP_LORA_TARGETS,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            train_mtp_heads=True,
            enable_global_kv_tap=cfg.enable_global_kv_tap,
            global_kv_tap_heads=cfg.global_kv_tap_heads,
            global_kv_tap_rank=cfg.global_kv_tap_rank,
            use_native_kernels=cfg.use_native_kernels,
            engram_token_map=engram_tmap,
        )
        load_dsv41_hf_checkpoint(model, cfg.model_dir, mtp_only=(cfg.mode == "cached_dp8"))

    if cfg.mode == "capture_taps":
        dataset = SoloSpecCorpusDataset(
            cfg.corpus_path,
            windows=cfg.windows_per_seq,
            min_remaining=cfg.min_remaining,
            reach=cfg.passes * cfg.block_len + 1,
            seed=cfg.seed,
            max_completion_tokens=cfg.max_completion_tokens,
            forbidden_completion_ids=(model.cfg.dspark_noise_token_id,),
        )
        out_taps = capture_stage1_taps(model, dataset, cfg)
        return {"mode": "capture_taps", "taps_dir": str(out_taps)}

    all_params, rep_params = model.trainable_parameters()
    use_fused = mesh.device.type == "cuda"
    optimizer = torch.optim.AdamW(
        build_stage1_param_groups(
            model, base_lr=cfg.lr, weight_decay=cfg.weight_decay,
            tap_lr_mult=cfg.tap_lr_mult, head_lr_mult=cfg.head_lr_mult,
        ),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
        fused=use_fused,
    )

    if cfg.init_from and not cfg.resume:
        load_stage1_checkpoint(model, optimizer, Path(cfg.init_from), load_optimizer=False)
    ema = None
    if cfg.ema_decay > 0:
        ema = ModelEMA(((n, p) for n, p in model.named_parameters() if p.requires_grad), cfg.ema_decay)
    start_step = 0
    if cfg.resume:
        start_step = load_stage1_checkpoint(model, optimizer, Path(cfg.resume), ema=ema)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preempted = {"flag": False}

    def _handle_sig(_signum, _frame):
        preempted["flag"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGUSR1, _handle_sig)

    is_live = cfg.mode in LIVE_STAGE1_MODES
    if is_live:
        dataset = SoloSpecCorpusDataset(
            cfg.corpus_path,
            windows=cfg.windows_per_seq,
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
    else:
        tap_ds = CachedTapDataset(cfg.taps_dir)
        rng = np.random.default_rng(cfg.seed)
        total_draws = cfg.max_steps * mesh.dp_size * cfg.grad_accum_steps * cfg.seqs_per_microbatch
        draws = rng.integers(0, len(tap_ds), size=total_draws)
        seq_lens = None

    history: list[dict[str, Any]] = []
    lr_keys = {"mtp_lora": "lr_lora", "mtp_heads": "lr_heads", "global_kv_tap": "lr_tap"}
    t_start = time.perf_counter()

    for step in range(start_step, cfg.max_steps):
        t_step0 = time.perf_counter()
        lr_mult = compute_lr_multiplier(
            step, cfg.max_steps, cfg.warmup_steps, schedule=cfg.lr_schedule, min_lr_ratio=cfg.min_lr_ratio,
            decay_steps=cfg.wsd_decay_steps, decay_type=cfg.wsd_decay_type,
        )
        cur_lr = cfg.lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        optimizer.zero_grad(set_to_none=True)
        local_units = 0.0
        step_metrics = {"loss_sum": 0.0, "el_sum": 0.0, "l1_sum": 0.0, "ce_sum": 0.0, "acc_sum": 0.0}
        step_pad_lens: list[int] = []

        sb_size = mesh.dp_size * cfg.seqs_per_microbatch

        for micro in range(cfg.grad_accum_steps):
            sb_base = (step * cfg.grad_accum_steps + micro) * sb_size
            m_start = sb_base + mesh.dp_rank * cfg.seqs_per_microbatch
            m_draws = [int(draws[m_start + b]) for b in range(cfg.seqs_per_microbatch)]
            if is_live:
                assert seq_lens is not None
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
                    step_pad_lens.append(int(batch["input_ids"].shape[1]))
                    _, m = stage1_live_forward_step(model, batch, cfg, backward_per_pass=True)
                    local_units += m["units"]
                    for k in step_metrics:
                        step_metrics[k] += m[k]
            else:
                tap_batch = tap_ds.get_batch(m_draws, mesh.device)
                _, m = stage1_cached_forward_step(model, tap_batch, cfg, backward_per_pass=True)
                local_units += m["units"]
                for k in step_metrics:
                    step_metrics[k] += m[k]

        global_units = mesh.sync_dp_grads_and_scale(all_params, local_units)
        mesh.sync_replicated_grads_tp(rep_params)
        tap_mod = getattr(model.mtp[-1], "global_kv_tap", None) if len(model.mtp) > 0 else None
        tap_grad_norm = 0.0
        if tap_mod is not None:
            g_sq = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for p in tap_mod.parameters()
                if p.grad is not None
            )
            tap_grad_norm = float(g_sq**0.5)
        grad_norm = mesh.clip_grad_norm_tp(all_params, rep_params, cfg.max_grad_norm)
        optimizer.step()
        if ema is not None:
            ema.update()

        vec = torch.tensor(
            [step_metrics["loss_sum"], step_metrics["el_sum"], step_metrics["l1_sum"], step_metrics["ce_sum"], step_metrics["acc_sum"]],
            dtype=torch.float64,
            device=mesh.device,
        )
        mesh.all_reduce_dp_tensor(vec)
        loss_u, el_u, l1_u, ce_u, acc_u = (vec / global_units).tolist()
        step_s = max(time.perf_counter() - t_step0, 1e-6)
        row: dict[str, Any] = {
            "step": step + 1,
            "lr": cur_lr,
            **{lr_keys[pg["name"]]: pg["lr"] for pg in optimizer.param_groups},
            "loss": loss_u,
            "el": el_u,
            "markov_l1": l1_u,
            "ce": ce_u,
            "accept_len": 1.0 + acc_u,
            "units": global_units,
            "grad_norm": grad_norm,
            "step_s": round(step_s, 3),
            "units_per_s": round(global_units / step_s, 1),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        if tap_mod is not None:
            row.update(compute_tap_health_telemetry(tap_mod, step=step + 1))
            row["tap_grad_norm"] = round(tap_grad_norm, 6)
        if step_pad_lens:
            row["mean_pad_len"] = round(sum(step_pad_lens) / len(step_pad_lens), 1)
        if mesh.device.type == "cuda":
            row["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(mesh.device) / (1024**3), 2)
        history.append(row)
        if mesh.is_main and ((step + 1) % cfg.log_steps == 0 or step + 1 == cfg.max_steps):
            print(json.dumps(row), flush=True)

        if ((step + 1) % cfg.save_steps == 0) or preempted["flag"]:
            save_stage1_checkpoint(model, optimizer, step + 1, cfg, out_dir / f"checkpoint-{step + 1:06d}", ema=ema)
            if preempted["flag"]:
                break

    final_dir = out_dir / "final"
    save_stage1_checkpoint(model, optimizer, history[-1]["step"] if history else start_step, cfg, final_dir, ema=ema)
    return {"final_dir": str(final_dir), "history": history, "trainable_params": sum(p.numel() for p in all_params)}


def parse_args(argv: list[str] | None = None) -> Stage1TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--mode",
        choices=["live", "live_dp2_tp4", "live_dp4_tp2", "cached_dp8", "capture_taps"],
        default="live_dp4_tp2",
    )
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--corpus-path", default="")
    ap.add_argument("--taps-dir", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None, help="Load Stage 1 weights only (cross-TP warm start, fresh optimizer/step=0).")
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--block-len", type=int, default=16)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--windows-per-seq", type=int, default=8)
    ap.add_argument("--carry-topk", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--lora-rank", type=int, default=256)
    ap.add_argument("--lora-alpha", type=float, default=512.0)
    ap.add_argument("--enable-global-kv-tap", action="store_true", help="Enable zero-init read-only mtp.2 GlobalKVTap into layer-20 global KV.")
    ap.add_argument("--global-kv-tap-heads", type=int, default=None, help="Number of GlobalKVTap query heads (default: config.global_kv_tap_heads=16).")
    ap.add_argument("--global-kv-tap-rank", type=int, default=None, help="GlobalKVTap bottleneck rank (default: config.global_kv_tap_rank=256).")
    ap.add_argument("--lambda-markov", type=float, default=0.5)
    ap.add_argument("--lambda-conf", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine")
    ap.add_argument("--min-lr-ratio", type=float, default=0.0)
    ap.add_argument("--wsd-decay-steps", type=int, default=0)
    ap.add_argument("--wsd-decay-type", choices=["cosine", "linear", "sqrt"], default="cosine")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Enable EMA and export weights under ema/ when positive.")
    ap.add_argument("--tap-lr-mult", type=float, default=1.0, help="Try 3.0-5.0 with --enable-global-kv-tap.")
    ap.add_argument("--head-lr-mult", type=float, default=1.0)
    ap.add_argument("--lambda-tap-sink-reg", type=float, default=0.0)
    ap.add_argument("--tap-sink-low", type=float, default=0.15)
    ap.add_argument("--tap-sink-high", type=float, default=0.85)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=15000)
    ap.add_argument("--seqs-per-microbatch", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=32)
    ap.add_argument("--length-bucket-pool", type=int, default=2048, help="DP-synced length-bucket superbatch pool (0=disabled).")
    ap.add_argument("--long-seq-split-threshold", type=int, default=5632, help="Auto-split superbatches above this seq len (0=disabled).")
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--log-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--use-checkpointing", action="store_true")
    ap.add_argument("--no-native-kernels", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile pure tensor hot ops (mHC Sinkhorn, dense attn).")
    ap.add_argument("--capture-topk", type=int, default=32)
    ap.add_argument("--capture-max-records", type=int, default=0)
    ap.add_argument("--device", default=None)
    ns = ap.parse_args(argv)
    return Stage1TrainConfig(
        mode=ns.mode,
        model_dir=ns.model_dir,
        corpus_path=ns.corpus_path,
        taps_dir=ns.taps_dir,
        output_dir=ns.output_dir,
        resume=ns.resume,
        init_from=ns.init_from,
        tp_size=ns.tp_size,
        block_len=ns.block_len,
        passes=ns.passes,
        windows_per_seq=ns.windows_per_seq,
        carry_topk=ns.carry_topk,
        max_seq_len=ns.max_seq_len,
        lora_rank=ns.lora_rank,
        lora_alpha=ns.lora_alpha,
        enable_global_kv_tap=ns.enable_global_kv_tap,
        global_kv_tap_heads=ns.global_kv_tap_heads,
        global_kv_tap_rank=ns.global_kv_tap_rank,
        lambda_markov=ns.lambda_markov,
        lambda_conf=ns.lambda_conf,
        lr=ns.lr,
        lr_schedule=ns.lr_schedule,
        min_lr_ratio=ns.min_lr_ratio,
        wsd_decay_steps=ns.wsd_decay_steps,
        wsd_decay_type=ns.wsd_decay_type,
        ema_decay=ns.ema_decay,
        tap_lr_mult=ns.tap_lr_mult,
        head_lr_mult=ns.head_lr_mult,
        lambda_tap_sink_reg=ns.lambda_tap_sink_reg,
        tap_sink_low=ns.tap_sink_low,
        tap_sink_high=ns.tap_sink_high,
        weight_decay=ns.weight_decay,
        max_grad_norm=ns.max_grad_norm,
        warmup_steps=ns.warmup_steps,
        max_steps=ns.max_steps,
        seqs_per_microbatch=ns.seqs_per_microbatch,
        grad_accum_steps=ns.grad_accum_steps,
        length_bucket_pool=ns.length_bucket_pool,
        long_seq_split_threshold=ns.long_seq_split_threshold,
        save_steps=ns.save_steps,
        log_steps=ns.log_steps,
        seed=ns.seed,
        use_checkpointing=ns.use_checkpointing,
        use_native_kernels=not ns.no_native_kernels,
        compile_ops=ns.compile,
        capture_topk=ns.capture_topk,
        capture_max_records=ns.capture_max_records,
        device=ns.device,
    )


if __name__ == "__main__":
    run_stage1_training(parse_args())
