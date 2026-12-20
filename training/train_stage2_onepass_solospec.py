#!/usr/bin/env python3
"""Stage 2 (`One-Pass SoloSpec`) `DP2 x TP4` trainer for DeepSeek-V4.1-Flash-1214 (`layers.0..39`).

Trains row-selective MLA attention LoRA adapters on the frozen 40-layer FP8 + MXFP4 DeepSeek-V4.1
backbone across 8x NVIDIA B200 (`DP2 x TP4`, `~73.4 GiB/GPU` HBM3e + `188.8 GiB` CPU-offloaded
Engram RAM per DP replica = `377.7 GiB` total RAM):

- Target presets (`--lora-target-set`):
  - `full_mla`: `wq_a, wq_b, wkv, wo_b` (`608.2M` params @ `r=256`, `6.80 GiB` FP32 + AdamW)
  - `compact_mla`: `wq_a, wkv, wo_b` (`259.5M` params @ `r=256`)
  - `wo_b_only`: `wo_b` (`136.3M` params @ `r=256`, zero extra TP4 AllReduce)
- Packed One-Pass `[V | P' | D]` forward (`V = block_len`, `mask_id = 128798`):
  - Clean prefix runs once under `torch.no_grad()` (LoRA OFF, exact `top_k=6`, live Engram, CSA2).
  - Verifier rows `0..V-1` (`V`): LoRA OFF, causal/tree mask, exact `top_k=6`, live Engram, zero grad.
  - Duplicated pending anchor row `V` (`P'`): attends to prefix + self; optional anchor supervision.
  - Noisy draft rows `V+1..2V-1` (`D`): LoRA ON, soft top-8 carry / `128798`, attends to prefix +
    all `V` + bidirectional over `D` (never `P'`), zero Engram residual (`engram_mask=False`),
    and `pvd_mixed_topk` shared top-6 MoE routing (`_ROW_VOTES` voting) or row-selective truncation.
  - Per-layer `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` over all 40 layers.
- SoloSpec objective on `online` active rows (accepted prefix + first rejection):
    L_Stage2 = 2.7 * L_EL(q_D, p_V) + 0.3 * L_CE_decay(q_D, y; gamma=0.043)
             + anchor_weight * (TV(q_P', p_P') + CE(q_P', y_P'))
  across `passes=3`, `windows_per_seq=8`, `carry_topk=8`.
- Spot-preemption resilient atomic checkpoints (`--save-steps`, `SIGTERM`/`SIGUSR1`, `--resume`)
  plus `--init-adapter` for post-SVD `r=128` cosine polish fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from dsv41_core import (
    DraftRoutingMode,
    DSV41Config,
    DSV41Model,
    ModelEMA,
    PrefixCache,
    ProcessMesh,
    SoloSpecCorpusDataset,
    build_engram_token_map,
    collate_solospec_batch,
    compute_lr_multiplier,
    enable_compiled_hot_ops,
    load_dsv41_hf_checkpoint,
    make_length_bucketed_draws,
    save_torch_atomic,
    solospec_tv_ce,
    solospec_window_el_ce_loss,
)
from safetensors.torch import load_file, save_file

LORA_TARGET_PRESETS: dict[str, set[str]] = {
    "full_mla": {"wq_a", "wq_b", "wkv", "wo_b"},
    "compact_mla": {"wq_a", "wkv", "wo_b"},
    "wo_b_only": {"wo_b"},
}


@dataclass
class Stage2TrainConfig:
    model_dir: str = ""
    corpus_path: str = ""
    output_dir: str = "./runs/stage2_onepass_solospec"
    resume: str | None = None
    init_adapter: str | None = None
    tp_size: int = 4
    lora_target_set: Literal["full_mla", "compact_mla", "wo_b_only"] = "full_mla"
    lora_rank: int = 256
    lora_alpha: float = 512.0
    block_len: int = 8
    passes: int = 3
    windows_per_seq: int = 8
    carry_topk: int = 8
    min_remaining: int = 2
    max_seq_len: int = 8192
    max_completion_tokens: int | None = None
    draft_routing_mode: DraftRoutingMode = "verifier_pool"
    draft_topk: int = 6
    draft_min_retained_mass: float = 0.0
    el_weight: float = 2.7
    ce_weight: float = 0.3
    ce_pos_decay: float = 0.043
    anchor_weight: float = 0.1
    lora_on_anchor: bool = True
    temperature: float = 1.0
    lr: float = 1.0e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    max_steps: int = 25000
    seqs_per_microbatch: int = 1
    grad_accum_steps: int = 64
    length_bucket_pool: int = 2048
    long_seq_split_threshold: int = 5632
    save_steps: int = 500
    log_steps: int = 10
    seed: int = 20261214
    use_checkpointing: bool = True
    checkpoint_every: int | None = None
    use_native_kernels: bool = True
    compile_ops: bool = False
    device: str | None = None
    lr_schedule: Literal["cosine", "wsd"] = "cosine"
    min_lr_ratio: float = 0.0
    wsd_decay_steps: int = 0
    wsd_decay_type: Literal["cosine", "linear", "sqrt"] = "cosine"
    ema_decay: float = 0.0

    def effective_checkpoint_every(self) -> int:
        if self.checkpoint_every is not None:
            return int(self.checkpoint_every)
        return 1 if self.use_checkpointing else 0


def _build_draft_embeds(
    model: DSV41Model,
    num_w: int,
    d_len: int,
    mask_id: int,
    carry: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    device: torch.device,
) -> torch.Tensor:
    """Build `[W, V - 1, dim]` noisy `D` row embeddings (MASK=128798 or top-8 soft carry)."""
    mask_ids = torch.full((num_w, d_len), mask_id, dtype=torch.long, device=device)
    embeds = model.embed(mask_ids)
    if carry is not None:
        c_ids, c_probs, c_use = carry  # [W, d_len, k], [W, d_len, k], [W, d_len]
        soft = model.soft_embed(c_ids, c_probs)
        embeds = torch.where(c_use.unsqueeze(-1), soft, embeds)
    return embeds


def _next_onepass_carry(
    verify_logits: torch.Tensor,
    anchors: torch.Tensor,
    committed: torch.Tensor,
    last_pos: torch.Tensor,
    *,
    v_len: int,
    carry_topk: int,
    mask_id: int,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Advance anchors by `committed` and build top-k soft carry for the `D` rows (`j=1..V-1`).

    Matches `Model-Optimizer/hf_solospec.py:559-581`:
    - Verifier row `r` (`0 .. V-1`) predicts position `anchor + r + 1`.
    - Next window starts at `next_anchor = anchor + committed`.
    - Next `D` row `d_idx` (`0 .. V-2`, corresponding to block row `j = d_idx + 1` at position
      `next_anchor + d_idx + 1`) was predicted by previous verifier row `src = committed + d_idx`
      (valid if `src <= V - 2`, since row `V - 1` predicts past the previous block).
    """
    device = anchors.device
    d_len = v_len - 1
    k_top = min(carry_topk, verify_logits.shape[-1])
    top_l, top_ids = (verify_logits.detach().float() / temperature).topk(k_top, dim=-1)  # [W, V, k]
    top_p = F.softmax(top_l, dim=-1) * (top_ids != mask_id).float()
    top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    next_anchors = anchors + committed
    d_idx = torch.arange(d_len, device=device)
    src = committed[:, None] + d_idx[None, :]  # [W, V-1]
    use = (src <= (v_len - 2)) & ((next_anchors[:, None] + d_idx[None, :] + 1) <= last_pos[:, None])
    src_clamped = src.clamp(0, v_len - 1)
    has_non_mask = (top_ids != mask_id).any(dim=-1).gather(1, src_clamped)
    use = use & has_non_mask
    src_exp = src_clamped.unsqueeze(-1).expand(-1, -1, k_top)
    carry = (top_ids.gather(1, src_exp), top_p.gather(1, src_exp), use)
    return next_anchors, carry


def stage2_onepass_forward_step(
    model: DSV41Model,
    batch: dict[str, torch.Tensor],
    cfg: Stage2TrainConfig,
    *,
    backward_per_pass: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run clean prefix + multi-pass packed `[V | P' | D]` forward and SoloSpec EL+CE loss.

    When `backward_per_pass=True`, calls `pass_loss.backward()` immediately after each pass
    (since inter-pass carry is detached), cutting peak activation HBM by ~3x with exact grads.
    """
    device = model.mesh.device
    input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
    anchors_2d = batch["anchors"].to(device, non_blocking=(device.type == "cuda"))
    lengths = batch["lengths"].to(device, non_blocking=(device.type == "cuda"))

    win_mask = anchors_2d >= 0
    anchors = anchors_2d[win_mask]
    sequence = win_mask.nonzero(as_tuple=False)[:, 0]

    # 1. Clean prefix pass strictly under torch.no_grad() (LoRA OFF, live Engram, CSA2).
    with torch.no_grad():
        cache: PrefixCache = model.clean_prefix_pass(input_ids)

    mask_id = model.cfg.solospec_mask_token_id
    vocab_size = model.cfg.vocab_size
    mask_col = torch.arange(vocab_size, device=device) == mask_id
    v_len = cfg.block_len
    d_len = v_len - 1
    ckpt_every = cfg.effective_checkpoint_every()

    total_loss: torch.Tensor | None = None
    loss_sum_val = 0.0
    total_units = 0.0
    sum_el = 0.0
    sum_tv = 0.0
    sum_ce = 0.0
    sum_anchor = 0.0
    sum_acc = 0.0

    carry = None
    cur_anchors = anchors
    cur_seq = sequence

    for p in range(cfg.passes):
        seq_len = lengths[cur_seq]
        last_pos = seq_len - 1
        rel_v = torch.arange(v_len, device=device)
        v_pos = cur_anchors[:, None] + rel_v[None, :]  # [W, V]
        valid_v = v_pos <= last_pos[:, None]
        valid_d = valid_v[:, 1:]                       # [W, V-1]
        if not bool(valid_d.any()):
            break

        safe_v_pos = v_pos.clamp_max(last_pos[:, None])
        verify_ids = input_ids[cur_seq[:, None], safe_v_pos]  # [W, V] (verifier ground-truth prefix tokens)
        targets_d = verify_ids[:, 1:]                         # [W, V-1] tokens at [s+1 .. s+V-1]

        # Teacher verifier logits for D rows (position s+r predicted by clean hidden at s+r-1).
        with torch.no_grad():
            d_teacher_pos = (v_pos[:, 1:] - 1).clamp(0, cache.seq_len - 1)
            teacher_d = model.head(cache.hidden[cur_seq[:, None], d_teacher_pos])  # [W, V-1, V]
            if cfg.anchor_weight > 0.0:
                anchor_prev = (cur_anchors - 1).clamp_min(0)
                teacher_p = model.head(cache.hidden[cur_seq, anchor_prev])         # [W, V]
            else:
                teacher_p = None

        draft_embeds = _build_draft_embeds(model, cur_anchors.shape[0], d_len, mask_id, carry, device)

        # Packed One-Pass [V | P' | D] forward with configurable checkpoint_every stride.
        v_hidden, p_hidden, d_hidden = model.forward_onepass_pvd(
            cache,
            cur_anchors,
            cur_seq,
            verify_ids,
            draft_embeds,
            valid_v=valid_v,
            valid_d=valid_d,
            draft_routing_mode=cfg.draft_routing_mode,
            draft_topk=cfg.draft_topk,
            draft_min_retained_mass=cfg.draft_min_retained_mass,
            supervise_anchor=(cfg.anchor_weight > 0.0),
            lora_on_anchor=(cfg.anchor_weight > 0.0 and cfg.lora_on_anchor),
            use_checkpointing=(ckpt_every > 0),
            checkpoint_every=ckpt_every,
        )

        # MASK=128798 is never proposed and gets no gradient.
        logits_d = model.head(d_hidden).masked_fill(mask_col, -1e4)  # [W, V-1, vocab]
        with torch.no_grad():
            proposals = logits_d.argmax(dim=-1)  # [W, V-1]
            accepted = ((proposals == targets_d) & valid_d).long().cumprod(dim=-1).sum(dim=-1)  # [W]
            rel_d = torch.arange(1, v_len, device=device)
            supervised = (rel_d[None, :] <= (accepted[:, None] + 1)) & valid_d

        unit_loss, unit_el, unit_tv, unit_ce = solospec_window_el_ce_loss(
            logits_d,
            teacher_d,
            targets_d,
            supervised,
            el_weight=cfg.el_weight,
            ce_weight=cfg.ce_weight,
            ce_pos_decay=cfg.ce_pos_decay,
            temperature=cfg.temperature,
        )

        if cfg.anchor_weight > 0.0 and teacher_p is not None:
            has_anchor = cur_anchors > 0
            logits_p = model.head(p_hidden).masked_fill(mask_col, -1e4)
            anc_tv, anc_ce = solospec_tv_ce(
                logits_p, teacher_p, verify_ids[:, 0], temperature=cfg.temperature
            )
            anc_term = (anc_tv + anc_ce) * has_anchor.float()
            unit_loss = unit_loss + cfg.anchor_weight * anc_term
            sum_anchor += float(anc_term.sum().item())

        w_active = valid_d.any(dim=-1)
        pass_loss = (unit_loss * w_active.float()).sum()
        loss_sum_val += float(pass_loss.detach().item())

        total_units += float(w_active.sum().item())
        sum_el += float((unit_el * w_active.float()).sum().item())
        sum_tv += float((unit_tv * w_active.float()).sum().item())
        sum_ce += float((unit_ce * w_active.float()).sum().item())
        sum_acc += float((accepted.float() * w_active.float()).sum().item())

        # Capture detached v_hidden before freeing pass graph via backward_per_pass.
        v_hidden_det = v_hidden.detach() if p < cfg.passes - 1 else None
        if backward_per_pass:
            if pass_loss.requires_grad:
                pass_loss.backward()
            del pass_loss, unit_loss, logits_d, v_hidden, p_hidden, d_hidden
        else:
            total_loss = pass_loss if total_loss is None else (total_loss + pass_loss)

        if p == cfg.passes - 1:
            break

        committed = accepted + 1
        keep = (seq_len - cur_anchors - committed) >= cfg.min_remaining
        if not bool(keep.any()):
            break

        # Next pass carry comes from the detached verifier rows `V` (exact causal verify of proposals).
        with torch.no_grad():
            assert v_hidden_det is not None
            verify_logits_live = model.head(v_hidden_det)
        next_anchors, next_carry = _next_onepass_carry(
            verify_logits_live,
            cur_anchors,
            committed,
            last_pos,
            v_len=v_len,
            carry_topk=cfg.carry_topk,
            mask_id=mask_id,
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
        "tv_sum": sum_tv,
        "ce_sum": sum_ce,
        "anchor_sum": sum_anchor,
        "acc_sum": sum_acc,
    }


# ---------------------------------------------------------------------------
# Checkpoint Save / Resume / Init-Adapter (PEFT FP32 + Atomic Optimizer State)
# ---------------------------------------------------------------------------


def _export_stage2_weights(model: DSV41Model, cfg: Stage2TrainConfig, ckpt_dir: Path) -> None:
    mesh = model.mesh
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(LORA_TARGET_PRESETS[cfg.lora_target_set])

    lora_state: dict[str, torch.Tensor] = {}
    for mod in model.lora_modules():
        a_full, b_full = mod.full_lora_ab()
        if mesh.is_main:
            lora_state[f"base_model.model.{mod.adapter_name}.lora_A.weight"] = a_full.cpu().contiguous()
            lora_state[f"base_model.model.{mod.adapter_name}.lora_B.weight"] = b_full.cpu().contiguous()

    if mesh.is_main:
        save_file(lora_state, str(ckpt_dir / "adapter_model.safetensors"))
        adapter_cfg = {
            "base_model_name_or_path": cfg.model_dir or "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": cfg.lora_rank,
            "lora_alpha": cfg.lora_alpha,
            "target_modules": targets,
            "bias": "none",
            "lora_dropout": 0.0,
            "use_rslora": False,
            "use_dora": False,
            "fan_in_fan_out": False,
            "lora_bias": False,
            "rank_pattern": {},
            "alpha_pattern": {},
            "modules_to_save": None,
            "layers_to_transform": None,
            "layer_replication": None,
            "exclude_modules": None,
            "inference_mode": True,
        }
        (ckpt_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")


def save_stage2_checkpoint(
    model: DSV41Model,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: Stage2TrainConfig,
    ckpt_dir: Path,
    *,
    ema: ModelEMA | None = None,
) -> None:
    """Keep resume weights at the root and export a separate unsharded EMA adapter."""
    mesh = model.mesh
    _export_stage2_weights(model, cfg, ckpt_dir)
    if ema is not None:
        with ema.apply_shadow():
            _export_stage2_weights(model, cfg, ckpt_dir / "ema")
        if mesh.is_dp_main:
            save_torch_atomic(ema.state_dict(), ema.checkpoint_path(ckpt_dir, mesh.tp_rank))
    if mesh.is_main:
        (ckpt_dir / "train_state.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "tp_size": mesh.tp_size,
                    "dp_size": mesh.dp_size,
                    "config": asdict(cfg),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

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


def load_stage2_adapter(model: DSV41Model, adapter_dir: Path) -> None:
    """Load an unsharded PEFT FP32 adapter cleanly into TP-sharded `RowSelectiveLoRALinear` modules."""
    ad_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if ad_cfg.get("use_rslora", False):
        raise ValueError(f"{adapter_dir} uses rslora, which is unsupported.")
    state = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    for mod in model.lora_modules():
        a_key = f"base_model.model.{mod.adapter_name}.lora_A.weight"
        b_key = f"base_model.model.{mod.adapter_name}.lora_B.weight"
        if a_key not in state or b_key not in state:
            raise KeyError(f"Adapter {adapter_dir} missing {a_key} or {b_key}")
        mod.load_full_lora_ab(state[a_key], state[b_key])


def load_stage2_checkpoint(
    model: DSV41Model,
    optimizer: torch.optim.Optimizer,
    ckpt_dir: Path,
    *,
    ema: ModelEMA | None = None,
) -> int:
    load_stage2_adapter(model, ckpt_dir)
    if ema is not None:
        ema.restore(ckpt_dir, model.mesh.tp_rank)
    meta = json.loads((ckpt_dir / "train_state.json").read_text(encoding="utf-8"))
    step = int(meta["step"])
    opt_path = ckpt_dir / f"optimizer_tp{model.mesh.tp_rank}.pt"
    if opt_path.is_file():
        payload = torch.load(str(opt_path), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(payload["optimizer"])
    return step


# ---------------------------------------------------------------------------
# Main Training Entrypoint
# ---------------------------------------------------------------------------


def run_stage2_training(
    cfg: Stage2TrainConfig,
    *,
    model_override: DSV41Model | None = None,
) -> dict[str, Any]:
    """Execute Stage 2 (`One-Pass SoloSpec`) training across `DP2 x TP4` (or single-process test)."""
    if torch.cuda.is_available() and cfg.device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if cfg.compile_ops:
        enable_compiled_hot_ops()

    mesh = model_override.mesh if model_override is not None else ProcessMesh.setup(cfg.tp_size, cfg.device)

    if model_override is not None:
        model = model_override
    else:
        mcfg = DSV41Config.from_checkpoint_dir(cfg.model_dir, max_seq_len=cfg.max_seq_len)
        engram_tmap = build_engram_token_map(cfg.model_dir, mcfg)
        model = DSV41Model(
            mcfg,
            mesh,
            build_backbone=True,
            build_mtp=False,
            backbone_lora_targets=LORA_TARGET_PRESETS[cfg.lora_target_set],
            mtp_lora_targets=None,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            use_native_kernels=cfg.use_native_kernels,
            engram_token_map=engram_tmap,
        )
        load_dsv41_hf_checkpoint(model, cfg.model_dir, mtp_only=False)

    if cfg.init_adapter and not cfg.resume:
        load_stage2_adapter(model, Path(cfg.init_adapter))

    all_params, rep_params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(
        all_params,
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
        fused=(mesh.device.type == "cuda"),
    )

    ema = None
    if cfg.ema_decay > 0:
        ema = ModelEMA(((n, p) for n, p in model.named_parameters() if p.requires_grad), cfg.ema_decay)
    start_step = 0
    if cfg.resume:
        start_step = load_stage2_checkpoint(model, optimizer, Path(cfg.resume), ema=ema)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preempted = {"flag": False}

    def _handle_sig(_signum, _frame):
        preempted["flag"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGUSR1, _handle_sig)

    dataset = SoloSpecCorpusDataset(
        cfg.corpus_path,
        windows=cfg.windows_per_seq,
        min_remaining=cfg.min_remaining,
        reach=cfg.passes * cfg.block_len,
        seed=cfg.seed,
        max_completion_tokens=cfg.max_completion_tokens,
        forbidden_completion_ids=(model.cfg.solospec_mask_token_id,),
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

    history: list[dict[str, float]] = []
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
        step_m = {"loss_sum": 0.0, "el_sum": 0.0, "tv_sum": 0.0, "ce_sum": 0.0, "anchor_sum": 0.0, "acc_sum": 0.0}
        step_pad_lens: list[int] = []

        sb_size = mesh.dp_size * cfg.seqs_per_microbatch

        for micro in range(cfg.grad_accum_steps):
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
                step_pad_lens.append(int(batch["input_ids"].shape[1]))
                _, m = stage2_onepass_forward_step(model, batch, cfg, backward_per_pass=True)
                local_units += m["units"]
                for k in step_m:
                    step_m[k] += m[k]

        global_units = mesh.sync_dp_grads_and_scale(all_params, local_units)
        mesh.sync_replicated_grads_tp(rep_params)
        grad_norm = mesh.clip_grad_norm_tp(all_params, rep_params, cfg.max_grad_norm)
        optimizer.step()
        if ema is not None:
            ema.update()

        vec = torch.tensor(
            [step_m["loss_sum"], step_m["el_sum"], step_m["tv_sum"], step_m["ce_sum"], step_m["anchor_sum"], step_m["acc_sum"]],
            dtype=torch.float64,
            device=mesh.device,
        )
        mesh.all_reduce_dp_tensor(vec)
        loss_u, el_u, tv_u, ce_u, anc_u, acc_u = (vec / global_units).tolist()
        step_s = max(time.perf_counter() - t_step0, 1e-6)
        row = {
            "step": step + 1,
            "lr": cur_lr,
            "loss": loss_u,
            "el": el_u,
            "tv": tv_u,
            "ce": ce_u,
            "anchor": anc_u,
            "accept_len": 1.0 + acc_u,
            "units": global_units,
            "grad_norm": grad_norm,
            "step_s": round(step_s, 3),
            "units_per_s": round(global_units / step_s, 1),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        if mesh.device.type == "cuda":
            row["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(mesh.device) / (1024**3), 2)
        if step_pad_lens:
            row["mean_pad_len"] = round(sum(step_pad_lens) / len(step_pad_lens), 1)
        history.append(row)
        if mesh.is_main and ((step + 1) % cfg.log_steps == 0 or step + 1 == cfg.max_steps):
            print(json.dumps(row), flush=True)

        if ((step + 1) % cfg.save_steps == 0) or preempted["flag"]:
            save_stage2_checkpoint(model, optimizer, step + 1, cfg, out_dir / f"checkpoint-{step + 1:06d}", ema=ema)
            if preempted["flag"]:
                break

    final_dir = out_dir / "final"
    save_stage2_checkpoint(model, optimizer, history[-1]["step"] if history else start_step, cfg, final_dir, ema=ema)
    return {"final_dir": str(final_dir), "history": history, "trainable_params": sum(p.numel() for p in all_params)}


def parse_args(argv: list[str] | None = None) -> Stage2TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--corpus-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-adapter", default=None, help="Warm-start adapter (e.g. post-SVD r=128 polish).")
    ap.add_argument("--tp-size", type=int, default=4)
    ap.add_argument("--lora-target-set", choices=list(LORA_TARGET_PRESETS), default="full_mla")
    ap.add_argument("--lora-rank", type=int, default=256)
    ap.add_argument("--lora-alpha", type=float, default=512.0)
    ap.add_argument("--block-len", type=int, default=8)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--windows-per-seq", type=int, default=8)
    ap.add_argument("--carry-topk", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument(
        "--draft-routing-mode",
        choices=["verifier_pool", "shared_topk", "pvd_truncated", "none"],
        default="verifier_pool",
    )
    ap.add_argument("--draft-topk", type=int, default=6)
    ap.add_argument("--draft-min-retained-mass", type=float, default=0.0)
    ap.add_argument("--anchor-weight", type=float, default=0.1)
    ap.add_argument("--no-lora-on-anchor", action="store_true")
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine")
    ap.add_argument("--min-lr-ratio", type=float, default=0.0)
    ap.add_argument("--wsd-decay-steps", type=int, default=0)
    ap.add_argument("--wsd-decay-type", choices=["cosine", "linear", "sqrt"], default="cosine")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Enable EMA and export weights under ema/ when positive.")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=25000)
    ap.add_argument("--seqs-per-microbatch", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=64)
    ap.add_argument("--length-bucket-pool", type=int, default=2048, help="DP-synced length-bucket superbatch pool (0=disabled).")
    ap.add_argument("--long-seq-split-threshold", type=int, default=5632, help="Auto-split superbatches above this seq len (0=disabled).")
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--log-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Activation checkpointing stride over layers (0=disabled, 1=every layer, N=every Nth layer).",
    )
    ap.add_argument("--no-native-kernels", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile pure tensor hot ops (mHC Sinkhorn, dense attn).")
    ap.add_argument("--device", default=None)
    ns = ap.parse_args(argv)
    return Stage2TrainConfig(
        model_dir=ns.model_dir,
        corpus_path=ns.corpus_path,
        output_dir=ns.output_dir,
        resume=ns.resume,
        init_adapter=ns.init_adapter,
        tp_size=ns.tp_size,
        lora_target_set=ns.lora_target_set,
        lora_rank=ns.lora_rank,
        lora_alpha=ns.lora_alpha,
        block_len=ns.block_len,
        passes=ns.passes,
        windows_per_seq=ns.windows_per_seq,
        carry_topk=ns.carry_topk,
        max_seq_len=ns.max_seq_len,
        draft_routing_mode=ns.draft_routing_mode,
        draft_topk=ns.draft_topk,
        draft_min_retained_mass=ns.draft_min_retained_mass,
        anchor_weight=ns.anchor_weight,
        lora_on_anchor=not ns.no_lora_on_anchor,
        lr=ns.lr,
        lr_schedule=ns.lr_schedule,
        min_lr_ratio=ns.min_lr_ratio,
        wsd_decay_steps=ns.wsd_decay_steps,
        wsd_decay_type=ns.wsd_decay_type,
        ema_decay=ns.ema_decay,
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
        use_checkpointing=not ns.no_checkpointing,
        checkpoint_every=ns.checkpoint_every,
        use_native_kernels=not ns.no_native_kernels,
        compile_ops=ns.compile,
        device=ns.device,
    )


if __name__ == "__main__":
    run_stage2_training(parse_args())
