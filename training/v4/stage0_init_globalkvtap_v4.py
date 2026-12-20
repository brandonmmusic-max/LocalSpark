#!/usr/bin/env python3
"""Stage-0 Data-PCA + NoPE Layer-20 Value-Decoder Warm-Start Initializer for LocalSpark v4.

Produces exact Flare-compatible (foldable `head_gate`) Stage-0 warm-start checkpoints for both
`pre_mtp2_ffn` (`mtp.2.global_kv_tap`) and `pre_mtp1_ffn` (`mtp.1.global_kv_tap`) in ~3 minutes
on a single H100 (or CPU for synthetic tests):

1. Eigendecompose `l37_q_cov.pt` (`q_cov_fp64 [H*D, H*D]`) -> orthonormal `U_q [H*D, q_rank]`.
2. Train NoPE-only (`W1[:, -rope_head_dim:] = 0` every step) rank-`o_rank` bottleneck value
   decoder `layer20_kv_nope -> token_id` on `l20_nope_reservoir.pt` against frozen v3.1
   `mtp[-1].norm -> head`, logging train and held-out val top-1 / top-5 accuracy.
3. Run frozen v3.1 `mtp.0..2` on `stage0_align_subset.pt` (`~4,096` stratified windows from cached
   tap shards) to extract `c_mid1` (`pre_mtp1_ffn`) and `c_mid2` (`pre_mtp2_ffn`) streams and
   solve exact primal FP64 ridge regression `q_down = solve(X^T X + lam I, X^T (Q_37 @ U_q)).T`,
   scaling `q_up = U_q * tgt_rms`, `o_down = W1 / num_heads` replicated across heads,
   `o_up = W2 * (stream_rms / dec_rms)`, `head_gate = 0.15`, `attn_sink = L37_sink_sel + 2.5`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import safe_open

from dsv41_core import (
    DSV41Config,
    DSV41Model,
    ProcessMesh,
    _gather_freqs_checked,
    apply_rotary_emb_outplace,
    load_dsv41_hf_checkpoint,
    make_identity_pre_mix,
    tp_copy_to_region,
)
from fp4_fp8_frozen_autograd import dequant_fp8_e8m0, dequant_mxfp8_1x32_e8m0


def _dequantize_tap_fp8_local(q: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    num_groups = scale.shape[-1]
    if num_groups == 1:
        return (q.to(torch.float32) * scale.to(torch.float32)).to(dtype=dtype)
    dim = q.shape[-1]
    g = dim // num_groups
    qg = q.to(torch.float32).reshape(*q.shape[:-1], num_groups, g)
    return (qg * scale.to(torch.float32).unsqueeze(-1)).reshape_as(q).to(dtype=dtype)


def _normalize_hf_key_local(raw_key: str) -> str:
    k = raw_key
    if k.startswith("model."):
        k = k[len("model.") :]
    return k.replace(".self_attn.", ".attn.").replace(".mlp.", ".ffn.").replace(".weight_scale_inv", ".scale")


@torch.no_grad()
def load_backbone_layer_q_weights(
    model_dir: str | Path,
    layer_id: int,
    sel_heads: list[int],
    cfg: DSV41Config,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Load exact dequantized FP32 query-side weights for `layers.{layer_id}` selected heads."""
    base_dir = Path(model_dir)
    pref = f"layers.{layer_id}."
    wanted = {
        f"{pref}attn_norm.weight",
        f"{pref}attn.wq_a.weight",
        f"{pref}attn.wq_a.scale",
        f"{pref}attn.q_norm.weight",
        f"{pref}attn.wq_b.weight",
        f"{pref}attn.wq_b.scale",
        f"{pref}attn.attn_sink",
    }
    raw: dict[str, torch.Tensor] = {}
    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[Path, list[str]] = {}
        for rk, fname in wm.items():
            nk = _normalize_hf_key_local(rk)
            if nk in wanted:
                by_shard.setdefault(base_dir / fname, []).append(rk)
        for sp, rks in by_shard.items():
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for rk in rks:
                    nk = _normalize_hf_key_local(rk)[len(pref) :]
                    raw[nk] = f.get_tensor(rk).to(device)
    else:
        for sp in sorted(base_dir.glob("*.safetensors")):
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for rk in f.keys():
                    nk_full = _normalize_hf_key_local(rk)
                    if nk_full in wanted:
                        raw[nk_full[len(pref) :]] = f.get_tensor(rk).to(device)

    def _deq(name: str) -> torch.Tensor:
        w = raw[f"{name}.weight"]
        sc_k = f"{name}.scale"
        if w.dtype == torch.float8_e4m3fn and sc_k in raw:
            s = raw[sc_k]
            n, k_dim = int(w.shape[0]), int(w.shape[1])
            if tuple(s.shape) == (n, (k_dim + 31) // 32):
                return dequant_mxfp8_1x32_e8m0(w, s, out_dtype=torch.float32)
            block_sz = 128 if tuple(s.shape) == ((n + 127) // 128, (k_dim + 127) // 128) else 32
            return dequant_fp8_e8m0(w, s, block_size=block_sz, out_dtype=torch.float32)
        return w.float()

    wq_b = _deq("attn.wq_b")
    sel_t = torch.tensor(sel_heads, dtype=torch.long, device=device)
    wq_b_sel = (
        wq_b.view(cfg.n_heads, cfg.head_dim, -1)
        .index_select(0, sel_t)
        .reshape(len(sel_heads) * cfg.head_dim, -1)
        .contiguous()
    )
    return {
        "attn_norm": raw["attn_norm.weight"].float().contiguous(),
        "q_norm": raw["attn.q_norm.weight"].float().contiguous(),
        "wq_a": _deq("attn.wq_a").contiguous(),
        "wq_b_sel": wq_b_sel,
        "attn_sink_sel": raw["attn.attn_sink"].float().index_select(0, sel_t).contiguous(),
    }


@torch.no_grad()
def compute_q_pca_basis(
    q_cov_fp64: torch.Tensor,
    q_count: int,
    q_rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    """Eigendecompose FP64 `Q^T Q` covariance -> `(U_q [H*D, q_rank], cov_tgt_rms, explained_var)`."""
    cov = q_cov_fp64.to(device=device, dtype=torch.float64) / float(max(int(q_count), 1))
    cov = 0.5 * (cov + cov.T)
    evals, evecs = torch.linalg.eigh(cov)
    rq = min(int(q_rank), int(evals.numel()))
    top_evals = evals[-rq:].flip(-1).clamp_min(0.0)
    u_q = evecs[:, -rq:].flip(-1).float().contiguous()
    total_var = float(evals.clamp_min(0.0).sum().clamp_min(1e-12).item())
    explained_var = float(top_evals.sum().item() / total_var)
    cov_tgt_rms = float(math.sqrt(float(top_evals.mean().item())))
    return u_q, cov_tgt_rms, explained_var


def train_nope_value_decoder(
    model: DSV41Model,
    kv_nope: torch.Tensor,
    token_id: torch.Tensor,
    device: torch.device,
    *,
    o_rank: int = 256,
    steps: int = 2000,
    batch_size: int = 2048,
    lr: float = 3e-3,
    min_lr: float = 1e-4,
    weight_decay: float = 0.01,
    log_every: int = 200,
    seed: int = 20261219,
) -> tuple[nn.Sequential, dict[str, Any]]:
    """Train NoPE-only (`W1[:, -rope_head_dim:] = 0` every step) rank-`o_rank` value decoder
    `layer20_kv_nope -> token_id` against frozen `mtp[-1].norm -> head`."""
    torch.manual_seed(seed)
    cfg = model.cfg
    head_dim = int(cfg.head_dim)
    rope_dim = int(cfg.rope_head_dim)
    nope_dim = head_dim - rope_dim
    dim = int(cfg.dim)

    if kv_nope.shape[1] == head_dim:
        kv_nope_src = kv_nope[:, :nope_dim]
    elif kv_nope.shape[1] == nope_dim:
        kv_nope_src = kv_nope
    else:
        raise ValueError(f"Expected kv_nope width {nope_dim} or {head_dim}, got {kv_nope.shape[1]}")

    n_total = int(kv_nope_src.shape[0])
    if n_total < 8:
        raise ValueError(f"Reservoir too small ({n_total} tokens)")

    # Deterministic train/val split (2% val capped at 16,384 tokens, min 10% when tiny synthetic).
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm_all = torch.randperm(n_total, generator=gen)
    n_val = min(16384, max(1, n_total // 50 if n_total >= 500 else n_total // 10))
    val_idx = perm_all[:n_val]
    tr_idx = perm_all[n_val:]
    n_tr = int(tr_idx.numel())

    # Keep reservoir on CPU if huge (>2 GB) or GPU if fits cleanly.
    use_gpu_res = device.type == "cuda" and (n_total * nope_dim * 2) <= (4 * 1024**3)
    if use_gpu_res:
        x_tr_store = kv_nope_src.index_select(0, tr_idx).to(device=device, dtype=torch.bfloat16).contiguous()
        y_tr_store = token_id.index_select(0, tr_idx).to(device=device, dtype=torch.long).contiguous()
        x_va_store = kv_nope_src.index_select(0, val_idx).to(device=device, dtype=torch.bfloat16).contiguous()
        y_va_store = token_id.index_select(0, val_idx).to(device=device, dtype=torch.long).contiguous()
    else:
        x_tr_store = kv_nope_src.index_select(0, tr_idx).to(dtype=torch.bfloat16).contiguous()
        y_tr_store = token_id.index_select(0, tr_idx).to(dtype=torch.long).contiguous()
        x_va_store = kv_nope_src.index_select(0, val_idx).to(dtype=torch.bfloat16).contiguous()
        y_va_store = token_id.index_select(0, val_idx).to(dtype=torch.long).contiguous()

    dec = nn.Sequential(
        nn.Linear(head_dim, int(o_rank), bias=False, device=device, dtype=torch.float32),
        nn.Linear(int(o_rank), dim, bias=False, device=device, dtype=torch.float32),
    )
    with torch.no_grad():
        nn.init.normal_(dec[0].weight, std=1.0 / math.sqrt(head_dim))
        nn.init.normal_(dec[1].weight, std=1.0 / math.sqrt(int(o_rank)))
        dec[0].weight[:, -rope_dim:].zero_()

    opt = torch.optim.AdamW(dec.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(min_lr))

    mtp_norm = model.mtp[-1].norm
    assert mtp_norm is not None
    head_mod = model.head
    eff_bs = min(int(batch_size), n_tr)
    t0 = time.perf_counter()

    def _pad_nope(x_nope: torch.Tensor) -> torch.Tensor:
        return F.pad(x_nope.float(), (0, rope_dim), value=0.0)

    def _eval_split(x_store: torch.Tensor, y_store: torch.Tensor, max_rows: int = 16384) -> tuple[float, float, float]:
        dec.eval()
        n_ev = min(int(x_store.shape[0]), max_rows)
        ce_s, t1_s, t5_s, cnt = 0.0, 0.0, 0.0, 0
        chunk_sz = min(1024, max(1, eff_bs))
        with torch.no_grad():
            for i0 in range(0, n_ev, chunk_sz):
                i1 = min(n_ev, i0 + chunk_sz)
                xb = _pad_nope(x_store[i0:i1].to(device))
                yb = y_store[i0:i1].to(device)
                h = mtp_norm(dec(xb).to(torch.bfloat16))
                lg = head_mod(h).float()
                ce_s += float(F.cross_entropy(lg, yb, reduction="sum").item())
                t1_s += float((lg.argmax(dim=-1) == yb).float().sum().item())
                k5 = min(5, lg.shape[-1])
                t5_s += float((lg.topk(k5, dim=-1).indices == yb.unsqueeze(-1)).any(dim=-1).float().sum().item())
                cnt += int(yb.numel())
        dec.train()
        return ce_s / max(cnt, 1), t1_s / max(cnt, 1), t5_s / max(cnt, 1)

    dec.train()
    last_loss = 0.0
    for st in range(1, int(steps) + 1):
        idx = torch.randint(0, n_tr, (eff_bs,), device=x_tr_store.device)
        xb = _pad_nope(x_tr_store.index_select(0, idx).to(device))
        yb = y_tr_store.index_select(0, idx).to(device)

        h = mtp_norm(dec(xb).to(torch.bfloat16))
        logits = head_mod(h).float()
        loss = F.cross_entropy(logits, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            dec[0].weight[:, -rope_dim:].zero_()
        sched.step()
        last_loss = float(loss.item())

        if log_every > 0 and (st % log_every == 0 or st == steps):
            va_ce, va_t1, va_t5 = _eval_split(x_va_store, y_va_store)
            print(
                f"[stage0-vdec] step {st:4d}/{steps} | tr_ce={last_loss:.3f} | "
                f"val_ce={va_ce:.3f} val_top1={100*va_t1:.2f}% val_top5={100*va_t5:.2f}% | "
                f"lr={sched.get_last_lr()[0]:.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    tr_ce, tr_t1, tr_t5 = _eval_split(x_tr_store, y_tr_store, max_rows=min(16384, n_tr))
    va_ce, va_t1, va_t5 = _eval_split(x_va_store, y_va_store, max_rows=n_val)
    with torch.no_grad():
        dec[0].weight[:, -rope_dim:].zero_()
        probe = _pad_nope(x_va_store[: min(2048, n_val)].to(device))
        dec_rms = float(dec(probe).pow(2).mean().sqrt().clamp_min(1e-6).item())

    stats = {
        "n_total": n_total,
        "n_train": n_tr,
        "n_val": n_val,
        "o_rank": int(o_rank),
        "steps": int(steps),
        "train_ce": round(tr_ce, 4),
        "train_top1": round(tr_t1, 4),
        "train_top5": round(tr_t5, 4),
        "val_ce": round(va_ce, 4),
        "val_top1": round(va_t1, 4),
        "val_top5": round(va_t5, 4),
        "dec_rms": round(dec_rms, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[stage0-vdec] DONE: train top1={100*tr_t1:.2f}% top5={100*tr_t5:.2f}% | "
        f"val top1={100*va_t1:.2f}% top5={100*va_t5:.2f}% | dec_rms={dec_rms:.4f}",
        flush=True,
    )
    return dec, stats


def _mtp_attn_substep(
    layer,
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    block_positions: torch.Tensor,
    main_x_win: torch.Tensor,
    main_positions: torch.Tensor,
    main_valid: torch.Tensor,
    block_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual = x
    attn_pre, attn_post, attn_comb = layer.hc_mixes(x, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
    h_in = layer.attn_norm(layer.hc_pre(x, pre_mix))
    h_attn = layer.attn.forward_dspark_windows(
        h_in, block_positions, main_x_win, main_positions, main_valid, block_valid
    )
    h_mid = layer.hc_post(h_attn, residual, attn_post, attn_comb)
    return h_mid, attn_pre


def _mtp_ffn_substep(layer, h_mid: torch.Tensor, attn_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    residual = h_mid
    ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(h_mid, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base)
    h_ffn = layer.ffn(layer.ffn_norm(layer.hc_pre(h_mid, attn_pre)))
    h_out = layer.hc_post(h_ffn, residual, ffn_post, ffn_comb)
    return h_out, ffn_pre


@torch.no_grad()
def fit_stage0_placements(
    model: DSV41Model,
    align_subset: dict[str, Any],
    taps_dir: Path | None,
    l37_weights: dict[str, torch.Tensor],
    u_q: torch.Tensor,
    dec: nn.Sequential,
    dec_rms: float,
    sel_heads: list[int],
    device: torch.device,
    *,
    placements: tuple[str, ...] = ("pre_mtp2_ffn", "pre_mtp1_ffn"),
    ridge_lambda: float = 500.0,
    head_gate_init: float = 0.15,
    sink_boost: float = 2.5,
    batch_size: int = 32,
) -> dict[str, dict[str, Any]]:
    """Run frozen `v3.1 mtp.0..2` on `stage0_align_subset.pt` and fit exact FP64 ridge `q_down` for each placement."""
    cfg = model.cfg
    dim = int(cfg.dim)
    q_rank = int(u_q.shape[1])
    o_rank = int(dec[0].weight.shape[0])
    num_heads = len(sel_heads)
    head_dim = int(cfg.head_dim)
    noise_id = int(cfg.dspark_noise_token_id)
    n_mtp = len(model.mtp)
    stage_for_pl = {
        "post_mtp2": n_mtp - 1,
        "pre_mtp2_ffn": n_mtp - 1,
        "pre_mtp1_ffn": max(0, n_mtp - 2),
    }

    w_an = l37_weights["attn_norm"].to(device=device, dtype=torch.float32)
    w_qa = l37_weights["wq_a"].to(device=device, dtype=torch.float32)
    w_qn = l37_weights["q_norm"].to(device=device, dtype=torch.float32)
    w_qb = l37_weights["wq_b_sel"].to(device=device, dtype=torch.float32)
    sink_sel = l37_weights["attn_sink_sel"].to(device=device, dtype=torch.float32)
    u_q_dev = u_q.to(device=device, dtype=torch.float32)

    l37_block_in = align_subset["l37_block_in"]  # [N, bl, dim] bf16
    n_align = int(l37_block_in.shape[0])
    shard_paths = align_subset.get("shard_paths")
    shard_indices = align_subset.get("shard_indices")
    row_indices = align_subset.get("row_indices")

    # Group alignment indices by shard so each shard is opened once (or use inline tensors if provided in tests).
    inline_mode = "main_hidden_win" in align_subset
    groups: list[tuple[Path | None, list[tuple[int, int]]]] = []
    if inline_mode:
        groups.append((None, [(i, i) for i in range(n_align)]))
    else:
        assert shard_paths is not None and shard_indices is not None and row_indices is not None
        by_sh: dict[int, list[tuple[int, int]]] = {}
        si_np = shard_indices.cpu().numpy() if isinstance(shard_indices, torch.Tensor) else np.asarray(shard_indices)
        ri_np = row_indices.cpu().numpy() if isinstance(row_indices, torch.Tensor) else np.asarray(row_indices)
        for align_i in range(n_align):
            by_sh.setdefault(int(si_np[align_i]), []).append((align_i, int(ri_np[align_i])))
        for sh_i in sorted(by_sh):
            raw_sp = Path(shard_paths[sh_i])
            if raw_sp.is_file():
                sp = raw_sp
            elif taps_dir is not None and (taps_dir / raw_sp.name).is_file():
                sp = taps_dir / raw_sp.name
            else:
                raise FileNotFoundError(f"Alignment shard not found: {raw_sp} (also checked under {taps_dir})")
            groups.append((sp, by_sh[sh_i]))

    xtx: dict[str, torch.Tensor] = {pl: torch.zeros((dim, dim), dtype=torch.float64, device=device) for pl in placements}
    xtz: dict[str, torch.Tensor] = {pl: torch.zeros((dim, q_rank), dtype=torch.float64, device=device) for pl in placements}
    stream_sq: dict[str, float] = {pl: 0.0 for pl in placements}
    probe_x: dict[str, list[torch.Tensor]] = {pl: [] for pl in placements}
    probe_z: list[torch.Tensor] = []
    probe_budget = 2048
    probe_collected = 0
    z_sq_sum = 0.0
    tok_count = 0

    t0 = time.perf_counter()
    model.eval()

    for sp, pairs in groups:
        sh = align_subset if sp is None else torch.load(str(sp), map_location="cpu", weights_only=True, mmap=True)
        for i0 in range(0, len(pairs), max(1, int(batch_size))):
            chunk = pairs[i0 : i0 + max(1, int(batch_size))]
            a_ids = [c[0] for c in chunk]
            r_ids = [c[1] for c in chunk]
            r_t = torch.tensor(r_ids, dtype=torch.long)

            if "main_hidden_scale" in sh:
                main_win = _dequantize_tap_fp8_local(
                    sh["main_hidden_win"].index_select(0, r_t).to(device),
                    sh["main_hidden_scale"].index_select(0, r_t).to(device),
                    dtype=torch.bfloat16,
                )
            else:
                main_win = sh["main_hidden_win"].index_select(0, r_t).to(device=device, dtype=torch.bfloat16)
            main_pos = sh["main_positions"].index_select(0, r_t).long().to(device)
            main_valid = sh["main_valid"].index_select(0, r_t).bool().to(device)
            block_pos = sh["block_positions"].index_select(0, r_t).long().to(device)
            prev_tokens = sh["prev_tokens"].index_select(0, r_t).long().to(device)
            valid = sh["valid"].index_select(0, r_t).bool().to(device)

            m_bsz, bl = prev_tokens.shape
            blk_ids = torch.full((m_bsz, bl), noise_id, dtype=torch.long, device=device)
            blk_ids[:, 0] = prev_tokens[:, 0]
            block_embeds = model.embed(blk_ids)

            # Run virgin frozen MTP stack capturing pre-FFN and post-MTP streams cleanly.
            main_x = model.mtp[0].project_main_hidden(main_win)
            h = block_embeds.unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)
            pm = make_identity_pre_mix(m_bsz, bl, cfg.hc_mult, device)

            captured: dict[str, torch.Tensor] = {}
            for st_i, layer in enumerate(model.mtp):
                h_mid, attn_pre = _mtp_attn_substep(layer, h, pm, block_pos, main_x, main_pos, main_valid, valid)
                if "pre_mtp1_ffn" in placements and st_i == stage_for_pl["pre_mtp1_ffn"]:
                    captured["pre_mtp1_ffn"] = layer.hc_pre(h_mid, attn_pre)
                if "pre_mtp2_ffn" in placements and st_i == stage_for_pl["pre_mtp2_ffn"]:
                    captured["pre_mtp2_ffn"] = layer.hc_pre(h_mid, attn_pre)
                h, pm = _mtp_ffn_substep(layer, h_mid, attn_pre)
            if "post_mtp2" in placements:
                captured["post_mtp2"] = model.mtp[-1].hc_pre(h, pm)

            # Exact Layer-37 pre-RoPE queries -> project onto DATA-PCA basis `U_q`
            a_t = torch.tensor(a_ids, dtype=torch.long)
            xf = l37_block_in.index_select(0, a_t).to(device=device, dtype=torch.float32)
            xn = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + cfg.norm_eps) * w_an
            ql = F.linear(xn, w_qa)
            ql = ql * torch.rsqrt(ql.square().mean(-1, keepdim=True) + cfg.norm_eps) * w_qn
            q_37 = F.linear(ql, w_qb)  # [m, bl, H*D]
            z_blk = q_37 @ u_q_dev  # [m, bl, q_rank]

            v_flat = valid.reshape(-1)
            if not bool(v_flat.any()):
                continue
            z_flat = z_blk.reshape(-1, q_rank)[v_flat]
            z_f64 = z_flat.double()
            z_sq_sum += float(z_f64.pow(2).sum().item())
            n_v = int(z_flat.shape[0])
            tok_count += n_v

            take_probe = max(0, min(probe_budget - probe_collected, n_v))
            if take_probe > 0:
                probe_z.append(z_flat[:take_probe].cpu())

            for pl in placements:
                c_raw = captured[pl].float().reshape(-1, dim)[v_flat]
                stream_sq[pl] += float(c_raw.double().pow(2).sum().item())
                c_norm = c_raw * torch.rsqrt(c_raw.square().mean(-1, keepdim=True) + cfg.norm_eps)
                c_f64 = c_norm.double()
                xtx[pl].add_(c_f64.T @ c_f64)
                xtz[pl].add_(c_f64.T @ z_f64)
                if take_probe > 0:
                    probe_x[pl].append(c_norm[:take_probe].cpu())
            probe_collected += take_probe
        if sp is not None:
            del sh

    if tok_count == 0:
        raise RuntimeError("Stage-0 alignment subset yielded 0 valid tokens")

    tgt_rms = math.sqrt(z_sq_sum / float(tok_count * q_rank))
    q_up_w = (u_q_dev * tgt_rms).float().cpu().contiguous()

    w1 = dec[0].weight.detach().float().clone()
    w2 = dec[1].weight.detach().float().clone()
    w1[:, -int(cfg.rope_head_dim) :] = 0.0
    o_down_w = (
        w1.unsqueeze(1).expand(o_rank, num_heads, head_dim).reshape(o_rank, num_heads * head_dim) / float(num_heads)
    ).cpu().contiguous()

    probe_z_t = torch.cat(probe_z, dim=0) if probe_z else None
    results: dict[str, dict[str, Any]] = {}
    eye_d = torch.eye(dim, dtype=torch.float64, device=device)

    for pl in placements:
        st_idx = stage_for_pl[pl]
        prefix = f"mtp.{st_idx}.global_kv_tap"
        lhs = xtx[pl] + float(ridge_lambda) * eye_d
        q_down_w = torch.linalg.solve(lhs, xtz[pl]).T.float().cpu().contiguous()

        srms = math.sqrt(stream_sq[pl] / float(tok_count * dim))
        o_up_w = (w2 * (srms / max(float(dec_rms), 1e-6))).float().cpu().contiguous()
        head_gate_w = torch.full((num_heads,), float(head_gate_init), dtype=torch.float32)
        attn_sink_w = (sink_sel.cpu() + float(sink_boost)).float().contiguous()

        cos_tr = 0.0
        if probe_z_t is not None and probe_x[pl]:
            px = torch.cat(probe_x[pl], dim=0)
            pred_z = F.linear(px, q_down_w)
            cos_tr = float(F.cosine_similarity(pred_z, probe_z_t, dim=-1).mean().item())

        state_dict = {
            f"{prefix}.in_norm.weight": torch.ones(dim, dtype=torch.float32),
            f"{prefix}.q_down.weight": q_down_w,
            f"{prefix}.q_norm.weight": torch.ones(q_rank, dtype=torch.float32),
            f"{prefix}.q_up.weight": q_up_w,
            f"{prefix}.attn_sink": attn_sink_w,
            f"{prefix}.o_down.weight": o_down_w,
            f"{prefix}.o_up.weight": o_up_w,
            f"{prefix}.head_gate": head_gate_w,
        }
        meta = {
            "placement": pl,
            "tap_prefix": prefix,
            "stage_idx": st_idx,
            "sel_heads": list(sel_heads),
            "num_heads": num_heads,
            "head_dim": head_dim,
            "q_rank": q_rank,
            "o_rank": o_rank,
            "ridge_lambda": float(ridge_lambda),
            "head_gate_init": float(head_gate_init),
            "sink_boost": float(sink_boost),
            "stream_rms": round(srms, 6),
            "dec_rms": round(float(dec_rms), 6),
            "tgt_rms": round(tgt_rms, 6),
            "train_Q_cos": round(cos_tr, 4),
            "n_align_windows": n_align,
            "n_align_tokens": tok_count,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[stage0-align] {pl:14s} ({prefix}) | stream_rms={srms:.4f} tgt_rms={tgt_rms:.4f} "
            f"train_Q_cos={cos_tr:.4f} | sink_mean={float(attn_sink_w.mean()):.3f} | "
            f"o_up_norm={float(o_up_w.norm()):.3f} | tokens={tok_count}",
            flush=True,
        )
        results[pl] = {"placement": pl, "tap_prefix": prefix, "state_dict": state_dict, "meta": meta}

    return results


def run_stage0_init(
    *,
    model_dir: str | Path,
    base_mtp_merged: str | Path | None,
    taps_dir: str | Path | None,
    l37_q_cov_path: str | Path,
    l20_reservoir_path: str | Path,
    align_subset_path: str | Path,
    output_dir: str | Path,
    q_rank: int = 256,
    o_rank: int = 256,
    vdec_steps: int = 2000,
    vdec_batch_size: int = 2048,
    vdec_lr: float = 3e-3,
    vdec_min_lr: float = 1e-4,
    vdec_wd: float = 0.01,
    ridge_lambda: float = 500.0,
    head_gate_init: float = 0.15,
    sink_boost: float = 2.5,
    placements: tuple[str, ...] = ("pre_mtp2_ffn", "pre_mtp1_ffn"),
    align_batch_size: int = 32,
    device_str: str | None = None,
    seed: int = 20261219,
    model_override: DSV41Model | None = None,
    l37_weights_override: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Execute complete Stage-0 warm-start initialization and write per-placement `.pt` files."""
    t_all = time.perf_counter()
    dev = torch.device(device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Load model (frozen v3.1 mtp.0..2 + embed + head, no backbone required!)
    if model_override is not None:
        model = model_override
        dev = model.mesh.device
    else:
        from eval_localspark_al import load_mtp_merged_into_model

        mesh = ProcessMesh(device=dev)
        cfg = DSV41Config.from_checkpoint_dir(model_dir, max_seq_len=65536)
        model = DSV41Model(
            cfg,
            mesh,
            build_backbone=False,
            build_mtp=True,
            enable_global_kv_tap=False,
            use_native_kernels=False,
        )
        load_dsv41_hf_checkpoint(model, model_dir, mtp_only=True)
        if base_mtp_merged:
            stats_load = load_mtp_merged_into_model(model, base_mtp_merged, skip_global_kv_tap=True)
            print(f"[stage0] Loaded base MTP merged ({base_mtp_merged}): {stats_load}", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    # 2. Load l37_q_cov.pt and eigendecompose -> U_q
    q_cov_obj = torch.load(str(l37_q_cov_path), map_location="cpu", weights_only=False)
    sel_heads = [int(h) for h in q_cov_obj["sel_heads"]]
    u_q, cov_tgt_rms, q_explained_var = compute_q_pca_basis(
        q_cov_obj["l37_q_cov_fp64"], int(q_cov_obj["q_count"]), q_rank=q_rank, device=dev
    )
    print(
        f"[stage0-pca] U_q={tuple(u_q.shape)} q_count={int(q_cov_obj['q_count'])} "
        f"explained_var={100*q_explained_var:.2f}% cov_tgt_rms={cov_tgt_rms:.4f}",
        flush=True,
    )

    # Resolve Layer-37 query weights (prefer saved bundle inside l37_q_cov.pt, else load from model_dir).
    if l37_weights_override is not None:
        l37_w = l37_weights_override
    elif isinstance(q_cov_obj.get("l37_weights"), dict):
        l37_w = q_cov_obj["l37_weights"]
    else:
        l37_layer_id = int(q_cov_obj.get("layer_id", model.cfg.dspark_target_layer_ids[0]))
        l37_w = load_backbone_layer_q_weights(model_dir, l37_layer_id, sel_heads, model.cfg, dev)

    # 3. Train NoPE-only rank-`o_rank` layer20_kv_nope -> token_id decoder
    res_obj = torch.load(str(l20_reservoir_path), map_location="cpu", weights_only=True)
    dec, vdec_stats = train_nope_value_decoder(
        model,
        res_obj["kv_nope"],
        res_obj["token_id"],
        dev,
        o_rank=o_rank,
        steps=vdec_steps,
        batch_size=vdec_batch_size,
        lr=vdec_lr,
        min_lr=vdec_min_lr,
        weight_decay=vdec_wd,
        seed=seed,
    )
    del res_obj

    # 4. Fit primal ridge q_down + assemble Stage-0 inits for each requested placement
    align_obj = torch.load(str(align_subset_path), map_location="cpu", weights_only=False)
    pl_results = fit_stage0_placements(
        model,
        align_obj,
        Path(taps_dir) if taps_dir else None,
        l37_w,
        u_q,
        dec,
        float(vdec_stats["dec_rms"]),
        sel_heads,
        dev,
        placements=placements,
        ridge_lambda=ridge_lambda,
        head_gate_init=head_gate_init,
        sink_boost=sink_boost,
        batch_size=align_batch_size,
    )

    saved_paths: dict[str, str] = {}
    for pl, payload in pl_results.items():
        payload["meta"]["q_pca_explained_var"] = round(q_explained_var, 4)
        payload["meta"]["cov_tgt_rms"] = round(cov_tgt_rms, 6)
        payload["meta"]["decoder_stats"] = vdec_stats
        dst = out_root / f"stage0_init_{pl}.pt"
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(payload, str(tmp))
        tmp.replace(dst)
        saved_paths[pl] = str(dst)

    summary = {
        "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "sel_heads": sel_heads,
        "q_rank": int(q_rank),
        "o_rank": int(o_rank),
        "q_pca_explained_var": round(q_explained_var, 4),
        "cov_tgt_rms": round(cov_tgt_rms, 6),
        "decoder_stats": vdec_stats,
        "placements": {pl: pl_results[pl]["meta"] for pl in placements},
        "saved_files": saved_paths,
    }
    (out_root / "stage0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage0] COMPLETE in {summary['elapsed_s']}s -> {saved_paths}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--base-mtp-merged", default=None, help="Path to frozen v3.1 mtp_merged.safetensors (or dir).")
    ap.add_argument("--taps-dir", default=None, help="Directory containing cached tap shards referenced by align subset.")
    ap.add_argument("--l37-q-cov", required=True, help="Path to l37_q_cov.pt captured during Phase 2.")
    ap.add_argument("--l20-reservoir", required=True, help="Path to l20_nope_reservoir.pt captured during Phase 2.")
    ap.add_argument("--align-subset", required=True, help="Path to stage0_align_subset.pt captured during Phase 2.")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--q-rank", type=int, default=256)
    ap.add_argument("--o-rank", type=int, default=256)
    ap.add_argument("--vdec-steps", type=int, default=2000)
    ap.add_argument("--vdec-batch-size", type=int, default=2048)
    ap.add_argument("--vdec-lr", type=float, default=3e-3)
    ap.add_argument("--vdec-min-lr", type=float, default=1e-4)
    ap.add_argument("--vdec-wd", type=float, default=0.01)
    ap.add_argument("--ridge-lambda", type=float, default=500.0)
    ap.add_argument("--head-gate-init", type=float, default=0.15)
    ap.add_argument("--sink-boost", type=float, default=2.5)
    ap.add_argument("--placements", default="pre_mtp2_ffn,pre_mtp1_ffn")
    ap.add_argument("--align-batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=20261219)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv)
    pls = tuple(p.strip() for p in ns.placements.split(",") if p.strip())
    run_stage0_init(
        model_dir=ns.model_dir,
        base_mtp_merged=ns.base_mtp_merged,
        taps_dir=ns.taps_dir,
        l37_q_cov_path=ns.l37_q_cov,
        l20_reservoir_path=ns.l20_reservoir,
        align_subset_path=ns.align_subset,
        output_dir=ns.output_dir,
        q_rank=ns.q_rank,
        o_rank=ns.o_rank,
        vdec_steps=ns.vdec_steps,
        vdec_batch_size=ns.vdec_batch_size,
        vdec_lr=ns.vdec_lr,
        vdec_min_lr=ns.vdec_min_lr,
        vdec_wd=ns.vdec_wd,
        ridge_lambda=ns.ridge_lambda,
        head_gate_init=ns.head_gate_init,
        sink_boost=ns.sink_boost,
        placements=pls,
        align_batch_size=ns.align_batch_size,
        device_str=ns.device,
        seed=ns.seed,
    )


if __name__ == "__main__":
    main()
