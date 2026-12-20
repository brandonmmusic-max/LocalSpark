#!/usr/bin/env python3
"""Fast zero-leakage Scry-Index probe evaluator for LocalSpark v4 checkpoints (`teacher_capture.pt`).

Evaluates any Stage-1A (`tap_only`), Stage-1B (`tap_plus_mtp2_ffn` / `tap_plus_mtp12_ffn`),
merged `mtp_merged.safetensors`, or `no_tap` baseline on the frozen `teacher_capture.pt`
sequences (~15-30s on 1x H100) and reports exact full-vocab `T = 1.0` Leviathan `AL_d8`,
`AL_d7`, `KL_d1_8`, copied-span attention mass (`sp17`), and `sink` mass (%) across:
  - `b1` (`b1_code_dsv41_core_16k`)
  - `b4` (`b4_legal_copy_20k`)
  - `b_all` (`B_long_ctx_copy`)
  - `a4_a6` (`a4_code_heldout` + `a6_klc_brief_12k`)
  - `a_all` (`A_general`)
  - `overall` and `per_seq`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dsv41_core import (
    DSV41Config,
    DSV41Model,
    GLOBAL_KV_TAP_INDEX_POLICIES,
    GLOBAL_KV_TAP_PLACEMENTS,
    ProcessMesh,
    _normalize_hf_key,
    fake_quantize_global_kv_nvfp4,
    parse_global_kv_index_policy,
    widen_score_sorted_indices,
)
from eval_localspark_al import (
    inspect_mtp_merged_v4_metadata,
    inspect_stage1_dir_v4_metadata,
    load_mtp_merged_into_model,
)
from fp4_fp8_frozen_autograd import FrozenQuantLinear
from merge_stage1_mtp import quantize_mxfp8_1x32


def find_distant_source_pos(input_ids_np: np.ndarray, prompt_len: int, anchor: int) -> int:
    """Find exact distant 6-gram copy match in prompt `[0..prompt_len-16]` for anchor `a`."""
    if anchor + 6 > len(input_ids_np):
        return -1
    pat = input_ids_np[anchor : anchor + 6]
    p0 = int(pat[0])
    limit = max(0, min(prompt_len - 16, anchor - 16))
    if limit <= 0:
        return -1
    matches = np.nonzero(input_ids_np[:limit] == p0)[0]
    for idx in matches:
        ii = int(idx)
        if np.array_equal(input_ids_np[ii : ii + 6], pat):
            return ii
    return -1


def _resolve_policy_slots(
    dsa_row_score_sorted: torch.Tensor,
    anchor: int,
    *,
    index_policy: str,
    cap: int,
) -> torch.Tensor:
    """Compute `[cap]` int32 global KV slot positions under `L36_step0|L36_widen3|L36_widen8`."""
    pol_name, widen_w = parse_global_kv_index_policy(index_policy)
    peaks = dsa_row_score_sorted.to(dtype=torch.int64).reshape(1, -1)
    lim = torch.tensor([max(0, int(anchor))], dtype=torch.int64, device=peaks.device)
    if pol_name == "L36_step0":
        valid = (peaks >= 0) & (peaks < lim[:, None])
        sent = 1 << 30
        p_sent = torch.where(valid, peaks, torch.full_like(peaks, sent)).sort(dim=-1).values
        out = torch.where(p_sent < sent, p_sent, torch.full_like(p_sent, -1)).to(torch.int32)[0]
        if out.numel() < cap:
            out = F.pad(out, (0, cap - out.numel()), value=-1)
        return out[:cap]
    return widen_score_sorted_indices(peaks, lim, width=widen_w, cap=cap)[0]


@torch.no_grad()
def _overlay_unmerged_stage1_for_eval(
    model: DSV41Model,
    stage1_dir: Path,
    *,
    use_ema: bool,
) -> dict[str, Any]:
    """Overlay unmerged Stage-1A (`stage1_heads`) or Stage-1B (`mtp_full_non_expert`) weights onto `model`."""
    full_cand = stage1_dir / ("ema_full_non_expert.safetensors" if use_ema else "mtp_full_non_expert.safetensors")
    if use_ema and not full_cand.is_file():
        full_cand = stage1_dir / "mtp_full_non_expert.safetensors"
    heads_cand = stage1_dir / ("ema_stage1_heads.safetensors" if use_ema else "stage1_heads.safetensors")
    if use_ema and not heads_cand.is_file():
        heads_cand = stage1_dir / "stage1_heads.safetensors"

    dev = model.mesh.device
    loaded_dense = 0
    loaded_other = 0
    heads_src: dict[str, torch.Tensor] = {}

    if full_cand.is_file():
        full_sd = {_normalize_hf_key(k): v for k, v in load_file(str(full_cand), device="cpu").items()}
        heads_src.update(full_sd)
        params_map = dict(model.named_parameters())
        for mod_name, mod in model.named_modules():
            if not mod_name.startswith("mtp."):
                continue
            w_key = f"{mod_name}.weight"
            if isinstance(mod, FrozenQuantLinear) and w_key in full_sd:
                w_f32 = full_sd[w_key].float()
                if mod.quant_type == "fp8":
                    q_w, q_s = quantize_mxfp8_1x32(w_f32)
                    mod.weight.data.copy_(q_w.to(device=dev))
                    if tuple(q_s.shape) != tuple(mod.scale.shape):
                        mod.scale = torch.nn.Parameter(
                            q_s.to(device=dev, dtype=mod.scale.dtype).contiguous(), requires_grad=False
                        )
                    else:
                        mod.scale.data.copy_(q_s.to(device=dev, dtype=mod.scale.dtype))
                    mod.scale_granularity = "1x32"
                else:
                    mod.weight.data.copy_(w_f32.to(device=dev, dtype=mod.weight.dtype))
                loaded_dense += 1

        for k, v in full_sd.items():
            if not k.startswith("mtp.") or ".global_kv_tap." in k or ".experts." in k:
                continue
            if k in params_map:
                p = params_map[k]
                if tuple(p.shape) == tuple(v.shape) and p.dtype != torch.float8_e4m3fn:
                    p.data.copy_(v.to(device=dev, dtype=p.dtype))
                    loaded_other += 1

    if heads_cand.is_file():
        h_sd = {_normalize_hf_key(k): v for k, v in load_file(str(heads_cand), device="cpu").items()}
        for k, v in h_sd.items():
            heads_src.setdefault(k, v)

    tap_mod, tap_stage_idx, _ = model.get_global_kv_tap()
    if tap_mod is not None:
        tap_prefix = f"mtp.{tap_stage_idx}.global_kv_tap"
        if f"{tap_prefix}.o_up.weight" in heads_src:
            tap_mod.load_state_dict_from_flat(heads_src, prefix=tap_prefix)
        else:
            alt = [k for k in heads_src if ".global_kv_tap.o_up.weight" in k]
            if not alt:
                raise KeyError(f"No .global_kv_tap.o_up.weight found in {stage1_dir}")
            tap_mod.load_state_dict_from_flat(heads_src, prefix=alt[0][: -len(".o_up.weight")])

    return {
        "used_ema": bool(use_ema),
        "full_file": full_cand.name if full_cand.is_file() else None,
        "heads_file": heads_cand.name if heads_cand.is_file() else None,
        "loaded_dense": loaded_dense,
        "loaded_other": loaded_other,
    }


def _load_embed_and_head_from_hf(model: DSV41Model, model_dir: Path) -> None:
    dev = model.mesh.device
    needed = {"embed.weight", "head.weight", "norm.weight"}
    loaded: set[str] = set()
    idx_p = model_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[Path, list[tuple[str, str]]] = {}
        for raw_k, fname in wm.items():
            nk = _normalize_hf_key(raw_k)
            if nk in needed:
                by_shard.setdefault(model_dir / fname, []).append((nk, raw_k))
        with torch.no_grad():
            for spath, pairs in by_shard.items():
                with safe_open(str(spath), framework="pt", device="cpu") as f:
                    for canon_k, raw_k in pairs:
                        t = f.get_tensor(raw_k)
                        if canon_k == "embed.weight":
                            model.embed.weight.data.copy_(t.to(device=dev, dtype=model.embed.weight.dtype))
                        elif canon_k == "head.weight":
                            model.head.weight.data.copy_(t.to(device=dev, dtype=model.head.weight.dtype))
                        elif canon_k == "norm.weight":
                            model.norm.weight.data.copy_(t.to(device=dev, dtype=model.norm.weight.dtype))
                        loaded.add(canon_k)
    else:
        with torch.no_grad():
            for spath in sorted(model_dir.glob("*.safetensors")):
                with safe_open(str(spath), framework="pt", device="cpu") as f:
                    for raw_k in f.keys():
                        nk = _normalize_hf_key(raw_k)
                        if nk not in needed:
                            continue
                        t = f.get_tensor(raw_k)
                        if nk == "embed.weight":
                            model.embed.weight.data.copy_(t.to(device=dev, dtype=model.embed.weight.dtype))
                        elif nk == "head.weight":
                            model.head.weight.data.copy_(t.to(device=dev, dtype=model.head.weight.dtype))
                        elif nk == "norm.weight":
                            model.norm.weight.data.copy_(t.to(device=dev, dtype=model.norm.weight.dtype))
                        loaded.add(nk)
    missing = needed - loaded
    if missing:
        raise KeyError(f"Failed to load required base tensors {sorted(missing)} from {model_dir}")


@torch.no_grad()
def evaluate_scry_probe(
    *,
    teacher_capture_path: str | Path | None = None,
    records_override: list[dict[str, Any]] | None = None,
    model_dir: str | Path | None = None,
    base_mtp_merged: str | Path | None = None,
    stage1_dir: str | Path | None = None,
    mtp_merged: str | Path | None = None,
    no_tap: bool = False,
    use_ema: str = "auto",
    tap_placement: str | None = None,
    index_policy: str | None = None,
    nvfp4_global_kv: bool = True,
    chunk_size: int = 16,
    device_str: str | None = None,
    model_override: DSV41Model | None = None,
) -> dict[str, Any]:
    """Evaluate exact full-vocab `T=1.0` `AL_d8`, `sp17`, and `sink` on `teacher_capture.pt`."""
    t0 = time.perf_counter()
    if records_override is not None:
        records = records_override
    else:
        if not teacher_capture_path:
            raise ValueError("Must provide teacher_capture_path or records_override")
        cap = torch.load(str(teacher_capture_path), map_location="cpu", weights_only=False)
        records = cap["records"] if isinstance(cap, dict) else list(cap)

    resolved_placement = tap_placement
    resolved_policy = index_policy or "L36_widen8"
    load_info: dict[str, Any] = {}

    if model_override is not None:
        model = model_override
        dev = model.mesh.device
        _, _, cur_pl = model.get_global_kv_tap()
        if resolved_placement is None:
            resolved_placement = cur_pl
    else:
        if not model_dir:
            raise ValueError("Must provide --model-dir when model_override is None")
        dev = torch.device(device_str or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        mesh = ProcessMesh(
            global_rank=0,
            world_size=1,
            local_rank=0,
            tp_rank=0,
            tp_size=1,
            dp_rank=0,
            dp_size=1,
            device=dev,
            tp_group=None,
            dp_group=None,
        )
        max_len = max(
            32768,
            max((int(r["input_ids"].numel()) + 64 for r in records), default=32768),
        )
        mcfg = DSV41Config.from_checkpoint_dir(model_dir, max_seq_len=max_len)

        has_tap = not bool(no_tap)
        tap_h: int | None = 16
        tap_r: int | None = 256
        use_head_gate = False
        use_tanh_gate = False
        eff_use_ema = False

        if no_tap:
            resolved_placement = resolved_placement or "post_mtp2"
        elif stage1_dir is not None:
            sdir = Path(stage1_dir)
            meta_s1 = inspect_stage1_dir_v4_metadata(sdir)
            has_tap = bool(meta_s1["has_tap"])
            tap_h = meta_s1["heads"]
            tap_r = meta_s1["rank"]
            resolved_placement = resolved_placement or str(meta_s1["placement"])
            resolved_policy = index_policy or str(meta_s1["index_policy"] or "L36_widen8")
            st_p = sdir / "train_state.json"
            if use_ema == "auto":
                if st_p.is_file():
                    try:
                        eff_use_ema = bool(json.loads(st_p.read_text(encoding="utf-8")).get("best_dual_is_ema", False))
                    except Exception:
                        eff_use_ema = False
            else:
                eff_use_ema = use_ema.lower() in ("1", "true", "yes")
            # Detect head_gate / tap_gate_alpha presence directly in checkpoint safetensors.
            h_file = sdir / ("ema_stage1_heads.safetensors" if eff_use_ema else "stage1_heads.safetensors")
            if eff_use_ema and not h_file.is_file():
                h_file = sdir / "stage1_heads.safetensors"
            if h_file.is_file():
                with safe_open(str(h_file), framework="pt", device="cpu") as f:
                    h_keys = list(f.keys())
                use_head_gate = any(k.endswith(".head_gate") for k in h_keys)
                use_tanh_gate = any(k.endswith(".tap_gate_alpha") for k in h_keys)
        elif mtp_merged is not None:
            meta_m = inspect_mtp_merged_v4_metadata(mtp_merged)
            has_tap = bool(meta_m["has_tap"])
            tap_h = meta_m["heads"]
            tap_r = meta_m["rank"]
            resolved_placement = resolved_placement or str(meta_m["placement"])
            resolved_policy = index_policy or str(meta_m["index_policy"])
        else:
            raise ValueError("Must specify one of --stage1-dir, --mtp-merged, or --no-tap")

        model = DSV41Model(
            mcfg,
            mesh,
            build_backbone=False,
            build_mtp=True,
            enable_global_kv_tap=has_tap,
            global_kv_tap_placement=resolved_placement or "post_mtp2",  # type: ignore[arg-type]
            global_kv_tap_heads=tap_h,
            global_kv_tap_rank=tap_r,
            global_kv_tap_use_head_gate=use_head_gate,
            global_kv_tap_use_tanh_gate=use_tanh_gate,
            use_native_kernels=False,
        )
        _load_embed_and_head_from_hf(model, Path(model_dir))
        if stage1_dir is not None or no_tap:
            if not base_mtp_merged:
                raise ValueError("--base-mtp-merged is required when evaluating --stage1-dir or --no-tap")
            load_info["base_mtp"] = load_mtp_merged_into_model(
                model, base_mtp_merged, skip_global_kv_tap=True
            )
            if stage1_dir is not None and not no_tap:
                load_info["stage1_overlay"] = _overlay_unmerged_stage1_for_eval(
                    model, Path(stage1_dir), use_ema=eff_use_ema
                )
        elif mtp_merged is not None:
            load_info["mtp_merged"] = load_mtp_merged_into_model(
                model, mtp_merged, skip_global_kv_tap=False
            )

    model.eval()
    cfg = model.cfg
    tap_mod, _, active_pl = model.get_global_kv_tap()
    use_tap = (not bool(no_tap)) and (tap_mod is not None)
    noise_id = int(cfg.dspark_noise_token_id)
    win = int(cfg.window_size)
    cap_k = min(512, int(cfg.index_topk))
    idx_layer = int(cfg.index_source_layers[-1]) if cfg.index_source_layers else 36

    alpha_chunks: list[np.ndarray] = []
    kl_chunks: list[np.ndarray] = []
    sink_chunks: list[np.ndarray] = []
    sp17_chunks: list[np.ndarray] = []
    seq_ids_all: list[str] = []
    subsets_all: list[str] = []

    for rec in records:
        ids = rec["input_ids"].long()
        ids_np = ids.numpy()
        plen = int(rec.get("prompt_len", len(ids_np)))
        anchors = [int(a) for a in rec["anchors"].tolist()]
        taps_slice = rec["target_taps_slice"]
        taps_start = int(rec["taps_slice_start"])
        teacher_h_rec = rec["teacher_hidden"]
        seq_id = str(rec.get("seq_id", "unknown"))
        subset = str(rec.get("subset", "unknown"))

        l20_kv = rec["layer20_kv"].to(dev)
        if nvfp4_global_kv:
            l20_kv = fake_quantize_global_kv_nvfp4(l20_kv)
        dsa_dict = rec["dsa_indices"]
        dsa_layer = dsa_dict[idx_layer] if idx_layer in dsa_dict else next(iter(dsa_dict.values()))

        n_anc = len(anchors)
        for a0 in range(0, n_anc, max(1, int(chunk_size))):
            a1 = min(n_anc, a0 + max(1, int(chunk_size)))
            sub_anc = anchors[a0:a1]
            m = len(sub_anc)

            main_wins = []
            main_poss = []
            blk_ids = torch.full((m, 8), noise_id, dtype=torch.long)
            blk_pos = torch.empty((m, 8), dtype=torch.long)
            prev_t = torch.empty((m, 8), dtype=torch.long)
            sel_rows = []
            src_poss = []

            for j, a in enumerate(sub_anc):
                rel0 = a - win - taps_start
                rel1 = a - taps_start
                main_wins.append(taps_slice[rel0:rel1])
                main_poss.append(torch.arange(a - win, a, dtype=torch.long))
                blk_ids[j, 0] = ids[a]
                blk_pos[j] = torch.arange(a, a + 8, dtype=torch.long)
                prev_t[j] = ids[a : a + 8]
                dsa_j = dsa_layer[a0 + j, 0] if dsa_layer.ndim == 3 else dsa_layer[a0 + j]
                sel_rows.append(
                    _resolve_policy_slots(dsa_j, a, index_policy=resolved_policy, cap=cap_k)
                )
                src_poss.append(
                    find_distant_source_pos(ids_np, plen, a) if subset == "B_long_ctx_copy" else -1
                )

            mw_g = torch.stack(main_wins, dim=0).to(dev)
            mp_g = torch.stack(main_poss, dim=0).to(dev)
            mv_g = torch.ones((m, win), dtype=torch.bool, device=dev)
            be_g = model.embed(blk_ids.to(dev))
            bp_g = blk_pos.to(dev)
            bv_g = torch.ones((m, 8), dtype=torch.bool, device=dev)

            gkv = gval = spos_g = None
            if use_tap:
                spos_g = torch.stack(sel_rows, dim=0).to(dev)  # [m, K]
                anc_t = torch.tensor(sub_anc, dtype=torch.int64, device=dev).unsqueeze(1)
                gval = (spos_g >= 0) & (spos_g < anc_t) & (spos_g < l20_kv.size(0))
                safe_s = spos_g.long().clamp(0, max(0, l20_kv.size(0) - 1))
                gkv = l20_kv.index_select(0, safe_s.reshape(-1)).view(m, cap_k, -1)

            fwd_out = model.forward_dspark_mtp(
                mw_g,
                mp_g,
                mv_g,
                be_g,
                bp_g,
                bv_g,
                global_kv=gkv,
                global_kv_valid=gval,
                use_checkpointing=False,
                return_tap_logprobs=use_tap,
            )
            if use_tap:
                _, normed_h, extras = fwd_out
                tap_lp = extras.get("tap_log_probs")
            else:
                _, normed_h = fwd_out
                tap_lp = None

            base_logits = model.head(normed_h).float()
            base_logits[:, :, noise_id] = float("-inf")
            mk_logits, _ = model.mtp[-1].markov_head(prev_t.to(dev))
            q_logits = base_logits + mk_logits.float()
            q_logits[:, :, noise_id] = float("-inf")

            th = teacher_h_rec[a0:a1].to(dev)
            t_logits = model.head(th).float()

            log_p = F.log_softmax(t_logits, dim=-1)
            log_q = F.log_softmax(q_logits, dim=-1)
            p = log_p.exp()
            q = log_q.exp()
            alpha = torch.minimum(p, q).sum(dim=-1).clamp(0.0, 1.0)
            fkl = (
                torch.where(p > 0.0, p * (log_p - log_q.clamp_min(-1e6)), torch.zeros_like(p))
                .sum(dim=-1)
                .clamp_min(0.0)
            )

            alpha_chunks.append(alpha.cpu().numpy().astype(np.float64))
            kl_chunks.append(fkl.cpu().numpy().astype(np.float64))

            sink_arr = np.full((m,), np.nan, dtype=np.float64)
            sp17_arr = np.full((m,), np.nan, dtype=np.float64)
            if tap_lp is not None and spos_g is not None:
                probs_ext = tap_lp.float().exp()
                n_kv = probs_ext.shape[-1] - 1
                sink_arr = probs_ext[..., n_kv].mean(dim=(1, 2)).cpu().numpy().astype(np.float64)
                probs_kv = probs_ext[..., :n_kv]
                for j, src in enumerate(src_poss):
                    if src >= 0:
                        sp_j = spos_g[j]
                        m17 = (sp_j >= (src - 4)) & (sp_j <= (src + 12))
                        sp17_arr[j] = float(probs_kv[j, :, :, m17].sum(dim=-1).mean().item())
            sink_chunks.append(sink_arr)
            sp17_chunks.append(sp17_arr)
            seq_ids_all.extend([seq_id] * m)
            subsets_all.extend([subset] * m)

    alpha_all = np.concatenate(alpha_chunks, axis=0)
    kl_all = np.concatenate(kl_chunks, axis=0)
    sink_all = np.concatenate(sink_chunks, axis=0)
    sp17_all = np.concatenate(sp17_chunks, axis=0)
    seq_ids_np = np.asarray(seq_ids_all)
    subsets_np = np.asarray(subsets_all)

    surv = np.cumprod(alpha_all, axis=1)
    al_d8 = 1.0 + surv.sum(axis=1)
    al_d7 = 1.0 + surv[:, :7].sum(axis=1)

    def _agg(mask: np.ndarray) -> dict[str, Any]:
        if not bool(mask.any()):
            return {"n": 0}
        out: dict[str, Any] = {
            "n": int(mask.sum()),
            "AL_d8": round(float(al_d8[mask].mean()), 4),
            "AL_d7": round(float(al_d7[mask].mean()), 4),
            "KL_d1_8": round(float(kl_all[mask].mean()), 4),
        }
        sk = sink_all[mask]
        if np.isfinite(sk).any():
            out["sink_pct"] = round(float(100.0 * np.nanmean(sk)), 2)
        s17 = sp17_all[mask]
        if np.isfinite(s17).any():
            out["sp17_pct"] = round(float(100.0 * np.nanmean(s17)), 2)
        return out

    b1_mask = seq_ids_np == "b1_code_dsv41_core_16k"
    b4_mask = seq_ids_np == "b4_legal_copy_20k"
    a4_a6_mask = (seq_ids_np == "a4_code_heldout") | (seq_ids_np == "a6_klc_brief_12k")
    b_all_mask = subsets_np == "B_long_ctx_copy"
    a_all_mask = subsets_np == "A_general"

    per_seq = {sid: _agg(seq_ids_np == sid) for sid in sorted(set(seq_ids_all))}
    return {
        "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "use_tap": bool(use_tap),
        "placement": active_pl if use_tap else "no_tap",
        "index_policy": resolved_policy,
        "nvfp4_global_kv": bool(nvfp4_global_kv),
        "load_info": load_info,
        "b1": _agg(b1_mask),
        "b4": _agg(b4_mask),
        "b_all": _agg(b_all_mask),
        "a4_a6": _agg(a4_a6_mask),
        "a_all": _agg(a_all_mask),
        "overall": _agg(np.ones(len(seq_ids_all), dtype=bool)),
        "per_seq": per_seq,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--teacher-capture", required=True, help="Path to teacher_capture.pt")
    ap.add_argument("--base-mtp-merged", default=None, help="Path to v3.1 mtp_merged dir/file")
    ap.add_argument("--stage1-dir", default=None, help="Unmerged Stage-1A or Stage-1B checkpoint dir")
    ap.add_argument("--mtp-merged", default=None, help="Merged mtp_merged dir/file")
    ap.add_argument("--no-tap", action="store_true", help="Evaluate exact no_tap control")
    ap.add_argument("--use-ema", default="auto", choices=["auto", "true", "false"])
    ap.add_argument("--tap-placement", choices=list(GLOBAL_KV_TAP_PLACEMENTS), default=None)
    ap.add_argument("--index-policy", choices=list(GLOBAL_KV_TAP_INDEX_POLICIES), default="L36_widen8")
    ap.add_argument("--no-nvfp4-global-kv", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-json", required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv)
    report = evaluate_scry_probe(
        teacher_capture_path=ns.teacher_capture,
        model_dir=ns.model_dir,
        base_mtp_merged=ns.base_mtp_merged,
        stage1_dir=ns.stage1_dir,
        mtp_merged=ns.mtp_merged,
        no_tap=ns.no_tap,
        use_ema=ns.use_ema,
        tap_placement=ns.tap_placement,
        index_policy=ns.index_policy,
        nvfp4_global_kv=not ns.no_nvfp4_global_kv,
        chunk_size=ns.chunk_size,
        device_str=ns.device,
    )
    out_p = Path(ns.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(out_p)
    print(
        f"[scry_probe] pl={report['placement']} pol={report['index_policy']} "
        f"b1={report['b1'].get('AL_d8')} (sp17={report['b1'].get('sp17_pct')}%, sink={report['b1'].get('sink_pct')}%) "
        f"b4={report['b4'].get('AL_d8')} (sp17={report['b4'].get('sp17_pct')}%, sink={report['b4'].get('sink_pct')}%) "
        f"a4+a6={report['a4_a6'].get('AL_d8')} elapsed={report['elapsed_s']}s -> {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
