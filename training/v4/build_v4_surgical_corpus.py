#!/usr/bin/env python3
"""Read-only surgical corpus builder for LocalSpark v4 (`GlobalKVTap` + `L36_widen8`).

Filters `cleaned_base_corpus` and `delta_corpus_v3` without modifying any input files:
- Drops 100% of `< 8K` `T=0` off-policy records.
- Scores all `>= 8K` candidate records by exact `> 128`-back 4-gram copy density in the completion.
- Enforces strict zero-overlap decontamination against `eval_210.jsonl`, optional `eval_60_stratified.jsonl`,
  and `scry_index_probe_20261219/eval_sequences.json` by BOTH `source_id` / `legacy_source_id` AND
  prompt token-sequence SHA-256 fingerprints.
- Emits strictly disjoint `train/train_v4.jsonl` (10,192 seqs), `val/val_v4.jsonl` (384 seqs),
  `eval_long_copy_16.jsonl` (16 held-out high-copy `16K-48K` seqs), and `corpus_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_BASE_DIR = "./data/cleaned_base_corpus"
DEFAULT_DELTA_DIR = "./data/delta_corpus_v3"
DEFAULT_EVAL_210 = "./data/eval_210.jsonl"
DEFAULT_EVAL_60 = "./data/eval_60_stratified.jsonl"
DEFAULT_SCRY_EVAL = (
    "./data/scry_eval_sequences.json"
)

DSPARK_NOISE_TOKEN_ID = 128799

# Exact LocalSpark v4 bucket targets:
#   bucket_name -> (train_n, val_n, train_win_budget, val_win_budget, copy_thresh, tier_id)
V4_BUCKET_SPEC: dict[str, tuple[int, int, int, int, float, int]] = {
    "base_lt4k_t1": (8192, 208, 10, 10, 0.0, 0),
    "base_4k_8k_t1": (768, 48, 20, 20, 0.0, 0),
    "delta_8k_16k": (480, 32, 48, 32, 0.05, 2),
    "delta_16k_32k": (512, 64, 64, 32, 0.10, 2),
    "delta_32k_48k": (192, 24, 64, 32, 0.05, 2),
    "delta_48k_64k": (48, 8, 64, 32, 0.10, 2),
}


def compute_distant_4gram_copy_density(
    prompt_ids: list[int],
    completion_ids: list[int],
    *,
    min_back_dist: int = 128,
) -> tuple[float, int, int]:
    """Exact vectorized `> min_back_dist`-back 4-gram copy density over completion anchors.

    An anchor `a` in `[plen, plen + clen - 5]` is a distant copy hit iff the 4-gram
    `ids[a + 1 : a + 5]` occurs earlier in `ids[0 : a - min_back_dist + 1]` (exact token match,
    zero hash collision error). Returns `(copy_density, n_hits, n_anchors)`.
    """
    plen = len(prompt_ids)
    clen = len(completion_ids)
    if clen < 5 or plen + clen <= min_back_dist + 4:
        return 0.0, 0, max(0, clen - 4)

    arr = np.asarray(prompt_ids + completion_ids, dtype=np.int64)
    n_tok = arr.shape[0]
    n_grams = n_tok - 3
    if n_grams <= 0:
        return 0.0, 0, 0

    # 64-bit SplitMix-style rolling hash for fast candidate grouping, followed by exact 4-token check.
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

    # Anchors `a` in `[plen, n_tok - 5]` inspect 4-gram starting at `a + 1`.
    c_anchors = np.arange(plen, n_tok - 4, dtype=np.int64)
    n_anc = int(c_anchors.shape[0])
    if n_anc == 0:
        return 0.0, 0, 0

    q_starts = c_anchors + 1
    pos_in_u = np.searchsorted(uniq_h, h[q_starts])
    f_j = first_idx[pos_in_u]
    # Require entire 4-gram `[f_j .. f_j + 3]` to lie in `[0 .. a - min_back_dist]`.
    cand_mask = f_j <= (c_anchors - int(min_back_dist) - 3)
    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0:
        return 0.0, 0, n_anc

    fj_c = f_j[cand_idx]
    qs_c = q_starts[cand_idx]
    exact = (
        (arr[fj_c] == arr[qs_c])
        & (arr[fj_c + 1] == arr[qs_c + 1])
        & (arr[fj_c + 2] == arr[qs_c + 2])
        & (arr[fj_c + 3] == arr[qs_c + 3])
    )
    n_hits = int(exact.sum())
    return float(n_hits) / float(n_anc), n_hits, n_anc


def _hash_token_slice(ids: list[int]) -> str:
    arr = np.asarray(ids, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _prompt_fingerprints(prompt_ids: list[int]) -> tuple[str, str]:
    """Return `(full_prompt_sha256, core_window_sha256)` for robust decontamination."""
    full_h = _hash_token_slice(prompt_ids)
    # Use a 64-token slice past boilerplate system header when available (offset 32..96 or tail 64).
    if len(prompt_ids) >= 128:
        core_h = _hash_token_slice(prompt_ids[-64:])
    else:
        core_h = full_h
    return full_h, core_h


def load_exclusion_sets(
    eval_210_path: str | Path | None,
    scry_eval_path: str | Path | None,
    eval_60_path: str | Path | None = None,
) -> tuple[set[str], set[str], set[str], dict[str, int]]:
    """Load exact `source_id` and token-hash exclusion sets from held-out eval suites."""
    excl_sids: set[str] = set()
    excl_full_hashes: set[str] = set()
    excl_core_hashes: set[str] = set()
    counts: dict[str, int] = {"eval_210_rows": 0, "eval_60_rows": 0, "scry_rows": 0}

    def _add_jsonl(path: Path, key_name: str) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Explicitly provided eval exclusion file does not exist: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                counts[key_name] += 1
                for k in ("source_id", "legacy_source_id", "seq_id"):
                    v = row.get(k)
                    if v:
                        excl_sids.add(str(v))
                pids = row.get("prompt_ids")
                if isinstance(pids, list) and len(pids) > 0:
                    fh_p, ch_p = _prompt_fingerprints([int(t) for t in pids])
                    excl_full_hashes.add(fh_p)
                    if len(pids) >= 64:
                        excl_core_hashes.add(ch_p)

    if eval_210_path:
        _add_jsonl(Path(eval_210_path), "eval_210_rows")
    if eval_60_path:
        _add_jsonl(Path(eval_60_path), "eval_60_rows")

    if scry_eval_path:
        scry_p = Path(scry_eval_path)
        if not scry_p.is_file():
            raise FileNotFoundError(f"Explicitly provided scry_eval exclusion file does not exist: {scry_p}")
        scry_obj = json.loads(scry_p.read_text(encoding="utf-8"))
        seqs = scry_obj.get("sequences", []) if isinstance(scry_obj, dict) else scry_obj
        for s in seqs:
            counts["scry_rows"] += 1
            for k in ("source_id", "seq_id"):
                v = s.get(k)
                if v:
                    excl_sids.add(str(v))
            ids = s.get("input_ids") or s.get("prompt_ids") or []
            plen = int(s.get("prompt_len") or len(ids))
            pids = [int(t) for t in ids[:plen]]
            if pids:
                fh_p, ch_p = _prompt_fingerprints(pids)
                excl_full_hashes.add(fh_p)
                if len(pids) >= 64:
                    excl_core_hashes.add(ch_p)

    return excl_sids, excl_full_hashes, excl_core_hashes, counts


def _canonical_source_key(row: dict[str, Any], fallback: str) -> str:
    sid = row.get("source_id")
    if sid:
        return str(sid)
    leg = row.get("legacy_source_id")
    if leg:
        return str(leg)
    return fallback


def _is_excluded(
    row: dict[str, Any],
    prompt_ids: list[int],
    excl_sids: set[str],
    excl_full_hashes: set[str],
    excl_core_hashes: set[str],
) -> bool:
    for k in ("source_id", "legacy_source_id"):
        v = row.get(k)
        if v and str(v) in excl_sids:
            return True
    fh_p, ch_p = _prompt_fingerprints(prompt_ids)
    if fh_p in excl_full_hashes:
        return True
    if len(prompt_ids) >= 64 and ch_p in excl_core_hashes:
        return True
    return False


def _truncate_for_cap(
    prompt_ids: list[int],
    completion_ids: list[int],
    max_seq_len: int,
    *,
    min_comp_tokens: int = 64,
) -> tuple[list[int], list[int], bool]:
    """Cap total length to `<= max_seq_len` while preserving intact prompt/completion boundary whenever possible."""
    plen = len(prompt_ids)
    clen = len(completion_ids)
    if plen + clen <= max_seq_len:
        return prompt_ids, completion_ids, True
    if plen <= max_seq_len - min_comp_tokens:
        return prompt_ids, completion_ids[: max_seq_len - plen], True
    return prompt_ids, completion_ids, False


def _prepare_output_record(
    rec: dict[str, Any],
    *,
    bucket_name: str,
    window_budget: int,
    tier_id: int,
    copy_density: float,
    copy_hits: int,
    max_seq_len: int,
) -> dict[str, Any]:
    p_ids = rec["prompt_ids"]
    c_ids = rec["completion_ids"]
    if len(p_ids) + len(c_ids) > max_seq_len:
        c_ids = c_ids[: max(16, max_seq_len - len(p_ids))]
    out = dict(rec)
    out["prompt_ids"] = p_ids
    out["completion_ids"] = c_ids
    out["prompt_len"] = len(p_ids)
    out["prompt_tokens"] = len(p_ids)
    out["completion_tokens"] = len(c_ids)
    out["total_tokens"] = len(p_ids) + len(c_ids)
    out["v4_bucket"] = bucket_name
    out["window_budget"] = int(window_budget)
    out["tier"] = int(tier_id)
    out["copy_density_4gram"] = round(float(copy_density), 6)
    out["copy_hits_4gram"] = int(copy_hits)
    # Normalize temperature field cleanly
    temp = float(rec.get("record_temperature", rec.get("temperature", 0.0)))
    out["temperature"] = temp
    out["record_temperature"] = temp
    return out


def _select_disjoint_from_pool(
    candidates: list[dict[str, Any]],
    *,
    n_needed: int,
    copy_thresh: float,
    used_sids: set[str],
    used_prompt_hashes: set[str],
    rng: np.random.Generator,
    prioritize_copy: bool = True,
) -> list[dict[str, Any]]:
    """Select `n_needed` unique-source candidates prioritizing `copy_density >= copy_thresh`."""
    avail: list[dict[str, Any]] = []
    for c in candidates:
        if c["sid"] in used_sids or c["prompt_hash"] in used_prompt_hashes:
            continue
        avail.append(c)

    if prioritize_copy and copy_thresh > 0.0:
        high = [c for c in avail if c["copy_density"] >= copy_thresh]
        low = [c for c in avail if c["copy_density"] < copy_thresh]
        high_ord = rng.permutation(len(high)).tolist()
        high_shuf = [high[i] for i in high_ord]
        # Backfill from highest remaining copy density if fewer than n_needed exceed threshold.
        low.sort(key=lambda x: (-x["copy_density"], x["sid"]))
        ordered = high_shuf + low
    else:
        ord_idx = rng.permutation(len(avail)).tolist()
        ordered = [avail[i] for i in ord_idx]

    chosen: list[dict[str, Any]] = []
    for c in ordered:
        if len(chosen) >= n_needed:
            break
        if c["sid"] in used_sids or c["prompt_hash"] in used_prompt_hashes:
            continue
        used_sids.add(c["sid"])
        used_prompt_hashes.add(c["prompt_hash"])
        chosen.append(c)
    return chosen


def build_v4_surgical_corpus(
    *,
    base_dir: str | Path,
    delta_dir: str | Path,
    out_dir: str | Path,
    eval_210_path: str | Path | None = DEFAULT_EVAL_210,
    eval_60_path: str | Path | None = DEFAULT_EVAL_60,
    scry_eval_path: str | Path | None = DEFAULT_SCRY_EVAL,
    max_seq_len: int = 49152,
    min_comp_tokens: int = 32,
    eval_long_copy_n: int = 16,
    seed: int = 20261219,
    bucket_spec: dict[str, tuple[int, int, int, int, float, int]] | None = None,
) -> dict[str, Any]:
    """Build strictly disjoint v4 train, val, and eval_long_copy_16 JSONLs from base + delta shards."""
    t0 = time.perf_counter()
    spec = bucket_spec or V4_BUCKET_SPEC
    rng = np.random.default_rng(int(seed))

    excl_sids, excl_full_hashes, excl_core_hashes, excl_counts = load_exclusion_sets(
        eval_210_path, scry_eval_path, eval_60_path
    )

    stats: dict[str, Any] = {
        "dropped_short_t0_base": 0,
        "dropped_short_t0_delta": 0,
        "dropped_excluded_eval": 0,
        "dropped_noise_or_short_comp": 0,
        "dropped_over_cap_prompt": 0,
        "scanned_base": 0,
        "scanned_delta": 0,
        "exclusion_sources": excl_counts,
    }

    # Store compact descriptors in memory: (file_path, byte_offset, meta) so RAM stays minimal!
    pools: dict[str, list[dict[str, Any]]] = {k: [] for k in spec}

    def _scan_dir(src_dir: Path, *, is_delta: bool) -> None:
        files = sorted(src_dir.glob("*.jsonl")) if src_dir.is_dir() else ([src_dir] if src_dir.is_file() else [])
        for fp in files:
            with fp.open("rb") as fh:
                row_idx = 0
                while True:
                    offset = fh.tell()
                    raw_line = fh.readline()
                    if not raw_line:
                        break
                    row_idx += 1
                    if not raw_line.strip():
                        continue
                    if is_delta:
                        stats["scanned_delta"] += 1
                    else:
                        stats["scanned_base"] += 1
                    row = json.loads(raw_line)
                    p_ids = row.get("prompt_ids") or []
                    c_ids = row.get("completion_ids") or []
                    plen = len(p_ids)
                    clen = len(c_ids)
                    tot = plen + clen
                    temp = float(row.get("record_temperature", row.get("temperature", 0.0)))
                    is_t1 = abs(temp - 1.0) < 1e-3

                    # Drop 100% of < 8K T=0 off-policy records!
                    if tot < 8192 and not is_t1:
                        if is_delta:
                            stats["dropped_short_t0_delta"] += 1
                        else:
                            stats["dropped_short_t0_base"] += 1
                        continue

                    if plen == 0 or clen < min_comp_tokens or DSPARK_NOISE_TOKEN_ID in c_ids:
                        stats["dropped_noise_or_short_comp"] += 1
                        continue

                    # Determine bucket
                    if not is_delta:
                        if tot < 4096 and is_t1:
                            bname = "base_lt4k_t1"
                        elif 4096 <= tot < 8192 and is_t1:
                            bname = "base_4k_8k_t1"
                        else:
                            continue
                    else:
                        if 8192 <= tot < 16384:
                            bname = "delta_8k_16k"
                        elif 16384 <= tot < 32768:
                            bname = "delta_16k_32k"
                        elif 32768 <= tot < 49152:
                            bname = "delta_32k_48k"
                        elif tot >= 49152:
                            bname = "delta_48k_64k"
                        else:
                            continue

                    if bname not in pools:
                        continue

                    # Cap 48K-64K at max_seq_len while preserving intact prompt/completion boundary.
                    eff_p, eff_c, ok_cap = _truncate_for_cap(
                        p_ids, c_ids, max_seq_len=max_seq_len, min_comp_tokens=max(min_comp_tokens, 64)
                    )
                    if not ok_cap:
                        stats["dropped_over_cap_prompt"] += 1
                        continue

                    if _is_excluded(row, eff_p, excl_sids, excl_full_hashes, excl_core_hashes):
                        stats["dropped_excluded_eval"] += 1
                        continue

                    sid = _canonical_source_key(row, f"{fp.name}:{row_idx}")
                    p_hash, _ = _prompt_fingerprints(eff_p)
                    if tot >= 8192:
                        cdens, chits, _ = compute_distant_4gram_copy_density(eff_p, eff_c, min_back_dist=128)
                    else:
                        cdens, chits = 0.0, 0

                    pools[bname].append(
                        {
                            "file": str(fp),
                            "offset": offset,
                            "sid": sid,
                            "prompt_hash": p_hash,
                            "total_tokens": len(eff_p) + len(eff_c),
                            "prompt_len": len(eff_p),
                            "comp_len": len(eff_c),
                            "copy_density": cdens,
                            "copy_hits": chits,
                            "bucket": bname,
                        }
                    )

    _scan_dir(Path(base_dir), is_delta=False)
    _scan_dir(Path(delta_dir), is_delta=True)

    used_sids: set[str] = set()
    used_prompt_hashes: set[str] = set()

    # 1. Carve out dedicated disjoint `eval_long_copy_16` from high-copy 16K-48K sequences FIRST!
    eval16_n_16_32 = min(eval_long_copy_n, (eval_long_copy_n * 10 + 15) // 16)
    eval16_n_32_48 = max(0, eval_long_copy_n - eval16_n_16_32)
    eval16_sel: list[dict[str, Any]] = []
    if "delta_16k_32k" in pools and eval16_n_16_32 > 0:
        eval16_sel.extend(
            _select_disjoint_from_pool(
                pools["delta_16k_32k"],
                n_needed=eval16_n_16_32,
                copy_thresh=0.10,
                used_sids=used_sids,
                used_prompt_hashes=used_prompt_hashes,
                rng=rng,
                prioritize_copy=True,
            )
        )
    if "delta_32k_48k" in pools and eval16_n_32_48 > 0:
        eval16_sel.extend(
            _select_disjoint_from_pool(
                pools["delta_32k_48k"],
                n_needed=eval16_n_32_48,
                copy_thresh=0.10,
                used_sids=used_sids,
                used_prompt_hashes=used_prompt_hashes,
                rng=rng,
                prioritize_copy=True,
            )
        )
    if len(eval16_sel) < eval_long_copy_n and "delta_16k_32k" in pools:
        eval16_sel.extend(
            _select_disjoint_from_pool(
                pools["delta_16k_32k"],
                n_needed=eval_long_copy_n - len(eval16_sel),
                copy_thresh=0.05,
                used_sids=used_sids,
                used_prompt_hashes=used_prompt_hashes,
                rng=rng,
                prioritize_copy=True,
            )
        )

    # 2. Carve out disjoint Val and Train per bucket (same high-copy priority distribution!).
    val_sel_by_bucket: dict[str, list[dict[str, Any]]] = {}
    train_sel_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for bname, (n_tr, n_va, _wb_tr, _wb_va, cthresh, _tier) in spec.items():
        val_sel_by_bucket[bname] = _select_disjoint_from_pool(
            pools[bname],
            n_needed=n_va,
            copy_thresh=cthresh,
            used_sids=used_sids,
            used_prompt_hashes=used_prompt_hashes,
            rng=rng,
            prioritize_copy=(cthresh > 0.0),
        )
        train_sel_by_bucket[bname] = _select_disjoint_from_pool(
            pools[bname],
            n_needed=n_tr,
            copy_thresh=cthresh,
            used_sids=used_sids,
            used_prompt_hashes=used_prompt_hashes,
            rng=rng,
            prioritize_copy=(cthresh > 0.0),
        )

    # 3. Verify strict zero overlap across ALL splits & held-out eval sets before writing.
    train_items = [x for b in spec for x in train_sel_by_bucket[b]]
    val_items = [x for b in spec for x in val_sel_by_bucket[b]]

    tr_sids = {x["sid"] for x in train_items}
    va_sids = {x["sid"] for x in val_items}
    e16_sids = {x["sid"] for x in eval16_sel}
    tr_ph = {x["prompt_hash"] for x in train_items}
    va_ph = {x["prompt_hash"] for x in val_items}
    e16_ph = {x["prompt_hash"] for x in eval16_sel}

    overlap_checks = {
        "train_val_sid": len(tr_sids & va_sids),
        "train_eval16_sid": len(tr_sids & e16_sids),
        "val_eval16_sid": len(va_sids & e16_sids),
        "train_val_prompt_hash": len(tr_ph & va_ph),
        "train_eval16_prompt_hash": len(tr_ph & e16_ph),
        "val_eval16_prompt_hash": len(va_ph & e16_ph),
        "train_excl_sid": len(tr_sids & excl_sids),
        "val_excl_sid": len(va_sids & excl_sids),
        "eval16_excl_sid": len(e16_sids & excl_sids),
        "train_excl_prompt_hash": len(tr_ph & excl_full_hashes),
        "val_excl_prompt_hash": len(va_ph & excl_full_hashes),
        "eval16_excl_prompt_hash": len(e16_ph & excl_full_hashes),
    }
    bad = {k: v for k, v in overlap_checks.items() if v != 0}
    if bad:
        raise RuntimeError(f"Decontamination/disjointness violation detected: {bad}")

    # 4. Materialize selected JSONLs cleanly by grouping reads by source file offset.
    out_root = Path(out_dir)
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    open_handles: dict[str, Any] = {}

    def _read_at(fpath: str, off: int) -> dict[str, Any]:
        fh = open_handles.get(fpath)
        if fh is None:
            fh = open(fpath, "rb")
            open_handles[fpath] = fh
        fh.seek(off)
        return json.loads(fh.readline())

    def _write_split(
        items: list[dict[str, Any]],
        dst_path: Path,
        *,
        is_val: bool,
        shuffle_seed: int,
    ) -> int:
        # Shuffle output order deterministically while reading raw rows via random seek.
        perm = np.random.default_rng(shuffle_seed).permutation(len(items)).tolist()
        est_windows = 0
        with dst_path.open("w", encoding="utf-8") as out_f:
            for idx in perm:
                it = items[idx]
                bname = it["bucket"]
                _, _, wb_tr, wb_va, _, tier_id = spec[bname]
                wb = wb_va if is_val else wb_tr
                raw_row = _read_at(it["file"], it["offset"])
                rec = _prepare_output_record(
                    raw_row,
                    bucket_name=bname,
                    window_budget=wb,
                    tier_id=tier_id,
                    copy_density=it["copy_density"],
                    copy_hits=it["copy_hits"],
                    max_seq_len=max_seq_len,
                )
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                est_windows += min(wb, max(1, rec["completion_tokens"] // 8))
        return est_windows

    try:
        tr_est_win = _write_split(train_items, train_dir / "train_v4.jsonl", is_val=False, shuffle_seed=seed + 1)
        va_est_win = _write_split(val_items, val_dir / "val_v4.jsonl", is_val=True, shuffle_seed=seed + 2)
        _write_split(eval16_sel, out_root / "eval_long_copy_16.jsonl", is_val=True, shuffle_seed=seed + 3)
    finally:
        for fh in open_handles.values():
            fh.close()

    def _bucket_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"count": 0}
        cds = [x["copy_density"] for x in items]
        tots = [x["total_tokens"] for x in items]
        return {
            "count": len(items),
            "copy_ge_5pct": sum(1 for v in cds if v >= 0.05),
            "copy_ge_10pct": sum(1 for v in cds if v >= 0.10),
            "copy_mean": round(float(np.mean(cds)), 4),
            "copy_median": round(float(np.median(cds)), 4),
            "tokens_min": int(min(tots)),
            "tokens_max": int(max(tots)),
        }

    manifest = {
        "schema_version": 1,
        "seed": int(seed),
        "max_seq_len": int(max_seq_len),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "stats": stats,
        "overlap_checks": overlap_checks,
        "totals": {
            "train_seqs": len(train_items),
            "train_est_windows": int(tr_est_win),
            "val_seqs": len(val_items),
            "val_est_windows": int(va_est_win),
            "eval_long_copy_16_seqs": len(eval16_sel),
            "dropped_short_t0_total": stats["dropped_short_t0_base"] + stats["dropped_short_t0_delta"],
        },
        "available_pools": {b: _bucket_summary(pools[b]) for b in spec},
        "train_buckets": {b: _bucket_summary(train_sel_by_bucket[b]) for b in spec},
        "val_buckets": {b: _bucket_summary(val_sel_by_bucket[b]) for b in spec},
        "eval_long_copy_16": _bucket_summary(eval16_sel),
        "outputs": {
            "train": str(train_dir / "train_v4.jsonl"),
            "val": str(val_dir / "val_v4.jsonl"),
            "eval_long_copy_16": str(out_root / "eval_long_copy_16.jsonl"),
        },
    }
    (out_root / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    ap.add_argument("--delta-dir", default=DEFAULT_DELTA_DIR)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-210", default=DEFAULT_EVAL_210)
    ap.add_argument("--eval-60", default=DEFAULT_EVAL_60)
    ap.add_argument("--scry-eval", default=DEFAULT_SCRY_EVAL)
    ap.add_argument("--max-seq-len", type=int, default=49152)
    ap.add_argument("--eval-long-copy-n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261219)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv)
    manifest = build_v4_surgical_corpus(
        base_dir=ns.base_dir,
        delta_dir=ns.delta_dir,
        out_dir=ns.out_dir,
        eval_210_path=ns.eval_210 or None,
        eval_60_path=ns.eval_60 or None,
        scry_eval_path=ns.scry_eval or None,
        max_seq_len=ns.max_seq_len,
        eval_long_copy_n=ns.eval_long_copy_n,
        seed=ns.seed,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
