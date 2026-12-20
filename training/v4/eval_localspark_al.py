#!/usr/bin/env python3
"""Exact, apples-to-apples held-out acceptance-length evaluator for DeepSeek-V4.1-Flash-1214.

Runs via `torchrun --standalone --nproc_per_node=<2 or 4> eval_localspark_al.py` (`TP2` or `TP4`,
plus `DP x TP` when `world_size > tp_size`, and single-process CPU/GPU for synthetic tests) over
held-out prompts (e.g. `/data/dsv41-solospec/prompts/eval_210.jsonl`) with the frozen
`DeepSeek-V4.1-Flash-1214` backbone (`dsv41_core.py` + `encoding/encoding.py`).

Supported `--mode` options:
  1. `stock_dspark`:
     Untouched stock `1214` `mtp.0..2` chain (`draft_len=5` and `draft_len=7`, no Prediction Carry,
     no LiteTree, uncoupled Leviathan rejection sampling at `T > 0` and exact greedy at `T = 0`).
  2. `stage1_localspark`:
     Merged `mtp_merged.safetensors` (`GlobalKVTap` + EL-LoRA + Markov + Confidence) +
     `litetree/head.safetensors` (+ optional `litetree/markov_fusion.safetensors`), executing soft
     top-8 Prediction Carry + MurmurHash3 Gumbel Hedge + exact full-vocab sample-and-match tree
     acceptance over fixed `V in {4, 8, 16}` AND SM120 cost-optimal dynamic `V* in {4, 8, 16}`
     (`cost_ms=(5.66, 7.56, 10.95)`), reporting pooled `tau`, per-source `tau`, exact `V*`
     histogram, and projected SM120 TP4 `tok/s`.
  3. `stage2a_onepass`:
     Rank-128 MLA LoRA (`adapter_model.safetensors`) + `litetree/head.safetensors`, executing
     `W=16` One-Pass `[V=8 | P'=1 | D=7]` with `pvd_pool_k6` (`verifier_pool`, `draft_topk=6`) +
     MurmurHash3 Gumbel Hedge + exact full-vocab sample-and-match verification, reporting pooled
     `tau`, per-source `tau`, and projected SM120 TP4 `tok/s` (`t_SM120 = 8.74..9.39 ms/rd`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dsv41_core import (
    DSV41Block,
    DSV41Config,
    DSV41Model,
    GLOBAL_KV_TAP_INDEX_POLICIES,
    GLOBAL_KV_TAP_PLACEMENTS,
    ProcessMesh,
    _normalize_hf_key,
    _resolve_target_param_or_buffer,
    _SHARD_DIM_MAP,
    apply_rotary_emb_outplace,
    dense_masked_attn_with_sink,
    load_dsv41_hf_checkpoint,
    make_identity_pre_mix,
    parse_global_kv_index_policy,
    resolve_moe_expert_tensor,
    select_candidate_blocks,
    widen_score_sorted_indices,
)
from fp4_fp8_frozen_autograd import (
    FP8_BLOCK_SIZE,
    FrozenQuantLinear,
    dequant_fp8_e8m0,
    set_module_lora_enabled,
    tp_copy_to_region,
)
import litetree_and_hedge as lh
from train_litetree_hybrid import (
    TREEHEAD_TO_HYPERFLARE_MAP,
    TreeHead,
    stock_scores,
)
from train_stage1_solodspark import STAGE1_MTP_LORA_TARGETS
from train_stage2_onepass_solospec import LORA_TARGET_PRESETS, load_stage2_adapter

CANONICAL_SOURCES: tuple[str, ...] = (
    "v2_math",
    "v2_code",
    "v2_chat",
    "v2_stem",
    "cascade2_sft",
    "cascade2_rl",
)

# Measured SM120 TP4 round costs (ms/rd) from probe_sm120_onepass_results.json / LocalSpark calibration.
STAGE1_COST_MS: dict[int, float] = {4: 5.66, 6: 6.55, 8: 7.56, 16: 10.95}
STOCK_DSPARK_COST_MS: dict[int, float] = {5: 6.55, 7: 7.56}
STAGE2A_SM120_MS_RANGE: tuple[float, float] = (8.74, 9.39)

HYPERFLARE_TO_TREEHEAD_MAP: dict[str, str] = {v: k for k, v in TREEHEAD_TO_HYPERFLARE_MAP.items()}


# ---------------------------------------------------------------------------
# Prompt Loading (Pre-tokenized `prompt_ids` or `encoding/encoding.py` fallback)
# ---------------------------------------------------------------------------


@dataclass
class EvalPrompt:
    prompt_index: int
    source_id: str
    source_pool: str
    prompt_ids: list[int]
    thinking: bool = False
    reasoning_effort: int | str | None = None


def _load_dsv41_encoder(model_dir: Path):
    enc_dir = model_dir / "encoding"
    if (enc_dir / "encoding.py").is_file():
        if str(enc_dir) not in sys.path:
            sys.path.insert(0, str(enc_dir))
        import encoding as ds_enc  # type: ignore

        return ds_enc
    return None


def _build_engram_token_map(model_dir: Path, cfg: DSV41Config) -> list[int] | None:
    """Build DeepSeek-V4.1's exact compressed Engram token map when tokenizer assets exist."""
    if not cfg.engram_layer_ids:
        return None
    if not (model_dir / "tokenizer.json").is_file():
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        inf_dir = model_dir / "inference"
        if (inf_dir / "engram.py").is_file():
            if str(inf_dir) not in sys.path:
                sys.path.insert(0, str(inf_dir))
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
        if len(token_map) == cfg.vocab_size and comp_vocab == cfg.engram_compressed_vocab_size:
            return token_map
    except Exception:
        return None
    return None


def _parse_effort(val: Any) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        mapping = {"low": 25, "medium": 50, "high": 75, "max": 100}
        if val.lower() in mapping:
            return mapping[val.lower()]
        try:
            return int(val)
        except ValueError:
            return 75
    return 75


def load_eval_prompts(
    prompts_path: str | Path,
    *,
    model_dir: str | Path | None = None,
    max_prompts: int = 0,
    max_prompt_tokens: int = 0,
    reencode: bool = False,
) -> list[EvalPrompt]:
    """Load held-out evaluation prompts from JSONL (`eval_210.jsonl` schema).

    Uses pre-tokenized `prompt_ids` directly when present (unless `reencode=True`), and falls back
    to `model_dir/encoding/encoding.py` (`encode_messages` + `tokenize_prompt`) or
    `AutoTokenizer.apply_chat_template` when only `messages` are provided.
    """
    path = Path(prompts_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prompts JSONL not found: {path}")

    tokenizer = None
    ds_enc = None
    model_root = Path(model_dir) if model_dir else None

    def ensure_encoder():
        nonlocal tokenizer, ds_enc
        if tokenizer is not None:
            return
        if model_root is None:
            raise ValueError("Prompt record lacks `prompt_ids` and no `--model-dir` was provided for encoding.")
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(str(model_root))
        ds_enc = _load_dsv41_encoder(model_root)

    prompts: list[EvalPrompt] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw_idx, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            p_ids = row.get("prompt_ids")
            thinking = bool(row.get("thinking", False))
            effort_raw = row.get("reasoning_effort")
            if not p_ids or reencode:
                msgs = row.get("messages")
                if not msgs:
                    continue
                ensure_encoder()
                if msgs and msgs[-1].get("role") == "assistant":
                    msgs = msgs[:-1]
                effort = _parse_effort(effort_raw)
                if ds_enc is not None:
                    mcopy = copy.deepcopy(msgs)
                    tools = row.get("tools")
                    if tools:
                        if mcopy and mcopy[0].get("role") == "system":
                            mcopy[0]["tools"] = tools
                        else:
                            mcopy = [{"role": "system", "content": "", "tools": tools}] + mcopy
                    mode_str = "thinking" if thinking else "chat"
                    prompt_str, _ = ds_enc.encode_messages(
                        mcopy,
                        thinking_mode=mode_str,
                        reasoning_effort=effort if thinking else None,
                        return_multi_modal_data=True,
                    )
                    p_ids = list(ds_enc.tokenize_prompt(prompt_str, tokenizer))
                else:
                    kwargs: dict[str, Any] = {
                        "add_generation_prompt": True,
                        "thinking_mode": "thinking" if thinking else "chat",
                        "reasoning_effort": effort,
                        "return_dict": True,
                    }
                    if row.get("tools"):
                        kwargs["tools"] = row["tools"]
                    rendered = tokenizer.apply_chat_template(msgs, **kwargs)
                    p_ids = list(rendered["input_ids"])

            p_ids = [int(t) for t in p_ids]
            if max_prompt_tokens > 0 and len(p_ids) > max_prompt_tokens:
                p_ids = p_ids[:max_prompt_tokens]
            if not p_ids:
                continue

            source_id = str(row.get("source_id") or f"prompt_{raw_idx}")
            source_pool = str(row.get("source_pool") or row.get("source") or row.get("domain") or "unknown")
            prompts.append(
                EvalPrompt(
                    prompt_index=len(prompts),
                    source_id=source_id,
                    source_pool=source_pool,
                    prompt_ids=p_ids,
                    thinking=thinking,
                    reasoning_effort=effort_raw,
                )
            )
            if max_prompts > 0 and len(prompts) >= max_prompts:
                break

    if not prompts:
        raise ValueError(f"Loaded 0 valid prompts from {path}")
    return prompts


# ---------------------------------------------------------------------------
# Artifact Loaders (`mtp_merged.safetensors`, `LiteTree`, `markov_fusion`)
# ---------------------------------------------------------------------------


def _resolve_mtp_merged_path(path_or_dir: str | Path) -> Path:
    p = Path(path_or_dir)
    if p.is_file():
        return p
    cand = p / "mtp_merged.safetensors"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Could not find mtp_merged.safetensors at {p}")


def inspect_mtp_merged_global_kv_tap(mtp_merged_path: str | Path) -> tuple[bool, int | None, int | None]:
    """Detect whether `mtp_merged.safetensors` contains `GlobalKVTap` and return `(enabled, heads, rank)`."""
    meta = inspect_mtp_merged_v4_metadata(mtp_merged_path)
    return bool(meta["has_tap"]), meta["heads"], meta["rank"]


def inspect_mtp_merged_v4_metadata(mtp_merged_path: str | Path) -> dict[str, Any]:
    """Inspect `mtp_merged.safetensors` and optional sibling `merge_manifest.json` for v4 tap placement & policy."""
    st_path = _resolve_mtp_merged_path(mtp_merged_path)
    manifest_path = st_path.parent / "merge_manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    has_tap = False
    heads: int | None = None
    q_rank: int | None = None
    prefix: str | None = None
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        sink_keys = [k for k in keys if ".global_kv_tap.attn_sink" in k]
        if sink_keys:
            has_tap = True
            prefix = sink_keys[0].rsplit(".", 1)[0]
            heads = int(f.get_slice(f"{prefix}.attn_sink").get_shape()[0])
            q_rank = int(f.get_slice(f"{prefix}.q_down.weight").get_shape()[0])

    tap_meta = manifest.get("global_kv_tap") if isinstance(manifest, dict) and isinstance(manifest.get("global_kv_tap"), dict) else {}
    placement = tap_meta.get("placement")
    if placement not in GLOBAL_KV_TAP_PLACEMENTS:
        if prefix == "mtp.1.global_kv_tap":
            placement = "pre_mtp1_ffn"
        else:
            placement = "post_mtp2"

    index_policy = tap_meta.get("index_policy")
    if index_policy not in GLOBAL_KV_TAP_INDEX_POLICIES:
        index_policy = "L36_step0"

    return {
        "has_tap": has_tap,
        "heads": heads,
        "rank": q_rank,
        "prefix": prefix,
        "placement": placement,
        "index_policy": index_policy,
        "block_len": manifest.get("block_len") if isinstance(manifest, dict) else None,
        "carry_enabled": manifest.get("carry_enabled") if isinstance(manifest, dict) else None,
        "manifest": manifest,
    }


def inspect_stage1_dir_global_kv_tap(stage1_dir: str | Path) -> tuple[bool, int | None, int | None]:
    """Detect whether an unmerged Stage 1 checkpoint directory contains `GlobalKVTap`."""
    meta = inspect_stage1_dir_v4_metadata(stage1_dir)
    return bool(meta["has_tap"]), meta["heads"], meta["rank"]


def inspect_stage1_dir_v4_metadata(stage1_dir: str | Path) -> dict[str, Any]:
    """Inspect an unmerged Stage 1 checkpoint dir (`stage1_heads.safetensors` + `train_state.json`)."""
    sdir = Path(stage1_dir)
    heads_path = sdir / "stage1_heads.safetensors"
    has_tap = False
    heads: int | None = None
    q_rank: int | None = None
    prefix: str | None = None
    if heads_path.is_file():
        with safe_open(str(heads_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            sink_keys = [k for k in keys if ".global_kv_tap.attn_sink" in k]
            if sink_keys:
                has_tap = True
                prefix = sink_keys[0].rsplit(".", 1)[0]
                heads = int(f.get_slice(f"{prefix}.attn_sink").get_shape()[0])
                q_rank = int(f.get_slice(f"{prefix}.q_down.weight").get_shape()[0])

    placement = "pre_mtp1_ffn" if prefix == "mtp.1.global_kv_tap" else "post_mtp2"
    index_policy = "L36_step0"
    st_path = sdir / "train_state.json"
    if st_path.is_file():
        try:
            st = json.loads(st_path.read_text(encoding="utf-8"))
            cfg = st.get("config") if isinstance(st.get("config"), dict) else {}
            pl = st.get("tap_placement") or cfg.get("tap_placement")
            if pl in GLOBAL_KV_TAP_PLACEMENTS:
                placement = str(pl)
            pol = st.get("global_kv_index_policy") or cfg.get("global_kv_index_policy")
            if pol in GLOBAL_KV_TAP_INDEX_POLICIES:
                index_policy = str(pol)
        except Exception:
            pass
    return {
        "has_tap": has_tap,
        "heads": heads,
        "rank": q_rank,
        "prefix": prefix,
        "placement": placement,
        "index_policy": index_policy,
    }


@torch.no_grad()
def load_mtp_merged_into_model(
    model: DSV41Model,
    mtp_merged_path: str | Path,
    *,
    skip_global_kv_tap: bool = False,
) -> dict[str, int]:
    """Overlay `mtp_merged.safetensors` onto `model.mtp` with exact TP sharding & GlobalKVTap restore."""
    st_path = _resolve_mtp_merged_path(mtp_merged_path)
    tp_rank = model.mesh.tp_rank
    tp_size = model.mesh.tp_size
    mtp_n_experts = model.cfg.dspark_n_routed_experts or model.cfg.n_routed_experts

    params_map: dict[str, torch.Tensor] = dict(model.named_parameters())
    buffers_map: dict[str, torch.Tensor] = dict(model.named_buffers())
    wo_a_pending: dict[str, dict[str, torch.Tensor]] = {}
    loaded = 0
    skipped = 0

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        key_set = set(all_keys)
        norm_key_set = {_normalize_hf_key(k) for k in all_keys}
        for raw_key in all_keys:
            norm = _normalize_hf_key(raw_key)
            if not norm.startswith("mtp."):
                skipped += 1
                continue
            if skip_global_kv_tap and ".global_kv_tap." in norm:
                skipped += 1
                continue

            # Map `mtp.2.*` onto `mtp.1.*` ONLY on 2-layer synthetic models when the native `mtp.1.*` key
            # is absent from the checkpoint (applied before `.wo_a.` and `.ffn.experts.` handling).
            lookup_norm = norm
            if norm.startswith("mtp.2.") and model.cfg.n_mtp_layers == 2:
                alt = f"mtp.{model.cfg.n_mtp_layers - 1}." + norm[len("mtp.2.") :]
                if alt not in norm_key_set:
                    alt_target = alt[: -len(".scale")] + ".weight" if (".wo_a." in alt and alt.endswith(".scale")) else alt
                    if (
                        alt in params_map
                        or alt in buffers_map
                        or alt_target in params_map
                        or alt_target in buffers_map
                        or ".ffn.experts." in alt
                    ):
                        lookup_norm = alt

            if ".ffn.experts." in lookup_norm:
                target, is_exp = resolve_moe_expert_tensor(model, lookup_norm)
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

            # Handle `wo_a` BF16 dequantization if stored as FP8 + scale (supports both 32x32 and 1x32 scales).
            if ".wo_a." in lookup_norm:
                base_key = lookup_norm.rsplit(".", 1)[0]
                field_name = lookup_norm.rsplit(".", 1)[1]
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

            target, resolved_name = _resolve_target_param_or_buffer(params_map, buffers_map, lookup_norm)
            if target is None:
                skipped += 1
                continue

            last_tok = lookup_norm.split(".")[-1]
            if last_tok in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
                sdim = 0
            else:
                key_tok = (
                    last_tok
                    if ("hc" in lookup_norm or "attn_sink" in lookup_norm)
                    else lookup_norm.split(".")[-2]
                )
                sdim = None if "global_kv_tap" in lookup_norm else _SHARD_DIM_MAP.get(key_tok)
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

            # Handle BF16-merged weights loaded into an FP8 FrozenQuantLinear (re-quantize on load if no scale).
            if (
                lookup_norm.endswith(".weight")
                and target.dtype == torch.float8_e4m3fn
                and tensor.dtype != torch.float8_e4m3fn
                and raw_key.replace(".weight", ".scale") not in key_set
            ):
                from fp4_fp8_frozen_autograd import quantize_fp8_e8m0

                q_w, q_s = quantize_fp8_e8m0(tensor.float(), block_size=FP8_BLOCK_SIZE)
                target.data.copy_(q_w.to(target.device))
                s_target, s_resolved = _resolve_target_param_or_buffer(
                    params_map, buffers_map, lookup_norm[: -len(".weight")] + ".scale"
                )
                if s_target is not None:
                    if tuple(q_s.shape) != tuple(s_target.shape) and s_resolved:
                        parent_mod = model.get_submodule(s_resolved.rsplit(".", 1)[0])
                        if isinstance(parent_mod, FrozenQuantLinear) and parent_mod.quant_type == "fp8":
                            new_scale = torch.nn.Parameter(
                                q_s.to(device=s_target.device, dtype=s_target.dtype).contiguous(),
                                requires_grad=False,
                            )
                            parent_mod.scale = new_scale
                            parent_mod.scale_granularity = "32x32"
                            params_map[s_resolved] = new_scale
                    else:
                        s_target.data.copy_(q_s.to(device=s_target.device, dtype=s_target.dtype))
                loaded += 1
                continue

            # Auto-adapt `FrozenQuantLinear.scale` when loading `1x32` or `32x32` MXFP8 merged checkpoints.
            if resolved_name and resolved_name.endswith(".scale") and tuple(tensor.shape) != tuple(target.shape):
                parent_path = resolved_name.rsplit(".", 1)[0]
                parent_mod = model.get_submodule(parent_path)
                if isinstance(parent_mod, FrozenQuantLinear) and parent_mod.quant_type == "fp8":
                    k_blk = (parent_mod.in_features + parent_mod.block_size - 1) // parent_mod.block_size
                    n_blk = (parent_mod.out_features + parent_mod.block_size - 1) // parent_mod.block_size
                    new_granularity: str | None = None
                    if tuple(tensor.shape) == (parent_mod.out_features, k_blk):
                        new_granularity = "1x32"
                    elif tuple(tensor.shape) == (n_blk, k_blk):
                        new_granularity = "32x32"
                    if new_granularity is not None:
                        new_scale = torch.nn.Parameter(
                            tensor.to(device=target.device, dtype=target.dtype).contiguous(),
                            requires_grad=False,
                        )
                        parent_mod.scale = new_scale
                        parent_mod.scale_granularity = new_granularity
                        params_map[resolved_name] = new_scale
                        loaded += 1
                        continue

            if hasattr(torch, "float4_e2m1fn_x2") and target.dtype == torch.float4_e2m1fn_x2:
                if tensor.dtype in (torch.int8, torch.uint8):
                    tensor = tensor.view(torch.float4_e2m1fn_x2)
                target.data.view(torch.uint8).copy_(tensor.view(torch.uint8).to(target.device))
            elif target.dtype == tensor.dtype:
                target.data.copy_(tensor.to(target.device))
            else:
                target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
            loaded += 1

    for base_key, slot in wo_a_pending.items():
        if "weight" in slot:
            target, _ = _resolve_target_param_or_buffer(params_map, buffers_map, f"{base_key}.weight")
            if target is not None:
                target.data.copy_(slot["weight"].to(device=target.device, dtype=target.dtype))
                loaded += 1

    if loaded == 0:
        raise RuntimeError(f"Loaded 0 MTP tensors from {st_path}")
    return {"loaded": loaded, "skipped": skipped}


@torch.no_grad()
def load_unmerged_stage1_into_model(model: DSV41Model, stage1_dir: str | Path) -> None:
    """Load an unmerged Stage 1 checkpoint (`adapter_model.safetensors` + `stage1_heads.safetensors`)."""
    ckpt = Path(stage1_dir)
    mesh = model.mesh
    lora_sd = load_file(str(ckpt / "adapter_model.safetensors"), device="cpu")
    for mod in model.lora_modules():
        a_key = f"base_model.model.{mod.adapter_name}.lora_A.weight"
        b_key = f"base_model.model.{mod.adapter_name}.lora_B.weight"
        mod.load_full_lora_ab(lora_sd[a_key], lora_sd[b_key])

    heads = load_file(str(ckpt / "stage1_heads.safetensors"), device="cpu")
    mtp_last = model.mtp[-1]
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
    tap_mod, tap_stage_idx, _ = model.get_global_kv_tap()
    if tap_mod is not None:
        tap_prefix = f"mtp.{tap_stage_idx}.global_kv_tap"
        if f"{tap_prefix}.o_up.weight" in heads:
            tap_mod.load_state_dict_from_flat(heads, prefix=tap_prefix)
        elif "mtp.2.global_kv_tap.o_up.weight" in heads:
            tap_mod.load_state_dict_from_flat(heads, prefix="mtp.2.global_kv_tap")
        elif "mtp.1.global_kv_tap.o_up.weight" in heads:
            tap_mod.load_state_dict_from_flat(heads, prefix="mtp.1.global_kv_tap")


def _resolve_litetree_paths(
    litetree_path: str | Path,
    markov_fusion_path: str | Path | None = None,
) -> tuple[Path, Path, Path | None]:
    p = Path(litetree_path)
    if p.is_file():
        head_path = p
        lt_dir = p.parent
    elif (p / "head.safetensors").is_file():
        lt_dir = p
        head_path = p / "head.safetensors"
    elif (p / "litetree" / "head.safetensors").is_file():
        lt_dir = p / "litetree"
        head_path = lt_dir / "head.safetensors"
    else:
        raise FileNotFoundError(f"Could not locate litetree/head.safetensors under {p}")
    cfg_path = lt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing litetree config.json alongside {head_path}")

    mf_path: Path | None = None
    if markov_fusion_path is not None:
        cand = Path(markov_fusion_path)
        if not cand.is_file():
            raise FileNotFoundError(f"Specified --markov-fusion not found: {cand}")
        mf_path = cand
    else:
        default_mf = lt_dir / "markov_fusion.safetensors"
        if default_mf.is_file():
            mf_path = default_mf
    return cfg_path, head_path, mf_path


def load_hyperflare_litetree(
    litetree_path: str | Path,
    *,
    markov_fusion_path: str | Path | None = None,
    device: torch.device,
) -> TreeHead:
    """Load strict 17-tensor Hyperflare PR #432 `litetree/head.safetensors` (+ optional Markov fusion)."""
    cfg_path, head_path, mf_path = _resolve_litetree_paths(litetree_path, markov_fusion_path)
    lt_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_sd = load_file(str(head_path), device="cpu")
    missing_hf = set(HYPERFLARE_TO_TREEHEAD_MAP.keys()) - set(raw_sd.keys())
    if missing_hf:
        raise KeyError(f"LiteTree {head_path} missing required PR #432 tensors: {sorted(missing_hf)}")

    mf_sd = load_file(str(mf_path), device="cpu") if mf_path is not None else None
    fuse_markov = mf_sd is not None
    vocab_size = int(mf_sd["markov_embed.weight"].shape[0]) if mf_sd is not None else None
    markov_rank = int(mf_sd["markov_embed.weight"].shape[1]) if mf_sd is not None else 256

    head = TreeHead(
        embed_dim=int(lt_cfg["d_embed"]),
        hidden_dim=int(lt_cfg["d_h"]),
        depth=int(lt_cfg["depth"]),
        num_candidates=int(lt_cfg["K"]),
        rank=int(lt_cfg["r"]),
        mlp_dim=int(lt_cfg["hid"]),
        mlp_layers=1,
        hidden_features=int(lt_cfg["m_h"]),
        candidate_dropout=float(lt_cfg.get("drop", 0.5)),
        hidden_dropout=float(lt_cfg.get("drop_h", 0.1)),
        fuse_dspark_markov=fuse_markov,
        vocab_size=vocab_size,
        markov_rank=markov_rank,
    )
    mapped_sd: dict[str, torch.Tensor] = {}
    for hf_k, th_k in HYPERFLARE_TO_TREEHEAD_MAP.items():
        mapped_sd[th_k] = raw_sd[hf_k].float()
    if mf_sd is not None:
        mapped_sd["markov_fusion.markov_embed.weight"] = mf_sd["markov_embed.weight"].float()
        mapped_sd["markov_fusion.markov_head.weight"] = mf_sd["markov_head.weight"].float()
        mapped_sd["markov_fusion.markov_gate_logits"] = mf_sd["markov_gate_logits"].float()

    head.load_state_dict(mapped_sd, strict=True)
    return head.to(device=device).eval()


# ---------------------------------------------------------------------------
# Exact Full-Vocab MurmurHash3 Sample-and-Match & Tree Utilities
# ---------------------------------------------------------------------------


def _apply_top_p_logprobs(logits: torch.Tensor, temperature: float, top_p: float = 1.0) -> torch.Tensor:
    """Compute exact target log-probabilities over the full vocabulary (FP32)."""
    z = logits.float()
    if temperature <= 0.0:
        best = z.argmax(dim=-1, keepdim=True)
        out = torch.full_like(z, float("-inf"))
        out.scatter_(-1, best, 0.0)
        return out
    z = z / float(temperature)
    if top_p < 1.0:
        s_val, s_idx = torch.sort(z, dim=-1, descending=True, stable=True)
        probs = torch.softmax(s_val, dim=-1)
        cum = probs.cumsum(dim=-1)
        keep = torch.ones_like(cum, dtype=torch.bool)
        if cum.shape[-1] > 1:
            keep[..., 1:] = cum[..., :-1] < float(top_p)
        s_val = s_val.masked_fill(~keep, float("-inf"))
        z = torch.full_like(z, float("-inf")).scatter(-1, s_idx, s_val)
    return F.log_softmax(z, dim=-1)


def exact_target_gumbel_argmax(
    v_logits: torch.Tensor,
    temperature: float,
    seed: int,
    next_abs_pos: int,
    *,
    top_p: float = 1.0,
) -> int:
    """Exact full-vocab target sampler coupled to MurmurHash3 Gumbel-32 variates.

    - At `temperature == 0.0`: strict deterministic greedy `argmax(v_logits)` (lowest ID on tie).
    - At `temperature > 0.0`: computes exact full-vocab log-probabilities (with optional `top_p`)
      and adds `litetree_and_hedge.gumbel32_torch(seed, next_abs_pos, arange(vocab))` in FP64 so
      it matches `hedge_scores_torch` and `gumbel_sample_match_tree_accept` bit-for-bit without
      truncating the full vocabulary to `K <= 64`.
    """
    z_raw = v_logits.float().reshape(-1)
    if temperature <= 0.0:
        return int(z_raw.argmax(dim=-1).item())
    lp = _apply_top_p_logprobs(z_raw, temperature=temperature, top_p=top_p).to(torch.float64)
    vocab = lp.numel()
    ids = torch.arange(vocab, device=lp.device, dtype=torch.int64)
    g = lh.gumbel32_torch(int(seed), int(next_abs_pos), ids).to(torch.float64)
    valid = torch.isfinite(lp)
    score = torch.where(valid, lp + g, torch.full_like(lp, float("-inf")))
    return int(score.argmax(dim=-1).item())


def exact_tree_sample_and_match(
    tree_tokens: Sequence[int],
    tree_parents: Sequence[int],
    tree_depths: Sequence[int],
    verifier_logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    seed: int,
    root_pos: int,
    eos_id: int,
    max_commit: int | None = None,
) -> tuple[list[int], list[int], int, bool]:
    """Exact full-vocab sample-and-match tree acceptance.

    Single-root tree convention:
      - Node `0` is the already-sampled pending `root_tok` at position `root_pos` (`depth[0] = 0`).
      - `verifier_logits[u]` predicts position `root_pos + tree_depths[u] + 1`.
      - Walks from `cur = 0`, matching `exact_target_gumbel_argmax(..., next_abs_pos=root_pos + depth + 1)`
        against children of `cur` (lowest node index on duplicate token).
      - Stops on first miss (which becomes `bonus`) or leaf (samples terminal `bonus`).
      - Truncates `accepted_nodes` at first `eos_id` (inclusive) or `max_commit` budget.

    Returns `(accepted_nodes, committed_tokens, bonus, hit_eos)`.
    """
    n_nodes = len(tree_tokens)
    children_map: dict[tuple[int, int], int] = {}
    for idx in range(1, n_nodes):
        par = int(tree_parents[idx])
        tok = int(tree_tokens[idx])
        if par >= 0 and tok >= 0:
            children_map.setdefault((par, tok), idx)

    cur = 0
    cur_depth = 0
    accepted_nodes = [0]
    bonus = -1

    while True:
        next_abs_pos = int(root_pos) + cur_depth + 1
        proposal = exact_target_gumbel_argmax(
            verifier_logits[cur],
            temperature=temperature,
            seed=seed,
            next_abs_pos=next_abs_pos,
            top_p=top_p,
        )
        child = children_map.get((cur, proposal))
        if child is None:
            bonus = proposal
            break
        accepted_nodes.append(child)
        cur = child
        cur_depth = int(tree_depths[child])
        if max_commit is not None and len(accepted_nodes) >= max_commit:
            bonus = exact_target_gumbel_argmax(
                verifier_logits[cur],
                temperature=temperature,
                seed=seed,
                next_abs_pos=int(root_pos) + cur_depth + 1,
                top_p=top_p,
            )
            break

    committed_tokens = [int(tree_tokens[n]) for n in accepted_nodes]
    hit_eos = False
    if eos_id >= 0:
        for i, tok in enumerate(committed_tokens):
            if tok == eos_id:
                accepted_nodes = accepted_nodes[: i + 1]
                committed_tokens = committed_tokens[: i + 1]
                hit_eos = True
                break
    if max_commit is not None and len(accepted_nodes) > max_commit:
        accepted_nodes = accepted_nodes[:max_commit]
        committed_tokens = committed_tokens[:max_commit]
    return accepted_nodes, committed_tokens, int(bonus), hit_eos


def validate_and_recompute_tree(
    tree_tokens: Sequence[int],
    tree_parents: Sequence[int],
) -> tuple[list[int], list[int], list[int]]:
    """Validate acyclicity and recompute exact BFS depths from `tree_parents`."""
    n = len(tree_tokens)
    if n == 0:
        raise ValueError("Tree must contain at least the root node")
    tokens = [int(t) for t in tree_tokens]
    parents = [int(p) for p in tree_parents]
    if parents[0] != -1:
        raise ValueError(f"Root node 0 must have parent -1, got {parents[0]}")
    depths = [-1] * n
    depths[0] = 0
    for i in range(1, n):
        p = parents[i]
        if p < 0 or p >= i or depths[p] < 0:
            raise ValueError(f"Invalid tree parent at node {i}: parent={p}, depths[p]={depths[p] if 0 <= p < n else -1}")
        depths[i] = depths[p] + 1
    return tokens, parents, depths


def compute_unhedged_tree_path_probs(
    unhedged_scores: torch.Tensor,
    cand_ids: torch.Tensor,
    tree_tokens: Sequence[int],
    tree_parents: Sequence[int],
    tree_depths: Sequence[int],
) -> list[float]:
    """Compute exact unhedged LiteTree cumulative path probability `P_path(u)` for every tree node `u`.

    - `P_path[0] = 1.0` (node 0 is the already-sampled pending `root_tok`, committed with probability 1).
    - For `u >= 1`, `P_path[u] = P_path[parent[u]] * exp(unhedged_scores[depth[u]-1, parent_slot, cand_rank])`.
    Since `unhedged_scores` is normalized over `K + 1` outcomes (including the outside-top-K `none`
    bucket), `sum_{u=0}^{V-1} P_path[u]` is the exact unhedged expected committed tokens `E[tau(V)]`.
    """
    sc_cpu = unhedged_scores.detach().to(device="cpu", dtype=torch.float64).numpy()
    ids_cpu = cand_ids.detach().to(device="cpu", dtype=torch.int64).numpy()
    depth_max, slots, k = sc_cpu.shape
    root_slot = slots - 1
    assert root_slot == k

    n = len(tree_tokens)
    node_rank = [-1] * n
    p_path = [0.0] * n
    p_path[0] = 1.0

    for u in range(1, n):
        d = int(tree_depths[u]) - 1
        par = int(tree_parents[u])
        tok = int(tree_tokens[u])
        if d < 0 or d >= depth_max or par < 0 or tok < 0:
            p_path[u] = 0.0
            continue
        p_slot = root_slot if par == 0 else node_rank[par]
        if p_slot < 0 or p_slot >= slots:
            p_path[u] = 0.0
            continue
        row_ids = ids_cpu[d]
        matches = np.nonzero(row_ids == tok)[0]
        if matches.size == 0:
            p_path[u] = 0.0
            continue
        rk = int(matches[0])
        node_rank[u] = rk
        lp = float(sc_cpu[d, p_slot, rk])
        edge_p = math.exp(lp) if math.isfinite(lp) and lp > -80.0 else 0.0
        p_path[u] = p_path[par] * min(max(edge_p, 0.0), 1.0)
    return p_path


def select_cost_optimal_width(
    p_path: Sequence[float],
    tree_depths: Sequence[int],
    widths: Sequence[int],
    cost_ms: dict[int, float],
    remaining_tokens: int,
) -> int:
    """Select `V* = argmax_{V in widths} E[tau(V)] / cost_ms[V]` with deterministic smallest-V tie-break."""
    best_v = int(widths[0])
    best_rate = -1.0
    for v in sorted(int(x) for x in widths):
        limit = min(v, len(p_path))
        e_tau = 0.0
        for u in range(limit):
            if int(tree_depths[u]) < remaining_tokens:
                e_tau += float(p_path[u])
        rate = e_tau / float(cost_ms[v])
        if rate > best_rate + 1e-12:
            best_rate = rate
            best_v = v
    return best_v


def extract_primary_trusted_path(
    tree_parents: Sequence[int],
    p_path: Sequence[float],
    *,
    prob_threshold: float = 0.5,
    max_len: int | None = None,
) -> list[int]:
    """Pre-verification trusted primary chain starting at root `0` for One-Pass `predicted_shift`.

    Uses ONLY pre-verification unhedged path probabilities `p_path` (zero verification leakage!).
    Walks from `0` picking the highest-`p_path` child while `p_path[child] >= prob_threshold`.
    Always returns at least `[0]` (length >= 1).
    """
    n = len(tree_parents)
    children: list[list[int]] = [[] for _ in range(n)]
    for u in range(1, n):
        p = int(tree_parents[u])
        if 0 <= p < n:
            children[p].append(u)

    path = [0]
    cur = 0
    limit = n if max_len is None else max(1, int(max_len))
    while len(path) < limit and children[cur]:
        best_c = max(children[cur], key=lambda c: (float(p_path[c]), -c))
        if float(p_path[best_c]) < prob_threshold:
            break
        path.append(best_c)
        cur = best_c
    return path


# ---------------------------------------------------------------------------
# Prediction Carry Helpers (Matching SoloSpec `sglang-solospec.patch`)
# ---------------------------------------------------------------------------


def build_draft_carry_tape(
    draft_logits: torch.Tensor,
    *,
    block_len: int,
    carry_topk: int,
    mask_id: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `[block_len, carry_topk]` draft carry tape where row `j` (`j >= 1`) holds top-k for `anchor + j`."""
    device = draft_logits.device
    k_top = min(int(carry_topk), int(draft_logits.shape[-1]))
    temp = max(float(temperature), 1e-6)
    n_rows = min(int(draft_logits.shape[0]), block_len - 1)
    ids = torch.full((block_len, k_top), int(mask_id), dtype=torch.long, device=device)
    probs = torch.zeros((block_len, k_top), dtype=torch.float32, device=device)
    probs[:, 0] = 1.0
    if n_rows > 0:
        rows = draft_logits[:n_rows].float()
        top_l, top_i = rows.topk(k_top, dim=-1)
        top_p = torch.softmax(top_l / temp, dim=-1) * (top_i != mask_id).float()
        denom = top_p.sum(dim=-1, keepdim=True)
        valid = denom > 1e-12
        top_p = torch.where(valid, top_p / denom.clamp_min(1e-12), torch.zeros_like(top_p))
        ids[1 : 1 + n_rows] = torch.where(valid, top_i, torch.full_like(top_i, mask_id))
        probs[1 : 1 + n_rows] = top_p
        probs[1 : 1 + n_rows, 0] = torch.where(valid.squeeze(-1), probs[1 : 1 + n_rows, 0], torch.ones(n_rows, device=device))
    return ids, probs


def update_hybrid_tree_carry(
    verifier_logits: torch.Tensor,
    tree_parents: Sequence[int],
    accepted_nodes: Sequence[int],
    bonus: int,
    draft_carry: tuple[torch.Tensor, torch.Tensor],
    *,
    block_len: int,
    carry_topk: int,
    mask_id: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SoloSpec hybrid verifier-tree + draft carry shift (`_hybrid_verifier_tree_shifted_carry`).

    1. Shifts `draft_carry` by `committed = len(accepted_nodes)` and sets row 0 to hard `bonus`.
    2. Traces the primary tree continuation from `terminal = accepted_nodes[-1]` through lowest-index
       children and splices exact verifier top-k distributions where available.
    """
    committed = len(accepted_nodes)
    draft_ids, draft_probs = draft_carry
    device = draft_ids.device
    k_top = draft_ids.shape[1]

    next_ids = torch.full((block_len, k_top), int(mask_id), dtype=torch.long, device=device)
    next_probs = torch.zeros((block_len, k_top), dtype=torch.float32, device=device)
    next_probs[:, 0] = 1.0
    keep = block_len - committed
    if keep > 1:
        src_start = committed + 1
        src_avail = max(0, draft_ids.shape[0] - src_start)
        copy_n = min(keep - 1, src_avail)
        if copy_n > 0:
            next_ids[1 : 1 + copy_n] = draft_ids[src_start : src_start + copy_n]
            next_probs[1 : 1 + copy_n] = draft_probs[src_start : src_start + copy_n]
    next_ids[0, 0] = int(bonus)
    next_probs[0] = 0.0
    next_probs[0, 0] = 1.0

    # Primary tree continuation from accepted terminal node.
    n_nodes = len(tree_parents)
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for u in range(1, n_nodes):
        p = int(tree_parents[u])
        if 0 <= p < n_nodes:
            children[p].append(u)
    chain = list(accepted_nodes)
    cur = int(accepted_nodes[-1])
    while len(chain) < block_len and children[cur]:
        cur = children[cur][0]
        chain.append(cur)

    # `verifier_logits[chain[i]]` predicts position `anchor + i + 1`.
    # Next round row `j >= 1` is position `anchor + committed + j`, predicted by `chain[committed + j - 1]`.
    surviving = chain[committed : min(len(chain) - 1, committed + block_len - 1)]
    if surviving:
        temp = max(float(temperature), 1e-6)
        idx_t = torch.tensor(surviving, dtype=torch.long, device=verifier_logits.device)
        v_rows = verifier_logits.index_select(0, idx_t).float()
        top_l, top_i = v_rows.topk(min(k_top, v_rows.shape[-1]), dim=-1)
        top_p = torch.softmax(top_l / temp, dim=-1) * (top_i != mask_id).float()
        denom = top_p.sum(dim=-1, keepdim=True)
        valid = denom > 1e-12
        top_p = torch.where(valid, top_p / denom.clamp_min(1e-12), torch.zeros_like(top_p))
        cnt = len(surviving)
        top_i = top_i.to(device)
        top_p = top_p.to(device)
        valid = valid.to(device)
        next_ids[1 : 1 + cnt] = torch.where(valid, top_i, next_ids[1 : 1 + cnt])
        next_probs[1 : 1 + cnt] = torch.where(valid, top_p, next_probs[1 : 1 + cnt])

    return next_ids, next_probs


# ---------------------------------------------------------------------------
# Exact Incremental KV-Cached Tree + One-Pass [V|P'|D] Runner for DSV41Model
# ---------------------------------------------------------------------------


@dataclass
class IncrementalCacheState:
    """Exact incremental state matching `DSV41Model.clean_prefix_pass` layer-by-layer."""

    committed_tokens: list[int]
    window_kv: dict[int, torch.Tensor]          # layer_id -> [1, S, head_dim]
    compress_kv: dict[int, torch.Tensor]        # kv_source_id -> [1, S // ratio, head_dim]
    index_k: dict[int, torch.Tensor]            # kv_source_id -> [1, S // ratio, index_head_dim]
    pending_comp_x: dict[int, torch.Tensor | None]  # ratio=2 kv_source_id -> [1, 1, dim] if S % 2 == 1 else None
    layer_kv_source: dict[int, int]             # layer_id -> kv_source_id
    layer_index_source: dict[int, int]          # layer_id -> index_source_id
    last_prefix_topk: dict[int, torch.Tensor]   # idx_source_id -> [1, K] (committed indices at pos S-1)
    target_taps: torch.Tensor                   # [1, S, len(target_layer_ids) * dim]
    prefill_last_logits: torch.Tensor           # [vocab] FP32 logits from pos S-1
    last_prefix_topk_score_sorted: dict[int, torch.Tensor] = field(default_factory=dict)  # idx_src -> [1, K] desc score

    @property
    def seq_len(self) -> int:
        return len(self.committed_tokens)

    def clone(self) -> "IncrementalCacheState":
        return IncrementalCacheState(
            committed_tokens=list(self.committed_tokens),
            window_kv={k: v.clone() for k, v in self.window_kv.items()},
            compress_kv={k: v.clone() for k, v in self.compress_kv.items()},
            index_k={k: v.clone() for k, v in self.index_k.items()},
            pending_comp_x={k: (None if v is None else v.clone()) for k, v in self.pending_comp_x.items()},
            layer_kv_source=dict(self.layer_kv_source),
            layer_index_source=dict(self.layer_index_source),
            last_prefix_topk={k: v.clone() for k, v in self.last_prefix_topk.items()},
            target_taps=self.target_taps.clone(),
            prefill_last_logits=self.prefill_last_logits.clone(),
            last_prefix_topk_score_sorted={k: v.clone() for k, v in self.last_prefix_topk_score_sorted.items()},
        )


@dataclass
class StepTrace:
    """Scratch per-node outputs captured during a tree / One-Pass forward for exact path commit."""

    tree_tokens: list[int]
    tree_parents: list[int]
    tree_depths: list[int]
    start_pos: int
    v_logits: torch.Tensor                           # [V, vocab] FP32
    d_hidden: torch.Tensor | None                    # [D, dim] (One-Pass only)
    d_logits: torch.Tensor | None                    # [D, vocab] FP32 (One-Pass only)
    window_kv: dict[int, torch.Tensor]               # layer_id -> [1, V, head_dim]
    node_h_in: dict[int, torch.Tensor]               # ratio=2 kv_src -> [1, V, dim]
    tree_comp_kv: dict[int, torch.Tensor]            # kv_src -> [1, V, head_dim]
    tree_comp_valid: dict[int, torch.Tensor]         # kv_src -> [V] bool (node emitted a compressed slot)
    tree_index_k: dict[int, torch.Tensor]            # kv_src -> [1, V, index_head_dim]
    node_topk: dict[int, torch.Tensor]               # idx_src -> [V, K] (indices into [comm, tree])
    target_taps: torch.Tensor                        # [1, V, len(target_layer_ids) * dim]
    node_topk_score_sorted: dict[int, torch.Tensor] = field(default_factory=dict)  # idx_src -> [V, K] desc score


class IncrementalDSV41Runner:
    """Exact incremental KV-cached prefill, tree verification, and One-Pass `[V|P'|D]` runner.

    Guarantees 100% causal exactness against `DSV41Model.clean_prefix_pass` for arbitrary branching
    trees, ratio-2 gated CSA2 compression across even/odd boundaries, `candidate_source_layer=20`
    block boundaries, Engram n-gram lookback across tree ancestors + committed prefix, mHC
    `hc_mult=4` streams, and One-Pass `pvd_pool_k6` + row-selective MLA LoRA isolation.
    """

    def __init__(self, model: DSV41Model):
        self.model = model
        self.cfg = model.cfg
        self.mesh = model.mesh
        self.device = model.mesh.device

    @torch.no_grad()
    def prefill(self, prompt_ids: Sequence[int]) -> IncrementalCacheState:
        """Run exact causal prefill on `prompt_ids` and initialize incremental KV/CSA2/Engram state."""
        model = self.model
        set_module_lora_enabled(model, False)
        ids_list = [int(t) for t in prompt_ids]
        seqlen = len(ids_list)
        inp = torch.tensor([ids_list], dtype=torch.long, device=self.device)

        engram_hashes = model.engram_hash(inp) if model.engram_hash is not None else None
        h = model.embed(inp).unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        pre_mix = make_identity_pre_mix(1, seqlen, model.hc_mult, self.device)

        final_idx_src = int(self.cfg.index_source_layers[-1]) if self.cfg.index_source_layers else -1
        runtime_state: dict[str, Any] = {
            "compress_kv": {},
            "index_k": {},
            "capture_score_sorted_layer": final_idx_src,
        }
        window_kv: dict[int, torch.Tensor] = {}
        pending_comp_x: dict[int, torch.Tensor | None] = {}
        layer_kv_source: dict[int, int] = {}
        layer_index_source: dict[int, int] = {}
        last_prefix_topk: dict[int, torch.Tensor] = {}
        last_prefix_topk_score_sorted: dict[int, torch.Tensor] = {}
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
                pending_comp_x[i] = h_in[:, -1:, :].clone() if (seqlen % 2 == 1) else None
            h_attn, wkv, p_topk = layer.attn.forward_clean_prefix(h_in, runtime_state)
            h = layer.hc_post(h_attn, residual, attn_post, attn_comb)

            residual = h
            ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(
                h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base
            )
            h_ffn = layer.ffn(layer.ffn_norm(layer.hc_pre(h, attn_pre)))
            h = layer.hc_post(h_ffn, residual, ffn_post, ffn_comb)
            pre_mix = ffn_pre

            window_kv[i] = wkv
            if layer.attn.compress_ratio:
                layer_kv_source[i] = runtime_state["kv_source_id"]
                layer_index_source[i] = runtime_state["index_source_id"]
                if layer.attn.is_index_source and p_topk is not None:
                    last_prefix_topk[i] = p_topk[0, -1:].clone()
                    if i == final_idx_src and "topk_idxs_score_sorted" in runtime_state:
                        last_prefix_topk_score_sorted[i] = runtime_state["topk_idxs_score_sorted"][0, -1:].clone()

        h_out = model.norm(model.layers[-1].hc_pre(h, pre_mix))
        last_logits = model.head(h_out[:, -1:])[0, 0]
        ordered_taps = [taps[i] for i in model.target_layer_ids if i in taps]
        taps_cat = (
            torch.cat(ordered_taps, dim=-1)
            if ordered_taps
            else h_out.new_empty(1, seqlen, 0)
        )
        return IncrementalCacheState(
            committed_tokens=ids_list,
            window_kv=window_kv,
            compress_kv=runtime_state["compress_kv"],
            index_k=runtime_state["index_k"],
            pending_comp_x=pending_comp_x,
            layer_kv_source=layer_kv_source,
            layer_index_source=layer_index_source,
            last_prefix_topk=last_prefix_topk,
            target_taps=taps_cat,
            prefill_last_logits=last_logits,
            last_prefix_topk_score_sorted=last_prefix_topk_score_sorted,
        )

    def _compute_tree_engram_hashes(
        self,
        committed_tokens: Sequence[int],
        tree_tokens: Sequence[int],
        tree_parents: Sequence[int],
        *,
        include_p_prime: bool = False,
        d_len: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute exact per-node Engram n-gram hashes walking tree ancestors into `committed_tokens`."""
        hasher = self.model.engram_hash
        if hasher is None:
            return None, None

        max_ng = hasher.max_ngram_size
        v_len = len(tree_tokens)
        m_len = v_len + (1 if include_p_prime else 0) + d_len
        tmap = hasher.token_map.to(self.device)
        pad_id = int(hasher.pad_id)

        # Build exact [M, max_ng] lookback token table (shift 0 = self, shift 1 = parent, ...).
        raw_table = np.full((m_len, max_ng), -1, dtype=np.int64)
        comm_len = len(committed_tokens)
        for u in range(v_len):
            cur = u
            shift = 0
            while shift < max_ng and cur >= 0:
                raw_table[u, shift] = int(tree_tokens[cur])
                cur = int(tree_parents[cur])
                shift += 1
            comm_ptr = comm_len - 1
            while shift < max_ng and comm_ptr >= 0:
                raw_table[u, shift] = int(committed_tokens[comm_ptr])
                comm_ptr -= 1
                shift += 1

        if include_p_prime:
            raw_table[v_len] = raw_table[0]

        tok_t = torch.from_numpy(raw_table).to(self.device)  # [M, max_ng]
        valid_tok = tok_t >= 0
        comp = torch.where(valid_tok, tmap[tok_t.clamp_min(0)], torch.full_like(tok_t, pad_id))

        # Block any shift after an invalid/out-of-bounds lookback (matches SimpleNgramHasher).
        blocked = torch.zeros(m_len, dtype=torch.bool, device=self.device)
        cols = []
        for s in range(max_ng):
            blocked = blocked | (~valid_tok[:, s])
            cols.append(torch.where(blocked, pad_id, comp[:, s]))
        tok_stack = torch.stack(cols, dim=-1).unsqueeze(0)  # [1, M, max_ng]

        mult = hasher.multipliers.to(self.device)
        primes = hasher.primes.to(self.device)
        offsets = hasher.offsets.to(self.device)
        products = tok_stack.unsqueeze(2) * mult  # [1, M, n_engram_layers, max_ng]
        rolling = products[..., 0]
        hashes = []
        for i in range(1, max_ng):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(torch.remainder(rolling.unsqueeze(-1), primes[:, i - 1]))
        hash_ids = torch.cat(hashes, dim=-1) + offsets  # [1, M, n_engram_layers, n_hash_cols]

        engram_mask = torch.zeros(1, m_len, dtype=torch.bool, device=self.device)
        engram_mask[0, :v_len] = True
        if include_p_prime:
            engram_mask[0, v_len] = True
        return hash_ids, engram_mask

    @staticmethod
    def _build_ancestry_matrix(parents: Sequence[int], device: torch.device) -> torch.Tensor:
        """Build `[V, V]` bool matrix where `anc[u, a] = True` iff `a` is an ancestor of `u` (inclusive)."""
        v_len = len(parents)
        anc = torch.zeros(v_len, v_len, dtype=torch.bool, device=device)
        for u in range(v_len):
            cur = u
            while cur >= 0:
                anc[u, cur] = True
                cur = int(parents[cur])
        return anc

    @torch.no_grad()
    def forward_tree_step(
        self,
        state: IncrementalCacheState,
        tree_tokens: Sequence[int],
        tree_parents: Sequence[int],
        *,
        onepass_draft_embeds: torch.Tensor | None = None,
        onepass_d_positions: Sequence[int] | None = None,
        onepass_d_visible_v: Sequence[int] | None = None,
        onepass_draft_routing_mode: str = "verifier_pool",
        onepass_draft_topk: int = 6,
        onepass_lora_on_anchor: bool = False,
        onepass_d_comp_source_node: int | None = None,
    ) -> StepTrace:
        """Run exact single-pass tree verification (and optional packed One-Pass `[V|P'|D]`).

        When `onepass_draft_embeds is None`: runs `V` verifier rows (`LoRA OFF`, exact `top_k=6`,
        exact Engram, exact tree CSA2/indexer).
        When `onepass_draft_embeds` (`[1, D, dim]`) is provided: runs `W = V + 1 + D` packed rows
        `[V | P' | D]` with `LoRA OFF` + exact `top_k=6` + live Engram on `V` (and `P'`), and
        `LoRA ON` + `engram_mask=False` + `onepass_draft_routing_mode` (`pvd_pool_k6`) on `D`.
        """
        model = self.model
        cfg = self.cfg
        dev = self.device
        start_pos = state.seq_len

        tokens, parents, depths = validate_and_recompute_tree(tree_tokens, tree_parents)
        v_len = len(tokens)
        is_onepass = onepass_draft_embeds is not None
        d_len = int(onepass_draft_embeds.shape[1]) if is_onepass else 0
        m_len = v_len + (1 + d_len if is_onepass else 0)

        # Positions for all M packed rows.
        v_pos_list = [start_pos + d for d in depths]
        if is_onepass:
            if onepass_d_positions is not None:
                d_pos_list = [int(p) for p in onepass_d_positions]
                assert len(d_pos_list) == d_len
            else:
                d_pos_list = [start_pos + 1 + j for j in range(d_len)]
            all_pos_list = v_pos_list + [start_pos] + d_pos_list
        else:
            all_pos_list = v_pos_list
        positions = torch.tensor([all_pos_list], dtype=torch.long, device=dev)  # [1, M]
        v_pos_t = positions[0, :v_len]

        # Build packed embeddings.
        v_ids_t = torch.tensor([tokens], dtype=torch.long, device=dev)
        v_emb = model.embed(v_ids_t)  # [1, V, dim]
        if is_onepass:
            p_emb = v_emb[:, :1, :].clone()
            d_emb = onepass_draft_embeds.to(device=dev, dtype=v_emb.dtype)
            packed_emb = torch.cat((v_emb, p_emb, d_emb), dim=1)  # [1, M, dim]
        else:
            packed_emb = v_emb

        h = packed_emb.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        pre_mix = make_identity_pre_mix(1, m_len, model.hc_mult, dev)

        engram_hashes, engram_mask = self._compute_tree_engram_hashes(
            state.committed_tokens,
            tokens,
            parents,
            include_p_prime=is_onepass,
            d_len=d_len,
        )

        # Ancestry matrix [V, V] and packed block sliding-window attention mask [1, M, M].
        anc = self._build_ancestry_matrix(parents, dev)  # [V, V]
        win = cfg.window_size
        pos_q = positions[0, :, None]  # [M, 1]
        pos_k = positions[0, None, :]  # [1, M]
        in_win_block = pos_k >= (pos_q - win + 1)

        block_mask = torch.zeros(m_len, m_len, dtype=torch.bool, device=dev)
        block_mask[:v_len, :v_len] = anc & in_win_block[:v_len, :v_len]
        if is_onepass:
            block_mask[v_len, v_len] = True  # P' attends only to committed prefix + self
            if onepass_d_visible_v is None:
                vis_v = list(range(v_len))
            else:
                vis_v = [int(i) for i in onepass_d_visible_v]
            if vis_v:
                vis_idx = torch.tensor(vis_v, dtype=torch.long, device=dev)
                block_mask[v_len + 1 :, vis_idx] = in_win_block[v_len + 1 :, vis_idx]
            block_mask[v_len + 1 :, v_len + 1 :] = True  # bidirectional D (never P')
        block_mask = block_mask.unsqueeze(0)  # [1, M, M]

        # Committed prefix sliding-window keys `[max(0, start_pos - win + 1) .. start_pos - 1]`.
        win_start = max(0, start_pos - win + 1)
        comm_win_pos = torch.arange(win_start, start_pos, dtype=torch.long, device=dev)  # [P_win]
        pref_win_mask = (comm_win_pos[None, :] >= (positions[0, :, None] - win + 1)).unsqueeze(0)  # [1, M, P_win]

        # Row-selective masks for LoRA and MoE draft routing.
        if is_onepass:
            set_module_lora_enabled(model, True)
            draft_row_mask = torch.zeros(1, m_len, dtype=torch.bool, device=dev)
            draft_row_mask[0, v_len + 1 :] = True
            lora_row_slice: slice | None = slice(v_len, None) if onepass_lora_on_anchor else slice(v_len + 1, None)
            routing_mode = onepass_draft_routing_mode
            routing_topk: int | None = onepass_draft_topk
        else:
            set_module_lora_enabled(model, False)
            draft_row_mask = None
            lora_row_slice = None
            routing_mode = "none"
            routing_topk = None

        # Per-layer runtime tracking across the 40 backbone layers.
        step_window_kv: dict[int, torch.Tensor] = {}
        step_node_h_in: dict[int, torch.Tensor] = {}
        step_tree_comp_kv: dict[int, torch.Tensor] = {}
        step_tree_comp_valid: dict[int, torch.Tensor] = {}
        step_tree_index_k: dict[int, torch.Tensor] = {}
        step_node_topk: dict[int, torch.Tensor] = {}
        step_node_topk_score_sorted: dict[int, torch.Tensor] = {}
        step_taps: dict[int, torch.Tensor] = {}
        final_idx_src = int(self.cfg.index_source_layers[-1]) if self.cfg.index_source_layers else -1

        cur_kv_src = -1
        cur_topk_full: torch.Tensor | None = None        # [M, K_idx] into [comm_comp, tree_comp]
        cand_keep_by_abs: torch.Tensor | None = None     # [V, max_abs_comp] bool from candidate_source_layer

        for i, layer in enumerate(model.layers):
            if layer.engram is not None and engram_hashes is not None:
                n_eng = v_len + (1 if is_onepass else 0)
                h_eng = layer.engram(
                    h[:, :n_eng],
                    engram_hashes[:, :n_eng, layer.engram.layer_hash_index, :],
                    None,
                )
                h = torch.cat((h_eng, h[:, n_eng:]), dim=1) if n_eng < m_len else h_eng
            if i in model.target_layer_ids:
                step_taps[i] = h[:, :v_len].mean(dim=2)

            residual = h
            attn_pre, attn_post, attn_comb = layer.hc_mixes(
                h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
            )
            h_in = layer.attn_norm(layer.hc_pre(h, pre_mix))

            # --- Exact Tree + One-Pass MLA + CSA2 Attention ---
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
            step_window_kv[i] = blk_kv[:, :v_len]

            pref_kv = state.window_kv[i][:, win_start:start_pos]  # [1, P_win, head_dim]
            kv_parts = [pref_kv, blk_kv]
            mask_parts = [pref_win_mask, block_mask]

            if attn.compress_ratio:
                ratio = attn.compress_ratio
                if attn.is_kv_source:
                    cur_kv_src = i
                    comp = attn.compressor
                    idxer = attn.indexer
                    assert comp is not None and idxer is not None
                    if ratio == 2:
                        step_node_h_in[i] = h_in[:, :v_len].clone()
                    tree_ckv = h_in.new_zeros(1, v_len, attn.head_dim)
                    tree_ik = h_in.new_zeros(1, v_len, idxer.index_head_dim)
                    tree_valid = torch.zeros(v_len, dtype=torch.bool, device=dev)

                    if ratio == 1:
                        latent = comp.norm(comp.wkv(h_in[:, :v_len]))
                        cfreqs = attn.freqs_cis[v_pos_t.clamp(0, attn.freqs_cis.size(0) - 1)]
                        tree_ckv = apply_rotary_emb_outplace(latent, cfreqs, attn.rope_head_dim)
                        k_raw = idxer.k_norm(idxer.wk(latent))
                        tree_ik = apply_rotary_emb_outplace(k_raw, cfreqs, idxer.rope_head_dim)
                        tree_valid.fill_(True)
                    else:
                        # ratio == 2: odd absolute position pairs (parent or pending_comp_x, self) -> RoPE at pos - 1.
                        odd_nodes = [u for u in range(v_len) if v_pos_list[u] % 2 == 1]
                        if odd_nodes:
                            even_list = []
                            odd_list = []
                            cpos_list = []
                            for u in odd_nodes:
                                par = parents[u]
                                if par >= 0:
                                    even_h = h_in[:, par : par + 1, :]
                                else:
                                    pend = state.pending_comp_x.get(i)
                                    if pend is None:
                                        raise RuntimeError(
                                            f"Layer {i} ratio=2 root at odd start_pos={start_pos} missing pending_comp_x"
                                        )
                                    even_h = pend
                                even_list.append(even_h)
                                odd_list.append(h_in[:, u : u + 1, :])
                                cpos_list.append(v_pos_list[u] - 1)
                            # Exact DSV41Compressor.forward_prefix math in FP32!
                            pair_x = torch.stack(
                                (torch.cat(even_list, dim=1), torch.cat(odd_list, dim=1)), dim=2
                            ).float()  # [1, N_odd, 2, dim]
                            kv_p = comp.wkv(pair_x)
                            sc_p = comp.wgate(pair_x)
                            pooled = (kv_p * sc_p.softmax(dim=2)).sum(dim=2)
                            lat = comp.norm(pooled.to(h_in.dtype))  # [1, N_odd, head_dim]
                            cpos_t = torch.tensor(cpos_list, dtype=torch.long, device=dev)
                            cfreqs = attn.freqs_cis[cpos_t.clamp(0, attn.freqs_cis.size(0) - 1)]
                            ckv_odd = apply_rotary_emb_outplace(lat, cfreqs, attn.rope_head_dim)
                            ik_odd = apply_rotary_emb_outplace(
                                idxer.k_norm(idxer.wk(lat)), cfreqs, idxer.rope_head_dim
                            )
                            odd_idx_t = torch.tensor(odd_nodes, dtype=torch.long, device=dev)
                            tree_ckv[0, odd_idx_t] = ckv_odd[0]
                            tree_ik[0, odd_idx_t] = ik_odd[0]
                            tree_valid[odd_idx_t] = True

                    step_tree_comp_kv[i] = tree_ckv
                    step_tree_comp_valid[i] = tree_valid
                    step_tree_index_k[i] = tree_ik

                comm_ckv = state.compress_kv[cur_kv_src]
                comm_ik = state.index_k[cur_kv_src]
                n_comm = comm_ckv.size(1)
                t_ckv = step_tree_comp_kv[cur_kv_src]
                t_valid = step_tree_comp_valid[cur_kv_src]
                t_ik = step_tree_index_k[cur_kv_src]
                all_ckv = torch.cat((comm_ckv, t_ckv), dim=1)  # [1, n_comm + V, head_dim]
                all_ik = torch.cat((comm_ik, t_ik), dim=1)     # [1, n_comm + V, index_head_dim]

                if attn.is_index_source and attn.indexer is not None:
                    idxer = attn.indexer
                    n_total_comp = all_ik.size(1)
                    if n_total_comp == 0:
                        cur_topk_full = torch.empty(m_len, 0, dtype=torch.long, device=dev)
                    else:
                        # Score V rows (exact causal tree indexer) against [comm_ik, t_ik].
                        q_idx = idxer.wq_b(qr[:, :v_len]).unflatten(-1, (idxer.n_local_heads, idxer.index_head_dim))
                        q_idx = apply_rotary_emb_outplace(q_idx, freqs[:, :v_len], idxer.rope_head_dim)
                        w_idx = idxer.weights_proj(h_in[:, :v_len]).float() * (
                            idxer.softmax_scale * (idxer.n_heads**-0.5)
                        )
                        sc = torch.einsum("bshd,btd->bsht", q_idx.float(), all_ik.float())
                        sc = (sc.relu() * w_idx.unsqueeze(-1)).sum(dim=2)  # [1, V, n_comm + V]
                        if idxer.tp_group is not None and dist.is_initialized() and dist.get_world_size(idxer.tp_group) > 1:
                            dist.all_reduce(sc, group=idxer.tp_group)

                        # Build exact causal visibility mask [V, n_comm + V] for verifier nodes.
                        vis_comm = torch.ones(v_len, n_comm, dtype=torch.bool, device=dev)
                        if n_comm > 0:
                            c_len = ((v_pos_t + 1) // ratio).unsqueeze(-1)  # [V, 1]
                            vis_comm = torch.arange(n_comm, device=dev)[None, :] < c_len
                        vis_tree = anc & t_valid[None, :]  # ancestor emitted a completed slot (incl. self)
                        vis_all = torch.cat((vis_comm, vis_tree), dim=-1)  # [V, n_comm + V]
                        sc = sc.masked_fill(~vis_all.unsqueeze(0), float("-inf"))

                        # Assemble exact per-node contiguous causal score vector `[0 .. c_len - 1]` so BOTH
                        # `select_candidate_blocks` AND `topk(sorted=False)` match `clean_prefix_pass` bit-for-bit
                        # even under exact 0.0 ReLU score ties!
                        max_abs_comp = max(((p + 1) // ratio for p in v_pos_list), default=0)
                        k_sel = min(idxer.index_topk, max(max_abs_comp, 1)) if max_abs_comp > 0 else 0
                        v_topk = torch.full((v_len, k_sel), -1, dtype=torch.long, device=dev)
                        v_topk_ss = (
                            torch.full((v_len, k_sel), -1, dtype=torch.long, device=dev)
                            if i == final_idx_src
                            else None
                        )

                        if max_abs_comp > 0:
                            path_sc = torch.full((1, v_len, max_abs_comp), float("-inf"), device=dev)
                            abs_to_full = torch.full((v_len, max_abs_comp), -1, dtype=torch.long, device=dev)
                            if n_comm > 0:
                                path_sc[0, :, :n_comm] = sc[0, :, :n_comm]
                                abs_to_full[:, :n_comm] = torch.arange(n_comm, dtype=torch.long, device=dev)[None, :]
                            for u in range(v_len):
                                for a in range(v_len):
                                    if bool(vis_tree[u, a]):
                                        abs_slot = v_pos_list[a] // ratio
                                        if abs_slot < max_abs_comp:
                                            path_sc[0, u, abs_slot] = sc[0, u, n_comm + a]
                                            abs_to_full[u, abs_slot] = n_comm + a

                            if idxer.is_candidate_source and idxer.candidate_topk_blocks > 0 and idxer.candidate_block_size > 0:
                                c_lens = ((v_pos_t + 1) // ratio).view(1, v_len, 1)
                                cand_keep_by_abs = select_candidate_blocks(
                                    path_sc, c_lens, idxer.candidate_topk_blocks, idxer.candidate_block_size
                                )[0]  # [V, max_abs_comp]
                            elif idxer.uses_candidates and cand_keep_by_abs is not None:
                                keep_w = min(max_abs_comp, cand_keep_by_abs.size(1))
                                path_sc[0, :, :keep_w] = path_sc[0, :, :keep_w].masked_fill(
                                    ~cand_keep_by_abs[:, :keep_w], float("-inf")
                                )

                            for u in range(v_len):
                                c_len_u = (v_pos_list[u] + 1) // ratio
                                if c_len_u <= 0 or k_sel == 0:
                                    continue
                                ku = min(idxer.index_topk, c_len_u)
                                sel_abs = path_sc[0, u, :c_len_u].topk(ku, dim=-1, sorted=False).indices.sort(dim=-1).values
                                sel_val = path_sc[0, u, sel_abs]
                                mapped = torch.where(
                                    torch.isfinite(sel_val),
                                    abs_to_full[u, sel_abs],
                                    torch.full_like(sel_abs, -1),
                                )
                                v_topk[u, :ku] = mapped
                                if v_topk_ss is not None:
                                    ss_vals = torch.where(
                                        torch.isfinite(sel_val), sel_val, torch.full_like(sel_val, float("-inf"))
                                    )
                                    ss_ord = ss_vals.sort(dim=-1, descending=True, stable=True).indices
                                    v_topk_ss[u, :ku] = mapped[ss_ord]

                        step_node_topk[i] = v_topk
                        if v_topk_ss is not None:
                            step_node_topk_score_sorted[i] = v_topk_ss

                        if is_onepass:
                            # P' duplicates V[0]; D rows use committed `last_prefix_topk` (or trusted terminal's topk).
                            p_topk_row = v_topk[:1]  # [1, k_sel]
                            if onepass_d_comp_source_node is not None and 0 <= onepass_d_comp_source_node < v_len:
                                d_row = v_topk[onepass_d_comp_source_node : onepass_d_comp_source_node + 1]
                            else:
                                prev_tk = state.last_prefix_topk.get(i)
                                if prev_tk is not None and prev_tk.numel() > 0:
                                    d_row = prev_tk.to(device=dev, dtype=torch.long).reshape(1, -1)
                                    # Pad or trim to k_sel cleanly.
                                    if d_row.size(1) < k_sel:
                                        d_row = F.pad(d_row, (0, k_sel - d_row.size(1)), value=-1)
                                    else:
                                        d_row = d_row[:, :k_sel]
                                    # Strictly committed indices only (< n_comm).
                                    d_row = torch.where((d_row >= 0) & (d_row < n_comm), d_row, torch.full_like(d_row, -1))
                                else:
                                    d_row = torch.full((1, k_sel), -1, dtype=torch.long, device=dev)
                            cur_topk_full = torch.cat((v_topk, p_topk_row, d_row.expand(d_len, -1)), dim=0)
                        else:
                            cur_topk_full = v_topk

                if cur_topk_full is not None and cur_topk_full.size(1) > 0 and all_ckv.size(1) > 0:
                    # Build exact [1, M, n_total_comp] boolean selection mask over all_ckv (collision-free on -1)!
                    n_total_comp = all_ckv.size(1)
                    comp_cnt = torch.zeros(m_len, n_total_comp, dtype=torch.int32, device=dev)
                    valid_k = (cur_topk_full >= 0) & (cur_topk_full < n_total_comp)
                    safe_k = cur_topk_full.clamp(0, n_total_comp - 1)
                    comp_cnt.scatter_add_(1, safe_k, valid_k.to(torch.int32))
                    comp_mask = comp_cnt > 0
                    kv_parts.append(all_ckv)
                    mask_parts.append(comp_mask.unsqueeze(0))

            full_kv = torch.cat(kv_parts, dim=1)
            full_mask = torch.cat(mask_parts, dim=-1)
            o = dense_masked_attn_with_sink(q, full_kv, attn.attn_sink, full_mask, attn.softmax_scale)
            o = apply_rotary_emb_outplace(o, freqs, attn.rope_head_dim, inverse=True)
            h_attn = attn._project_output(o, lora_row_mask=lora_row_slice)
            h = layer.hc_post(h_attn, residual, attn_post, attn_comb)

            # --- MoE FFN (Exact top_k=6 on V & P', `pvd_pool_k6` on D) ---
            residual = h
            ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(
                h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base
            )
            h_ffn_in = layer.ffn_norm(layer.hc_pre(h, attn_pre))
            h_ffn = layer.ffn(
                h_ffn_in,
                draft_routing_mode=routing_mode,  # type: ignore[arg-type]
                draft_row_mask=draft_row_mask,
                draft_topk=routing_topk,
            )
            h = layer.hc_post(h_ffn, residual, ffn_post, ffn_comb)
            pre_mix = ffn_pre

        h_final = model.norm(model.layers[-1].hc_pre(h, pre_mix))
        v_logits = model.head(h_final[:, :v_len])[0]  # [V, vocab] FP32
        d_hidden = h_final[:, v_len + 1 :] if is_onepass else None
        d_logits = model.head(d_hidden)[0] if (is_onepass and d_hidden is not None) else None

        ordered_taps = [step_taps[i] for i in model.target_layer_ids if i in step_taps]
        taps_cat = (
            torch.cat(ordered_taps, dim=-1)
            if ordered_taps
            else h_final.new_empty(1, v_len, 0)
        )
        return StepTrace(
            tree_tokens=tokens,
            tree_parents=parents,
            tree_depths=depths,
            start_pos=start_pos,
            v_logits=v_logits,
            d_hidden=d_hidden[0] if d_hidden is not None else None,
            d_logits=d_logits,
            window_kv=step_window_kv,
            node_h_in=step_node_h_in,
            tree_comp_kv=step_tree_comp_kv,
            tree_comp_valid=step_tree_comp_valid,
            tree_index_k=step_tree_index_k,
            node_topk=step_node_topk,
            target_taps=taps_cat,
            node_topk_score_sorted=step_node_topk_score_sorted,
        )

    @torch.no_grad()
    def commit_accepted_path(
        self,
        state: IncrementalCacheState,
        trace: StepTrace,
        accepted_nodes: Sequence[int],
    ) -> None:
        """Commit strictly the accepted tree path nodes in depth order into `state` (zero sibling leakage)."""
        if not accepted_nodes:
            return
        dev = self.device
        idx_t = torch.tensor(list(accepted_nodes), dtype=torch.long, device=dev)
        new_tokens = [int(trace.tree_tokens[n]) for n in accepted_nodes]
        old_len = state.seq_len
        new_len = old_len + len(new_tokens)

        # Verify accepted nodes form a contiguous path from start_pos.
        for k, n in enumerate(accepted_nodes):
            if trace.tree_depths[n] != k:
                raise AssertionError(
                    f"Accepted path node {n} at step {k} has depth {trace.tree_depths[n]} != {k}"
                )

        state.committed_tokens.extend(new_tokens)
        for lid, wkv in trace.window_kv.items():
            state.window_kv[lid] = torch.cat((state.window_kv[lid], wkv.index_select(1, idx_t)), dim=1)
        state.target_taps = torch.cat((state.target_taps, trace.target_taps.index_select(1, idx_t)), dim=1)

        # Commit newly completed compressed KV / index K slots & build scratch->committed remap per kv_src.
        remap_by_kv_src: dict[int, tuple[int, dict[int, int]]] = {}
        for kv_src, t_ckv in trace.tree_comp_kv.items():
            ratio = self.cfg.compress_ratios[kv_src]
            old_comm = state.compress_kv[kv_src].size(1)
            t_valid = trace.tree_comp_valid[kv_src]
            emitted_nodes = [int(n) for n in accepted_nodes if bool(t_valid[int(n)])]
            node_to_comm: dict[int, int] = {}
            if emitted_nodes:
                e_idx = torch.tensor(emitted_nodes, dtype=torch.long, device=dev)
                state.compress_kv[kv_src] = torch.cat(
                    (state.compress_kv[kv_src], t_ckv.index_select(1, e_idx)), dim=1
                )
                state.index_k[kv_src] = torch.cat(
                    (state.index_k[kv_src], trace.tree_index_k[kv_src].index_select(1, e_idx)), dim=1
                )
                for off, n in enumerate(emitted_nodes):
                    node_to_comm[n] = old_comm + off
            remap_by_kv_src[kv_src] = (old_comm, node_to_comm)

            if ratio == 2:
                if new_len % 2 == 1:
                    last_node = int(accepted_nodes[-1])
                    state.pending_comp_x[kv_src] = trace.node_h_in[kv_src][:, last_node : last_node + 1, :].clone()
                else:
                    state.pending_comp_x[kv_src] = None

        # Remap `last_prefix_topk` and `last_prefix_topk_score_sorted` from the terminal accepted node into committed slot indices.
        term_node = int(accepted_nodes[-1])
        for idx_src, node_tk in trace.node_topk.items():
            kv_src = state.layer_kv_source[idx_src]
            old_comm, node_to_comm = remap_by_kv_src[kv_src]
            raw_row = node_tk[term_node].tolist()
            remapped = []
            for slot in raw_row:
                if slot < 0:
                    remapped.append(-1)
                elif slot < old_comm:
                    remapped.append(int(slot))
                else:
                    tree_node = int(slot) - old_comm
                    remapped.append(int(node_to_comm.get(tree_node, -1)))
            state.last_prefix_topk[idx_src] = torch.tensor([remapped], dtype=torch.long, device=dev)

        for idx_src, node_tk_ss in trace.node_topk_score_sorted.items():
            kv_src = state.layer_kv_source[idx_src]
            old_comm, node_to_comm = remap_by_kv_src[kv_src]
            raw_row = node_tk_ss[term_node].tolist()
            remapped_ss = []
            for slot in raw_row:
                if slot < 0:
                    remapped_ss.append(-1)
                elif slot < old_comm:
                    remapped_ss.append(int(slot))
                else:
                    tree_node = int(slot) - old_comm
                    remapped_ss.append(int(node_to_comm.get(tree_node, -1)))
            state.last_prefix_topk_score_sorted[idx_src] = torch.tensor([remapped_ss], dtype=torch.long, device=dev)


# ---------------------------------------------------------------------------
# TP Synchronization Helper (Single Leader Per TP Group -> Zero Deadlock)
# ---------------------------------------------------------------------------


def tp_broadcast_obj(mesh: ProcessMesh, obj: Any) -> Any:
    """Broadcast a small Python decision object from `tp_rank == 0` across `mesh.tp_group`."""
    if mesh.tp_size <= 1 or mesh.tp_group is None or not dist.is_initialized():
        return obj
    box = [obj if mesh.is_tp_main else None]
    tp_src = mesh.dp_rank * mesh.tp_size
    dist.broadcast_object_list(box, src=tp_src, group=mesh.tp_group)
    return box[0]


# ---------------------------------------------------------------------------
# Reference Greedy / Coupled AR Generator (for Exactness Verification)
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_ar_reference(
    runner: IncrementalDSV41Runner,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> list[int]:
    """Exact single-token AR generation using the same MurmurHash3 Gumbel-max / greedy sampler."""
    mesh = runner.mesh
    eos_id = runner.cfg.eos_token_id
    state = runner.prefill(prompt_ids)
    generated: list[int] = []

    if mesh.is_tp_main:
        tok = exact_target_gumbel_argmax(
            state.prefill_last_logits,
            temperature=temperature,
            seed=seed,
            next_abs_pos=state.seq_len,
            top_p=top_p,
        )
    else:
        tok = 0
    tok = int(tp_broadcast_obj(mesh, tok))

    while len(generated) < max_new_tokens:
        generated.append(tok)
        if tok == eos_id or len(generated) >= max_new_tokens:
            break
        if state.seq_len + 2 >= runner.cfg.max_seq_len:
            break
        trace = runner.forward_tree_step(state, [tok], [-1])
        runner.commit_accepted_path(state, trace, [0])
        if mesh.is_tp_main:
            tok = exact_target_gumbel_argmax(
                trace.v_logits[0],
                temperature=temperature,
                seed=seed,
                next_abs_pos=state.seq_len,
                top_p=top_p,
            )
        else:
            tok = 0
        tok = int(tp_broadcast_obj(mesh, tok))
    return generated


# ---------------------------------------------------------------------------
# Mode 1: Exact Untouched Stock 1214 DSpark (`mtp.0..2` chain)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_markov_coupled_candidate_lattice(
    model: DSV41Model,
    base_logits: torch.Tensor,
    root_tok: int,
    *,
    num_candidates: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    noise_id: int = -1,
    parent_mix_k: int = 4,
    compute_exact_scores: bool = False,
    score_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Construct Markov-coupled top-K candidate lattice `(d_ids, d_lp, exact_scores)` across TP ranks.

    DeepSeek-V4.1's `mtp.0..2` backbone outputs a residual `base_logits[d]` that combines additively
    with `mtp[-1].markov_head(prev_token)`. This helper runs collectively across TP ranks:
    - Depth `0`: exact `base_logits[0] + markov_head(root_tok)` distribution.
    - Depth `d >= 1`: marginal mixture over the top `parent_mix_k` parents at depth `d - 1`, weighted
      by their depth-`d-1` probabilities so both primary and alternate branches stay inside top-K.
    - When `compute_exact_scores=True`, also returns full-vocab normalized exact conditional
      transition log-probabilities `[depth, sk + 1, sk]` for every parent slot.
    """
    dev = base_logits.device
    depth, vocab = base_logits.shape
    k_eff = min(int(num_candidates), vocab - 1)
    t_norm = float(temperature) if temperature > 0.0 else 1.0
    mtp_last = model.mtp[-1]

    d_ids = torch.empty((depth, k_eff), dtype=torch.long, device=dev)
    d_lp = torch.empty((depth, k_eff), dtype=torch.float32, device=dev)

    # Depth 0: exact conditioning on root_tok.
    root_t = torch.tensor([[int(root_tok)]], dtype=torch.long, device=dev)
    mk0, _ = mtp_last.markov_head(root_t)
    z0 = base_logits[0].float() + mk0[0, 0].float()
    if noise_id >= 0:
        z0[noise_id] = float("-inf")
    lp0 = _apply_top_p_logprobs(z0, temperature=t_norm, top_p=top_p)
    d_lp[0], d_ids[0] = lp0.topk(k_eff, dim=-1)

    # Depths 1..depth-1: probability-weighted mixture over top-M parents from previous depth.
    m_mix = min(int(parent_mix_k), k_eff)
    for d in range(1, depth):
        prev_ids = d_ids[d - 1, :m_mix]
        prev_w = F.softmax(d_lp[d - 1, :m_mix], dim=-1)  # [m_mix]
        mk_m, _ = mtp_last.markov_head(prev_ids.unsqueeze(0))  # [1, m_mix, vocab]
        zm = base_logits[d].float().unsqueeze(0) + mk_m[0].float()
        if noise_id >= 0:
            zm[:, noise_id] = float("-inf")
        pm = torch.softmax(zm / t_norm, dim=-1)
        mix_p = (prev_w.unsqueeze(-1) * pm).sum(dim=0)
        lp_d = torch.log(mix_p.clamp_min(1e-30))
        d_lp[d], d_ids[d] = lp_d.topk(k_eff, dim=-1)

    exact_scores: torch.Tensor | None = None
    if compute_exact_scores:
        sk = min(int(score_k) if score_k is not None else k_eff, k_eff)
        exact_scores = torch.full((depth, sk + 1, sk), float("-inf"), dtype=torch.float32, device=dev)
        exact_scores[0, sk, :] = d_lp[0, :sk]
        for d in range(1, depth):
            p_ids = d_ids[d - 1, :sk]
            mk_p, _ = mtp_last.markov_head(p_ids.unsqueeze(0))  # [1, sk, vocab]
            zp = base_logits[d].float().unsqueeze(0) + mk_p[0].float()
            if noise_id >= 0:
                zp[:, noise_id] = float("-inf")
            row_lp = F.log_softmax(zp / t_norm, dim=-1)
            exact_scores[d, :sk, :] = row_lp.gather(1, d_ids[d, :sk].unsqueeze(0).expand(sk, sk))

    return d_ids, d_lp, exact_scores


def _gather_state_global_kv(
    state: IncrementalCacheState,
    cfg: DSV41Config,
    device: torch.device,
    index_policy: str = "L36_step0",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Gather GlobalKVTap `[1, K, head_dim]` KV + `[1, K]` valid mask under `L36_step0|L36_widen3|L36_widen8`."""
    if not cfg.kv_source_layers or not cfg.index_source_layers:
        return None, None
    kv_src = int(cfg.kv_source_layers[-1])
    idx_src = int(cfg.index_source_layers[-1])
    src_comp = state.compress_kv.get(kv_src)
    if src_comp is None or src_comp.size(1) == 0:
        return None, None

    pol_name, widen_w = parse_global_kv_index_policy(index_policy)
    if pol_name == "L36_step0":
        tk_row = state.last_prefix_topk.get(idx_src)
        if tk_row is None or tk_row.size(-1) == 0:
            return None, None
        sel = tk_row.to(device=device, dtype=torch.long)
    else:
        ss_row = state.last_prefix_topk_score_sorted.get(idx_src)
        if ss_row is None or ss_row.size(-1) == 0:
            ss_row = state.last_prefix_topk.get(idx_src)
        if ss_row is None or ss_row.size(-1) == 0:
            return None, None
        cap = min(512, int(cfg.index_topk))
        comm_t = torch.tensor([src_comp.size(1)], dtype=torch.long, device=device)
        sel = widen_score_sorted_indices(ss_row.to(device=device), comm_t, width=widen_w, cap=cap).long()

    valid_g = (sel >= 0) & (sel < src_comp.size(1))
    safe_g = sel.clamp(0, src_comp.size(1) - 1)
    global_kv = src_comp[0, safe_g]
    return global_kv, valid_g


@torch.no_grad()
def _run_stock_dspark_episode(
    runner: IncrementalDSV41Runner,
    prefill_state: IncrementalCacheState,
    *,
    draft_len: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    collect_tokens: bool = False,
    block_len: int | None = None,
    use_global_kv_tap: bool = False,
    global_kv_index_policy: str = "L36_step0",
) -> dict[str, Any]:
    """Exact DSpark `mtp.0..2` chain (uncoupled Leviathan T>0 / greedy T=0; optional Stage 1 tap/block_len)."""
    model = runner.model
    mesh = runner.mesh
    dev = runner.device
    cfg = runner.cfg
    eos_id = cfg.eos_token_id
    noise_id = cfg.dspark_noise_token_id
    eff_block_len = max(int(block_len) if block_len is not None and block_len > 0 else int(draft_len), int(draft_len))
    has_tap = bool(use_global_kv_tap and model.get_global_kv_tap()[0] is not None)

    state = prefill_state.clone()
    set_module_lora_enabled(model, len(model.lora_modules()) > 0 if use_global_kv_tap else False)

    # Independent RNG for uncoupled draft proposals & rejection sampling (leader-owned, broadcast).
    draft_rng = torch.Generator(device="cpu").manual_seed((seed * 2654435761 + draft_len * 97) & 0x7FFFFFFF)
    rej_rng = torch.Generator(device="cpu").manual_seed((seed * 2246822519 + draft_len * 131) & 0x7FFFFFFF)

    if mesh.is_tp_main:
        root_tok = exact_target_gumbel_argmax(
            state.prefill_last_logits,
            temperature=temperature,
            seed=seed,
            next_abs_pos=state.seq_len,
            top_p=top_p,
        )
    else:
        root_tok = 0
    root_tok = int(tp_broadcast_obj(mesh, root_tok))

    generated: list[int] = []
    rounds = 0
    committed_total = 0

    while len(generated) < max_new_tokens:
        if root_tok == eos_id:
            generated.append(eos_id)
            break
        remaining = max_new_tokens - len(generated)
        if state.seq_len + max(draft_len, eff_block_len) + 2 >= cfg.max_seq_len:
            break

        anchor = state.seq_len
        win_len = min(cfg.window_size, anchor)
        main_win = state.target_taps[:, anchor - win_len : anchor]
        main_pos = torch.arange(anchor - win_len, anchor, dtype=torch.long, device=dev).unsqueeze(0)
        main_valid = torch.ones(1, win_len, dtype=torch.bool, device=dev)

        blk_ids = torch.full((1, eff_block_len), noise_id, dtype=torch.long, device=dev)
        blk_ids[0, 0] = root_tok
        blk_pos = torch.arange(anchor, anchor + eff_block_len, dtype=torch.long, device=dev).unsqueeze(0)
        blk_valid = torch.ones(1, eff_block_len, dtype=torch.bool, device=dev)
        blk_embeds = model.embed(blk_ids)

        global_kv, global_kv_valid = (
            _gather_state_global_kv(state, cfg, dev, index_policy=global_kv_index_policy)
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
        base_logits = model.head(normed_h)[0].float()  # [eff_block_len, vocab]

        # Sequential stock Markov chain (exact match to `dsv41_meta/inference/model.py:1149-1158`).
        chain_tokens = [root_tok]
        draft_probs_list: list[torch.Tensor] = []
        mtp_last = model.mtp[-1]
        for step_i in range(draft_len):
            prev_t = torch.tensor([[chain_tokens[-1]]], dtype=torch.long, device=dev)
            mk_bias, _ = mtp_last.markov_head(prev_t)
            step_logits = base_logits[step_i] + mk_bias[0, 0].float()
            if mesh.is_tp_main:
                if temperature <= 0.0:
                    nxt = int(step_logits.argmax(dim=-1).item())
                else:
                    q_lp = _apply_top_p_logprobs(step_logits, temperature=temperature, top_p=top_p)
                    q_p = torch.exp(q_lp).cpu()
                    q_p = q_p / q_p.sum().clamp_min(1e-30)
                    nxt = int(torch.multinomial(q_p, 1, generator=draft_rng).item())
                    draft_probs_list.append(q_p)
            else:
                nxt = 0
            nxt = int(tp_broadcast_obj(mesh, nxt))
            chain_tokens.append(nxt)

        chain_parents = [-1] + list(range(draft_len))
        trace = runner.forward_tree_step(state, chain_tokens, chain_parents)

        # Exact verification on TP leader (broadcast decision packet to all TP ranks).
        if mesh.is_tp_main:
            v_logits = trace.v_logits.float()  # [draft_len + 1, vocab]
            accepted_nodes = [0]
            bonus = -1
            if temperature <= 0.0:
                for step_i in range(draft_len):
                    target_tok = int(v_logits[step_i].argmax(dim=-1).item())
                    if chain_tokens[step_i + 1] == target_tok:
                        accepted_nodes.append(step_i + 1)
                    else:
                        bonus = target_tok
                        break
                if bonus < 0:
                    bonus = int(v_logits[draft_len].argmax(dim=-1).item())
            else:
                # Standard Leviathan et al. lossless uncoupled rejection sampling.
                for step_i in range(draft_len):
                    p_i = torch.exp(_apply_top_p_logprobs(v_logits[step_i], temperature=temperature, top_p=top_p)).cpu()
                    p_i = p_i / p_i.sum().clamp_min(1e-30)
                    q_i = draft_probs_list[step_i]
                    cand = chain_tokens[step_i + 1]
                    p_val = float(p_i[cand].item())
                    q_val = float(q_i[cand].item())
                    accept_p = min(1.0, p_val / max(q_val, 1e-30))
                    u = float(torch.rand((), generator=rej_rng).item())
                    if u < accept_p:
                        accepted_nodes.append(step_i + 1)
                    else:
                        resid = (p_i - q_i).clamp_min(0.0)
                        r_sum = float(resid.sum().item())
                        if r_sum > 1e-12:
                            resid = resid / r_sum
                            bonus = int(torch.multinomial(resid, 1, generator=rej_rng).item())
                        else:
                            bonus = int(torch.multinomial(p_i, 1, generator=rej_rng).item())
                        break
                if bonus < 0:
                    p_last = torch.exp(
                        _apply_top_p_logprobs(v_logits[draft_len], temperature=temperature, top_p=top_p)
                    ).cpu()
                    p_last = p_last / p_last.sum().clamp_min(1e-30)
                    bonus = int(torch.multinomial(p_last, 1, generator=rej_rng).item())

            comm_toks = [chain_tokens[n] for n in accepted_nodes]
            hit_eos = False
            if eos_id >= 0:
                for idx_c, tok_c in enumerate(comm_toks):
                    if tok_c == eos_id:
                        accepted_nodes = accepted_nodes[: idx_c + 1]
                        comm_toks = comm_toks[: idx_c + 1]
                        hit_eos = True
                        break
            if len(accepted_nodes) > remaining:
                accepted_nodes = accepted_nodes[:remaining]
                comm_toks = comm_toks[:remaining]
            packet = (accepted_nodes, comm_toks, int(bonus), bool(hit_eos))
        else:
            packet = None
        accepted_nodes, comm_toks, bonus, hit_eos = tp_broadcast_obj(mesh, packet)

        runner.commit_accepted_path(state, trace, accepted_nodes)
        rounds += 1
        committed_total += len(comm_toks)
        generated.extend(comm_toks)
        root_tok = bonus
        if hit_eos or len(generated) >= max_new_tokens:
            break

    cost_ms = STOCK_DSPARK_COST_MS.get(draft_len, 7.56)
    res: dict[str, Any] = {
        "rounds": rounds,
        "committed_tokens": committed_total,
        "generated_len": len(generated),
        "total_cost_ms": rounds * cost_ms,
    }
    if collect_tokens:
        res["generated_ids"] = generated
    return res


# ---------------------------------------------------------------------------
# Mode 2: Stage 1 `LocalSpark` (Merged MTP + GlobalKVTap + LiteTree + Carry + Hedge + V*)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_stage1_localspark_episode(
    runner: IncrementalDSV41Runner,
    prefill_state: IncrementalCacheState,
    *,
    tree_head: TreeHead | None,
    embed_full: torch.Tensor | None,
    fixed_v: int | None,
    dynamic_widths: tuple[int, ...] = (4, 8, 16),
    cost_ms_map: dict[int, float] = STAGE1_COST_MS,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    hedge_weight: float,
    hedge_top_p: float,
    carry_topk: int,
    stock_candidates: int,
    seed: int,
    collect_tokens: bool = False,
    block_len: int = 0,
    use_carry: bool = True,
    use_markov_lattice: bool = True,
    global_kv_index_policy: str = "L36_step0",
) -> dict[str, Any]:
    """Run one Stage 1 LocalSpark episode (fixed `V in {4,6,8,16}` or dynamic cost-optimal `V*`)."""
    model = runner.model
    mesh = runner.mesh
    dev = runner.device
    cfg = runner.cfg
    eos_id = cfg.eos_token_id
    noise_id = cfg.dspark_noise_token_id
    has_tap = model.get_global_kv_tap()[0] is not None

    state = prefill_state.clone()
    # Enable LoRA only if model holds unmerged Stage 1 LoRA modules; merged checkpoints have none.
    set_module_lora_enabled(model, len(model.lora_modules()) > 0)

    v_max = int(fixed_v) if fixed_v is not None else max(dynamic_widths)
    if mesh.is_tp_main:
        if block_len > 0:
            draft_block_len = int(block_len)
            lt_depth = int(tree_head.depth) if tree_head is not None else min(max(v_max - 1, 1), draft_block_len)
            if draft_block_len < lt_depth:
                draft_block_len = lt_depth
        else:
            lt_depth = int(tree_head.depth) if tree_head is not None else max(v_max - 1, 1)
            draft_block_len = max(lt_depth, v_max)
        lt_k = int(tree_head.num_candidates) if tree_head is not None else min(20, cfg.vocab_size - 1)
        shape_packet = (int(draft_block_len), int(lt_depth), int(lt_k))
    else:
        shape_packet = None
    # Broadcast tree lattice dimensions from TP leader so all TP ranks execute identical `markov_head` collectives.
    draft_block_len, lt_depth, lt_k = tp_broadcast_obj(mesh, shape_packet)

    if mesh.is_tp_main:
        root_tok = exact_target_gumbel_argmax(
            state.prefill_last_logits,
            temperature=temperature,
            seed=seed,
            next_abs_pos=state.seq_len,
            top_p=top_p,
        )
    else:
        root_tok = 0
    root_tok = int(tp_broadcast_obj(mesh, root_tok))

    carry: tuple[torch.Tensor, torch.Tensor] | None = None
    generated: list[int] = []
    rounds = 0
    committed_total = 0
    total_cost_ms = 0.0
    v_hist: dict[int, int] = {int(v): 0 for v in (dynamic_widths if fixed_v is None else (fixed_v,))}
    conf_sum = 0.0
    conf_cnt = 0

    while len(generated) < max_new_tokens:
        if root_tok == eos_id:
            generated.append(eos_id)
            break
        remaining = max_new_tokens - len(generated)
        if state.seq_len + v_max + 2 >= cfg.max_seq_len:
            break

        anchor = state.seq_len
        win_len = min(cfg.window_size, anchor)
        main_win = state.target_taps[:, anchor - win_len : anchor]
        main_pos = torch.arange(anchor - win_len, anchor, dtype=torch.long, device=dev).unsqueeze(0)
        main_valid = torch.ones(1, win_len, dtype=torch.bool, device=dev)

        # Build soft top-8 Prediction Carry block embeddings.
        if carry is None:
            blk_ids = torch.full((1, draft_block_len), noise_id, dtype=torch.long, device=dev)
            blk_ids[0, 0] = root_tok
            blk_embeds = model.embed(blk_ids)
        else:
            c_ids, c_probs = carry
            c_ids_b = c_ids.unsqueeze(0).to(dev)
            c_probs_b = c_probs.unsqueeze(0).to(dev)
            blk_embeds = model.soft_embed(c_ids_b, c_probs_b)

        blk_pos = torch.arange(anchor, anchor + draft_block_len, dtype=torch.long, device=dev).unsqueeze(0)
        blk_valid = torch.ones(1, draft_block_len, dtype=torch.bool, device=dev)

        global_kv, global_kv_valid = (
            _gather_state_global_kv(state, cfg, dev, index_policy=global_kv_index_policy)
            if has_tap
            else (None, None)
        )

        pre_norm_h, normed_h = model.forward_dspark_mtp(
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
        draft_logits_full = model.head(normed_h)[0].float()  # [draft_block_len, vocab]
        draft_logits_full[:, noise_id] = float("-inf")

        # Diagnostic confidence score from `mtp.2.confidence_head` at row 0.
        root_t = torch.tensor([[root_tok]], dtype=torch.long, device=dev)
        _, mk_emb0 = model.mtp[-1].markov_head(root_t)
        conf0 = float(torch.sigmoid(model.mtp[-1].confidence_head(pre_norm_h[:, :1], mk_emb0)).item())
        conf_sum += conf0
        conf_cnt += 1

        # Build candidate lattice collectively across TP ranks (Markov-coupled when enabled).
        # Broadcast `has_tree_head` so all TP ranks execute identical `markov_head` collectives!
        d_rows = draft_logits_full[:lt_depth]  # [lt_depth, vocab]
        k_eff = min(lt_k, d_rows.shape[-1] - 1)
        exact_mk_scores: torch.Tensor | None = None
        if use_markov_lattice:
            has_tree_head = bool(tp_broadcast_obj(mesh, tree_head is not None and embed_full is not None))
            d_ids_all, d_lp_all_top, exact_mk_scores = build_markov_coupled_candidate_lattice(
                model,
                d_rows,
                root_tok,
                num_candidates=k_eff,
                temperature=temperature,
                top_p=top_p,
                noise_id=noise_id,
                compute_exact_scores=(not has_tree_head),
                score_k=k_eff,
            )
        else:
            d_lp_all_top, d_ids_all = F.log_softmax(d_rows, dim=-1).topk(k_eff, dim=-1)

        # Leader scores candidate lattice with LiteTree (+ optional Markov fusion), applies Gumbel Hedge,
        # builds best-first tree, and selects V* (when dynamic) before broadcasting tree to all TP ranks.
        if mesh.is_tp_main:
            d_lp, d_ids = d_lp_all_top, d_ids_all

            if tree_head is not None and embed_full is not None:
                unhedged_scores, _ = tree_head(
                    d_ids.unsqueeze(0),
                    d_lp.unsqueeze(0),
                    torch.tensor([root_tok], dtype=torch.long, device=dev),
                    embed_full,
                    normed_h[:, :lt_depth],
                )
                unhedged_scores = unhedged_scores[0].float()  # [lt_depth, K+1, K]
            elif exact_mk_scores is not None:
                unhedged_scores = exact_mk_scores.float()
            else:
                unhedged_scores = stock_scores(d_lp.unsqueeze(0), stock_candidates)[0].float()

            if temperature > 0.0 and hedge_weight > 0.0:
                hedged_scores = lh.hedge_scores_torch(
                    unhedged_scores,
                    d_ids,
                    d_lp,
                    seed=seed,
                    root_pos=anchor,
                    w=hedge_weight,
                    top_p=hedge_top_p,
                )
            else:
                hedged_scores = unhedged_scores

            t_toks, t_pars, t_deps = lh.build_best_first_tree(
                hedged_scores, d_ids, seed=root_tok, budget=v_max
            )
            valid_nodes = [u for u in range(v_max) if int(t_toks[u].item()) >= 0]
            full_toks = [int(t_toks[u].item()) for u in valid_nodes]
            full_pars = [int(t_pars[u].item()) for u in valid_nodes]
            full_deps = [int(t_deps[u].item()) for u in valid_nodes]

            if fixed_v is not None:
                v_chosen = int(fixed_v)
            else:
                p_path = compute_unhedged_tree_path_probs(
                    unhedged_scores, d_ids, full_toks, full_pars, full_deps
                )
                v_chosen = select_cost_optimal_width(
                    p_path, full_deps, dynamic_widths, cost_ms_map, remaining
                )

            v_slice = min(v_chosen, len(full_toks))
            tree_packet = (full_toks[:v_slice], full_pars[:v_slice], int(v_chosen))
        else:
            tree_packet = None
        sel_toks, sel_pars, v_chosen = tp_broadcast_obj(mesh, tree_packet)

        trace = runner.forward_tree_step(state, sel_toks, sel_pars)

        if mesh.is_tp_main:
            accepted_nodes, comm_toks, bonus, hit_eos = exact_tree_sample_and_match(
                trace.tree_tokens,
                trace.tree_parents,
                trace.tree_depths,
                trace.v_logits,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                root_pos=anchor,
                eos_id=eos_id,
                max_commit=remaining,
            )
            dec_packet = (accepted_nodes, comm_toks, bonus, hit_eos)
        else:
            dec_packet = None
        accepted_nodes, comm_toks, bonus, hit_eos = tp_broadcast_obj(mesh, dec_packet)

        if use_carry:
            # Update soft top-8 Prediction Carry identically on all ranks (only uses broadcast `accepted_nodes`, `bonus`).
            draft_carry = build_draft_carry_tape(
                draft_logits_full,
                block_len=draft_block_len,
                carry_topk=carry_topk,
                mask_id=noise_id,
                temperature=temperature,
            )
            carry = update_hybrid_tree_carry(
                trace.v_logits,
                trace.tree_parents,
                accepted_nodes,
                bonus,
                draft_carry,
                block_len=draft_block_len,
                carry_topk=carry_topk,
                mask_id=noise_id,
                temperature=temperature,
            )
        else:
            carry = None

        runner.commit_accepted_path(state, trace, accepted_nodes)
        rounds += 1
        committed_total += len(comm_toks)
        total_cost_ms += float(cost_ms_map[v_chosen])
        v_hist[v_chosen] = v_hist.get(v_chosen, 0) + 1
        generated.extend(comm_toks)
        root_tok = bonus
        if hit_eos or len(generated) >= max_new_tokens:
            break

    res = {
        "rounds": rounds,
        "committed_tokens": committed_total,
        "generated_len": len(generated),
        "total_cost_ms": total_cost_ms,
        "v_hist": {str(k): int(v) for k, v in sorted(v_hist.items())},
        "mean_conf0": conf_sum / max(conf_cnt, 1),
    }
    if collect_tokens:
        res["generated_ids"] = generated
    return res


# ---------------------------------------------------------------------------
# Mode 3: Stage 2A `One-Pass SoloSpec` (W=16 [V=8 | P'=1 | D=7], pvd_pool_k6)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_stage2a_onepass_episode(
    runner: IncrementalDSV41Runner,
    prefill_state: IncrementalCacheState,
    *,
    tree_head: TreeHead | None,
    embed_full: torch.Tensor | None,
    shift_mode: str = "rolling",
    v_width: int = 8,
    d_len: int = 7,
    draft_routing_mode: str = "verifier_pool",
    draft_topk: int = 6,
    lora_on_anchor: bool = False,
    predicted_shift_threshold: float = 0.5,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    hedge_weight: float,
    hedge_top_p: float,
    carry_topk: int,
    stock_candidates: int,
    seed: int,
    collect_tokens: bool = False,
) -> dict[str, Any]:
    """Execute `W=16` One-Pass `[V=8 | P'=1 | D=7]` with `pvd_pool_k6` + MurmurHash3 Hedge + S&M.

    Supports both:
      - `rolling`: Exact `qwen_onepass_runtime.py` layout (`D` at `[anchor+1 .. anchor+7]`,
        attending to committed prefix + all `V` + bidirectional `D`; surviving `count = max(0, 7 - committed)`).
      - `predicted_shift`: SoloSpec Arm B layout (`D` at `[anchor+h .. anchor+h+6]` conditioned on
        pre-verification trusted primary chain `trusted[:h]` inside `V`; if verification diverges
        from `trusted[:h]`, `D` is discarded cleanly and the next round executes an honest refresh).
    Every round executes exactly one packed `[V | P' | D]` forward pass and is charged in `rounds`.
    """
    model = runner.model
    mesh = runner.mesh
    dev = runner.device
    cfg = runner.cfg
    eos_id = cfg.eos_token_id
    mask_id = cfg.solospec_mask_token_id

    state = prefill_state.clone()
    if mesh.is_tp_main:
        lt_depth = int(tree_head.depth) if tree_head is not None else d_len
        lt_k = int(tree_head.num_candidates) if tree_head is not None else min(20, cfg.vocab_size - 1)
        shape_packet = (int(lt_depth), int(lt_k))
    else:
        shape_packet = None
    # Broadcast tree lattice dimensions from TP leader so all TP ranks stay synchronized.
    lt_depth, lt_k = tp_broadcast_obj(mesh, shape_packet)

    if mesh.is_tp_main:
        root_tok = exact_target_gumbel_argmax(
            state.prefill_last_logits,
            temperature=temperature,
            seed=seed,
            next_abs_pos=state.seq_len,
            top_p=top_p,
        )
    else:
        root_tok = 0
    root_tok = int(tp_broadcast_obj(mesh, root_tok))

    # Pending tree for the next One-Pass round (cold-start round 0 has only `[root_tok]`).
    pending_tree_toks: list[int] = [root_tok]
    pending_tree_pars: list[int] = [-1]
    pending_p_path: list[float] = [1.0]
    pending_d_carry: tuple[torch.Tensor, torch.Tensor] | None = None

    generated: list[int] = []
    rounds = 0
    committed_total = 0
    refresh_rounds = 0

    while len(generated) < max_new_tokens:
        if root_tok == eos_id:
            generated.append(eos_id)
            break
        remaining = max_new_tokens - len(generated)
        if state.seq_len + v_width + d_len + 2 >= cfg.max_seq_len:
            break

        anchor = state.seq_len
        if len(pending_tree_toks) == 1:
            refresh_rounds += 1

        # Determine `D` row positions, visible `V` columns, and trusted chain pre-verification.
        if shift_mode == "predicted_shift":
            trusted_path = extract_primary_trusted_path(
                pending_tree_pars,
                pending_p_path,
                prob_threshold=predicted_shift_threshold,
                max_len=len(pending_tree_toks),
            )
            h_shift = len(trusted_path)  # 1 <= h_shift <= len(pending_tree_toks)
            d_positions = [anchor + h_shift + j for j in range(d_len)]
            d_visible_v: list[int] | None = trusted_path
            d_comp_src: int | None = trusted_path[-1]
        else:
            trusted_path = [0]
            h_shift = 1
            d_positions = [anchor + 1 + j for j in range(d_len)]
            d_visible_v = None  # all live V rows (matches `build_onepass_pvd_mask` / `qwen_onepass_runtime`)
            d_comp_src = None

        # Build `[1, d_len, dim]` noisy `D` embeddings (soft top-8 carry or MASK=128798).
        if pending_d_carry is None:
            d_mask_ids = torch.full((1, d_len), mask_id, dtype=torch.long, device=dev)
            d_embeds = model.embed(d_mask_ids)
        else:
            c_ids, c_probs = pending_d_carry
            d_embeds = model.soft_embed(c_ids[:d_len].unsqueeze(0).to(dev), c_probs[:d_len].unsqueeze(0).to(dev))

        # Execute ONE packed `W = V_live + 1 + D` (`<= 16`) One-Pass `[V | P' | D]` forward!
        trace = runner.forward_tree_step(
            state,
            pending_tree_toks,
            pending_tree_pars,
            onepass_draft_embeds=d_embeds,
            onepass_d_positions=d_positions,
            onepass_d_visible_v=d_visible_v,
            onepass_draft_routing_mode=draft_routing_mode,
            onepass_draft_topk=draft_topk,
            onepass_lora_on_anchor=lora_on_anchor,
            onepass_d_comp_source_node=d_comp_src,
        )
        assert trace.d_logits is not None and trace.d_hidden is not None

        # Verify `V` with exact full-vocab MurmurHash3 sample-and-match on TP leader.
        if mesh.is_tp_main:
            accepted_nodes, comm_toks, bonus, hit_eos = exact_tree_sample_and_match(
                trace.tree_tokens,
                trace.tree_parents,
                trace.tree_depths,
                trace.v_logits,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                root_pos=anchor,
                eos_id=eos_id,
                max_commit=remaining,
            )
            committed = len(accepted_nodes)
            next_anchor = anchor + committed

            # Determine surviving aligned `D` rows for the next round's `V=8` tree!
            if shift_mode == "predicted_shift":
                prefix_ok = (committed >= h_shift) and (list(accepted_nodes[:h_shift]) == trusted_path)
                # `D[r]` predicted position `anchor + h_shift + r`.
                # Next tree depth 1 needs `next_anchor + 1 = anchor + committed + 1`, so `offset = committed - h_shift + 1`.
                offset = (committed - h_shift + 1) if prefix_ok else d_len
            else:
                # `D[r]` predicted `anchor + 1 + r`; next depth 1 needs `anchor + committed + 1`, so `offset = committed`.
                offset = committed

            surviving = max(0, d_len - offset)
            if surviving > 0 and not hit_eos and (len(generated) + committed) < max_new_tokens:
                live_logits = trace.d_logits[offset : offset + surviving].float()
                live_logits[:, mask_id] = float("-inf")
                live_hidden = trace.d_hidden[offset : offset + surviving]

                # Pad to `lt_depth` cleanly (`-inf` on dead rows so best-first NEVER selects dead rows!).
                k_eff = min(lt_k, live_logits.shape[-1] - 1)
                n_use = min(surviving, lt_depth)
                lp_live = F.log_softmax(live_logits[:n_use], dim=-1)
                top_lp, top_ids = lp_live.topk(k_eff, dim=-1)

                ids_pad = torch.full((lt_depth, k_eff), mask_id, dtype=torch.long, device=dev)
                lp_pad = torch.full((lt_depth, k_eff), -60.0, dtype=torch.float32, device=dev)
                hid_pad = torch.zeros((lt_depth, live_hidden.shape[-1]), dtype=live_hidden.dtype, device=dev)
                ids_pad[:n_use] = top_ids
                lp_pad[:n_use] = top_lp
                hid_pad[:n_use] = live_hidden[:n_use]

                if tree_head is not None and embed_full is not None:
                    unhedged_scores, _ = tree_head(
                        ids_pad.unsqueeze(0),
                        lp_pad.unsqueeze(0),
                        torch.tensor([bonus], dtype=torch.long, device=dev),
                        embed_full,
                        hid_pad.unsqueeze(0),
                    )
                    unhedged_scores = unhedged_scores[0].float()
                else:
                    unhedged_scores = stock_scores(lp_pad.unsqueeze(0), stock_candidates)[0].float()

                # Mask rows >= n_use to -inf so best-first never expands padded positions!
                if n_use < lt_depth:
                    unhedged_scores = unhedged_scores.clone()
                    unhedged_scores[n_use:] = float("-inf")

                if temperature > 0.0 and hedge_weight > 0.0:
                    hedged_scores = lh.hedge_scores_torch(
                        unhedged_scores[:n_use],
                        ids_pad[:n_use],
                        lp_pad[:n_use],
                        seed=seed,
                        root_pos=next_anchor,
                        w=hedge_weight,
                        top_p=hedge_top_p,
                    )
                else:
                    hedged_scores = unhedged_scores[:n_use]

                t_toks, t_pars, t_deps = lh.build_best_first_tree(
                    hedged_scores, ids_pad[:n_use], seed=bonus, budget=v_width
                )
                valid_u = [u for u in range(v_width) if int(t_toks[u].item()) >= 0]
                next_toks = [int(t_toks[u].item()) for u in valid_u]
                next_pars = [int(t_pars[u].item()) for u in valid_u]
                next_deps = [int(t_deps[u].item()) for u in valid_u]
                next_p_path = compute_unhedged_tree_path_probs(
                    unhedged_scores[:n_use], ids_pad[:n_use], next_toks, next_pars, next_deps
                )
            else:
                next_toks = [int(bonus)]
                next_pars = [-1]
                next_p_path = [1.0]

            step_packet = (accepted_nodes, comm_toks, int(bonus), bool(hit_eos), next_toks, next_pars, next_p_path, offset)
        else:
            step_packet = None
        accepted_nodes, comm_toks, bonus, hit_eos, next_toks, next_pars, next_p_path, offset = tp_broadcast_obj(
            mesh, step_packet
        )

        # Build soft top-8 carry for next round's `D` rows (`[d_len, carry_topk]`), aligned to next D positions.
        if shift_mode == "predicted_shift":
            next_trusted = extract_primary_trusted_path(
                next_pars,
                next_p_path,
                prob_threshold=predicted_shift_threshold,
                max_len=len(next_toks),
            )
            next_h = len(next_trusted)
            carry_offset = (offset - 1 + next_h) if offset < d_len else d_len
        else:
            carry_offset = offset
        d_logits_clean = trace.d_logits.float().clone()
        d_logits_clean[:, mask_id] = float("-inf")
        k_c = min(carry_topk, d_logits_clean.shape[-1])
        c_ids = torch.full((d_len, k_c), mask_id, dtype=torch.long, device=dev)
        c_probs = torch.zeros((d_len, k_c), dtype=torch.float32, device=dev)
        c_probs[:, 0] = 1.0
        temp_c = max(float(temperature), 1e-6)
        surv_carry = max(0, d_len - carry_offset)
        if surv_carry > 0:
            rows_c = d_logits_clean[carry_offset : carry_offset + surv_carry]
            tl, ti = rows_c.topk(k_c, dim=-1)
            tp = torch.softmax(tl / temp_c, dim=-1) * (ti != mask_id).float()
            den = tp.sum(dim=-1, keepdim=True)
            ok = den > 1e-12
            tp = torch.where(ok, tp / den.clamp_min(1e-12), torch.zeros_like(tp))
            c_ids[:surv_carry] = torch.where(ok, ti, c_ids[:surv_carry])
            c_probs[:surv_carry] = torch.where(ok, tp, c_probs[:surv_carry])
        pending_d_carry = (c_ids, c_probs)

        runner.commit_accepted_path(state, trace, accepted_nodes)
        rounds += 1
        committed_total += len(comm_toks)
        generated.extend(comm_toks)
        root_tok = bonus
        pending_tree_toks = next_toks
        pending_tree_pars = next_pars
        pending_p_path = next_p_path
        if hit_eos or len(generated) >= max_new_tokens:
            break

    res = {
        "rounds": rounds,
        "committed_tokens": committed_total,
        "generated_len": len(generated),
        "refresh_rounds": refresh_rounds,
    }
    if collect_tokens:
        res["generated_ids"] = generated
    return res


# ---------------------------------------------------------------------------
# Metric Aggregation, DP Gather, JSON Schema, and Side-by-Side Summary Table
# ---------------------------------------------------------------------------


def _aggregate_variant_records(
    variant_name: str,
    records: list[dict[str, Any]],
    *,
    mode: str,
    cost_ms_range: tuple[float, float] | None = None,
    fixed_cost_ms: float | None = None,
) -> dict[str, Any]:
    """Aggregate pooled and per-source acceptance length, histograms, and SM120 projections."""
    total_rounds = sum(int(r["rounds"]) for r in records)
    total_committed = sum(int(r["committed_tokens"]) for r in records)
    total_gen = sum(int(r["generated_len"]) for r in records)
    pooled_tau = total_committed / max(total_rounds, 1)

    by_src_raw: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_src_raw.setdefault(str(r["source_pool"]), []).append(r)

    per_source: dict[str, dict[str, Any]] = {}
    ordered_sources = list(CANONICAL_SOURCES) + sorted(set(by_src_raw.keys()) - set(CANONICAL_SOURCES))
    for src in ordered_sources:
        if src not in by_src_raw:
            continue
        s_recs = by_src_raw[src]
        s_rounds = sum(int(r["rounds"]) for r in s_recs)
        s_comm = sum(int(r["committed_tokens"]) for r in s_recs)
        s_tau = (s_comm / s_rounds) if s_rounds > 0 else None
        entry: dict[str, Any] = {
            "num_prompts": len(s_recs),
            "total_rounds": s_rounds,
            "total_committed_tokens": s_comm,
            "tau": round(s_tau, 4) if s_tau is not None else None,
        }
        if s_rounds > 0 and "total_cost_ms" in s_recs[0]:
            s_cost = sum(float(r["total_cost_ms"]) for r in s_recs)
            entry["mean_cost_ms"] = round(s_cost / s_rounds, 4)
            entry["projected_sm120_tp4_tps"] = round(1000.0 * s_comm / max(s_cost, 1e-9), 2)
        elif s_tau is not None and cost_ms_range is not None:
            lo_ms, hi_ms = cost_ms_range
            entry["projected_sm120_tp4_tps_low"] = round(1000.0 * s_tau / hi_ms, 2)
            entry["projected_sm120_tp4_tps_high"] = round(1000.0 * s_tau / lo_ms, 2)
        per_source[src] = entry

    out: dict[str, Any] = {
        "variant": variant_name,
        "mode": mode,
        "num_prompts": len(records),
        "total_rounds": total_rounds,
        "total_committed_tokens": total_committed,
        "total_generated_tokens": total_gen,
        "pooled_tau": round(pooled_tau, 4),
        "per_source": per_source,
    }

    if records and "total_cost_ms" in records[0]:
        total_cost = sum(float(r["total_cost_ms"]) for r in records)
        mean_cost = total_cost / max(total_rounds, 1)
        out["total_cost_ms"] = round(total_cost, 3)
        out["mean_cost_ms"] = round(mean_cost, 4)
        out["projected_sm120_tp4_tps"] = round(1000.0 * total_committed / max(total_cost, 1e-9), 2)
    elif fixed_cost_ms is not None:
        out["mean_cost_ms"] = round(float(fixed_cost_ms), 4)
        out["projected_sm120_tp4_tps"] = round(1000.0 * pooled_tau / float(fixed_cost_ms), 2)
    elif cost_ms_range is not None:
        lo_ms, hi_ms = cost_ms_range
        mid_ms = 0.5 * (lo_ms + hi_ms)
        out["sm120_ms_per_round_range"] = [lo_ms, hi_ms]
        out["mean_cost_ms"] = round(mid_ms, 4)
        out["projected_sm120_tp4_tps_low"] = round(1000.0 * pooled_tau / hi_ms, 2)
        out["projected_sm120_tp4_tps_high"] = round(1000.0 * pooled_tau / lo_ms, 2)
        out["projected_sm120_tp4_tps"] = round(1000.0 * pooled_tau / mid_ms, 2)

    if records and "v_hist" in records[0]:
        agg_hist: dict[str, int] = {}
        for r in records:
            for k, v in r["v_hist"].items():
                agg_hist[k] = agg_hist.get(k, 0) + int(v)
        tot_h = max(sum(agg_hist.values()), 1)
        out["v_star_histogram"] = {k: agg_hist[k] for k in sorted(agg_hist, key=int)}
        out["v_star_fractions"] = {k: round(agg_hist[k] / tot_h, 4) for k in sorted(agg_hist, key=int)}

    if records and "refresh_rounds" in records[0]:
        tot_ref = sum(int(r["refresh_rounds"]) for r in records)
        out["refresh_rounds"] = tot_ref
        out["refresh_fraction"] = round(tot_ref / max(total_rounds, 1), 4)

    return out


def format_summary_table(report: dict[str, Any]) -> str:
    """Render a crisp side-by-side ASCII summary table for stdout."""
    variants = report["variants"]
    sources_present = [
        s for s in CANONICAL_SOURCES if any(s in v["per_source"] for v in variants.values())
    ]
    extra_sources = sorted(
        {s for v in variants.values() for s in v["per_source"].keys()} - set(CANONICAL_SOURCES)
    )
    cols = sources_present + extra_sources

    headers = ["Variant", "Pooled tau", *cols, "ms/rd", "SM120 TP4 tok/s"]
    rows: list[list[str]] = []
    for name, v in variants.items():
        if "projected_sm120_tp4_tps_low" in v and "projected_sm120_tp4_tps_high" in v:
            tps_str = f"{v['projected_sm120_tp4_tps_low']:.1f}..{v['projected_sm120_tp4_tps_high']:.1f}"
            lo, hi = v["sm120_ms_per_round_range"]
            ms_str = f"{lo:.2f}..{hi:.2f}"
        else:
            tps_str = f"{v.get('projected_sm120_tp4_tps', 0.0):.1f}"
            ms_str = f"{v.get('mean_cost_ms', 0.0):.2f}"
        row = [name, f"{v['pooled_tau']:.3f}"]
        for s in cols:
            if s in v["per_source"] and v["per_source"][s]["tau"] is not None:
                row.append(f"{v['per_source'][s]['tau']:.3f}")
            else:
                row.append("-")
        row.extend([ms_str, tps_str])
        rows.append(row)

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        f"LocalSpark Held-Out AL Evaluation (mode={report['mode']}, T={report['temperature']}, "
        f"top_p={report['top_p']}, prompts={report['num_prompts']}, max_new={report['max_new_tokens']})",
        sep,
        "| " + " | ".join(h.ljust(widths[i]) if i == 0 else h.rjust(widths[i]) for i, h in enumerate(headers)) + " |",
        sep,
    ]
    for r in rows:
        lines.append(
            "| " + " | ".join(r[i].ljust(widths[i]) if i == 0 else r[i].rjust(widths[i]) for i in range(len(headers))) + " |"
        )
    lines.append(sep)

    # Append exact V* histogram summary when present.
    for name, v in variants.items():
        if "v_star_histogram" in v and len(v["v_star_histogram"]) > 1:
            hist_parts = [
                f"V={k}: {cnt} ({100.0 * v['v_star_fractions'][k]:.1f}%)"
                for k, cnt in v["v_star_histogram"].items()
            ]
            lines.append(f"Dynamic V* histogram [{name}]: " + " | ".join(hist_parts))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Unified Evaluation Orchestrator (Reusable Programmatically in Unit Tests)
# ---------------------------------------------------------------------------


@dataclass
class EvalConfig:
    mode: str = "stock_dspark"
    model_dir: str = ""
    prompts_path: str = "/data/dsv41-solospec/prompts/eval_210.jsonl"
    output_json: str | None = None
    tp_size: int = 0  # 0 => auto = WORLD_SIZE
    max_prompts: int = 0
    max_prompt_tokens: int = 0
    max_new_tokens: int = 256
    max_seq_len: int = 8192
    temperature: float = 1.0
    top_p: float = 1.0
    hedge_weight: float = 0.5
    hedge_top_p: float = 0.95
    carry_topk: int = 8
    stock_candidates: int = 6
    seed: int = 20261214
    reencode_prompts: bool = False
    use_native_kernels: bool = True
    device: str | None = None
    # Mode 1 (`stock_dspark`):
    draft_lens: tuple[int, ...] = (5, 7)
    # Mode 2 (`stage1_localspark`):
    mtp_merged: str | None = None
    stage1_dir: str | None = None
    litetree_dir: str | None = None
    markov_fusion: str | None = None
    stage1_widths: tuple[int, ...] = (4, 8, 16)
    stage1_cost_ms: tuple[float, ...] = (5.66, 7.56, 10.95)
    stage1_skip_fixed: bool = False
    stage1_block_len: int = 0
    stage1_use_carry: bool = True
    stage1_eval_chains: tuple[int, ...] = ()
    skip_global_kv_tap: bool = False
    tap_placement: str | None = None
    global_kv_index_policy: str | None = None
    # Mode 3 (`stage2a_onepass`):
    adapter_dir: str | None = None
    lora_target_set: str = "full_mla"
    lora_rank: int = 128
    lora_alpha: float = 256.0
    draft_routing_mode: str = "verifier_pool"
    draft_topk: int = 6
    lora_on_anchor: bool = False
    onepass_shift_modes: tuple[str, ...] = ("rolling", "predicted_shift")
    predicted_shift_threshold: float = 0.5
    collect_tokens: bool = False


def run_evaluation(
    ecfg: EvalConfig,
    *,
    model_override: DSV41Model | None = None,
    prompts_override: list[EvalPrompt] | None = None,
    tree_head_override: TreeHead | None = None,
) -> dict[str, Any]:
    """Execute held-out acceptance-length evaluation across TP2/TP4 (or DP x TP / CPU)."""
    t0 = time.perf_counter()
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    tp_size = ecfg.tp_size if ecfg.tp_size > 0 else world_env

    resolved_tap_placement: str | None = ecfg.tap_placement
    resolved_index_policy: str = ecfg.global_kv_index_policy or "L36_step0"

    if model_override is not None:
        model = model_override
        mesh = model.mesh
        _, _, cur_pl = model.get_global_kv_tap()
        if resolved_tap_placement is None:
            resolved_tap_placement = cur_pl
    else:
        mesh = ProcessMesh.setup(tp_size=tp_size, device_override=ecfg.device)
        mcfg = DSV41Config.from_checkpoint_dir(ecfg.model_dir, max_seq_len=ecfg.max_seq_len)
        if mcfg.solospec_mask_token_id >= mcfg.vocab_size:
            mcfg.solospec_mask_token_id = mcfg.vocab_size - 2
        if mcfg.dspark_noise_token_id >= mcfg.vocab_size:
            mcfg.dspark_noise_token_id = mcfg.vocab_size - 1
        engram_tmap = _build_engram_token_map(Path(ecfg.model_dir), mcfg)

        if ecfg.mode == "stock_dspark":
            model = DSV41Model(
                mcfg,
                mesh,
                build_backbone=True,
                build_mtp=True,
                backbone_lora_targets=None,
                mtp_lora_targets=None,
                enable_global_kv_tap=False,
                use_native_kernels=ecfg.use_native_kernels,
                engram_token_map=engram_tmap,
            )
            load_dsv41_hf_checkpoint(model, ecfg.model_dir, mtp_only=False)
        elif ecfg.mode == "stage1_localspark":
            if ecfg.mtp_merged:
                tap_info = inspect_mtp_merged_v4_metadata(ecfg.mtp_merged)
                mtp_lora_targets = None
            elif ecfg.stage1_dir:
                tap_info = inspect_stage1_dir_v4_metadata(ecfg.stage1_dir)
                mtp_lora_targets = STAGE1_MTP_LORA_TARGETS
            else:
                raise ValueError("stage1_localspark requires --mtp-merged (or --stage1-dir)")
            has_tap = bool(tap_info["has_tap"]) and not bool(ecfg.skip_global_kv_tap)
            tap_h = tap_info["heads"]
            tap_r = tap_info["rank"]
            resolved_tap_placement = ecfg.tap_placement or str(tap_info["placement"])
            resolved_index_policy = ecfg.global_kv_index_policy or str(tap_info["index_policy"])
            if mesh.is_main:
                print(
                    f"[eval_stage1] has_tap={has_tap} (skip={ecfg.skip_global_kv_tap}) "
                    f"placement={resolved_tap_placement} index_policy={resolved_index_policy} "
                    f"heads={tap_h} rank={tap_r}",
                    flush=True,
                )
            ad_r, ad_a = 256, 512.0
            if ecfg.stage1_dir and not ecfg.mtp_merged:
                ad_cfg = json.loads((Path(ecfg.stage1_dir) / "adapter_config.json").read_text(encoding="utf-8"))
                ad_r, ad_a = int(ad_cfg["r"]), float(ad_cfg["lora_alpha"])
            model = DSV41Model(
                mcfg,
                mesh,
                build_backbone=True,
                build_mtp=True,
                backbone_lora_targets=None,
                mtp_lora_targets=mtp_lora_targets,
                lora_rank=ad_r,
                lora_alpha=ad_a,
                enable_global_kv_tap=has_tap,
                global_kv_tap_heads=tap_h,
                global_kv_tap_rank=tap_r,
                global_kv_tap_placement=resolved_tap_placement,  # type: ignore[arg-type]
                use_native_kernels=ecfg.use_native_kernels,
                engram_token_map=engram_tmap,
            )
            load_dsv41_hf_checkpoint(model, ecfg.model_dir, mtp_only=False)
            if ecfg.mtp_merged:
                load_mtp_merged_into_model(
                    model, ecfg.mtp_merged, skip_global_kv_tap=bool(ecfg.skip_global_kv_tap)
                )
            elif ecfg.stage1_dir:
                load_unmerged_stage1_into_model(model, ecfg.stage1_dir)
        elif ecfg.mode == "stage2a_onepass":
            if not ecfg.adapter_dir:
                raise ValueError("stage2a_onepass requires --adapter-dir")
            ad_dir = Path(ecfg.adapter_dir)
            ad_cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
            targets = set(ad_cfg.get("target_modules") or LORA_TARGET_PRESETS[ecfg.lora_target_set])
            r_eff = int(ad_cfg.get("r", ecfg.lora_rank))
            a_eff = float(ad_cfg.get("lora_alpha", ecfg.lora_alpha))
            model = DSV41Model(
                mcfg,
                mesh,
                build_backbone=True,
                build_mtp=False,
                backbone_lora_targets=targets,
                mtp_lora_targets=None,
                lora_rank=r_eff,
                lora_alpha=a_eff,
                use_native_kernels=ecfg.use_native_kernels,
                engram_token_map=engram_tmap,
            )
            load_dsv41_hf_checkpoint(model, ecfg.model_dir, mtp_only=False)
            load_stage2_adapter(model, ad_dir)
        else:
            raise ValueError(f"Unsupported --mode: {ecfg.mode!r}")

    model.eval()
    runner = IncrementalDSV41Runner(model)

    # Load LiteTree head + full target embeddings on TP leader (collective full_weight runs on all TP ranks!).
    tree_head: TreeHead | None = tree_head_override
    embed_full: torch.Tensor | None = None
    if ecfg.mode in ("stage1_localspark", "stage2a_onepass"):
        full_w = model.embed.full_weight()
        if mesh.is_tp_main:
            embed_full = full_w.to(device=mesh.device, dtype=torch.bfloat16)
            if tree_head is None and ecfg.litetree_dir:
                tree_head = load_hyperflare_litetree(
                    ecfg.litetree_dir,
                    markov_fusion_path=ecfg.markov_fusion,
                    device=mesh.device,
                )
        del full_w

    prompts = (
        prompts_override
        if prompts_override is not None
        else load_eval_prompts(
            ecfg.prompts_path,
            model_dir=ecfg.model_dir or None,
            max_prompts=ecfg.max_prompts,
            max_prompt_tokens=ecfg.max_prompt_tokens,
            reencode=ecfg.reencode_prompts,
        )
    )

    # Deterministic DP sharding: each DP replica (TP group) processes `prompts[dp_rank::dp_size]`.
    local_prompts = prompts[mesh.dp_rank :: mesh.dp_size]
    cost_ms_map = {int(v): float(c) for v, c in zip(ecfg.stage1_widths, ecfg.stage1_cost_ms, strict=True)}

    local_variant_records: dict[str, list[dict[str, Any]]] = {}

    for lp_i, pr in enumerate(local_prompts):
        req_seed = int(ecfg.seed) + int(pr.prompt_index) * 100003
        prefill_state = runner.prefill(pr.prompt_ids)

        if ecfg.mode == "stock_dspark":
            for dl in ecfg.draft_lens:
                vname = f"stock_dspark_d{dl}"
                rec = _run_stock_dspark_episode(
                    runner,
                    prefill_state,
                    draft_len=int(dl),
                    max_new_tokens=ecfg.max_new_tokens,
                    temperature=ecfg.temperature,
                    top_p=ecfg.top_p,
                    seed=req_seed,
                    collect_tokens=ecfg.collect_tokens,
                )
                rec.update(
                    {
                        "prompt_index": pr.prompt_index,
                        "source_id": pr.source_id,
                        "source_pool": pr.source_pool,
                    }
                )
                local_variant_records.setdefault(vname, []).append(rec)

        elif ecfg.mode == "stage1_localspark":
            for dl in ecfg.stage1_eval_chains:
                vname = f"stage1_chain_d{dl}"
                rec = _run_stock_dspark_episode(
                    runner,
                    prefill_state,
                    draft_len=int(dl),
                    max_new_tokens=ecfg.max_new_tokens,
                    temperature=ecfg.temperature,
                    top_p=ecfg.top_p,
                    seed=req_seed,
                    collect_tokens=ecfg.collect_tokens,
                    block_len=ecfg.stage1_block_len if ecfg.stage1_block_len > 0 else int(dl),
                    use_global_kv_tap=(not ecfg.skip_global_kv_tap),
                    global_kv_index_policy=resolved_index_policy,
                )
                rec.update(
                    {
                        "prompt_index": pr.prompt_index,
                        "source_id": pr.source_id,
                        "source_pool": pr.source_pool,
                    }
                )
                local_variant_records.setdefault(vname, []).append(rec)

            sweep: list[tuple[str, int | None]] = []
            if not ecfg.stage1_skip_fixed:
                for v in ecfg.stage1_widths:
                    sweep.append((f"stage1_V{v}", int(v)))
            sweep.append(("stage1_dyn_Vstar", None))
            for vname, fv in sweep:
                rec = _run_stage1_localspark_episode(
                    runner,
                    prefill_state,
                    tree_head=tree_head,
                    embed_full=embed_full,
                    fixed_v=fv,
                    dynamic_widths=tuple(int(x) for x in ecfg.stage1_widths),
                    cost_ms_map=cost_ms_map,
                    max_new_tokens=ecfg.max_new_tokens,
                    temperature=ecfg.temperature,
                    top_p=ecfg.top_p,
                    hedge_weight=ecfg.hedge_weight,
                    hedge_top_p=ecfg.hedge_top_p,
                    carry_topk=ecfg.carry_topk,
                    stock_candidates=ecfg.stock_candidates,
                    seed=req_seed,
                    collect_tokens=ecfg.collect_tokens,
                    block_len=ecfg.stage1_block_len,
                    use_carry=ecfg.stage1_use_carry,
                    global_kv_index_policy=resolved_index_policy,
                )
                rec.update(
                    {
                        "prompt_index": pr.prompt_index,
                        "source_id": pr.source_id,
                        "source_pool": pr.source_pool,
                    }
                )
                local_variant_records.setdefault(vname, []).append(rec)

        elif ecfg.mode == "stage2a_onepass":
            for smode in ecfg.onepass_shift_modes:
                vname = f"stage2a_w16_{smode}"
                rec = _run_stage2a_onepass_episode(
                    runner,
                    prefill_state,
                    tree_head=tree_head,
                    embed_full=embed_full,
                    shift_mode=smode,
                    v_width=8,
                    d_len=7,
                    draft_routing_mode=ecfg.draft_routing_mode,
                    draft_topk=ecfg.draft_topk,
                    lora_on_anchor=ecfg.lora_on_anchor,
                    predicted_shift_threshold=ecfg.predicted_shift_threshold,
                    max_new_tokens=ecfg.max_new_tokens,
                    temperature=ecfg.temperature,
                    top_p=ecfg.top_p,
                    hedge_weight=ecfg.hedge_weight,
                    hedge_top_p=ecfg.hedge_top_p,
                    carry_topk=ecfg.carry_topk,
                    stock_candidates=ecfg.stock_candidates,
                    seed=req_seed,
                    collect_tokens=ecfg.collect_tokens,
                )
                rec.update(
                    {
                        "prompt_index": pr.prompt_index,
                        "source_id": pr.source_id,
                        "source_pool": pr.source_pool,
                    }
                )
                local_variant_records.setdefault(vname, []).append(rec)

        if mesh.is_main and ((lp_i + 1) % 10 == 0 or lp_i + 1 == len(local_prompts)):
            elapsed = time.perf_counter() - t0
            print(
                f"[{ecfg.mode}] dp0 progress {lp_i + 1}/{len(local_prompts)} prompts "
                f"(elapsed={elapsed:.1f}s)",
                flush=True,
            )

    # Gather across DP replicas onto DP rank 0 (only TP leaders gather to avoid duplicate records).
    gathered_records: dict[str, list[dict[str, Any]]] = local_variant_records
    if mesh.dp_size > 1 and mesh.dp_group is not None and dist.is_initialized() and mesh.is_tp_main:
        all_dp: list[dict[str, list[dict[str, Any]]]] = [None] * mesh.dp_size  # type: ignore[list-item]
        dist.all_gather_object(all_dp, local_variant_records, group=mesh.dp_group)
        merged: dict[str, list[dict[str, Any]]] = {}
        for part in all_dp:
            for k, recs in part.items():
                merged.setdefault(k, []).extend(recs)
        for k in merged:
            merged[k].sort(key=lambda r: int(r["prompt_index"]))
        gathered_records = merged

    variants_summary: dict[str, Any] = {}
    for vname, recs in gathered_records.items():
        if ecfg.mode == "stage2a_onepass":
            variants_summary[vname] = _aggregate_variant_records(
                vname, recs, mode=ecfg.mode, cost_ms_range=STAGE2A_SM120_MS_RANGE
            )
        else:
            variants_summary[vname] = _aggregate_variant_records(vname, recs, mode=ecfg.mode)

    report: dict[str, Any] = {
        "schema_version": 1,
        "mode": ecfg.mode,
        "model_dir": ecfg.model_dir,
        "prompts_path": ecfg.prompts_path,
        "num_prompts": len(prompts),
        "max_new_tokens": ecfg.max_new_tokens,
        "temperature": ecfg.temperature,
        "top_p": ecfg.top_p,
        "hedge_weight": ecfg.hedge_weight,
        "hedge_top_p": ecfg.hedge_top_p,
        "carry_topk": ecfg.carry_topk,
        "seed": ecfg.seed,
        "topology": {"world_size": mesh.world_size, "dp_size": mesh.dp_size, "tp_size": mesh.tp_size},
        "artifacts": {
            "mtp_merged": ecfg.mtp_merged,
            "stage1_dir": ecfg.stage1_dir,
            "adapter_dir": ecfg.adapter_dir,
            "litetree_dir": ecfg.litetree_dir,
            "markov_fusion": ecfg.markov_fusion,
            "skip_global_kv_tap": bool(ecfg.skip_global_kv_tap),
            "tap_placement": resolved_tap_placement,
            "global_kv_index_policy": resolved_index_policy,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "variants": variants_summary,
    }
    if ecfg.collect_tokens:
        report["per_prompt_records"] = gathered_records

    if mesh.is_main:
        table = format_summary_table(report)
        print("\n" + table + "\n", flush=True)
        if ecfg.output_json:
            out_p = Path(ecfg.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Wrote JSON report to {out_p}", flush=True)

    if dist.is_initialized():
        dist.barrier()
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_int_csv(val: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in val.split(",") if x.strip())


def _parse_float_csv(val: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in val.split(",") if x.strip())


def parse_args(argv: list[str] | None = None) -> EvalConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["stock_dspark", "stage1_localspark", "stage2a_onepass"], required=True)
    ap.add_argument("--model-dir", required=True, help="Frozen DeepSeek-V4.1-Flash-1214 checkpoint directory.")
    ap.add_argument("--prompts", default="/data/dsv41-solospec/prompts/eval_210.jsonl")
    ap.add_argument("--output-json", default=None, help="Destination path for structured JSON report.")
    ap.add_argument("--tp-size", type=int, default=0, help="Tensor-parallel size (0 = auto WORLD_SIZE).")
    ap.add_argument("--max-prompts", type=int, default=0, help="Cap number of prompts (0 = all).")
    ap.add_argument("--max-prompt-tokens", type=int, default=0, help="Optional prompt truncation cap (0 = none).")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0, help="1.0 (default sampling) or 0.0 (greedy proof).")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--hedge-weight", type=float, default=0.5)
    ap.add_argument("--hedge-top-p", type=float, default=0.95)
    ap.add_argument("--carry-topk", type=int, default=8)
    ap.add_argument("--stock-candidates", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--reencode-prompts", action="store_true")
    ap.add_argument("--no-native-kernels", action="store_true")
    ap.add_argument("--device", default=None)
    # Mode 1
    ap.add_argument("--draft-lens", default="5,7", help="Comma-separated chain draft lengths for stock_dspark.")
    # Mode 2
    ap.add_argument("--mtp-merged", default=None, help="Path to mtp_merged.safetensors (or parent dir).")
    ap.add_argument("--stage1-dir", default=None, help="Optional unmerged Stage 1 checkpoint dir.")
    ap.add_argument("--litetree-dir", default=None, help="Path to litetree/ dir or head.safetensors.")
    ap.add_argument("--markov-fusion", default=None, help="Optional litetree/markov_fusion.safetensors path.")
    ap.add_argument("--stage1-widths", default="4,8,16", help="Candidate verification widths for stage1_localspark.")
    ap.add_argument("--stage1-cost-ms", default="5.66,7.56,10.95", help="SM120 round costs (ms) matching widths.")
    ap.add_argument("--stage1-skip-fixed", action="store_true", help="Run only dynamic V* in stage1_localspark.")
    ap.add_argument("--block-len", type=int, default=0, help="Explicit Stage 1 MTP block length (0 = auto).")
    ap.add_argument("--no-carry", action="store_true", help="Disable soft Prediction Carry in stage1_localspark.")
    ap.add_argument(
        "--stage1-eval-chains",
        default="",
        help="Optional comma-separated DSpark chain lengths (e.g. '5,7') to benchmark alongside Stage 1 trees.",
    )
    ap.add_argument(
        "--skip-global-kv-tap",
        action="store_true",
        help="Disable GlobalKVTap during stage1_localspark evaluation (exact no_tap control).",
    )
    ap.add_argument(
        "--tap-placement",
        choices=list(GLOBAL_KV_TAP_PLACEMENTS),
        default=None,
        help="Optional override for GlobalKVTap placement (auto-detected from merge_manifest.json when omitted).",
    )
    ap.add_argument(
        "--global-kv-index-policy",
        choices=list(GLOBAL_KV_TAP_INDEX_POLICIES),
        default=None,
        help="Optional override for GlobalKVTap index policy (auto-detected from merge_manifest.json when omitted).",
    )
    # Mode 3
    ap.add_argument("--adapter-dir", default=None, help="Path to Stage 2A r=128 PEFT adapter directory.")
    ap.add_argument("--lora-target-set", choices=list(LORA_TARGET_PRESETS), default="full_mla")
    ap.add_argument("--lora-rank", type=int, default=128)
    ap.add_argument("--lora-alpha", type=float, default=256.0)
    ap.add_argument(
        "--draft-routing-mode",
        choices=["verifier_pool", "shared_topk", "pvd_truncated", "none"],
        default="verifier_pool",
    )
    ap.add_argument("--draft-topk", type=int, default=6)
    ap.add_argument("--lora-on-anchor", action="store_true")
    ap.add_argument(
        "--onepass-shift-modes",
        default="rolling,predicted_shift",
        help="Comma-separated One-Pass shift modes: rolling, predicted_shift.",
    )
    ap.add_argument("--predicted-shift-threshold", type=float, default=0.5)
    ns = ap.parse_args(argv)
    shift_modes = tuple(x.strip() for x in ns.onepass_shift_modes.split(",") if x.strip())
    for sm in shift_modes:
        if sm not in ("rolling", "predicted_shift"):
            ap.error(f"Invalid --onepass-shift-modes entry: {sm!r}")
    return EvalConfig(
        mode=ns.mode,
        model_dir=ns.model_dir,
        prompts_path=ns.prompts,
        output_json=ns.output_json,
        tp_size=ns.tp_size,
        max_prompts=ns.max_prompts,
        max_prompt_tokens=ns.max_prompt_tokens,
        max_new_tokens=ns.max_new_tokens,
        max_seq_len=ns.max_seq_len,
        temperature=ns.temperature,
        top_p=ns.top_p,
        hedge_weight=ns.hedge_weight,
        hedge_top_p=ns.hedge_top_p,
        carry_topk=ns.carry_topk,
        stock_candidates=ns.stock_candidates,
        seed=ns.seed,
        reencode_prompts=ns.reencode_prompts,
        use_native_kernels=not ns.no_native_kernels,
        device=ns.device,
        draft_lens=_parse_int_csv(ns.draft_lens),
        mtp_merged=ns.mtp_merged,
        stage1_dir=ns.stage1_dir,
        litetree_dir=ns.litetree_dir,
        markov_fusion=ns.markov_fusion,
        stage1_widths=_parse_int_csv(ns.stage1_widths),
        stage1_cost_ms=_parse_float_csv(ns.stage1_cost_ms),
        stage1_skip_fixed=ns.stage1_skip_fixed,
        stage1_block_len=ns.block_len,
        stage1_use_carry=not ns.no_carry,
        stage1_eval_chains=_parse_int_csv(ns.stage1_eval_chains) if ns.stage1_eval_chains.strip() else (),
        skip_global_kv_tap=ns.skip_global_kv_tap,
        tap_placement=ns.tap_placement,
        global_kv_index_policy=ns.global_kv_index_policy,
        adapter_dir=ns.adapter_dir,
        lora_target_set=ns.lora_target_set,
        lora_rank=ns.lora_rank,
        lora_alpha=ns.lora_alpha,
        draft_routing_mode=ns.draft_routing_mode,
        draft_topk=ns.draft_topk,
        lora_on_anchor=ns.lora_on_anchor,
        onepass_shift_modes=shift_modes,
        predicted_shift_threshold=ns.predicted_shift_threshold,
    )


def main(argv: list[str] | None = None) -> None:
    ecfg = parse_args(argv)
    try:
        run_evaluation(ecfg)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
