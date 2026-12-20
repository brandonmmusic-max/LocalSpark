#!/usr/bin/env python3
"""Build a ~150M-token prompt pool for DeepSeek-V4.1-Flash-1214 SoloSpec / DSpark training.

By default the builder reproduces NVIDIA's SoloSpec mixture layout over six prompt pools:

* 4 x 5% Nemotron-Post-Training-Dataset-v2 splits (`math`, `code`, `chat`, `stem`), gated on the
  Hugging Face Hub and stored as Parquet shards.
* 2 x 40% Nemotron-Cascade-2 pools (`cascade2_sft` = non-code SFT prompts, `cascade2_rl` = code/agentic
  RL prompts), public JSONL files with heterogeneous prompt schemas.

Use `--mixture agentic_swe_longctx` to stratify by length up to 65536 tokens and prioritize
multi-turn, tool-use and unified-diff prompts from the same upstream datasets.

Every row is normalized into OpenAI-style `messages` ending on a non-assistant turn, rendered with the
DeepSeek-V4.1 chat template, filtered to `min_prompt_len <= len(prompt_ids) <= max_prompt_len`, assigned a
thinking flag by a deterministic SHA-256 draw over the normalized messages, and deduplicated across all
sources at exact per-source quotas. Output is written as deterministic shuffled JSONL shards plus
`manifest.json`; each record carries `messages`, `prompt_ids`, `prompt_len`, `thinking`,
`reasoning_effort`, `source_pool`, `source_id`, and optional `tools`.

The DeepSeek-V4.1 template inserts `<｜System｜>` (token id 128799, also `dspark_noise_token_id` in
`config.json`) when thinking is enabled. Token id 128799 is intentionally preserved and prompts are
never filtered for containing it.

Run `--check-access` to probe Hugging Face dataset accessibility without downloading full datasets.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import gzip
import hashlib
import heapq
import json
import logging
import math
import os
import random
import re
import time
from array import array
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Recipe and interface constants
# ---------------------------------------------------------------------------

DEFAULT_TOKENIZER_PATH = os.environ.get("LOCALSPARK_BASE_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_THINK_PROB = 0.5
DEFAULT_SEED = 16341

MIN_PROMPT_TOKENS = 8
MIN_COMPLETION_TOKENS = 128
MAX_PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 2048

DEFAULT_TARGET_CONTINUATION_TOKENS = 150_000_000
DEFAULT_AVG_CONTINUATION_TOKENS = 1750.0
DEFAULT_SHARD_SIZE = 10_000

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
THINKING_SYSTEM_TOKEN_ID = 128799  # <｜System｜>; also dspark_noise_token_id in config.json

SUPPORTED_SUFFIXES = (
    ".jsonl",
    ".jsonl.gz",
    ".ndjson",
    ".ndjson.gz",
    ".json",
    ".json.gz",
    ".parquet",
)

_USER_AGENT = "build_solospec_150m_prompts/1.0"
_MISSING = object()

_LEN_BIN_EDGES = (8, 64, 128, 256, 512, 1024, 1536, 2049)
_LEN_BIN_LABELS = (
    "8-63",
    "64-127",
    "128-255",
    "256-511",
    "512-1023",
    "1024-1535",
    "1536-2048",
)

LONGCTX_LENGTH_BUCKETS = ("short_lt_2k", "mid_2k_8k", "long_8k_16k", "long_16k_32k", "long_32k_64k")
LONGCTX_LENGTH_EDGES = (0, 2048, 8192, 16384, 32768, 65536)
DEFAULT_LONGCTX_BUCKET_TARGETS = dict(zip(LONGCTX_LENGTH_BUCKETS, (0.25, 0.25, 0.20, 0.18, 0.12)))

_ROLE_MAP = {
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "function_call": "assistant",
    "tool_call": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
    "function": "tool",
    "tool_response": "tool",
    "tool_result": "tool",
    "observation": "tool",
    "ipython": "tool",
}


# ---------------------------------------------------------------------------
# Mixture specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourcePoolSpec:
    """One prompt pool in the SoloSpec mixture.

    Attributes:
        name: Stable source pool key used in manifests and output records.
        weight: Mixture weight in the recipe; the specs sum to 1.0.
        repo_id: Hugging Face dataset repository id.
        files: Exact relative file paths in the repository.
        glob_pattern: Equivalent repository glob for parity with the YAML recipe.
        file_format: ``"parquet"`` or ``"jsonl"``.
        gated: Whether the Hub repository is gated and requires accepted terms.
        schema_hint: Human-readable summary of the prompt payload location.
    """

    name: str
    weight: float
    repo_id: str
    files: tuple[str, ...]
    glob_pattern: str | None
    file_format: str
    gated: bool
    schema_hint: str


MIXTURE_SPECS: tuple[SourcePoolSpec, ...] = (
    SourcePoolSpec(
        name="v2_math",
        weight=0.05,
        repo_id="nvidia/Nemotron-Post-Training-Dataset-v2",
        files=(
            "data/math-00000-of-00002.parquet",
            "data/math-00001-of-00002.parquet",
        ),
        glob_pattern="data/math-*.parquet",
        file_format="parquet",
        gated=True,
        schema_hint="Parquet rows with `messages` (OpenAI role/content list); 2 shards.",
    ),
    SourcePoolSpec(
        name="v2_code",
        weight=0.05,
        repo_id="nvidia/Nemotron-Post-Training-Dataset-v2",
        files=(
            "data/code-00000-of-00002.parquet",
            "data/code-00001-of-00002.parquet",
        ),
        glob_pattern="data/code-*.parquet",
        file_format="parquet",
        gated=True,
        schema_hint="Parquet rows with `messages` (OpenAI role/content list); 2 shards.",
    ),
    SourcePoolSpec(
        name="v2_chat",
        weight=0.05,
        repo_id="nvidia/Nemotron-Post-Training-Dataset-v2",
        files=tuple(f"data/chat-{i:05d}-of-00012.parquet" for i in range(12)),
        glob_pattern="data/chat-*.parquet",
        file_format="parquet",
        gated=True,
        schema_hint="Parquet rows with `messages` (OpenAI role/content list); 12 shards.",
    ),
    SourcePoolSpec(
        name="v2_stem",
        weight=0.05,
        repo_id="nvidia/Nemotron-Post-Training-Dataset-v2",
        files=(
            "data/stem-00000-of-00002.parquet",
            "data/stem-00001-of-00002.parquet",
        ),
        glob_pattern="data/stem-*.parquet",
        file_format="parquet",
        gated=True,
        schema_hint="Parquet rows with `messages` (OpenAI role/content list); 2 shards.",
    ),
    SourcePoolSpec(
        name="cascade2_sft",
        weight=0.40,
        repo_id="nvidia/Nemotron-Cascade-2-SFT-Data",
        files=(
            "chat/chat_part_1.jsonl",
            "chat/chat_part_2.jsonl",
            "chat/chat_part_3.jsonl",
            "chat/chat_part_4.jsonl",
            "conversational_agent/conversational_agent.jsonl",
            "instruction_following/instruction_following.jsonl",
            "math/math_notool.jsonl",
            "math/math_proof.jsonl",
            "math/math_tool.jsonl",
            "safety/safety.jsonl",
            "science/science.jsonl",
            "swe/swe_agentic.jsonl",
            "swe/swe_agentless.jsonl",
            "terminal_agent/terminal_agent.jsonl",
        ),
        glob_pattern=None,
        file_format="jsonl",
        gated=False,
        schema_hint="14 JSONL files with columns ['domain', 'source', 'messages', 'generator'].",
    ),
    SourcePoolSpec(
        name="cascade2_rl",
        weight=0.40,
        repo_id="nvidia/Nemotron-Cascade-2-RL-data",
        files=(
            "IF-RL/train.jsonl",
            "MOPD/train.jsonl",
            "SWE-RL/train.jsonl",
            "multi-domain-RL/train.jsonl",
        ),
        glob_pattern=None,
        file_format="jsonl",
        gated=False,
        schema_hint=(
            "4 JSONL files; prompts live in responses_create_params['input'], "
            "metadata.problem_statement (SWE-RL), or prompt/question/instruction fallbacks."
        ),
    ),
)

MIXTURE_SPEC_BY_NAME: dict[str, SourcePoolSpec] = {s.name: s for s in MIXTURE_SPECS}
_SFT = MIXTURE_SPEC_BY_NAME["cascade2_sft"]
_RL = MIXTURE_SPEC_BY_NAME["cascade2_rl"]
AGENTIC_SWE_LONGCTX_MIXTURE_SPECS: tuple[SourcePoolSpec, ...] = (
    replace(
        _SFT, name="cascade2_swe_agentic", weight=0.25,
        files=("swe/swe_agentic.jsonl", "swe/swe_agentless.jsonl"),
        schema_hint="SWE agentic and agentless SFT messages.",
    ),
    replace(
        _SFT, name="cascade2_terminal_agent", weight=0.15,
        files=("terminal_agent/terminal_agent.jsonl", "conversational_agent/conversational_agent.jsonl"),
        schema_hint="Terminal and conversational agent SFT messages.",
    ),
    replace(
        _RL, name="cascade2_swe_rl", weight=0.25, files=("SWE-RL/train.jsonl",),
        schema_hint="SWE-RL responses_create_params.input or metadata.problem_statement.",
    ),
    replace(
        _RL, name="cascade2_multi_rl", weight=0.15,
        files=("multi-domain-RL/train.jsonl", "IF-RL/train.jsonl", "MOPD/train.jsonl"),
        schema_hint="Multi-domain RL responses_create_params.input or prompt fields.",
    ),
    replace(MIXTURE_SPEC_BY_NAME["v2_code"], weight=0.10),
    MIXTURE_SPEC_BY_NAME["v2_math"],
    replace(
        _SFT, name="cascade2_sft_general", weight=0.05,
        files=tuple(f for f in _SFT.files if f.startswith(("chat/", "science/", "instruction_following/", "math/"))),
        schema_hint="General chat, science, instruction-following and math SFT messages.",
    ),
)
MIXTURE_PRESETS: dict[str, tuple[SourcePoolSpec, ...]] = {
    "solospec_default": MIXTURE_SPECS,
    "agentic_swe_longctx": AGENTIC_SWE_LONGCTX_MIXTURE_SPECS,
}
# Standalone lookups use the default weight for sources shared by both presets.
_ALL_SPECS_BY_NAME = {s.name: s for s in (*AGENTIC_SWE_LONGCTX_MIXTURE_SPECS, *MIXTURE_SPECS)}
SOURCE_NAME_ALIASES = {
    "cascade2_noncode": "cascade2_sft",
    "cascade2_code": "cascade2_rl",
}

_SKIPPABLE_ACCESS_STATUSES = frozenset({"gated", "unauthorized", "local_unavailable"})


def get_mixture_specs(name: str) -> tuple[SourcePoolSpec, ...]:
    if name not in MIXTURE_PRESETS:
        raise ValueError(f"Unknown mixture {name!r}; expected one of {sorted(MIXTURE_PRESETS)}")
    return MIXTURE_PRESETS[name]


def _prompt_limit(mixture: str, max_prompt_len: int | None) -> int:
    if mixture == "agentic_swe_longctx":
        if max_prompt_len is None:
            return LONGCTX_LENGTH_EDGES[-1]
        if max_prompt_len > LONGCTX_LENGTH_EDGES[-1]:
            raise ValueError("agentic_swe_longctx supports max_prompt_len up to 65536")
    return MAX_PROMPT_TOKENS if max_prompt_len is None else max_prompt_len


# ---------------------------------------------------------------------------
# Errors and small helpers
# ---------------------------------------------------------------------------


class DatasetAccessError(RuntimeError):
    """Raised when a Hugging Face dataset/file is gated, unauthorized, or missing."""

    def __init__(
        self,
        repo_id: str,
        status_code: int | None = None,
        *,
        file: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.status_code = status_code
        self.file = file
        self.detail = detail

        if status_code in (401, 403):
            where = f" (file {file!r})" if file else ""
            msg = (
                f"Dataset {repo_id!r} is gated or requires authentication "
                f"(HTTP {status_code}){where}. "
                f"Accept the dataset gate at https://huggingface.co/datasets/{repo_id} "
                f"with an authenticated Hugging Face account, then run `hf auth login` "
                f"or export HF_TOKEN and retry. To build from the remaining public sources "
                f"with renormalized weights instead, pass --allow-skip-gated."
            )
        elif status_code == 404:
            target = f"{repo_id}/{file}" if file else repo_id
            msg = f"Dataset file not found: {target}"
            if detail:
                msg += f" ({detail})"
        else:
            where = f" file {file!r}" if file else ""
            msg = f"Failed to access dataset {repo_id!r}{where}"
            if status_code is not None:
                msg += f": HTTP {status_code}"
            if detail:
                msg += f" ({detail})"
        super().__init__(msg)


def _is_nonempty(value: Any) -> bool:
    if value is None:
        return False
    return not (isinstance(value, (str, bytes, list, tuple, Mapping)) and len(value) == 0)


def _validate_rank(rank: int, world_size: int) -> None:
    if not isinstance(world_size, int) or world_size < 1:
        raise ValueError(f"world_size must be an integer >= 1, got {world_size!r}")
    if not isinstance(rank, int) or rank < 0 or rank >= world_size:
        raise ValueError(f"rank must satisfy 0 <= rank < world_size, got rank={rank!r}, world_size={world_size!r}")


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out[str(k)] = _json_safe(v)
        return out
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _resolve_hf_token(token: str | None = None) -> str | None:
    """Resolve an OAuth token through huggingface_hub without touching token files directly."""
    if token is not None:
        return token or None
    try:
        from huggingface_hub import get_token  # type: ignore

        tok = get_token()
        if tok:
            return str(tok)
    except (ImportError, OSError, ValueError):
        logger.debug("Hub token lookup unavailable; using environment settings")
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _hf_error_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def _maybe_raise_access_error(exc: Exception, repo_id: str, filename: str | None) -> None:
    status = _hf_error_status(exc)
    name = type(exc).__name__
    if status in (401, 403) or "Gated" in name:
        raise DatasetAccessError(repo_id, status or 403, file=filename, detail=str(exc)) from exc
    if status == 404 or "EntryNotFound" in name or "RepositoryNotFound" in name:
        raise DatasetAccessError(repo_id, 404, file=filename, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Prompt schema normalization
# ---------------------------------------------------------------------------


def _normalize_content(content: Any) -> tuple[str | list[dict[str, Any]] | None, str]:
    """Normalize message content into text or DeepSeek-template content blocks.

    Pure text block lists are collapsed into a single string joined by blank lines, matching the
    template's `joined_text` macro. Image blocks are preserved as separate blocks so the template
    emits the image placeholder without raising. Plain text containing the image placeholder is
    rejected with ``image_token_in_text`` because the DeepSeek template raises on it.
    """
    if content is None:
        return "", ""
    if isinstance(content, str):
        if IMAGE_PLACEHOLDER in content:
            return None, "image_token_in_text"
        return content, ""
    if isinstance(content, Mapping):
        btype = content.get("type")
        if isinstance(btype, str) and btype in ("image", "image_url"):
            return [{"type": "image"}], ""
        if "text" in content and isinstance(content.get("text"), str):
            text = content["text"]
            if IMAGE_PLACEHOLDER in text:
                return None, "image_token_in_text"
            return text, ""
        for key in ("content", "value", "output", "result"):
            if key in content:
                return _normalize_content(content.get(key))
        serialized = json.dumps(_json_safe(content), ensure_ascii=False)
        if IMAGE_PLACEHOLDER in serialized:
            return None, "image_token_in_text"
        return serialized, ""
    if isinstance(content, (list, tuple)):
        blocks: list[dict[str, Any]] = []
        for b in content:
            if b is None:
                continue
            if isinstance(b, str):
                if IMAGE_PLACEHOLDER in b:
                    return None, "image_token_in_text"
                blocks.append({"type": "text", "text": b})
                continue
            if isinstance(b, Mapping):
                btype = b.get("type")
                if isinstance(btype, str) and btype in ("image", "image_url", "input_image"):
                    blocks.append({"type": "image"})
                    continue
                if btype == "tool_result":
                    inner = b.get("content")
                    if inner is None:
                        inner = b.get("output")
                    normalized_inner, err = _normalize_content(inner)
                    if err:
                        return None, err
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": str(b.get("tool_use_id", b.get("call_id", "")) or ""),
                            "content": normalized_inner if normalized_inner is not None else "",
                        }
                    )
                    continue
                if btype in ("text", "input_text", "output_text", "summary_text", None) or "text" in b:
                    text = b.get("text")
                    if text is None:
                        text = b.get("content", "")
                    if not isinstance(text, str):
                        text = str(text)
                    if IMAGE_PLACEHOLDER in text:
                        return None, "image_token_in_text"
                    blocks.append({"type": "text", "text": text})
                    continue
                # Unknown block types are dropped, mirroring the template's joined_text behavior.
                continue
            s = str(b)
            if IMAGE_PLACEHOLDER in s:
                return None, "image_token_in_text"
            blocks.append({"type": "text", "text": s})
        if not blocks:
            return "", ""
        if all(block.get("type") == "text" for block in blocks):
            return "\n\n".join(block["text"] for block in blocks), ""
        return blocks, ""
    s = str(content)
    if IMAGE_PLACEHOLDER in s:
        return None, "image_token_in_text"
    return s, ""


def _invalid_tool_name(name: str) -> bool:
    if not name or not name.strip():
        return True
    count = name.count("::")
    if count == 0:
        return False
    if count > 1:
        return True
    ns, tool = name.split("::", 1)
    return (not ns.strip()) or (not tool.strip())


def _normalize_tool_call(raw_call: Any) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(raw_call, Mapping):
        return None, "invalid_tool_call"
    fn = raw_call.get("function")
    if not isinstance(fn, Mapping):
        if "name" in raw_call:
            fn = raw_call
        else:
            return None, "invalid_tool_call"
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, "invalid_tool_call"
    name = name.strip()
    if _invalid_tool_name(name):
        return None, "invalid_tool_name"

    args = fn.get("arguments")
    if args is None:
        args_dict: dict[str, Any] = {}
    elif isinstance(args, Mapping):
        safe = _json_safe(args)
        if not isinstance(safe, dict):
            return None, "invalid_tool_arguments"
        args_dict = safe
    elif isinstance(args, str):
        text = args.strip()
        if not text:
            args_dict = {}
        else:
            try:
                parsed = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return None, "invalid_tool_arguments"
            if not isinstance(parsed, dict):
                return None, "invalid_tool_arguments"
            safe = _json_safe(parsed)
            if not isinstance(safe, dict):
                return None, "invalid_tool_arguments"
            args_dict = safe
    else:
        return None, "invalid_tool_arguments"

    out: dict[str, Any] = {
        "type": "function",
        "function": {"name": name, "arguments": args_dict},
    }
    cid = raw_call.get("id")
    if cid is None:
        cid = raw_call.get("call_id")
    if cid is not None and str(cid):
        out["id"] = str(cid)
    return out, ""


def _normalize_tool_definition(raw_tool: Any) -> tuple[dict[str, Any] | None, str, bool]:
    """Return (clean_tool_or_none, error_reason, dropped_builtin)."""
    if not isinstance(raw_tool, Mapping):
        return None, "", True

    outer_type = raw_tool.get("type")
    fn_raw = raw_tool.get("function")
    ns_raw = raw_tool.get("namespace")

    if isinstance(fn_raw, Mapping):
        fn = dict(fn_raw)
        if fn.get("namespace") is not None and ns_raw is None:
            ns_raw = fn.get("namespace")
    else:
        if "name" not in raw_tool:
            # Non-function built-in entries (e.g. web search declarations) have no function schema.
            return None, "", True
        fn = dict(raw_tool)
        if fn.get("namespace") is not None and ns_raw is None:
            ns_raw = fn.get("namespace")

    fn.pop("namespace", None)
    fn.pop("type", None)

    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, "invalid_tool_name", False
    name = name.strip()

    ns_name: str | None = None
    ns_desc: str | None = None
    if isinstance(ns_raw, Mapping):
        ns_name_val = ns_raw.get("name")
        if ns_name_val is not None:
            if not isinstance(ns_name_val, str) or not ns_name_val.strip():
                return None, "invalid_tool_name", False
            ns_name = ns_name_val.strip()
        ns_desc_val = ns_raw.get("description")
        if isinstance(ns_desc_val, str) and ns_desc_val.strip():
            ns_desc = ns_desc_val.strip()
    elif ns_raw is not None:
        if not isinstance(ns_raw, str) or not ns_raw.strip():
            return None, "invalid_tool_name", False
        ns_name = ns_raw.strip()

    if ns_name is not None and "::" in ns_name:
        return None, "invalid_tool_name", False
    count = name.count("::")
    if count > 1:
        return None, "invalid_tool_name", False
    if count == 1:
        prefix, rest = name.split("::", 1)
        if not prefix.strip() or not rest.strip():
            return None, "invalid_tool_name", False
        if ns_name is not None and ns_name != prefix.strip():
            return None, "invalid_tool_name", False

    fn["name"] = name
    if ns_desc is not None:
        base_desc = fn.get("description")
        if isinstance(base_desc, str) and base_desc.strip():
            fn["description"] = f"{ns_desc}\n{base_desc}"
        else:
            fn["description"] = ns_desc

    fn_clean = _json_safe(fn)
    if not isinstance(fn_clean, dict):
        return None, "invalid_tool_definition", False

    tool_type = outer_type if isinstance(outer_type, str) and outer_type else "function"
    out: dict[str, Any] = {"type": tool_type, "function": fn_clean}
    if ns_name is not None:
        out["namespace"] = ns_name
    return out, "", False


def _normalize_tools(raw_tools: Any) -> tuple[list[dict[str, Any]] | None, str]:
    if raw_tools is None:
        return None, ""
    raw_list: list[Any]
    if isinstance(raw_tools, Mapping):
        if "function" in raw_tools or "name" in raw_tools or "type" in raw_tools:
            raw_list = [raw_tools]
        else:
            raw_list = []
            for k, v in raw_tools.items():
                if isinstance(v, Mapping):
                    item = dict(v)
                    item.setdefault("name", str(k))
                    raw_list.append(item)
    elif isinstance(raw_tools, (list, tuple)):
        raw_list = list(raw_tools)
    else:
        # Malformed optional tools declaration; the prompt can still be rendered without it.
        return None, ""

    out: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str]] = set()
    for raw_tool in raw_list:
        clean, err, dropped = _normalize_tool_definition(raw_tool)
        if err:
            return None, err
        if dropped or clean is None:
            continue
        fn_name = clean["function"].get("name")
        key = (clean.get("namespace"), fn_name if isinstance(fn_name, str) else None)
        if key in seen:
            continue
        seen.add(key)
        out.append(clean)
    return (out or None), ""


def _normalize_message(msg: Any) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(msg, Mapping):
        return None, "invalid_role"
    raw_role = msg.get("role")
    if raw_role is None and "from" in msg:
        raw_role = msg.get("from")
    if raw_role is None and "speaker" in msg:
        raw_role = msg.get("speaker")
    if not isinstance(raw_role, str):
        return None, "invalid_role"
    role = _ROLE_MAP.get(raw_role.strip().lower())
    if role is None:
        return None, "invalid_role"

    content = msg.get("content")
    blocks = msg.get("content_blocks")
    if (role == "user" and blocks is not None) or (role == "tool" and blocks and not isinstance(content, str)):
        content = blocks
    if content is None and "value" in msg:
        content = msg.get("value")
    if content is None and isinstance(msg.get("text"), str):
        content = msg.get("text")

    raw_tool_calls: list[Any] = []
    if role == "assistant":
        tc = msg.get("tool_calls")
        if isinstance(tc, (list, tuple)):
            raw_tool_calls.extend(tc)
        fc = msg.get("function_call")
        if isinstance(fc, Mapping):
            raw_tool_calls.append({"type": "function", "function": fc})
        if isinstance(content, (list, tuple)):
            kept_blocks: list[Any] = []
            for b in content:
                if isinstance(b, Mapping) and b.get("type") in ("tool_use", "tool_call"):
                    raw_tool_calls.append(
                        {
                            "type": "function",
                            "id": b.get("id"),
                            "function": {
                                "name": b.get("name"),
                                "arguments": b.get("input", b.get("arguments")),
                            },
                        }
                    )
                else:
                    kept_blocks.append(b)
            content = kept_blocks
        if content is None and raw_tool_calls:
            content = ""
    elif role == "tool" and content is None:
        content = ""

    norm_content, err = _normalize_content(content)
    if err:
        return None, err

    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("thinking")
    if reasoning is not None:
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        if IMAGE_PLACEHOLDER in reasoning:
            return None, "image_token_in_text"
        if not reasoning:
            reasoning = None

    out: dict[str, Any] = {"role": role, "content": norm_content if norm_content is not None else ""}
    if role == "tool":
        tcid = msg.get("tool_call_id")
        if tcid is None:
            tcid = msg.get("call_id")
        out["tool_call_id"] = str(tcid) if tcid is not None else ""
    if reasoning is not None:
        out["reasoning_content"] = reasoning
    if raw_tool_calls:
        calls: list[dict[str, Any]] = []
        for raw_call in raw_tool_calls:
            clean_call, cerr = _normalize_tool_call(raw_call)
            if cerr:
                return None, cerr
            if clean_call is not None:
                calls.append(clean_call)
        if calls:
            out["tool_calls"] = calls
    name = msg.get("name")
    if role in ("tool", "user") and isinstance(name, str) and name.strip():
        out["name"] = name.strip()
    return out, ""


def _parse_messages_any(raw: Any) -> list[dict[str, Any]] | None:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            return None
    if isinstance(raw, Mapping):
        if "role" in raw or "from" in raw or "content" in raw or "value" in raw:
            return [dict(raw)]
        if isinstance(raw.get("messages"), (list, tuple)):
            return _parse_messages_any(raw.get("messages"))
        if isinstance(raw.get("conversations"), (list, tuple)):
            return _parse_messages_any(raw.get("conversations"))
        return None
    if isinstance(raw, (list, tuple)):
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, Mapping):
                out.append(dict(item))
            elif isinstance(item, str) and item.strip():
                out.append({"role": "user", "content": item})
        return out if out else None
    return None


def _parse_responses_input(raw_input: Any) -> list[dict[str, Any]]:
    """Convert an OpenAI Responses API ``input`` payload into raw chat message dicts."""
    if raw_input is None:
        return []
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}] if raw_input.strip() else []
    if isinstance(raw_input, Mapping):
        items: list[Any] = [raw_input]
    elif isinstance(raw_input, (list, tuple)):
        items = list(raw_input)
    else:
        return []

    out: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            if item.strip():
                out.append({"role": "user", "content": item})
            continue
        if not isinstance(item, Mapping):
            continue
        itype = item.get("type")
        role = item.get("role")
        if itype in (None, "message"):
            if role is None and "content" not in item and "text" in item:
                out.append({"role": "user", "content": item.get("text", "")})
            else:
                msg_role = role if isinstance(role, str) else "user"
                content = item.get("content")
                if content is None and "text" in item:
                    content = item.get("text")
                msg: dict[str, Any] = {"role": msg_role, "content": content}
                for key in ("tool_calls", "tool_call_id", "name"):
                    if key in item:
                        msg[key] = item[key]
                out.append(msg)
        elif itype in ("input_text", "text", "output_text"):
            text = item.get("text")
            if text is None:
                text = item.get("content", "")
            if role is None:
                role = "assistant" if itype == "output_text" else "user"
            out.append({"role": role, "content": text})
        elif itype in ("function_call", "tool_call"):
            fn = item.get("function") if isinstance(item.get("function"), Mapping) else item
            call: dict[str, Any] = {
                "type": "function",
                "function": {
                    "name": fn.get("name", item.get("name")),
                    "arguments": fn.get("arguments", item.get("arguments", item.get("input"))),
                },
            }
            cid = item.get("call_id", item.get("id"))
            if cid is not None:
                call["id"] = cid
            out.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif itype in ("function_call_output", "tool_result", "computer_call_output"):
            content = item.get("output")
            if content is None:
                content = item.get("content")
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id", item.get("tool_use_id", "")),
                    "content": content,
                }
            )
        elif itype in ("reasoning", "item_reference"):
            continue
        elif "role" in item and "content" in item:
            out.append({"role": item.get("role"), "content": item.get("content")})
        elif "text" in item:
            out.append({"role": "user", "content": item.get("text")})
    return out


def _problem_text_available(meta: Mapping[str, Any]) -> bool:
    for key in ("problem_statement", "hints_text"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return True
    return False


def _format_problem_statement(meta: Mapping[str, Any]) -> str:
    ps_raw = meta.get("problem_statement")
    hints_raw = meta.get("hints_text")
    repo_raw = meta.get("repo")
    inst_raw = meta.get("instance_id")

    ps = ps_raw.strip() if isinstance(ps_raw, str) else ""
    hints = hints_raw.strip() if isinstance(hints_raw, str) else ""
    repo = repo_raw.strip() if isinstance(repo_raw, str) else ""
    instance = str(inst_raw).strip() if inst_raw is not None else ""

    parts: list[str] = []
    if ps:
        parts.append(ps)
    if repo:
        parts.append(f"Repository: {repo}")
    if instance:
        parts.append(f"Instance ID: {instance}")
    if hints:
        parts.append(f"Hints:\n{hints}")
    return "\n\n".join(parts).strip()


def _coerce_prompt_value(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [{"role": "user", "content": value}] if value.strip() else None
    if isinstance(value, Mapping):
        for key in ("messages", "conversations"):
            nested = value.get(key)
            if isinstance(nested, (list, tuple)) and nested:
                parsed = _parse_messages_any(nested)
                if parsed:
                    return parsed
        if "role" in value and ("content" in value or "value" in value):
            return [dict(value)]
        if isinstance(value.get("content"), str):
            return [{"role": "user", "content": value["content"]}]
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        if all(isinstance(x, str) for x in value):
            parts = [x for x in value if x.strip()]
            return [{"role": "user", "content": "\n\n".join(parts)}] if parts else None
        return _parse_messages_any(value)
    return None


def _has_message_content(msg: Mapping[str, Any]) -> bool:
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return True
    if isinstance(content, list) and content:
        return True
    if msg.get("tool_calls"):
        return True
    return bool(msg.get("reasoning_content"))


def _extract_prompt_messages_impl(record: Any) -> tuple[tuple[list[dict[str, Any]], list[dict[str, Any]] | None] | None, str]:
    if not isinstance(record, Mapping):
        return None, "not_a_dict"

    raw_messages: list[dict[str, Any]] | None = None
    raw_tools = record.get("tools")
    if raw_tools is None:
        raw_tools = record.get("functions")

    # 1. OpenAI-style `messages`, including ShareGPT rows whose items use from/value.
    if _is_nonempty(record.get("messages")):
        parsed = _parse_messages_any(record.get("messages"))
        if parsed is None:
            return None, "no_message_schema"
        raw_messages = parsed

    # 2. ShareGPT-style `conversations`.
    if raw_messages is None and _is_nonempty(record.get("conversations")):
        parsed = _parse_messages_any(record.get("conversations"))
        if parsed is None:
            return None, "no_message_schema"
        raw_messages = parsed

    # 3. OpenAI Responses API payload.
    params = record.get("responses_create_params")
    if raw_messages is None and isinstance(params, Mapping):
        params_tools = params.get("tools") if params.get("tools") is not None else raw_tools
        parsed = _parse_responses_input(params.get("input"))
        if parsed:
            instructions = params.get("instructions")
            if isinstance(instructions, str) and instructions.strip():
                raw_messages = [{"role": "system", "content": instructions}] + parsed
            else:
                raw_messages = parsed
            raw_tools = params_tools
        else:
            meta = params.get("metadata")
            if isinstance(meta, Mapping) and _problem_text_available(meta):
                text = _format_problem_statement(meta)
                if text:
                    raw_messages = [{"role": "user", "content": text}]
                    raw_tools = params_tools

    # 4. Top-level problem_statement / metadata (SWE-style rows).
    if raw_messages is None:
        meta: dict[str, Any] = {}
        rec_meta = record.get("metadata")
        for key in ("problem_statement", "hints_text", "repo", "instance_id"):
            value = record.get(key)
            if value is None and isinstance(rec_meta, Mapping):
                value = rec_meta.get(key)
            meta[key] = value
        if _problem_text_available(meta):
            text = _format_problem_statement(meta)
            if text:
                raw_messages = [{"role": "user", "content": text}]

    # 5. Top-level prompt / question / instruction (+ optional input).
    if raw_messages is None:
        raw_messages = _coerce_prompt_value(record.get("prompt"))
    if raw_messages is None:
        raw_messages = _coerce_prompt_value(record.get("question"))
    if raw_messages is None:
        instruction = record.get("instruction")
        if isinstance(instruction, str) and instruction.strip():
            extra = record.get("input")
            if isinstance(extra, str) and extra.strip():
                content = f"{instruction.rstrip()}\n\n{extra.lstrip()}"
            else:
                content = instruction
            raw_messages = [{"role": "user", "content": content}]
    if raw_messages is None:
        raw_messages = _coerce_prompt_value(record.get("input"))

    if not raw_messages:
        return None, "no_message_schema"

    normalized: list[dict[str, Any]] = []
    for raw_msg in raw_messages:
        norm_msg, err = _normalize_message(raw_msg)
        if err:
            return None, err
        if norm_msg is not None:
            normalized.append(norm_msg)

    if not normalized:
        return None, "empty_messages"

    # Strip every trailing assistant turn so generation starts at a non-assistant position.
    while normalized and normalized[-1]["role"] == "assistant":
        normalized.pop()

    if not normalized:
        return None, "no_user_turn"
    if not any(m["role"] == "user" for m in normalized):
        return None, "no_user_turn"
    if not any(m["role"] in ("user", "tool") and _has_message_content(m) for m in normalized):
        return None, "empty_content"

    tools_out, tool_err = _normalize_tools(raw_tools)
    if tool_err:
        return None, tool_err

    return (normalized, tools_out), ""


def extract_prompt_messages(record: dict) -> tuple[list[dict], list[dict] | None] | None:
    """Extract normalized ``(messages, tools_or_none)`` from any supported prompt schema.

    Supported input layouts:
      * ``messages`` in OpenAI format (or ShareGPT from/value entries).
      * ``conversations`` in ShareGPT or OpenAI format.
      * ``responses_create_params`` with an ``input`` list of messages/blocks, optional
        ``instructions``, and optional ``tools``; when ``input`` is empty, ``metadata`` with
        ``problem_statement`` / ``hints_text`` / ``repo`` / ``instance_id`` is formatted as a
        single user message (SWE-RL rows).
      * Top-level ``problem_statement``, ``prompt``, ``question``, ``instruction`` (+ ``input``),
        or ``input``.

    Trailing assistant turns are stripped. Rows are rejected (return ``None``) when they contain no
    user turn, no prompt content, the ``<｜deepseek_image｜>`` placeholder in plain text/reasoning,
    or tool calls whose JSON arguments cannot be converted into dicts and whose names are invalid
    for the DeepSeek template.
    """
    result, _ = _extract_prompt_messages_impl(record)
    return result


# ---------------------------------------------------------------------------
# Thinking draw, deduplication key, prompt rendering
# ---------------------------------------------------------------------------


def deterministic_thinking_draw(messages: list[dict], think_prob: float = 0.5) -> bool:
    """Deterministic thinking draw matching Model-Optimizer's ``_thinks``.

    Computes ``sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False))`` and compares the
    first 64 bits interpreted as a uniform fraction in ``[0, 1)`` against ``think_prob``.
    """
    if think_prob <= 0.0:
        return False
    if think_prob >= 1.0:
        return True
    payload = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / 2**64
    return fraction < think_prob


def _content_text_for_dedup(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif btype in ("image", "image_url"):
                    parts.append(IMAGE_PLACEHOLDER)
                elif isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "\n\n".join(parts)
    if isinstance(content, Mapping):
        text = content.get("text")
        return str(text) if text is not None else ""
    return str(content)


def prompt_dedup_key(messages: list[dict]) -> str:
    """Canonical SHA-256 key over normalized ``(role, stripped_content)`` pairs.

    The digest input is
    ``json.dumps([[role, content_text.strip()], ...], ensure_ascii=False,
    separators=(",", ":"))`` encoded as UTF-8.
    """
    pairs: list[list[str]] = []
    for msg in messages:
        role = str(msg.get("role", ""))
        content = _content_text_for_dedup(msg.get("content", ""))
        pairs.append([role, content.strip()])
    payload = json.dumps(pairs, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _get_chat_template_text(tokenizer: Any) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        return ""
    if isinstance(template, str):
        return template
    if isinstance(template, Mapping):
        parts: list[str] = []
        for value in template.values():
            if isinstance(value, str):
                parts.append(value)
            elif isinstance(value, Mapping):
                for inner in value.values():
                    if isinstance(inner, str):
                        parts.append(inner)
        return "\n".join(parts)
    if isinstance(template, (list, tuple)):
        return "\n".join(x for x in template if isinstance(x, str))
    return ""


def _coerce_ids(obj: Any) -> list[int] | None:
    if obj is None or isinstance(obj, (str, bytes)):
        return None
    if hasattr(obj, "tolist"):
        try:
            obj = obj.tolist()
        except (TypeError, ValueError, RuntimeError):
            return None
    if not isinstance(obj, (list, tuple)):
        return None
    while len(obj) == 1 and isinstance(obj[0], (list, tuple)):
        obj = obj[0]
    ids: list[int] = []
    for x in obj:
        if isinstance(x, (list, tuple)):
            sub = _coerce_ids(x)
            if sub is None:
                return None
            ids.extend(sub)
        elif isinstance(x, (str, bytes)) or x is None:
            return None
        elif type(x) is int:
            ids.append(x)
        else:
            try:
                ids.append(int(x))
            except (TypeError, ValueError):
                return None
    return ids


def _extract_input_ids_from_output(tokenizer: Any, out: Any) -> list[int] | None:
    if out is None:
        return None
    if isinstance(out, str):
        if hasattr(tokenizer, "encode"):
            try:
                encoded = tokenizer.encode(out, add_special_tokens=False)
            except Exception:
                logger.debug("Tokenizer rejected rendered prompt", exc_info=True)
                return None
            return _coerce_ids(encoded)
        return None
    if isinstance(out, Mapping):
        ids = out.get("input_ids")
        if ids is None:
            ids = out.get("ids")
        return _coerce_ids(ids)
    if hasattr(out, "input_ids"):
        return _coerce_ids(out.input_ids)
    return _coerce_ids(out)


def _looks_like_signature_type_error(message: str) -> bool:
    m = message.lower()
    if "unexpected keyword" in m or "got an unexpected" in m:
        return True
    if "positional argument" in m and ("takes" in m or "got" in m or "expected" in m):
        return True
    if "required argument" in m or "missing" in m and "argument" in m:
        return True
    return bool("unexpected" in m and ("argument" in m or "keyword" in m))


def render_prompt_ids(
    tokenizer: Any,
    messages: list[dict],
    *,
    thinking: bool,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    tools: list[dict] | None = None,
) -> list[int] | None:
    """Render ``messages`` with the tokenizer's chat template into a flat list of token ids.

    Handles templates keyed on ``thinking`` (DeepSeek-V4.1 / Qwen thinking alias),
    ``enable_thinking`` (Qwen3), or neither, and gracefully drops optional kwargs when a tokenizer
    has a strict signature. The output may be a ``BatchEncoding``, a mapping with ``input_ids``, a
    nested list, or a plain list. Returns ``None`` when rendering fails; does not filter token id
    128799 (``<｜System｜>``).
    """
    if tokenizer is None:
        return None

    template_text = _get_chat_template_text(tokenizer)
    has_thinking_kw = re.search(r"\bthinking\b", template_text) is not None
    has_enable_kw = re.search(r"\benable_thinking\b", template_text) is not None
    has_effort_kw = re.search(r"\breasoning_effort\b", template_text) is not None
    has_tools_kw = re.search(r"\btools\b", template_text) is not None
    unknown_template = not template_text

    if has_thinking_kw:
        candidates = ["thinking", "enable_thinking"] if has_enable_kw else ["thinking"]
    elif has_enable_kw:
        candidates = ["enable_thinking", "thinking"]
    elif unknown_template:
        candidates = ["thinking", "enable_thinking"]
    else:
        candidates = []

    candidate_iter = iter(candidates)
    current_tk = next(candidate_iter, None)

    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
    if current_tk is not None:
        kwargs[current_tk] = bool(thinking)
    if (has_effort_kw or unknown_template) and reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if tools and (has_tools_kw or unknown_template):
        kwargs["tools"] = tools

    for _ in range(12):
        try:
            out = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError as exc:
            msg = str(exc)
            if not _looks_like_signature_type_error(msg):
                return None
            progressed = False
            for key in ("reasoning_effort", "tools", "tokenize", "add_generation_prompt"):
                if key in kwargs and key in msg:
                    kwargs.pop(key, None)
                    progressed = True
                    break
            if progressed:
                continue
            if ("thinking" in kwargs or "enable_thinking" in kwargs) and "thinking" in msg:
                kwargs.pop("thinking", None)
                kwargs.pop("enable_thinking", None)
                nxt = next(candidate_iter, None)
                if nxt is not None and nxt != current_tk:
                    kwargs[nxt] = bool(thinking)
                current_tk = nxt
                progressed = True
            if progressed:
                continue
            for key in ("reasoning_effort", "tools", "thinking", "enable_thinking", "tokenize"):
                if key in kwargs:
                    kwargs.pop(key, None)
                    progressed = True
                    break
            if not progressed:
                return None
            continue
        except Exception:
            logger.debug("Chat template rejected prompt", exc_info=True)
            return None
        return _extract_input_ids_from_output(tokenizer, out)
    return None


# ---------------------------------------------------------------------------
# Streaming local / Hugging Face readers
# ---------------------------------------------------------------------------


def _is_supported_file(path: str) -> bool:
    lower = str(path).lower()
    return any(lower.endswith(suffix) for suffix in SUPPORTED_SUFFIXES)


def _is_hf_save_to_disk_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    for marker in ("dataset_info.json", "state.json", "dataset_dict.json"):
        if os.path.isfile(os.path.join(path, marker)):
            return True
    return False


def _list_local_files(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path] if _is_supported_file(path) else []
    if not os.path.isdir(path):
        return []
    if _is_hf_save_to_disk_dir(path):
        return [path]
    out: list[str] = []
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            fp = os.path.join(root, name)
            if _is_supported_file(fp):
                out.append(fp)
    out.sort(key=lambda p: os.path.relpath(p, path))
    return out


def _local_input_items(local_path: Any) -> list[str]:
    if local_path is None or local_path is False:
        return []
    if isinstance(local_path, (str, os.PathLike)):
        return [os.fspath(local_path)]
    if isinstance(local_path, (list, tuple)):
        return [os.fspath(p) for p in local_path if p is not None]
    return [os.fspath(local_path)]


def _expand_local_paths(local_path: Any, *, allow_missing: bool = False) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in _local_input_items(local_path):
        has_glob = any(ch in item for ch in "*?[")
        matches = sorted(glob.glob(item, recursive=True)) if has_glob else [item]
        if not matches and not has_glob:
            matches = [item]
        for m in matches:
            if not os.path.exists(m):
                if allow_missing and m not in seen:
                    seen.add(m)
                    out.append(m)
                continue
            if os.path.isfile(m):
                if _is_supported_file(m) and m not in seen:
                    seen.add(m)
                    out.append(m)
            elif os.path.isdir(m):
                if _is_hf_save_to_disk_dir(m):
                    if m not in seen:
                        seen.add(m)
                        out.append(m)
                else:
                    for fp in _list_local_files(m):
                        if fp not in seen:
                            seen.add(fp)
                            out.append(fp)
    return out


def _iter_saved_disk(path: str, *, rank: int, world_size: int) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_from_disk  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The `datasets` package is required to read a Hugging Face save_to_disk directory. "
            "Install with `pip install datasets`."
        ) from exc
    ds = load_from_disk(path)
    if isinstance(ds, dict):
        if "train" in ds:
            ds = ds["train"]
        else:
            keys = list(ds.keys())
            if not keys:
                return
            ds = ds[keys[0]]
    row_idx = 0
    for row in ds:
        if world_size > 1 and row_idx % world_size != rank:
            row_idx += 1
            continue
        row_idx += 1
        if isinstance(row, Mapping):
            yield dict(row)


def _iter_jsonl_file(
    path: str,
    *,
    rank: int,
    world_size: int,
    max_bytes: int | None,
    compressed: bool,
) -> Iterator[dict[str, Any]]:
    opener = gzip.open if compressed else open
    bad = 0
    bytes_seen = 0
    with opener(path, "rt", encoding="utf-8", errors="strict") as f:
        for idx, line in enumerate(f):
            if max_bytes is not None:
                bytes_seen += len(line.encode("utf-8"))
                if bytes_seen > max_bytes:
                    break
            if world_size > 1 and idx % world_size != rank:
                continue
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, Mapping):
                yield dict(obj)
    if bad:
        logger.warning("Skipped %d malformed JSON lines in %s", bad, path)


def _iter_json_file(
    path: str,
    *,
    rank: int,
    world_size: int,
    compressed: bool,
) -> Iterator[dict[str, Any]]:
    if compressed:
        with gzip.open(path, "rt", encoding="utf-8", errors="strict") as f:
            data = json.load(f)
    else:
        with open(path, "r", encoding="utf-8", errors="strict") as f:
            data = json.load(f)

    items: list[Any]
    if isinstance(data, Mapping):
        container = None
        for key in ("data", "rows", "records", "examples", "items"):
            value = data.get(key)
            if isinstance(value, list):
                container = value
                break
        items = container if container is not None else [data]
    elif isinstance(data, (list, tuple)):
        items = list(data)
    else:
        items = []

    row_idx = 0
    for item in items:
        if world_size > 1 and row_idx % world_size != rank:
            row_idx += 1
            continue
        row_idx += 1
        if isinstance(item, Mapping):
            yield dict(item)


def _iter_parquet_file(
    path: str,
    *,
    rank: int,
    world_size: int,
) -> Iterator[dict[str, Any]]:
    pq = None
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        pq = None

    parquet_file = None
    if pq is not None:
        try:
            parquet_file = pq.ParquetFile(path)
        except Exception:
            logger.debug("pyarrow failed to open %s; falling back to datasets", path, exc_info=True)
            parquet_file = None

    if parquet_file is not None:
        row_idx = 0
        for batch in parquet_file.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if world_size > 1 and row_idx % world_size != rank:
                    row_idx += 1
                    continue
                row_idx += 1
                if isinstance(row, Mapping):
                    yield dict(row)
        return

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Reading parquet files requires either pyarrow or datasets. "
            "Install with `pip install pyarrow` or `pip install datasets`."
        ) from exc
    try:
        ds = load_dataset("parquet", data_files=path, split="train", streaming=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to open parquet file {path}: {exc}") from exc

    row_idx = 0
    for row in ds:
        if world_size > 1 and row_idx % world_size != rank:
            row_idx += 1
            continue
        row_idx += 1
        if isinstance(row, Mapping):
            yield dict(row)


def _iter_local_file(
    path: str,
    *,
    rank: int,
    world_size: int,
    max_bytes: int | None,
) -> Iterator[dict[str, Any]]:
    p = os.fspath(path)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Local path not found: {p}")
    if os.path.isdir(p):
        if _is_hf_save_to_disk_dir(p):
            yield from _iter_saved_disk(p, rank=rank, world_size=world_size)
            return
        files = _list_local_files(p)
        if not files:
            raise FileNotFoundError(f"No supported files found in directory: {p}")
        for fp in files:
            yield from _iter_local_file(fp, rank=rank, world_size=world_size, max_bytes=max_bytes)
        return

    lower = p.lower()
    if lower.endswith((".jsonl.gz", ".ndjson.gz")):
        yield from _iter_jsonl_file(
            p, rank=rank, world_size=world_size, max_bytes=max_bytes, compressed=True
        )
    elif lower.endswith((".jsonl", ".ndjson")):
        yield from _iter_jsonl_file(
            p, rank=rank, world_size=world_size, max_bytes=max_bytes, compressed=False
        )
    elif lower.endswith(".json.gz"):
        yield from _iter_json_file(p, rank=rank, world_size=world_size, compressed=True)
    elif lower.endswith(".json"):
        yield from _iter_json_file(p, rank=rank, world_size=world_size, compressed=False)
    elif lower.endswith(".parquet"):
        yield from _iter_parquet_file(p, rank=rank, world_size=world_size)
    else:
        raise ValueError(
            f"Unsupported local file format: {p}. Supported suffixes: {', '.join(SUPPORTED_SUFFIXES)}"
        )


def iter_local_records(
    path: str | os.PathLike[str],
    *,
    rank: int = 0,
    world_size: int = 1,
    max_bytes: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream records from a local JSONL/JSONL.gz/JSON/Parquet file or directory.

    Directories are recursively scanned for supported files in sorted relative-path order. A
    Hugging Face ``save_to_disk`` directory is loaded through ``datasets.load_from_disk``. Rows are
    partitioned by ``row_index % world_size == rank`` independently per file.
    """
    _validate_rank(rank, world_size)
    if max_bytes is not None and max_bytes <= 0:
        max_bytes = None
    p = os.fspath(path)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Local path not found: {p}")
    if os.path.isdir(p):
        if _is_hf_save_to_disk_dir(p):
            yield from _iter_saved_disk(p, rank=rank, world_size=world_size)
            return
        files = _list_local_files(p)
        if not files:
            raise FileNotFoundError(
                f"No supported files found in directory: {p}. "
                f"Supported suffixes: {', '.join(SUPPORTED_SUFFIXES)}"
            )
        for fp in files:
            yield from _iter_local_file(fp, rank=rank, world_size=world_size, max_bytes=max_bytes)
        return
    yield from _iter_local_file(p, rank=rank, world_size=world_size, max_bytes=max_bytes)


def _resolve_hf_files(
    repo_id: str,
    files: Sequence[str] | str | None,
    *,
    token: str | None = None,
    revision: str | None = None,
) -> list[str]:
    if files is None:
        return []
    if isinstance(files, (str, os.PathLike)):
        patterns = [os.fspath(files)]
    else:
        patterns = [os.fspath(f) for f in files]

    needs_listing = any(any(ch in pat for ch in "*?[") for pat in patterns)
    listed: list[str] | None = None
    if needs_listing:
        try:
            from huggingface_hub import HfApi  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "The `huggingface_hub` package is required to access Hugging Face datasets. "
                "Install with `pip install huggingface_hub`."
            ) from exc
        try:
            listed = list(
                HfApi(token=token).list_repo_files(
                    repo_id=repo_id, repo_type="dataset", revision=revision
                )
            )
        except Exception as exc:
            _maybe_raise_access_error(exc, repo_id, None)
            raise

    resolved: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        if any(ch in pattern for ch in "*?["):
            matches = sorted(f for f in (listed or []) if fnmatch.fnmatch(f, pattern))
            if not matches:
                raise FileNotFoundError(f"No files in {repo_id!r} match pattern {pattern!r}")
            for match in matches:
                if match not in seen:
                    seen.add(match)
                    resolved.append(match)
        else:
            if pattern not in seen:
                seen.add(pattern)
                resolved.append(pattern)
    return resolved


def _infer_file_format(filename: str) -> str:
    lower = str(filename).lower()
    if lower.endswith(".parquet"):
        return "parquet"
    if lower.endswith((".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz")):
        return "jsonl"
    if lower.endswith((".json", ".json.gz")):
        return "json"
    return "jsonl"


def _hf_hub_url(repo_id: str, filename: str, revision: str | None = None) -> str:
    try:
        from huggingface_hub import hf_hub_url  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The `huggingface_hub` package is required to access Hugging Face datasets. "
            "Install with `pip install huggingface_hub`."
        ) from exc
    url_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "repo_type": "dataset",
    }
    if revision is not None:
        url_kwargs["revision"] = revision
    return hf_hub_url(**url_kwargs)


def _hf_download(
    repo_id: str,
    filename: str,
    *,
    token: str | None,
    revision: str | None = None,
) -> str:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The `huggingface_hub` package is required to download Hugging Face dataset files. "
            "Install with `pip install huggingface_hub`."
        ) from exc
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "repo_type": "dataset",
        "token": token,
    }
    if revision is not None:
        kwargs["revision"] = revision
    try:
        return hf_hub_download(**kwargs)
    except Exception as exc:
        _maybe_raise_access_error(exc, repo_id, filename)
        raise


def _iter_hf_jsonl_stream(
    repo_id: str,
    filename: str,
    *,
    token: str | None,
    rank: int,
    world_size: int,
    http_timeout: float,
    max_bytes: int | None,
    revision: str | None = None,
) -> Iterator[dict[str, Any]]:
    try:
        import httpx  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The `httpx` package is required to stream JSONL files from the Hugging Face Hub. "
            "Install with `pip install httpx`."
        ) from exc

    url = _hf_hub_url(repo_id, filename, revision=revision)
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "application/json, application/x-ndjson, text/plain, */*",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    timeout = httpx.Timeout(http_timeout, connect=min(30.0, http_timeout))
    bytes_seen = 0
    bad = 0
    with httpx.stream(
        "GET", url, headers=headers, follow_redirects=True, timeout=timeout
    ) as response:
        status = response.status_code
        if status in (401, 403):
            raise DatasetAccessError(repo_id, status, file=filename)
        if status == 404:
            raise DatasetAccessError(repo_id, 404, file=filename, detail="File not found")
        if status >= 400:
            raise DatasetAccessError(
                repo_id, status, file=filename, detail=f"HTTP {status} while streaming JSONL"
            )
        for line_idx, line in enumerate(response.iter_lines()):
            if max_bytes is not None:
                bytes_seen += len(line.encode("utf-8"))
                if bytes_seen > max_bytes:
                    break
            if world_size > 1 and line_idx % world_size != rank:
                continue
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, Mapping):
                yield dict(obj)
    if bad:
        logger.warning(
            "Skipped %d malformed JSON lines while streaming %s/%s", bad, repo_id, filename
        )


def iter_hf_records(
    repo_id: str,
    files: Sequence[str] | str,
    *,
    file_format: str | None = None,
    token: str | None = None,
    rank: int = 0,
    world_size: int = 1,
    http_timeout: float = 300.0,
    max_bytes: int | None = None,
    revision: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream records from Hugging Face Hub files without downloading full JSONL files.

    Uncompressed ``.jsonl``/``.ndjson`` files are streamed over HTTP with ``httpx.stream`` using the
    OAuth token returned by ``huggingface_hub.get_token()``. Parquet, JSON, and gzip-compressed
    files are fetched through ``huggingface_hub.hf_hub_download`` into the Hub cache and read
    locally. Gated/unauthorized repositories raise ``DatasetAccessError`` with actionable
    instructions instead of an opaque HTTP error.
    """
    _validate_rank(rank, world_size)
    if max_bytes is not None and max_bytes <= 0:
        max_bytes = None
    if http_timeout is None or http_timeout <= 0:
        http_timeout = 300.0

    resolved_token = _resolve_hf_token(token)
    file_list = _resolve_hf_files(repo_id, files, token=resolved_token, revision=revision)

    for filename in file_list:
        fmt = (file_format or _infer_file_format(filename)).lower()
        lower = str(filename).lower()
        if fmt in ("jsonl", "ndjson") and not lower.endswith(".gz"):
            yield from _iter_hf_jsonl_stream(
                repo_id,
                filename,
                token=resolved_token,
                rank=rank,
                world_size=world_size,
                http_timeout=http_timeout,
                max_bytes=max_bytes,
                revision=revision,
            )
        else:
            local_path = _hf_download(repo_id, filename, token=resolved_token, revision=revision)
            yield from _iter_local_file(
                local_path, rank=rank, world_size=world_size, max_bytes=max_bytes
            )


def iter_source_records(
    source: SourcePoolSpec | str,
    *,
    local_path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
    files: Sequence[str] | str | None = None,
    token: str | None = None,
    rank: int = 0,
    world_size: int = 1,
    http_timeout: float = 300.0,
    max_bytes: int | None = None,
    revision: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream records for one mixture source from local paths or the Hugging Face Hub.

    ``source`` may be a ``SourcePoolSpec``, a source name/alias from either preset, or a local
    path. Passing ``local_path`` overrides Hub access and accepts a file, directory, glob, or list
    of paths.
    """
    _validate_rank(rank, world_size)
    spec: SourcePoolSpec | None = None
    if isinstance(source, SourcePoolSpec):
        spec = source
    elif isinstance(source, str):
        spec = _ALL_SPECS_BY_NAME.get(SOURCE_NAME_ALIASES.get(source, source))
        if spec is None and local_path is None:
            local_path = source

    if local_path is not None:
        raw_items = _local_input_items(local_path)
        if not raw_items:
            raise FileNotFoundError(f"Empty local source path for {getattr(spec, 'name', source)!r}")
        for item in raw_items:
            if not any(ch in item for ch in "*?[") and not os.path.exists(item):
                raise FileNotFoundError(f"Local path not found: {item}")
        resolved = _expand_local_paths(local_path)
        if not resolved:
            raise FileNotFoundError(
                f"No supported local files for source {getattr(spec, 'name', source)!r}: {local_path!r}"
            )
        for fp in resolved:
            yield from iter_local_records(fp, rank=rank, world_size=world_size, max_bytes=max_bytes)
        return

    if spec is None:
        raise ValueError(f"Unknown source {source!r}")
    files_use = files if files is not None else (spec.files if spec.files else spec.glob_pattern)
    yield from iter_hf_records(
        spec.repo_id,
        files_use,
        file_format=spec.file_format,
        token=token,
        rank=rank,
        world_size=world_size,
        http_timeout=http_timeout,
        max_bytes=max_bytes,
        revision=revision,
    )


# ---------------------------------------------------------------------------
# Access probing
# ---------------------------------------------------------------------------


def _resolve_spec(source: SourcePoolSpec | str) -> SourcePoolSpec:
    if isinstance(source, SourcePoolSpec):
        return source
    if isinstance(source, str):
        spec = _ALL_SPECS_BY_NAME.get(SOURCE_NAME_ALIASES.get(source, source))
        if spec is not None:
            return spec
    raise ValueError(f"Unknown source specification: {source!r}")


def _gated_actionable_message(spec: SourcePoolSpec) -> str:
    repo_url = f"https://huggingface.co/datasets/{spec.repo_id}"
    return (
        f"Source {spec.name!r} ({spec.repo_id}) requires access or authentication (HTTP 401/403). "
        f"Accept the dataset gate at {repo_url} with an authenticated Hugging Face account, "
        f"run `hf auth login` or export HF_TOKEN, and retry. "
        f"To build from the remaining public sources with renormalized weights instead, "
        f"re-run with --allow-skip-gated."
    )


def _classify_probe_failure(entry: Mapping[str, Any]) -> str:
    status = entry.get("status_code")
    name = str(entry.get("error_class") or "")
    if status == 401:
        return "unauthorized"
    if status == 403 or "Gated" in name:
        return "gated"
    if status == 404 or "EntryNotFound" in name or "RepositoryNotFound" in name or "NotFound" in name:
        return "not_found"
    err = str(entry.get("error") or "")
    lower = err.lower()
    if "403" in err or "gated" in lower:
        return "gated"
    if "401" in err or "unauthorized" in lower:
        return "unauthorized"
    if "404" in err or "not found" in lower:
        return "not_found"
    return "error"


def _probe_hf_file(
    repo_id: str,
    filename: str,
    *,
    token: str | None,
    timeout: float,
) -> dict[str, Any]:
    url = _hf_hub_url(repo_id, filename)
    entry: dict[str, Any] = {
        "file": filename,
        "ok": False,
        "size": None,
        "status_code": None,
        "error": None,
        "error_class": None,
    }

    get_meta = None
    try:
        from huggingface_hub import get_hf_file_metadata as get_meta  # type: ignore
    except ImportError:
        try:
            from huggingface_hub.file_download import get_hf_file_metadata as get_meta  # type: ignore
        except ImportError:
            get_meta = None

    if get_meta is not None:
        try:
            meta = get_meta(url, token=token, timeout=timeout)
            size = getattr(meta, "size", None)
            if size is None and isinstance(meta, Mapping):
                size = meta.get("size")
            entry["ok"] = True
            entry["size"] = int(size) if size is not None else None
            return entry
        except Exception as exc:
            logger.debug("Dataset metadata probe failed", exc_info=True)
            status = _hf_error_status(exc)
            name = type(exc).__name__
            if status in (401, 403, 404) or "Gated" in name or "NotFound" in name:
                entry["status_code"] = status
                entry["error"] = f"{name}: {exc}"
                entry["error_class"] = name
                return entry
            entry["error"] = f"{name}: {exc}"
            entry["error_class"] = name

    try:
        import httpx  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Probing Hugging Face file access requires httpx or huggingface_hub metadata support. "
            "Install with `pip install httpx huggingface_hub`."
        ) from exc

    headers = {"User-Agent": _USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.head(url, headers=headers)
    except (httpx.HTTPError, OSError, ValueError) as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["error_class"] = type(exc).__name__
        return entry

    status = resp.status_code
    if status < 400:
        cl = resp.headers.get("content-length")
        try:
            entry["size"] = int(cl) if cl is not None else None
        except ValueError:
            entry["size"] = None
        entry["ok"] = True
        entry["status_code"] = status
        entry["error"] = None
        entry["error_class"] = None
        return entry
    entry["status_code"] = status
    entry["error"] = f"HTTP {status} for {filename}"
    entry["error_class"] = ""
    return entry


def probe_source_access(
    source: SourcePoolSpec | str,
    *,
    local_path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
    files: Sequence[str] | str | None = None,
    token: str | None = None,
    timeout: float = 30.0,
    probe_workers: int = 8,
) -> dict[str, Any]:
    """Probe a source's local path or Hugging Face files without downloading dataset contents."""
    spec = _resolve_spec(source)
    report: dict[str, Any] = {
        "source": spec.name,
        "repo_id": spec.repo_id,
        "weight": spec.weight,
        "gated": spec.gated,
        "file_format": spec.file_format,
        "schema_hint": spec.schema_hint,
        "local": local_path is not None,
        "status": "error",
        "accessible": False,
        "resolved_files": [],
        "files": [],
        "message": None,
        "actionable_message": None,
    }

    if local_path is not None:
        raw_items = _local_input_items(local_path)
        missing_inputs = [
            it
            for it in raw_items
            if not any(ch in it for ch in "*?[") and not os.path.exists(it)
        ]
        resolved = _expand_local_paths(local_path, allow_missing=True)
        existing = [p for p in resolved if os.path.exists(p)]
        report["resolved_files"] = existing
        if missing_inputs and not existing:
            report["status"] = "local_missing"
            report["message"] = f"Local path(s) not found: {missing_inputs}"
            return report
        if not existing:
            if raw_items and all(os.path.exists(it) for it in raw_items):
                report["status"] = "local_empty"
                report["message"] = f"No supported files found under local source {spec.name!r}"
            else:
                report["status"] = "local_missing"
                report["message"] = f"Local source {spec.name!r} not found: {raw_items}"
            return report

        file_entries: list[dict[str, Any]] = []
        all_ok = True
        for fp in existing:
            if not os.path.exists(fp):
                all_ok = False
                file_entries.append(
                    {"file": fp, "ok": False, "size": None, "status_code": None, "error": "not found"}
                )
                continue
            size = None
            if not os.path.isdir(fp):
                try:
                    size = os.path.getsize(fp)
                except OSError:
                    size = None
            file_entries.append(
                {"file": fp, "ok": True, "size": size, "status_code": None, "error": None}
            )
        report["files"] = file_entries
        if all_ok and not missing_inputs:
            report["status"] = "local_ok"
            report["accessible"] = True
        else:
            report["status"] = "local_missing"
            report["message"] = "One or more local input paths are missing"
        return report

    resolved_token = _resolve_hf_token(token)
    raw_files = files if files is not None else (spec.files if spec.files else spec.glob_pattern)
    try:
        file_list = _resolve_hf_files(spec.repo_id, raw_files, token=resolved_token)
    except DatasetAccessError as exc:
        if exc.status_code == 403:
            report["status"] = "gated"
        elif exc.status_code == 401:
            report["status"] = "unauthorized"
        else:
            report["status"] = "missing_files"
        report["message"] = str(exc)
        if report["status"] in ("gated", "unauthorized") or spec.gated:
            report["actionable_message"] = _gated_actionable_message(spec)
        return report
    except Exception as exc:
        logger.debug("Dataset file resolution failed", exc_info=True)
        report["status"] = "connection_error"
        report["message"] = f"Failed to resolve files in {spec.repo_id!r}: {exc}"
        return report

    if not file_list:
        report["status"] = "error"
        report["message"] = f"No files resolved for source {spec.name!r}"
        return report

    report["resolved_files"] = list(file_list)
    entries: list[dict[str, Any] | None] = [None] * len(file_list)

    def _probe_one(indexed: tuple[int, str]) -> tuple[int, dict[str, Any]]:
        idx, fn = indexed
        return idx, _probe_hf_file(spec.repo_id, fn, token=resolved_token, timeout=timeout)

    if len(file_list) > 1 and probe_workers > 1:
        with ThreadPoolExecutor(max_workers=min(probe_workers, len(file_list))) as pool:
            for idx, res in pool.map(_probe_one, list(enumerate(file_list))):
                entries[idx] = res
    else:
        for idx, fn in enumerate(file_list):
            entries[idx] = _probe_hf_file(spec.repo_id, fn, token=resolved_token, timeout=timeout)

    file_entries = [e for e in entries if e is not None]
    report["files"] = file_entries
    failures = [e for e in file_entries if not e.get("ok")]
    if not failures:
        report["status"] = "ok"
        report["accessible"] = True
        return report

    classes = [_classify_probe_failure(e) for e in failures]
    if "gated" in classes:
        status = "gated"
    elif "unauthorized" in classes:
        status = "unauthorized"
    elif "not_found" in classes:
        status = "missing_files"
    else:
        status = "connection_error"
    report["status"] = status
    first = failures[0]
    first_err = first.get("error") or (
        f"HTTP {first.get('status_code')}" if first.get("status_code") is not None else "unknown error"
    )
    report["message"] = (
        f"{len(failures)}/{len(file_entries)} file probes failed for {spec.repo_id!r}; "
        f"first error: {first_err}"
    )
    if status in ("gated", "unauthorized") or (spec.gated and status in ("missing_files", "connection_error")):
        report["actionable_message"] = _gated_actionable_message(spec)
    return report


def check_all_sources_access(
    local_sources: Any = None,
    *,
    token: str | None = None,
    allow_skip_gated: bool = False,
    timeout: float = 30.0,
    mixture: str = "solospec_default",
    hf_files_override: Any = None,
) -> dict[str, Any]:
    """Probe the selected mixture without downloading dataset content."""
    specs = get_mixture_specs(mixture)
    local_map = _normalize_local_sources(local_sources, specs)
    hf_files_map = _normalize_hf_files_override(hf_files_override, specs)
    reports: list[dict[str, Any]] = []
    for spec in specs:
        local_val = local_map.get(spec.name, _MISSING)
        if local_val is None or local_val is False:
            reports.append(
                {
                    "source": spec.name,
                    "repo_id": spec.repo_id,
                    "weight": spec.weight,
                    "gated": spec.gated,
                    "file_format": spec.file_format,
                    "schema_hint": spec.schema_hint,
                    "local": True,
                    "status": "local_unavailable",
                    "accessible": False,
                    "resolved_files": [],
                    "files": [],
                    "message": (
                        f"Local source {spec.name!r} is marked unavailable (null/false) "
                        f"in local_sources."
                    ),
                    "actionable_message": None,
                }
            )
        elif local_val is not _MISSING:
            reports.append(probe_source_access(spec, local_path=local_val, token=token, timeout=timeout))
        else:
            reports.append(probe_source_access(spec, files=hf_files_map.get(spec.name), token=token, timeout=timeout))

    all_accessible = all(r["accessible"] for r in reports)
    gated_sources = [r["source"] for r in reports if r["status"] in ("gated", "unauthorized")]
    skippable = [r["source"] for r in reports if not r["accessible"] and r["status"] in _SKIPPABLE_ACCESS_STATUSES]
    hard_failures = [
        r["source"]
        for r in reports
        if not r["accessible"]
        and not (allow_skip_gated and r["status"] in _SKIPPABLE_ACCESS_STATUSES)
    ]
    if all_accessible or allow_skip_gated and not hard_failures:
        exit_code = 0
    else:
        exit_code = 2

    actionable = []
    for r in reports:
        msg = r.get("actionable_message")
        if msg and msg not in actionable:
            actionable.append(msg)

    return {
        "checked_at": datetime.now(UTC).isoformat(),
        "mixture": mixture,
        "allow_skip_gated": allow_skip_gated,
        "all_accessible": all_accessible,
        "gated_sources": gated_sources,
        "skippable_sources": skippable,
        "hard_failures": hard_failures,
        "actionable_messages": actionable,
        "datasets": reports,
        "exit_code": exit_code,
    }


# ---------------------------------------------------------------------------
# Quota allocation and prompt-pool construction
# ---------------------------------------------------------------------------


def allocate_quotas(total: int, weights: Sequence[float]) -> list[int]:
    """Allocate integer quotas summing exactly to ``total`` via largest remainder.

    Fractional remainders are assigned in descending order, breaking ties by larger weight and then
    lower index. Zero/non-finite weight constraints are validated explicitly.
    """
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    weights_list: list[float] = []
    for w in weights:
        fw = float(w)
        if math.isnan(fw) or math.isinf(fw) or fw < 0:
            raise ValueError(f"weights must be finite and non-negative, got {w!r}")
        weights_list.append(fw)
    if not weights_list:
        return []
    total_weight = sum(weights_list)
    if total_weight <= 0:
        weights_list = [1.0] * len(weights_list)
        total_weight = float(len(weights_list))
    if total == 0:
        return [0] * len(weights_list)

    raw = [w * total / total_weight for w in weights_list]
    floors = [math.floor(x) for x in raw]
    remainder = total - sum(floors)
    if remainder > 0:
        order = sorted(
            range(len(weights_list)),
            key=lambda i: (-(raw[i] - floors[i]), -weights_list[i], i),
        )
        for i in order[:remainder]:
            floors[i] += 1
    elif remainder < 0:
        order = sorted(
            range(len(weights_list)),
            key=lambda i: ((raw[i] - floors[i]), weights_list[i], -i),
        )
        for i in order[:-remainder]:
            if floors[i] > 0:
                floors[i] -= 1
    return floors


def longctx_length_bucket(prompt_len: int) -> str:
    index = bisect_right(LONGCTX_LENGTH_EDGES, prompt_len, 1, len(LONGCTX_LENGTH_BUCKETS)) - 1
    return LONGCTX_LENGTH_BUCKETS[index]


def classify_prompt_signals(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    prompt_len: int,
) -> dict[str, Any]:
    has_tools = bool(tools)
    has_diff = False
    turns = 0
    for message in messages:
        role = message.get("role")
        turns += role != "system"
        content = message.get("content", message.get("text"))
        text = _content_text_for_dedup(content)
        if isinstance(content, (tuple, list)):
            for block in content:
                if isinstance(block, Mapping) and block.get("type") == "tool_result":
                    text += "\n" + _content_text_for_dedup(block.get("content"))
        if role == "tool" or (
            role == "assistant" and (message.get("tool_calls") or message.get("function_call") or "<tool_call>" in text)
        ):
            has_tools = True
        if "diff --git " in text or ("--- a/" in text and "+++ b/" in text) or "@@ -" in text:
            has_diff = True
    return {
        "has_tool_calls": has_tools,
        "has_unified_diff": has_diff,
        "num_turns": turns,
        "is_multi_turn": turns >= 3,
        "length_bucket": longctx_length_bucket(prompt_len),
    }


def compute_curriculum_weight(
    prompt_len: int,
    signals: Mapping[str, Any],
    *,
    longctx_boost: float = 1.75,
    tool_call_boost: float = 1.5,
    unified_diff_boost: float = 1.6,
    multi_turn_boost: float = 1.25,
) -> float:
    weight = longctx_boost if prompt_len >= 8192 else 1.0
    if signals.get("has_tool_calls"):
        weight *= tool_call_boost
    if signals.get("has_unified_diff"):
        weight *= unified_diff_boost
    if signals.get("is_multi_turn"):
        weight *= multi_turn_boost
    return float(weight)


def allocate_length_stratified_quotas(
    total_quota: int, bucket_targets: Mapping[str, float] | None = None,
) -> dict[str, int]:
    targets = DEFAULT_LONGCTX_BUCKET_TARGETS if bucket_targets is None else bucket_targets
    unknown = targets.keys() - set(LONGCTX_LENGTH_BUCKETS)
    if unknown:
        raise ValueError(f"Unknown length buckets: {sorted(unknown)}")
    counts = allocate_quotas(total_quota, [targets.get(name, 0.0) for name in LONGCTX_LENGTH_BUCKETS])
    return dict(zip(LONGCTX_LENGTH_BUCKETS, counts))


class _CurriculumReservoir:
    """Keep each bucket's best quota plus the best overflow across buckets, in bounded space."""

    def __init__(self, capacity: int, seed: int, targets: Mapping[str, float] | None = None):
        self.quotas = allocate_length_stratified_quotas(capacity, targets)
        self.heaps: dict[str, list[tuple[float, float, int, Any]]] = {b: [] for b in self.quotas}
        self.rng = random.Random(seed)
        self.capacity = capacity
        self.seen = 0

    def add(self, item: Any, bucket: str, weight: float) -> Any:
        if bucket not in self.heaps:
            raise ValueError(f"Unknown length bucket: {bucket!r}")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid curriculum_weight: {weight!r}")
        self.seen += 1
        heapq.heappush(self.heaps[bucket], (weight, self.rng.random(), self.seen, item))
        if self.seen <= self.capacity:
            return None
        # Only overflow can be evicted. A rare long prompt can reclaim its reserved slot
        # even if the file started with many more high-weight short prompts.
        overflow = (heap for name, heap in self.heaps.items() if len(heap) > self.quotas[name])
        return heapq.heappop(min(overflow, key=lambda heap: heap[0]))[-1]

    def items(self) -> list[Any]:
        return [entry[-1] for heap in self.heaps.values() for entry in heap]


def select_curriculum_records(
    records: Sequence[Mapping[str, Any]],
    target_count: int,
    *,
    bucket_targets: Mapping[str, float] | None = None,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Select without replacement, using the seed only to break priority ties."""
    reservoir = _CurriculumReservoir(target_count, seed, bucket_targets)
    if not target_count:
        return []
    for record in records:
        signals = record.get("signals") or record.get("curriculum_signals") or record
        bucket = record.get("length_bucket") or signals.get("length_bucket")
        length = record.get("prompt_len")
        if length is None:
            length = LONGCTX_LENGTH_EDGES[LONGCTX_LENGTH_BUCKETS.index(bucket)] if bucket else len(record["prompt_ids"])
        weight = record.get("curriculum_weight")
        if weight is None:
            if signals is record and not any(k in record for k in ("has_tool_calls", "has_unified_diff", "is_multi_turn")):
                signals = classify_prompt_signals(record.get("messages", ()), record.get("tools"), length)
            weight = compute_curriculum_weight(length, signals)
        reservoir.add(record, bucket or longctx_length_bucket(length), float(weight))
    return [r if isinstance(r, dict) else dict(r) for r in reservoir.items()]


@dataclass
class SampledPrompt:
    """One filtered, rendered prompt retained by a source reservoir."""

    messages: list[dict[str, Any]]
    prompt_ids: Sequence[int]
    thinking: bool
    reasoning_effort: str
    source_pool: str
    source_id: str
    tools: list[dict[str, Any]] | None = None
    dedup_key: str = ""
    signals: dict[str, Any] | None = None
    curriculum_weight: float = 1.0

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def length_bucket(self) -> str:
        return self.signals["length_bucket"] if self.signals is not None else longctx_length_bucket(self.prompt_len)

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "messages": self.messages,
            "prompt_ids": list(self.prompt_ids),
            "prompt_len": len(self.prompt_ids),
            "thinking": self.thinking,
            "reasoning_effort": self.reasoning_effort,
            "source_pool": self.source_pool,
            "source_id": self.source_id,
        }
        if self.tools:
            record["tools"] = self.tools
        if self.signals is not None:
            record["signals"] = self.signals
            record["length_bucket"] = self.signals["length_bucket"]
            record["curriculum_weight"] = self.curriculum_weight
        return record


@dataclass
class _SourcePlan:
    spec: SourcePoolSpec
    spec_index: int
    local: bool
    files: list[str]
    file_sizes: list[int | None]
    quota: int = 0
    effective_weight: float = 0.0
    file_quotas: list[int] = field(default_factory=list)


@dataclass
class _FileTask:
    spec_index: int
    file_index: int
    spec: SourcePoolSpec
    filename: str
    local: bool
    file_quota: int
    reservoir_capacity: int
    max_scan_records: int | None
    max_scan_bytes: int | None
    tokenizer: Any
    min_prompt_len: int
    max_prompt_len: int
    think_prob: float
    reasoning_effort: str
    seed: int
    token: str | None
    http_timeout: float
    file_size: int | None
    use_curriculum: bool = False


def _derive_reservoir_seed(seed: int, spec_index: int, file_index: int) -> int:
    base = int(seed) & 0xFFFFFFFFFFFFFFFF
    mixed = (
        base
        ^ (((spec_index + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        ^ (((file_index + 1) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
    )
    return mixed & 0xFFFFFFFFFFFFFFFF


def _compute_max_scan_records(file_quota: int, max_scan_multiplier: float | None) -> int | None:
    if max_scan_multiplier is None:
        return None
    try:
        mult = float(max_scan_multiplier)
    except (TypeError, ValueError):
        return None
    if math.isnan(mult) or mult <= 0:
        return None
    if mult < 1.0:
        raise ValueError("max_scan_multiplier must be >= 1.0, or <= 0/None to disable")
    return max(1, math.ceil(file_quota * mult))


def _derive_source_id(
    spec_name: str,
    filename: str,
    row_index: int,
    record: Mapping[str, Any],
) -> str:
    candidates: list[Any] = [record.get("id"), record.get("source_id"), record.get("instance_id")]
    params = record.get("responses_create_params")
    if isinstance(params, Mapping):
        meta = params.get("metadata")
        if isinstance(meta, Mapping):
            candidates.extend([meta.get("instance_id"), meta.get("id")])
    for candidate in candidates:
        if candidate is not None and str(candidate).strip():
            return f"{spec_name}:{str(candidate).strip()[:200]}"
    base = os.path.basename(filename) if filename else "row"
    return f"{spec_name}:{base}#{row_index}"


def _process_file_task(task: _FileTask) -> dict[str, Any]:
    started = time.monotonic()
    reservoir: list[SampledPrompt] = []
    skip_reasons: Counter = Counter()
    rows_scanned = 0
    valid_rows = 0
    capacity = max(1, int(task.reservoir_capacity))
    seed = _derive_reservoir_seed(task.seed, task.spec_index, task.file_index)
    rng = random.Random(seed)
    curriculum = _CurriculumReservoir(capacity, seed) if task.use_curriculum else None
    retained: set[tuple[str, float]] = set()

    if task.local:
        reader = iter_local_records(task.filename, max_bytes=task.max_scan_bytes)
    else:
        reader = iter_hf_records(
            task.spec.repo_id,
            [task.filename],
            file_format=task.spec.file_format,
            token=task.token,
            http_timeout=task.http_timeout,
            max_bytes=task.max_scan_bytes,
        )

    try:
        iterator = iter(reader)
        while task.max_scan_records is None or rows_scanned < task.max_scan_records:
            try:
                row = next(iterator)
            except StopIteration:
                break
            rows_scanned += 1

            result, reason = _extract_prompt_messages_impl(row)
            if result is None:
                skip_reasons[reason or "invalid"] += 1
                continue
            messages, tools = result

            thinking = deterministic_thinking_draw(messages, task.think_prob)
            prompt_ids = render_prompt_ids(
                task.tokenizer,
                messages,
                thinking=thinking,
                reasoning_effort=task.reasoning_effort,
                tools=tools,
            )
            if prompt_ids is None:
                skip_reasons["render_error"] += 1
                continue
            plen = len(prompt_ids)
            if plen < task.min_prompt_len:
                skip_reasons["too_short"] += 1
                continue
            if plen > task.max_prompt_len:
                skip_reasons["too_long"] += 1
                continue

            valid_rows += 1
            key = prompt_dedup_key(messages)
            signals = None
            weight = 1.0
            if curriculum is not None:
                signals = classify_prompt_signals(messages, tools, plen)
                weight = compute_curriculum_weight(plen, signals)
                if (key, weight) in retained:
                    skip_reasons["duplicate"] += 1
                    continue
            try:
                ids_store: Sequence[int] = array("I", prompt_ids)
            except (OverflowError, TypeError, ValueError):
                ids_store = array("Q", prompt_ids)

            prompt = SampledPrompt(
                messages=messages,
                prompt_ids=ids_store,
                thinking=thinking,
                reasoning_effort=task.reasoning_effort,
                source_pool=task.spec.name,
                source_id=_derive_source_id(task.spec.name, task.filename, rows_scanned - 1, row),
                tools=tools,
                dedup_key=key,
                signals=signals,
                curriculum_weight=weight,
            )

            if curriculum is not None:
                retained.add((key, weight))
                dropped = curriculum.add(prompt, prompt.length_bucket, weight)
                if dropped is not None:
                    retained.remove((dropped.dedup_key, dropped.curriculum_weight))
            elif len(reservoir) < capacity:
                reservoir.append(prompt)
            else:
                slot = rng.randrange(valid_rows)
                if slot < capacity:
                    reservoir[slot] = prompt
    finally:
        close = getattr(reader, "close", None)
        if callable(close):
            try:
                close()
            except (OSError, RuntimeError):
                logger.debug("Failed to close source reader", exc_info=True)

    elapsed = time.monotonic() - started
    return {
        "reservoir": curriculum.items() if curriculum is not None else reservoir,
        "reservoir_capacity": capacity,
        "max_scan_records": task.max_scan_records,
        "rows_scanned": rows_scanned,
        "valid_rows": valid_rows,
        "skip_reasons": skip_reasons,
        "elapsed_seconds": elapsed,
    }


def _select_prompts_with_exact_quotas(
    plans: Sequence[_SourcePlan],
    source_candidates: Mapping[str, Sequence[SampledPrompt]],
    effective_weights: Sequence[float],
    target_prompts: int,
    redistribute_shortfall: bool,
    curriculum_seed: int | None = None,
) -> tuple[dict[str, list[SampledPrompt]], dict[str, dict[str, Any]]]:
    """Deduplicate candidates across sources and allocate exact per-source quotas.

    Candidates are first deduplicated within each source. Cross-source duplicate keys are processed
    from rarest to most common (sorted by number of containing sources, then key). A key is assigned
    to one needing source chosen by remaining-quota urgency ``remaining / availability`` (ties break
    by larger mixture weight and then source order). Surplus unique candidates are retained and, if
    a source is short, redistributed proportionally to effective weights when enabled.
    """
    n = len(plans)
    unique_lists: list[list[SampledPrompt]] = []
    key_entries: dict[str, list[tuple[int, SampledPrompt]]] = {}
    within_dups = [0] * n

    for i, plan in enumerate(plans):
        seen: set[str] = set()
        uniqued: list[SampledPrompt] = []
        dups = 0
        candidates = source_candidates.get(plan.spec.name, ())
        if curriculum_seed is not None:
            candidates = sorted(candidates, key=lambda p: p.curriculum_weight, reverse=True)
        for prompt in candidates:
            key = prompt.dedup_key or prompt_dedup_key(prompt.messages)
            prompt.dedup_key = key
            if key in seen:
                dups += 1
                continue
            seen.add(key)
            uniqued.append(prompt)
            key_entries.setdefault(key, []).append((i, prompt))
        unique_lists.append(uniqued)
        within_dups[i] = dups

    availability = [len(u) for u in unique_lists]
    remaining = [max(0, int(plan.quota)) for plan in plans]
    selected: list[list[SampledPrompt]] = [[] for _ in range(n)]
    surplus: list[deque[SampledPrompt]] = [deque() for _ in range(n)]
    cross_dropped = [0] * n
    weights = [float(w) for w in effective_weights]

    sorted_keys = sorted(key_entries.keys(), key=lambda k: (len(key_entries[k]), k))
    for key in sorted_keys:
        entries = key_entries[key]
        chosen_i = -1
        chosen_p: SampledPrompt | None = None
        best_metric: tuple[float, float, int] | None = None
        for i, prompt in entries:
            if remaining[i] <= 0:
                continue
            denom = availability[i] if availability[i] > 0 else 1
            urgency = remaining[i] / denom
            metric = (urgency, weights[i], -i)
            if best_metric is None or metric > best_metric:
                best_metric = metric
                chosen_i = i
                chosen_p = prompt
        if chosen_i >= 0 and chosen_p is not None:
            selected[chosen_i].append(chosen_p)
            remaining[chosen_i] -= 1
            for i, _ in entries:
                if i != chosen_i:
                    cross_dropped[i] += 1
        else:
            keep_i, keep_p = entries[0]
            surplus[keep_i].append(keep_p)
            for i, _ in entries[1:]:
                cross_dropped[i] += 1
        for i, _ in entries:
            if availability[i] > 0:
                availability[i] -= 1

    selected_before = [len(sel) for sel in selected]
    shortfall_before = [max(0, plans[i].quota - selected_before[i]) for i in range(n)]
    total_selected = sum(selected_before)
    deficit = max(0, target_prompts - total_selected)
    redistributed_in = [0] * n

    selected_keys = {p.dedup_key for sel in selected for p in sel}
    surplus_clean: list[deque[SampledPrompt]] = []
    for pool in surplus:
        clean: deque[SampledPrompt] = deque()
        for prompt in pool:
            if prompt.dedup_key not in selected_keys:
                clean.append(prompt)
        surplus_clean.append(clean)

    if deficit > 0 and redistribute_shortfall:
        active = [i for i in range(n) if surplus_clean[i]]
        while deficit > 0 and active:
            active_weights = [weights[i] if weights[i] > 0 else 1.0 for i in active]
            allocations = allocate_quotas(deficit, active_weights)
            progressed = 0
            for idx, want in zip(list(active), allocations):
                pool = surplus_clean[idx]
                take = 0
                while take < want and pool:
                    prompt = pool.popleft()
                    if prompt.dedup_key in selected_keys:
                        continue
                    selected_keys.add(prompt.dedup_key)
                    selected[idx].append(prompt)
                    take += 1
                    progressed += 1
                    deficit -= 1
                redistributed_in[idx] += take
            active = [i for i in active if surplus_clean[i] and deficit > 0]
            if progressed == 0:
                break

    if curriculum_seed is not None:
        # Preserve the exact deduplicated source counts. Allocate less flexible sources
        # first and carry the remaining global length targets forward to avoid rounding
        # the same tiny quotas up in every source.
        remaining_lengths = allocate_length_stratified_quotas(sum(map(len, selected)))

        def bucket_count(idx: int) -> int:
            return len({p.length_bucket for pool in (selected[idx], surplus_clean[idx]) for p in pool})

        for i in sorted(range(n), key=bucket_count):
            if not selected[i]:
                continue
            if surplus_clean[i]:
                choice = _CurriculumReservoir(len(selected[i]), curriculum_seed + i, remaining_lengths)
                for pool in (selected[i], surplus_clean[i]):
                    for prompt in pool:
                        choice.add(prompt, prompt.length_bucket, prompt.curriculum_weight)
                selected[i] = choice.items()
            for prompt in selected[i]:
                bucket = prompt.length_bucket
                remaining_lengths[bucket] = max(0, remaining_lengths[bucket] - 1)

    surplus_unused = [len(pool) for pool in surplus_clean]
    stats: dict[str, dict[str, Any]] = {}
    for i, plan in enumerate(plans):
        stats[plan.spec.name] = {
            "within_source_duplicates": within_dups[i],
            "unique_candidates": len(unique_lists[i]),
            "selected_before_redistribution": selected_before[i],
            "shortfall_before_redistribution": shortfall_before[i],
            "redistributed_in": redistributed_in[i],
            "cross_source_duplicates_dropped": cross_dropped[i],
            "surplus_unused": surplus_unused[i],
        }
    selected_by_name = {plans[i].spec.name: selected[i] for i in range(n)}
    return selected_by_name, stats


def _normalize_local_sources(local_sources: Any, specs: Sequence[SourcePoolSpec] = MIXTURE_SPECS) -> dict[str, Any]:
    if local_sources is None:
        return {}
    if not isinstance(local_sources, Mapping):
        raise TypeError("local_sources must be a mapping of source name to local path(s)")
    out: dict[str, Any] = {}
    names = {s.name for s in specs}
    for raw_key, value in local_sources.items():
        key = str(raw_key)
        name = SOURCE_NAME_ALIASES.get(key, key)
        if name not in names:
            raise ValueError(
                f"Unknown source name {raw_key!r} in local_sources; valid names: {sorted(names)}"
            )
        if name in out:
            raise ValueError(f"Duplicate local source mapping for {name!r}")
        if isinstance(value, Mapping):
            value = value.get("paths", value.get("path"))
        if value is None or value is False:
            out[name] = None
        elif isinstance(value, (str, os.PathLike)):
            out[name] = os.fspath(value)
        elif isinstance(value, (list, tuple)):
            out[name] = [os.fspath(v) for v in value if v is not None]
        else:
            raise TypeError(
                f"Local source {name!r} must map to a path, list of paths, null/false, "
                f"or an object with path/paths; got {type(value).__name__}"
            )
    return out


def _normalize_hf_files_override(mapping: Any, specs: Sequence[SourcePoolSpec] = MIXTURE_SPECS) -> dict[str, list[str]]:
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise TypeError("hf_files_override must be a mapping of source name to file list or glob")
    out: dict[str, list[str]] = {}
    names = {s.name for s in specs}
    for raw_key, value in mapping.items():
        key = str(raw_key)
        name = SOURCE_NAME_ALIASES.get(key, key)
        if name not in names:
            raise ValueError(
                f"Unknown source name {raw_key!r} in hf_files_override; valid names: {sorted(names)}"
            )
        if value is None:
            continue
        if isinstance(value, (str, os.PathLike)):
            out[name] = [os.fspath(value)]
        elif isinstance(value, (list, tuple)):
            out[name] = [os.fspath(x) for x in value]
        else:
            raise TypeError(
                f"hf_files_override for {name!r} must be a string or list of strings; "
                f"got {type(value).__name__}"
            )
    return out


def resolve_target_prompts(
    target_prompts: int | None = None,
    target_continuation_tokens: int = DEFAULT_TARGET_CONTINUATION_TOKENS,
    avg_continuation_tokens: float = DEFAULT_AVG_CONTINUATION_TOKENS,
) -> int:
    """Resolve the prompt count from an explicit count or continuation-token budget."""
    if target_prompts is not None:
        value = int(target_prompts)
        if value < 0:
            raise ValueError(f"target_prompts must be >= 0, got {target_prompts}")
        return value
    if target_continuation_tokens is None or target_continuation_tokens <= 0:
        raise ValueError(
            f"target_continuation_tokens must be > 0, got {target_continuation_tokens}"
        )
    if avg_continuation_tokens is None or avg_continuation_tokens <= 0:
        raise ValueError(f"avg_continuation_tokens must be > 0, got {avg_continuation_tokens}")
    return round(float(target_continuation_tokens) / float(avg_continuation_tokens))


def _percentile(sorted_values: Sequence[int], q: float) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo))


def _summarize_lengths(lengths: Sequence[int]) -> dict[str, Any]:
    n = len(lengths)
    if n == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": 0.0,
            "median": None,
            "p95": None,
            "p99": None,
            "total_tokens": 0,
        }
    ordered = sorted(int(x) for x in lengths)
    total = sum(ordered)
    return {
        "count": n,
        "min": ordered[0],
        "max": ordered[-1],
        "mean": round(total / n, 3),
        "median": round(_percentile(ordered, 0.5), 2),
        "p95": round(_percentile(ordered, 0.95), 2),
        "p99": round(_percentile(ordered, 0.99), 2),
        "total_tokens": total,
    }


def _length_histogram(lengths: Sequence[int]) -> dict[str, int]:
    histogram = {label: 0 for label in _LEN_BIN_LABELS}
    histogram["other"] = 0
    for value in lengths:
        placed = False
        for idx in range(len(_LEN_BIN_EDGES) - 1):
            if _LEN_BIN_EDGES[idx] <= value < _LEN_BIN_EDGES[idx + 1]:
                histogram[_LEN_BIN_LABELS[idx]] += 1
                placed = True
                break
        if not placed:
            histogram["other"] += 1
    return histogram


def _curriculum_metadata(mixture: str, prompts: Sequence[SampledPrompt]) -> dict[str, Any]:
    counts = dict.fromkeys(LONGCTX_LENGTH_BUCKETS, 0)
    totals = dict.fromkeys(("has_tool_calls", "has_unified_diff", "is_multi_turn", "num_turns"), 0)
    for prompt in prompts:
        signals = prompt.signals or classify_prompt_signals(prompt.messages, prompt.tools, prompt.prompt_len)
        counts[signals["length_bucket"]] += 1
        for name in totals:
            totals[name] += signals[name]
    return {"mixture": mixture, "length_bucket_counts": counts, "curriculum_signals": totals}


def load_tokenizer(tokenizer_name_or_path: str) -> Any:
    """Load a tokenizer by local path or Hub id and attach ``chat_template.jinja`` if needed."""
    path_str = str(tokenizer_name_or_path)
    looks_local = (
        os.path.isabs(path_str)
        or path_str.startswith(".")
        or os.sep in path_str
        or (os.altsep is not None and os.altsep in path_str)
    )
    if looks_local and not os.path.exists(path_str):
        raise FileNotFoundError(
            f"Tokenizer path does not exist: {path_str!r}. "
            f"Pass --tokenizer with a valid local checkpoint directory or Hub id."
        )
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The `transformers` package is required to load the tokenizer and chat template. "
            "Install with `pip install transformers`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(path_str, trust_remote_code=True, use_fast=True)

    if not getattr(tokenizer, "chat_template", None) and os.path.isdir(path_str):
        jinja_path = os.path.join(path_str, "chat_template.jinja")
        if os.path.isfile(jinja_path):
            with open(jinja_path, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()
    return tokenizer


def _write_json_atomic(path: str, payload: Mapping[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def _clean_old_outputs(output_dir: str) -> None:
    for name in os.listdir(output_dir):
        full = os.path.join(output_dir, name)
        if not os.path.isfile(full):
            continue
        if (name.startswith("prompts_shard_") and name.endswith(".jsonl")) or name == "prompts.jsonl":
            try:
                os.remove(full)
            except OSError:
                pass


def build_prompt_pool(
    output_dir: str | os.PathLike[str],
    *,
    tokenizer: Any | None = None,
    tokenizer_name_or_path: str = DEFAULT_TOKENIZER_PATH,
    target_prompts: int | None = None,
    target_continuation_tokens: int = DEFAULT_TARGET_CONTINUATION_TOKENS,
    avg_continuation_tokens: float = DEFAULT_AVG_CONTINUATION_TOKENS,
    mixture: str = "solospec_default",
    min_prompt_len: int = MIN_PROMPT_TOKENS,
    max_prompt_len: int | None = None,
    think_prob: float = DEFAULT_THINK_PROB,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    seed: int = DEFAULT_SEED,
    shard_size: int = DEFAULT_SHARD_SIZE,
    num_workers: int | None = None,
    max_scan_multiplier: float | None = 8.0,
    max_scan_bytes: int | None = None,
    dedup_overprovision: float = 1.5,
    http_timeout: float = 300.0,
    local_sources: Any = None,
    hf_files_override: Any = None,
    allow_skip_gated: bool = False,
    redistribute_shortfall: bool = True,
    overwrite: bool = False,
    write_merged_jsonl: bool = False,
    token: str | None = None,
) -> dict[str, Any]:
    """Build the shuffled prompt-pool JSONL shards and ``manifest.json``.

    The function:
      1. Resolves target prompt count from ``target_prompts`` or
         ``target_continuation_tokens / avg_continuation_tokens``.
      2. Probes source accessibility (gated Nemotron v2 sources require accepted Hub terms) and
         optionally skips gated/unavailable sources with weights renormalized proportionally.
      3. Allocates exact per-source quotas with largest remainder.
      4. Streams every source file in parallel using deterministic per-file reservoir sampling over
         valid, filtered prompts.
      5. Deduplicates across all sources and enforces per-source exact quotas, optionally
         redistributing any remaining deficit across surplus pools.
      6. Deterministically shuffles records and writes JSONL shards plus a detailed manifest.

    Each record is compatible with SoloSpec's ``PromptStream`` (``messages`` field) and
    Model-Optimizer's ``generate_corpus.py --prompts`` (``messages``/``source_id`` fields).
    """
    specs = get_mixture_specs(mixture)
    use_curriculum = mixture == "agentic_swe_longctx"
    max_prompt_len = _prompt_limit(mixture, max_prompt_len)
    if min_prompt_len < 1:
        raise ValueError(f"min_prompt_len must be >= 1, got {min_prompt_len}")
    if max_prompt_len < min_prompt_len:
        raise ValueError(
            f"max_prompt_len ({max_prompt_len}) must be >= min_prompt_len ({min_prompt_len})"
        )
    if think_prob < 0.0 or think_prob > 1.0 or math.isnan(think_prob):
        raise ValueError(f"think_prob must be in [0, 1], got {think_prob}")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    if dedup_overprovision < 1.0 or math.isnan(dedup_overprovision):
        raise ValueError(f"dedup_overprovision must be >= 1.0, got {dedup_overprovision}")
    if num_workers is not None and num_workers < 1:
        raise ValueError(f"num_workers must be >= 1 or None, got {num_workers}")
    if http_timeout is None or http_timeout <= 0:
        http_timeout = 300.0
    if max_scan_bytes is not None and max_scan_bytes <= 0:
        max_scan_bytes = None

    out_dir = os.fspath(output_dir)
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        raise NotADirectoryError(f"Output path exists and is not a directory: {out_dir}")
    if os.path.isdir(out_dir) and not overwrite:
        existing = [
            name
            for name in os.listdir(out_dir)
            if name == "manifest.json"
            or name == "prompts.jsonl"
            or (name.startswith("prompts_shard_") and name.endswith(".jsonl"))
        ]
        if existing:
            raise FileExistsError(
                f"Output directory {out_dir!r} already contains prompt pool artifacts "
                f"({', '.join(sorted(existing)[:5])}{'...' if len(existing) > 5 else ''}); "
                f"pass overwrite=True / --overwrite to replace them."
            )
    os.makedirs(out_dir, exist_ok=True)
    if overwrite:
        _clean_old_outputs(out_dir)

    target = resolve_target_prompts(
        target_prompts, target_continuation_tokens, avg_continuation_tokens
    )
    local_map = _normalize_local_sources(local_sources, specs)
    hf_files_map = _normalize_hf_files_override(hf_files_override, specs)

    tokenizer_label = (
        tokenizer_name_or_path
        if tokenizer is None
        else str(getattr(tokenizer, "name_or_path", "") or "<provided>")
    )
    generated_at = datetime.now(UTC).isoformat()

    # Empty pool is a valid edge case: avoid tokenizer/network work entirely.
    if target == 0:
        empty_totals = {
            "rows_scanned": 0,
            "valid_rows": 0,
            "reservoir_candidates": 0,
            "unique_candidates": 0,
            "within_source_duplicates": 0,
            "cross_source_duplicates": 0,
            "surplus_unused": 0,
            "skip_reasons": {},
            "prompt_len": _summarize_lengths([]),
            "prompt_len_histogram": _length_histogram([]),
            "prompt_tokens_total": 0,
            "thinking_count": 0,
            "thinking_fraction": 0.0,
            "tools_count": 0,
            "estimated_continuation_tokens": 0.0,
            "estimated_max_continuation_tokens": 0,
            "target_shortfall": 0,
        }
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "generated_at": generated_at,
            "output_dir": out_dir,
            "manifest_path": manifest_path,
            "tokenizer": tokenizer_label,
            "seed": seed,
            "target_prompts": 0,
            "actual_prompts": 0,
            "target_continuation_tokens": target_continuation_tokens,
            "avg_continuation_tokens": avg_continuation_tokens,
            "estimated_continuation_tokens": 0.0,
            "max_new_tokens": MAX_NEW_TOKENS,
            "min_prompt_len": min_prompt_len,
            "max_prompt_len": max_prompt_len,
            "think_prob": think_prob,
            "reasoning_effort": reasoning_effort,
            "shard_size": shard_size,
            "redistribute_shortfall": redistribute_shortfall,
            "shards": [],
            "merged_jsonl": None,
            **_curriculum_metadata(mixture, ()),
            "mixture_weights_requested": {s.name: s.weight for s in specs},
            "mixture_weights_effective": {},
            "skipped_sources": [],
            "total_shortfall": 0,
            "sources": {
                s.name: {
                    "status": "not_needed",
                    "repo_id": s.repo_id,
                    "gated": s.gated,
                    "schema_hint": s.schema_hint,
                    "weight_requested": s.weight,
                    "weight_effective": 0.0,
                    "planned_quota": 0,
                    "final_selected": 0,
                }
                for s in specs
            },
            "totals": empty_totals,
        }
        _write_json_atomic(manifest_path, manifest)
        return manifest

    tokenizer_obj = tokenizer if tokenizer is not None else load_tokenizer(str(tokenizer_name_or_path))

    # Resolve accessible sources and concrete file lists.
    plans_raw: list[_SourcePlan] = []
    skipped_sources: list[dict[str, Any]] = []
    skipped_by_name: dict[str, dict[str, Any]] = {}

    for spec_index, spec in enumerate(specs):
        local_val = local_map.get(spec.name, _MISSING)

        if local_val is None or local_val is False:
            if allow_skip_gated:
                info = {
                    "source": spec.name,
                    "reason": "local_unavailable",
                    "message": f"Source {spec.name!r} marked unavailable in local_sources",
                }
                skipped_sources.append(info)
                skipped_by_name[spec.name] = info
                logger.warning("Skipping %s: local source unavailable", spec.name)
                continue
            raise RuntimeError(
                f"Source {spec.name!r} is marked unavailable in local_sources; "
                f"pass allow_skip_gated=True / --allow-skip-gated to skip it and renormalize weights."
            )

        if local_val is not _MISSING:
            raw_items = _local_input_items(local_val)
            if not raw_items:
                raise RuntimeError(f"Local source {spec.name!r} has an empty path list")
            for item in raw_items:
                if not any(ch in item for ch in "*?[") and not os.path.exists(item):
                    raise FileNotFoundError(f"Local source {spec.name!r} path not found: {item}")
            resolved = _expand_local_paths(local_val)
            if not resolved:
                raise RuntimeError(
                    f"Local source {spec.name!r} has no supported files under {local_val!r}"
                )
            file_sizes: list[int | None] = []
            for fp in resolved:
                if os.path.isdir(fp):
                    file_sizes.append(None)
                else:
                    try:
                        file_sizes.append(os.path.getsize(fp))
                    except OSError:
                        file_sizes.append(None)
            plans_raw.append(
                _SourcePlan(
                    spec=spec,
                    spec_index=spec_index,
                    local=True,
                    files=resolved,
                    file_sizes=file_sizes,
                )
            )
            continue

        files_override = hf_files_map.get(spec.name)
        probe = probe_source_access(
            spec,
            files=files_override,
            token=token,
            timeout=30.0,
        )
        if probe["accessible"]:
            resolved = list(probe["resolved_files"])
            if not resolved:
                raise RuntimeError(f"Source {spec.name!r} resolved to no files")
            probe_files = probe.get("files", [])
            if len(probe_files) == len(resolved):
                file_sizes = [
                    entry.get("size") if entry.get("ok") else None for entry in probe_files
                ]
            else:
                file_sizes = [None] * len(resolved)
            plans_raw.append(
                _SourcePlan(
                    spec=spec,
                    spec_index=spec_index,
                    local=False,
                    files=resolved,
                    file_sizes=file_sizes,
                )
            )
        elif probe["status"] in ("gated", "unauthorized") or (
            spec.gated and probe["status"] in ("missing_files", "connection_error")
        ):
            if allow_skip_gated:
                info = {
                    "source": spec.name,
                    "reason": probe["status"],
                    "message": probe.get("message"),
                }
                skipped_sources.append(info)
                skipped_by_name[spec.name] = info
                logger.warning(
                    "Skipping %s (%s): %s",
                    spec.name,
                    probe["status"],
                    probe.get("actionable_message") or probe.get("message"),
                )
                continue
            status_code = 403 if probe["status"] in ("gated", "missing_files", "connection_error") else 401
            first_file = None
            if probe.get("files"):
                first_file = probe["files"][0].get("file")
            raise DatasetAccessError(
                spec.repo_id, status_code, file=first_file, detail=probe.get("message")
            )
        else:
            raise RuntimeError(
                f"Source {spec.name!r} is not accessible (status={probe['status']}): "
                f"{probe.get('message')}"
            )

    if not plans_raw:
        raise RuntimeError("No accessible prompt sources remain for the requested mixture")

    # Effective mixture weights and exact integer quotas.
    raw_weight_sum = sum(p.spec.weight for p in plans_raw)
    if raw_weight_sum <= 0:
        raise RuntimeError("Accessible source weights sum to zero")
    effective_weights = [p.spec.weight / raw_weight_sum for p in plans_raw]
    quotas = allocate_quotas(target, effective_weights)
    for plan, eff_w, quota in zip(plans_raw, effective_weights, quotas):
        plan.effective_weight = eff_w
        plan.quota = int(quota)

    # Per-file quotas, reservoir capacities, and work tasks.
    tasks: list[_FileTask] = []
    file_plans_summary: dict[tuple[int, int], dict[str, Any]] = {}
    for plan in plans_raw:
        active_indices = [
            i
            for i, (_, size) in enumerate(zip(plan.files, plan.file_sizes))
            if size is None or size > 0
        ]
        file_quotas = [0] * len(plan.files)
        if plan.quota > 0 and active_indices:
            allocated = allocate_quotas(plan.quota, [1.0] * len(active_indices))
            for idx, fq in zip(active_indices, allocated):
                file_quotas[idx] = int(fq)
        plan.file_quotas = file_quotas

        for file_index, (filename, size) in enumerate(zip(plan.files, plan.file_sizes)):
            fq = file_quotas[file_index]
            if fq <= 0:
                file_plans_summary[(plan.spec_index, file_index)] = {
                    "file": filename,
                    "file_quota": 0,
                    "status": "skipped_empty_file_or_zero_quota",
                }
                continue
            capacity = max(fq + 1, math.ceil(fq * dedup_overprovision) + 2)
            max_scan = _compute_max_scan_records(fq, max_scan_multiplier)
            tasks.append(
                _FileTask(
                    spec_index=plan.spec_index,
                    file_index=file_index,
                    spec=plan.spec,
                    filename=filename,
                    local=plan.local,
                    file_quota=fq,
                    reservoir_capacity=capacity,
                    max_scan_records=max_scan,
                    max_scan_bytes=max_scan_bytes,
                    tokenizer=tokenizer_obj,
                    min_prompt_len=min_prompt_len,
                    max_prompt_len=max_prompt_len,
                    think_prob=think_prob,
                    reasoning_effort=reasoning_effort,
                    seed=seed,
                    token=token,
                    http_timeout=http_timeout,
                    file_size=size,
                    use_curriculum=use_curriculum,
                )
            )

    # Parallel streaming, filtering, and reservoir sampling across files and sources.
    file_results: dict[tuple[int, int], dict[str, Any]] = {}
    if tasks:
        default_workers = min(16, max(1, os.cpu_count() or 1))
        workers = num_workers if num_workers is not None else default_workers
        workers = max(1, min(workers, len(tasks)))
        logger.info(
            "Sampling %d prompt sources across %d files with %d worker threads",
            len(plans_raw),
            len(tasks),
            workers,
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {executor.submit(_process_file_task, task): task for task in tasks}
            for future in as_completed(future_map):
                task = future_map[future]
                try:
                    result = future.result()
                except Exception as exc:
                    logger.error(
                        "File task failed for source=%s file=%s: %s",
                        task.spec.name,
                        task.filename,
                        exc,
                    )
                    raise
                key = (task.spec_index, task.file_index)
                file_results[key] = result
                logger.info(
                    "Finished %s/%s: rows=%d valid=%d reservoir=%d/cap=%d (%.1fs)",
                    task.spec.name,
                    os.path.basename(task.filename),
                    result["rows_scanned"],
                    result["valid_rows"],
                    len(result["reservoir"]),
                    result["reservoir_capacity"],
                    result["elapsed_seconds"],
                )

    # Aggregate per-source candidates and base statistics.
    source_candidates: dict[str, list[SampledPrompt]] = {}
    source_base_stats: dict[str, dict[str, Any]] = {}
    for plan in plans_raw:
        name = plan.spec.name
        candidates: list[SampledPrompt] = []
        rows_scanned = 0
        valid_rows = 0
        skip_total: Counter = Counter()
        reservoir_total = 0
        file_details: list[dict[str, Any]] = []

        for file_index, filename in enumerate(plan.files):
            size = plan.file_sizes[file_index] if file_index < len(plan.file_sizes) else None
            planned_fq = (
                plan.file_quotas[file_index] if file_index < len(plan.file_quotas) else 0
            )
            result = file_results.get((plan.spec_index, file_index))
            if result is None:
                file_details.append(
                    {
                        "file": filename,
                        "local": plan.local,
                        "size_bytes": size,
                        "planned_file_quota": planned_fq,
                        "reservoir_capacity": 0,
                        "max_scan_records": 0,
                        "rows_scanned": 0,
                        "valid_rows": 0,
                        "reservoir_size": 0,
                        "skip_reasons": {},
                        "elapsed_seconds": 0.0,
                        "status": "skipped_empty_file_or_zero_quota",
                    }
                )
                continue
            candidates.extend(result["reservoir"])
            rows_scanned += int(result["rows_scanned"])
            valid_rows += int(result["valid_rows"])
            skip_total.update(result["skip_reasons"])
            reservoir_total += len(result["reservoir"])
            file_details.append(
                {
                    "file": filename,
                    "local": plan.local,
                    "size_bytes": size,
                    "planned_file_quota": planned_fq,
                    "reservoir_capacity": result.get("reservoir_capacity"),
                    "max_scan_records": result.get("max_scan_records"),
                    "rows_scanned": int(result["rows_scanned"]),
                    "valid_rows": int(result["valid_rows"]),
                    "reservoir_size": len(result["reservoir"]),
                    "skip_reasons": dict(sorted(result["skip_reasons"].items())),
                    "elapsed_seconds": round(float(result.get("elapsed_seconds", 0.0)), 3),
                    "status": "processed",
                }
            )

        source_candidates[name] = candidates
        source_base_stats[name] = {
            "rows_scanned": rows_scanned,
            "valid_rows": valid_rows,
            "skip_reasons": skip_total,
            "reservoir_candidates": reservoir_total,
            "files": file_details,
        }

    # Cross-source deduplication and exact quota enforcement.
    selected_by_name, selection_stats = _select_prompts_with_exact_quotas(
        plans_raw,
        source_candidates,
        effective_weights,
        target,
        redistribute_shortfall,
        curriculum_seed=seed if use_curriculum else None,
    )

    all_selected: list[SampledPrompt] = []
    for plan in plans_raw:
        all_selected.extend(selected_by_name[plan.spec.name])
    total_selected = len(all_selected)

    shuffle_rng = random.Random((int(seed) ^ 0x5EED) & 0xFFFFFFFFFFFFFFFF)
    shuffle_rng.shuffle(all_selected)

    # Build per-source reports.
    built_reports: dict[str, dict[str, Any]] = {}
    for plan, eff_w in zip(plans_raw, effective_weights):
        name = plan.spec.name
        final_prompts = selected_by_name[name]
        lengths = [p.prompt_len for p in final_prompts]
        thinking_count = sum(1 for p in final_prompts if p.thinking)
        tools_count = sum(1 for p in final_prompts if p.tools)
        sel_stat = selection_stats[name]
        base_stat = source_base_stats[name]
        final_count = len(final_prompts)
        built_reports[name] = {
            "status": "built",
            "repo_id": plan.spec.repo_id,
            "gated": plan.spec.gated,
            "schema_hint": plan.spec.schema_hint,
            "local": plan.local,
            "weight_requested": plan.spec.weight,
            "weight_effective": round(float(eff_w), 12),
            "planned_quota": plan.quota,
            "final_selected": final_count,
            "selected_before_redistribution": sel_stat["selected_before_redistribution"],
            "shortfall_before_redistribution": sel_stat["shortfall_before_redistribution"],
            "redistributed_in": sel_stat["redistributed_in"],
            "delta_vs_quota": final_count - plan.quota,
            "rows_scanned": base_stat["rows_scanned"],
            "valid_rows": base_stat["valid_rows"],
            "reservoir_candidates": base_stat["reservoir_candidates"],
            "unique_candidates": sel_stat["unique_candidates"],
            "within_source_duplicates": sel_stat["within_source_duplicates"],
            "cross_source_duplicates_dropped": sel_stat["cross_source_duplicates_dropped"],
            "surplus_unused": sel_stat["surplus_unused"],
            "skip_reasons": dict(sorted(base_stat["skip_reasons"].items())),
            "thinking_count": thinking_count,
            "thinking_fraction": round(thinking_count / final_count, 6) if final_count else 0.0,
            "tools_count": tools_count,
            "prompt_len": _summarize_lengths(lengths),
            "prompt_len_histogram": _length_histogram(lengths),
            "estimated_continuation_tokens": round(final_count * avg_continuation_tokens, 2),
            "files": base_stat["files"],
        }

    # Global totals.
    total_skip: Counter = Counter()
    for plan in plans_raw:
        total_skip.update(source_base_stats[plan.spec.name]["skip_reasons"])

    all_lengths = [p.prompt_len for p in all_selected]
    prompt_summary = _summarize_lengths(all_lengths)
    thinking_total = sum(1 for p in all_selected if p.thinking)
    tools_total = sum(1 for p in all_selected if p.tools)
    totals = {
        "rows_scanned": sum(r["rows_scanned"] for r in built_reports.values()),
        "valid_rows": sum(r["valid_rows"] for r in built_reports.values()),
        "reservoir_candidates": sum(r["reservoir_candidates"] for r in built_reports.values()),
        "unique_candidates": sum(r["unique_candidates"] for r in built_reports.values()),
        "within_source_duplicates": sum(
            r["within_source_duplicates"] for r in built_reports.values()
        ),
        "cross_source_duplicates": sum(
            r["cross_source_duplicates_dropped"] for r in built_reports.values()
        ),
        "surplus_unused": sum(r["surplus_unused"] for r in built_reports.values()),
        "skip_reasons": dict(sorted(total_skip.items())),
        "prompt_len": prompt_summary,
        "prompt_len_histogram": _length_histogram(all_lengths),
        "prompt_tokens_total": prompt_summary["total_tokens"],
        "thinking_count": thinking_total,
        "thinking_fraction": round(thinking_total / total_selected, 6) if total_selected else 0.0,
        "tools_count": tools_total,
        "estimated_continuation_tokens": round(total_selected * avg_continuation_tokens, 2),
        "estimated_max_continuation_tokens": total_selected * MAX_NEW_TOKENS,
        "target_shortfall": max(0, target - total_selected),
    }

    # Write sharded JSONL output.
    shard_entries: list[dict[str, Any]] = []
    if all_selected:
        for shard_index, start in enumerate(range(0, total_selected, shard_size)):
            chunk = all_selected[start : start + shard_size]
            shard_name = f"prompts_shard_{shard_index:05d}.jsonl"
            shard_path = os.path.join(out_dir, shard_name)
            with open(shard_path, "w", encoding="utf-8") as f:
                for prompt in chunk:
                    f.write(
                        json.dumps(
                            prompt.to_record(), ensure_ascii=False, separators=(",", ":")
                        )
                    )
                    f.write("\n")
            shard_entries.append(
                {
                    "file": shard_name,
                    "records": len(chunk),
                    "bytes": os.path.getsize(shard_path),
                }
            )

    merged_jsonl_name: str | None = None
    if write_merged_jsonl:
        merged_jsonl_name = "prompts.jsonl"
        merged_path = os.path.join(out_dir, merged_jsonl_name)
        with open(merged_path, "w", encoding="utf-8") as f:
            for prompt in all_selected:
                f.write(
                    json.dumps(prompt.to_record(), ensure_ascii=False, separators=(",", ":"))
                )
                f.write("\n")

    # Assemble manifest across all requested sources (built or skipped).
    sources_manifest: dict[str, dict[str, Any]] = {}
    for spec in specs:
        if spec.name in built_reports:
            sources_manifest[spec.name] = built_reports[spec.name]
        else:
            skip_info = skipped_by_name.get(spec.name, {})
            sources_manifest[spec.name] = {
                "status": "skipped",
                "repo_id": spec.repo_id,
                "gated": spec.gated,
                "schema_hint": spec.schema_hint,
                "weight_requested": spec.weight,
                "weight_effective": 0.0,
                "planned_quota": 0,
                "final_selected": 0,
                "reason": skip_info.get("reason"),
                "message": skip_info.get("message"),
            }

    manifest = {
        "schema_version": 1,
        "generated_at": generated_at,
        "output_dir": out_dir,
        "manifest_path": manifest_path,
        "tokenizer": tokenizer_label,
        "seed": seed,
        "target_prompts": target,
        "actual_prompts": total_selected,
        "total_shortfall": max(0, target - total_selected),
        "target_continuation_tokens": target_continuation_tokens,
        "avg_continuation_tokens": avg_continuation_tokens,
        "estimated_continuation_tokens": totals["estimated_continuation_tokens"],
        "max_new_tokens": MAX_NEW_TOKENS,
        "min_prompt_len": min_prompt_len,
        "max_prompt_len": max_prompt_len,
        "think_prob": think_prob,
        "reasoning_effort": reasoning_effort,
        "shard_size": shard_size,
        "redistribute_shortfall": redistribute_shortfall,
        "max_scan_multiplier": max_scan_multiplier,
        "max_scan_bytes": max_scan_bytes,
        "dedup_overprovision": dedup_overprovision,
        "shards": shard_entries,
        "merged_jsonl": merged_jsonl_name,
        **_curriculum_metadata(mixture, all_selected),
        "mixture_weights_requested": {s.name: s.weight for s in specs},
        "mixture_weights_effective": {
            plan.spec.name: round(float(eff_w), 12)
            for plan, eff_w in zip(plans_raw, effective_weights)
        },
        "skipped_sources": skipped_sources,
        "sources": sources_manifest,
        "totals": totals,
        "loader_notes": {
            "solospec": (
                "Each row contains `messages` ready for SoloSpec PromptStream. Pass the merged "
                "`prompts.jsonl` path (when --write-merged-jsonl is set) or a single shard to "
                "load_source; a directory of shards can be loaded with "
                "datasets.load_dataset('json', data_files='.../prompts_shard_*.jsonl')."
            ),
            "model_optimizer": (
                "Each shard is JSONL with `messages` and `source_id`, directly consumable by "
                "Model-Optimizer's generate_corpus.py --prompts <shard.jsonl>."
            ),
        },
    }

    _write_json_atomic(manifest_path, manifest)
    logger.info(
        "Wrote %d prompts (%d shards, estimated %.1fM continuation tokens) to %s",
        total_selected,
        len(shard_entries),
        totals["estimated_continuation_tokens"] / 1_000_000.0,
        out_dir,
    )
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_json_mapping_arg(path: str | None, flag: str) -> dict[str, Any] | None:
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise TypeError(f"{flag} must contain a JSON object mapping source names to values")
    return dict(data)


class _PromptArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None) -> argparse.Namespace:
        parsed = super().parse_args(args, namespace)
        explicit = parsed.max_prompt_len if parsed.max_prompt_len is not None else parsed.longctx_max_prompt_len
        try:
            parsed.max_prompt_len = _prompt_limit(parsed.mixture, explicit)
        except ValueError as exc:
            self.error(str(exc))
        return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = _PromptArgumentParser(
        description=(
            "Build a streaming ~150M-token prompt pool for DeepSeek-V4.1-Flash-1214 "
            "SoloSpec / DSpark training following NVIDIA's qwen3_8b.yaml mixture."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="data/solospec_150m_prompts",
        help="Directory for prompts_shard_*.jsonl and manifest.json.",
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER_PATH,
        help="DeepSeek-V4.1 tokenizer checkpoint directory or Hub id.",
    )
    parser.add_argument(
        "--target-prompts",
        type=int,
        default=None,
        help="Explicit prompt count; overrides --target-continuation-tokens.",
    )
    parser.add_argument(
        "--target-continuation-tokens",
        type=int,
        default=DEFAULT_TARGET_CONTINUATION_TOKENS,
        help="Continuation-token budget used to derive prompt count (default: 150,000,000).",
    )
    parser.add_argument(
        "--avg-continuation-tokens",
        type=float,
        default=DEFAULT_AVG_CONTINUATION_TOKENS,
        help="Average generated continuation length used for the prompt count (~1750).",
    )
    parser.add_argument("--min-prompt-len", type=int, default=MIN_PROMPT_TOKENS)
    parser.add_argument("--mixture", choices=sorted(MIXTURE_PRESETS), default="solospec_default")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--max-prompt-len", type=int, help="Defaults to 2048, or 65536 for agentic_swe_longctx.")
    limits.add_argument("--longctx-max-prompt-len", type=int, help="Explicit long-context prompt limit.")
    parser.add_argument("--think-prob", type=float, default=DEFAULT_THINK_PROB)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--max-scan-multiplier",
        type=float,
        default=8.0,
        help=(
            "Per-file reservoir scan cap as a multiple of file quota (>=1.0); "
            "set 0 or a negative value to scan full files."
        ),
    )
    parser.add_argument(
        "--max-scan-bytes",
        type=int,
        default=None,
        help="Optional soft byte budget per file scan (0 disables).",
    )
    parser.add_argument("--dedup-overprovision", type=float, default=1.5)
    parser.add_argument("--http-timeout", type=float, default=300.0)
    parser.add_argument(
        "--local-sources-json",
        default=None,
        help=(
            "JSON mapping source names from the selected mixture to local files, directories, "
            "or lists of paths. Use null/false to mark a source unavailable."
        ),
    )
    parser.add_argument(
        "--hf-files-json",
        default=None,
        help="Optional JSON mapping source names to Hub file lists or globs overriding the recipe.",
    )
    parser.add_argument(
        "--allow-skip-gated",
        action="store_true",
        help=(
            "Skip gated/unauthorized or locally unavailable sources and renormalize the remaining "
            "mixture weights proportionally."
        ),
    )
    parser.add_argument(
        "--no-redistribute-shortfall",
        action="store_true",
        help="Do not redistribute a source's shortfall into other sources' surplus pools.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output artifacts.")
    parser.add_argument(
        "--write-merged-jsonl",
        action="store_true",
        help="Also write prompts.jsonl (single concatenated JSONL file).",
    )
    parser.add_argument(
        "--check-access",
        action="store_true",
        help="Probe Hub/local accessibility for all sources and print a JSON report without building.",
    )
    parser.add_argument(
        "--check-access-out",
        default=None,
        help="Optional path to write the --check-access JSON report.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        local_sources = _load_json_mapping_arg(args.local_sources_json, "--local-sources-json")
        hf_files_override = _load_json_mapping_arg(args.hf_files_json, "--hf-files-json")

        if args.check_access:
            report = check_all_sources_access(
                local_sources=local_sources,
                mixture=args.mixture,
                hf_files_override=hf_files_override,
                allow_skip_gated=args.allow_skip_gated,
            )
            text = json.dumps(report, indent=2, ensure_ascii=False)
            print(text)
            if args.check_access_out:
                out_path = os.fspath(args.check_access_out)
                out_parent = os.path.dirname(out_path)
                if out_parent:
                    os.makedirs(out_parent, exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(text + "\n")
            return int(report.get("exit_code", 0))

        manifest = build_prompt_pool(
            args.output_dir,
            tokenizer_name_or_path=args.tokenizer,
            mixture=args.mixture,
            target_prompts=args.target_prompts,
            target_continuation_tokens=args.target_continuation_tokens,
            avg_continuation_tokens=args.avg_continuation_tokens,
            min_prompt_len=args.min_prompt_len,
            max_prompt_len=args.max_prompt_len,
            think_prob=args.think_prob,
            reasoning_effort=args.reasoning_effort,
            seed=args.seed,
            shard_size=args.shard_size,
            num_workers=args.num_workers,
            max_scan_multiplier=args.max_scan_multiplier,
            max_scan_bytes=args.max_scan_bytes,
            dedup_overprovision=args.dedup_overprovision,
            http_timeout=args.http_timeout,
            local_sources=local_sources,
            hf_files_override=hf_files_override,
            allow_skip_gated=args.allow_skip_gated,
            redistribute_shortfall=not args.no_redistribute_shortfall,
            overwrite=args.overwrite,
            write_merged_jsonl=args.write_merged_jsonl,
        )
        summary = {
            "mixture": manifest["mixture"],
            "output_dir": manifest.get("output_dir"),
            "manifest_path": manifest.get("manifest_path"),
            "target_prompts": manifest.get("target_prompts"),
            "actual_prompts": manifest.get("actual_prompts"),
            "estimated_continuation_tokens": manifest.get("estimated_continuation_tokens"),
            "thinking_fraction": manifest.get("totals", {}).get("thinking_fraction"),
            "shards": len(manifest.get("shards", [])),
            "skipped_sources": [s.get("source") for s in manifest.get("skipped_sources", [])],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        if args.log_level.upper() == "DEBUG":
            logger.exception("Prompt pool build failed")
        else:
            logger.error("Prompt pool build failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
