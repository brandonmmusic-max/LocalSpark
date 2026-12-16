# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SoloDSpark and One-Pass SoloSpec checkpoint inspection, validation, and TP-sharded weight loading."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import torch
from safetensors.torch import load_file

from hyperflare_recipes.components.litetree_solodspark import LiteTreeWeights


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .attention import OnePassMLALoRA

ALLOWED_ONEPASS_LORA_MODULES = frozenset({"wq_a", "wq_b", "wkv", "wo_b"})
REQUIRED_GLOBAL_KV_TAP_SUFFIXES = (
    "in_norm.weight",
    "q_down.weight",
    "q_norm.weight",
    "q_up.weight",
    "attn_sink",
    "o_down.weight",
    "o_up.weight",
)
_LAYER_ADAPTER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?layers\.(\d+)\.(?:self_attn|attn)\.(wq_a|wq_b|wkv|wo_b)\.lora_(A|B)\.weight$"
)


@weight_container(("in_norm", "q_down", "q_norm", "q_up", "attn_sink", "o_down", "o_up"))
@dataclass(frozen=True)
class GlobalKVTapWeights:
    """Replicated zero-VRAM read-only Global-KV cross-attention tap weights for ``mtp.2``."""

    in_norm: torch.Tensor
    q_down: torch.Tensor
    q_norm: torch.Tensor
    q_up: torch.Tensor
    attn_sink: torch.Tensor
    o_down: torch.Tensor
    o_up: torch.Tensor
    num_heads: int
    head_dim: int
    q_rank: int
    o_rank: int
    kv_source_layer: int = 20
    index_source_layer: int = 36

    @property
    def dim(self) -> int:
        return int(self.in_norm.shape[0])

    @property
    def parameter_count(self) -> int:
        return sum(
            int(t.numel())
            for t in (
                self.in_norm,
                self.q_down,
                self.q_norm,
                self.q_up,
                self.attn_sink,
                self.o_down,
                self.o_up,
            )
        )

    @classmethod
    def _validate_and_build(
        cls,
        *,
        in_norm: torch.Tensor,
        q_down: torch.Tensor,
        q_norm: torch.Tensor,
        q_up: torch.Tensor,
        attn_sink: torch.Tensor,
        o_down: torch.Tensor,
        o_up: torch.Tensor,
        head_dim: int,
        kv_source_layer: int,
        index_source_layer: int,
    ) -> "GlobalKVTapWeights":
        if in_norm.ndim != 1:
            raise ValueError(f"global_kv_tap.in_norm must be 1D, got {tuple(in_norm.shape)}")
        dim = int(in_norm.shape[0])
        if q_down.ndim != 2 or int(q_down.shape[1]) != dim:
            raise ValueError(f"global_kv_tap.q_down must have shape [q_rank, {dim}], got {tuple(q_down.shape)}")
        q_rank = int(q_down.shape[0])
        if q_norm.ndim != 1 or int(q_norm.shape[0]) != q_rank:
            raise ValueError(f"global_kv_tap.q_norm must have shape ({q_rank},), got {tuple(q_norm.shape)}")
        if q_up.ndim != 2 or int(q_up.shape[1]) != q_rank or int(q_up.shape[0]) % head_dim != 0:
            raise ValueError(
                f"global_kv_tap.q_up must have shape [H*{head_dim}, {q_rank}], got {tuple(q_up.shape)}"
            )
        num_heads = int(q_up.shape[0]) // head_dim
        if attn_sink.ndim != 1 or int(attn_sink.shape[0]) != num_heads:
            raise ValueError(
                f"global_kv_tap.attn_sink must have shape ({num_heads},), got {tuple(attn_sink.shape)}"
            )
        if o_down.ndim != 2 or int(o_down.shape[1]) != num_heads * head_dim:
            raise ValueError(
                f"global_kv_tap.o_down must have shape [o_rank, {num_heads * head_dim}], got {tuple(o_down.shape)}"
            )
        o_rank = int(o_down.shape[0])
        if o_up.ndim != 2 or tuple(o_up.shape) != (dim, o_rank):
            raise ValueError(
                f"global_kv_tap.o_up must have shape ({dim}, {o_rank}), got {tuple(o_up.shape)}"
            )
        for name, tensor in (
            ("in_norm", in_norm),
            ("q_down", q_down),
            ("q_norm", q_norm),
            ("q_up", q_up),
            ("attn_sink", attn_sink),
            ("o_down", o_down),
            ("o_up", o_up),
        ):
            if not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError(f"global_kv_tap.{name} contains non-finite values")
            record_numeric_tensor(tensor)
        return cls(
            in_norm=in_norm,
            q_down=q_down,
            q_norm=q_norm,
            q_up=q_up,
            attn_sink=attn_sink,
            o_down=o_down,
            o_up=o_up,
            num_heads=num_heads,
            head_dim=head_dim,
            q_rank=q_rank,
            o_rank=o_rank,
            kv_source_layer=int(kv_source_layer),
            index_source_layer=int(index_source_layer),
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, torch.Tensor],
        device: torch.device | str,
        *,
        prefix: str = "mtp.2.global_kv_tap",
        head_dim: int = 512,
        kv_source_layer: int = 20,
        index_source_layer: int = 36,
    ) -> "GlobalKVTapWeights":
        """Validate and upload ``GlobalKVTap`` tensors to persistent zero-offset device storage."""
        dev = torch.device(device)
        key_prefix = f"{prefix}." if prefix else ""
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in tensors]
        if missing:
            raise KeyError(f"GlobalKVTap missing required tensors: {missing}")

        def _upload(suffix: str, dtype: torch.dtype) -> torch.Tensor:
            src = tensors[f"{key_prefix}{suffix}"]
            return persistent_copy(src.detach().to(device=dev, dtype=dtype).contiguous())

        return cls._validate_and_build(
            in_norm=_upload("in_norm.weight", torch.bfloat16),
            q_down=_upload("q_down.weight", torch.bfloat16),
            q_norm=_upload("q_norm.weight", torch.bfloat16),
            q_up=_upload("q_up.weight", torch.bfloat16),
            attn_sink=_upload("attn_sink", torch.float32),
            o_down=_upload("o_down.weight", torch.bfloat16),
            o_up=_upload("o_up.weight", torch.bfloat16),
            head_dim=head_dim,
            kv_source_layer=kv_source_layer,
            index_source_layer=index_source_layer,
        )

    @classmethod
    def load_from_loader(
        cls,
        loader,
        *,
        prefix: str = "mtp.2.global_kv_tap",
        head_dim: int = 512,
        kv_source_layer: int = 20,
        index_source_layer: int = 36,
    ) -> "GlobalKVTapWeights | None":
        """Load optional ``GlobalKVTap`` tensors from a weight loader; return ``None`` when absent."""
        sources = getattr(loader, "_sources", None)
        if not isinstance(sources, Mapping):
            return None
        key_prefix = f"{prefix}."
        present = [s for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" in sources]
        if not present:
            return None
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in sources]
        if missing:
            raise KeyError(f"Incomplete GlobalKVTap tensor set in checkpoint; missing: {missing}")
        return cls._validate_and_build(
            in_norm=loader.load_tensor(f"{key_prefix}in_norm.weight", dtype=torch.bfloat16),
            q_down=loader.load_tensor(f"{key_prefix}q_down.weight", dtype=torch.bfloat16),
            q_norm=loader.load_tensor(f"{key_prefix}q_norm.weight", dtype=torch.bfloat16),
            q_up=loader.load_tensor(f"{key_prefix}q_up.weight", dtype=torch.bfloat16),
            attn_sink=loader.load_tensor(f"{key_prefix}attn_sink", dtype=torch.float32),
            o_down=loader.load_tensor(f"{key_prefix}o_down.weight", dtype=torch.bfloat16),
            o_up=loader.load_tensor(f"{key_prefix}o_up.weight", dtype=torch.bfloat16),
            head_dim=head_dim,
            kv_source_layer=kv_source_layer,
            index_source_layer=index_source_layer,
        )


def _verify_manifest_digests(root: Path, manifest_name: str) -> dict[str, Any] | None:
    manifest_path = root / manifest_name
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digests = manifest.get("files_sha256")
    if isinstance(digests, Mapping):
        for rel_path, expected in digests.items():
            target = root / str(rel_path)
            if not target.is_file():
                raise FileNotFoundError(f"{manifest_name} references missing file: {target}")
            actual = file_sha256(target)
            if actual != str(expected):
                raise ValueError(
                    f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
                )
    return manifest


def _composite_directory_sha256(root: Path, rel_files: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for rel in sorted(rel_files):
        target = root / rel
        if target.is_file():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(file_sha256(target).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


_MTP_MERGED_SUBDIRS = ("", "stage1_v2_mtp_merged", "stage1_mtp_merged", "mtp_merged")


def resolve_mtp_merged_dir(checkpoint_dir: str | Path) -> Path | None:
    """Return the directory containing ``mtp_merged.safetensors`` under ``checkpoint_dir``, or ``None``."""
    root = Path(checkpoint_dir).expanduser()
    for rel in _MTP_MERGED_SUBDIRS:
        cand = root / rel if rel else root
        if (cand / "mtp_merged.safetensors").is_file():
            return cand
    return None


def _extract_solodspark_runtime_options(
    manifest: Mapping[str, Any] | None,
    merge_manifest: Mapping[str, Any] | None,
    litetree_config: Mapping[str, Any] | None,
    *,
    has_litetree: bool,
) -> dict[str, Any]:
    """Extract ``carry_enabled``, ``block_len``, and ``passes`` from checkpoint metadata.

    Defaults ``carry_enabled`` to ``False`` when metadata explicitly sets ``carry_enabled: false``
    or specifies ``block_len == 8`` or ``passes == 1`` (or when no ``litetree/`` directory exists).
    """
    containers: list[Mapping[str, Any]] = []
    for src in (manifest, merge_manifest, litetree_config):
        if not isinstance(src, Mapping):
            continue
        containers.append(src)
        for nested_key in ("solodspark", "localspark", "training", "stage1", "runtime"):
            nested = src.get(nested_key)
            if isinstance(nested, Mapping):
                containers.append(nested)

    block_len: int | None = None
    passes: int | None = None
    explicit_carry: bool | None = None
    for box in containers:
        if block_len is None:
            for key in ("block_len", "draft_block_len", "dspark_block_len"):
                val = box.get(key)
                if val is not None and not isinstance(val, bool):
                    block_len = int(val)
                    break
        if passes is None:
            for key in ("passes", "num_passes", "draft_passes"):
                val = box.get(key)
                if val is not None and not isinstance(val, bool):
                    passes = int(val)
                    break
        if explicit_carry is None:
            for key in ("carry_enabled", "use_carry", "prediction_carry"):
                val = box.get(key)
                if isinstance(val, bool):
                    explicit_carry = val
                    break

    lt_depth = None
    if isinstance(litetree_config, Mapping) and litetree_config.get("depth") is not None:
        lt_depth = int(litetree_config["depth"])
    if explicit_carry is not None:
        carry_enabled = bool(explicit_carry)
    elif not has_litetree or block_len == 8 or passes == 1 or (lt_depth is not None and lt_depth <= 8):
        carry_enabled = False
    else:
        carry_enabled = True
    return {
        "carry_enabled": carry_enabled,
        "block_len": block_len,
        "passes": passes,
    }


def inspect_solodspark_checkpoint(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
    require_litetree: bool = False,
) -> dict[str, Any]:
    """Validate a SoloDSpark checkpoint directory (tree and/or merged MTP) and return its manifest summary."""
    root = Path(checkpoint_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"SoloDSpark checkpoint directory does not exist: {root}")
    lt_dir = root / "litetree"
    cfg_path = lt_dir / "config.json"
    head_path = lt_dir / "head.safetensors"
    has_litetree = cfg_path.is_file() and head_path.is_file()
    mtp_dir = resolve_mtp_merged_dir(root)
    has_mtp_merged = mtp_dir is not None
    if require_litetree and not has_litetree:
        raise FileNotFoundError(
            f"SoloDSpark checkpoint requires litetree/config.json and litetree/head.safetensors under {root}"
        )
    if not has_litetree and not has_mtp_merged:
        raise FileNotFoundError(
            f"SoloDSpark checkpoint requires litetree/{{config.json,head.safetensors}} or mtp_merged.safetensors under {root}"
        )

    merge_manifest = None
    if mtp_dir is not None:
        if verify_sha256:
            merge_manifest = _verify_manifest_digests(mtp_dir, "merge_manifest.json")
        elif (mtp_dir / "merge_manifest.json").is_file():
            merge_manifest = json.loads((mtp_dir / "merge_manifest.json").read_text(encoding="utf-8"))
    manifest = None
    if verify_sha256:
        manifest = _verify_manifest_digests(root, "manifest.json")
    elif (root / "manifest.json").is_file():
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    litetree_config = json.loads(cfg_path.read_text(encoding="utf-8")) if has_litetree else None

    markov_path = lt_dir / "markov_fusion.safetensors"
    root_markov_path = root / "markov_fusion.safetensors"
    rel_files: list[str] = []
    if has_litetree:
        rel_files.extend(["litetree/config.json", "litetree/head.safetensors"])
    if mtp_dir is not None:
        rel_mtp = (mtp_dir / "mtp_merged.safetensors").relative_to(root).as_posix()
        rel_files.append(rel_mtp)
        if (mtp_dir / "merge_manifest.json").is_file():
            rel_files.append((mtp_dir / "merge_manifest.json").relative_to(root).as_posix())
    if markov_path.is_file():
        rel_files.append("litetree/markov_fusion.safetensors")
    elif root_markov_path.is_file():
        rel_files.append("markov_fusion.safetensors")
    if (root / "manifest.json").is_file():
        rel_files.append("manifest.json")

    gkv_meta = merge_manifest.get("global_kv_tap") if isinstance(merge_manifest, Mapping) else None
    runtime_opts = _extract_solodspark_runtime_options(
        manifest, merge_manifest, litetree_config, has_litetree=has_litetree
    )
    return {
        "checkpoint_dir": str(root),
        "has_litetree": has_litetree,
        "has_mtp_merged": has_mtp_merged,
        "mtp_merged_dir": None if mtp_dir is None else str(mtp_dir),
        "has_markov_fusion": markov_path.is_file() or root_markov_path.is_file(),
        "has_global_kv_tap": bool(isinstance(gkv_meta, Mapping) and gkv_meta.get("enabled", False)),
        "carry_enabled": bool(runtime_opts["carry_enabled"]),
        "block_len": runtime_opts["block_len"],
        "passes": runtime_opts["passes"],
        "merge_manifest": merge_manifest,
        "manifest": manifest,
        "checkpoint_sha256": _composite_directory_sha256(root, tuple(dict.fromkeys(rel_files))),
    }


def load_mtp_merged_overrides(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load merged ``mtp_merged.safetensors`` tensors on CPU and validate digests and finiteness."""
    root = Path(checkpoint_dir).expanduser()
    mtp_dir = resolve_mtp_merged_dir(root)
    if mtp_dir is None:
        raise FileNotFoundError(f"SoloDSpark merged MTP weights not found under {root}")
    merged_path = mtp_dir / "mtp_merged.safetensors"
    manifest = (_verify_manifest_digests(mtp_dir, "merge_manifest.json") if verify_sha256 else None) or {}
    if not manifest and (mtp_dir / "merge_manifest.json").is_file():
        manifest = json.loads((mtp_dir / "merge_manifest.json").read_text(encoding="utf-8"))
    raw = load_file(str(merged_path), device="cpu")
    tensors: dict[str, torch.Tensor] = {}
    for key, tensor in raw.items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor.float()).all()):
            raise ValueError(f"Non-finite values in merged MTP tensor {key!r}")
        # merge_stage1_mtp stores float4_e2m1fn_x2 buffers as int8 for standard safetensors compatibility.
        if tensor.dtype == torch.int8 and ".experts." in key and key.endswith(".weight"):
            tensors[key] = tensor.view(torch.uint8).contiguous()
        else:
            tensors[key] = tensor.contiguous()
    return tensors, manifest


@weight_container(("litetree", "replicated_markov_head"))
@dataclass(frozen=True)
class SoloDSparkArtifacts:
    """Loaded SoloDSpark LiteTree scorer, optional Markov sidecar, and merged MTP metadata."""

    checkpoint_dir: str
    checkpoint_sha256: str
    litetree: LiteTreeWeights | None
    has_mtp_merged: bool
    mtp_output_dtype: str | None = None
    merged_modules: tuple[str, ...] = ()
    has_global_kv_tap: bool = False
    carry_enabled: bool = False
    block_len: int | None = None
    passes: int | None = None
    replicated_markov_head: object | None = None

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        device: torch.device | str,
        *,
        expected_embedding: torch.Tensor | None = None,
        verify_sha256: bool = True,
        require_litetree: bool = False,
        replicated_markov_head: object | None = None,
    ) -> "SoloDSparkArtifacts":
        info = inspect_solodspark_checkpoint(
            checkpoint_dir, verify_sha256=verify_sha256, require_litetree=require_litetree
        )
        root = Path(checkpoint_dir).expanduser()
        litetree = (
            LiteTreeWeights.load(
                root,
                device,
                embedding=expected_embedding,
                verify_manifest=verify_sha256,
            )
            if info["has_litetree"]
            else None
        )
        merge_manifest = info["merge_manifest"] or {}
        mtp_dir_str = info.get("mtp_merged_dir")
        if not merge_manifest and mtp_dir_str is not None:
            mm_path = Path(mtp_dir_str) / "merge_manifest.json"
            if mm_path.is_file():
                merge_manifest = json.loads(mm_path.read_text(encoding="utf-8"))
        gkv_meta = merge_manifest.get("global_kv_tap") if isinstance(merge_manifest, Mapping) else None
        return cls(
            checkpoint_dir=str(root),
            checkpoint_sha256=str(info["checkpoint_sha256"]),
            litetree=litetree,
            has_mtp_merged=bool(info["has_mtp_merged"]),
            mtp_output_dtype=merge_manifest.get("output_dtype"),
            merged_modules=tuple(str(m) for m in merge_manifest.get("merged_modules", ())),
            has_global_kv_tap=bool(isinstance(gkv_meta, Mapping) and gkv_meta.get("enabled", False)),
            carry_enabled=bool(info["carry_enabled"]),
            block_len=info["block_len"],
            passes=info["passes"],
            replicated_markov_head=replicated_markov_head,
        )


def inspect_solospec_checkpoint(checkpoint_dir: str | Path, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Validate a SoloSpec One-Pass checkpoint (PEFT LoRA + LiteTree contract)."""
    root = Path(checkpoint_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"SoloSpec One-Pass checkpoint directory does not exist: {root}")
    cfg_path = root / "adapter_config.json"
    st_path = root / "adapter_model.safetensors"
    lt_cfg = root / "litetree" / "config.json"
    lt_head = root / "litetree" / "head.safetensors"
    for required in (cfg_path, st_path, lt_cfg, lt_head):
        if not required.is_file():
            raise FileNotFoundError(f"SoloSpec One-Pass checkpoint missing required file: {required}")

    manifest = _verify_manifest_digests(root, "manifest.json") if verify_sha256 else None
    adapter_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if adapter_config.get("peft_type") != "LORA":
        raise ValueError(f"SoloSpec adapter requires peft_type='LORA', got {adapter_config.get('peft_type')!r}")
    if adapter_config.get("use_rslora", False):
        raise ValueError("SoloSpec adapter does not support use_rslora=True")
    if adapter_config.get("use_dora", False):
        raise ValueError("SoloSpec adapter does not support use_dora=True")
    if adapter_config.get("fan_in_fan_out", False):
        raise ValueError("SoloSpec adapter does not support fan_in_fan_out=True")
    if adapter_config.get("bias", "none") != "none" or adapter_config.get("lora_bias", False):
        raise ValueError("SoloSpec adapter does not support LoRA bias terms")
    rank = int(adapter_config["r"])
    alpha = float(adapter_config["lora_alpha"])
    if rank <= 0 or alpha <= 0.0:
        raise ValueError(f"SoloSpec adapter requires positive r and lora_alpha, got r={rank}, alpha={alpha}")
    target_modules = tuple(str(m) for m in adapter_config.get("target_modules", ()))
    unknown = set(target_modules) - ALLOWED_ONEPASS_LORA_MODULES
    if unknown:
        raise ValueError(
            f"Unsupported SoloSpec One-Pass target_modules {sorted(unknown)}; "
            f"allowed: {sorted(ALLOWED_ONEPASS_LORA_MODULES)}"
        )

    rel_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "litetree/config.json",
        "litetree/head.safetensors",
    ]
    if (root / "litetree" / "markov_fusion.safetensors").is_file():
        rel_files.append("litetree/markov_fusion.safetensors")
    if (root / "manifest.json").is_file():
        rel_files.append("manifest.json")
    return {
        "checkpoint_dir": str(root),
        "adapter_config": adapter_config,
        "rank": rank,
        "alpha": alpha,
        "target_modules": target_modules,
        "manifest": manifest,
        "checkpoint_sha256": _composite_directory_sha256(root, tuple(rel_files)),
    }


def fold_wo_b_lora_a(
    lora_a_wo_b: torch.Tensor,
    wo_a_groups: torch.Tensor,
    group_range: tuple[int, int],
    *,
    device: torch.device | str,
    o_lora_rank: int = 1024,
) -> torch.Tensor:
    """Pre-fold ``concat_g(lora_A_wo_b_g @ W_wo_a_g)`` into BF16 zero-offset persistent storage.

    ``lora_a_wo_b`` has global shape ``[r, o_groups * o_lora_rank]``.
    ``wo_a_groups`` has shape ``[local_groups, o_lora_rank, group_width]`` covering ``group_range``.
    Returns ``[r, local_groups * group_width]`` in BF16 on ``device`` with ``storage_offset() == 0``.
    """
    g0, g1 = int(group_range[0]), int(group_range[1])
    local_groups = g1 - g0
    if wo_a_groups.ndim != 3 or int(wo_a_groups.shape[0]) != local_groups or int(wo_a_groups.shape[1]) != o_lora_rank:
        raise ValueError(
            f"wo_a_groups must have shape [{local_groups}, {o_lora_rank}, group_width], "
            f"got {tuple(wo_a_groups.shape)}"
        )
    rank = int(lora_a_wo_b.shape[0])
    group_width = int(wo_a_groups.shape[2])
    dev = torch.device(device)
    parts: list[torch.Tensor] = []
    for idx, g in enumerate(range(g0, g1)):
        col0 = g * o_lora_rank
        col1 = col0 + o_lora_rank
        if col1 <= int(lora_a_wo_b.shape[1]):
            a_g = lora_a_wo_b[:, col0:col1].to(device=dev, dtype=torch.float32)
            w_g = wo_a_groups[idx].to(device=dev, dtype=torch.float32)
            parts.append(a_g @ w_g)
        else:
            parts.append(torch.zeros((rank, group_width), dtype=torch.float32, device=dev))
    folded = torch.cat(parts, dim=1).to(torch.bfloat16).contiguous()
    out = persistent_copy(folded)
    record_numeric_tensor(out)
    return out


def dequant_wo_a_groups_from_loader(
    loader,
    layer: int,
    group_range: tuple[int, int],
    *,
    o_groups: int = 8,
    o_lora_rank: int = 1024,
    group_width: int = 4096,
) -> torch.Tensor:
    """Dequantize rank-local ``layers.{layer}.attn.wo_a`` groups to FP32 ``[local_groups, 1024, 4096]``."""
    g0, g1 = int(group_range[0]), int(group_range[1])
    local_groups = g1 - g0
    prefix = f"layers.{layer}.attn.wo_a"
    device = loader.device
    real_g1 = min(g1, o_groups)
    out = torch.zeros((local_groups, o_lora_rank, group_width), dtype=torch.float32, device=device)
    if real_g1 <= g0:
        return out
    row0 = g0 * o_lora_rank
    row1 = real_g1 * o_lora_rank
    w_key = f"{prefix}.weight"
    s_key = f"{prefix}.scale"
    if w_key in loader._sources and s_key in loader._sources:
        w_src = loader._sources[w_key]
        s_src = loader._sources[s_key]
        block = int(loader.block_size)
        w_buf = torch.empty((row1 - row0, group_width), dtype=w_src.dtype, device=device)
        s_buf = torch.empty(((row1 - row0) // block, group_width // block), dtype=s_src.dtype, device=device)
        loader._copy(w_buf, w_src[row0:row1, :group_width])
        loader._copy(s_buf, s_src[row0 // block : row1 // block, : group_width // block])
        loader._session.flush()
        exp = s_buf.view(torch.uint8).to(torch.int32)
        scale_f32 = torch.where(exp == 0, torch.full_like(exp, 2.0**-127, dtype=torch.float32),
                                (exp << 23).view(torch.float32))
        scale_full = scale_f32.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
        deq = (w_buf.to(torch.float32) * scale_full).view(real_g1 - g0, o_lora_rank, group_width)
        out[: real_g1 - g0].copy_(deq)
        return out
    if w_key in loader._sources:
        w_src = loader._sources[w_key]
        w_buf = torch.empty((row1 - row0, group_width), dtype=w_src.dtype, device=device)
        loader._copy(w_buf, w_src[row0:row1, :group_width])
        loader._session.flush()
        out[: real_g1 - g0].copy_(w_buf.to(torch.float32).view(real_g1 - g0, o_lora_rank, group_width))
        return out
    raise KeyError(f"Checkpoint missing {w_key!r} required to fold One-Pass wo_b LoRA")


@weight_container(("layers", "litetree"))
@dataclass(frozen=True)
class SoloSpecOnePassArtifacts:
    """Loaded SoloSpec One-Pass rank-local MLA LoRA layers and LiteTree scorer."""

    checkpoint_dir: str
    checkpoint_sha256: str
    rank: int
    alpha: float
    scaling: float
    target_modules: tuple[str, ...]
    layers: dict[int, OnePassMLALoRA]
    litetree: LiteTreeWeights

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        device: torch.device | str,
        *,
        shard,
        num_layers: int,
        wo_a_provider: Callable[[int, tuple[int, int]], torch.Tensor] | None = None,
        expected_embedding: torch.Tensor | None = None,
        verify_sha256: bool = True,
        o_groups: int = 8,
        o_lora_rank: int = 1024,
        heads_per_group: int = 8,
        head_dim: int = 512,
    ) -> "SoloSpecOnePassArtifacts":
        info = inspect_solospec_checkpoint(checkpoint_dir, verify_sha256=verify_sha256)
        root = Path(checkpoint_dir).expanduser()
        rank = int(info["rank"])
        alpha = float(info["alpha"])
        scaling = alpha / float(rank)
        dev = torch.device(device)

        raw = load_file(str(root / "adapter_model.safetensors"), device="cpu")
        grouped: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        for key, tensor in raw.items():
            m = _LAYER_ADAPTER_KEY_RE.match(key)
            if m is None:
                raise ValueError(f"Unsupported SoloSpec One-Pass adapter tensor key: {key!r}")
            layer_idx = int(m.group(1))
            mod = m.group(2)
            side = m.group(3)
            if not 0 <= layer_idx < num_layers:
                raise ValueError(f"Adapter layer index {layer_idx} out of range [0, {num_layers})")
            if not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError(f"Non-finite values in SoloSpec adapter tensor {key!r}")
            grouped.setdefault((layer_idx, mod), {})[side] = tensor

        g0, g1 = shard.padded_partition(o_groups)
        local_groups = g1 - g0
        local_q_out = local_groups * heads_per_group * head_dim
        global_q_out = o_groups * heads_per_group * head_dim

        per_layer_raw: dict[int, dict[str, torch.Tensor | None]] = {}
        for (layer_idx, mod), pair in sorted(grouped.items()):
            if "A" not in pair or "B" not in pair:
                raise ValueError(f"Incomplete LoRA pair for layer {layer_idx} module {mod!r}")
            a_t, b_t = pair["A"], pair["B"]
            if int(a_t.shape[0]) != rank or int(b_t.shape[1]) != rank:
                raise ValueError(
                    f"Rank mismatch on layer {layer_idx}.{mod}: expected r={rank}, "
                    f"got A={tuple(a_t.shape)}, B={tuple(b_t.shape)}"
                )
            slot = per_layer_raw.setdefault(layer_idx, {})
            if mod == "wq_a":
                a_p = persistent_copy(a_t.to(device=dev, dtype=torch.bfloat16).contiguous())
                b_p = persistent_copy((b_t.float() * scaling).to(device=dev, dtype=torch.bfloat16).contiguous())
                record_numeric_tensor(a_p)
                record_numeric_tensor(b_p)
                slot["wq_a_a"] = a_p
                slot["wq_a_b"] = b_p
            elif mod == "wkv":
                a_p = persistent_copy(a_t.to(device=dev, dtype=torch.bfloat16).contiguous())
                b_p = persistent_copy((b_t.float() * scaling).to(device=dev, dtype=torch.bfloat16).contiguous())
                record_numeric_tensor(a_p)
                record_numeric_tensor(b_p)
                slot["wkv_a"] = a_p
                slot["wkv_b"] = b_p
            elif mod == "wq_b":
                if int(b_t.shape[0]) != global_q_out:
                    raise ValueError(
                        f"layer {layer_idx}.wq_b lora_B rows={b_t.shape[0]} != expected {global_q_out}"
                    )
                q_row0 = g0 * heads_per_group * head_dim
                q_row1 = min(g1 * heads_per_group * head_dim, global_q_out)
                b_local = torch.zeros((local_q_out, rank), dtype=torch.float32)
                if q_row1 > q_row0:
                    b_local[: q_row1 - q_row0].copy_(b_t[q_row0:q_row1].float() * scaling)
                a_p = persistent_copy(a_t.to(device=dev, dtype=torch.bfloat16).contiguous())
                b_p = persistent_copy(b_local.to(device=dev, dtype=torch.bfloat16).contiguous())
                record_numeric_tensor(a_p)
                record_numeric_tensor(b_p)
                slot["wq_b_a"] = a_p
                slot["wq_b_b"] = b_p
            elif mod == "wo_b":
                if wo_a_provider is None:
                    raise ValueError(
                        f"layer {layer_idx}.wo_b LoRA requires wo_a_provider to pre-fold into grouped output projection"
                    )
                wo_a_groups = wo_a_provider(layer_idx, (g0, g1))
                a_folded = fold_wo_b_lora_a(
                    a_t, wo_a_groups, (g0, g1), device=dev, o_lora_rank=o_lora_rank
                )
                b_p = persistent_copy((b_t.float() * scaling).to(device=dev, dtype=torch.bfloat16).contiguous())
                record_numeric_tensor(b_p)
                slot["wo_b_a_folded"] = a_folded
                slot["wo_b_b"] = b_p

        layers = {layer_idx: OnePassMLALoRA(**kwargs) for layer_idx, kwargs in sorted(per_layer_raw.items())}
        litetree = LiteTreeWeights.load(
            root,
            dev,
            embedding=expected_embedding,
            verify_manifest=verify_sha256,
        )
        return cls(
            checkpoint_dir=str(root),
            checkpoint_sha256=str(info["checkpoint_sha256"]),
            rank=rank,
            alpha=alpha,
            scaling=scaling,
            target_modules=tuple(info["target_modules"]),
            layers=layers,
            litetree=litetree,
        )
