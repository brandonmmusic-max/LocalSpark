# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SoloDSpark (LocalSpark) checkpoint inspection, LiteTree contract validation, and GlobalKVTap weights.

A SoloDSpark checkpoint directory holds any of:

- ``mtp_merged.safetensors`` (directly or under ``stage1_v2_mtp_merged/``, ``stage1_mtp_merged/``, or
  ``mtp_merged/``) with an optional ``merge_manifest.json`` listing ``files_sha256``, ``output_dtype``,
  ``merged_modules``, and ``global_kv_tap``. Its ``mtp.*`` tensors replace the base checkpoint's draft
  tensors and may add ``mtp.<last>.global_kv_tap.*``.
- ``litetree/config.json`` and ``litetree/head.safetensors`` (17-tensor LiteTree head) with an optional
  ``markov_fusion.safetensors`` sidecar.
- ``manifest.json`` listing ``files_sha256`` for the files above.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import functools
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import torch
from safetensors import safe_open

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

REQUIRED_GLOBAL_KV_TAP_SUFFIXES = (
    "in_norm.weight",
    "q_down.weight",
    "q_norm.weight",
    "q_up.weight",
    "attn_sink",
    "o_down.weight",
    "o_up.weight",
)
_MTP_MERGED_SUBDIRS = ("", "stage1_v2_mtp_merged", "stage1_mtp_merged", "mtp_merged")
_MTP_MODULE_RE = re.compile(r"^mtp\.\d+\.")


@functools.lru_cache(maxsize=64)
def _file_sha256_cached(path: str, size: int, mtime_ns: int) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``, reusing the digest while size and mtime are unchanged."""
    stat = path.stat()
    return _file_sha256_cached(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


@weight_container(("in_norm", "q_down", "q_norm", "q_up", "attn_sink", "o_down", "o_up"))
@dataclass(frozen=True)
class GlobalKVTapWeights:
    """Replicated read-only GlobalKVTap cross-attention weights for the last DSpark layer."""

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
            for t in (self.in_norm, self.q_down, self.q_norm, self.q_up, self.attn_sink, self.o_down, self.o_up)
        )

    @classmethod
    def validate_and_build(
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
        """Check the rank-factorized geometry and finiteness, then return the weights."""
        if in_norm.ndim != 1:
            raise ValueError(f"global_kv_tap.in_norm must be 1D, got {tuple(in_norm.shape)}")
        dim = int(in_norm.shape[0])
        if q_down.ndim != 2 or int(q_down.shape[1]) != dim:
            raise ValueError(f"global_kv_tap.q_down must have shape [q_rank, {dim}], got {tuple(q_down.shape)}")
        q_rank = int(q_down.shape[0])
        if q_norm.ndim != 1 or int(q_norm.shape[0]) != q_rank:
            raise ValueError(f"global_kv_tap.q_norm must have shape ({q_rank},), got {tuple(q_norm.shape)}")
        if q_up.ndim != 2 or int(q_up.shape[1]) != q_rank or int(q_up.shape[0]) % head_dim != 0:
            raise ValueError(f"global_kv_tap.q_up must have shape [H*{head_dim}, {q_rank}], got {tuple(q_up.shape)}")
        num_heads = int(q_up.shape[0]) // head_dim
        if attn_sink.ndim != 1 or int(attn_sink.shape[0]) != num_heads:
            raise ValueError(f"global_kv_tap.attn_sink must have shape ({num_heads},), got {tuple(attn_sink.shape)}")
        if o_down.ndim != 2 or int(o_down.shape[1]) != num_heads * head_dim:
            raise ValueError(
                f"global_kv_tap.o_down must have shape [o_rank, {num_heads * head_dim}], got {tuple(o_down.shape)}"
            )
        o_rank = int(o_down.shape[0])
        if o_up.ndim != 2 or tuple(o_up.shape) != (dim, o_rank):
            raise ValueError(f"global_kv_tap.o_up must have shape ({dim}, {o_rank}), got {tuple(o_up.shape)}")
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
        """Validate and upload GlobalKVTap tensors to persistent zero-offset device storage."""
        dev = torch.device(device)
        key_prefix = f"{prefix}." if prefix else ""
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in tensors]
        if missing:
            raise KeyError(f"GlobalKVTap missing required tensors: {missing}")

        def _upload(suffix: str, dtype: torch.dtype) -> torch.Tensor:
            return persistent_copy(tensors[f"{key_prefix}{suffix}"].detach().to(device=dev, dtype=dtype).contiguous())

        return cls.validate_and_build(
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
        """Load GlobalKVTap tensors from a weight loader; return ``None`` when the checkpoint has none."""
        sources = loader._sources
        key_prefix = f"{prefix}."
        if not any(f"{key_prefix}{s}" in sources for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES):
            return None
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in sources]
        if missing:
            raise KeyError(f"Incomplete GlobalKVTap tensor set in checkpoint; missing: {missing}")
        return cls.validate_and_build(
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
                raise ValueError(f"SHA-256 mismatch for {target}: expected {expected}, got {actual}")
    return manifest


def _composite_directory_sha256(root: Path, rel_files: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(rel_files):
        target = root / rel
        if target.is_file():
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(file_sha256(target).encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()


def resolve_mtp_merged_dir(checkpoint_dir: str | Path) -> Path | None:
    """Return the directory containing ``mtp_merged.safetensors`` under ``checkpoint_dir``, or ``None``."""
    root = Path(checkpoint_dir).expanduser()
    for rel in _MTP_MERGED_SUBDIRS:
        candidate = root / rel if rel else root
        if (candidate / "mtp_merged.safetensors").is_file():
            return candidate
    return None


def validate_litetree_contract(litetree_dir: str | Path):
    """Check ``config.json`` and the ``head.safetensors`` header against the 17-tensor FP32 LiteTree contract.

    Reads only the safetensors header, so validation costs no tensor reads. Returns the ``LiteTreeConfig``.
    """
    # Imported here so loading DeepSeek-V4.1 weights without a SoloDSpark checkpoint never registers
    # the LiteTree scorer's captured-graph operations.
    from hyperflare_recipes.components.litetree_solodspark import LiteTreeConfig, litetree_expected_head_shapes

    lt_dir = Path(litetree_dir)
    config = LiteTreeConfig.load(lt_dir / "config.json")
    expected = litetree_expected_head_shapes(config)
    with safe_open(str(lt_dir / "head.safetensors"), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if keys != set(expected):
            raise ValueError(
                f"LiteTree head tensor keys mismatch: missing={sorted(set(expected) - keys)}, "
                f"unexpected={sorted(keys - set(expected))}"
            )
        for name, shape in expected.items():
            view = handle.get_slice(name)
            actual_shape = tuple(int(v) for v in view.get_shape())
            dtype = view.get_dtype()
            if dtype != "F32" or actual_shape != shape:
                raise ValueError(f"LiteTree head tensor {name!r} requires F32 {shape}, got {dtype} {actual_shape}")
    return config


def _extract_solodspark_runtime_options(
    manifest: Mapping[str, Any] | None,
    merge_manifest: Mapping[str, Any] | None,
    litetree_config: Mapping[str, Any] | None,
    *,
    has_litetree: bool,
) -> dict[str, Any]:
    """Extract ``carry_enabled``, ``block_len``, and ``passes`` from checkpoint metadata.

    ``carry_enabled`` defaults to ``False`` when metadata sets ``carry_enabled: false``, ``block_len == 8``,
    ``passes == 1``, LiteTree depth at most 8, or when the checkpoint has no ``litetree/`` directory.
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
    return {"carry_enabled": carry_enabled, "block_len": block_len, "passes": passes}


def inspect_solodspark_checkpoint(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
    require_litetree: bool = False,
) -> dict[str, Any]:
    """Validate a SoloDSpark checkpoint directory and return its manifest summary and composite digest."""
    root = Path(checkpoint_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"SoloDSpark checkpoint directory does not exist: {root}")
    lt_dir = root / "litetree"
    cfg_path = lt_dir / "config.json"
    head_path = lt_dir / "head.safetensors"
    has_litetree = cfg_path.is_file() and head_path.is_file()
    mtp_dir = resolve_mtp_merged_dir(root)
    if require_litetree and not has_litetree:
        raise FileNotFoundError(
            f"SoloDSpark checkpoint requires litetree/config.json and litetree/head.safetensors under {root}"
        )
    if not has_litetree and mtp_dir is None:
        raise FileNotFoundError(
            f"SoloDSpark checkpoint requires litetree/{{config.json,head.safetensors}} or "
            f"mtp_merged.safetensors under {root}"
        )

    merge_manifest = None
    if mtp_dir is not None:
        if verify_sha256:
            merge_manifest = _verify_manifest_digests(mtp_dir, "merge_manifest.json")
        elif (mtp_dir / "merge_manifest.json").is_file():
            merge_manifest = json.loads((mtp_dir / "merge_manifest.json").read_text(encoding="utf-8"))
    if verify_sha256:
        manifest = _verify_manifest_digests(root, "manifest.json")
    elif (root / "manifest.json").is_file():
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    else:
        manifest = None
    litetree_config = None
    if has_litetree:
        validate_litetree_contract(lt_dir)
        litetree_config = json.loads(cfg_path.read_text(encoding="utf-8"))

    rel_files: list[str] = []
    if has_litetree:
        rel_files.extend(["litetree/config.json", "litetree/head.safetensors"])
    if mtp_dir is not None:
        rel_files.append((mtp_dir / "mtp_merged.safetensors").relative_to(root).as_posix())
        if (mtp_dir / "merge_manifest.json").is_file():
            rel_files.append((mtp_dir / "merge_manifest.json").relative_to(root).as_posix())
    if (lt_dir / "markov_fusion.safetensors").is_file():
        rel_files.append("litetree/markov_fusion.safetensors")
    elif (root / "markov_fusion.safetensors").is_file():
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
        "has_mtp_merged": mtp_dir is not None,
        "mtp_merged_dir": None if mtp_dir is None else str(mtp_dir),
        "has_markov_fusion": (lt_dir / "markov_fusion.safetensors").is_file()
        or (root / "markov_fusion.safetensors").is_file(),
        "has_global_kv_tap": bool(isinstance(gkv_meta, Mapping) and gkv_meta.get("enabled", False)),
        "carry_enabled": bool(runtime_opts["carry_enabled"]),
        "block_len": runtime_opts["block_len"],
        "passes": runtime_opts["passes"],
        "merge_manifest": merge_manifest,
        "manifest": manifest,
        "checkpoint_sha256": _composite_directory_sha256(root, tuple(dict.fromkeys(rel_files))),
    }


def is_merged_mtp_key(name: str) -> bool:
    """Return whether ``name`` belongs to a DSpark ``mtp.<i>.`` module overlaid by ``mtp_merged.safetensors``."""
    return _MTP_MODULE_RE.match(name) is not None
