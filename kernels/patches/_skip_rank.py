"""Asymmetric PCIe narrow-rank detection and rank-uniform ``skip_rank`` resolution.

When a tensor-parallel group of four or more PCIe GPUs contains a single rank
whose current PCIe link width is at most half the minimum link width of every
other rank (for example one Gen5 x8 link alongside Gen5 x16 peers), omitting
that rank from reducer ownership in 2-hop reduce-scatter + all-gather cuts its
wire traffic from 1.5P TX / 1.5P RX to 1.0P TX / 1.0P RX while preserving
canonical rank-order FP32 accumulation and bit-identical BF16 outputs.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Sequence

import torch
from torch.distributed import ProcessGroup


_PROC_NVIDIA_GPUS = Path("/proc/driver/nvidia/gpus")
_SYS_PCI_DEVICES = Path("/sys/bus/pci/devices")


def _normalize_bdf_for_sysfs(bus_id: str) -> str | None:
    """Normalize a PCI domain:bus:device.function string to Linux sysfs format."""
    parts = bus_id.strip().lower().split(":")
    if len(parts) != 3:
        return None
    try:
        domain = int(parts[0], 16)
        bus = int(parts[1], 16)
        dev_func = parts[2]
        dev_str, func_str = dev_func.split(".")
        dev = int(dev_str, 16)
        func = int(func_str, 16)
    except ValueError:
        return None
    domain_str = f"{domain:04x}" if domain <= 0xFFFF else f"{domain:x}"
    return f"{domain_str}:{bus:02x}:{dev:02x}.{func:x}"


def _bdf_sort_key(bdf: str) -> tuple[int, int, int, int]:
    parts = bdf.split(":")
    dev_str, func_str = parts[2].split(".")
    return (
        int(parts[0], 16),
        int(parts[1], 16),
        int(dev_str, 16),
        int(func_str, 16),
    )


def _read_sysfs_link_width(bdf: str) -> int:
    """Read ``/sys/bus/pci/devices/<bdf>/current_link_width``, or 0 if unavailable."""
    normalized = _normalize_bdf_for_sysfs(bdf)
    if normalized is None:
        return 0
    path = _SYS_PCI_DEVICES / normalized / "current_link_width"
    try:
        raw = path.read_text(encoding="ascii").strip()
        width = int(raw)
    except (OSError, ValueError):
        return 0
    return width if width > 0 else 0


def _proc_nvidia_physical_gpus() -> list[tuple[str, str]] | None:
    """Return ``[(sysfs_bdf, uuid), ...]`` sorted by PCI BDF, or ``None`` if unavailable."""
    if not _PROC_NVIDIA_GPUS.is_dir():
        return None
    entries: list[tuple[str, str]] = []
    try:
        children = list(_PROC_NVIDIA_GPUS.iterdir())
    except OSError:
        return None
    for child in children:
        bdf = _normalize_bdf_for_sysfs(child.name)
        if bdf is None:
            continue
        uuid = ""
        info_path = child / "information"
        try:
            for line in info_path.read_text(encoding="ascii", errors="replace").splitlines():
                if line.startswith("GPU UUID:"):
                    uuid = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        entries.append((bdf, uuid))
    entries.sort(key=lambda item: _bdf_sort_key(item[0]))
    return entries


def _proc_nvidia_visible_bdfs() -> list[str] | None:
    """Resolve visible GPU sysfs BDFs from procfs and ``CUDA_VISIBLE_DEVICES`` without CUDA init."""
    physical = _proc_nvidia_physical_gpus()
    if physical is None:
        return None
    visible_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_env is None:
        return [bdf for bdf, _ in physical]
    stripped = visible_env.strip()
    if not stripped:
        return []
    visible: list[str] = []
    seen: set[str] = set()
    for raw_token in stripped.split(","):
        token = raw_token.strip()
        if not token:
            break
        matched_bdf: str | None = None
        if token.startswith(("GPU-", "MIG-")):
            for bdf, uuid in physical:
                if uuid and (uuid == token or uuid.startswith(token)):
                    matched_bdf = bdf
                    break
            if matched_bdf is None:
                break
        else:
            try:
                idx = int(token)
            except ValueError:
                break
            if idx < 0 or idx >= len(physical):
                break
            matched_bdf = physical[idx][0]
        if matched_bdf not in seen:
            seen.add(matched_bdf)
            visible.append(matched_bdf)
    return visible


def _libcuda_query_bdf(ordinal: int) -> str | None:
    """Query a visible CUDA ordinal's PCI BDF via driver metadata calls (no CUDA context)."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    try:
        if libcuda.cuInit(0) != 0:
            return None
        count = ctypes.c_int(0)
        if libcuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or ordinal >= count.value:
            return None
        device = ctypes.c_int(0)
        if libcuda.cuDeviceGet(ctypes.byref(device), ctypes.c_int(ordinal)) != 0:
            return None
        buf = ctypes.create_string_buffer(32)
        if libcuda.cuDeviceGetPCIBusId(buf, ctypes.c_int(32), device) != 0:
            return None
        return _normalize_bdf_for_sysfs(buf.value.decode("ascii", errors="ignore"))
    except (AttributeError, OSError):
        return None


def _libcuda_device_count() -> int:
    """Return visible CUDA device count via driver metadata calls (no CUDA context)."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 0
    try:
        if libcuda.cuInit(0) != 0:
            return 0
        count = ctypes.c_int(0)
        if libcuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
        return max(0, int(count.value))
    except (AttributeError, OSError):
        return 0


def query_local_pcie_link_width(device_index: int | torch.device | str) -> int:
    """Return current PCIe lane width (e.g. ``16`` or ``8``) for ``device_index``, or ``0``.

    Reads ``/sys/bus/pci/devices/<bdf>/current_link_width``. When CUDA is already
    initialized in the current process, uses ``torch.cuda.get_device_properties``
    for exact parity with PyTorch ordinals; otherwise resolves the PCI BDF from
    ``/proc/driver/nvidia/gpus`` and ``CUDA_VISIBLE_DEVICES`` (falling back to
    context-free driver metadata queries) without creating a CUDA context.
    """
    if isinstance(device_index, str):
        device_index = torch.device(device_index)
    if isinstance(device_index, torch.device):
        if device_index.type != "cuda":
            return 0
        ordinal = 0 if device_index.index is None else int(device_index.index)
    else:
        ordinal = int(device_index)
    if ordinal < 0:
        return 0

    if torch.cuda.is_initialized():
        try:
            props = torch.cuda.get_device_properties(ordinal)
            bdf = (
                f"{int(props.pci_domain_id):04x}:"
                f"{int(props.pci_bus_id):02x}:"
                f"{int(props.pci_device_id):02x}.0"
            )
            width = _read_sysfs_link_width(bdf)
            if width > 0:
                return width
        except Exception:
            pass
        bdf = _libcuda_query_bdf(ordinal)
        return _read_sysfs_link_width(bdf) if bdf is not None else 0

    visible_bdfs = _proc_nvidia_visible_bdfs()
    if visible_bdfs is not None:
        if ordinal >= len(visible_bdfs):
            return 0
        return _read_sysfs_link_width(visible_bdfs[ordinal])

    bdf = _libcuda_query_bdf(ordinal)
    return _read_sysfs_link_width(bdf) if bdf is not None else 0


def _validate_explicit_skip_rank(skip_rank: int, world_size: int) -> int:
    sr = int(skip_rank)
    if sr == -1:
        return -1
    if world_size < 4 or not 0 <= sr < world_size:
        raise ValueError(
            f"invalid PCIe skip_rank {sr} for world_size {world_size}; "
            "requires -1 or 0 <= skip_rank < world_size with world_size >= 4"
        )
    return sr


def _parse_skip_rank_env(world_size: int) -> int | None:
    """Parse ``B12X_PCIE_SKIP_RANK`` -> ``None`` (auto), ``-1`` (off), or rank index."""
    raw = os.getenv("B12X_PCIE_SKIP_RANK", "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("-1", "none", "off", "false", "disabled"):
        return -1
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"unrecognized B12X_PCIE_SKIP_RANK value {raw!r}; expected 'auto', '-1', or a rank index"
        ) from exc
    return _validate_explicit_skip_rank(parsed, world_size)


def _visible_device_count_no_init() -> int:
    if torch.cuda.is_initialized():
        return int(torch.cuda.device_count())
    visible_bdfs = _proc_nvidia_visible_bdfs()
    if visible_bdfs is not None:
        return len(visible_bdfs)
    return _libcuda_device_count()


def resolve_pcie_skip_rank(
    world_size: int,
    link_widths: Sequence[int] | None = None,
    skip_rank: int | None = None,
) -> int:
    """Resolve the narrow PCIe rank excluded from 2-hop RSAG reducer ownership.

    Returns ``-1`` when disabled, when ``world_size < 4``, or when no unique rank
    has ``width > 0`` and ``width <= min(other_widths) // 2``. Controlled by
    ``B12X_PCIE_SKIP_RANK=auto|-1|<rank>`` (default ``"auto"``) unless an
    explicit ``skip_rank`` integer is provided.
    """
    world_size_i = int(world_size)
    if skip_rank is not None:
        return _validate_explicit_skip_rank(int(skip_rank), world_size_i)

    env_override = _parse_skip_rank_env(world_size_i)
    if env_override is not None:
        return env_override

    if world_size_i < 4:
        return -1

    if link_widths is None:
        if _visible_device_count_no_init() != world_size_i:
            return -1
        widths = [query_local_pcie_link_width(r) for r in range(world_size_i)]
    else:
        widths = [int(w) for w in link_widths]
        if len(widths) != world_size_i:
            raise ValueError(
                f"link_widths length ({len(widths)}) must match world_size ({world_size_i})"
            )

    if any(w <= 0 for w in widths):
        return -1

    narrow = [
        r
        for r, w in enumerate(widths)
        if w <= min(widths[j] for j in range(world_size_i) if j != r) // 2
    ]
    return narrow[0] if len(narrow) == 1 else -1


def negotiate_pcie_skip_rank(
    *,
    device: torch.device | int | str,
    exchange_group: ProcessGroup | None,
    world_size: int,
    skip_rank: int | None = None,
) -> int:
    """All-gather per-rank PCIe link widths across ``exchange_group`` and resolve a rank-uniform ``skip_rank``."""
    world_size_i = int(world_size)
    if skip_rank is not None:
        return resolve_pcie_skip_rank(world_size_i, skip_rank=skip_rank)

    env_override = _parse_skip_rank_env(world_size_i)
    if world_size_i < 4:
        return -1
    if exchange_group is None:
        return resolve_pcie_skip_rank(world_size_i)

    from .pcie_oneshot import _broadcast_gather_object

    local_width = query_local_pcie_link_width(device)
    gathered = _broadcast_gather_object((local_width, env_override), exchange_group)
    if len(gathered) != world_size_i:
        raise RuntimeError(
            f"PCIe skip_rank negotiation gathered {len(gathered)} entries for world_size={world_size_i}"
        )
    overrides = {item[1] for item in gathered}
    if len(overrides) != 1:
        raise RuntimeError(
            f"B12X_PCIE_SKIP_RANK differs across ranks: {[item[1] for item in gathered]}"
        )
    agreed_override = next(iter(overrides))
    if agreed_override is not None:
        return int(agreed_override)
    widths = [int(item[0]) for item in gathered]
    return resolve_pcie_skip_rank(world_size_i, link_widths=widths)


__all__ = [
    "negotiate_pcie_skip_rank",
    "query_local_pcie_link_width",
    "resolve_pcie_skip_rank",
]
