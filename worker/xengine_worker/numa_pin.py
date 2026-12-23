# Copyright (c) 2026 xengine Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""PCIe -> host NUMA discovery and CPU affinity pinning for GPU workers.

On multi-socket / multi-switch PCIe workstations without NVLink (e.g. 4-NUMA
topologies where GPUs map to `[0, 0, 0, 1, 2, 2, 2, 3]`), binding each worker
process to its GPU's local CPU list before first-touching host-mapped shared
memory avoids 30-50% cross-socket interconnect penalties.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class DeviceNumaTopology:
    """Resolved PCIe bus ID, host NUMA node, and pinned CPU set for one CUDA device."""

    device_index: int
    pci_bus_id: str
    numa_node: int
    pinned_cpus: tuple[int, ...]


def parse_cpulist(raw: str) -> set[int]:
    """Parse Linux sysfs cpulist syntax such as `'0-15,64-79'` into integer core IDs."""
    cpus: set[int] = set()
    stripped = raw.strip()
    if not stripped:
        return cpus
    for part in stripped.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            lo_str, hi_str = item.split("-", 1)
            lo = int(lo_str)
            hi = int(hi_str)
            if hi < lo:
                raise ValueError(f"invalid CPU range {item!r}")
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(item))
    return cpus


_PINNED_CACHE: dict[tuple[int, int], DeviceNumaTopology] = {}


def _load_cudart() -> ctypes.CDLL:
    candidates: list[str] = ["libcudart.so", "libcudart.so.12", "libcudart.so.13"]
    found = ctypes.util.find_library("cudart")
    if found and found not in candidates:
        candidates.append(found)
    last_err: OSError | None = None
    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"failed to load CUDA runtime library from {candidates}: {last_err}")


def _query_cuda_pci_bus_id(device_index: int) -> str:
    cudart = _load_cudart()
    func = cudart.cudaDeviceGetPCIBusId
    func.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    func.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(32)
    status = func(buf, 32, device_index)
    if status != 0:
        raise RuntimeError(f"cudaDeviceGetPCIBusId({device_index}) failed with status {status}")
    raw_bdf = buf.value.decode("ascii").strip().lower()
    # CUDA sometimes formats the domain with 8 hex digits (`00000000:16:00.0`);
    # Linux `/sys/bus/pci/devices` uses 4 hex digits (`0000:16:00.0`) for domain 0.
    parts = raw_bdf.split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        domain_int = int(parts[0], 16)
        raw_bdf = f"{domain_int:04x}:{parts[1]}:{parts[2]}"
    return raw_bdf


def _query_ascend_pci_bus_id(device_index: int) -> str | None:
    """Discover Huawei Ascend NPU PCIe BDF from `/sys/bus/pci/devices` (vendor 0x19e5)."""
    pci_root = Path("/sys/bus/pci/devices")
    if not pci_root.is_dir():
        return None
    bdfs: list[str] = []
    for entry in sorted(pci_root.iterdir()):
        vendor_file = entry / "vendor"
        class_file = entry / "class"
        if not vendor_file.is_file() or not class_file.is_file():
            continue
        try:
            vendor = vendor_file.read_text(encoding="utf-8").strip().lower()
            dev_class = class_file.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        # Huawei vendor 0x19e5, processing accelerator class 0x120000
        if vendor == "0x19e5" and dev_class.startswith("0x12"):
            bdfs.append(entry.name.lower())
    if 0 <= device_index < len(bdfs):
        return bdfs[device_index]
    return None


def _query_dcu_pci_bus_id(device_index: int, pci_root: Path = Path("/sys/bus/pci/devices")) -> str | None:
    """Discover Hygon DCU BW1000 PCIe BDF from `/sys/bus/pci/devices` (vendor 0x1d94)."""
    if not pci_root.is_dir():
        return None
    bdfs: list[str] = []
    for entry in sorted(pci_root.iterdir()):
        vendor_file = entry / "vendor"
        class_file = entry / "class"
        if not vendor_file.is_file() or not class_file.is_file():
            continue
        try:
            vendor = vendor_file.read_text(encoding="utf-8").strip().lower()
            dev_class = class_file.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        # Hygon vendor 0x1d94, display/processing accelerator class 0x03xxxx or 0x12xxxx.
        if vendor == "0x1d94" and (dev_class.startswith("0x03") or dev_class.startswith("0x12")):
            bdfs.append(entry.name.lower())
    if 0 <= device_index < len(bdfs):
        return bdfs[device_index]
    return None


def pin_process_to_device_numa(device_index: int) -> DeviceNumaTopology:
    """Discover `device_index`'s PCIe NUMA domain and pin the calling process's CPU affinity."""
    cache_key = (os.getpid(), int(device_index))
    cached = _PINNED_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        pci_bus_id = _query_cuda_pci_bus_id(device_index)
    except RuntimeError:
        alt_bdf = _query_ascend_pci_bus_id(device_index) or _query_dcu_pci_bus_id(device_index)
        if alt_bdf is None:
            allowed_cpus = tuple(sorted(os.sched_getaffinity(0)))
            topo = DeviceNumaTopology(
                device_index=device_index,
                pci_bus_id="",
                numa_node=-1,
                pinned_cpus=allowed_cpus,
            )
            _PINNED_CACHE[cache_key] = topo
            return topo
        pci_bus_id = alt_bdf
    sysfs_dir = Path("/sys/bus/pci/devices") / pci_bus_id
    numa_node = -1
    numa_file = sysfs_dir / "numa_node"
    if numa_file.is_file():
        try:
            numa_node = int(numa_file.read_text(encoding="utf-8").strip())
        except ValueError:
            numa_node = -1

    allowed_cpus = set(os.sched_getaffinity(0))
    target_cpus: set[int] = set()
    cpulist_file = sysfs_dir / "local_cpulist"
    if cpulist_file.is_file():
        local_cpus = parse_cpulist(cpulist_file.read_text(encoding="utf-8"))
        target_cpus = local_cpus & allowed_cpus

    if not target_cpus and numa_node >= 0:
        node_cpulist = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
        if node_cpulist.is_file():
            target_cpus = parse_cpulist(node_cpulist.read_text(encoding="utf-8")) & allowed_cpus

    if target_cpus:
        os.sched_setaffinity(0, target_cpus)
        pinned = tuple(sorted(target_cpus))
    else:
        pinned = tuple(sorted(allowed_cpus))

    topo = DeviceNumaTopology(
        device_index=device_index,
        pci_bus_id=pci_bus_id,
        numa_node=numa_node,
        pinned_cpus=pinned,
    )
    _PINNED_CACHE[cache_key] = topo
    return topo


# Linux `mbind` constants (from <linux/mempolicy.h>)
_MPOL_PREFERRED: int = 1
_MPOL_MF_MOVE: int = 1 << 1


def bind_memory_to_numa_node(address: int, nbytes: int, numa_node: int) -> bool:
    """Best-effort `mbind(MPOL_PREFERRED)` binding `[address, address + nbytes)` to `numa_node`.

    Returns `True` if `mbind` succeeded, or `False` on non-Linux / single-NUMA / missing `libnuma`.
    """
    if numa_node < 0 or address <= 0 or nbytes <= 0:
        return False
    try:
        lib_name = ctypes.util.find_library("numa") or "libnuma.so.1"
        libnuma = ctypes.CDLL(lib_name)
        mbind = libnuma.mbind
        mbind.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_ulong,
            ctypes.c_uint,
        ]
        mbind.restype = ctypes.c_long
    except (OSError, AttributeError):
        return False

    page_size = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 4096
    aligned_addr = address & ~(page_size - 1)
    aligned_len = ((address + nbytes - aligned_addr + page_size - 1) // page_size) * page_size
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    num_words = (numa_node // word_bits) + 1
    mask = (ctypes.c_ulong * num_words)()
    mask[numa_node // word_bits] = 1 << (numa_node % word_bits)
    maxnode = num_words * word_bits + 1
    rc = int(
        mbind(
            ctypes.c_void_p(aligned_addr),
            ctypes.c_ulong(aligned_len),
            ctypes.c_int(_MPOL_PREFERRED),
            mask,
            ctypes.c_ulong(maxnode),
            ctypes.c_uint(_MPOL_MF_MOVE),
        )
    )
    return rc == 0
