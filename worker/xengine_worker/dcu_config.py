# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Typed Hygon DCU BW1000 (DTK / HIP / `gfx936`) runtime policy configuration.

Single source of truth for ``XENGINE_DCU_*`` environment variables and Evolith-approved
BW1000 policy JSON keys. Defaults are calibrated directly from 8x BW1000_H (`gfx936`,
80 CU, Wave64, 64 GiB HBM, full-mesh HSW interconnect, DTK 26.10) silicon measurements.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Protocol

from xengine_worker.policy_artifact import (
    PolicyLoadResult,
    RuntimeEnvironmentFingerprint,
    load_policy_file,
)

HYGON_DCU_PCI_VENDOR = "0x1d94"
HYGON_BW1000_PCI_DEVICES = frozenset({"0x6320", "0x631a", "0x631b", "0x6430"})

VALID_DCU_AR_ALGOS = frozenset({"auto", "hsw_piecewise", "hsw_1shot", "hsw_2shot", "rccl"})
VALID_DCU_GEMM_BACKENDS = frozenset({"auto", "wave64_skinny", "hipblaslt", "tilelang"})
VALID_DCU_FP8_MODES = frozenset({"lds_lut_dequant", "bf16_cast"})
VALID_DCU_MOE_BACKENDS = frozenset({"auto", "wave64_dequant", "hipblaslt_grouped", "tilelang"})
VALID_DCU_ATTN_BACKENDS = frozenset({"auto", "wave64_flash", "sdpa_bf16"})
VALID_DCU_AR_THREADS = (64, 128, 256, 512)
VALID_DCU_GFX_ARCHES = frozenset({"gfx928", "gfx936", "gfx938", "gfx92a", "gfx946"})

_NON_POLICY_FIELDS = frozenset({"policy_path", "observe_path", "policy_load_result"})


def host_has_hygon_dcu(sysfs_root: Path | None = None) -> bool:
    """Return True when PCI sysfs exposes a Hygon DCU (`0x1d94`) accelerator."""
    pci_dir = (Path("/sys") if sysfs_root is None else sysfs_root) / "bus" / "pci" / "devices"
    if not pci_dir.is_dir():
        return False
    for dev_dir in pci_dir.iterdir():
        try:
            vendor = (dev_dir / "vendor").read_text(encoding="utf-8").strip().lower()
            if vendor != HYGON_DCU_PCI_VENDOR:
                continue
            device = (dev_dir / "device").read_text(encoding="utf-8").strip().lower()
            if device in HYGON_BW1000_PCI_DEVICES:
                return True
        except OSError:
            continue
    return False


def validate_dcu_allreduce_grid(ar_blocks: int, ar_threads: int) -> tuple[int, int]:
    """Validate a DCU HSW AllReduce ``(blocks, threads)`` launch grid."""
    blocks = int(ar_blocks)
    threads = int(ar_threads)
    if not 1 <= blocks <= 80:
        raise ValueError(f"dcu_ar_blocks must be in 1..=80 (got {blocks})")
    if threads not in VALID_DCU_AR_THREADS:
        raise ValueError(f"dcu_ar_threads must be 64, 128, 256, or 512 (got {threads})")
    return blocks, threads


def _parse_int(name: str, default: int, *, environ: Mapping[str, str]) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc


def _parse_flag(name: str, default: bool, *, environ: Mapping[str, str]) -> bool:
    raw = environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


@dataclass(frozen=True)
class DcuRuntimeConfig:
    """Validated Hygon DCU BW1000 runtime policy parsed from ``XENGINE_DCU_*`` / policy JSON."""

    policy_path: str = ""
    gfx_arch: str = "gfx936"
    ar_algo: str = "hsw_piecewise"
    ar_blocks: int = 16
    ar_threads: int = 256
    # Silicon-verified 8x BW1000_H HSW crossovers (H=5120 BF16):
    # <= 64 KiB: 1-shot HSW P2P (22.8-32.1 us vs 86.7 us RCCL, 3.81x faster)
    # 64 KiB..8 MiB: 2-shot HSW ReduceScatter+AllGather (35.3-172.5 us vs 69.1-208.1 us RCCL)
    ar_oneshot_max_bytes: int = 65536
    ar_twoshot_max_bytes: int = 8388608
    ar_fuse_rmsnorm_min_rows: int = 8
    gemm_backend: str = "auto"
    # Silicon-verified crossover: Wave64 skinny GEMV beats hipblasLt (150.3 us floor) for M <= 8
    # (M=1: 44.9 us / 1168.6 GB/s BF16; 27.0 us / 1939.2 GB/s eff FP8-LUT).
    skinny_gemv_max_m: int = 8
    fp8_dequant_mode: str = "lds_lut_dequant"
    moe_backend: str = "auto"
    moe_w8a16: bool = False
    attn_backend: str = "auto"
    enable_hip_graph: bool = True
    enable_tilelang: bool = False
    enable_dushmem: bool = False
    allow_synthetic_weights: bool = False
    observe_path: str = ""
    policy_load_result: PolicyLoadResult | None = None

    @classmethod
    def policy_env_map(cls) -> dict[str, str]:
        """Return ``{policy_json_key: XENGINE_DCU_<KEY>}`` for all Evolith policy knobs."""
        return {
            f.name: f"XENGINE_DCU_{f.name.upper()}"
            for f in fields(cls)
            if f.name not in _NON_POLICY_FIELDS
        }

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str],
        *,
        current_env: RuntimeEnvironmentFingerprint | None = None,
        strict_source: bool = True,
    ) -> DcuRuntimeConfig:
        effective: dict[str, str] = dict(environ)
        policy_path = effective.get("XENGINE_DCU_POLICY_PATH", "").strip()
        policy_res: PolicyLoadResult | None = None
        if policy_path:
            policy_res = load_policy_file(
                policy_path,
                current_env=current_env,
                strict_source=strict_source,
            )
            if policy_res.applied:
                policy_defaults = policy_res.effective_policy
                for p_key, env_key in cls.policy_env_map().items():
                    if not effective.get(env_key, "").strip() and p_key in policy_defaults:
                        val = policy_defaults[p_key]
                        if val is not None:
                            effective[env_key] = (
                                str(int(val)) if isinstance(val, bool) else str(val)
                            )

        gfx_arch = (effective.get("XENGINE_DCU_GFX_ARCH", "gfx936").strip().lower() or "gfx936")
        if gfx_arch not in VALID_DCU_GFX_ARCHES:
            raise ValueError(
                f"Unsupported XENGINE_DCU_GFX_ARCH={gfx_arch!r}; "
                f"expected one of {sorted(VALID_DCU_GFX_ARCHES)}"
            )

        ar_algo = (
            effective.get("XENGINE_DCU_AR_ALGO", "hsw_piecewise").strip().lower()
            or "hsw_piecewise"
        )
        if ar_algo not in VALID_DCU_AR_ALGOS:
            raise ValueError(
                f"Unsupported XENGINE_DCU_AR_ALGO={ar_algo!r}; "
                f"expected one of {sorted(VALID_DCU_AR_ALGOS)}"
            )

        ar_blocks, ar_threads = validate_dcu_allreduce_grid(
            _parse_int("XENGINE_DCU_AR_BLOCKS", 16, environ=effective),
            _parse_int("XENGINE_DCU_AR_THREADS", 256, environ=effective),
        )
        ar_oneshot_max_bytes = _parse_int(
            "XENGINE_DCU_AR_ONESHOT_MAX_BYTES", 65536, environ=effective
        )
        if ar_oneshot_max_bytes < 0:
            raise ValueError(
                f"XENGINE_DCU_AR_ONESHOT_MAX_BYTES must be >= 0 (got {ar_oneshot_max_bytes})"
            )
        ar_twoshot_max_bytes = _parse_int(
            "XENGINE_DCU_AR_TWOSHOT_MAX_BYTES", 8388608, environ=effective
        )
        if ar_twoshot_max_bytes < ar_oneshot_max_bytes:
            raise ValueError(
                "XENGINE_DCU_AR_TWOSHOT_MAX_BYTES must be >= XENGINE_DCU_AR_ONESHOT_MAX_BYTES "
                f"(got {ar_twoshot_max_bytes} < {ar_oneshot_max_bytes})"
            )
        ar_fuse_rmsnorm_min_rows = _parse_int(
            "XENGINE_DCU_AR_FUSE_RMSNORM_MIN_ROWS", 8, environ=effective
        )
        if ar_fuse_rmsnorm_min_rows < 1:
            raise ValueError(
                f"XENGINE_DCU_AR_FUSE_RMSNORM_MIN_ROWS must be >= 1 (got {ar_fuse_rmsnorm_min_rows})"
            )

        gemm_backend = (
            effective.get("XENGINE_DCU_GEMM_BACKEND", "auto").strip().lower() or "auto"
        )
        if gemm_backend not in VALID_DCU_GEMM_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_DCU_GEMM_BACKEND={gemm_backend!r}; "
                f"expected one of {sorted(VALID_DCU_GEMM_BACKENDS)}"
            )

        skinny_gemv_max_m = _parse_int("XENGINE_DCU_SKINNY_GEMV_MAX_M", 8, environ=effective)
        if not 0 <= skinny_gemv_max_m <= 32:
            raise ValueError(
                f"XENGINE_DCU_SKINNY_GEMV_MAX_M must be in 0..=32 (got {skinny_gemv_max_m})"
            )

        fp8_dequant_mode = (
            effective.get("XENGINE_DCU_FP8_DEQUANT_MODE", "lds_lut_dequant").strip().lower()
            or "lds_lut_dequant"
        )
        if fp8_dequant_mode not in VALID_DCU_FP8_MODES:
            raise ValueError(
                f"Unsupported XENGINE_DCU_FP8_DEQUANT_MODE={fp8_dequant_mode!r}; "
                f"expected one of {sorted(VALID_DCU_FP8_MODES)}"
            )

        moe_backend = (effective.get("XENGINE_DCU_MOE_BACKEND", "auto").strip().lower() or "auto")
        if moe_backend not in VALID_DCU_MOE_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_DCU_MOE_BACKEND={moe_backend!r}; "
                f"expected one of {sorted(VALID_DCU_MOE_BACKENDS)}"
            )

        attn_backend = (effective.get("XENGINE_DCU_ATTN_BACKEND", "auto").strip().lower() or "auto")
        if attn_backend not in VALID_DCU_ATTN_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_DCU_ATTN_BACKEND={attn_backend!r}; "
                f"expected one of {sorted(VALID_DCU_ATTN_BACKENDS)}"
            )

        return cls(
            policy_path=policy_path,
            gfx_arch=gfx_arch,
            ar_algo=ar_algo,
            ar_blocks=ar_blocks,
            ar_threads=ar_threads,
            ar_oneshot_max_bytes=ar_oneshot_max_bytes,
            ar_twoshot_max_bytes=ar_twoshot_max_bytes,
            ar_fuse_rmsnorm_min_rows=ar_fuse_rmsnorm_min_rows,
            gemm_backend=gemm_backend,
            skinny_gemv_max_m=skinny_gemv_max_m,
            fp8_dequant_mode=fp8_dequant_mode,
            moe_backend=moe_backend,
            moe_w8a16=_parse_flag("XENGINE_DCU_MOE_W8A16", False, environ=effective),
            attn_backend=attn_backend,
            enable_hip_graph=_parse_flag("XENGINE_DCU_ENABLE_HIP_GRAPH", True, environ=effective),
            enable_tilelang=_parse_flag("XENGINE_DCU_ENABLE_TILELANG", False, environ=effective),
            enable_dushmem=_parse_flag("XENGINE_DCU_ENABLE_DUSHMEM", False, environ=effective),
            allow_synthetic_weights=_parse_flag(
                "XENGINE_DCU_ALLOW_SYNTHETIC_WEIGHTS", False, environ=effective
            ),
            observe_path=effective.get("XENGINE_DCU_OBSERVE_PATH", "").strip(),
            policy_load_result=policy_res,
        )


def select_dcu_allreduce_route(
    num_bytes: int,
    cfg: DcuRuntimeConfig,
    *,
    p2p_available: bool = True,
) -> str:
    """Select canonical BW1000 collective route (`hsw_1shot`, `hsw_2shot`, or `rccl`)."""
    if not p2p_available or cfg.ar_algo == "rccl":
        return "rccl"
    if cfg.ar_algo == "hsw_1shot":
        return "hsw_1shot"
    if cfg.ar_algo == "hsw_2shot":
        return "hsw_2shot"
    if num_bytes <= cfg.ar_oneshot_max_bytes:
        return "hsw_1shot"
    if num_bytes <= cfg.ar_twoshot_max_bytes:
        return "hsw_2shot"
    return "rccl"


def should_use_dcu_skinny_gemv(
    m_rows: int,
    n_out: int,
    k_in: int,
    cfg: DcuRuntimeConfig,
    *,
    is_quantized_weight: bool = False,
) -> bool:
    """Return True when BW1000 Wave64 skinny GEMV outperforms hipblasLt.

    Silicon measurements on BW1000_H (8 MiB L2, 301.6 TFLOPS BF16 hipblasLt):
    - Normal BF16 projections (`N < 65536`):
      * Small shapes (`N * K < 16M` elements, < 32 MiB): hipblasLt beats skinny
        GEMV on every M.
      * Large shapes (`N * K >= 16M`, e.g. `18432x2560`, `2560x9216`, `5120x5120`):
        skinny GEMV only wins at `M == 1` (`K >= 2048`); by `M == 2` hipblasLt
        already wins (`1.08x-1.21x`), and at `M == 8` (concurrency 5 decode bucket)
        hipblasLt is `2.45x-2.77x` faster (`74-84 us` vs `205 us` on `18432x2560`).
    - Ultra-tall BF16 `lm_head` (`N >= 65536`, e.g. `248320x1024`, `248320x2560`):
      * `K < 2048`: skinny wins `2.58x` at `M <= 2`, hipblasLt wins for `M >= 4`.
      * `K >= 2048`: skinny wins `1.86x-2.27x` at `M <= 4` (`1.01-1.49 ms` vs
        `2.30-2.78 ms`), while hipblasLt wins `1.72x-2.48x` for `M >= 5`
        (`1.04 ms` vs `1.78-2.60 ms`).
    - Quantized FP8-b128 / MXFP4-b32 weights: hipblasLt has no native FP8 GEMM on
      gfx936, so fused LDS-LUT skinny GEMV wins for all M <= `skinny_gemv_max_m`.
    """
    if m_rows <= 0 or n_out <= 0 or k_in <= 0:
        return False
    if cfg.gemm_backend == "hipblaslt":
        return False
    align = 16 if is_quantized_weight else 8
    if k_in % align != 0:
        return False
    if cfg.gemm_backend == "wave64_skinny":
        return m_rows <= 16
    if is_quantized_weight:
        return m_rows <= cfg.skinny_gemv_max_m
    if m_rows == 1 and k_in >= 2048:
        return True
    if n_out * k_in < 16_777_216:
        return False
    if n_out >= 65_536:
        effective_max_m = min(2, cfg.skinny_gemv_max_m) if k_in < 2048 else min(4, cfg.skinny_gemv_max_m)
        return m_rows <= effective_max_m
    return False


def clamp_mtp_avail_k(
    page_table_row: Sequence[int],
    last_pos: int,
    requested_k: int,
    *,
    dummy_page: int,
    num_kv_pages: int,
    page_size: int = 16,
) -> int:
    """Clamp MTP draft length `avail_k` so tail steps never write into `dummy_page`.

    Step `0` reads/writes at `last_pos` (already allocated by target forward). Tail steps
    `s_i in 1..requested_k-1` write KV at `pos = last_pos + s_i`, which requires a valid
    allocated physical page (`0 <= phys_page < num_kv_pages` and `!= dummy_page`).
    """
    if requested_k <= 1:
        return requested_k
    max_pages = len(page_table_row)
    allowed = 1
    for s_i in range(1, requested_k):
        page_idx = (last_pos + s_i) // page_size
        if page_idx >= max_pages:
            break
        phys_page = int(page_table_row[page_idx])
        if phys_page == dummy_page or phys_page < 0 or phys_page >= num_kv_pages:
            break
        allowed = s_i + 1
    return allowed


class _SyncEvent(Protocol):
    """Minimal event interface satisfied by `torch.cuda.Event` and CPU test doubles."""

    def record(self) -> object: ...
    def synchronize(self) -> object: ...


class AsyncH2DRingTracker:
    """Event-guarded ring slot allocator preventing CPU overwrite of in-flight pinned H2D DMA."""

    def __init__(self, events: Sequence[_SyncEvent]) -> None:
        if len(events) < 1:
            raise ValueError("AsyncH2DRingTracker requires at least 1 event slot")
        self._events = tuple(events)
        self._size = len(self._events)
        self._next_idx = 0
        self._in_use = [False] * self._size

    @property
    def size(self) -> int:
        return self._size

    def acquire(self) -> int:
        slot = self._next_idx
        self._next_idx = (slot + 1) % self._size
        if self._in_use[slot]:
            self._events[slot].synchronize()
        self._in_use[slot] = True
        return slot

    def record(self, slot: int) -> None:
        self._events[slot].record()
