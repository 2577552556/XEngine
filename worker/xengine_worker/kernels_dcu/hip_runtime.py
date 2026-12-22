# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Hygon DCU BW1000 (`gfx936` / DTK) runtime probing and AOT HIP C++ library loader.

Compiles the standalone HIP translation units under `kernels_dcu/csrc/` once into
a content-addressed `libxengine_dcu_ops_<sha12>.so` using `hipcc --offload-arch=<gfx>`
and binds their C-ABI entrypoints via `ctypes` so step hot paths never trigger
runtime recompilation or host synchronization.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
HIP_SOURCES: tuple[str, ...] = (
    "hsw_allreduce_kernels.hip",
    "dcu_skinny_gemv_kernels.hip",
    "dcu_fused_ops_kernels.hip",
    "dcu_qwen35_kernels.hip",
    "dcu_qwen4_kernels.hip",
)


@dataclass(frozen=True)
class DcuDeviceTelemetry:
    """Probed Hygon DCU device & DTK toolchain metadata."""

    available: bool
    device_count: int
    device_name: str
    gcn_arch: str
    compute_units: int
    wavefront_size: int
    lds_bytes: int
    l2_cache_bytes: int
    total_hbm_mib: int
    dtk_root: str
    hipcc_path: str
    tilelang_available: bool


def is_hip_dcu_runtime() -> bool:
    """Return True when PyTorch is built with HIP and a DCU/ROCm device is active."""
    try:
        import torch
    except ImportError:
        return False
    hip_ver = getattr(getattr(torch, "version", None), "hip", None)
    if not hip_ver:
        return False
    return bool(torch.cuda.is_available())


def _find_dtk_root() -> str:
    for candidate in (
        os.environ.get("DTK_ROOT", "").strip(),
        os.environ.get("ROCM_PATH", "").strip(),
        "/opt/dtk",
    ):
        if candidate and Path(candidate).is_dir():
            return candidate
    return ""


def _find_hipcc(dtk_root: str) -> str:
    if dtk_root:
        cand = Path(dtk_root) / "bin" / "hipcc"
        if cand.is_file():
            return str(cand)
    return shutil.which("hipcc") or ""


def _check_tilelang_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("tilelang") is not None
    except Exception:
        return False


def probe_dcu_environment(device_index: int = 0) -> DcuDeviceTelemetry:
    """Inspect active DCU device properties and DTK toolchain without mutating state."""
    dtk_root = _find_dtk_root()
    hipcc = _find_hipcc(dtk_root)
    tl_ok = _check_tilelang_available()

    if is_hip_dcu_runtime():
        import torch

        count = int(torch.cuda.device_count())
        idx = min(max(int(device_index), 0), max(count - 1, 0))
        props = torch.cuda.get_device_properties(idx)
        gcn_arch = str(getattr(props, "gcnArchName", "gfx936")).split(":")[0]
        return DcuDeviceTelemetry(
            available=count > 0,
            device_count=count,
            device_name=str(getattr(props, "name", "BW1000_H")),
            gcn_arch=gcn_arch or "gfx936",
            compute_units=int(getattr(props, "multi_processor_count", 80)),
            wavefront_size=int(getattr(props, "warp_size", 64)),
            lds_bytes=int(getattr(props, "shared_memory_per_block", 65536)),
            l2_cache_bytes=int(getattr(props, "L2_cache_size", 8388608)),
            total_hbm_mib=int(getattr(props, "total_memory", 0)) // (1024 * 1024),
            dtk_root=dtk_root,
            hipcc_path=hipcc,
            tilelang_available=tl_ok,
        )

    return DcuDeviceTelemetry(
        available=False,
        device_count=0,
        device_name="unknown",
        gcn_arch="gfx936",
        compute_units=80,
        wavefront_size=64,
        lds_bytes=65536,
        l2_cache_bytes=8388608,
        total_hbm_mib=65520,
        dtk_root=dtk_root,
        hipcc_path=hipcc,
        tilelang_available=tl_ok,
    )


def compute_dcu_csrc_fingerprint(gfx_arch: str = "gfx936") -> str:
    """Compute deterministic SHA-256 prefix across all HIP C++ kernel sources + target arch."""
    h = hashlib.sha256()
    h.update(gfx_arch.encode("utf-8"))
    for name in HIP_SOURCES:
        src = CSRC_DIR / name
        h.update(name.encode("utf-8"))
        h.update(src.read_bytes())
    return h.hexdigest()[:12]


class DcuHipKernelLibrary:
    """Thin ctypes binding over compiled `libxengine_dcu_ops_<hash>.so`."""

    def __init__(self, lib: ctypes.CDLL, lib_path: Path, gfx_arch: str) -> None:
        self._lib = lib
        self.lib_path = lib_path
        self.gfx_arch = gfx_arch
        self._bind_signatures()
        err = int(self._lib.xengine_dcu_init_fp8_lut())
        if err != 0:
            raise RuntimeError(f"xengine_dcu_init_fp8_lut failed with hipError_t={err}")

    def _bind_signatures(self) -> None:
        vp = ctypes.c_void_p
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        i64p = ctypes.POINTER(ctypes.c_int64)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        u32pp = ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32))
        vpp = ctypes.POINTER(ctypes.c_void_p)
        ci = ctypes.c_int
        cu32 = ctypes.c_uint32
        cf = ctypes.c_float

        self._lib.xengine_dcu_init_fp8_lut.argtypes = []
        self._lib.xengine_dcu_init_fp8_lut.restype = ci

        self._lib.xengine_dcu_skinny_gemv_bf16.argtypes = [vp, vp, vp, ci, ci, ci, vp]
        self._lib.xengine_dcu_skinny_gemv_bf16.restype = ci

        self._lib.xengine_dcu_skinny_gemv_fp8_b128.argtypes = [vp, u8p, f32p, vp, ci, ci, ci, vp]
        self._lib.xengine_dcu_skinny_gemv_fp8_b128.restype = ci

        self._lib.xengine_dcu_skinny_gemv_mxfp4_b32.argtypes = [vp, u8p, u8p, vp, ci, ci, ci, vp]
        self._lib.xengine_dcu_skinny_gemv_mxfp4_b32.restype = ci

        self._lib.xengine_dcu_dequant_fp8_b128_to_bf16.argtypes = [u8p, f32p, vp, ci, ci, vp]
        self._lib.xengine_dcu_dequant_fp8_b128_to_bf16.restype = ci

        self._lib.xengine_dcu_rmsnorm_bf16.argtypes = [vp, vp, vp, vp, ci, ci, cf, ci, vp]
        self._lib.xengine_dcu_rmsnorm_bf16.restype = ci

        self._lib.xengine_dcu_swiglu_bf16.argtypes = [vp, vp, ci, ci, vp]
        self._lib.xengine_dcu_swiglu_bf16.restype = ci

        self._lib.xengine_dcu_rope_neox_bf16.argtypes = [vp, f32p, f32p, i64p, ci, ci, ci, ci, vp]
        self._lib.xengine_dcu_rope_neox_bf16.restype = ci

        csz = ctypes.c_size_t
        self._lib.xengine_dcu_hsw_alloc_ipc_arena.argtypes = [csz, csz, vpp, vpp, vp, vp]
        self._lib.xengine_dcu_hsw_alloc_ipc_arena.restype = ci

        self._lib.xengine_dcu_hsw_open_ipc_handle.argtypes = [vp, vpp]
        self._lib.xengine_dcu_hsw_open_ipc_handle.restype = ci

        self._lib.xengine_dcu_hsw_close_ipc_handle.argtypes = [vp]
        self._lib.xengine_dcu_hsw_close_ipc_handle.restype = ci

        self._lib.xengine_dcu_hsw_free_arena.argtypes = [vp]
        self._lib.xengine_dcu_hsw_free_arena.restype = ci

        self._lib.xengine_dcu_hsw_allreduce_1shot_bf16.argtypes = [
            vp,
            vp,
            vpp,
            u32pp,
            ci,
            ci,
            ci,
            ci,
            ci,
            cu32,
            vp,
        ]
        self._lib.xengine_dcu_hsw_allreduce_1shot_bf16.restype = ci

        self._lib.xengine_dcu_hsw_allreduce_2shot_bf16.argtypes = [
            vp,
            vp,
            vpp,
            u32pp,
            ci,
            ci,
            ci,
            ci,
            ci,
            cu32,
            vp,
        ]
        self._lib.xengine_dcu_hsw_allreduce_2shot_bf16.restype = ci

        self._lib.xengine_dcu_hsw_allreduce_2shot_db_bf16.argtypes = [
            vp,
            vp,
            vpp,
            u32pp,
            ci,
            ci,
            ci,
            ci,
            vp,
        ]
        self._lib.xengine_dcu_hsw_allreduce_2shot_db_bf16.restype = ci

        self._lib.xengine_dcu_hsw_seed_barrier_seq.argtypes = [
            u32p,
            cu32,
            vp,
        ]
        self._lib.xengine_dcu_hsw_seed_barrier_seq.restype = ci

        self._lib.xengine_dcu_hsw_allreduce_rmsnorm_bf16.argtypes = [
            vp,
            vp,
            vp,
            vp,
            vpp,
            u32pp,
            ci,
            ci,
            ci,
            ci,
            cf,
            ci,
            ci,
            cu32,
            vp,
        ]
        self._lib.xengine_dcu_hsw_allreduce_rmsnorm_bf16.restype = ci

        self._lib.xengine_dcu_hsw_top2_argmax_merge.argtypes = [
            u32p,
            i32p,
            i32p,
            vpp,
            u32pp,
            ci,
            ci,
            ci,
            vp,
        ]
        self._lib.xengine_dcu_hsw_top2_argmax_merge.restype = ci

        self._lib.xengine_dcu_qwen35_conv1d_decode_bf16.argtypes = [
            vp, vp, vp, i32p, i32p, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_conv1d_decode_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_conv1d_prefill_bf16.argtypes = [
            vp, vp, vp, i32p, i32p, i32p, vp, i32p, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_conv1d_prefill_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_gdn_decode_fused_bf16.argtypes = [
            vp, vp, f32p, f32p, vp, f32p, i32p, i32p, vp, ci, ci, ci, ci, cf, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_gdn_decode_fused_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_gdn_decode_splitv_bf16.argtypes = [
            vp, vp, f32p, f32p, vp, f32p, i32p, i32p, f32p, vp, ci, ci, ci, ci, cf, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_gdn_decode_splitv_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_gdn_prefill_reg_bf16.argtypes = [
            vp, vp, f32p, f32p, vp, f32p, i32p, i32p, i32p, f32p, vp, i32p, f32p,
            ci, ci, ci, ci, ci, cf, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_gdn_prefill_reg_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_gdn_wy_prep_64_bf16.argtypes = [
            vp, vp, f32p, f32p, vp, vp, vp, vp, vp, f32p, f32p, f32p, ci, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_gdn_wy_prep_64_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_wy_inv64_and_mask_bf16.argtypes = [
            vp, vp, f32p, f32p, vp, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_wy_inv64_and_mask_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_wy_state_update_f32_bf16.argtypes = [
            f32p, vp, f32p, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_wy_state_update_f32_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_gated_rmsnorm_wy_bf16.argtypes = [
            vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_gated_rmsnorm_wy_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_apply_gate_transpose_bf16.argtypes = [
            vp, vp, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_apply_gate_transpose_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_attn_prologue_bf16.argtypes = [
            vp, vp, vp, f32p, f32p, i32p, i32p, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp
        ]
        self._lib.xengine_dcu_qwen35_attn_prologue_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_paged_gqa_decode_splitk_bf16.argtypes = [
            vp, vp, vp, vp, i32p, i32p, f32p, f32p, f32p, vp, ci, ci, ci, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_paged_gqa_decode_splitk_bf16.restype = ci

        self._lib.xengine_dcu_qwen35_paged_gqa_gated_bf16.argtypes = [
            vp, vp, vp, vp, i32p, i32p, i32p, vp, ci, ci, ci, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen35_paged_gqa_gated_bf16.restype = ci

        self._lib.xengine_dcu_top2_argmax_split_bf16.argtypes = [
            vp, f32p, i32p, f32p, i32p, f32p, f32p, i32p, i32p, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_top2_argmax_split_bf16.restype = ci

        self._lib.xengine_dcu_top2_argmax_local_stats_bf16.argtypes = [
            vp, f32p, i32p, f32p, i32p, f32p, f32p, u32p, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_top2_argmax_local_stats_bf16.restype = ci

        self._lib.xengine_dcu_top2_argmax_bf16.argtypes = [vp, i32p, i32p, ci, ci, vp]
        self._lib.xengine_dcu_top2_argmax_bf16.restype = ci

        ci64 = ctypes.c_int64
        self._lib.xengine_dcu_qwen4_widen_streams_4x_bf16.argtypes = [vp, vp, ci, vp]
        self._lib.xengine_dcu_qwen4_widen_streams_4x_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16.argtypes = [vp, vp, vp, ci, cf, vp]
        self._lib.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_hc_down_silu_split_bf16.argtypes = [
            vp, vp, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_hc_down_silu_split_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_hc_up_gate_mean_bf16.argtypes = [vp, vp, vp, ci, vp]
        self._lib.xengine_dcu_qwen4_hc_up_gate_mean_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_hc_combine_bf16.argtypes = [vp, vp, vp, ci, vp]
        self._lib.xengine_dcu_qwen4_hc_combine_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16.argtypes = [
            vp, vp, vp, vp, vp, ci, cf, vp
        ]
        self._lib.xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_ple_ngram_lookup_decode_bf16.argtypes = [
            i64p, i32p, i32p, i64p, i64p, i64p, i64p, vp, i64p, vp, ci64, ci64, ci64, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_ple_ngram_lookup_decode_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_ple_ngram_lookup_varlen_bf16.argtypes = [
            i64p, i32p, i32p, i32p, i64p, i64p, i64p, i64p, vp, i64p, vp, i32p, i64p,
            ci64, ci64, ci64, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_ple_ngram_lookup_varlen_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_ple_signed_sqrt_gate_bf16.argtypes = [
            vp, vp, vp, vp, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_ple_signed_sqrt_gate_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_ple_dilated_conv1d_decode_bf16.argtypes = [
            vp, vp, vp, vp, vp, i32p, i32p, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_ple_dilated_conv1d_decode_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_ple_dilated_conv1d_varlen_bf16.argtypes = [
            vp, vp, vp, vp, vp, i32p, i32p, i32p, i32p, vp, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_ple_dilated_conv1d_varlen_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_qsa_prologue_bf16.argtypes = [
            vp, i32p, i32p, i32p, vp, vp, vp, f32p, f32p, vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, ci, cf, vp
        ]
        self._lib.xengine_dcu_qwen4_qsa_prologue_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_qsa_idxk_decode_bf16.argtypes = [
            vp, i32p, i32p, i32p, vp, f32p, f32p, vp, vp, ci, ci, ci, ci, cf, vp
        ]
        self._lib.xengine_dcu_qwen4_qsa_idxk_decode_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_qsa_idxk_varlen_bf16.argtypes = [
            vp, i32p, i32p, i32p, i32p, vp, f32p, f32p, vp, vp, i32p, vp, ci, ci, ci, ci, cf, vp
        ]
        self._lib.xengine_dcu_qwen4_qsa_idxk_varlen_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_qsa_decode_sparse_bf16.argtypes = [
            vp, vp, vp, vp, vp, vp, i32p, i32p, i32p, i32p, f32p, i32p, f32p, f32p, f32p, vp,
            ci, ci, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_qsa_decode_sparse_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_router_topk8_shared_act_bf16.argtypes = [
            vp, i32p, vp, f32p, vp, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_router_topk8_shared_act_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_decode_bf16.argtypes = [
            vp, vp, vp, i32p, vp, vp, f32p, vp, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_decode_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_tiled_bf16.argtypes = [
            vp, vp, vp, i32p, vp, vp, f32p, i32p, i32p, i32p, vp, vp, vp, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_tiled_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_decode_w8a16.argtypes = [
            vp, vp, f32p, vp, f32p, i32p, vp, vp, f32p, vp, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_decode_w8a16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_tiled_w8a16.argtypes = [
            vp, vp, f32p, vp, f32p, i32p, vp, vp, f32p, i32p, i32p, i32p, vp, vp, vp, ci, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_tiled_w8a16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_bmm_prep_bf16.argtypes = [
            vp, i32p, i32p, i32p, i32p, vp, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_bmm_prep_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_bmm_swiglu_bf16.argtypes = [vp, vp, ci, ci, vp]
        self._lib.xengine_dcu_qwen4_moe_bmm_swiglu_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_bmm_finish_bf16.argtypes = [
            vp, vp, vp, i32p, vp, vp, i32p, i32p, i32p, vp, f32p, vp, vp, vp, ci, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_bmm_finish_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_hc_mix_gemv_m1_bf16.argtypes = [
            vp, vp, vp, vp, vp, vp, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_hc_mix_gemv_m1_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_grouped_scatter_bf16.argtypes = [
            vp, i32p, i32p, i32p, vp, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_grouped_scatter_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_grouped_fc2_k64_bf16.argtypes = [vp, vp, i32p, vp, vp]
        self._lib.xengine_dcu_qwen4_moe_grouped_fc2_k64_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_moe_grouped_combine_bf16.argtypes = [
            vp, i32p, vp, vp, f32p, vp, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_moe_grouped_combine_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_ungrouped_gemma_rmsnorm_8192_bf16.argtypes = [
            vp, vp, vp, ci, cf, vp
        ]
        self._lib.xengine_dcu_qwen4_ungrouped_gemma_rmsnorm_8192_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_mtp_fuse_residual_bf16.argtypes = [vp, vp, vp, ci, vp]
        self._lib.xengine_dcu_qwen4_mtp_fuse_residual_bf16.restype = ci

        self._lib.xengine_dcu_qwen4_copy_slot_idx_k_tail_bf16.argtypes = [
            vp, vp, i32p, ci, ci, vp
        ]
        self._lib.xengine_dcu_qwen4_copy_slot_idx_k_tail_bf16.restype = ci

    @property
    def raw(self) -> ctypes.CDLL:
        return self._lib


_CACHED_LIBS: dict[str, DcuHipKernelLibrary | None] = {}


def get_dcu_kernel_library(
    gfx_arch: str = "gfx936",
    *,
    cache_dir: Path | None = None,
) -> DcuHipKernelLibrary | None:
    """Compile (once) and load `libxengine_dcu_ops_<hash>.so` when DTK `hipcc` is present."""
    if gfx_arch in _CACHED_LIBS:
        return _CACHED_LIBS[gfx_arch]

    dtk_root = _find_dtk_root()
    hipcc = _find_hipcc(dtk_root)
    if not hipcc or not is_hip_dcu_runtime():
        _CACHED_LIBS[gfx_arch] = None
        return None

    fp = compute_dcu_csrc_fingerprint(gfx_arch)
    base_dir = (
        cache_dir
        if cache_dir is not None
        else Path(os.environ.get("TORCH_EXTENSIONS_DIR") or tempfile.gettempdir())
        / "xengine_dcu_ops"
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    so_path = base_dir / f"libxengine_dcu_ops_{gfx_arch}_{fp}.so"

    if not so_path.is_file():
        tmp_so = base_dir / f".tmp_{os.getpid()}_{so_path.name}"
        cmd = [
            hipcc,
            "-O3",
            "-shared",
            "-fPIC",
            f"--offload-arch={gfx_arch}",
            *(["-DXENGINE_DCU_HAS_MMAC=1"] if gfx_arch in ("gfx936", "gfx928") else []),
            *(str(CSRC_DIR / name) for name in HIP_SOURCES),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    wrapped = DcuHipKernelLibrary(lib, so_path, gfx_arch)
    _CACHED_LIBS[gfx_arch] = wrapped
    return wrapped


def current_hip_stream_ptr(device: Any = None) -> ctypes.c_void_p:
    """Return active PyTorch HIP stream handle as `ctypes.c_void_p`."""
    import torch

    stream = torch.cuda.current_stream(device)
    return ctypes.c_void_p(int(getattr(stream, "cuda_stream", 0)))
