# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1-Flash compute kernels for Huawei Ascend 910C (`torch_npu` + Ascend C).

Applies verified Ascend 910C optimization patterns:
- Custom Ascend C (`__aicore__`) operators built via `ascendc.cmake` + `TORCH_LIBRARY`
  (`dsv41_sparse_mla_fwd`, `dsv41_sparse_mla_splitk`, `dsv41_mhc_post_add`).
- Zero AiCPU fallbacks: avoids `bool.scatter_`, `int64` `argsort`, and `Pow` on BF16.
- Strict FP32 accumulation for Sinkhorn, RMSNorm, softmax, and router scoring; BF16 I/O.
- Optional `FRACTAL_NZ` (`format=29`) weight layout via `torch_npu.npu_format_cast`.
- Zero `.item()`, `.cpu()`, `.tolist()`, or device synchronization on hot paths.
"""

from __future__ import annotations

from contextlib import suppress
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_ASCEND_EXT: _AscendCOpsBridge | None = None
_ASCEND_EXT_TRIED: bool = False
_ASCEND_EXT_ERROR: str = ""
_ASCEND_EXT_PATH: str = ""
_ASCEND_NO_ACLNN: bool = False
_ASCEND_OP_DISPATCH: Any | None = None
_W8A8_GEMM_WS_CACHE: dict[torch.device, torch.Tensor] = {}


def set_ascend_no_aclnn_mode(enabled: bool) -> None:
    """Configure whether Ascend hot-path helpers bypass `aclnn`/`torch_npu` via Ascend C."""
    global _ASCEND_NO_ACLNN, _ASCEND_OP_DISPATCH
    val = bool(enabled)
    if _ASCEND_NO_ACLNN != val:
        _ASCEND_NO_ACLNN = val
        _ASCEND_OP_DISPATCH = None


def is_ascend_no_aclnn_mode() -> bool:
    """Return True when zero-`aclnn` standalone Ascend C dispatch mode is active."""
    return _ASCEND_NO_ACLNN


def get_ascend_op_dispatch(
    *,
    refresh: bool = False,
    aot_ops_lib: str = "",
) -> Any:
    """Return the cached per-operator Ascend capability dispatch table (probed once)."""
    global _ASCEND_OP_DISPATCH
    if _ASCEND_OP_DISPATCH is not None and not refresh and not aot_ops_lib:
        return _ASCEND_OP_DISPATCH
    from xengine_worker.kernels_ascend.op_dispatch import probe_ascend_op_dispatch

    ext = get_ascend_ops_extension(aot_ops_lib=aot_ops_lib)
    _ASCEND_OP_DISPATCH = probe_ascend_op_dispatch(
        no_aclnn=_ASCEND_NO_ACLNN,
        aot_ext=ext,
    )
    return _ASCEND_OP_DISPATCH


class _AscendCOpsBridge:
    """Thin ctypes wrapper around `libxengine_ascend_ops.so` (pure C ABI, NPUGraph-safe)."""

    def __init__(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        lib.xengine_launch_sparse_mla_fwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_sparse_mla_fwd.restype = None

        lib.xengine_launch_sparse_mla_splitk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_sparse_mla_splitk.restype = None

        lib.xengine_launch_mhc_post_add.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_mhc_post_add.restype = None

        lib.xengine_launch_mhc_pre_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_mhc_pre_rmsnorm.restype = None

        lib.xengine_launch_mhc_post_pre_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_mhc_post_pre_rmsnorm.restype = None

        lib.xengine_launch_rope_inplace.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_rope_inplace.restype = None

        lib.xengine_launch_mla_sink_inv_rope.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_mla_sink_inv_rope.restype = None

        if hasattr(lib, "xengine_launch_mla_sink_inv_rope_quant"):
            lib.xengine_launch_mla_sink_inv_rope_quant.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_mla_sink_inv_rope_quant.restype = None

        if hasattr(lib, "xengine_launch_inv_rope_quant"):
            lib.xengine_launch_inv_rope_quant.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_inv_rope_quant.restype = None

        lib.xengine_launch_mhc_sinkhorn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_mhc_sinkhorn.restype = None

        lib.xengine_launch_mhc_sinkhorn_bf16_rstd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_mhc_sinkhorn_bf16_rstd.restype = None

        lib.xengine_launch_mxfp4_gather_dequant.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_mxfp4_gather_dequant.restype = None

        if hasattr(lib, "xengine_launch_qkv_norm_rope_scatter"):
            lib.xengine_launch_qkv_norm_rope_scatter.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qkv_norm_rope_scatter.restype = None

        if hasattr(lib, "xengine_launch_qkv_norm_rope_scatter_v2"):
            lib.xengine_launch_qkv_norm_rope_scatter_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qkv_norm_rope_scatter_v2.restype = None

        if hasattr(lib, "xengine_launch_kv_norm_rope_scatter"):
            lib.xengine_launch_kv_norm_rope_scatter.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_kv_norm_rope_scatter.restype = None

        if hasattr(lib, "xengine_launch_comp_cr2_pool_norm_rope_scatter"):
            lib.xengine_launch_comp_cr2_pool_norm_rope_scatter.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_comp_cr2_pool_norm_rope_scatter.restype = None

        if hasattr(lib, "xengine_launch_mhc_gemv_bf16_f32"):
            lib.xengine_launch_mhc_gemv_bf16_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_mhc_gemv_bf16_f32.restype = None

        if hasattr(lib, "xengine_launch_router_topk_bf16"):
            lib.xengine_launch_router_topk_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_router_topk_bf16.restype = None

        if hasattr(lib, "xengine_launch_cube_w8a8_gmm"):
            lib.xengine_launch_cube_w8a8_gmm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_cube_w8a8_gmm.restype = None

        if hasattr(lib, "xengine_launch_cube_moe_quant_pack_meta"):
            lib.xengine_launch_cube_moe_quant_pack_meta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_cube_moe_quant_pack_meta.restype = None

        if hasattr(lib, "xengine_launch_cube_moe_route_plan"):
            lib.xengine_launch_cube_moe_route_plan.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_cube_moe_route_plan.restype = None

        if hasattr(lib, "xengine_launch_cube_moe_gather_a_zz"):
            lib.xengine_launch_cube_moe_gather_a_zz.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_cube_moe_gather_a_zz.restype = None

        if hasattr(lib, "xengine_launch_cube_moe_swiglu_quant_a2_zz"):
            lib.xengine_launch_cube_moe_swiglu_quant_a2_zz.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_cube_moe_swiglu_quant_a2_zz.restype = None

        if hasattr(lib, "xengine_launch_cube_moe_dequant_reduce"):
            lib.xengine_launch_cube_moe_dequant_reduce.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_cube_moe_dequant_reduce.restype = None

        if hasattr(lib, "xengine_launch_hccs_p2p_allgather"):
            lib.xengine_launch_hccs_p2p_allgather.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_hccs_p2p_allgather.restype = None

        if hasattr(lib, "xengine_launch_hccs_p2p_reducescatter_bf16"):
            lib.xengine_launch_hccs_p2p_reducescatter_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_hccs_p2p_reducescatter_bf16.restype = None

        if hasattr(lib, "xengine_launch_hccs_p2p_allreduce_bf16"):
            lib.xengine_launch_hccs_p2p_allreduce_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_hccs_p2p_allreduce_bf16.restype = None

        if hasattr(lib, "xengine_launch_hccs_p2p_allgather_mc"):
            lib.xengine_launch_hccs_p2p_allgather_mc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_hccs_p2p_allgather_mc.restype = None

        if hasattr(lib, "xengine_launch_hccs_p2p_reducescatter_bf16_mc"):
            lib.xengine_launch_hccs_p2p_reducescatter_bf16_mc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_hccs_p2p_reducescatter_bf16_mc.restype = None

        if hasattr(lib, "xengine_launch_hccs_p2p_allgather_qx_sx"):
            lib.xengine_launch_hccs_p2p_allgather_qx_sx.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_hccs_p2p_allgather_qx_sx.restype = None

        if hasattr(lib, "xengine_launch_mix_w8a8_moe"):
            lib.xengine_launch_mix_w8a8_moe.argtypes = (
                [ctypes.c_void_p] * 25 + [ctypes.c_int32] * 9 + [ctypes.c_float, ctypes.c_void_p]
            )
            lib.xengine_launch_mix_w8a8_moe.restype = None
        self._mix_w4a8 = getattr(lib, "xengine_launch_mix_w4a8_moe_v2", None)
        self.has_w4a8_bias = self._mix_w4a8 is not None
        if not self.has_w4a8_bias:
            self._mix_w4a8 = getattr(lib, "xengine_launch_mix_w4a8_moe", None)
        if self._mix_w4a8 is not None:
            self._mix_w4a8.argtypes = (
                [ctypes.c_void_p] * 25
                + [ctypes.c_int32] * (10 if self.has_w4a8_bias else 9)
                + [ctypes.c_float, ctypes.c_void_p]
            )
            self._mix_w4a8.restype = None
        _max_e_fn = getattr(lib, "xengine_mix_w4a8_moe_max_e_loc", None)
        if _max_e_fn is not None:
            _max_e_fn.argtypes = []
            _max_e_fn.restype = ctypes.c_int32
            self.mix_w4a8_max_e_loc = int(_max_e_fn())
        else:
            self.mix_w4a8_max_e_loc = 32
        if hasattr(lib, "xengine_launch_swa_mla_kv_gather"):
            lib.xengine_launch_swa_mla_kv_gather.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_swa_mla_kv_gather.restype = None
        if hasattr(lib, "xengine_launch_bf16_top2_pack"):
            lib.xengine_launch_bf16_top2_pack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_bf16_top2_pack.restype = None
        if hasattr(lib, "xengine_launch_mhc_post_pre_rmsnorm_v2"):
            lib.xengine_launch_mhc_post_pre_rmsnorm_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_mhc_post_pre_rmsnorm_v2.restype = None
        if hasattr(lib, "xengine_launch_mhc_gemv_sinkhorn"):
            lib.xengine_launch_mhc_gemv_sinkhorn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_mhc_gemv_sinkhorn.restype = None
        if hasattr(lib, "xengine_launch_swiglu_quant_router_topk"):
            lib.xengine_launch_swiglu_quant_router_topk.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_swiglu_quant_router_topk.restype = None
        if hasattr(lib, "xengine_launch_bf16_add_top1_pack"):
            lib.xengine_launch_bf16_add_top1_pack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_bf16_add_top1_pack.restype = None
        if hasattr(lib, "xengine_launch_attn_sink_softmax_bf16"):
            lib.xengine_launch_attn_sink_softmax_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_attn_sink_softmax_bf16.restype = None
        if hasattr(lib, "xengine_launch_mix_seq_shared_mla"):
            lib.xengine_launch_mix_seq_shared_mla.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # swa_rel
                ctypes.c_void_p,  # mla_slots
                ctypes.c_void_p,  # valid
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,  # B
                ctypes.c_int32,  # W
                ctypes.c_int32,  # H
                ctypes.c_int32,  # W_ext
                ctypes.c_int32,  # C_mla
                ctypes.c_int64,  # layer_swa_base
                ctypes.c_float,  # sm_scale
                ctypes.c_void_p,  # stream
            ]
            lib.xengine_launch_mix_seq_shared_mla.restype = None
        if hasattr(lib, "xengine_launch_mix_seq_shared_mla_v2"):
            lib.xengine_launch_mix_seq_shared_mla_v2.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # swa_rel
                ctypes.c_void_p,  # mla_slots
                ctypes.c_void_p,  # valid
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,  # B
                ctypes.c_int32,  # W
                ctypes.c_int32,  # H
                ctypes.c_int32,  # W_ext
                ctypes.c_int32,  # C_mla
                ctypes.c_int64,  # layer_swa_base
                ctypes.c_float,  # sm_scale
                ctypes.c_int32,  # apply_q_rope
                ctypes.c_void_p,  # stream
            ]
            lib.xengine_launch_mix_seq_shared_mla_v2.restype = None
        if hasattr(lib, "xengine_launch_mix_sparse_prefill_mla"):
            lib.xengine_launch_mix_sparse_prefill_mla.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # topk_idxs
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,  # S
                ctypes.c_int32,  # H
                ctypes.c_int32,  # K_topk
                ctypes.c_float,  # sm_scale
                ctypes.c_void_p,  # stream
            ]
            lib.xengine_launch_mix_sparse_prefill_mla.restype = None
        if hasattr(lib, "xengine_launch_mix_sparse_prefill_mla_v2"):
            lib.xengine_launch_mix_sparse_prefill_mla_v2.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # topk_idxs
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_void_p,  # swa_base
                ctypes.c_int32,  # S
                ctypes.c_int32,  # H
                ctypes.c_int32,  # K_topk
                ctypes.c_int32,  # swa_len
                ctypes.c_int32,  # mla_stride
                ctypes.c_int64,  # layer_swa_base
                ctypes.c_float,  # sm_scale
                ctypes.c_int32,  # apply_q_rope
                ctypes.c_void_p,  # stream
            ]
            lib.xengine_launch_mix_sparse_prefill_mla_v2.restype = None
        if hasattr(lib, "xengine_launch_indexer_relu_wsum_bf16"):
            lib.xengine_launch_indexer_relu_wsum_bf16.argtypes = [
                ctypes.c_void_p,  # raw_sc
                ctypes.c_void_p,  # w_idx
                ctypes.c_void_p,  # out_scores
                ctypes.c_int32,  # rows
                ctypes.c_int32,  # H_loc
                ctypes.c_int32,  # N_c
                ctypes.c_float,  # weight_scale
                ctypes.c_void_p,  # stream
            ]
            lib.xengine_launch_indexer_relu_wsum_bf16.restype = None
        if hasattr(lib, "xengine_launch_indexer_topk_slots_f32"):
            lib.xengine_launch_indexer_topk_slots_f32.argtypes = [
                ctypes.c_void_p,  # scores
                ctypes.c_void_p,  # cand_mask
                ctypes.c_void_p,  # comp_lens
                ctypes.c_void_p,  # row_seq_ids
                ctypes.c_void_p,  # mla_bt
                ctypes.c_void_p,  # out_topk
                ctypes.c_int32,  # rows
                ctypes.c_int32,  # N_c
                ctypes.c_int32,  # cand_stride
                ctypes.c_int32,  # bt_width
                ctypes.c_int32,  # lat_pp
                ctypes.c_int32,  # mla_arena_base
                ctypes.c_int32,  # out_stride
                ctypes.c_int32,  # out_col_off
                ctypes.c_int32,  # K
                ctypes.c_void_p,  # stream
            ]
            lib.xengine_launch_indexer_topk_slots_f32.restype = None
        if hasattr(lib, "xengine_launch_tp_top1_reduce"):
            lib.xengine_launch_tp_top1_reduce.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_tp_top1_reduce.restype = None
        if hasattr(lib, "xengine_launch_tp_top2_reduce"):
            lib.xengine_launch_tp_top2_reduce.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_tp_top2_reduce.restype = None
        if hasattr(lib, "xengine_launch_engram_lookup_dequant"):
            lib.xengine_launch_engram_lookup_dequant.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_engram_lookup_dequant.restype = None
        if hasattr(lib, "xengine_launch_engram_gated_residual"):
            lib.xengine_launch_engram_gated_residual.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_engram_gated_residual.restype = None
        if hasattr(lib, "xengine_launch_rmsnorm_bf16"):
            lib.xengine_launch_rmsnorm_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_rmsnorm_bf16.restype = None
        if hasattr(lib, "xengine_launch_swiglu_limited_bf16"):
            lib.xengine_launch_swiglu_limited_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_swiglu_limited_bf16.restype = None
        if hasattr(lib, "xengine_launch_dynamic_quant_i8"):
            lib.xengine_launch_dynamic_quant_i8.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_dynamic_quant_i8.restype = None
        if hasattr(lib, "xengine_launch_cube_bf16_gemm"):
            lib.xengine_launch_cube_bf16_gemm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_cube_bf16_gemm.restype = None
        if hasattr(lib, "xengine_launch_mix_w8a8_gemm"):
            lib.xengine_launch_mix_w8a8_gemm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_mix_w8a8_gemm.restype = None
        self._aiv_cores: int = 40
        if hasattr(lib, "xengine_set_max_aiv_cores"):
            lib.xengine_set_max_aiv_cores.argtypes = [ctypes.c_int32]
            lib.xengine_set_max_aiv_cores.restype = None
            vec_cores = 0
            if hasattr(torch, "npu") and hasattr(torch.npu, "get_device_properties"):
                with suppress(Exception):
                    props = torch.npu.get_device_properties(0)
                    vec_cores = int(getattr(props, "vector_core_num", 0) or 0)
            if vec_cores <= 0 and hasattr(lib, "xengine_rt_get_core_counts"):
                with suppress(Exception):
                    lib.xengine_rt_get_core_counts.argtypes = [
                        ctypes.c_int32,
                        ctypes.POINTER(ctypes.c_int32),
                        ctypes.POINTER(ctypes.c_int32),
                    ]
                    lib.xengine_rt_get_core_counts.restype = ctypes.c_int32
                    aic_c = ctypes.c_int32(0)
                    aiv_c = ctypes.c_int32(0)
                    if (
                        lib.xengine_rt_get_core_counts(0, ctypes.byref(aic_c), ctypes.byref(aiv_c))
                        == 0
                    ):
                        vec_cores = int(aiv_c.value)
            if vec_cores > 0:
                self._aiv_cores = vec_cores
                lib.xengine_set_max_aiv_cores(vec_cores)
        has_tq_sym = hasattr(lib, "xengine_has_torch_npu_async_taskq")
        tq_ready = False
        if has_tq_sym:
            lib.xengine_has_torch_npu_async_taskq.argtypes = []
            lib.xengine_has_torch_npu_async_taskq.restype = ctypes.c_int32
            tq_ready = int(lib.xengine_has_torch_npu_async_taskq()) == 1
        self._async_taskq_supported = bool(has_tq_sym and tq_ready and not _ASCEND_NO_ACLNN)
        self._use_async_taskq = False
        self._lib = lib
        self._so_path = so_path

    @staticmethod
    def _stream_ptr(device: torch.device) -> int:
        return int(torch.npu.current_stream(device).npu_stream)

    def _async_stream_ptr(self, device: torch.device) -> int:
        if self._use_async_taskq:
            return 0
        return self._stream_ptr(device)

    def has_swa_mla_kv_gather(self) -> bool:
        return hasattr(self._lib, "xengine_launch_swa_mla_kv_gather")

    def has_bf16_top2_pack(self) -> bool:
        return hasattr(self._lib, "xengine_launch_bf16_top2_pack")

    def has_bf16_add_top1_pack(self) -> bool:
        return hasattr(self._lib, "xengine_launch_bf16_add_top1_pack")

    def has_mhc_gemv_sinkhorn(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mhc_gemv_sinkhorn")

    def has_swiglu_quant_router_topk(self) -> bool:
        return hasattr(self._lib, "xengine_launch_swiglu_quant_router_topk")

    def has_mhc_post_pre_rmsnorm_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mhc_post_pre_rmsnorm_v2")

    def has_attn_sink_softmax_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_attn_sink_softmax_bf16")

    def has_mix_seq_shared_mla(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_seq_shared_mla")

    def has_mix_seq_shared_mla_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_seq_shared_mla_v2")

    def has_mix_sparse_prefill_mla(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_sparse_prefill_mla")

    def has_mix_sparse_prefill_mla_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_sparse_prefill_mla_v2")

    def has_indexer_relu_wsum(self) -> bool:
        return hasattr(self._lib, "xengine_launch_indexer_relu_wsum_bf16")

    def has_indexer_topk_slots(self) -> bool:
        return hasattr(self._lib, "xengine_launch_indexer_topk_slots_f32")

    def has_tp_top1_reduce(self) -> bool:
        return hasattr(self._lib, "xengine_launch_tp_top1_reduce")

    def has_tp_top2_reduce(self) -> bool:
        return hasattr(self._lib, "xengine_launch_tp_top2_reduce")

    def has_engram_lookup_dequant(self) -> bool:
        return hasattr(self._lib, "xengine_launch_engram_lookup_dequant")

    def has_engram_gated_residual(self) -> bool:
        return hasattr(self._lib, "xengine_launch_engram_gated_residual")

    def has_rmsnorm_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_rmsnorm_bf16")

    def has_swiglu_limited_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_swiglu_limited_bf16")

    def has_dynamic_quant_i8(self) -> bool:
        return hasattr(self._lib, "xengine_launch_dynamic_quant_i8")

    def has_cube_bf16_gemm(self) -> bool:
        return hasattr(self._lib, "xengine_launch_cube_bf16_gemm")

    def has_mix_w8a8_gemm(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_w8a8_gemm")

    def has_standalone_ops(self) -> bool:
        return (
            self.has_rmsnorm_bf16()
            and self.has_swiglu_limited_bf16()
            and self.has_dynamic_quant_i8()
            and self.has_cube_bf16_gemm()
            and self.has_mix_w8a8_gemm()
        )

    def has_thin_runtime(self) -> bool:
        return hasattr(self._lib, "xengine_rt_probe_caps")

    def engram_lookup_dequant(
        self,
        token_ids_i32: torch.Tensor,
        prev_window_i32: torch.Tensor,
        row_seq_ids_i64: torch.Tensor,
        row_rel_pos_i64: torch.Tensor,
        token_map_i64: torch.Tensor,
        multipliers_i64: torch.Tensor,
        primes_i64: torch.Tensor,
        offsets_i64: torch.Tensor,
        weight_u8: torch.Tensor,
        scale_u8: torch.Tensor,
        code_lut_f32: torch.Tensor,
        scale_lut_f32: torch.Tensor,
        out_bf16: torch.Tensor,
        *,
        vocab_start_idx: int,
        vocab_end_idx: int,
        pad_compressed_id: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_engram_lookup_dequant(
            token_ids_i32.data_ptr(),
            prev_window_i32.data_ptr(),
            row_seq_ids_i64.data_ptr(),
            row_rel_pos_i64.data_ptr(),
            token_map_i64.data_ptr(),
            multipliers_i64.data_ptr(),
            primes_i64.data_ptr(),
            offsets_i64.data_ptr(),
            weight_u8.data_ptr(),
            scale_u8.data_ptr(),
            code_lut_f32.data_ptr(),
            scale_lut_f32.data_ptr(),
            out_bf16.data_ptr(),
            int(token_ids_i32.shape[0]),
            int(prev_window_i32.shape[0]),
            int(token_map_i64.shape[0]),
            int(vocab_start_idx),
            int(vocab_end_idx),
            max(1, int(weight_u8.shape[0])),
            int(pad_compressed_id),
            self._stream_ptr(out_bf16.device),
        )
        return out_bf16

    def engram_gated_residual(
        self,
        h_stream_bf16: torch.Tensor,
        h_orig_bf16: torch.Tensor | None,
        kv_proj_bf16: torch.Tensor,
        qk_prod_f32: torch.Tensor,
        *,
        norm_eps: float = 1.0e-20,
    ) -> torch.Tensor:
        self._lib.xengine_launch_engram_gated_residual(
            h_stream_bf16.data_ptr(),
            h_orig_bf16.data_ptr() if h_orig_bf16 is not None else 0,
            kv_proj_bf16.data_ptr(),
            qk_prod_f32.data_ptr(),
            int(h_stream_bf16.shape[0]),
            int(h_stream_bf16.shape[2]),
            float(norm_eps),
            self._stream_ptr(h_stream_bf16.device),
        )
        return h_stream_bf16

    def tp_top1_reduce(
        self,
        pack_all: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        world_size: int,
        rows: int,
        rows_pad: int,
    ) -> torch.Tensor:
        if not (pack_all.is_contiguous() and out_tokens.is_contiguous()):
            raise ValueError("tp_top1_reduce requires contiguous tensors")
        self._lib.xengine_launch_tp_top1_reduce(
            pack_all.data_ptr(),
            out_tokens.data_ptr(),
            int(world_size),
            int(rows),
            int(rows_pad),
            self._async_stream_ptr(out_tokens.device),
        )
        return out_tokens

    def tp_top2_reduce(
        self,
        pack_all: torch.Tensor,
        out_tokens: torch.Tensor,
        out_logprobs: torch.Tensor,
        out_packed: torch.Tensor | None,
        *,
        world_size: int,
        rows: int,
        rows_pad: int,
    ) -> None:
        if not (
            pack_all.is_contiguous()
            and out_tokens.is_contiguous()
            and out_logprobs.is_contiguous()
            and (out_packed is None or out_packed.is_contiguous())
        ):
            raise ValueError("tp_top2_reduce requires contiguous tensors")
        self._lib.xengine_launch_tp_top2_reduce(
            pack_all.data_ptr(),
            out_tokens.data_ptr(),
            out_logprobs.data_ptr(),
            out_packed.data_ptr() if out_packed is not None else 0,
            int(world_size),
            int(rows),
            int(rows_pad),
            self._async_stream_ptr(out_tokens.device),
        )

    def attn_sink_softmax_bf16(
        self,
        scores_bf16: torch.Tensor,
        valid_bool: torch.Tensor,
        attn_sink_f32: torch.Tensor,
        probs_bf16: torch.Tensor,
        *,
        bw: int,
        num_heads: int,
        k_seq: int,
        sm_scale: float,
    ) -> torch.Tensor:
        if not (
            scores_bf16.is_contiguous()
            and valid_bool.is_contiguous()
            and attn_sink_f32.is_contiguous()
            and probs_bf16.is_contiguous()
        ):
            raise ValueError("attn_sink_softmax_bf16 requires contiguous tensors")
        self._lib.xengine_launch_attn_sink_softmax_bf16(
            scores_bf16.data_ptr(),
            valid_bool.data_ptr(),
            attn_sink_f32.data_ptr(),
            probs_bf16.data_ptr(),
            int(bw),
            int(num_heads),
            int(k_seq),
            float(sm_scale),
            self._stream_ptr(scores_bf16.device),
        )
        return probs_bf16

    def mix_seq_shared_mla(
        self,
        q: torch.Tensor,
        kv_source: torch.Tensor,
        valid_bool: torch.Tensor,
        attn_sink_f32: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        *,
        num_seqs: int,
        width: int,
        num_heads: int,
        w_ext: int,
        c_mla: int = 0,
        swa_rel_i32: torch.Tensor | None = None,
        mla_slots_i32: torch.Tensor | None = None,
        layer_swa_base: int = 0,
        sm_scale: float,
        cos_sin_f32: torch.Tensor | None = None,
        positions_i32: torch.Tensor | None = None,
        apply_q_rope: int = 0,
    ) -> torch.Tensor:
        valid_c = valid_bool if valid_bool.is_contiguous() else valid_bool.contiguous()
        sink_c = (
            attn_sink_f32
            if attn_sink_f32.is_contiguous() and attn_sink_f32.dtype == torch.float32
            else attn_sink_f32.float().contiguous()
        )
        swa_c = (
            None
            if swa_rel_i32 is None
            else (
                swa_rel_i32
                if swa_rel_i32.is_contiguous() and swa_rel_i32.dtype == torch.int32
                else swa_rel_i32.to(torch.int32).contiguous()
            )
        )
        mla_c = (
            None
            if mla_slots_i32 is None
            else (
                mla_slots_i32
                if mla_slots_i32.is_contiguous() and mla_slots_i32.dtype == torch.int32
                else mla_slots_i32.to(torch.int32).contiguous()
            )
        )
        cs_c = (
            None
            if cos_sin_f32 is None
            else (cos_sin_f32 if cos_sin_f32.is_contiguous() else cos_sin_f32.contiguous())
        )
        pos_c = (
            None
            if positions_i32 is None
            else (
                positions_i32
                if positions_i32.is_contiguous() and positions_i32.dtype == torch.int32
                else positions_i32.to(torch.int32).contiguous()
            )
        )
        if apply_q_rope != 0 and self.has_mix_seq_shared_mla_v2():
            self._lib.xengine_launch_mix_seq_shared_mla_v2(
                q.data_ptr(),
                kv_source.data_ptr(),
                swa_c.data_ptr() if swa_c is not None else 0,
                mla_c.data_ptr() if mla_c is not None else 0,
                valid_c.data_ptr(),
                sink_c.data_ptr(),
                cs_c.data_ptr() if cs_c is not None else 0,
                pos_c.data_ptr() if pos_c is not None else 0,
                out.data_ptr(),
                workspace.data_ptr(),
                int(num_seqs),
                int(width),
                int(num_heads),
                int(w_ext),
                int(c_mla),
                int(layer_swa_base),
                float(sm_scale),
                int(apply_q_rope),
                self._stream_ptr(q.device),
            )
            return out
        self._lib.xengine_launch_mix_seq_shared_mla(
            q.data_ptr(),
            kv_source.data_ptr(),
            swa_c.data_ptr() if swa_c is not None else 0,
            mla_c.data_ptr() if mla_c is not None else 0,
            valid_c.data_ptr(),
            sink_c.data_ptr(),
            cs_c.data_ptr() if cs_c is not None else 0,
            pos_c.data_ptr() if pos_c is not None else 0,
            out.data_ptr(),
            workspace.data_ptr(),
            int(num_seqs),
            int(width),
            int(num_heads),
            int(w_ext),
            int(c_mla),
            int(layer_swa_base),
            float(sm_scale),
            self._stream_ptr(q.device),
        )
        return out

    def mix_sparse_prefill_mla(
        self,
        q: torch.Tensor,
        kv_arena: torch.Tensor,
        topk_idxs_i32: torch.Tensor | None,
        attn_sink_f32: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        *,
        sm_scale: float,
        cos_sin_f32: torch.Tensor | None = None,
        positions_i32: torch.Tensor | None = None,
        swa_base_i32: torch.Tensor | None = None,
        layer_swa_base: int = 0,
        k_topk: int = 0,
        apply_q_rope: int = 0,
    ) -> torch.Tensor:
        q_c = q if q.is_contiguous() else q.contiguous()
        sink_c = (
            attn_sink_f32
            if attn_sink_f32.is_contiguous() and attn_sink_f32.dtype == torch.float32
            else attn_sink_f32.float().contiguous()
        )
        cs_c = (
            None
            if cos_sin_f32 is None
            else (cos_sin_f32 if cos_sin_f32.is_contiguous() else cos_sin_f32.contiguous())
        )
        pos_c = (
            None
            if positions_i32 is None
            else (
                positions_i32
                if positions_i32.is_contiguous() and positions_i32.dtype == torch.int32
                else positions_i32.to(torch.int32).contiguous()
            )
        )
        if (swa_base_i32 is not None or apply_q_rope != 0) and self.has_mix_sparse_prefill_mla_v2():
            swa_c = (
                None
                if swa_base_i32 is None
                else (
                    swa_base_i32
                    if swa_base_i32.is_contiguous() and swa_base_i32.dtype == torch.int32
                    else swa_base_i32.to(torch.int32).contiguous()
                )
            )
            swa_len = int(swa_c.shape[1]) if swa_c is not None else 0
            if topk_idxs_i32 is not None:
                if topk_idxs_i32.dtype == torch.int32 and topk_idxs_i32.stride(-1) == 1:
                    topk_ptr = topk_idxs_i32.data_ptr()
                    mla_stride = int(topk_idxs_i32.stride(0))
                    eff_k = int(k_topk) if k_topk > 0 else (swa_len + int(topk_idxs_i32.shape[1]))
                else:
                    topk_c = topk_idxs_i32.to(torch.int32).contiguous()
                    topk_ptr = topk_c.data_ptr()
                    mla_stride = int(topk_c.shape[1])
                    eff_k = int(k_topk) if k_topk > 0 else (swa_len + int(topk_c.shape[1]))
            else:
                topk_ptr = 0
                mla_stride = 0
                eff_k = int(k_topk) if k_topk > 0 else swa_len
            self._lib.xengine_launch_mix_sparse_prefill_mla_v2(
                q_c.data_ptr(),
                kv_arena.data_ptr(),
                topk_ptr,
                sink_c.data_ptr(),
                cs_c.data_ptr() if cs_c is not None else 0,
                pos_c.data_ptr() if pos_c is not None else 0,
                out.data_ptr(),
                workspace.data_ptr(),
                swa_c.data_ptr() if swa_c is not None else 0,
                int(q_c.shape[0]),
                int(q_c.shape[1]),
                int(eff_k),
                int(swa_len),
                int(mla_stride),
                int(layer_swa_base),
                float(sm_scale),
                int(apply_q_rope),
                self._stream_ptr(q_c.device),
            )
            return out
        assert topk_idxs_i32 is not None
        topk_c = (
            topk_idxs_i32
            if topk_idxs_i32.is_contiguous() and topk_idxs_i32.dtype == torch.int32
            else topk_idxs_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_mix_sparse_prefill_mla(
            q_c.data_ptr(),
            kv_arena.data_ptr(),
            topk_c.data_ptr(),
            sink_c.data_ptr(),
            cs_c.data_ptr() if cs_c is not None else 0,
            pos_c.data_ptr() if pos_c is not None else 0,
            out.data_ptr(),
            workspace.data_ptr(),
            int(q_c.shape[0]),
            int(q_c.shape[1]),
            int(topk_c.shape[1]),
            float(sm_scale),
            self._stream_ptr(q_c.device),
        )
        return out

    def indexer_relu_wsum_bf16(
        self,
        raw_sc: torch.Tensor,
        w_idx: torch.Tensor,
        out_scores: torch.Tensor,
        *,
        weight_scale: float,
    ) -> torch.Tensor:
        raw_c = raw_sc if raw_sc.is_contiguous() else raw_sc.contiguous()
        w_c = w_idx if w_idx.is_contiguous() else w_idx.contiguous()
        self._lib.xengine_launch_indexer_relu_wsum_bf16(
            raw_c.data_ptr(),
            w_c.data_ptr(),
            out_scores.data_ptr(),
            int(raw_c.shape[0]),
            int(raw_c.shape[1]),
            int(raw_c.shape[2]),
            float(weight_scale),
            self._stream_ptr(raw_c.device),
        )
        return out_scores

    def indexer_topk_slots_f32(
        self,
        scores_f32: torch.Tensor | None,
        cand_mask: torch.Tensor | None,
        comp_lens_i32: torch.Tensor,
        row_seq_ids_i32: torch.Tensor,
        mla_bt_i32: torch.Tensor,
        out_topk_i32: torch.Tensor,
        *,
        n_c: int,
        lat_pp: int,
        mla_arena_base: int,
        out_col_off: int,
        topk: int,
    ) -> torch.Tensor:
        sc_c = (
            None
            if scores_f32 is None
            else (scores_f32 if scores_f32.is_contiguous() else scores_f32.contiguous())
        )
        mk_c = (
            None
            if cand_mask is None
            else (cand_mask if cand_mask.is_contiguous() else cand_mask.contiguous())
        )
        cl_c = (
            comp_lens_i32
            if comp_lens_i32.is_contiguous() and comp_lens_i32.dtype == torch.int32
            else comp_lens_i32.to(torch.int32).contiguous()
        )
        sid_c = (
            row_seq_ids_i32
            if row_seq_ids_i32.is_contiguous() and row_seq_ids_i32.dtype == torch.int32
            else row_seq_ids_i32.to(torch.int32).contiguous()
        )
        bt_c = (
            mla_bt_i32
            if mla_bt_i32.is_contiguous() and mla_bt_i32.dtype == torch.int32
            else mla_bt_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_indexer_topk_slots_f32(
            sc_c.data_ptr() if sc_c is not None else 0,
            mk_c.data_ptr() if mk_c is not None else 0,
            cl_c.data_ptr(),
            sid_c.data_ptr(),
            bt_c.data_ptr(),
            out_topk_i32.data_ptr(),
            int(out_topk_i32.shape[0]),
            int(n_c),
            int(mk_c.shape[1]) if mk_c is not None else 0,
            int(bt_c.shape[1]),
            int(lat_pp),
            int(mla_arena_base),
            int(out_topk_i32.stride(0)),
            int(out_col_off),
            int(topk),
            self._stream_ptr(out_topk_i32.device),
        )
        return out_topk_i32

    def bf16_add_top1_pack(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        out_pack: torch.Tensor,
        *,
        b_row_stride: int,
        b_col_off: int,
        vocab_offset: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_bf16_add_top1_pack(
            a.data_ptr(),
            b.data_ptr(),
            out_pack.data_ptr(),
            int(a.shape[0]),
            int(a.shape[1]),
            int(b_row_stride),
            int(b_col_off),
            int(vocab_offset),
            self._async_stream_ptr(a.device),
        )
        return out_pack

    def mhc_gemv_sinkhorn(
        self,
        x_flat_bf16: torch.Tensor,
        w_bf16: torch.Tensor,
        rstd: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        *,
        ws: torch.Tensor | None = None,
        sinkhorn_iters: int = 20,
        hc_eps: float = 1.0e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x_flat_bf16.contiguous()
        w_c = w_bf16.contiguous()
        rstd_c = rstd.contiguous()
        sc_c = hc_scale.contiguous()
        bs_c = hc_base.contiguous()
        ws_ptr = ws.data_ptr() if ws is not None else 0
        self._lib.xengine_launch_mhc_gemv_sinkhorn(
            x_c.data_ptr(),
            w_c.data_ptr(),
            rstd_c.data_ptr(),
            sc_c.data_ptr(),
            bs_c.data_ptr(),
            pre_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            ws_ptr,
            int(x_c.shape[0]),
            int(x_c.shape[1]),
            int(sinkhorn_iters),
            float(hc_eps),
            self._stream_ptr(x_c.device),
        )
        return pre_out, post_out, comb_out

    def swiglu_quant_router_topk(
        self,
        gu: torch.Tensor,
        qa_out: torch.Tensor,
        sa_out: torch.Tensor,
        *,
        inter_dim: int,
        swiglu_limit: float = 10.0,
        logits: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        topk_w: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        logits_col_off: int = 0,
        num_experts: int = 0,
        top_k: int = 0,
        valid_rows: int = -1,
        route_scale: float = 1.5,
    ) -> None:
        m = int(gu.shape[0])
        gu_stride = int(gu.shape[1])
        if not (gu.is_contiguous() and qa_out.is_contiguous() and sa_out.is_contiguous()):
            raise ValueError("swiglu_quant_router_topk requires contiguous gu/qa_out/sa_out")
        has_r = (
            logits is not None
            and bias is not None
            and topk_w is not None
            and topk_ids is not None
            and num_experts > 0
            and top_k > 0
        )
        if has_r:
            assert (
                logits is not None
                and bias is not None
                and topk_w is not None
                and topk_ids is not None
            )
            if not (
                logits.is_contiguous()
                and bias.is_contiguous()
                and topk_w.is_contiguous()
                and topk_ids.is_contiguous()
            ):
                raise ValueError(
                    "swiglu_quant_router_topk requires contiguous logits/bias/topk_w/topk_ids"
                )
        lg_ptr = logits.data_ptr() if has_r and logits is not None else 0
        bs_ptr = bias.data_ptr() if has_r and bias is not None else 0
        tw_ptr = topk_w.data_ptr() if has_r and topk_w is not None else 0
        ti_ptr = topk_ids.data_ptr() if has_r and topk_ids is not None else 0
        lg_stride = int(logits.shape[1]) if has_r and logits is not None else 0
        vr = m if valid_rows < 0 else int(valid_rows)
        self._lib.xengine_launch_swiglu_quant_router_topk(
            gu.data_ptr(),
            lg_ptr,
            bs_ptr,
            qa_out.data_ptr(),
            sa_out.data_ptr(),
            tw_ptr,
            ti_ptr,
            m,
            int(inter_dim),
            gu_stride,
            lg_stride,
            int(logits_col_off),
            int(num_experts) if has_r else 0,
            int(top_k) if has_r else 0,
            vr,
            float(swiglu_limit),
            float(route_scale),
            self._stream_ptr(gu.device),
        )

    def bf16_top2_pack(
        self,
        logits: torch.Tensor,
        out_pack: torch.Tensor,
        *,
        vocab_offset: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_bf16_top2_pack(
            logits.data_ptr(),
            out_pack.data_ptr(),
            int(logits.shape[0]),
            int(logits.shape[1]),
            int(vocab_offset),
            self._async_stream_ptr(logits.device),
        )
        return out_pack

    def swa_mla_kv_gather(
        self,
        kv_arena: torch.Tensor,
        swa_rel_i32: torch.Tensor,
        mla_slots_i32: torch.Tensor | None,
        out_buf: torch.Tensor,
        *,
        layer_swa_base: int,
        copy_mla: int = 1,
    ) -> torch.Tensor:
        b = int(swa_rel_i32.shape[0])
        w_ext = int(swa_rel_i32.shape[1])
        c_mla = int(mla_slots_i32.shape[1]) if mla_slots_i32 is not None else 0
        mla_ptr = int(mla_slots_i32.data_ptr()) if mla_slots_i32 is not None else 0
        self._lib.xengine_launch_swa_mla_kv_gather(
            kv_arena.data_ptr(),
            swa_rel_i32.data_ptr(),
            mla_ptr,
            out_buf.data_ptr(),
            b,
            w_ext,
            c_mla,
            int(copy_mla),
            int(layer_swa_base),
            self._stream_ptr(kv_arena.device),
        )
        k_tot = w_ext + c_mla
        return out_buf[: b * k_tot].view(b, k_tot, 1, int(kv_arena.shape[-1]))

    def sparse_mla_fwd(
        self,
        q: torch.Tensor,
        kv_arena: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        kv_c = kv_arena.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.contiguous()
        self._lib.xengine_launch_sparse_mla_fwd(
            q_c.data_ptr(),
            kv_c.data_ptr(),
            sink_c.data_ptr(),
            idx_c.data_ptr(),
            out.data_ptr(),
            int(q_c.shape[0]),
            int(q_c.shape[1]),
            int(idx_c.shape[1]),
            float(sm_scale),
            self._stream_ptr(q_c.device),
        )
        return out

    def sparse_mla_splitk(
        self,
        q: torch.Tensor,
        kv_arena: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        part_o: torch.Tensor,
        part_m: torch.Tensor,
        part_l: torch.Tensor,
        out: torch.Tensor,
        num_splits: int,
        sm_scale: float,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        kv_c = kv_arena.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.contiguous()
        self._lib.xengine_launch_sparse_mla_splitk(
            q_c.data_ptr(),
            kv_c.data_ptr(),
            sink_c.data_ptr(),
            idx_c.data_ptr(),
            part_o.data_ptr(),
            part_m.data_ptr(),
            part_l.data_ptr(),
            out.data_ptr(),
            int(q_c.shape[0]),
            int(q_c.shape[1]),
            int(idx_c.shape[1]),
            int(num_splits),
            float(sm_scale),
            self._stream_ptr(q_c.device),
        )
        return out

    def mhc_post_add(
        self,
        sub_out: torch.Tensor,
        h_in: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        h_out: torch.Tensor,
    ) -> torch.Tensor:
        sub_c = sub_out.contiguous()
        hin_c = h_in.contiguous()
        post_c = post_mix.contiguous()
        comb_c = comb_mix.contiguous()
        self._lib.xengine_launch_mhc_post_add(
            sub_c.data_ptr(),
            hin_c.data_ptr(),
            post_c.data_ptr(),
            comb_c.data_ptr(),
            h_out.data_ptr(),
            int(sub_c.shape[0]),
            int(sub_c.shape[1]),
            self._stream_ptr(sub_c.device),
        )
        return h_out

    def mhc_pre_rmsnorm(
        self,
        h_in: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        out: torch.Tensor,
        eps: float,
        rstd_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hin_c = h_in.contiguous()
        pre_c = pre_mix.contiguous()
        w_c = norm_weight.contiguous()
        rstd_ptr = rstd_out.data_ptr() if rstd_out is not None else 0
        self._lib.xengine_launch_mhc_pre_rmsnorm(
            hin_c.data_ptr(),
            pre_c.data_ptr(),
            w_c.data_ptr(),
            out.data_ptr(),
            rstd_ptr,
            int(hin_c.shape[0]),
            int(hin_c.shape[2]),
            float(eps),
            self._stream_ptr(hin_c.device),
        )
        return out

    def mhc_post_pre_rmsnorm(
        self,
        sub_out: torch.Tensor,
        h_in: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        h_out: torch.Tensor,
        norm_out: torch.Tensor | None,
        eps: float,
        rstd_out: torch.Tensor | None = None,
        ws: torch.Tensor | None = None,
        qx_out: torch.Tensor | None = None,
        sx_out: torch.Tensor | None = None,
        sub2_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        sub_c = sub_out.contiguous()
        hin_c = h_in.contiguous()
        post_c = post_mix.contiguous()
        comb_c = comb_mix.contiguous()
        pre_c = pre_mix.contiguous()
        w_c = norm_weight.contiguous()
        rstd_ptr = rstd_out.data_ptr() if rstd_out is not None else 0
        norm_ptr = norm_out.data_ptr() if norm_out is not None else 0
        if hasattr(self._lib, "xengine_launch_mhc_post_pre_rmsnorm_v2"):
            sub2_c = sub2_out.contiguous() if sub2_out is not None else None
            sub2_ptr = sub2_c.data_ptr() if sub2_c is not None else 0
            ws_ptr = ws.data_ptr() if ws is not None else 0
            qx_ptr = qx_out.data_ptr() if qx_out is not None else 0
            sx_ptr = sx_out.data_ptr() if sx_out is not None else 0
            self._lib.xengine_launch_mhc_post_pre_rmsnorm_v2(
                sub_c.data_ptr(),
                sub2_ptr,
                hin_c.data_ptr(),
                post_c.data_ptr(),
                comb_c.data_ptr(),
                pre_c.data_ptr(),
                w_c.data_ptr(),
                h_out.data_ptr(),
                norm_ptr,
                rstd_ptr,
                ws_ptr,
                qx_ptr,
                sx_ptr,
                int(sub_c.shape[0]),
                int(sub_c.shape[1]),
                float(eps),
                self._stream_ptr(sub_c.device),
            )
            return h_out, norm_out
        if norm_out is None:
            raise RuntimeError("norm_out is required when mhc_post_pre_rmsnorm_v2 is unavailable")
        if sub2_out is not None:
            sub_c = (sub_c.float() + sub2_out.float()).to(sub_c.dtype).contiguous()
        self._lib.xengine_launch_mhc_post_pre_rmsnorm(
            sub_c.data_ptr(),
            hin_c.data_ptr(),
            post_c.data_ptr(),
            comb_c.data_ptr(),
            pre_c.data_ptr(),
            w_c.data_ptr(),
            h_out.data_ptr(),
            norm_ptr,
            rstd_ptr,
            int(sub_c.shape[0]),
            int(sub_c.shape[1]),
            float(eps),
            self._stream_ptr(sub_c.device),
        )
        return h_out, norm_out

    def rope_inplace(
        self,
        x: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_rope_inplace(
            x.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            int(x.shape[0]),
            int(x.shape[1]),
            int(x.shape[2]),
            1 if inverse else 0,
            self._stream_ptr(x.device),
        )
        return x

    def mla_sink_inv_rope(
        self,
        ao: torch.Tensor,
        lse: torch.Tensor,
        attn_sink: torch.Tensor,
        has_any: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        out: torch.Tensor,
        *,
        width: int,
    ) -> torch.Tensor:
        ao_c = ao.contiguous()
        lse_c = lse.contiguous() if lse.dtype == torch.float32 else lse.float().contiguous()
        sink_c = (
            attn_sink.contiguous()
            if attn_sink.dtype == torch.float32
            else attn_sink.float().contiguous()
        )
        ha_c = (
            has_any.contiguous()
            if has_any.dtype in (torch.uint8, torch.bool)
            else has_any.to(torch.uint8).contiguous()
        )
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_mla_sink_inv_rope(
            ao_c.data_ptr(),
            lse_c.data_ptr(),
            sink_c.data_ptr(),
            ha_c.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            out.data_ptr(),
            int(out.shape[0]),
            int(out.shape[1]),
            int(width),
            self._stream_ptr(out.device),
        )
        return out

    def has_mla_sink_inv_rope_quant(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mla_sink_inv_rope_quant")

    def has_inv_rope_quant(self) -> bool:
        return hasattr(self._lib, "xengine_launch_inv_rope_quant")

    def has_qkv_norm_rope_scatter_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_qkv_norm_rope_scatter_v2")

    def mla_sink_inv_rope_quant(
        self,
        ao: torch.Tensor,
        lse: torch.Tensor,
        attn_sink: torch.Tensor,
        has_any: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        out_i8: torch.Tensor,
        out_sc: torch.Tensor,
        *,
        num_rows: int,
        num_heads: int,
        width: int,
        heads_per_group: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ao_c = ao.contiguous()
        lse_c = lse.contiguous() if lse.dtype == torch.float32 else lse.float().contiguous()
        sink_c = (
            attn_sink.contiguous()
            if attn_sink.dtype == torch.float32
            else attn_sink.float().contiguous()
        )
        ha_c = (
            has_any.contiguous()
            if has_any.dtype in (torch.uint8, torch.bool)
            else has_any.to(torch.uint8).contiguous()
        )
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        g_dim = int(heads_per_group) * 512
        out_row_stride = int(out_i8.stride(0) // g_dim) if out_i8.ndim >= 3 else int(num_rows)
        self._lib.xengine_launch_mla_sink_inv_rope_quant(
            ao_c.data_ptr(),
            lse_c.data_ptr(),
            sink_c.data_ptr(),
            ha_c.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            out_i8.data_ptr(),
            out_sc.data_ptr(),
            int(num_rows),
            int(num_heads),
            int(width),
            int(heads_per_group),
            int(out_row_stride),
            self._stream_ptr(out_i8.device),
        )
        return out_i8, out_sc

    def inv_rope_quant(
        self,
        x: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        out_i8: torch.Tensor,
        out_sc: torch.Tensor,
        *,
        heads_per_group: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        g_dim = int(heads_per_group) * 512
        out_row_stride = int(out_i8.stride(0) // g_dim) if out_i8.ndim >= 3 else int(x.shape[0])
        self._lib.xengine_launch_inv_rope_quant(
            x.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            out_i8.data_ptr(),
            out_sc.data_ptr(),
            int(x.shape[0]),
            int(x.shape[1]),
            int(heads_per_group),
            int(out_row_stride),
            self._stream_ptr(out_i8.device),
        )
        return out_i8, out_sc

    def mhc_sinkhorn_bf16_rstd(
        self,
        proj_bf16: torch.Tensor,
        rstd: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        *,
        sinkhorn_iters: int = 20,
        hc_eps: float = 1.0e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj_c = proj_bf16.contiguous()
        rstd_c = rstd.contiguous()
        sc_c = hc_scale.contiguous()
        bs_c = hc_base.contiguous()
        self._lib.xengine_launch_mhc_sinkhorn_bf16_rstd(
            proj_c.data_ptr(),
            rstd_c.data_ptr(),
            sc_c.data_ptr(),
            bs_c.data_ptr(),
            pre_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            int(proj_c.shape[0]),
            int(sinkhorn_iters),
            float(hc_eps),
            self._stream_ptr(proj_c.device),
        )
        return pre_out, post_out, comb_out

    def mhc_sinkhorn(
        self,
        proj: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        *,
        sinkhorn_iters: int = 20,
        hc_eps: float = 1.0e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj_c = proj.contiguous()
        sc_c = hc_scale.contiguous()
        bs_c = hc_base.contiguous()
        self._lib.xengine_launch_mhc_sinkhorn(
            proj_c.data_ptr(),
            sc_c.data_ptr(),
            bs_c.data_ptr(),
            pre_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            int(proj_c.shape[0]),
            int(sinkhorn_iters),
            float(hc_eps),
            self._stream_ptr(proj_c.device),
        )
        return pre_out, post_out, comb_out

    def mxfp4_gather_dequant(
        self,
        packed_u8: torch.Tensor,
        scale_u8: torch.Tensor,
        expert_ids_i32: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        p_c = packed_u8.contiguous()
        s_c = scale_u8.contiguous()
        e_c = (
            expert_ids_i32.contiguous()
            if expert_ids_i32.dtype == torch.int32
            else expert_ids_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_mxfp4_gather_dequant(
            p_c.data_ptr(),
            s_c.data_ptr(),
            e_c.data_ptr(),
            out.data_ptr(),
            int(e_c.shape[0]),
            int(p_c.shape[1]),
            int(p_c.shape[2] * 2),
            self._stream_ptr(p_c.device),
        )
        return out

    def qkv_norm_rope_scatter(
        self,
        qkv_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        kv_norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        swa_slots_i64: torch.Tensor,
        qr_out: torch.Tensor | None,
        kv_arena: torch.Tensor,
        *,
        q_dim: int,
        kv_dim: int,
        layer_swa_base: int,
        eps: float = 1e-6,
        qr_i8: torch.Tensor | None = None,
        qr_sc: torch.Tensor | None = None,
    ) -> None:
        if hasattr(self._lib, "xengine_launch_qkv_norm_rope_scatter_v2"):
            self._lib.xengine_launch_qkv_norm_rope_scatter_v2(
                qkv_in.data_ptr(),
                q_norm_w.data_ptr(),
                kv_norm_w.data_ptr(),
                cos_sin.data_ptr(),
                positions_i32.data_ptr(),
                swa_slots_i64.data_ptr(),
                qr_out.data_ptr() if qr_out is not None else 0,
                kv_arena.data_ptr(),
                qr_i8.data_ptr() if qr_i8 is not None else 0,
                qr_sc.data_ptr() if qr_sc is not None else 0,
                int(qkv_in.shape[0]),
                int(q_dim),
                int(kv_dim),
                int(layer_swa_base),
                float(eps),
                self._stream_ptr(qkv_in.device),
            )
            return
        if qr_out is None:
            raise RuntimeError("qr_out is required when qkv_norm_rope_scatter_v2 is unavailable")
        self._lib.xengine_launch_qkv_norm_rope_scatter(
            qkv_in.data_ptr(),
            q_norm_w.data_ptr(),
            kv_norm_w.data_ptr(),
            cos_sin.data_ptr(),
            positions_i32.data_ptr(),
            swa_slots_i64.data_ptr(),
            qr_out.data_ptr(),
            kv_arena.data_ptr(),
            int(qkv_in.shape[0]),
            int(q_dim),
            int(kv_dim),
            int(layer_swa_base),
            float(eps),
            self._stream_ptr(qkv_in.device),
        )

    def kv_norm_rope_scatter(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        slots_i64: torch.Tensor,
        arena: torch.Tensor,
        *,
        arena_base: int,
        eps: float = 1e-6,
    ) -> None:
        self._lib.xengine_launch_kv_norm_rope_scatter(
            x.data_ptr(),
            norm_w.data_ptr(),
            cos_sin.data_ptr(),
            positions_i32.data_ptr(),
            slots_i64.data_ptr(),
            arena.data_ptr(),
            int(x.shape[0]),
            int(x.shape[1]),
            int(arena_base),
            float(eps),
            self._stream_ptr(x.device),
        )

    def comp_cr2_pool_norm_rope_scatter(
        self,
        c_both: torch.Tensor,
        state: torch.Tensor,
        norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        group_pos_i32: torch.Tensor,
        mla_slots_i64: torch.Tensor,
        c_slots_i64: torch.Tensor,
        ring_idx_i64: torch.Tensor,
        even_cs_i64: torch.Tensor,
        rel_pos_i64: torch.Tensor,
        latent_unrot_out: torch.Tensor,
        kv_arena: torch.Tensor,
        *,
        sc_dim: int = 1,
        mla_arena_base: int,
        eps: float = 1e-6,
    ) -> None:
        self._lib.xengine_launch_comp_cr2_pool_norm_rope_scatter(
            c_both.data_ptr(),
            state.data_ptr(),
            norm_w.data_ptr(),
            cos_sin.data_ptr(),
            group_pos_i32.data_ptr(),
            mla_slots_i64.data_ptr(),
            c_slots_i64.data_ptr(),
            ring_idx_i64.data_ptr(),
            even_cs_i64.data_ptr(),
            rel_pos_i64.data_ptr(),
            latent_unrot_out.data_ptr(),
            kv_arena.data_ptr(),
            int(c_both.shape[0]),
            int(sc_dim),
            int(mla_arena_base),
            float(eps),
            self._stream_ptr(c_both.device),
        )

    def mhc_gemv_bf16_f32(
        self,
        x_bf16: torch.Tensor,
        w_nk_bf16: torch.Tensor,
        rstd_f32: torch.Tensor,
        out_f32: torch.Tensor,
    ) -> torch.Tensor:
        self._lib.xengine_launch_mhc_gemv_bf16_f32(
            x_bf16.data_ptr(),
            w_nk_bf16.data_ptr(),
            rstd_f32.data_ptr(),
            out_f32.data_ptr(),
            int(x_bf16.shape[0]),
            int(x_bf16.shape[1]),
            int(w_nk_bf16.shape[0]),
            self._stream_ptr(x_bf16.device),
        )
        return out_f32

    def router_topk_bf16(
        self,
        logits_bf16: torch.Tensor,
        bias_f32: torch.Tensor,
        topk_w_f32: torch.Tensor,
        topk_ids_i32: torch.Tensor,
        *,
        route_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._lib.xengine_launch_router_topk_bf16(
            logits_bf16.data_ptr(),
            bias_f32.data_ptr(),
            topk_w_f32.data_ptr(),
            topk_ids_i32.data_ptr(),
            int(logits_bf16.shape[0]),
            int(logits_bf16.shape[1]),
            int(topk_w_f32.shape[1]),
            float(route_scale),
            self._stream_ptr(logits_bf16.device),
        )
        return topk_w_f32, topk_ids_i32

    def has_cube_w8a8_moe(self) -> bool:
        return hasattr(self._lib, "xengine_launch_cube_w8a8_gmm")

    def has_hccs_p2p(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allgather") and hasattr(
            self._lib, "xengine_launch_hccs_p2p_reducescatter_bf16"
        )

    def hccs_p2p_allgather(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        chunk_bytes: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_allgather(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(chunk_bytes),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def hccs_p2p_reducescatter_bf16(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        slice_elems: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_reducescatter_bf16(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(slice_elems),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def has_hccs_p2p_allreduce_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allreduce_bf16")

    def has_hccs_p2p_mc(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allgather_mc") and hasattr(
            self._lib, "xengine_launch_hccs_p2p_reducescatter_bf16_mc"
        )

    def has_hccs_p2p_qx_sx(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allgather_qx_sx")

    def hccs_p2p_allgather_qx_sx(
        self,
        qx_in: torch.Tensor,
        sx_in: torch.Tensor,
        qx_out: torch.Tensor,
        sx_out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        mhc_rows: int,
        qx_chunk_bytes: int,
        use_mc_layout: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._lib.xengine_launch_hccs_p2p_allgather_qx_sx(
            qx_in.data_ptr(),
            sx_in.data_ptr(),
            qx_out.data_ptr(),
            sx_out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(mhc_rows),
            int(qx_chunk_bytes),
            1 if use_mc_layout else 0,
            self._async_stream_ptr(qx_in.device),
        )
        return qx_out, sx_out

    def hccs_p2p_allgather_mc(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        chunk_bytes: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_allgather_mc(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(chunk_bytes),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def hccs_p2p_reducescatter_bf16_mc(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        slice_elems: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_reducescatter_bf16_mc(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(slice_elems),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def hccs_p2p_allreduce_bf16(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        num_elems: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_allreduce_bf16(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(num_elems),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def has_mix_w8a8_moe(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_w8a8_moe")

    def has_mix_w4a8_moe(self) -> bool:
        return (
            self._mix_w4a8 is not None
            and not _detect_soc_version().startswith("Ascend950")
        )

    def mix_w4a8_moe(
        self,
        x_slice: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13_nz: torch.Tensor,
        w13_sc: torch.Tensor,
        w2_nz: torch.Tensor,
        w2_sc: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        x_pack: torch.Tensor,
        x_ag: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_cnt: torch.Tensor,
        slot_tok: torch.Tensor,
        slot_xsc: torch.Tensor,
        tok_map: torch.Tensor,
        num_act: torch.Tensor,
        route_ws: torch.Tensor,
        a13_zz: torch.Tensor,
        c13_i32: torch.Tensor,
        a2_zz: torch.Tensor,
        a2_sc: torch.Tensor,
        c2_i32: torch.Tensor,
        y_all: torch.Tensor,
        moe_out: torch.Tensor,
        *,
        hidden_size: int,
        inter_dim: int,
        rank: int,
        world_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int,
        max_slots: int,
        swiglu_limit: float = 10.0,
    ) -> torch.Tensor:
        if e_loc == 48 and self.mix_w4a8_max_e_loc < 48:
            tmp = torch.empty_like(moe_out)
            for lo in (0, 24):
                s = slice(lo, lo + 24)
                self.mix_w4a8_moe(
                    x_slice,
                    topk_ids,
                    topk_w,
                    w13_nz[s],
                    w13_sc[s],
                    w2_nz[s],
                    w2_sc[s],
                    peer_ptrs,
                    epoch,
                    x_pack,
                    x_ag,
                    slot_eid,
                    slot_cnt,
                    slot_tok,
                    slot_xsc,
                    tok_map,
                    num_act,
                    route_ws,
                    a13_zz,
                    c13_i32,
                    a2_zz,
                    a2_sc,
                    c2_i32,
                    y_all,
                    tmp if lo else moe_out,
                    hidden_size=hidden_size,
                    inter_dim=inter_dim,
                    rank=rank,
                    world_size=world_size,
                    e_lo=e_lo + lo,
                    e_loc=24,
                    top_k=top_k,
                    max_slots=max_slots,
                    swiglu_limit=swiglu_limit,
                )
            return moe_out.add_(tmp)
        planes = 2 if w13_sc.ndim == 3 else 1
        if planes == 2 and (
            not self.has_w4a8_bias
            or inter_dim != 2304
            or hidden_size != 5120
            or w13_sc.shape != (e_loc, 2, 2 * inter_dim)
            or w2_sc.shape != (e_loc, 2, hidden_size)
        ):
            raise ValueError("Expected V4.1 ModelSlim scale/bias planes and W4A8 v2 kernel")
        self._mix_w4a8(
            x_slice.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            w13_nz.data_ptr(),
            w13_sc.data_ptr(),
            w2_nz.data_ptr(),
            w2_sc.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            x_pack.data_ptr(),
            x_ag.data_ptr(),
            slot_eid.data_ptr(),
            slot_cnt.data_ptr(),
            slot_tok.data_ptr(),
            slot_xsc.data_ptr(),
            tok_map.data_ptr(),
            num_act.data_ptr(),
            route_ws.data_ptr(),
            a13_zz.data_ptr(),
            c13_i32.data_ptr(),
            a2_zz.data_ptr(),
            a2_sc.data_ptr(),
            c2_i32.data_ptr(),
            y_all.data_ptr(),
            moe_out.data_ptr(),
            int(x_slice.shape[0]),
            int(hidden_size),
            int(inter_dim),
            int(rank),
            int(world_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(max_slots),
            *((planes,) if self.has_w4a8_bias else ()),
            float(swiglu_limit),
            self._stream_ptr(x_slice.device),
        )
        return moe_out

    def mix_w8a8_moe(
        self,
        x_slice: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13_nz: torch.Tensor,
        w13_sc: torch.Tensor,
        w2_nz: torch.Tensor,
        w2_sc: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        x_pack: torch.Tensor,
        x_ag: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_cnt: torch.Tensor,
        slot_tok: torch.Tensor,
        slot_xsc: torch.Tensor,
        tok_map: torch.Tensor,
        num_act: torch.Tensor,
        route_ws: torch.Tensor,
        a13_zz: torch.Tensor,
        c13_i32: torch.Tensor,
        a2_zz: torch.Tensor,
        a2_sc: torch.Tensor,
        c2_i32: torch.Tensor,
        y_all: torch.Tensor,
        moe_out: torch.Tensor,
        *,
        hidden_size: int,
        inter_dim: int,
        rank: int,
        world_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int,
        max_slots: int,
        swiglu_limit: float = 10.0,
    ) -> torch.Tensor:
        self._lib.xengine_launch_mix_w8a8_moe(
            x_slice.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            w13_nz.data_ptr(),
            w13_sc.data_ptr(),
            w2_nz.data_ptr(),
            w2_sc.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            x_pack.data_ptr(),
            x_ag.data_ptr(),
            slot_eid.data_ptr(),
            slot_cnt.data_ptr(),
            slot_tok.data_ptr(),
            slot_xsc.data_ptr(),
            tok_map.data_ptr(),
            num_act.data_ptr(),
            route_ws.data_ptr(),
            a13_zz.data_ptr(),
            c13_i32.data_ptr(),
            a2_zz.data_ptr(),
            a2_sc.data_ptr(),
            c2_i32.data_ptr(),
            y_all.data_ptr(),
            moe_out.data_ptr(),
            int(x_slice.shape[0]),
            int(hidden_size),
            int(inter_dim),
            int(rank),
            int(world_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(max_slots),
            float(swiglu_limit),
            self._stream_ptr(x_slice.device),
        )
        return moe_out

    def cube_w8a8_gmm(
        self,
        a_zz: torch.Tensor,
        b_nz: torch.Tensor,
        slot_eid: torch.Tensor,
        num_active: torch.Tensor,
        c_i32: torch.Tensor,
        *,
        N: int,
        K: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_cube_w8a8_gmm(
            a_zz.data_ptr(),
            b_nz.data_ptr(),
            slot_eid.data_ptr(),
            num_active.data_ptr(),
            c_i32.data_ptr(),
            int(N),
            int(K),
            self._stream_ptr(a_zz.device),
        )
        return c_i32

    def cube_moe_quant_pack_meta(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        x_packed_i8: torch.Tensor,
    ) -> None:
        self._lib.xengine_launch_cube_moe_quant_pack_meta(
            x_bf16.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            x_packed_i8.data_ptr(),
            int(x_bf16.shape[0]),
            int(x_bf16.shape[1]),
            int(topk_ids.shape[1]),
            self._stream_ptr(x_bf16.device),
        )

    def cube_moe_route_plan(
        self,
        x_ag_packed_i8: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_count: torch.Tensor,
        slot_tok_idx: torch.Tensor,
        slot_x_sc: torch.Tensor,
        tok_slot_map: torch.Tensor,
        num_active: torch.Tensor,
        route_ws: torch.Tensor,
        *,
        hidden_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int,
        max_slots: int,
    ) -> None:
        self._lib.xengine_launch_cube_moe_route_plan(
            x_ag_packed_i8.data_ptr(),
            slot_eid.data_ptr(),
            slot_count.data_ptr(),
            slot_tok_idx.data_ptr(),
            slot_x_sc.data_ptr(),
            tok_slot_map.data_ptr(),
            num_active.data_ptr(),
            route_ws.data_ptr(),
            int(x_ag_packed_i8.shape[0]),
            int(hidden_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(max_slots),
            self._stream_ptr(x_ag_packed_i8.device),
        )

    def cube_moe_gather_a_zz(
        self,
        x_ag_packed_i8: torch.Tensor,
        slot_count: torch.Tensor,
        slot_tok_idx: torch.Tensor,
        num_active: torch.Tensor,
        a_zz: torch.Tensor,
        *,
        hidden_size: int,
    ) -> None:
        self._lib.xengine_launch_cube_moe_gather_a_zz(
            x_ag_packed_i8.data_ptr(),
            slot_count.data_ptr(),
            slot_tok_idx.data_ptr(),
            num_active.data_ptr(),
            a_zz.data_ptr(),
            int(hidden_size),
            self._stream_ptr(x_ag_packed_i8.device),
        )

    def cube_moe_swiglu_quant_a2_zz(
        self,
        c13_i32: torch.Tensor,
        w13_sc: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_count: torch.Tensor,
        slot_x_sc: torch.Tensor,
        num_active: torch.Tensor,
        a2_zz: torch.Tensor,
        a2_sc: torch.Tensor,
        *,
        inter_dim: int,
        swiglu_limit: float = 10.0,
    ) -> None:
        self._lib.xengine_launch_cube_moe_swiglu_quant_a2_zz(
            c13_i32.data_ptr(),
            w13_sc.data_ptr(),
            slot_eid.data_ptr(),
            slot_count.data_ptr(),
            slot_x_sc.data_ptr(),
            num_active.data_ptr(),
            a2_zz.data_ptr(),
            a2_sc.data_ptr(),
            int(inter_dim),
            float(swiglu_limit),
            self._stream_ptr(c13_i32.device),
        )

    def cube_moe_dequant_reduce(
        self,
        c2_i32: torch.Tensor,
        w2_sc: torch.Tensor,
        a2_sc: torch.Tensor,
        slot_eid: torch.Tensor,
        tok_slot_map: torch.Tensor,
        meta_ag: torch.Tensor,
        y_all: torch.Tensor,
        *,
        top_k: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_cube_moe_dequant_reduce(
            c2_i32.data_ptr(),
            w2_sc.data_ptr(),
            a2_sc.data_ptr(),
            slot_eid.data_ptr(),
            tok_slot_map.data_ptr(),
            meta_ag.data_ptr(),
            y_all.data_ptr(),
            int(y_all.shape[0]),
            int(y_all.shape[1]),
            int(top_k),
            self._stream_ptr(y_all.device),
        )
        return y_all

    def rmsnorm_bf16(
        self,
        x: Any,
        weight: Any,
        out: Any,
        *,
        eps: float = 1.0e-20,
        stream_ptr: int | None = None,
    ) -> Any:
        rows = int(x.numel() // x.shape[-1])
        hidden = int(x.shape[-1])
        s = self._stream_ptr(x.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_rmsnorm_bf16(
            x.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            rows,
            hidden,
            float(eps),
            s,
        )
        return out

    def swiglu_limited_bf16(
        self,
        gate_up: Any,
        out: Any,
        *,
        limit: float = 10.0,
        stream_ptr: int | None = None,
    ) -> Any:
        inter = int(out.shape[-1])
        rows = int(out.numel() // inter)
        s = self._stream_ptr(gate_up.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_swiglu_limited_bf16(
            gate_up.data_ptr(),
            out.data_ptr(),
            rows,
            inter,
            float(limit),
            s,
        )
        return out

    def dynamic_quant_i8(
        self,
        x: Any,
        qx: Any,
        scale: Any,
        *,
        stream_ptr: int | None = None,
    ) -> tuple[Any, Any]:
        k = int(x.shape[-1])
        rows = int(x.numel() // k)
        s = self._stream_ptr(x.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_dynamic_quant_i8(
            x.data_ptr(),
            qx.data_ptr(),
            scale.data_ptr(),
            rows,
            k,
            s,
        )
        return qx, scale

    def cube_bf16_gemm(
        self,
        a: Any,
        b: Any,
        c: Any,
        *,
        batch: int = 1,
        m: int,
        n: int,
        k: int,
        trans_b: bool = False,
        out_f32: bool = False,
        stream_ptr: int | None = None,
    ) -> Any:
        s = self._stream_ptr(a.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_cube_bf16_gemm(
            a.data_ptr(),
            b.data_ptr(),
            c.data_ptr(),
            int(batch),
            int(m),
            int(n),
            int(k),
            1 if trans_b else 0,
            1 if out_f32 else 0,
            s,
        )
        return c

    def mix_w8a8_gemm(
        self,
        x_i8: Any,
        w_i8: Any,
        x_sc: Any,
        w_sc: Any,
        ws_i32: Any,
        out: Any,
        *,
        m: int,
        n: int,
        k: int,
        trans_b: bool = True,
        w_sc_is_bf16: bool = True,
        stream_ptr: int | None = None,
    ) -> Any:
        s = self._stream_ptr(x_i8.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_mix_w8a8_gemm(
            x_i8.data_ptr(),
            w_i8.data_ptr(),
            x_sc.data_ptr(),
            w_sc.data_ptr(),
            ws_i32.data_ptr(),
            out.data_ptr(),
            int(m),
            int(n),
            int(k),
            1 if trans_b else 0,
            1 if w_sc_is_bf16 else 0,
            s,
        )
        return out


# Exact IEEE-754 FP4 E2M1 magnitude table (nibble 0..15 -> signed float32)
_E2M1_TABLE_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_E4M3_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_UE8M0_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_MHC_POST_WS_CACHE: dict[torch.device, torch.Tensor] = {}
_MHC_GEMV_WS_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_mhc_post_ws(device: torch.device) -> torch.Tensor:
    ws = _MHC_POST_WS_CACHE.get(device)
    if ws is None:
        ws = torch.zeros((3, 48, 32), dtype=torch.float32, device=device)
        _MHC_POST_WS_CACHE[device] = ws
    return ws


def _get_mhc_gemv_ws(device: torch.device) -> torch.Tensor:
    ws = _MHC_GEMV_WS_CACHE.get(device)
    if ws is None:
        ws = torch.zeros((5, 48, 32), dtype=torch.float32, device=device)
        _MHC_GEMV_WS_CACHE[device] = ws
    return ws


def _get_e2m1_lut(device: torch.device) -> torch.Tensor:
    lut = _E2M1_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_E2M1_TABLE_VALUES, dtype=torch.float32, device=device)
        _E2M1_LUT_CACHE[device] = lut
    return lut


def _build_e4m3_table() -> list[float]:
    table: list[float] = []
    for byte in range(256):
        sign = -1.0 if (byte & 0x80) else 1.0
        exp = (byte >> 3) & 0x0F
        man = byte & 0x07
        if exp == 0:
            val = sign * (man / 8.0) * (2.0**-6)
        elif exp == 15 and man == 7:
            val = 0.0  # NaN -> safe 0 for lookup tables
        else:
            val = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        table.append(val)
    return table


def _get_e4m3_lut(device: torch.device) -> torch.Tensor:
    lut = _E4M3_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_build_e4m3_table(), dtype=torch.float32, device=device)
        _E4M3_LUT_CACHE[device] = lut
    return lut


def _get_ue8m0_lut(device: torch.device) -> torch.Tensor:
    lut = _UE8M0_LUT_CACHE.get(device)
    if lut is None:
        vals = [0.0 if b == 255 else float(2.0 ** (b - 127)) for b in range(256)]
        lut = torch.tensor(vals, dtype=torch.float32, device=device)
        _UE8M0_LUT_CACHE[device] = lut
    return lut


_INT8_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_int8_lut(device: torch.device) -> torch.Tensor:
    lut = _INT8_LUT_CACHE.get(device)
    if lut is None:
        vals = [float(b - 256 if b >= 128 else b) for b in range(256)]
        lut = torch.tensor(vals, dtype=torch.float32, device=device)
        _INT8_LUT_CACHE[device] = lut
    return lut


def _find_cann_root() -> Path | None:
    for cand in (
        os.environ.get("ASCEND_HOME_PATH", ""),
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/cann/aarch64-linux",
        "/usr/local/Ascend/cann/x86_64-linux",
        "/usr/local/Ascend/ascend-toolkit/latest",
    ):
        if not cand:
            continue
        p = Path(cand)
        if any(
            (p / rel).is_file()
            for rel in (
                "aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
            )
        ):
            return p
    return None


_NPU_VEC_CORES: int | None = None


def get_npu_vector_core_num() -> int:
    """Return physical AIV core count on device 0 (48 on 9392, 40 on 9362, 0 on CPU)."""
    global _NPU_VEC_CORES
    if _NPU_VEC_CORES is None:
        cores = 0
        with suppress(Exception):
            import torch_npu

            if torch.npu.is_available():
                props = torch_npu.npu.get_device_properties(0)
                cores = int(getattr(props, "vector_core_num", 0))
        _NPU_VEC_CORES = cores
    return _NPU_VEC_CORES


def _resolve_cmake_soc_version(soc_version: str, cann_root: Path | None = None) -> str:
    from xengine_worker.kernels_ascend.aclrt_runtime import resolve_cmake_soc_version

    return resolve_cmake_soc_version(soc_version, cann_root)


def _detect_soc_version() -> str:
    with suppress(Exception):
        if hasattr(torch, "npu") and torch.npu.is_available():
            name = str(torch.npu.get_device_name(0))
            if name.startswith("Ascend"):
                return name
    with suppress(Exception):
        from xengine_worker.kernels_ascend.aclrt_runtime import probe_ascend_capabilities

        caps = probe_ascend_capabilities()
        if caps.soc_version.startswith("Ascend"):
            return caps.soc_version
    return "Ascend910_9382"


def get_ascend_ops_extension(
    *,
    force_rebuild: bool = False,
    aot_ops_lib: str = "",
) -> _AscendCOpsBridge | None:
    """Resolve pre-compiled AOT `libxengine_ascend_ops.so` (or build on-demand) via pure C ABI.

    Does not require `torch_npu` to load a pre-compiled AOT binary; compatible with both
    `torch.Tensor` (`torch_npu`) and standalone `NpuBuffer` (`aclrt_runtime`).
    """
    global _ASCEND_EXT, _ASCEND_EXT_TRIED, _ASCEND_EXT_ERROR, _ASCEND_EXT_PATH, _ASCEND_OP_DISPATCH
    if _ASCEND_EXT is not None and not force_rebuild:
        if not aot_ops_lib or str(aot_ops_lib) == _ASCEND_EXT_PATH:
            return _ASCEND_EXT
    if _ASCEND_EXT_TRIED and not force_rebuild and not aot_ops_lib:
        return None
    _ASCEND_EXT_TRIED = True

    from xengine_worker.kernels_ascend.aclrt_runtime import (
        detect_cann_version,
        resolve_aot_ops_library,
    )

    csrc_dir = Path(__file__).resolve().parent / "csrc"
    build_dir = csrc_dir / "build"

    try:
        so_path: Path | None = None
        if not force_rebuild:
            so_path = resolve_aot_ops_library(
                explicit_path=aot_ops_lib,
                soc_version=_detect_soc_version(),
                cann_version=detect_cann_version(),
            )
        if so_path is None:
            if aot_ops_lib:
                raise FileNotFoundError(f"Configured AOT library missing: {aot_ops_lib}")
            cann_root = _find_cann_root()
            if cann_root is None:
                _ASCEND_EXT_ERROR = "CANN ascendc.cmake not found and no prebuilt AOT .so present"
                return None
            soc_version = _resolve_cmake_soc_version(_detect_soc_version(), cann_root)
            if not force_rebuild and soc_version.startswith("Ascend950"):
                _ASCEND_EXT_ERROR = (
                    f"No prebuilt Ascend C AOT .so for {soc_version}; skipping JIT CMake"
                )
                return None
            build_dir.mkdir(parents=True, exist_ok=True)
            cfg_cmd = [
                "cmake",
                "-B",
                str(build_dir),
                "-S",
                str(csrc_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DSOC_VERSION={soc_version}",
                f"-DASCEND_CANN_PACKAGE_PATH={cann_root}",
                f"-DASCEND_PYTHON_EXECUTABLE={sys.executable}",
            ]
            subprocess.run(cfg_cmd, check=True)
            subprocess.run(["cmake", "--build", str(build_dir), "-j16"], check=True)
            so_path = build_dir / "libxengine_ascend_ops.so"

        _ASCEND_EXT = _AscendCOpsBridge(so_path)
        _ASCEND_EXT_PATH = str(so_path)
        _ASCEND_EXT_ERROR = ""
        _ASCEND_OP_DISPATCH = None
        return _ASCEND_EXT
    except Exception as exc:
        _ASCEND_EXT_ERROR = f"{type(exc).__name__}: {exc}"
        _ASCEND_EXT = None
        return None


def is_ascendc_available() -> bool:
    return get_ascend_ops_extension() is not None


def last_ascendc_error() -> str:
    return _ASCEND_EXT_ERROR


def cast_weight_nz(weight: torch.Tensor, *, enable: bool = True) -> torch.Tensor:
    """Optionally cast 2D/3D linear/MoE weights to Ascend FRACTAL_NZ (format=29)."""
    if not enable or weight.device.type != "npu":
        return weight
    if not get_ascend_op_dispatch().nz_format_cast:
        return weight
    with suppress(Exception):
        import torch_npu

        if not _detect_soc_version().startswith("Ascend950"):
            torch.npu.config.allow_internal_format = True
        return torch_npu.npu_format_cast(weight.contiguous(), 29)
    return weight


def _get_w8a8_gemm_ws(device: torch.device, max_aic: int = 24) -> torch.Tensor:
    ws = _W8A8_GEMM_WS_CACHE.get(device)
    need = max(max_aic, 24) * 2 * 64 * 128
    if ws is None or ws.numel() < need:
        ws = torch.empty((need,), dtype=torch.int32, device=device)
        _W8A8_GEMM_WS_CACHE[device] = ws
    return ws


def dense_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    out_f32: bool = False,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """Dense BF16 GEMM (`[M, K] @ [K, N]` or `[B, M, K] @ [B, K, N]`) with zero-`aclnn` Ascend C path."""
    use_standalone = (
        (get_ascend_op_dispatch().dense_bf16_gemm == "ascendc")
        if no_aclnn is None
        else bool(no_aclnn)
    )
    if (
        use_standalone
        and a.device.type == "npu"
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.dim() in (2, 3)
        and b.dim() == a.dim()
    ):
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_cube_bf16_gemm():
            a_c = a if a.is_contiguous() else a.contiguous()
            if a_c.dim() == 2:
                batch = 1
                m, k = int(a_c.shape[0]), int(a_c.shape[1])
                n = int(b.shape[1])
                if b.is_contiguous():
                    b_raw = b
                    trans_b = False
                elif b.transpose(0, 1).is_contiguous():
                    b_raw = b.transpose(0, 1)
                    trans_b = True
                else:
                    b_raw = b.contiguous()
                    trans_b = False
                out_shape: tuple[int, ...] = (m, n)
            else:
                batch, m, k = int(a_c.shape[0]), int(a_c.shape[1]), int(a_c.shape[2])
                n = int(b.shape[2])
                if b.is_contiguous():
                    b_raw = b
                    trans_b = False
                elif b.transpose(1, 2).is_contiguous():
                    b_raw = b.transpose(1, 2)
                    trans_b = True
                else:
                    b_raw = b.contiguous()
                    trans_b = False
                out_shape = (batch, m, n)
            out_dtype = torch.float32 if out_f32 else torch.bfloat16
            if out is not None and out.is_contiguous() and out.dtype == out_dtype:
                c = out
            else:
                c = torch.empty(out_shape, dtype=out_dtype, device=a_c.device)
            ext.cube_bf16_gemm(
                a_c,
                b_raw,
                c,
                batch=batch,
                m=m,
                n=n,
                k=k,
                trans_b=trans_b,
                out_f32=out_f32,
            )
            if out is not None and c is not out:
                out.copy_(c)
                return out
            return c

    if a.dim() == 3:
        res = torch.bmm(a, b, out=out) if (out is not None and not out_f32) else torch.bmm(a, b)
    elif a.dim() == 2 and b.dim() == 2:
        res = torch.mm(a, b, out=out) if (out is not None and not out_f32) else torch.mm(a, b)
    elif out is not None and not out_f32:
        res = torch.matmul(a, b, out=out)
    else:
        res = torch.matmul(a, b)
    if out_f32 and res.dtype != torch.float32:
        res = res.float()
    if out is not None and res is not out:
        out.copy_(res)
        return out
    return res


def dense_dynamic_quant_i8(
    x: torch.Tensor,
    *,
    qx_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
    no_aclnn: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic INT8 activation quantization with per-op Ascend C fallback."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.dynamic_quant == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if use_standalone and x.device.type == "npu" and x.dtype == torch.bfloat16:
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_dynamic_quant_i8():
            x_c = x if x.is_contiguous() else x.contiguous()
            rows = int(x_c.numel() // x_c.shape[-1])
            qx = (
                qx_out
                if (qx_out is not None and qx_out.is_contiguous())
                else torch.empty(x_c.shape, dtype=torch.int8, device=x_c.device)
            )
            sc = (
                scale_out
                if (scale_out is not None and scale_out.is_contiguous())
                else torch.empty((rows,), dtype=torch.float32, device=x_c.device)
            )
            ext.dynamic_quant_i8(x_c, qx, sc)
            return qx, sc

    if x.device.type == "npu" and (
        dispatch.dynamic_quant == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu)
    ):
        import torch_npu

        qx, sc = torch_npu.npu_dynamic_quant(x)
        if qx_out is not None:
            qx_out.copy_(qx)
            qx = qx_out
        if scale_out is not None:
            scale_out.copy_(sc)
            sc = scale_out
        return qx, sc

    xf = x.float()
    amax = xf.abs().amax(dim=-1).clamp_min(1.0e-8)
    sc = amax / 127.0
    qx = torch.round(xf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    if qx_out is not None:
        qx_out.copy_(qx)
        qx = qx_out
    if scale_out is not None:
        scale_out.copy_(sc)
        sc = scale_out
    return qx, sc


def dense_w8a8_gemm(
    x_i8: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    x_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """Dense W8A8 INT8 GEMM (`[M, K] @ [K, N]` -> BF16) with per-op MIX Ascend C fallback."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.dense_w8a8_gemm == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if use_standalone and x_i8.device.type == "npu":
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_mix_w8a8_gemm():
            x_c = x_i8 if x_i8.is_contiguous() else x_i8.contiguous()
            m, k = int(x_c.shape[0]), int(x_c.shape[1])
            n = int(w_i8.shape[1])
            if w_i8.transpose(0, 1).is_contiguous():
                w_raw = w_i8.transpose(0, 1)
                trans_b = True
            elif w_i8.is_contiguous():
                w_raw = w_i8
                trans_b = False
            else:
                w_raw = w_i8.transpose(0, 1).contiguous()
                trans_b = True
            xs_c = (
                x_scale
                if (x_scale.is_contiguous() and x_scale.dtype == torch.float32)
                else x_scale.to(torch.float32).contiguous()
            )
            ws_is_bf16 = w_scale.dtype == torch.bfloat16
            wsc_c = w_scale if w_scale.is_contiguous() else w_scale.contiguous()
            c = (
                out
                if (out is not None and out.is_contiguous() and out.dtype == torch.bfloat16)
                else torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
            )
            ws_i32 = _get_w8a8_gemm_ws(x_c.device, max_aic=max(ext._aiv_cores // 2, 24))
            ext.mix_w8a8_gemm(
                x_c,
                w_raw,
                xs_c,
                wsc_c,
                ws_i32,
                c,
                m=m,
                n=n,
                k=k,
                trans_b=trans_b,
                w_sc_is_bf16=ws_is_bf16,
            )
            if out is not None and c is not out:
                out.copy_(c)
                return out
            return c

    if x_i8.device.type == "npu" and (
        dispatch.dense_w8a8_gemm == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu)
    ):
        import torch_npu

        res = torch_npu.npu_quant_matmul(
            x_i8,
            w_i8,
            w_scale,
            pertoken_scale=x_scale,
            output_dtype=torch.bfloat16,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    acc = (
        torch.matmul(x_i8.float(), w_i8.float())
        * x_scale.float().unsqueeze(-1)
        * w_scale.float().unsqueeze(0)
    )
    res = acc.to(torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


_MEGA_MOE_OPS_CACHE: tuple[Any, Any] | None = None
_MEGA_MOE_OPS_PROBED = False


def mega_moe_supports_shared_fusion(soc_version: str | None = None) -> bool:
    """Return True only on Ascend 950 (`arch35`) where `aclnnMegaMoe` executes shared experts."""
    from xengine_worker.ascend_config import (
        mega_moe_supports_shared_fusion as _supports_shared,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _supports_shared(soc)


def mega_moe_uses_mxfp4(soc_version: str | None = None) -> bool:
    """Return True on Ascend 950 (`arch35`) where `aclnnMegaMoe` uses native W4A8-MXFP4."""
    from xengine_worker.ascend_config import (
        mega_moe_uses_mxfp4 as _uses_mxfp4,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _uses_mxfp4(soc)


def resolve_ascend_dp_size(
    requested_dp: int,
    *,
    world_size: int,
    enable_dp_attn: bool,
    soc_version: str | None = None,
) -> int:
    """Resolve effective Attention DP size using the detected Ascend SoC."""
    from xengine_worker.ascend_config import (
        resolve_ascend_dp_size as _resolve_dp,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _resolve_dp(
        requested_dp,
        world_size=world_size,
        enable_dp_attn=enable_dp_attn,
        soc_version=soc,
    )


def resolve_sparse_attn_backend(
    requested: str,
    *,
    soc_version: str | None = None,
) -> str:
    """Resolve effective sparse attention backend using the detected Ascend SoC."""
    from xengine_worker.ascend_config import (
        resolve_sparse_attn_backend as _resolve_attn,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _resolve_attn(requested, soc_version=soc)


def _wrap_guarded_mega_moe(raw_fn: Any, *, soc_version: str | None = None) -> Any:
    from xengine_worker.ascend_config import wrap_guarded_mega_moe

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return wrap_guarded_mega_moe(raw_fn, soc_version=soc)


def load_cann_mega_moe_ops() -> tuple[Any, Any] | None:
    """Lazily load CANN 9.2+ `cann_ops_transformer` MegaMoE (`get_symm_buffer_for_mega_moe`, `mega_moe`).

    Stubs top-level `cann_ops_transformer` package namespaces if not yet imported so only
    `mega_moe` and `comm_context` are compiled/loaded rather than all 35+ ops in the package.
    Returns `None` on CANN < 9.2 or when `cann_ops_transformer` cannot be built/loaded.
    """
    global _MEGA_MOE_OPS_CACHE, _MEGA_MOE_OPS_PROBED
    if _MEGA_MOE_OPS_PROBED:
        return _MEGA_MOE_OPS_CACHE
    _MEGA_MOE_OPS_PROBED = True
    try:
        import importlib
        import importlib.util
        import sys
        import types

        spec = importlib.util.find_spec("cann_ops_transformer")
        if spec is None or not spec.submodule_search_locations:
            return None
        root = str(next(iter(spec.submodule_search_locations)))
        if "cann_ops_transformer" not in sys.modules:
            for pkg, p in [
                ("cann_ops_transformer", root),
                ("cann_ops_transformer.ops", os.path.join(root, "ops")),
                ("cann_ops_transformer.ops.mc2", os.path.join(root, "ops", "mc2")),
                (
                    "cann_ops_transformer.ops.mc2.mega_moe",
                    os.path.join(root, "ops", "mc2", "mega_moe"),
                ),
            ]:
                if pkg not in sys.modules:
                    m = types.ModuleType(pkg)
                    m.__path__ = [p]
                    sys.modules[pkg] = m
        mm = importlib.import_module("cann_ops_transformer.ops.mc2.mega_moe.mega_moe")
        cc = importlib.import_module("cann_ops_transformer.ops.mc2.common.comm_context")
        if hasattr(cc, "comm_context_op_builder"):
            cc.comm_context_op_builder.load()
        _MEGA_MOE_OPS_CACHE = (
            mm.get_symm_buffer_for_mega_moe,
            _wrap_guarded_mega_moe(mm.mega_moe),
        )
    except Exception:
        _MEGA_MOE_OPS_CACHE = None
    return _MEGA_MOE_OPS_CACHE


# ---------------------------------------------------------------------------
# RMSNorm & Interleaved YaRN RoPE
# ---------------------------------------------------------------------------


def rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-20,
    out: torch.Tensor | None = None,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """Exact RMSNorm in BF16 (per-op auto fallback to Ascend C when `npu_rms_norm` absent or `no_aclnn`)."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.rmsnorm == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if x.device.type == "npu":
        if use_standalone and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
            ext = get_ascend_ops_extension()
            if ext is not None and ext.has_rmsnorm_bf16():
                x_c = x if x.is_contiguous() else x.contiguous()
                w_c = weight if weight.is_contiguous() else weight.contiguous()
                dst = (
                    out
                    if (out is not None and out.is_contiguous() and out.dtype == torch.bfloat16)
                    else torch.empty_like(x_c)
                )
                ext.rmsnorm_bf16(x_c, w_c, dst, eps=eps)
                if out is not None and dst is not out:
                    out.copy_(dst)
                    return out
                return dst
        if dispatch.rmsnorm == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu):
            with suppress(Exception):
                import torch_npu

                y, _ = torch_npu.npu_rms_norm(x, weight, epsilon=eps)
                if out is not None:
                    out.copy_(y)
                    return out
                return y
    xf = x.float()
    rrms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    y = (xf * rrms).to(x.dtype) * weight
    if out is not None:
        out.copy_(y)
        return out
    return y


def gather_bt_2d(
    bt: torch.Tensor, row_idx: torch.Tensor | int, col_idx: torch.Tensor
) -> torch.Tensor:
    """AI-Core 2D block-table lookup avoiding CANN AICPU `aclnnIndex` (~150 us/call)."""
    c_i64 = col_idx if col_idx.dtype == torch.int64 else col_idx.to(torch.int64)
    if isinstance(row_idx, int):
        return bt[row_idx].index_select(0, c_i64)
    r_i64 = row_idx if row_idx.dtype == torch.int64 else row_idx.to(torch.int64)
    if r_i64.dim() == 2 and r_i64.shape[1] == 1:
        r1d = r_i64.squeeze(1)
        r_sel = bt.index_select(0, r1d)
        if c_i64.dim() == 2 and c_i64.shape[0] == 1:
            return r_sel.index_select(1, c_i64.squeeze(0))
        if c_i64.dim() == 2 and c_i64.shape[0] == r1d.shape[0]:
            return r_sel.gather(1, c_i64)
    rb, cb = torch.broadcast_tensors(r_i64, c_i64)
    flat = (rb * bt.shape[1] + cb).reshape(-1)
    return bt.reshape(-1).index_select(0, flat).view(rb.shape)


def apply_rope_inplace(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    rope_dim: int = 64,
    inverse: bool = False,
    use_ascendc: bool = True,
    cos_interleave: torch.Tensor | None = None,
    sin_interleave: torch.Tensor | None = None,
    cos_step: torch.Tensor | None = None,
    sin_step: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply interleaved YaRN RoPE (`cos_sin: [max_len, rope_dim]` FP32) to `x[..., :rope_dim]`.

    Uses single-kernel Ascend C `dsv41_rope_inplace` up to `rows < 1024` (avoids
    `npu_rotary_mul` Slice+RoPE+ViewCopy overhead) and `npu_rotary_mul` for larger prefills.
    """
    if (
        get_ascend_op_dispatch().rope_large == "aclnn"
        and x.shape[0] >= 1024
        and rope_dim == 64
        and x.device.type == "npu"
        and x.dim() == 3
        and (
            (cos_step is not None and sin_step is not None)
            or (cos_interleave is not None and sin_interleave is not None)
        )
    ):
        import torch_npu

        if cos_step is not None and sin_step is not None:
            c = cos_step
            s = sin_step
        else:
            assert cos_interleave is not None and sin_interleave is not None
            pos_i64 = positions_i32.to(torch.int64)
            rows = int(x.shape[0])
            c = cos_interleave.index_select(0, pos_i64).view(1, rows, 1, 64)
            s = sin_interleave.index_select(0, pos_i64).view(1, rows, 1, 64)
        if inverse:
            s = -s
        rot = torch_npu.npu_rotary_mul(
            x[..., -64:].unsqueeze(0), c, s, rotary_mode="interleave"
        ).squeeze(0)
        x[..., -64:].copy_(rot)
        return x
    if (
        use_ascendc
        and rope_dim == 64
        and x.device.type == "npu"
        and x.is_contiguous()
        and x.dim() == 3
        and x.shape[2] >= 64
        and x.shape[2] % 16 == 0
    ):
        ext = get_ascend_ops_extension()
        if ext is not None:
            return ext.rope_inplace(x, cos_sin, positions_i32, inverse=inverse)
    if (
        rope_dim == 64
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.shape[2] >= 64
        and x.stride(2) == 1
        and cos_sin.is_contiguous()
        and positions_i32.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_rope_inplace_64,
        )

        if is_triton_mhc_available():
            return triton_rope_inplace_64(x, cos_sin, positions_i32, inverse=inverse)
    pos_i64 = positions_i32.to(torch.int64)
    cs = cos_sin.index_select(0, pos_i64)  # [rows, rope_dim] FP32
    cos = cs[:, 0::2].unsqueeze(1)  # [rows, 1, rope_dim // 2]
    sin = cs[:, 1::2].unsqueeze(1)
    if inverse:
        sin = -sin

    x_rot = x[..., -rope_dim:].float()
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    y_even = x_even * cos - x_odd * sin
    y_odd = x_even * sin + x_odd * cos
    x_out = torch.stack((y_even, y_odd), dim=-1).flatten(-2).to(x.dtype)
    x[..., -rope_dim:].copy_(x_out)
    return x


# ---------------------------------------------------------------------------
# Hyper-Connections (mHC, hc_mult=4, 20-iter Sinkhorn-Knopp)
# ---------------------------------------------------------------------------


def mhc_mixes_sinkhorn(
    x: torch.Tensor,
    hc_fn_f32: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    norm_eps: float = 1.0e-20,
    hc_eps: float = 1.0e-6,
    sinkhorn_iters: int = 20,
    rstd_in: torch.Tensor | None = None,
    proj_out: torch.Tensor | None = None,
    hc_fn_kn_nd: torch.Tensor | None = None,
    aiv_max_rows: int = 12,
    allow_split: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 4-stream mHC `(pre, post, comb)` mixes in FP32 on AI Core."""
    rows = x.shape[0]
    if x.device.type == "npu" and hc_fn_f32.dtype == x.dtype and x.dtype == torch.bfloat16:
        flat_bf16 = x.reshape(rows, -1)
        dim = int(flat_bf16.shape[1])
        # Measured inside NPUGraph on 910C:
        # - rows <= aiv_max_rows (12 on 40-AIV 910C): pure-AIV lock-free 2-stage Split-N
        #   mhc_gemv_sinkhorn (<=20 AIVs for M<=10, 24 AIVs at M=12; zero Cube contention
        #   and zero cross-block spin-wait, safe to overlap with MIX-24 Cube GEMMs).
        # - rows > aiv_max_rows: contiguous [K, 32] ND Cube mm + mhc_sinkhorn_bf16_rstd.
        if (
            rows > aiv_max_rows
            and rstd_in is not None
            and hc_fn_kn_nd is not None
            and int(hc_fn_kn_nd.shape[0]) == dim
            and int(hc_fn_kn_nd.shape[1]) == 32
        ):
            ext = get_ascend_ops_extension()
            if ext is not None:
                if (
                    proj_out is not None
                    and proj_out.dtype == flat_bf16.dtype
                    and proj_out.shape == (rows, 32)
                ):
                    torch.mm(flat_bf16, hc_fn_kn_nd, out=proj_out)
                    proj_bf16 = proj_out
                else:
                    proj_bf16 = torch.mm(flat_bf16, hc_fn_kn_nd)
                return ext.mhc_sinkhorn_bf16_rstd(
                    proj_bf16,
                    rstd_in,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        if (
            rstd_in is not None
            and hc_fn_f32.shape[0] == 24
            and hc_fn_f32.shape[1] == dim
            and dim % 1024 == 0
        ):
            ext = get_ascend_ops_extension()
            if ext is not None and ext.has_mhc_gemv_sinkhorn():
                return ext.mhc_gemv_sinkhorn(
                    flat_bf16,
                    hc_fn_f32,
                    rstd_in,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    ws=_get_mhc_gemv_ws(x.device) if allow_split else None,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
            if ext is not None and hasattr(ext._lib, "xengine_launch_mhc_gemv_bf16_f32"):
                proj_f32 = (
                    proj_out
                    if (
                        proj_out is not None
                        and proj_out.dtype == torch.float32
                        and proj_out.shape == (rows, 24)
                    )
                    else torch.empty((rows, 24), dtype=torch.float32, device=x.device)
                )
                if rows <= 32:
                    ext.mhc_gemv_bf16_f32(flat_bf16, hc_fn_f32, rstd_in, proj_f32)
                else:
                    proj_f32.copy_(torch.matmul(flat_bf16, hc_fn_f32.t()).float() * rstd_in[:, :1])
                return ext.mhc_sinkhorn(
                    proj_f32,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        w_kn = hc_fn_f32 if hc_fn_f32.shape[0] == dim else hc_fn_f32.t()
        if rstd_in is not None and int(w_kn.shape[1]) == 32:
            ext = get_ascend_ops_extension()
            if ext is not None:
                # 2-kernel fused path: BF16 Cube GEMM ([rows, 4*H] @ [4*H, 32]) +
                # Ascend C fused (BF16->FP32 * rstd + 20-iter Sinkhorn). Eliminates
                # 80x vector_norm + rsqrt + .float() * rstd (560 kernel launches/step).
                if proj_out is not None:
                    torch.matmul(flat_bf16, w_kn, out=proj_out)
                    proj_bf16 = proj_out
                else:
                    proj_bf16 = torch.matmul(flat_bf16, w_kn)
                return ext.mhc_sinkhorn_bf16_rstd(
                    proj_bf16,
                    rstd_in,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        # Fused Triton-Ascend path when custom AscendC extension is absent (e.g. Ascend 950PR):
        # reuse pre-computed rstd_in + single Cube GEMM + 1-kernel 20-iter Sinkhorn (~40x faster).
        if rstd_in is not None:
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_mhc_sinkhorn_4x4,
            )

            if is_triton_mhc_available():
                if (
                    hc_fn_kn_nd is not None
                    and int(hc_fn_kn_nd.shape[0]) == dim
                    and int(hc_fn_kn_nd.shape[1]) >= 24
                ):
                    if (
                        proj_out is not None
                        and proj_out.dtype == flat_bf16.dtype
                        and proj_out.shape == (rows, int(hc_fn_kn_nd.shape[1]))
                    ):
                        torch.mm(flat_bf16, hc_fn_kn_nd, out=proj_out)
                        proj_triton = proj_out
                    else:
                        proj_triton = torch.mm(flat_bf16, hc_fn_kn_nd)
                else:
                    w_tr = hc_fn_f32 if hc_fn_f32.shape[0] == dim else hc_fn_f32.t()
                    proj_triton = torch.matmul(flat_bf16, w_tr[:, :24])
                return triton_mhc_sinkhorn_4x4(
                    proj_triton,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    rstd_in=rstd_in,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        # Fallback path when rstd_in is not pre-computed
        l2 = torch.linalg.vector_norm(flat_bf16, dim=-1, keepdim=True, dtype=torch.float32)
        rstd = torch.rsqrt((l2 * l2) * (1.0 / float(dim)) + norm_eps)
        proj = torch.matmul(flat_bf16, w_kn[:, :24]).float() * rstd
    else:
        flat = x.reshape(rows, -1).float()
        rrms = torch.rsqrt((flat * flat).mean(dim=-1, keepdim=True) + norm_eps)
        w_24 = hc_fn_f32[:, :24] if hc_fn_f32.shape[0] == flat.shape[1] else hc_fn_f32[:24].t()
        proj = torch.matmul(flat, w_24) * rrms
    if x.device.type == "npu":
        ext = get_ascend_ops_extension()
        if ext is not None:
            return ext.mhc_sinkhorn(
                proj,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                sinkhorn_iters=sinkhorn_iters,
                hc_eps=hc_eps,
            )
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_sinkhorn_4x4,
        )

        if is_triton_mhc_available():
            return triton_mhc_sinkhorn_4x4(
                proj,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                rstd_in=None,
                sinkhorn_iters=sinkhorn_iters,
                hc_eps=hc_eps,
            )
    # Split [rows, 24] -> pre [4], post [4], comb [16]
    pre_raw = proj[:, :4] * hc_scale[0] + hc_base[:4]
    post_raw = proj[:, 4:8] * hc_scale[1] + hc_base[4:8]
    comb_raw = (proj[:, 8:24] * hc_scale[2] + hc_base[8:24]).reshape(rows, 4, 4)

    pre_val = torch.sigmoid(pre_raw)
    post_val = 2.0 * torch.sigmoid(post_raw)

    # Exact Sinkhorn-Knopp in FP32
    m = torch.exp(comb_raw - comb_raw.amax(dim=(-2, -1), keepdim=True))
    for _ in range(sinkhorn_iters):
        m = m / (m.sum(dim=-1, keepdim=True) + hc_eps)
        m = m / (m.sum(dim=-2, keepdim=True) + hc_eps)

    pre_out.copy_(pre_val)
    post_out.copy_(post_val)
    comb_out.copy_(m)
    return pre_out, post_out, comb_out


def mhc_pre_rmsnorm(
    h_stream: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    norm_eps: float = 1.0e-20,
    use_ascendc: bool = True,
    rstd_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted sum across 4 mHC streams followed by RMSNorm (+ optional 4-stream L2 rstd)."""
    if (
        use_ascendc
        and h_stream.device.type == "npu"
        and h_stream.shape[1] == 4
        and h_stream.shape[2] <= 5120
        and h_stream.shape[2] % 64 == 0
    ):
        ext = get_ascend_ops_extension()
        if ext is not None:
            ext.mhc_pre_rmsnorm(
                h_stream, pre_mix, norm_weight, normed_out, norm_eps, rstd_out=rstd_out
            )
            return normed_out
    if (
        h_stream.device.type == "npu"
        and h_stream.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and normed_out.dtype == torch.bfloat16
        and h_stream.shape[1] == 4
        and h_stream.shape[2] % 1024 == 0
        and h_stream.is_contiguous()
        and pre_mix.is_contiguous()
        and norm_weight.is_contiguous()
        and normed_out.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_pre_rmsnorm_4stream,
        )

        if is_triton_mhc_available():
            return triton_mhc_pre_rmsnorm_4stream(
                h_stream,
                pre_mix,
                norm_weight,
                normed_out,
                norm_eps=norm_eps,
                rstd_out=rstd_out,
            )
    mixed = (h_stream.float() * pre_mix.unsqueeze(-1)).sum(dim=1).to(h_stream.dtype)
    if rstd_out is not None:
        flat = h_stream.reshape(h_stream.shape[0], -1).float()
        rstd_out[:, 0] = torch.rsqrt((flat * flat).mean(dim=-1) + norm_eps)
    return rmsnorm_bf16(mixed, norm_weight, eps=norm_eps, out=normed_out)


def mhc_post(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    out: torch.Tensor,
    use_ascendc: bool = True,
) -> torch.Tensor:
    """Fused 4-stream mHC residual update: `h_out = comb.T @ h_in + post * sub_out`."""
    if use_ascendc and sub_out.device.type == "npu":
        ext = get_ascend_ops_extension()
        if ext is not None:
            ext.mhc_post_add(sub_out, h_in, post_mix, comb_mix, out)
            return out
    if (
        sub_out.device.type == "npu"
        and sub_out.dtype == torch.bfloat16
        and h_in.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and h_in.shape[1] == 4
        and sub_out.shape[1] % 1024 == 0
        and sub_out.is_contiguous()
        and h_in.is_contiguous()
        and out.is_contiguous()
        and post_mix.is_contiguous()
        and comb_mix.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_post_4stream,
        )

        if is_triton_mhc_available():
            return triton_mhc_post_4stream(sub_out, h_in, post_mix, comb_mix, out)
    comb_part = torch.bmm(comb_mix.transpose(1, 2), h_in.float())
    post_part = post_mix.unsqueeze(-1) * sub_out.float().unsqueeze(1)
    out.copy_((comb_part + post_part).to(h_in.dtype))
    return out


def mhc_post_pre_rmsnorm(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    h_out: torch.Tensor,
    normed_out: torch.Tensor | None = None,
    norm_eps: float = 1.0e-20,
    use_ascendc: bool = True,
    rstd_out: torch.Tensor | None = None,
    qx_out: torch.Tensor | None = None,
    sx_out: torch.Tensor | None = None,
    sub2_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused mHC post-residual (+ optional sub2 add) + pre-mix + RMSNorm (+ rstd & INT8 quant)."""
    if (
        use_ascendc
        and sub_out.device.type == "npu"
        and sub_out.shape[0] >= 1
        and h_in.shape[1] == 4
        and h_in.shape[2] <= 5120
        and h_in.shape[2] % 64 == 0
    ):
        ext = get_ascend_ops_extension()
        if ext is not None:
            use_q = qx_out is not None and sx_out is not None and ext.has_mhc_post_pre_rmsnorm_v2()
            if normed_out is not None or use_q:
                ext.mhc_post_pre_rmsnorm(
                    sub_out,
                    h_in,
                    post_mix,
                    comb_mix,
                    pre_mix,
                    norm_weight,
                    h_out,
                    normed_out,
                    norm_eps,
                    rstd_out=rstd_out,
                    ws=_get_mhc_post_ws(sub_out.device),
                    qx_out=qx_out if use_q else None,
                    sx_out=sx_out if use_q else None,
                    sub2_out=sub2_out,
                )
                if (
                    qx_out is not None
                    and sx_out is not None
                    and not use_q
                    and normed_out is not None
                ):
                    dense_dynamic_quant_i8(normed_out, qx_out=qx_out, scale_out=sx_out)
                return h_out, normed_out
    eff_norm_out = (
        normed_out
        if normed_out is not None
        else torch.empty(
            (sub_out.shape[0], h_in.shape[2]), dtype=sub_out.dtype, device=sub_out.device
        )
    )
    if (
        (
            sub2_out is None
            or (
                sub2_out.dtype == torch.bfloat16
                and sub2_out.shape == sub_out.shape
                and sub2_out.is_contiguous()
            )
        )
        and qx_out is None
        and sx_out is None
        and sub_out.device.type == "npu"
        and sub_out.dtype == torch.bfloat16
        and h_in.dtype == torch.bfloat16
        and h_out.dtype == torch.bfloat16
        and eff_norm_out.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and h_in.shape[1] == 4
        and sub_out.shape[0] >= 1
        and h_in.shape[2] >= 1024
        and (h_in.shape[2] % 1024) == 0
        and sub_out.is_contiguous()
        and h_in.is_contiguous()
        and h_out.is_contiguous()
        and eff_norm_out.is_contiguous()
        and post_mix.is_contiguous()
        and comb_mix.is_contiguous()
        and pre_mix.is_contiguous()
        and norm_weight.is_contiguous()
        and (rstd_out is None or rstd_out.dtype == torch.float32)
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_post_pre_rmsnorm_4stream,
        )

        if is_triton_mhc_available():
            triton_mhc_post_pre_rmsnorm_4stream(
                sub_out,
                h_in,
                post_mix,
                comb_mix,
                pre_mix,
                norm_weight,
                h_out,
                eff_norm_out,
                norm_eps=norm_eps,
                rstd_out=rstd_out,
                sub2_out=sub2_out,
            )
            return h_out, normed_out
    eff_sub = (
        sub_out
        if sub2_out is None
        else (
            (sub_out.float() + sub2_out.float()).to(sub_out.dtype)
            if use_ascendc
            else (sub_out.float() + sub2_out.float())
        )
    )
    mhc_post(eff_sub, h_in, post_mix, comb_mix, out=h_out, use_ascendc=use_ascendc)
    mhc_pre_rmsnorm(
        h_out,
        pre_mix,
        norm_weight,
        normed_out=eff_norm_out,
        norm_eps=norm_eps,
        use_ascendc=use_ascendc,
        rstd_out=rstd_out,
    )
    if qx_out is not None and sx_out is not None:
        xf = eff_norm_out.float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8)
        sc = amax / 127.0
        qx_out.copy_(torch.round(xf / sc).clamp(-127.0, 127.0).to(torch.int8))
        sx_out.copy_(sc.squeeze(-1))
    return h_out, normed_out


# ---------------------------------------------------------------------------
# Paged Sparse MLA Attention (`D=512`, shared `K=V` latent, `attn_sink`)
# ---------------------------------------------------------------------------


def quant_scatter_fp8_kv_rows(
    kv_bf16: torch.Tensor,
    slots_i64: torch.Tensor,
    kv_arena_fp8: torch.Tensor,
    kv_arena_scale: torch.Tensor,
) -> None:
    """Quantize `[rows, dim]` BF16/FP32 KV rows to per-slot `float8_e4m3fn` + `float32` scale."""
    rows = int(kv_bf16.shape[0])
    if rows <= 0:
        return
    dim = int(kv_bf16.shape[-1])
    kv_f32 = kv_bf16.reshape(rows, dim).float()
    sc = (kv_f32.abs().amax(dim=-1) / 448.0).clamp_min(1.0e-12)
    q_fp8 = (kv_f32 / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(kv_arena_fp8.dtype)
    idx = slots_i64.to(torch.int64) if slots_i64.dtype != torch.int64 else slots_i64
    kv_arena_fp8.view(torch.uint8).view(-1, dim).index_copy_(0, idx, q_fp8.view(torch.uint8))
    kv_arena_scale.view(-1).index_copy_(0, idx, sc)


def _gather_kv_rows_bf16(
    kv_arena: torch.Tensor,
    flat_idx: torch.Tensor,
    *,
    kv_gather_buf: torch.Tensor | None = None,
    kv_arena_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Gather `[total_k, dim]` rows from BF16 or per-slot-scaled `float8_e4m3fn` `kv_arena`."""
    dim = int(kv_arena.shape[-1])
    total_k = int(flat_idx.numel())
    is_fp8 = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if is_fp8:
        if kv_arena_scale is None:
            raise ValueError("FP8 kv_arena requires kv_arena_scale")
        if kv_arena.device.type == "npu" and dim in (128, 256, 512) and out_dtype == torch.bfloat16:
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_gather_dequant_fp8_kv,
            )

            if is_triton_mhc_available():
                if (
                    kv_gather_buf is not None
                    and kv_gather_buf.dtype == torch.bfloat16
                    and int(kv_gather_buf.shape[0]) >= total_k
                ):
                    kv_flat = kv_gather_buf[:total_k]
                else:
                    kv_flat = torch.empty(
                        (total_k, dim), dtype=torch.bfloat16, device=kv_arena.device
                    )
                return triton_gather_dequant_fp8_kv(kv_arena, kv_arena_scale, flat_idx, kv_flat)
        idx_i64 = flat_idx.to(torch.int64) if flat_idx.dtype != torch.int64 else flat_idx
        raw_u8 = kv_arena.view(torch.uint8).view(-1, dim).index_select(0, idx_i64)
        raw_fp8 = raw_u8.view(kv_arena.dtype).float()
        sc = kv_arena_scale.view(-1).index_select(0, idx_i64).unsqueeze(-1)
        deq = (raw_fp8 * sc).to(out_dtype)
        if (
            kv_gather_buf is not None
            and kv_gather_buf.dtype == out_dtype
            and int(kv_gather_buf.shape[0]) >= total_k
        ):
            kv_flat = kv_gather_buf[:total_k]
            kv_flat.copy_(deq)
            return kv_flat
        return deq

    kv_2d = kv_arena.view(-1, dim)
    idx_i64 = flat_idx.to(torch.int64) if flat_idx.dtype != torch.int64 else flat_idx
    if (
        kv_gather_buf is not None
        and kv_gather_buf.dtype == kv_2d.dtype
        and int(kv_gather_buf.shape[0]) >= total_k
    ):
        kv_flat = kv_gather_buf[:total_k]
        torch.index_select(kv_2d, 0, idx_i64, out=kv_flat)
        return kv_flat
    return kv_2d.index_select(0, idx_i64)


_FP8_SFA_BLOCK_BUCKETS: tuple[int, ...] = (64, 256, 384, 768, 1280)


def _compact_fp8_kv_for_sfa(
    kv_arena: torch.Tensor,
    kv_arena_scale: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    kv_gather_buf: torch.Tensor | None = None,
    max_active_blocks_hint: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync static-bucketed 64-slot FP8 KV compaction into BF16 `TND` `[B*64, 1, D]`.

    Uses pure device-side `torch.topk(used_f16, k=u_bucket)` over fixed block buckets
    `(64, 256, 384, 768, 1280)` (`1280 * 64 == 81,920` rows) with zero host-device sync
    and zero variable-shape fallback: if `u_upper` exceeds the static bucket / gather-buffer
    ceiling, raises `ValueError` (callers route oversized batches through 128-row static
    gather BMM+Triton instead of triggering variable-shape CANN SFA compiles or dynamic allocs).
    """
    total_slots = int(kv_arena.shape[0])
    dim = int(kv_arena.shape[-1])
    rows, max_topk = int(topk_idxs.shape[0]), int(topk_idxs.shape[1])
    n_blks = max(1, (total_slots + 63) // 64)
    u_upper = n_blks if max_active_blocks_hint is None else max(1, int(max_active_blocks_hint))
    u_upper = min(u_upper, n_blks, max(1, rows * max_topk))
    max_bucket = _FP8_SFA_BLOCK_BUCKETS[-1]
    if kv_gather_buf is not None:
        max_bucket = min(max_bucket, int(kv_gather_buf.shape[0]) // 64)
    if u_upper > max_bucket:
        raise ValueError(
            f"FP8 SFA active-block upper bound {u_upper} exceeds static bucket ceiling {max_bucket}"
        )
    blk_flat = (topk_idxs >> 6).reshape(-1).to(torch.int64).clamp(min=0, max=n_blks - 1)
    used_dtype = torch.float16 if topk_idxs.device.type == "npu" else torch.float32
    used = torch.zeros((n_blks,), dtype=used_dtype, device=topk_idxs.device)
    used.index_fill_(0, blk_flat, 1.0)
    u_bucket = next(b for b in _FP8_SFA_BLOCK_BUCKETS if b >= u_upper)
    u_bucket = min(u_bucket, n_blks, max_bucket)
    _, sel_blks_i64 = torch.topk(used, k=u_bucket, largest=True, sorted=False)
    sel_blks_i64 = sel_blks_i64.to(torch.int64)
    remap = torch.zeros((n_blks,), dtype=torch.int32, device=topk_idxs.device)
    remap.index_copy_(
        0,
        sel_blks_i64,
        torch.arange(u_bucket, dtype=torch.int32, device=topk_idxs.device),
    )
    remapped_blk = remap.index_select(0, blk_flat).view(rows, max_topk)
    remapped_topk = ((remapped_blk << 6) | (topk_idxs & 63)).contiguous()
    offs_64 = torch.arange(64, dtype=torch.int64, device=topk_idxs.device)
    slot_ids = (
        (sel_blks_i64[:, None] * 64 + offs_64[None, :]).reshape(-1).clamp(max=total_slots - 1)
    )
    kv_flat = _gather_kv_rows_bf16(
        kv_arena,
        slot_ids,
        kv_gather_buf=kv_gather_buf,
        kv_arena_scale=kv_arena_scale,
        out_dtype=torch.bfloat16,
    )
    return kv_flat.view(u_bucket * 64, 1, dim), remapped_topk


def _sparse_mla_eager_npu(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor | None,
    *,
    out: torch.Tensor,
    sm_scale: float,
    kv_gather_buf: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    heads_per_group: int = 8,
    all_topk_valid: bool = False,
    kv_arena_scale: torch.Tensor | None = None,
    max_active_blocks_hint: int | None = None,
    kv_3d_pre: torch.Tensor | None = None,
    valid_i8_pre: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Exact AI-Core-safe pure-torch_npu reference for paged sparse MLA (`D=512`)."""
    rows, hq, dim = q.shape
    if kv_3d_pre is not None and valid_i8_pre is not None:
        max_topk = int(kv_3d_pre.shape[1])
        if (
            q.device.type == "npu"
            and get_ascend_ops_extension() is None
            and _detect_soc_version().startswith("Ascend950")
            and 1 <= rows <= 128
            and 0 < max_topk <= 768
            and dim == 512
            and q.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and kv_3d_pre.dtype == torch.bfloat16
            and out.is_contiguous()
        ):
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_attn_sink_softmax_bf16,
                triton_inv_rope_64_inplace,
            )

            if is_triton_mhc_available():
                scores_bf16 = torch.bmm(q, kv_3d_pre.transpose(1, 2))
                triton_attn_sink_softmax_bf16(
                    scores_bf16,
                    valid_i8_pre,
                    attn_sink,
                    sm_scale=sm_scale,
                )
                torch.bmm(scores_bf16, kv_3d_pre, out=out)
                if cos_sin is not None and positions_i32 is not None:
                    triton_inv_rope_64_inplace(out, cos_sin, positions_i32)
                    return out, True
                return out, False
        scores_f = torch.bmm(q.float(), kv_3d_pre.float().transpose(1, 2)) * sm_scale
        valid_b = valid_i8_pre.view(rows, 1, max_topk) != 0
        scores_f = scores_f.masked_fill(~valid_b, -1.0e30)
        sink_f = attn_sink.float().view(1, hq, 1)
        m_f = torch.maximum(scores_f.amax(dim=-1, keepdim=True), sink_f)
        p_f = torch.where(valid_b, torch.exp(scores_f - m_f), torch.zeros_like(scores_f))
        d_f = p_f.sum(dim=-1, keepdim=True) + torch.exp(sink_f - m_f)
        probs_f = p_f / d_f.clamp(min=1.0e-30)
        if q.device.type == "npu":
            attn_out = torch.bmm(probs_f.to(q.dtype), kv_3d_pre.to(q.dtype))
        else:
            attn_out = torch.bmm(probs_f, kv_3d_pre.float()).to(q.dtype)
        out.copy_(attn_out)
        return out, False
    assert topk_idxs is not None
    max_topk = topk_idxs.shape[1]
    kv_2d = kv_arena.view(-1, dim)
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn

    n_arena_blks = max(1, (int(kv_2d.shape[0]) + 63) // 64)
    fp8_eff_blks_ub = (
        min(
            n_arena_blks if max_active_blocks_hint is None else max(1, int(max_active_blocks_hint)),
            n_arena_blks,
            max(1, rows * max_topk),
        )
        if is_fp8_kv
        else 0
    )
    sfa_static_blk_cap = _FP8_SFA_BLOCK_BUCKETS[-1]
    if kv_gather_buf is not None:
        sfa_static_blk_cap = min(sfa_static_blk_cap, int(kv_gather_buf.shape[0]) // 64)

    # Gather-free native CANN 9.2+ `npu_sparse_flash_attention` fast path on Ascend 950PR
    # for full eager prefill chunks (`rows >= 1024` and multiple of 512, avoiding per-shape
    # ACLNN tiling compiles on odd tail chunks) when all `topk_idxs` are known valid (`>= 0`).
    # On FP8 KV, skip SFA cleanly whenever `fp8_eff_blks_ub > sfa_static_blk_cap` so execution
    # routes through 128-row static-buffer BMM+Triton with zero variable-shape tiling compiles.
    if (
        all_topk_valid
        and q.device.type == "npu"
        and rows >= 1024
        and (rows % 512) == 0
        and dim == 512
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and (
            kv_arena.dtype == torch.bfloat16
            or (is_fp8_kv and kv_arena_scale is not None and fp8_eff_blks_ub <= sfa_static_blk_cap)
        )
        and _detect_soc_version().startswith("Ascend950")
    ):
        import torch_npu

        if hasattr(torch_npu, "npu_sparse_flash_attention"):
            if is_fp8_kv and kv_arena_scale is not None:
                kv_tnd, sfa_topk = _compact_fp8_kv_for_sfa(
                    kv_arena,
                    kv_arena_scale,
                    topk_idxs,
                    kv_gather_buf=kv_gather_buf,
                    max_active_blocks_hint=max_active_blocks_hint,
                )
            else:
                kv_tnd = kv_2d.unsqueeze(1)
                sfa_topk = topk_idxs.contiguous()
            act_q = torch.tensor([rows], dtype=torch.int32, device=q.device)
            act_kv = torch.tensor([int(kv_tnd.shape[0])], dtype=torch.int32, device=q.device)
            sfa_out, s_max, s_sum = torch_npu.npu_sparse_flash_attention(
                query=q.contiguous(),
                key=kv_tnd,
                value=kv_tnd,
                sparse_indices=sfa_topk.unsqueeze(1),
                scale_value=sm_scale,
                sparse_block_size=1,
                actual_seq_lengths_query=act_q,
                actual_seq_lengths_kv=act_kv,
                layout_query="TND",
                layout_kv="TND",
                sparse_mode=0,
                attention_mode=2,
                return_softmax_lse=True,
            )
            lse_2d = (s_max + torch.log(s_sum.clamp(min=1.0e-30))).squeeze(0).contiguous()
            if out.is_contiguous() and attn_sink.is_contiguous():
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_mla_sink_inv_rope_64,
                )

                if is_triton_mhc_available():
                    has_any_u8 = torch.ones((rows,), dtype=torch.int8, device=q.device)
                    triton_mla_sink_inv_rope_64(
                        sfa_out,
                        lse_2d,
                        attn_sink,
                        has_any_u8,
                        out,
                        width=1,
                        cos_sin=cos_sin,
                        positions_i32=positions_i32,
                    )
                    return out, (cos_sin is not None and positions_i32 is not None)
            sink_scale = torch.sigmoid(lse_2d.float() - attn_sink.float().unsqueeze(0))
            out.copy_((sfa_out.float() * sink_scale.unsqueeze(-1)).to(q.dtype))
            return out, False

    # Cap peak temporary KV gather memory during eager prefill tail chunks to <= 81,920 rows
    # (`128 * 640`), fitting inside static `_mla_gather_kv_buf` and hitting the BMM+Triton path.
    # When `kv_arena` is FP8, pre-compact unique 64-slot active blocks into BF16 once per chunk
    # (e.g. 4,096 unique rows on Chunk 0 instead of 16 x 81,920 = 1,310,720 redundant FP8 dequants).
    if q.device.type == "npu" and rows > 128 and rows * max_topk > 81920:
        sub_kv_arena = kv_arena
        sub_kv_scale = kv_arena_scale
        sub_topk = topk_idxs
        if (
            is_fp8_kv
            and kv_arena_scale is not None
            and dim == 512
            and q.dtype == torch.bfloat16
            and fp8_eff_blks_ub <= _FP8_SFA_BLOCK_BUCKETS[-1]
        ):
            valid_mask = topk_idxs >= 0
            safe_for_compact = torch.where(valid_mask, topk_idxs, torch.zeros_like(topk_idxs))
            kv_comp_tnd, remapped_valid = _compact_fp8_kv_for_sfa(
                kv_arena,
                kv_arena_scale,
                safe_for_compact,
                kv_gather_buf=None,
                max_active_blocks_hint=max_active_blocks_hint,
            )
            sub_kv_arena = kv_comp_tnd.squeeze(1)
            sub_kv_scale = None
            sub_topk = torch.where(valid_mask, remapped_valid, topk_idxs)
        all_inv_done = True
        for r0 in range(0, rows, 128):
            r1 = min(rows, r0 + 128)
            _, done_c = _sparse_mla_eager_npu(
                q[r0:r1],
                sub_kv_arena,
                attn_sink,
                sub_topk[r0:r1],
                out=out[r0:r1],
                sm_scale=sm_scale,
                kv_gather_buf=kv_gather_buf,
                cos_sin=cos_sin,
                positions_i32=positions_i32[r0:r1] if positions_i32 is not None else None,
                out_i8=out_i8[:, r0:r1, :] if out_i8 is not None else None,
                out_sc=out_sc[:, r0:r1] if out_sc is not None else None,
                heads_per_group=heads_per_group,
                kv_arena_scale=sub_kv_scale,
            )
            all_inv_done = all_inv_done and done_c
        return out, all_inv_done

    valid = topk_idxs >= 0
    safe_idx = torch.where(valid, topk_idxs, torch.zeros_like(topk_idxs)).to(torch.int64)
    if q.device.type == "npu":
        import torch_npu

        ext = get_ascend_ops_extension()
        if (
            ext is None
            and _detect_soc_version().startswith("Ascend950")
            and 1 <= rows <= 128
            and 0 < max_topk <= 768
            and dim == 512
            and q.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and (kv_arena.dtype == torch.bfloat16 or (is_fp8_kv and kv_arena_scale is not None))
            and out.is_contiguous()
        ):
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_attn_sink_softmax_bf16,
                triton_inv_rope_64_inplace,
            )

            if is_triton_mhc_available():
                flat_idx = safe_idx.reshape(-1)
                kv_flat = _gather_kv_rows_bf16(
                    kv_arena,
                    flat_idx,
                    kv_gather_buf=kv_gather_buf,
                    kv_arena_scale=kv_arena_scale,
                    out_dtype=torch.bfloat16,
                )
                kv_3d = kv_flat.view(rows, max_topk, dim)
                scores_bf16 = torch.bmm(q, kv_3d.transpose(1, 2))
                triton_attn_sink_softmax_bf16(
                    scores_bf16,
                    valid.unsqueeze(1),
                    attn_sink,
                    sm_scale=sm_scale,
                )
                torch.bmm(scores_bf16, kv_3d, out=out)
                if cos_sin is not None and positions_i32 is not None:
                    triton_inv_rope_64_inplace(out, cos_sin, positions_i32)
                    return out, True
                return out, False

        if hasattr(torch_npu, "npu_fused_infer_attention_score"):
            flat_idx = safe_idx.reshape(-1)
            kv_flat = _gather_kv_rows_bf16(
                kv_arena,
                flat_idx,
                kv_gather_buf=kv_gather_buf,
                kv_arena_scale=kv_arena_scale,
                out_dtype=q.dtype,
            )
            kv = kv_flat.view(rows, max_topk, 1, dim)
            has_any = valid.any(dim=-1, keepdim=True)
            mask_bool = ~valid
            mask_bool[:, 0] = mask_bool[:, 0] & has_any.squeeze(-1)
            attn_mask = mask_bool.view(rows, 1, 1, max_topk)
            ao, lse = torch_npu.npu_fused_infer_attention_score(
                q.unsqueeze(1),
                kv,
                kv,
                atten_mask=attn_mask,
                num_heads=hq,
                num_key_value_heads=1,
                input_layout="BSND",
                scale=sm_scale,
                softmax_lse_flag=True,
            )
            if cos_sin is not None and positions_i32 is not None and dim == 512 and hq <= 16:
                if ext is not None:
                    if (
                        out_i8 is not None
                        and out_sc is not None
                        and 0 < heads_per_group <= 8
                        and (hq % heads_per_group) == 0
                        and ext.has_mla_sink_inv_rope_quant()
                    ):
                        ext.mla_sink_inv_rope_quant(
                            ao,
                            lse,
                            attn_sink,
                            has_any.squeeze(-1),
                            cos_sin,
                            positions_i32,
                            out_i8,
                            out_sc,
                            num_rows=rows,
                            num_heads=hq,
                            width=1,
                            heads_per_group=heads_per_group,
                        )
                        return out, True
                    ext.mla_sink_inv_rope(
                        ao,
                        lse,
                        attn_sink,
                        has_any.squeeze(-1),
                        cos_sin,
                        positions_i32,
                        out,
                        width=1,
                    )
                    return out, True
            if (
                ao.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and dim == 512
                and ao.is_contiguous()
                and lse.is_contiguous()
                and out.is_contiguous()
                and attn_sink.is_contiguous()
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_mla_sink_inv_rope_64,
                )

                if is_triton_mhc_available():
                    has_any_u8 = has_any.squeeze(-1).contiguous().to(torch.int8)
                    triton_mla_sink_inv_rope_64(
                        ao,
                        lse,
                        attn_sink,
                        has_any_u8,
                        out,
                        width=1,
                        cos_sin=cos_sin,
                        positions_i32=positions_i32,
                    )
                    return out, (cos_sin is not None and positions_i32 is not None)
            lse_2d = lse.squeeze(-1).squeeze(-1).float()
            sink_scale = torch.sigmoid(lse_2d - attn_sink.float().unsqueeze(0))
            sink_scale = torch.where(has_any, sink_scale, torch.zeros_like(sink_scale))
            out.copy_((ao.squeeze(1).float() * sink_scale.unsqueeze(-1)).to(q.dtype))
            return out, False

    # Gather [rows, max_topk, dim] BF16 and run QK^T & PV on 376 TFLOPS BF16 Cube
    # while keeping softmax + attn_sink log-sum-exp in strict FP32.
    kv = _gather_kv_rows_bf16(
        kv_arena,
        safe_idx.reshape(-1),
        kv_gather_buf=kv_gather_buf,
        kv_arena_scale=kv_arena_scale,
        out_dtype=q.dtype,
    ).view(rows, max_topk, dim)

    if q.device.type == "npu":
        scores = torch.bmm(q, kv.transpose(1, 2)).float() * sm_scale
    else:
        scores = torch.bmm(q.float(), kv.float().transpose(1, 2)) * sm_scale
    scores = scores.masked_fill(~valid.unsqueeze(1), -1.0e30)

    # Exact attn_sink log-sum-exp normalization in FP32
    sink = attn_sink.float().view(1, hq, 1)
    m = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    probs = torch.exp(scores - m)
    probs = torch.where(valid.unsqueeze(1), probs, torch.zeros_like(probs))
    denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink - m)
    probs = probs / denom.clamp(min=1.0e-30)

    if q.device.type == "npu":
        attn_out = torch.bmm(probs.to(q.dtype), kv)
    else:
        attn_out = torch.bmm(probs, kv.float()).to(q.dtype)
    out.copy_(attn_out)
    return out, False


def _should_use_bmm_sink_softmax(
    *,
    num_seqs: int,
    width: int,
    hq: int,
    k_seq: int,
    want_quant: bool = False,
    aiv_cores: int | None = None,
) -> bool:
    """Return True when BMM + AscendC `attn_sink_softmax_bf16` beats FIA on 910C."""
    if hq > 16 or not (0 < k_seq <= 640):
        return False
    bwh = num_seqs * width * hq
    if aiv_cores is not None and aiv_cores >= 48:
        # Measured on 24-AIC / 48-AIV Ascend910_9392: BMM + attn_sink_softmax_bf16 beats
        # FIA by 15-28 us/layer across verify b1..b32 (DP2/DP4) and 42-44 us/layer on w=256 prefill.
        if width < 32:
            return bwh * k_seq <= 550_000
        return num_seqs <= 8 and bwh <= 16384
    if width < 32:
        # Measured on 40-AIV Ascend910_9362: BMM + attn_sink_softmax_bf16 beats FIA
        # up through DP=4 verify:b16 (B=16, W=3, Hq=16, K=255 -> 195,840, -11 us/layer),
        # while B>16 (DP=2 verify:b32 & draft:b32) is 13.5-18 us/layer faster on FIA.
        return num_seqs <= 16 and bwh * k_seq <= 220_000
    # Prefill crossover measured on 910C (where SWA+MLA k_seq is 255..383):
    # - BF16 (`rope_inplace`, zero full-D quant overhead): BMM wins up to bwh <= 6144
    #   (covers TP=8 prefill:b1..b6, saving 1.0-2.9 ms/step vs FIA; b8 routes to FIA).
    # - W8A8 (`inv_rope_quant` vs `mla_sink_inv_rope_quant`): BMM+quant wins for bwh <= 4096
    #   (TP=4 prefill:b1/b2 & mixed:*:p1, saving 2-5.7 ms/step), while b3/b4 (6144/8192)
    #   route to FIA+quant (saving 7.9-15.1 ms/step).
    return bwh <= (4096 if want_quant else 6144)


def mix_seq_shared_mla_ws_bytes(num_seqs: int, k_seq: int, *, n_aic: int | None = None) -> int:
    """Minimum 512B-aligned workspace size in bytes for `dsv41_mix_seq_shared_mla`."""
    k_pad = ((int(k_seq) + 63) // 64) * 64
    if n_aic is None:
        vec_cores = get_npu_vector_core_num()
        n_aic = max(24, (vec_cores // 2) if vec_cores is not None else 24)
    kv_nz_bytes = ((int(num_seqs) * k_pad * 512 * 2 + 511) // 512) * 512
    scores_slot = ((64 * k_pad * 4 + 511) // 512) * 512
    probs_slot = ((64 * k_pad * 2 + 511) // 512) * 512
    return kv_nz_bytes + int(n_aic) * 2 * (scores_slot + probs_slot)


def mix_sparse_prefill_mla_ws_bytes(
    num_heads: int, k_topk: int, *, n_aic: int | None = None
) -> int:
    """Minimum 512B-aligned workspace size in bytes for `dsv41_mix_sparse_prefill_mla`."""
    k_pad = ((int(k_topk) + 63) // 64) * 64
    if n_aic is None:
        vec_cores = get_npu_vector_core_num()
        n_aic = max(24, (vec_cores // 2) if vec_cores is not None else 24)
    kv_slot = ((k_pad * 512 * 2 + 511) // 512) * 512
    mask_slot = (((k_pad * 2 + 16) * 4 + 511) // 512) * 512
    scores_slot = ((int(num_heads) * k_pad * 4 + 511) // 512) * 512
    probs_slot = ((int(num_heads) * k_pad * 2 + 511) // 512) * 512
    return int(n_aic) * (3 * (kv_slot + mask_slot) + 2 * (scores_slot + probs_slot))


def sparse_mla_seq_shared_npu(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    seq_slots_i32: torch.Tensor | None,
    valid_3d: torch.Tensor,
    *,
    out: torch.Tensor,
    sm_scale: float,
    kv_gather_buf: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
    attn_mask_pre: torch.Tensor | None = None,
    has_any_pre: torch.Tensor | None = None,
    kv_seq_pre: torch.Tensor | None = None,
    attn_mask_add_pre: torch.Tensor | None = None,
    cos_step: torch.Tensor | None = None,
    neg_sin_step: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    heads_per_group: int = 8,
    mix_ws_buf: torch.Tensor | None = None,
    swa_rel_i32: torch.Tensor | None = None,
    mla_slots_i32: torch.Tensor | None = None,
    layer_swa_base: int = 0,
    use_mix_mla: bool = False,
    fuse_q_rope: bool = False,
    kv_arena_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Sequence-shared paged sparse MLA for uniform speculative verify (`S_q = W > 1`).

    When `use_mix_mla=True` and `mix_ws_buf` is provided (`K_seq <= 640`, `Hq <= 16`,
    `D == 512`), dispatches the single-kernel `KERNEL_TYPE_MIX_AIC_1_2` fused
    `dsv41_mix_seq_shared_mla` (KV gather + ND->NZ + QK Cube + vectorized attn_sink
    softmax + PV Cube + fused InvRoPE). Otherwise falls back to staged BMM + AscendC
    softmax or `npu_fused_infer_attention_score`.
    """
    import torch_npu

    num_seqs = int(valid_3d.shape[0])
    width = int(valid_3d.shape[1])
    k_seq = int(valid_3d.shape[2])
    rows, hq, dim = q.shape

    ext = get_ascend_ops_extension()
    want_quant = (
        out_i8 is not None
        and out_sc is not None
        and cos_sin is not None
        and positions_i32 is not None
        and dim == 512
        and hq <= 16
        and 0 < heads_per_group <= 8
        and (hq % heads_per_group) == 0
        and ext is not None
        and ext.has_mla_sink_inv_rope_quant()
        and ext.has_inv_rope_quant()
    )
    if (
        use_mix_mla
        and mix_ws_buf is not None
        and ext is not None
        and ext.has_mix_seq_shared_mla()
        and dim == 512
        and 0 < hq <= 16
        and 0 < k_seq <= 640
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and kv_arena.dtype == torch.bfloat16
        and valid_3d.dtype == torch.bool
        and (int(mix_ws_buf.numel()) * int(mix_ws_buf.element_size()))
        >= mix_seq_shared_mla_ws_bytes(num_seqs, k_seq)
    ):
        if swa_rel_i32 is not None:
            kv_src = kv_arena
            w_ext = int(swa_rel_i32.shape[-1])
            c_mla = int(mla_slots_i32.shape[-1]) if mla_slots_i32 is not None else 0
            swa_arg: torch.Tensor | None = swa_rel_i32
            mla_arg: torch.Tensor | None = mla_slots_i32
            swa_base_arg = int(layer_swa_base)
        elif kv_seq_pre is not None:
            kv_src = kv_seq_pre
            w_ext = k_seq
            c_mla = 0
            swa_arg = None
            mla_arg = None
            swa_base_arg = 0
        else:
            assert seq_slots_i32 is not None
            kv_src = kv_arena
            w_ext = k_seq
            c_mla = 0
            swa_arg = seq_slots_i32
            mla_arg = None
            swa_base_arg = 0
        fuse_rope = (not want_quant) and (cos_sin is not None) and (positions_i32 is not None)
        q_rope_mode = 0
        if (
            fuse_q_rope
            and cos_sin is not None
            and positions_i32 is not None
            and ext.has_mix_seq_shared_mla_v2()
        ):
            q_rope_mode = 1 if fuse_rope else 2
        elif fuse_q_rope and cos_sin is not None and positions_i32 is not None:
            apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)
        pass_cs_pos = fuse_rope or (q_rope_mode != 0)
        ext.mix_seq_shared_mla(
            q,
            kv_src,
            valid_3d,
            attn_sink,
            out,
            mix_ws_buf,
            num_seqs=num_seqs,
            width=width,
            num_heads=hq,
            w_ext=w_ext,
            c_mla=c_mla,
            swa_rel_i32=swa_arg,
            mla_slots_i32=mla_arg,
            layer_swa_base=swa_base_arg,
            sm_scale=sm_scale,
            cos_sin_f32=cos_sin if pass_cs_pos else None,
            positions_i32=positions_i32 if pass_cs_pos else None,
            apply_q_rope=q_rope_mode,
        )
        if (
            want_quant
            and out_i8 is not None
            and out_sc is not None
            and cos_sin is not None
            and positions_i32 is not None
        ):
            ext.inv_rope_quant(
                out, cos_sin, positions_i32, out_i8, out_sc, heads_per_group=heads_per_group
            )
            return out, True
        if fuse_rope:
            return out, True
        if cos_step is not None and neg_sin_step is not None:
            rot = torch_npu.npu_rotary_mul(
                out[..., -64:].unsqueeze(0),
                cos_step,
                neg_sin_step,
                rotary_mode="interleave",
            ).squeeze(0)
            out[..., -64:].copy_(rot)
            return out, True
        return out, False

    if fuse_q_rope and cos_sin is not None and positions_i32 is not None:
        apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)

    if kv_seq_pre is not None:
        kv_seq = kv_seq_pre
    else:
        assert seq_slots_i32 is not None
        kv_flat = _gather_kv_rows_bf16(
            kv_arena,
            seq_slots_i32.reshape(-1),
            kv_gather_buf=kv_gather_buf,
            kv_arena_scale=kv_arena_scale,
            out_dtype=q.dtype,
        )
        kv_seq = kv_flat.view(num_seqs, k_seq, 1, dim)
    if (
        ext is not None
        and ext.has_attn_sink_softmax_bf16()
        and dim == 512
        and valid_3d.dtype == torch.bool
        and _should_use_bmm_sink_softmax(
            num_seqs=num_seqs,
            width=width,
            hq=hq,
            k_seq=k_seq,
            want_quant=want_quant,
            aiv_cores=get_npu_vector_core_num(),
        )
    ):
        kv_3d = kv_seq.squeeze(2)  # [B, K_seq, 512]
        q_2 = q.view(num_seqs, width * hq, dim)
        scores_bf16 = torch.bmm(q_2, kv_3d.transpose(1, 2))
        ext.attn_sink_softmax_bf16(
            scores_bf16,
            valid_3d.contiguous(),
            attn_sink.contiguous(),
            scores_bf16,
            bw=num_seqs * width,
            num_heads=hq,
            k_seq=k_seq,
            sm_scale=sm_scale,
        )
        out_3d = out.view(num_seqs, width * hq, dim)
        torch.bmm(scores_bf16, kv_3d, out=out_3d)
        if (
            want_quant
            and out_i8 is not None
            and out_sc is not None
            and cos_sin is not None
            and positions_i32 is not None
        ):
            ext.inv_rope_quant(
                out, cos_sin, positions_i32, out_i8, out_sc, heads_per_group=heads_per_group
            )
            return out, True
        if cos_sin is not None and positions_i32 is not None:
            ext.rope_inplace(out, cos_sin, positions_i32, inverse=True)
            return out, True
        if cos_step is not None and neg_sin_step is not None:
            rot = torch_npu.npu_rotary_mul(
                out[..., -64:].unsqueeze(0),
                cos_step,
                neg_sin_step,
                rotary_mode="interleave",
            ).squeeze(0)
            out[..., -64:].copy_(rot)
            return out, True
        return out, False

    if (
        (ext is None or not ext.has_attn_sink_softmax_bf16())
        and _detect_soc_version().startswith("Ascend950")
        and num_seqs >= 1
        and 1 <= width <= 256
        and 0 < k_seq <= 768
        and dim == 512
        and q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and valid_3d.dtype == torch.bool
        and out.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_attn_sink_softmax_bf16,
            triton_inv_rope_64_inplace,
        )

        if is_triton_mhc_available():
            kv_3d = kv_seq.squeeze(2)
            q_2 = q.view(num_seqs, width * hq, dim)
            scores_bf16 = torch.bmm(q_2, kv_3d.transpose(1, 2))
            triton_attn_sink_softmax_bf16(
                scores_bf16,
                valid_3d,
                attn_sink,
                sm_scale=sm_scale,
            )
            out_3d = out.view(num_seqs, width * hq, dim)
            torch.bmm(scores_bf16, kv_3d, out=out_3d)
            if cos_sin is not None and positions_i32 is not None:
                triton_inv_rope_64_inplace(out, cos_sin, positions_i32)
                return out, True
            if cos_step is not None and neg_sin_step is not None:
                rot = torch_npu.npu_rotary_mul(
                    out[..., -64:].unsqueeze(0),
                    cos_step,
                    neg_sin_step,
                    rotary_mode="interleave",
                ).squeeze(0)
                out[..., -64:].copy_(rot)
                return out, True
            return out, False

    if (
        (ext is None or not ext.has_attn_sink_softmax_bf16())
        and not _detect_soc_version().startswith("Ascend950")
        and width >= 32
        and num_seqs <= 4
        and k_seq <= 512
        and dim == 512
    ):
        kv_3d = kv_seq.squeeze(2)  # [B, K_seq, 512]
        q_2 = q.view(num_seqs, width * hq, dim)
        scores = torch.bmm(q_2, kv_3d.transpose(1, 2)).view(num_seqs, width, hq, k_seq).float()
        scores.mul_(sm_scale)
        if attn_mask_add_pre is not None:
            scores.add_(attn_mask_add_pre)
        else:
            scores.masked_fill_(~valid_3d.unsqueeze(2), -1.0e30)
        sink = attn_sink.float().view(1, 1, hq, 1)
        m = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        probs = torch.exp(scores - m)
        denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink - m)
        probs = probs / denom.clamp(min=1.0e-30)
        attn_out = torch.bmm(probs.to(q.dtype).view(num_seqs, width * hq, k_seq), kv_3d)
        out.copy_(attn_out.view(rows, hq, dim))
        if cos_step is not None and neg_sin_step is not None:
            rot = torch_npu.npu_rotary_mul(
                out[..., -64:].unsqueeze(0),
                cos_step,
                neg_sin_step,
                rotary_mode="interleave",
            ).squeeze(0)
            out[..., -64:].copy_(rot)
            return out, True
        if cos_sin is not None and positions_i32 is not None:
            apply_rope_inplace(out, cos_sin, positions_i32, rope_dim=64, inverse=True)
            return out, True
        return out, False

    if attn_mask_pre is not None and has_any_pre is not None:
        has_any = has_any_pre
        attn_mask = attn_mask_pre
    else:
        has_any = valid_3d.any(dim=-1)  # [B, W]
        mask_bool = ~valid_3d  # [B, W, K_seq]
        mask_bool[:, :, 0] = mask_bool[:, :, 0] & has_any
        attn_mask = mask_bool.unsqueeze(1)  # [B, 1, W, K_seq]

    ao_seq, lse_seq = torch_npu.npu_fused_infer_attention_score(
        q.view(num_seqs, width, hq, dim),
        kv_seq,
        kv_seq,
        atten_mask=attn_mask,
        num_heads=hq,
        num_key_value_heads=1,
        input_layout="BSND",
        scale=sm_scale,
        softmax_lse_flag=True,
    )
    if cos_sin is not None and positions_i32 is not None and dim == 512 and hq <= 16:
        if ext is not None:
            if want_quant and out_i8 is not None and out_sc is not None:
                ext.mla_sink_inv_rope_quant(
                    ao_seq,
                    lse_seq,
                    attn_sink,
                    has_any.reshape(rows),
                    cos_sin,
                    positions_i32,
                    out_i8,
                    out_sc,
                    num_rows=rows,
                    num_heads=hq,
                    width=width,
                    heads_per_group=heads_per_group,
                )
                return out, True
            ext.mla_sink_inv_rope(
                ao_seq,
                lse_seq,
                attn_sink,
                has_any.reshape(rows),
                cos_sin,
                positions_i32,
                out,
                width=width,
            )
            return out, True
    if (
        ao_seq.device.type == "npu"
        and ao_seq.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and dim == 512
        and ao_seq.is_contiguous()
        and lse_seq.is_contiguous()
        and out.is_contiguous()
        and attn_sink.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mla_sink_inv_rope_64,
        )

        if is_triton_mhc_available():
            has_any_u8 = has_any.reshape(rows).contiguous().to(torch.int8)
            triton_mla_sink_inv_rope_64(
                ao_seq,
                lse_seq,
                attn_sink,
                has_any_u8,
                out,
                width=width,
                cos_sin=cos_sin,
                positions_i32=positions_i32,
            )
            return out, (cos_sin is not None and positions_i32 is not None)
    lse_2d = lse_seq.squeeze(-1).transpose(1, 2).reshape(rows, hq).float()
    sink_scale = torch.sigmoid(lse_2d - attn_sink.float().unsqueeze(0))
    sink_scale = torch.where(has_any.reshape(rows, 1), sink_scale, torch.zeros_like(sink_scale))
    out.copy_((ao_seq.reshape(rows, hq, dim).float() * sink_scale.unsqueeze(-1)).to(q.dtype))
    return out, False


def sparse_mla_forward(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor | None,
    *,
    out: torch.Tensor,
    sm_scale: float,
    part_o: torch.Tensor | None = None,
    part_m: torch.Tensor | None = None,
    part_l: torch.Tensor | None = None,
    backend: str = "auto",
    kv_gather_buf: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    heads_per_group: int = 8,
    mix_ws_buf: torch.Tensor | None = None,
    use_mix_sparse: bool = False,
    swa_base_i32: torch.Tensor | None = None,
    layer_swa_base: int = 0,
    k_topk: int = 0,
    fuse_q_rope: bool = False,
    all_topk_valid: bool = False,
    kv_arena_scale: torch.Tensor | None = None,
    max_active_blocks_hint: int | None = None,
    kv_3d_pre: torch.Tensor | None = None,
    valid_i8_pre: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, bool]:
    """Paged sparse MLA (`q: [M, Hq, 512]`, `kv_arena: [S, 1, 512]`, `topk_idxs: [M, K]`).

    When `use_mix_sparse=True` and `mix_ws_buf` is provided (`0 < Hq <= 64`, `0 < K <= 640`,
    `D == 512`, BF16), dispatches the single-kernel `KERNEL_TYPE_MIX_AIC_1_2` persistent
    3-slot KV ring `dsv41_mix_sparse_prefill_mla`. Otherwise falls back to FIA or AIV AscendC.
    """
    rows, hq, dim = q.shape
    if kv_3d_pre is not None:
        max_topk = int(kv_3d_pre.shape[1])
    elif k_topk > 0:
        max_topk = int(k_topk)
    elif swa_base_i32 is not None:
        max_topk = int(swa_base_i32.shape[1]) + (
            int(topk_idxs.shape[1]) if topk_idxs is not None else 0
        )
    else:
        assert topk_idxs is not None
        max_topk = int(topk_idxs.shape[1])
    if (
        use_mix_sparse
        and mix_ws_buf is not None
        and q.device.type == "npu"
        and backend == "auto"
        and dim == 512
        and 0 < hq <= 64
        and 0 < max_topk <= 640
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and kv_arena.dtype == torch.bfloat16
    ):
        ext_mix = get_ascend_ops_extension()
        if (
            ext_mix is not None
            and ext_mix.has_mix_sparse_prefill_mla()
            and (swa_base_i32 is None or ext_mix.has_mix_sparse_prefill_mla_v2())
            and (int(mix_ws_buf.numel()) * int(mix_ws_buf.element_size()))
            >= mix_sparse_prefill_mla_ws_bytes(hq, max_topk)
        ):
            want_quant = (
                out_i8 is not None
                and out_sc is not None
                and cos_sin is not None
                and positions_i32 is not None
                and hq <= 16
                and 0 < heads_per_group <= 8
                and (hq % heads_per_group) == 0
                and ext_mix.has_inv_rope_quant()
            )
            fuse_rope = (not want_quant) and (cos_sin is not None) and (positions_i32 is not None)
            q_rope_mode = 0
            if (
                fuse_q_rope
                and cos_sin is not None
                and positions_i32 is not None
                and ext_mix.has_mix_sparse_prefill_mla_v2()
            ):
                q_rope_mode = 1 if fuse_rope else 2
            elif fuse_q_rope and cos_sin is not None and positions_i32 is not None:
                apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)
            pass_cs_pos = fuse_rope or (q_rope_mode != 0)
            ext_mix.mix_sparse_prefill_mla(
                q,
                kv_arena,
                topk_idxs,
                attn_sink,
                out,
                mix_ws_buf,
                sm_scale=sm_scale,
                cos_sin_f32=cos_sin if pass_cs_pos else None,
                positions_i32=positions_i32 if pass_cs_pos else None,
                swa_base_i32=swa_base_i32,
                layer_swa_base=layer_swa_base,
                k_topk=max_topk,
                apply_q_rope=q_rope_mode,
            )
            if (
                want_quant
                and out_i8 is not None
                and out_sc is not None
                and cos_sin is not None
                and positions_i32 is not None
            ):
                ext_mix.inv_rope_quant(
                    out, cos_sin, positions_i32, out_i8, out_sc, heads_per_group=heads_per_group
                )
                return out, True
            if cos_sin is not None and positions_i32 is not None:
                return out, fuse_rope
            return out
    if fuse_q_rope and cos_sin is not None and positions_i32 is not None:
        apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)
    assert topk_idxs is not None or (kv_3d_pre is not None and valid_i8_pre is not None)

    # Cube FIA (`npu_fused_infer_attention_score`) is 2.9ms across 40 layers even at B=1
    # (vs 19-57ms for AIV vector AscendC kernel), so default `auto` uses FIA for all batch sizes.
    use_ascendc = (
        q.device.type == "npu"
        and backend == "ascendc"
        and kv_arena.dtype == torch.bfloat16
        and kv_3d_pre is None
    )
    ext = get_ascend_ops_extension() if use_ascendc else None
    if ext is None:
        res_out, inv_done = _sparse_mla_eager_npu(
            q,
            kv_arena,
            attn_sink,
            topk_idxs,
            out=out,
            sm_scale=sm_scale,
            kv_gather_buf=kv_gather_buf,
            cos_sin=cos_sin,
            positions_i32=positions_i32,
            out_i8=out_i8,
            out_sc=out_sc,
            heads_per_group=heads_per_group,
            all_topk_valid=all_topk_valid,
            kv_arena_scale=kv_arena_scale,
            max_active_blocks_hint=max_active_blocks_hint,
            kv_3d_pre=kv_3d_pre,
            valid_i8_pre=valid_i8_pre,
        )
        if cos_sin is not None and positions_i32 is not None:
            return res_out, inv_done
        return res_out
    assert topk_idxs is not None

    kv_2d = kv_arena.view(-1, 512)
    idx_i32 = topk_idxs.to(torch.int32) if topk_idxs.dtype != torch.int32 else topk_idxs

    # Choose 48-core Split-K for low-batch decode with large K
    use_splitk = (
        rows <= 16
        and max_topk >= 128
        and part_o is not None
        and part_m is not None
        and part_l is not None
    )
    if use_splitk:
        num_splits = min(48 // max(rows, 1), max_topk // 8, 48)
        num_splits = max(num_splits, 1)
    else:
        num_splits = 1

    if hq <= 8:
        if use_splitk and num_splits > 1:
            ext.sparse_mla_splitk(
                q, kv_2d, attn_sink, idx_i32, part_o, part_m, part_l, out, num_splits, sm_scale
            )
        else:
            ext.sparse_mla_fwd(q, kv_2d, attn_sink, idx_i32, out, sm_scale)
        return out

    # Support world_size < 8 (e.g., world_size=1 -> Hq=64) by slicing 8 heads per launch.
    for h0 in range(0, hq, 8):
        h1 = min(h0 + 8, hq)
        q_sl = q[:, h0:h1, :].contiguous()
        sink_sl = attn_sink[h0:h1].contiguous()
        o_sl = torch.empty_like(q_sl)
        if use_splitk and num_splits > 1:
            ext.sparse_mla_splitk(
                q_sl,
                kv_2d,
                sink_sl,
                idx_i32,
                part_o,
                part_m,
                part_l,
                o_sl,
                num_splits,
                sm_scale,
            )
        else:
            ext.sparse_mla_fwd(q_sl, kv_2d, sink_sl, idx_i32, o_sl, sm_scale)
        out[:, h0:h1, :].copy_(o_sl)
    return out


# ---------------------------------------------------------------------------
# MXFP4 (E2M1 + UE8M0) On-Device Dequantization & Sparse MoE
# ---------------------------------------------------------------------------


def dequant_mxfp4_to_bf16(
    packed_u8: torch.Tensor,
    scale_u8: torch.Tensor,
) -> torch.Tensor:
    """Dequantize MXFP4 `[..., K//2]` uint8 + UE8M0 `[..., K//32]` uint8 -> `[..., K]` BF16."""
    lut = _get_e2m1_lut(packed_u8.device)
    s_lut = _get_ue8m0_lut(packed_u8.device)
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    # Interleave even/odd elements along last dim -> [..., K]
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).flatten(-2)
    # UE8M0 scale: 2^(scale - 127) applied per group of 32 via LUT
    exp_f32 = s_lut[scale_u8.to(torch.int64)]
    out = vals.view(*scale_u8.shape, 32) * exp_f32.unsqueeze(-1)
    return out.flatten(-2).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Stateless Engram V2 4-Gram Lookup + E4M3FN/UE8M0 Dequant & Gated Residual
# ---------------------------------------------------------------------------


_ENGRAM_PROD_LUT_CACHE: dict[bool, np.ndarray] = {}
_CPU_ENGRAM_C_LIB: ctypes.CDLL | None = None
_CPU_ENGRAM_C_FN: Any | None = None
_CPU_ENGRAM_C_TRIED: bool = False

_CPU_ENGRAM_C_SRC = r"""
#include <stdint.h>
#include <string.h>

void xengine_cpu_engram_lookup_dequant(
    int64_t rows,
    int64_t out_rows,
    const int32_t *token_ids,
    const int32_t *prev_window,
    const int64_t *row_seq_ids,
    const int64_t *row_rel_pos,
    const int64_t *token_map,
    int64_t max_tok_id,
    const int64_t *mult,
    const int64_t *primes,
    const int64_t *offsets,
    const uint8_t *weight_u8,
    const uint8_t *scale_u8,
    int64_t local_vocab,
    const uint16_t *prod_lut,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t pad_id,
    const int64_t *pad_map,
    uint16_t *out_u16
) {
    if (out_rows > 0) {
        memset(out_u16, 0, (size_t)out_rows * 6144u * sizeof(uint16_t));
    }
    if (rows <= 0 || out_rows <= 0 || local_vocab <= 0) {
        return;
    }
    for (int64_t r = 0; r < rows; ++r) {
        int64_t dst_r = pad_map ? pad_map[r] : r;
        if (dst_r < 0 || dst_r >= out_rows) {
            continue;
        }
        int64_t seq = row_seq_ids[r];
        int64_t rel = row_rel_pos[r];
        int64_t comp[4];
        int blocked = 0;
        for (int shift = 0; shift < 4; ++shift) {
            int64_t rel_s = rel - shift;
            int64_t raw_tok;
            if (rel_s >= 0) {
                int64_t idx = r - shift;
                raw_tok = (int64_t)token_ids[idx > 0 ? idx : 0];
            } else {
                int64_t widx = 3 + rel_s;
                raw_tok = (widx >= 0)
                    ? (int64_t)prev_window[seq * 3 + (widx > 2 ? 2 : widx)]
                    : -1;
            }
            int64_t src = (raw_tok >= 0 && raw_tok <= max_tok_id) ? token_map[raw_tok] : -1;
            if (src < 0) {
                blocked = 1;
            }
            comp[shift] = blocked ? pad_id : src;
        }
        int64_t rolling = (int64_t)((uint64_t)comp[0] * (uint64_t)mult[0]);
        for (int ng = 1; ng < 4; ++ng) {
            int64_t prod = (int64_t)((uint64_t)comp[ng] * (uint64_t)mult[ng]);
            rolling ^= prod;
            int64_t r_pos = rolling & 0x7FFFFFFFFFFFFFFFLL;
            int col_lo = (ng - 1) * 8;
            for (int h = 0; h < 8; ++h) {
                int col = col_lo + h;
                int64_t hv = (r_pos % primes[col]) + offsets[col];
                if (hv >= vocab_start && hv < vocab_end) {
                    int64_t loc = hv - vocab_start;
                    if (loc >= local_vocab) {
                        continue;
                    }
                    const uint8_t *wptr = weight_u8 + (size_t)loc * 256u;
                    const uint8_t *sptr = scale_u8 + (size_t)loc * 8u;
                    uint16_t *optr = out_u16 + ((size_t)dst_r * 24u + (size_t)col) * 256u;
                    for (int g = 0; g < 8; ++g) {
                        const uint16_t *lut_row = prod_lut + ((size_t)sptr[g] << 8);
                        const uint8_t *wg = wptr + (size_t)g * 32u;
                        uint16_t *og = optr + (size_t)g * 32u;
                        for (int j = 0; j < 32; ++j) {
                            og[j] = lut_row[wg[j]];
                        }
                    }
                }
            }
        }
    }
}
"""


def _get_engram_prod_lut_u16(code_is_int8: bool) -> np.ndarray:
    """Return cached `[256, 256]` uint16 BF16 product LUT for `(scale_u8, code_u8)`."""
    key = bool(code_is_int8)
    lut = _ENGRAM_PROD_LUT_CACHE.get(key)
    if lut is None:
        cpu = torch.device("cpu")
        code_bf16 = (_get_int8_lut(cpu) if key else _get_e4m3_lut(cpu)).to(torch.bfloat16)
        ue8m0_bf16 = _get_ue8m0_lut(cpu).to(torch.bfloat16)
        lut = (ue8m0_bf16[:, None] * code_bf16[None, :]).view(torch.uint16).numpy().copy()
        _ENGRAM_PROD_LUT_CACHE[key] = lut
    return lut


def _get_cpu_engram_c_fn() -> Any | None:
    """Compile once and cache the host C Engram lookup+dequant kernel (multi-rank atomic)."""
    global _CPU_ENGRAM_C_LIB, _CPU_ENGRAM_C_FN, _CPU_ENGRAM_C_TRIED
    if _CPU_ENGRAM_C_FN is not None:
        return _CPU_ENGRAM_C_FN
    if _CPU_ENGRAM_C_TRIED:
        return None
    _CPU_ENGRAM_C_TRIED = True
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return None
    digest = hashlib.sha256(_CPU_ENGRAM_C_SRC.encode("utf-8")).hexdigest()[:12]
    arch = platform.machine() or "unknown"
    so_name = f"libxengine_cpu_engram_{arch}_{digest}.so"
    cache_candidates = [
        Path.home() / ".cache" / "xengine",
        Path(tempfile.gettempdir()) / f"xengine_cpu_engram_{os.getuid()}",
    ]
    so_path: Path | None = None
    for cdir in cache_candidates:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            so_path = cdir / so_name
            break
        except OSError:
            continue
    if so_path is None:
        return None
    if not so_path.is_file():
        pid = os.getpid()
        tmp_c = so_path.with_suffix(f".{pid}.c")
        tmp_so = so_path.with_suffix(f".{pid}.so")
        try:
            tmp_c.write_text(_CPU_ENGRAM_C_SRC, encoding="utf-8")
            res = subprocess.run(
                [cc, "-O3", "-shared", "-fPIC", str(tmp_c), "-o", str(tmp_so)],
                capture_output=True,
                check=False,
            )
            if res.returncode == 0 and tmp_so.is_file():
                os.replace(tmp_so, so_path)
        finally:
            with suppress(OSError):
                tmp_c.unlink()
            with suppress(OSError):
                tmp_so.unlink()
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.xengine_cpu_engram_lookup_dequant
        fn.argtypes = [
            ctypes.c_int64,  # rows
            ctypes.c_int64,  # out_rows
            ctypes.c_void_p,  # token_ids (i32)
            ctypes.c_void_p,  # prev_window (i32)
            ctypes.c_void_p,  # row_seq_ids (i64)
            ctypes.c_void_p,  # row_rel_pos (i64)
            ctypes.c_void_p,  # token_map (i64)
            ctypes.c_int64,  # max_tok_id
            ctypes.c_void_p,  # mult (i64)
            ctypes.c_void_p,  # primes (i64)
            ctypes.c_void_p,  # offsets (i64)
            ctypes.c_void_p,  # weight_u8
            ctypes.c_void_p,  # scale_u8
            ctypes.c_int64,  # local_vocab
            ctypes.c_void_p,  # prod_lut (u16[256][256])
            ctypes.c_int64,  # vocab_start
            ctypes.c_int64,  # vocab_end
            ctypes.c_int64,  # pad_id
            ctypes.c_void_p,  # pad_map (i64 or NULL)
            ctypes.c_void_p,  # out_u16
        ]
        fn.restype = None
        _CPU_ENGRAM_C_LIB = lib
        _CPU_ENGRAM_C_FN = fn
        return fn
    except OSError:
        return None


def warmup_cpu_engram_fast_path(*, code_is_int8: bool = True) -> bool:
    """Pre-compile C CPU Engram helper and build product LUT during model init."""
    _get_engram_prod_lut_u16(code_is_int8)
    return _get_cpu_engram_c_fn() is not None


def _engram_lookup_dequant_cpu_fast(
    token_ids: torch.Tensor,
    prev_window: torch.Tensor,
    row_seq_ids: torch.Tensor,
    row_rel_pos: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    vocab_start_idx: int,
    vocab_end_idx: int,
    pad_compressed_id: int,
    out: torch.Tensor,
    code_is_int8: bool = False,
    pad_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shard-pruned CPU Engram lookup+dequant (C kernel with NumPy fallback)."""
    rows = int(token_ids.shape[0])
    out_rows = int(out.shape[0])
    tok_i32 = (
        token_ids
        if token_ids.dtype == torch.int32 and token_ids.is_contiguous()
        else token_ids.to(torch.int32).contiguous()
    )
    prev_i32 = (
        prev_window
        if prev_window.dtype == torch.int32 and prev_window.is_contiguous()
        else prev_window.to(torch.int32).contiguous()
    )
    seq_i64 = (
        row_seq_ids
        if row_seq_ids.dtype == torch.int64 and row_seq_ids.is_contiguous()
        else row_seq_ids.to(torch.int64).contiguous()
    )
    rel_i64 = (
        row_rel_pos
        if row_rel_pos.dtype == torch.int64 and row_rel_pos.is_contiguous()
        else row_rel_pos.to(torch.int64).contiguous()
    )
    tmap_i64 = (
        token_map
        if token_map.dtype == torch.int64 and token_map.is_contiguous()
        else token_map.to(torch.int64).contiguous()
    )
    mult_i64 = (
        multipliers
        if multipliers.dtype == torch.int64 and multipliers.is_contiguous()
        else multipliers.to(torch.int64).contiguous()
    )
    primes_i64 = (
        primes
        if primes.dtype == torch.int64 and primes.is_contiguous()
        else primes.to(torch.int64).contiguous()
    )
    offs_i64 = (
        offsets
        if offsets.dtype == torch.int64 and offsets.is_contiguous()
        else offsets.to(torch.int64).contiguous()
    )
    pad_i64 = (
        None
        if pad_map is None
        else (
            pad_map
            if pad_map.dtype == torch.int64 and pad_map.is_contiguous()
            else pad_map.to(torch.int64).contiguous()
        )
    )
    prod_lut = _get_engram_prod_lut_u16(code_is_int8)
    c_fn = _get_cpu_engram_c_fn()
    if c_fn is not None:
        c_fn(
            rows,
            out_rows,
            tok_i32.data_ptr(),
            prev_i32.data_ptr(),
            seq_i64.data_ptr(),
            rel_i64.data_ptr(),
            tmap_i64.data_ptr(),
            int(tmap_i64.shape[0]) - 1,
            mult_i64.data_ptr(),
            primes_i64.data_ptr(),
            offs_i64.data_ptr(),
            weight_fp8.data_ptr(),
            scale_u8.data_ptr(),
            int(weight_fp8.shape[0]),
            prod_lut.ctypes.data,
            int(vocab_start_idx),
            int(vocab_end_idx),
            int(pad_compressed_id),
            0 if pad_i64 is None else pad_i64.data_ptr(),
            out.data_ptr(),
        )
        return out

    out_u16 = out.view(torch.uint16).numpy().reshape(out_rows, 24, 8, 32)
    out_u16.fill(0)
    if rows <= 0 or out_rows <= 0 or weight_fp8.shape[0] <= 0:
        return out
    tok_np = tok_i32.numpy()
    lb_np = prev_i32.numpy()
    sids_np = seq_i64.numpy()
    rpos_np = rel_i64.numpy()
    tmap_np = tmap_i64.numpy()
    mult_np = mult_i64.numpy()
    primes_np = primes_i64.numpy()
    offs_np = offs_i64.numpy()
    max_tok = int(tmap_np.shape[0]) - 1
    row_idx = np.arange(rows, dtype=np.int64)
    blocked = np.zeros(rows, dtype=np.bool_)
    comp: list[np.ndarray] = []
    for shift in range(4):
        rel_s = rpos_np - shift
        in_step = rel_s >= 0
        step_src = tok_np[np.maximum(row_idx - shift, 0)].astype(np.int64)
        win_idx = np.clip(3 + rel_s, 0, 2)
        win_valid = (3 + rel_s) >= 0
        win_src = lb_np[sids_np, win_idx].astype(np.int64)
        raw_tok = np.where(in_step, step_src, np.where(win_valid, win_src, -1))
        valid = (raw_tok >= 0) & (raw_tok <= max_tok)
        safe = np.clip(raw_tok, 0, max_tok)
        src = np.where(valid, tmap_np[safe], -1)
        blocked |= src < 0
        comp.append(np.where(blocked, int(pad_compressed_id), src))
    rolling = (comp[0].astype(np.uint64) * np.uint64(int(mult_np[0]))).astype(np.int64)
    hashes = np.empty((rows, 24), dtype=np.int64)
    for ng in range(1, 4):
        prod = (comp[ng].astype(np.uint64) * np.uint64(int(mult_np[ng]))).astype(np.int64)
        rolling = np.bitwise_xor(rolling, prod)
        r_pos = rolling & 0x7FFFFFFFFFFFFFFF
        lo = (ng - 1) * 8
        hashes[:, lo : lo + 8] = (r_pos[:, None] % primes_np[None, lo : lo + 8]) + offs_np[
            None, lo : lo + 8
        ]
    local_vocab = int(weight_fp8.shape[0])
    eff_end = min(int(vocab_end_idx), int(vocab_start_idx) + local_vocab)
    hit_r, hit_h = np.nonzero((hashes >= int(vocab_start_idx)) & (hashes < eff_end))
    if hit_r.size:
        loc = hashes[hit_r, hit_h] - int(vocab_start_idx)
        w_h = weight_fp8.numpy()[loc].reshape(-1, 8, 32)
        s_h = scale_u8.numpy()[loc]
        dst_r = pad_i64.numpy()[hit_r] if pad_i64 is not None else hit_r
        out_u16[dst_r, hit_h] = prod_lut[s_h[:, :, None], w_h]
    return out


def engram_lookup_dequant_npu(
    token_ids: torch.Tensor,
    prev_window: torch.Tensor,
    row_seq_ids: torch.Tensor,
    row_rel_pos: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    vocab_start_idx: int,
    vocab_end_idx: int,
    pad_compressed_id: int,
    out: torch.Tensor,
    code_is_int8: bool = False,
    pad_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact stateless Engram V2 4-gram lookup + E4M3FN/int8_sym + UE8M0 dequant -> `[out_rows, 6144]`.

    Uses fused Ascend C `dsv41_engram_lookup_dequant` on NPU (short-circuiting out-of-shard
    misses with zero HBM reads), shard-pruned C/NumPy host kernel on CPU, and a vectorized
    PyTorch fallback for non-standard layouts.
    """
    rows = token_ids.shape[0]
    device = token_ids.device
    if (
        device.type == "cpu"
        and out.device.type == "cpu"
        and out.dtype == torch.bfloat16
        and out.ndim == 2
        and out.shape[1] == 6144
        and out.is_contiguous()
        and (pad_map is not None or out.shape[0] >= rows)
        and weight_fp8.device.type == "cpu"
        and scale_u8.device.type == "cpu"
        and weight_fp8.dtype == torch.uint8
        and scale_u8.dtype == torch.uint8
        and weight_fp8.ndim == 2
        and weight_fp8.shape[1] == 256
        and scale_u8.ndim == 2
        and scale_u8.shape[1] == 8
        and weight_fp8.is_contiguous()
        and scale_u8.is_contiguous()
    ):
        return _engram_lookup_dequant_cpu_fast(
            token_ids,
            prev_window,
            row_seq_ids,
            row_rel_pos,
            token_map,
            multipliers,
            primes,
            offsets,
            weight_fp8,
            scale_u8,
            vocab_start_idx=vocab_start_idx,
            vocab_end_idx=vocab_end_idx,
            pad_compressed_id=pad_compressed_id,
            out=out,
            code_is_int8=code_is_int8,
            pad_map=pad_map,
        )
    if (
        device.type == "npu"
        and pad_map is None
        and out.dtype == torch.bfloat16
        and out.shape == (rows, 6144)
        and out.is_contiguous()
        and weight_fp8.dtype == torch.uint8
        and scale_u8.dtype == torch.uint8
        and weight_fp8.ndim == 2
        and weight_fp8.shape[1] == 256
        and scale_u8.ndim == 2
        and scale_u8.shape[1] == 8
        and weight_fp8.is_contiguous()
        and scale_u8.is_contiguous()
    ):
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_engram_lookup_dequant():
            tok_i32 = (
                token_ids
                if token_ids.dtype == torch.int32 and token_ids.is_contiguous()
                else token_ids.to(torch.int32).contiguous()
            )
            prev_i32 = (
                prev_window
                if prev_window.dtype == torch.int32 and prev_window.is_contiguous()
                else prev_window.to(torch.int32).contiguous()
            )
            seq_i64 = (
                row_seq_ids
                if row_seq_ids.dtype == torch.int64 and row_seq_ids.is_contiguous()
                else row_seq_ids.to(torch.int64).contiguous()
            )
            rel_i64 = (
                row_rel_pos
                if row_rel_pos.dtype == torch.int64 and row_rel_pos.is_contiguous()
                else row_rel_pos.to(torch.int64).contiguous()
            )
            tmap_i64 = (
                token_map
                if token_map.dtype == torch.int64 and token_map.is_contiguous()
                else token_map.to(torch.int64).contiguous()
            )
            mult_i64 = (
                multipliers
                if multipliers.dtype == torch.int64 and multipliers.is_contiguous()
                else multipliers.to(torch.int64).contiguous()
            )
            primes_i64 = (
                primes
                if primes.dtype == torch.int64 and primes.is_contiguous()
                else primes.to(torch.int64).contiguous()
            )
            offs_i64 = (
                offsets
                if offsets.dtype == torch.int64 and offsets.is_contiguous()
                else offsets.to(torch.int64).contiguous()
            )
            code_lut = _get_int8_lut(device) if code_is_int8 else _get_e4m3_lut(device)
            scale_lut = _get_ue8m0_lut(device)
            return ext.engram_lookup_dequant(
                tok_i32,
                prev_i32,
                seq_i64,
                rel_i64,
                tmap_i64,
                mult_i64,
                primes_i64,
                offs_i64,
                weight_fp8,
                scale_u8,
                code_lut,
                scale_lut,
                out,
                vocab_start_idx=vocab_start_idx,
                vocab_end_idx=vocab_end_idx,
                pad_compressed_id=pad_compressed_id,
            )
    row_idx = torch.arange(rows, dtype=torch.int64, device=device)

    # Gather 4-gram [shift=0, 1, 2, 3] from token_ids and prev_window[seq_idx, 0..2]
    comp_toks: list[torch.Tensor] = []
    blocked = torch.zeros(rows, dtype=torch.bool, device=device)
    pad_t = torch.full((rows,), int(pad_compressed_id), dtype=torch.int64, device=device)
    max_tok_id = int(token_map.shape[0]) - 1

    for shift in range(4):
        rel_s = row_rel_pos - shift
        in_step = rel_s >= 0
        step_src = token_ids[(row_idx - shift).clamp(min=0)].to(torch.int64)
        win_idx = (3 + rel_s).clamp(0, 2)
        win_valid = (3 + rel_s) >= 0
        win_src = prev_window[row_seq_ids, win_idx].to(torch.int64)
        raw_tok = torch.where(
            in_step,
            step_src,
            torch.where(win_valid, win_src, torch.full_like(step_src, -1)),
        )
        valid_tok = (raw_tok >= 0) & (raw_tok <= max_tok_id)
        safe_tok = raw_tok.clamp(0, max_tok_id)
        mapped = token_map.index_select(0, safe_tok)
        src = torch.where(valid_tok, mapped, torch.full_like(mapped, -1))
        blocked = blocked | (src < 0)
        comp_toks.append(torch.where(blocked, pad_t, src))

    # Rolling XOR 4-gram hash across 3 n-gram sizes x 8 heads = 24 columns
    rolling = comp_toks[0] * multipliers[0]
    hash_cols: list[torch.Tensor] = []
    for ng in range(1, 4):
        prod = comp_toks[ng] * multipliers[ng]
        rolling = torch.bitwise_xor(rolling, prod)
        r_pos = rolling & 0x7FFFFFFFFFFFFFFF
        col_lo = (ng - 1) * 8
        p_sl = primes[col_lo : col_lo + 8].unsqueeze(0)
        o_sl = offsets[col_lo : col_lo + 8].unsqueeze(0)
        hash_cols.append(torch.remainder(r_pos.unsqueeze(1), p_sl) + o_sl)
    hashes = torch.cat(hash_cols, dim=1)  # [rows, 24] int64

    in_range = (hashes >= vocab_start_idx) & (hashes < vocab_end_idx)
    local_vocab = max(1, int(weight_fp8.shape[0]))
    local_r = (hashes - vocab_start_idx).clamp(0, local_vocab - 1).reshape(-1)

    w_u8 = weight_fp8.index_select(0, local_r)  # [rows * 24, 256]
    s_u8 = scale_u8.index_select(0, local_r)  # [rows * 24, 8]
    code_bf16 = (
        _get_int8_lut(device).to(torch.bfloat16)
        if code_is_int8
        else _get_e4m3_lut(device).to(torch.bfloat16)
    )
    ue8m0_bf16 = _get_ue8m0_lut(device).to(torch.bfloat16)
    w_b = code_bf16.index_select(0, w_u8.reshape(-1).to(torch.int64)).view(rows, 24, 8, 32)
    s_b = ue8m0_bf16.index_select(0, s_u8.reshape(-1).to(torch.int64)).view(rows, 24, 8, 1)
    mask_b = in_range.to(torch.bfloat16).view(rows, 24, 1, 1)
    values = (w_b * s_b * mask_b).reshape(rows, 6144)
    if pad_map is None:
        out[:rows].copy_(values)
        out[rows:].zero_()
    else:
        out.zero_()
        out.index_copy_(0, pad_map.to(device=out.device, dtype=torch.long), values.to(out))
    return out


def engram_gated_residual_npu(
    h_stream: torch.Tensor,
    kv_proj: torch.Tensor,
    qk_prod_f32: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
    rotation_block_f32: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place Engram V2 gated residual update on 4-stream `h_stream` (`[rows, 4, H]`)."""
    rows, _hc, hidden = h_stream.shape
    if (
        h_stream.device.type == "npu"
        and h_stream.dtype == torch.bfloat16
        and kv_proj.dtype == torch.bfloat16
        and qk_prod_f32.dtype == torch.float32
        and h_stream.ndim == 3
        and h_stream.shape[1] == 4
        and hidden <= 5120
        and hidden % 64 == 0
        and kv_proj.shape == (rows, 5 * hidden)
        and qk_prod_f32.shape == (4, hidden)
        and h_stream.is_contiguous()
        and rotation_block_f32 is None
    ):
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_engram_gated_residual():
            kv_c = kv_proj if kv_proj.is_contiguous() else kv_proj.contiguous()
            qk_c = qk_prod_f32 if qk_prod_f32.is_contiguous() else qk_prod_f32.contiguous()
            return ext.engram_gated_residual(
                h_stream,
                None,
                kv_c,
                qk_c,
                norm_eps=norm_eps,
            )
    key_f32 = kv_proj[:, : 4 * hidden].float().view(rows, 4, hidden)
    val_f32 = kv_proj[:, 4 * hidden :].float().unsqueeze(1)
    h_f32 = h_stream.float()
    orig_f32 = h_f32
    if rotation_block_f32 is not None:
        bsz = int(rotation_block_f32.shape[0])
        orig_f32 = torch.mm(h_f32.reshape(-1, bsz), rotation_block_f32.t()).view_as(h_f32)
    rstd = torch.rsqrt(orig_f32.square().mean(-1) + norm_eps) * torch.rsqrt(
        key_f32.square().mean(-1) + norm_eps
    )
    dot = (orig_f32 * qk_prod_f32.unsqueeze(0) * key_f32).sum(-1) * rstd * (float(hidden) ** -0.5)
    sign = torch.where(dot >= 0.0, torch.ones_like(dot), -torch.ones_like(dot))
    gate = torch.sigmoid(sign * dot.abs().clamp_min(1.0e-6).sqrt())
    h_stream.copy_((h_f32 + gate.unsqueeze(-1) * val_f32).to(h_stream.dtype))
    return h_stream


def dsv41_router_topk(
    x_norm: torch.Tensor,
    gate_weight_f32: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1-Flash MoE router (`sqrt(softplus(logits))` + bias-corrected top-k, FP32)."""
    use_vl_bias = gate_bias_vl is not None and is_image_mask is not None
    if x_norm.device.type == "npu":
        gw_bf16 = (
            gate_weight_f32
            if gate_weight_f32.dtype == torch.bfloat16
            else gate_weight_f32.to(torch.bfloat16)
        )
        logits_bf16 = (
            dense_bf16_gemm(x_norm, gw_bf16)
            if gw_bf16.shape[0] == x_norm.shape[1]
            else dense_bf16_gemm(x_norm, gw_bf16.t())
        )
        num_e = int(logits_bf16.shape[1])
        if (not use_vl_bias) and num_e % 64 == 0 and num_e <= 512 and top_k <= 16:
            ext = get_ascend_ops_extension()
            if ext is not None and hasattr(ext._lib, "xengine_launch_router_topk_bf16"):
                topk_w = torch.empty(
                    (logits_bf16.shape[0], top_k),
                    dtype=torch.float32,
                    device=x_norm.device,
                )
                topk_ids = torch.empty(
                    (logits_bf16.shape[0], top_k),
                    dtype=torch.int32,
                    device=x_norm.device,
                )
                return ext.router_topk_bf16(
                    logits_bf16,
                    gate_bias_f32,
                    topk_w,
                    topk_ids,
                    route_scale=route_scale,
                )
        if (
            not use_vl_bias
            and logits_bf16.dtype == torch.bfloat16
            and logits_bf16.is_contiguous()
            and gate_bias_f32.dtype == torch.float32
            and gate_bias_f32.is_contiguous()
            and 0 < num_e <= 512
            and 0 < top_k <= min(16, num_e)
            and int(logits_bf16.shape[0]) <= 256
        ):
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_dsv41_router_topk,
            )

            if is_triton_mhc_available():
                return triton_dsv41_router_topk(
                    logits_bf16,
                    gate_bias_f32,
                    top_k=top_k,
                    route_scale=route_scale,
                )
        logits = logits_bf16.float()
    else:
        logits = torch.matmul(x_norm.float(), gate_weight_f32.t())
    scores = torch.sqrt(F.softplus(logits, beta=1.0, threshold=20.0))
    if use_vl_bias:
        assert gate_bias_vl is not None and is_image_mask is not None
        row_bias = torch.where(
            is_image_mask.unsqueeze(1),
            gate_bias_vl.unsqueeze(0),
            gate_bias_f32.unsqueeze(0),
        )
        biased = scores + row_bias
    else:
        biased = scores + gate_bias_f32.unsqueeze(0)
    _, topk_ids = torch.topk(biased, k=top_k, dim=-1, largest=True, sorted=False)
    topk_w = torch.gather(scores, 1, topk_ids)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1.0e-20)) * route_scale
    return topk_w, topk_ids.to(torch.int32)


def dsv41_router_topk_pack_mxfp8(
    x_norm: torch.Tensor,
    gate_weight_f32: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    valid_rows: int | None = None,
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused DeepSeek-V4.1 router GEMM + dynamic MXFP8 quant + 1-pass Triton Top-K & 32B pack."""
    import torch_npu

    from xengine_worker.kernels_ascend.triton_mhc import (
        is_triton_mhc_available,
        triton_dsv41_router_topk_pack_mxfp8,
        triton_pack_mxfp8_router,
    )

    rows = int(x_norm.shape[0])
    if rows <= 0:
        return packed_out
    gw_bf16 = (
        gate_weight_f32
        if gate_weight_f32.dtype == torch.bfloat16
        else gate_weight_f32.to(torch.bfloat16)
    )
    logits_bf16 = (
        dense_bf16_gemm(x_norm, gw_bf16)
        if gw_bf16.shape[0] == x_norm.shape[1]
        else dense_bf16_gemm(x_norm, gw_bf16.t())
    )
    num_e = int(logits_bf16.shape[1])
    loc_x_fp8, loc_x_sf = torch_npu.npu_dynamic_mx_quant(x_norm, dst_type=torch.float8_e4m3fn)
    use_vl_bias = gate_bias_vl is not None and is_image_mask is not None
    if (
        is_triton_mhc_available()
        and logits_bf16.dtype == torch.bfloat16
        and gate_bias_f32.dtype == torch.float32
        and (not use_vl_bias or (gate_bias_vl is not None and gate_bias_vl.dtype == torch.float32))
        and 0 < num_e <= 512
        and 0 < top_k <= min(16, num_e)
    ):
        return triton_dsv41_router_topk_pack_mxfp8(
            logits_bf16,
            gate_bias_f32,
            loc_x_fp8,
            loc_x_sf,
            packed_out,
            top_k=top_k,
            route_scale=route_scale,
            valid_rows=valid_rows,
            gate_bias_vl_f32=gate_bias_vl if use_vl_bias else None,
            is_image_mask=is_image_mask if use_vl_bias else None,
        )
    topk_w, topk_ids = dsv41_router_topk(
        x_norm,
        gate_weight_f32,
        gate_bias_f32,
        top_k=top_k,
        route_scale=route_scale,
        gate_bias_vl=gate_bias_vl if use_vl_bias else None,
        is_image_mask=is_image_mask if use_vl_bias else None,
    )
    if valid_rows is not None and valid_rows < rows:
        if valid_rows <= 0:
            topk_w.zero_()
            topk_ids.fill_(-1)
        else:
            topk_w[valid_rows:].zero_()
            topk_ids[valid_rows:].fill_(-1)
    return triton_pack_mxfp8_router(loc_x_fp8, loc_x_sf, topk_ids, topk_w, packed_out)


def dsv41_swiglu_limited(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """SwiGLU with DeepSeek-V4.1 clamping (`gate <= limit`, `-limit <= up <= limit`)."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.swiglu_limited == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if gate_up.device.type == "npu":
        if use_standalone and gate_up.dtype == torch.bfloat16:
            ext = get_ascend_ops_extension()
            if ext is not None and ext.has_swiglu_limited_bf16():
                gu_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
                out_shape = (*gu_c.shape[:-1], int(gu_c.shape[-1]) // 2)
                out = torch.empty(out_shape, dtype=torch.bfloat16, device=gu_c.device)
                return ext.swiglu_limited_bf16(gu_c, out, limit=float(swiglu_limit))
        if swiglu_limit > 0.0 and (
            dispatch.swiglu_limited == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu)
        ):
            import torch_npu

            if hasattr(torch_npu, "npu_clipped_swiglu"):
                return torch_npu.npu_clipped_swiglu(
                    gate_up,
                    dim=-1,
                    alpha=1.0,
                    limit=float(swiglu_limit),
                    bias=0.0,
                    interleaved=False,
                )
    gate, up = gate_up.chunk(2, dim=-1)
    if swiglu_limit > 0.0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(gate) * up


def dsv41_moe_forward(
    x_norm: torch.Tensor,
    *,
    gate_weight_f32: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    shared_w13_bf16: torch.Tensor,
    shared_w2_bf16: torch.Tensor,
    experts_w13_bf16: torch.Tensor | None,
    experts_w2_bf16: torch.Tensor | None,
    experts_w13_packed: torch.Tensor | None = None,
    experts_w13_scale: torch.Tensor | None = None,
    experts_w2_packed: torch.Tensor | None = None,
    experts_w2_scale: torch.Tensor | None = None,
    experts_w13_i8: torch.Tensor | None = None,
    experts_w13_i8_scale: torch.Tensor | None = None,
    experts_w13_i8_scale_f32: torch.Tensor | None = None,
    experts_w13_i8_offset: torch.Tensor | None = None,
    experts_w2_i8: torch.Tensor | None = None,
    experts_w2_i8_scale: torch.Tensor | None = None,
    experts_w2_i8_offset: torch.Tensor | None = None,
    experts_w13_mxfp4_nz: torch.Tensor | None = None,
    experts_w13_mxfp4_sf: torch.Tensor | None = None,
    experts_w2_mxfp4_nz: torch.Tensor | None = None,
    experts_w2_mxfp4_sf: torch.Tensor | None = None,
    top_k: int,
    route_scale: float,
    swiglu_limit: float = 10.0,
    out: torch.Tensor,
    moe_backend: str = "auto",
    expert_start_id: int = 0,
    expert_end_id: int = 0,
    run_shared: bool = True,
    y_pad_buf: torch.Tensor | None = None,
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
    pre_mxfp8_packed: torch.Tensor | None = None,
    pre_x_fp8: torch.Tensor | None = None,
    pre_x_sf: torch.Tensor | None = None,
    pre_topk_ids: torch.Tensor | None = None,
    pre_topk_w: torch.Tensor | None = None,
    hier_tp4_dp2: bool = False,
) -> torch.Tensor:
    """Sparse MoE forward on Ascend 910C (shared expert + routed experts).

    Zero `.item()` / `.cpu()` / AiCPU fallback; fully NPUGraph-capturable!
    Uses `torch_npu.npu_grouped_matmul` when `experts_w13_bf16` is resident in HBM
    (EP=8/16 or BF16 mode), or gathers active MXFP4 experts on-device when packed.
    """
    rows, hidden = x_norm.shape
    if pre_topk_ids is not None and pre_topk_w is not None:
        topk_w, topk_ids = pre_topk_w, pre_topk_ids
    else:
        topk_w, topk_ids = dsv41_router_topk(
            x_norm,
            gate_weight_f32,
            gate_bias_f32,
            top_k=top_k,
            route_scale=route_scale,
            gate_bias_vl=gate_bias_vl,
            is_image_mask=is_image_mask,
        )

    use_gmm_mxfp4_fast = (
        experts_w13_mxfp4_nz is not None
        and experts_w13_mxfp4_sf is not None
        and experts_w2_mxfp4_nz is not None
        and experts_w2_mxfp4_sf is not None
        and x_norm.device.type == "npu"
    )
    # Shared expert (dense Cube GEMM; on EP > 1 only ep_rank == 0 adds it once)
    if run_shared:
        shared_gu = (
            torch.mm(x_norm, shared_w13_bf16)
            if shared_w13_bf16.shape[0] == hidden
            else torch.matmul(x_norm, shared_w13_bf16.t())
        )
        shared_inter = dsv41_swiglu_limited(shared_gu, swiglu_limit=swiglu_limit)
        acc = (
            torch.mm(shared_inter, shared_w2_bf16)
            if shared_w2_bf16.shape[1] == hidden
            else torch.matmul(shared_inter, shared_w2_bf16.t())
        ).float()
    elif not use_gmm_mxfp4_fast:
        acc = torch.zeros((rows, hidden), dtype=torch.float32, device=x_norm.device)
    else:
        acc = None

    use_ep_slice = expert_end_id > expert_start_id
    if use_ep_slice and not use_gmm_mxfp4_fast:
        local_mask = (topk_ids >= expert_start_id) & (topk_ids < expert_end_id)
        local_topk_ids = torch.where(
            local_mask, topk_ids - expert_start_id, torch.full_like(topk_ids, -1)
        )
        local_topk_w = torch.where(local_mask, topk_w, torch.zeros_like(topk_w))
    else:
        local_mask = None
        local_topk_ids = topk_ids
        local_topk_w = topk_w

    # Fast path -1: Native Ascend 950 W4A8-MXFP4 Hardware Cube npu_grouped_matmul.
    # Keeps checkpoint MXFP4 weights directly in FRACTAL_NZ (~2x less HBM & bandwidth vs W8A8)
    # and runs on any multi-NPU interconnect topology (including dual-socket 2x4 UB + SYS).
    if use_gmm_mxfp4_fast:
        import torch_npu

        n_total_exp = int(gate_bias_f32.shape[0])
        ep_lo = int(expert_start_id) if use_ep_slice else 0
        ep_hi = int(expert_end_id) if use_ep_slice else n_total_exp
        if pre_x_fp8 is not None and pre_x_sf is not None:
            sf_3d = pre_x_sf if pre_x_sf.ndim == 3 else pre_x_sf.view(rows, hidden // 64, 2)
            x_fp8, expanded_row_idx, group_list, x_sf = torch_npu.npu_moe_init_routing_v2(
                pre_x_fp8,
                topk_ids,
                scale=sf_3d,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
                x_dtype=torch.float8_e4m3fn,
            )
        elif pre_mxfp8_packed is not None:
            expanded_packed, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                pre_mxfp8_packed,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )
            m_ex = int(expanded_packed.shape[0])
            from xengine_worker.ascend_config import is_mxfp8_triton_aligned
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_split_mxfp8_expanded,
            )

            if (
                is_triton_mhc_available()
                and is_mxfp8_triton_aligned(hidden)
                and expanded_packed.is_contiguous()
            ):
                x_fp8, x_sf = triton_split_mxfp8_expanded(
                    expanded_packed,
                    hidden=hidden,
                )
            else:
                x_fp8 = expanded_packed[:, :hidden].contiguous().view(torch.float8_e4m3fn)
                x_sf = (
                    expanded_packed[:, hidden:]
                    .contiguous()
                    .view(m_ex, hidden // 64, 2)
                    .view(torch.float8_e8m0fnu)
                )
        elif hasattr(torch_npu, "float8_e8m0fnu") and (hidden % 64) == 0:
            x_fp8_in, x_sf_in = torch_npu.npu_dynamic_mx_quant(x_norm, dst_type=torch.float8_e4m3fn)
            x_fp8, expanded_row_idx, group_list, x_sf = torch_npu.npu_moe_init_routing_v2(
                x_fp8_in,
                topk_ids,
                scale=x_sf_in,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
                x_dtype=torch.float8_e4m3fn,
            )
        else:
            expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )
            x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(expanded_x, dst_type=torch.float8_e4m3fn)
        gu = torch_npu.npu_grouped_matmul(
            x=[x_fp8],
            weight=[experts_w13_mxfp4_nz],
            scale=None,
            antiquant_scale=[experts_w13_mxfp4_sf],
            scale_dtype=None,
            per_token_scale=[x_sf],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=1,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=x_norm.dtype,
        )[0]
        if swiglu_limit > 0.0 and hasattr(torch_npu, "npu_swiglu_mx_quant"):
            inter_fp8, inter_sf = torch_npu.npu_swiglu_mx_quant(
                gu,
                group_index=group_list,
                group_mode=0,
                activate_dim=-1,
                activate_left=True,
                swiglu_mode=2,
                clamp_limit=float(swiglu_limit),
                glu_alpha=1.0,
                glu_bias=0.0,
                dst_type=torch.float8_e4m3fn,
            )
        else:
            inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
            inter_fp8, inter_sf = torch_npu.npu_dynamic_mx_quant(
                inter, dst_type=torch.float8_e4m3fn
            )
        y_sorted = torch_npu.npu_grouped_matmul(
            x=[inter_fp8],
            weight=[experts_w2_mxfp4_nz],
            scale=None,
            antiquant_scale=[experts_w2_mxfp4_sf],
            scale_dtype=None,
            per_token_scale=[inter_sf],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=1,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=x_norm.dtype,
        )[0]
        if use_ep_slice:
            if (
                not run_shared
                and y_sorted.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and (hidden % 1024) == 0
                and y_sorted.is_contiguous()
                and expanded_row_idx.is_contiguous()
                and topk_w.is_contiguous()
                and out.is_contiguous()
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_moe_unpermute_ep,
                )

                if is_triton_mhc_available():
                    triton_moe_unpermute_ep(
                        y_sorted,
                        expanded_row_idx,
                        topk_w,
                        out,
                        hier_tp4_dp2=hier_tp4_dp2,
                    )
                    return out
            local_mask = (topk_ids >= expert_start_id) & (topk_ids < expert_end_id)
            local_topk_w = torch.where(local_mask, topk_w, torch.zeros_like(topk_w))
            n_act = rows * top_k
            if y_pad_buf is not None and int(y_pad_buf.shape[0]) >= n_act + 1:
                y_pad = y_pad_buf[: n_act + 1]
                y_pad[:n_act].copy_(y_sorted)
                y_pad[n_act:].zero_()
            else:
                zero_row = torch.zeros((1, hidden), dtype=y_sorted.dtype, device=y_sorted.device)
                y_pad = torch.cat((y_sorted, zero_row), dim=0)
            safe_eri = torch.where(expanded_row_idx >= 0, expanded_row_idx, n_act)
            y_sel = y_pad.index_select(0, safe_eri.to(torch.int64)).view(rows, top_k, hidden)
            if rows >= 64:
                y_routed = torch.bmm(local_topk_w.to(x_norm.dtype).unsqueeze(1), y_sel).squeeze(1)
            else:
                y_routed = (
                    (y_sel.float() * local_topk_w.float().unsqueeze(-1)).sum(dim=1).to(x_norm.dtype)
                )
        else:
            y_routed = torch_npu.npu_moe_token_unpermute(
                y_sorted,
                expanded_row_idx,
                probs=topk_w.to(x_norm.dtype),
            )
        if run_shared:
            torch.add(acc.to(x_norm.dtype), y_routed, out=out)
        elif hier_tp4_dp2:
            e_q = ((rows // 2) * hidden) // 4
            out.copy_(y_routed.view(2, 4, e_q).transpose(0, 1).contiguous().view(rows, hidden))
        else:
            out.copy_(y_routed)
        return out

    # Fast path 0: Native CANN W8A16 Hardware Cube npu_grouped_matmul (16-die EP=16 / EP=2!)
    # Uses npu_moe_init_routing_v2(active_expert_range=[lo, hi]) + W8A16 Cube GMM + safe unpermute.
    bf16_ep = (
        use_ep_slice
        and experts_w13_bf16 is not None
        and experts_w2_bf16 is not None
        and x_norm.device.type == "npu"
    )
    if bf16_ep or (
        experts_w13_i8 is not None
        and experts_w13_i8_scale is not None
        and experts_w13_i8_offset is not None
        and experts_w2_i8 is not None
        and experts_w2_i8_scale is not None
        and experts_w2_i8_offset is not None
        and x_norm.device.type == "npu"
    ):
        import torch_npu

        n_total_exp = int(gate_bias_f32.shape[0])
        ep_lo = int(expert_start_id) if use_ep_slice else 0
        ep_hi = int(expert_end_id) if use_ep_slice else n_total_exp
        # Use W8A8 dynamic per-token quant INT8 Cube GMM for all rows >= 4:
        # beats W8A16 at every batch size >= 4 (e.g. 9.90->6.13ms at rows=4,
        # 33.69->28.60ms at rows=32) and avoids the CANN 9.0.1 W8A16 6x perf cliff
        # at active_num >= 2048. Fused quant_mode=1 in npu_moe_init_routing_v2
        # eliminates the separate input npu_dynamic_quant kernel (cos_sim=0.99999).
        use_w8a8 = (rows >= 4 or experts_w13_i8_scale_f32 is not None) and hasattr(
            torch_npu, "npu_dynamic_quant"
        )
        if bf16_ep:
            expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=0,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )

            def grouped(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return torch_npu.npu_grouped_matmul(
                    [x],
                    [w.transpose(1, 2)],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                )[0]

            gu = grouped(expanded_x, experts_w13_bf16)
            inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
            y_sorted = grouped(inter, experts_w2_bf16)
        elif use_w8a8:
            x_i8, expanded_row_idx, group_list, x_sc = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=0,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=1,
                row_idx_type=0,
            )
            if experts_w13_i8_scale_f32 is not None and hasattr(
                torch_npu, "npu_grouped_matmul_swiglu_quant"
            ):
                inter_i8, inter_sc, _ = torch_npu.npu_grouped_matmul_swiglu_quant(
                    x_i8,
                    experts_w13_i8,
                    group_list,
                    experts_w13_i8_scale_f32,
                    x_sc,
                )
            else:
                gu = torch_npu.npu_grouped_matmul(
                    [x_i8],
                    [experts_w13_i8],
                    scale=[experts_w13_i8_scale],
                    per_token_scale=[x_sc],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                    output_dtype=x_norm.dtype,
                )[0]
                inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
                inter_i8, inter_sc = torch_npu.npu_dynamic_quant(inter)
            y_sorted = torch_npu.npu_grouped_matmul(
                [inter_i8],
                [experts_w2_i8],
                scale=[experts_w2_i8_scale],
                per_token_scale=[inter_sc],
                group_list=group_list,
                split_item=3,
                group_type=0,
                group_list_type=0,
                output_dtype=x_norm.dtype,
            )[0]
        else:
            expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=0,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )
            gu = torch_npu.npu_grouped_matmul(
                [expanded_x],
                [experts_w13_i8],
                antiquant_scale=[experts_w13_i8_scale],
                antiquant_offset=[experts_w13_i8_offset],
                group_list=group_list,
                split_item=3,
                group_type=0,
                group_list_type=0,
            )[0]
            inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
            y_sorted = torch_npu.npu_grouped_matmul(
                [inter],
                [experts_w2_i8],
                antiquant_scale=[experts_w2_i8_scale],
                antiquant_offset=[experts_w2_i8_offset],
                group_list=group_list,
                split_item=3,
                group_type=0,
                group_list_type=0,
            )[0]
        if use_ep_slice:
            if (
                not run_shared
                and y_sorted.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and (hidden % 1024) == 0
                and y_sorted.is_contiguous()
                and expanded_row_idx.is_contiguous()
                and topk_w.is_contiguous()
                and out.is_contiguous()
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_moe_unpermute_ep,
                )

                if is_triton_mhc_available():
                    triton_moe_unpermute_ep(
                        y_sorted,
                        expanded_row_idx,
                        topk_w,
                        out,
                        hier_tp4_dp2=hier_tp4_dp2,
                    )
                    return out
            local_mask = (topk_ids >= expert_start_id) & (topk_ids < expert_end_id)
            local_topk_w = torch.where(local_mask, topk_w, torch.zeros_like(topk_w))
            # Append a single zero row at index `rows * top_k` and map `-1` sentinel
            # indices to it so native `npu_moe_token_unpermute` is 100% immune to
            # out-of-bounds reads and `0.0 * NaN` (even when 0 local experts match),
            # 100% NPUGraph-safe, and 6.8x faster than index_select + where + sum.
            n_act = rows * top_k
            if y_pad_buf is not None and int(y_pad_buf.shape[0]) >= n_act + 1:
                y_pad = y_pad_buf[: n_act + 1]
                y_pad[:n_act].copy_(y_sorted)
                y_pad[n_act:].zero_()
            else:
                zero_row = torch.zeros((1, hidden), dtype=y_sorted.dtype, device=y_sorted.device)
                y_pad = torch.cat((y_sorted, zero_row), dim=0)
            # On Ascend 950PR (`dav_3510`), `npu_moe_token_unpermute` produces NaN
            # when multiple `-1` sentinels alias the appended zero row `n_act`.
            # Use exact `index_select + mul + sum` (100% NPUGraph-safe and zero-NaN).
            safe_eri = torch.where(expanded_row_idx >= 0, expanded_row_idx, n_act)
            y_sel = y_pad.index_select(0, safe_eri.to(torch.int64)).view(rows, top_k, hidden)
            if rows >= 64:
                y_routed = torch.bmm(local_topk_w.to(x_norm.dtype).unsqueeze(1), y_sel).squeeze(1)
            else:
                y_routed = (
                    (y_sel.float() * local_topk_w.float().unsqueeze(-1)).sum(dim=1).to(x_norm.dtype)
                )
            if run_shared:
                torch.add(acc.to(x_norm.dtype), y_routed, out=out)
            else:
                out.copy_(y_routed)
        else:
            y_routed = torch_npu.npu_moe_token_unpermute(
                y_sorted,
                expanded_row_idx,
                probs=topk_w.to(x_norm.dtype),
            )
            if run_shared:
                torch.add(acc.to(x_norm.dtype), y_routed, out=out)
            else:
                out.copy_(y_routed)
        return out

    flat_ids = local_topk_ids.reshape(-1).to(torch.int64)  # [rows * top_k]
    safe_flat_ids = flat_ids.clamp(min=0)
    x_rep = x_norm.unsqueeze(1).expand(rows, top_k, hidden).reshape(rows * top_k, 1, hidden)

    if experts_w13_bf16 is not None and experts_w2_bf16 is not None:
        # Use torch_npu.npu_grouped_matmul for ALL batch sizes (B >= 1):
        # zero index_select weight copies, 100% AI Core sort (float32), NPUGraph-safe!
        if moe_backend in ("auto", "grouped_matmul") and x_norm.device.type == "npu":
            with suppress(Exception):
                import torch_npu

                n_exp = experts_w13_bf16.shape[0]
                w13_t = (
                    experts_w13_bf16
                    if experts_w13_bf16.shape[1] == hidden
                    else experts_w13_bf16.transpose(1, 2)
                )
                w2_t = (
                    experts_w2_bf16
                    if experts_w2_bf16.shape[2] == hidden
                    else experts_w2_bf16.transpose(1, 2)
                )
                if hasattr(torch_npu, "npu_moe_init_routing_v2") and hasattr(
                    torch_npu, "npu_moe_token_unpermute"
                ):
                    expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                        x_norm,
                        topk_ids,
                        active_num=rows * top_k,
                        expert_capacity=0,
                        expert_num=n_exp,
                        drop_pad_mode=0,
                        expert_tokens_num_type=0,
                        expert_tokens_num_flag=True,
                        active_expert_range=[0, n_exp],
                        quant_mode=-1,
                        row_idx_type=0,
                    )
                    gu = torch_npu.npu_grouped_matmul(
                        [expanded_x],
                        [w13_t],
                        group_list=group_list,
                        split_item=3,
                        group_type=0,
                        group_list_type=0,
                    )[0]
                    inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
                    y_sorted = torch_npu.npu_grouped_matmul(
                        [inter],
                        [w2_t],
                        group_list=group_list,
                        split_item=3,
                        group_type=0,
                        group_list_type=0,
                    )[0]
                    y_routed = torch_npu.npu_moe_token_unpermute(
                        y_sorted,
                        expanded_row_idx,
                        probs=topk_w.to(x_norm.dtype),
                    )
                    out.copy_((acc + y_routed.float()).to(x_norm.dtype))
                    return out

                # Fallback AI-Core routing if npu_moe_init_routing_v2 is unavailable
                order = torch.argsort(flat_ids.to(torch.float32))
                sorted_ids = flat_ids.index_select(0, order)
                sorted_x = x_norm.index_select(0, order // top_k)
                sorted_w = topk_w.reshape(-1).index_select(0, order)

                counts = torch.zeros(n_exp, dtype=torch.int32, device=x_norm.device)
                ones = torch.ones_like(sorted_ids, dtype=torch.int32)
                counts.scatter_add_(0, sorted_ids, ones)
                group_list = torch.cumsum(counts.to(torch.int64), dim=0)

                gu = torch_npu.npu_grouped_matmul(
                    [sorted_x],
                    [w13_t],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                )[0]
                inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
                y_sorted = torch_npu.npu_grouped_matmul(
                    [inter],
                    [w2_t],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                )[0]
                y_weighted = (y_sorted.float() * sorted_w.unsqueeze(-1)).to(torch.float32)
                tok_idx = (order // top_k).unsqueeze(-1).expand(-1, hidden)
                acc.scatter_add_(0, tok_idx, y_weighted)
                out.copy_(acc.to(x_norm.dtype))
                return out

        w13_sel = experts_w13_bf16.index_select(0, flat_ids)  # [M*K, 2*I, H]
        w2_sel = experts_w2_bf16.index_select(0, flat_ids)  # [M*K, H, I]
    else:
        assert (
            experts_w13_packed is not None
            and experts_w13_scale is not None
            and experts_w2_packed is not None
            and experts_w2_scale is not None
        )
        ext = get_ascend_ops_extension() if x_norm.device.type == "npu" else None
        num_sel = int(flat_ids.shape[0])
        if (
            ext is not None
            and num_sel <= 512
            and experts_w13_packed.shape[2] * 2 <= 5120
            and experts_w2_packed.shape[2] * 2 <= 5120
        ):
            eids_i32 = local_topk_ids.reshape(-1).to(torch.int32)
            w13_sel = torch.empty(
                (num_sel, experts_w13_packed.shape[1], experts_w13_packed.shape[2] * 2),
                dtype=torch.bfloat16,
                device=x_norm.device,
            )
            w2_sel = torch.empty(
                (num_sel, experts_w2_packed.shape[1], experts_w2_packed.shape[2] * 2),
                dtype=torch.bfloat16,
                device=x_norm.device,
            )
            ext.mxfp4_gather_dequant(experts_w13_packed, experts_w13_scale, eids_i32, w13_sel)
            ext.mxfp4_gather_dequant(experts_w2_packed, experts_w2_scale, eids_i32, w2_sel)
        else:
            w13_sel = dequant_mxfp4_to_bf16(
                experts_w13_packed.index_select(0, safe_flat_ids),
                experts_w13_scale.index_select(0, safe_flat_ids),
            )
            w2_sel = dequant_mxfp4_to_bf16(
                experts_w2_packed.index_select(0, safe_flat_ids),
                experts_w2_scale.index_select(0, safe_flat_ids),
            )

    gu = torch.bmm(x_rep, w13_sel.transpose(1, 2)).squeeze(1)
    inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit).unsqueeze(1)
    y = torch.bmm(inter, w2_sel.transpose(1, 2)).squeeze(1)
    y_3d = y.view(rows, top_k, hidden).float()
    if local_mask is not None:
        # Zero remote-expert slots before weighting so uninitialized skipped buffers never leak NaN
        y_3d = torch.where(local_mask.unsqueeze(-1), y_3d, torch.zeros_like(y_3d))
    y_3d = y_3d * local_topk_w.unsqueeze(-1)
    acc = acc + y_3d.sum(dim=1)
    out.copy_(acc.to(x_norm.dtype))
    return out


def pack_cube_w8a8_nz(w_nk_i8: torch.Tensor) -> torch.Tensor:
    """Repack `[E, N, K]` int8 weights into L0A zZ tiles for `dsv41_cube_w8a8_gmm` / `qwen4_mix_w8a8_moe`.

    Uses `KT=256` (`K1=8`, 64 KB tiles) when `K % 256 == 0`, or `KT=128` (`K1=4`, 32 KB tiles)
    when `K % 128 == 0` (e.g., `I=640`). Output layout:
    `[E, N // 256, K // KT, 4(sub), 4(M1), KT // 32(K1), 16(M0), 32(K0)]` int8.
    """
    e, n, k = (int(w_nk_i8.shape[0]), int(w_nk_i8.shape[1]), int(w_nk_i8.shape[2]))
    if n % 256 != 0 or k % 128 != 0:
        raise ValueError(
            f"pack_cube_w8a8_nz requires N % 256 == 0 and K % 128 == 0, got ({n}, {k})"
        )
    kt = 256 if (k % 256 == 0) else 128
    k1 = kt // 32
    return (
        w_nk_i8.contiguous()
        .view(e, n // 256, 4, 4, 16, k // kt, k1, 32)
        .permute(0, 1, 5, 2, 3, 6, 4, 7)
        .contiguous()
    )


def quant_per_row_mse_s4(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row clipped + 1-step LS refined signed INT4 (`[-8, 7]`) quantization.

    Accepts `[..., K]` float32 tensor and returns `(q_i8_in_neg8_to_7, scale_f32)`.
    Uses 0.68x absmax initial clip followed by closed-form least-squares scale
    refinement (`(w*q).sum / (q*q).sum`), achieving ~0.992 MoE cosine at 1-pass speed.
    """
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    sc = (amax * 0.68) / 7.0
    q = torch.round(w_f32 / sc).clamp(-8.0, 7.0)
    num = (w_f32 * q).sum(dim=-1, keepdim=True)
    den = (q * q).sum(dim=-1, keepdim=True).clamp_min(1.0)
    best_sc = (num / den).clamp_min(1e-12)
    q_i8 = torch.round(w_f32 / best_sc).clamp(-8.0, 7.0).to(torch.int8)
    return q_i8, best_sc.squeeze(-1)


def pack_cube_w4a8_nz(w_nk_i4: torch.Tensor) -> torch.Tensor:
    """Repack `[E, N, K]` int8 values in `[-8, 7]` into 32 KB 4-bit L0A tiles for `dsv41_mix_w4a8_moe`.

    Output layout: `[E, N // 256, K // 256, 16(M1), 4(K1), 16(M0), 32(K0/2)]` int8
    (exact 2x byte reduction vs W8A8; low nibble = even k, high nibble = odd k).
    """
    e, n, k = (int(w_nk_i4.shape[0]), int(w_nk_i4.shape[1]), int(w_nk_i4.shape[2]))
    if n % 256 != 0 or k % 256 != 0:
        raise ValueError(f"pack_cube_w4a8_nz requires N, K divisible by 256, got ({n}, {k})")
    w = (
        w_nk_i4.contiguous()
        .view(e, n // 256, 16, 16, k // 256, 4, 64)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .contiguous()
    )
    u = (w.to(torch.int32) & 0xF).to(torch.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).view(torch.int8)
    return packed.contiguous()


def pack_mega_moe_w4a8_expert(
    q_nk_i4: torch.Tensor, scale_n_f32: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack one `[N, K]` signed INT4 (`[-8, 7]`) expert matrix for CANN A3 `MegaMoe` W4A8.

    Atlas A3 (`arch22`) `MegaMoe` splits dynamic per-token INT8 activations via
    `x_i8 = 16 * x_hi + x_lo + 8` (`x_hi, x_lo in [-8, 7]`) and accumulates `l1_bias` /
    `l2_bias` scaled by per-token `x_scale`. Passing `bias[n] = 8.0 * sum_k(W_q[k, n]) * s_w[n]`
    cancels the `+8` bit-split offset identically. `FRACTAL_NZ` (`ACL_FORMAT_FRACTAL_NZ=29`)
    must be applied on `[K, N]` `int32` BEFORE `npu_convert_weight_to_int4pack`.
    """
    import torch_npu

    q_kn_i32 = q_nk_i4.to(torch.int32).t().contiguous()
    sc_f32 = scale_n_f32.to(torch.float32).contiguous()
    bias_f32 = (8.0 * q_kn_i32.float().sum(dim=0) * sc_f32).contiguous()
    w_packed = torch_npu.npu_convert_weight_to_int4pack(cast_weight_nz(q_kn_i32, enable=True))
    sc_i64 = sc_f32.view(torch.int32).to(torch.int64).contiguous()
    return w_packed, sc_i64, bias_f32


def pack_mega_moe_mxfp4_expert(
    w_packed_u8: torch.Tensor, scale_u8: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack one `[N, K // 2]` MXFP4 weight + `[N, K // 32]` E8M0 scale for Ascend 950 `MegaMoe`.

    Ascend 950 (`arch35`) `aclnnMegaMoe` (`dispatch_quant_mode=4`, `weight_type=296`)
    consumes per-expert `FRACTAL_NZ` packed FP4 weights cast with
    `customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2` and
    paired ND scales shaped `[N, K // 64, 2]` viewed as `torch.float8_e8m0fnu`.
    """
    import torch_npu

    w_nz = torch_npu.npu_format_cast(
        w_packed_u8.contiguous().clone(),
        29,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2,
    )
    n_rows, k_groups = scale_u8.shape
    if k_groups % 2 != 0:
        scale_u8 = torch.nn.functional.pad(scale_u8, (0, 1), mode="constant", value=0)
        k_groups += 1
    sf_e8m0 = (
        scale_u8.reshape(n_rows, k_groups // 2, 2).contiguous().clone().view(torch.float8_e8m0fnu)
    )
    return w_nz, sf_e8m0


def pack_gmm_mxfp4_experts(
    w_packed_u8: torch.Tensor, scale_u8: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `[E, N, K // 2]` MXFP4 weights + `[E, N, K // 32]` E8M0 scales for Ascend 950 GMM.

    Returns `(w_nz_t, sf_e8m0_t)` where `w_nz_t` is `FRACTAL_NZ` (`customize_dtype=fp8_e4m3fn`,
    `input_dtype=float4_e2m1fn_x2`) transposed to `(E, K // 2, N)` and `sf_e8m0_t` is
    paired `float8_e8m0fnu` transposed (non-contiguous view) to `(E, K // 64, N, 2)`.
    """
    import torch_npu

    w_nz = torch_npu.npu_format_cast(
        w_packed_u8.contiguous(),
        29,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2,
    ).transpose(1, 2)
    e_cnt, n_rows, k_groups = scale_u8.shape
    if k_groups % 2 != 0:
        scale_u8 = torch.nn.functional.pad(scale_u8, (0, 1), mode="constant", value=0)
        k_groups += 1
    sf_e8m0 = (
        scale_u8.reshape(e_cnt, n_rows, k_groups // 2, 2)
        .contiguous()
        .view(torch.float8_e8m0fnu)
        .transpose(-3, -2)
    )
    return w_nz, sf_e8m0


def pack_mxfp8_dense_weight(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 weight to Ascend 950 MXFP8 FRACTAL_NZ + paired E8M0 scale.

    Returns `(w_fp8_nz_t, w_sf_t)` ready for `dense_mxfp8_gemm(x, w_fp8_nz_t, w_sf_t)`.
    """
    import torch_npu

    w_fp8, w_sf = torch_npu.npu_dynamic_mx_quant(w_bf16.contiguous(), dst_type=torch.float8_e4m3fn)
    w_fp8_nz_t = torch_npu.npu_format_cast(w_fp8.contiguous(), 29).t()
    w_sf_t = w_sf.transpose(-3, -2) if w_sf.ndim == 3 else w_sf.t()
    return w_fp8_nz_t, w_sf_t


def dense_mxfp8_gemm(
    x_bf16: torch.Tensor,
    w_fp8_nz_t: torch.Tensor,
    w_sf_t: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native Ascend 950 W8A8-MXFP8 dense GEMM (`[M, K] @ [K, N]` -> BF16)."""
    import torch_npu

    x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
        x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous(),
        dst_type=torch.float8_e4m3fn,
    )
    res = torch_npu.npu_quant_matmul(
        x_fp8,
        w_fp8_nz_t,
        w_sf_t,
        pertoken_scale=x_sf,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )
    if out is not None:
        out.copy_(res)
        return out
    return res
