# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Hygon DCU BW1000 (`gfx936` / DTK / HIP / HSW) isolated kernel backend."""

from __future__ import annotations

from xengine_worker.kernels_dcu.dcu_ops import (
    dcu_gdn_recurrent_step,
    dcu_linear_bf16,
    dcu_linear_fp8_block128,
    dcu_linear_mxfp4_block32,
    dcu_moe_forward,
    dcu_paged_gqa_decode,
    dcu_paged_mla_decode,
    dcu_rmsnorm,
    dcu_rope_neox,
    dcu_swiglu,
)
from xengine_worker.kernels_dcu.hip_runtime import (
    DcuDeviceTelemetry,
    DcuHipKernelLibrary,
    get_dcu_kernel_library,
    is_hip_dcu_runtime,
    probe_dcu_environment,
)
from xengine_worker.kernels_dcu.hsw_collectives import HswP2pAllReduce

__all__ = [
    "DcuDeviceTelemetry",
    "DcuHipKernelLibrary",
    "HswP2pAllReduce",
    "dcu_gdn_recurrent_step",
    "dcu_linear_bf16",
    "dcu_linear_fp8_block128",
    "dcu_linear_mxfp4_block32",
    "dcu_moe_forward",
    "dcu_paged_gqa_decode",
    "dcu_paged_mla_decode",
    "dcu_rmsnorm",
    "dcu_rope_neox",
    "dcu_swiglu",
    "get_dcu_kernel_library",
    "is_hip_dcu_runtime",
    "probe_dcu_environment",
]
