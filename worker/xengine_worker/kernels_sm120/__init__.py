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

"""NVIDIA Blackwell RTX (`sm_120`) kernel layer (`flashinfer[b12x]` + Triton + PCIe SHM)."""

from __future__ import annotations

import importlib

SM120_OPERATOR_FAMILIES: tuple[str, ...] = (
    "moe_experts",
    "sparse_attn",
    "mhc_mixes",
    "gdn_recurrent",
    "attn_qkv_o_proj",
    "engram_compressor_indexer",
    "allreduce",
    "lm_head",
)

_SUBMODULES: frozenset[str] = frozenset(
    {
        "certified_lm_head",
        "dsv41_native_ops",
        "hy4_ops",
        "kv_rans_codec",
        "mla_prefill_patch",
        "moe_router",
        "norm_quant",
        "primitives",
        "nvfp4_attn_preprocess",
        "qwen35_ops",
        "qwen4_ops",
        "shm_allreduce",
        "sm_h2d",
        "topk_canon",
        "tree_gdn",
    }
)

__all__ = [
    "SM120_OPERATOR_FAMILIES",
    "certified_lm_head",
    "dsv41_native_ops",
    "hy4_ops",
    "kv_rans_codec",
    "mla_prefill_patch",
    "moe_router",
    "norm_quant",
    "primitives",
    "nvfp4_attn_preprocess",
    "qwen35_ops",
    "qwen4_ops",
    "shm_allreduce",
    "sm_h2d",
    "topk_canon",
    "tree_gdn",
    "watched_sm120_triton_kernels",
]


def watched_sm120_triton_kernels(
    model_type: str | None,
    *,
    require_core: bool = False,
) -> list[tuple[str, object]]:
    """Collect SM120 Triton kernels monitored by `RuntimeLoop` zero-recompilation gate."""
    watched: list[tuple[str, object]] = []
    try:
        from xengine_worker.kernels_sm120.moe_router import dsv41_sqrt_softplus_topk_kernel
        from xengine_worker.kernels_sm120.norm_quant import (
            rmsnorm_quantize_mxfp8_group32_kernel,
        )

        watched.extend(
            [
                ("norm_mxfp8", rmsnorm_quantize_mxfp8_group32_kernel),
                ("router_dsv41", dsv41_sqrt_softplus_topk_kernel),
            ]
        )
    except ModuleNotFoundError:
        if require_core:
            raise

    if model_type and model_type != "deepseek_v41":
        from xengine_worker.kernels_sm120 import qwen35_ops

        watched.extend(
            [
                ("zc_rmsnorm", qwen35_ops._zero_centered_rmsnorm_kernel),
                ("fused_add_zc_rmsnorm", qwen35_ops._fused_add_zero_centered_rmsnorm_kernel),
                ("attn_prologue", qwen35_ops._qwen35_attn_prologue_kernel),
                ("gqa_decode_splitk", qwen35_ops._paged_gqa_decode_splitk_kernel),
                ("gqa_decode_reduce", qwen35_ops._paged_gqa_decode_reduce_gated_kernel),
                ("gqa_prefill", qwen35_ops._paged_gqa_prefill_varlen_gated_kernel),
                ("conv1d_decode", qwen35_ops._causal_conv1d_decode_kernel),
                ("conv1d_prefill", qwen35_ops._causal_conv1d_prefill_varlen_kernel),
                ("gdn_decode", qwen35_ops._gated_delta_decode_kernel),
                ("gdn_prefill", qwen35_ops._gated_delta_prefill_varlen_kernel),
                ("rmsnorm_gated", qwen35_ops._rmsnorm_gated_silu_kernel),
                ("rmsnorm_gated_grouped", qwen35_ops._rmsnorm_gated_grouped_kernel),
                (
                    "moe_router_shared",
                    qwen35_ops._router_softmax256_topk8_and_shared_act_kernel,
                ),
                ("moe_gate_up", qwen35_ops._fused_moe_gate_up_silu_kernel),
                ("moe_down", qwen35_ops._fused_moe_down_kernel),
                ("moe_combine", qwen35_ops._moe_combine_top8_and_shared_kernel),
                ("moe_add_shared_inplace", qwen35_ops._add_shared_expert_inplace_kernel),
                ("moe_gate_up_gemv", qwen35_ops._moe_gate_up_silu_gemv_kernel),
                ("moe_down_combine_gemv", qwen35_ops._moe_down_combine_gemv_kernel),
                ("skinny_linear", qwen35_ops._skinny_linear_kernel),
            ]
        )
        if model_type in {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"}:
            from xengine_worker.kernels_sm120 import qwen4_ops

            watched.extend(
                [
                    ("q4_widen_4x", qwen4_ops._widen_streams_4x_kernel),
                    ("q4_grouped_rmsnorm", qwen4_ops._grouped_zero_centered_rmsnorm_kernel),
                    (
                        "q4_ungrouped_rmsnorm_8192",
                        qwen4_ops._ungrouped_zero_centered_rmsnorm_8192_kernel,
                    ),
                    ("q4_hc_down_silu", qwen4_ops._hc_down_silu_split_kernel),
                    ("q4_hc_up_gate_mean", qwen4_ops._hc_up_gate_mean_kernel),
                    ("q4_hc_combine", qwen4_ops._hc_combine_kernel),
                    (
                        "q4_hc_combine_rmsnorm",
                        qwen4_ops._hc_combine_and_grouped_rmsnorm_kernel,
                    ),
                    ("q4_mtp_fuse_res", qwen4_ops._mtp_fuse_residual_broadcast_kernel),
                    ("q4_ple_lookup_decode", qwen4_ops._ple_ngram_lookup_decode_kernel),
                    ("q4_ple_lookup_varlen", qwen4_ops._ple_ngram_lookup_varlen_kernel),
                    ("q4_ple_mix_decode", qwen4_ops._ple_build_ngram_mix_decode_kernel),
                    ("q4_ple_mix_varlen", qwen4_ops._ple_build_ngram_mix_varlen_kernel),
                    ("q4_ple_gather_mix", qwen4_ops._ple_gather_ngram_from_mix_kernel),
                    ("q4_ple_ssqrt_gate", qwen4_ops._ple_signed_sqrt_gate_kernel),
                    ("q4_ple_conv_decode", qwen4_ops._ple_dilated_conv1d_decode_kernel),
                    ("q4_ple_conv_varlen", qwen4_ops._ple_dilated_conv1d_varlen_kernel),
                    ("q4_copy_idxk_tail", qwen4_ops._copy_slot_idx_k_tail_kernel),
                    ("q4_copy_idxk_tail_batch", qwen4_ops._copy_slot_idx_k_tail_batch_kernel),
                    ("q4_qsa_qkv_prologue", qwen4_ops._qwen4_qsa_qkv_and_idxq_prologue_kernel),
                    ("q4_qsa_idxk_decode", qwen4_ops._qwen4_qsa_idxk_decode_kernel),
                    ("q4_qsa_idxk_varlen", qwen4_ops._qwen4_qsa_idxk_varlen_kernel),
                    ("q4_qsa_idxk_blocks_parallel", qwen4_ops._qwen4_qsa_idxk_blocks_parallel_kernel),
                    ("q4_qsa_idxk_update_tail", qwen4_ops._qwen4_qsa_idxk_update_tail_kernel),
                    ("q4_qsa_top512_mask", qwen4_ops._qsa_score_and_top512_mask_kernel),
                    ("q4_qsa_score_decode_splitk", qwen4_ops._qsa_score_decode_splitk_kernel),
                    ("q4_qsa_score_prefill_tiled", qwen4_ops._qsa_score_prefill_tiled_kernel),
                    ("q4_qsa_select_top512_decode", qwen4_ops._qsa_select_top512_decode_kernel),
                    ("q4_qsa_select_top512_mask", qwen4_ops._qsa_select_top512_mask_kernel),
                    ("q4_qsa_decode_splitk", qwen4_ops._qwen4_paged_qsa_decode_splitk_kernel),
                    (
                        "q4_qsa_decode_compact_splitk",
                        qwen4_ops._qwen4_paged_qsa_decode_compact_splitk_kernel,
                    ),
                    (
                        "q4_qsa_prefill_varlen",
                        qwen4_ops._qwen4_paged_qsa_prefill_varlen_gated_kernel,
                    ),
                    (
                        "q4_qsa_prefill_compact_gqa",
                        qwen4_ops._qwen4_paged_qsa_prefill_compact_gqa_kernel,
                    ),
                    ("q4_gather_gdn_groups", qwen4_ops._gather_gdn_groups_kernel),
                ]
            )
        if model_type in {"hy_v4_flash", "hy_v4_flash_text", "hy4_flash"}:
            from xengine_worker.kernels_sm120 import hy4_ops

            watched.extend(hy4_ops.watched_hy4_triton_kernels())

    try:
        from xengine_worker.kernels_sm120.primitives import watched_primitive_triton_kernels

        seen_objs = {id(obj) for _, obj in watched}
        for name, obj in watched_primitive_triton_kernels():
            if id(obj) not in seen_objs:
                watched.append((name, obj))
                seen_objs.add(id(obj))
    except ModuleNotFoundError:
        if require_core:
            raise
    return watched


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
