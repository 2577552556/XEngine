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

"""Explicit CUDA-Graph-safe Triton + CUDA kernels for Qwen3.5-35B-A3B (TP=8, sm_120).

All runtime token/sequence/page/expert counts are passed as runtime arguments (never
`tl.constexpr`) so Triton compiles each kernel once at startup with zero runtime JIT
recompilations. Every global memory offset scaled by a runtime index casts to `int64`
before multiplication.
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

from xengine_worker.kernels_sm120.primitives import rmsnorm as _prim_rmsnorm
from xengine_worker.env_config import (
    parse_qwen_fused_gdn_enabled,
    parse_qwen_gdn_decode_mode,
    parse_qwen_gdn_prefill_mode,
)

# ---------------------------------------------------------------------------
# Inline CUDA C++ helper: GPU-only shared-memory MoE token-to-expert bucketing
# ---------------------------------------------------------------------------

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_MOE_ALIGN_CPP: str = (_CSRC_DIR / "qwen35_ops.cpp").read_text(encoding="utf-8")
_MOE_ALIGN_CUDA: str = (_CSRC_DIR / "qwen35_ops_kernels.cu").read_text(encoding="utf-8")

_QWEN35_EXT = None


def get_qwen35_cuda_ext():
    """Compile or return the inline CUDA helper extension for MoE align, Top-2, and SM120 GDN."""
    global _QWEN35_EXT
    if _QWEN35_EXT is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _QWEN35_EXT = load_inline(
            name="xengine_qwen35_ops_sm120_v23_ext",
            cpp_sources=[_MOE_ALIGN_CPP],
            cuda_sources=[_MOE_ALIGN_CUDA],
            functions=[
                "launch_moe_align_block_size",
                "launch_moe_align_block_size_512",
                "launch_local_top2_bf16",
                "launch_tp8_argmax_gather_shm",
                "launch_gdn_decode_cluster2_vk",
                "launch_gdn_decode_cluster2_vk_grouped",
                "launch_gdn_decode_split_vk",
                "launch_gdn_decode_split_vk6",
                "launch_gdn_prefill_vk",
                "launch_gdn_prefill_vk6",
                "launch_gdn_prefill_conv_prep",
                "launch_gdn_prefill_conv_prep_vk6",
                "launch_gdn_ssm_state_gather",
                "launch_gdn_ssm_state_gather_vk6",
                "launch_gdn_ssm_state_scatter",
                "launch_gdn_ssm_state_scatter_vk6",
                "launch_gdn_rmsnorm_gated",
                "launch_gdn_rmsnorm_gated_vk6",
                "launch_gdn_verify_mtp_vk",
                "launch_gdn_verify_mtp_vk_grouped",
                "launch_decode_select_tokens",
                "launch_decode_publish_tokens",
                "launch_qwen4_hc_down_silu_split_gemv",
                "launch_qwen4_hc_up_gate_mean_gemv",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120,code=sm_120"],
            with_cuda=True,
            verbose=False,
        )
    return _QWEN35_EXT


# ---------------------------------------------------------------------------
# 1. Zero-centered Qwen3.5 RMSNorm (+ optional fused residual addition)
# ---------------------------------------------------------------------------


_zero_centered_rmsnorm_kernel = _prim_rmsnorm._rmsnorm_gemma_unit_offset_kernel
_fused_add_zero_centered_rmsnorm_kernel = (
    _prim_rmsnorm._fused_add_rmsnorm_gemma_unit_offset_kernel
)


def zero_centered_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute `(x.float() * rsqrt(mean(x^2) + eps) * (1 + weight.float())).to(bf16)`."""
    _, hidden_size = x.shape
    if hidden_size not in (2048, 2560):
        raise ValueError(f"Expected hidden_size in (2048, 2560), got {hidden_size}")
    return _prim_rmsnorm.rmsnorm_gemma_unit_offset(x, weight, out=out, eps=eps)


def fused_add_zero_centered_rmsnorm(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Update `residual += delta` in-place (BF16) and write zero-centered RMSNorm to `normed_out`."""
    _, hidden_size = delta.shape
    if hidden_size != 2048:
        raise ValueError(f"Expected hidden_size=2048, got {hidden_size}")
    return _prim_rmsnorm.fused_add_rmsnorm_gemma_unit_offset(
        delta, residual, weight, normed_out=normed_out, eps=eps
    )


# ---------------------------------------------------------------------------
# 2. Full-Attention Prologue: QK Zero-Centered Norm + Partial RoPE + KV Cache Write
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_attn_prologue_kernel(
    qkv_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    page_table_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    cos_cache_ptr,
    sin_cache_ptr,
    q_out_ptr,
    gate_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    stride_qkv_row,
    stride_pt_slot,
    stride_kv_page,
    eps,
    PAGE_SIZE: tl.constexpr,
):
    # qkv row layout for TP=8 (1536 cols):
    # [0:256]    Q0, [256:512]  Gate0
    # [512:768]  Q1, [768:1024] Gate1
    # [1024:1280] K0, [1280:1536] V0
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)

    d_full = tl.arange(0, 256)
    d_half = tl.arange(0, 32)
    qw = 1.0 + tl.load(q_norm_w_ptr + d_full).to(tl.float32)
    kw = 1.0 + tl.load(k_norm_w_ptr + d_full).to(tl.float32)

    cos_h = tl.load(cos_cache_ptr + pos * 32 + d_half).to(tl.bfloat16).to(tl.float32)
    sin_h = tl.load(sin_cache_ptr + pos * 32 + d_half).to(tl.bfloat16).to(tl.float32)

    qkv_base = qkv_ptr + row * stride_qkv_row
    # Gate0 and Gate1 direct copy
    g0 = tl.load(qkv_base + 256 + d_full)
    g1 = tl.load(qkv_base + 768 + d_full)
    tl.store(gate_out_ptr + row * 512 + d_full, g0)
    tl.store(gate_out_ptr + row * 512 + 256 + d_full, g1)

    # Q0 norm + partial RoPE (first 64 dims)
    q0 = tl.load(qkv_base + d_full).to(tl.float32)
    q0_inv = tl.rsqrt(tl.sum(q0 * q0, axis=0) * (1.0 / 256.0) + eps)
    q0_n = (q0 * q0_inv * qw).to(tl.bfloat16)
    tl.store(q_out_ptr + row * 512 + d_full, q0_n)

    q0_lo = tl.load(q_out_ptr + row * 512 + d_half).to(tl.float32)
    q0_hi = tl.load(q_out_ptr + row * 512 + 32 + d_half).to(tl.float32)
    tl.store(q_out_ptr + row * 512 + d_half, (q0_lo * cos_h - q0_hi * sin_h).to(tl.bfloat16))
    tl.store(
        q_out_ptr + row * 512 + 32 + d_half, (q0_hi * cos_h + q0_lo * sin_h).to(tl.bfloat16)
    )

    # Q1 norm + partial RoPE
    q1 = tl.load(qkv_base + 512 + d_full).to(tl.float32)
    q1_inv = tl.rsqrt(tl.sum(q1 * q1, axis=0) * (1.0 / 256.0) + eps)
    q1_n = (q1 * q1_inv * qw).to(tl.bfloat16)
    tl.store(q_out_ptr + row * 512 + 256 + d_full, q1_n)

    q1_lo = tl.load(q_out_ptr + row * 512 + 256 + d_half).to(tl.float32)
    q1_hi = tl.load(q_out_ptr + row * 512 + 288 + d_half).to(tl.float32)
    tl.store(
        q_out_ptr + row * 512 + 256 + d_half, (q1_lo * cos_h - q1_hi * sin_h).to(tl.bfloat16)
    )
    tl.store(
        q_out_ptr + row * 512 + 288 + d_half, (q1_hi * cos_h + q1_lo * sin_h).to(tl.bfloat16)
    )

    # K0 norm + partial RoPE + direct write into paged KV cache
    page_idx = pos // PAGE_SIZE
    page_off = pos % PAGE_SIZE
    phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
    kv_dst_off = phys_page * stride_kv_page + page_off * 256

    k0 = tl.load(qkv_base + 1024 + d_full).to(tl.float32)
    k0_inv = tl.rsqrt(tl.sum(k0 * k0, axis=0) * (1.0 / 256.0) + eps)
    k0_n = (k0 * k0_inv * kw).to(tl.bfloat16)
    tl.store(k_cache_ptr + kv_dst_off + d_full, k0_n)

    k0_lo = tl.load(k_cache_ptr + kv_dst_off + d_half).to(tl.float32)
    k0_hi = tl.load(k_cache_ptr + kv_dst_off + 32 + d_half).to(tl.float32)
    tl.store(k_cache_ptr + kv_dst_off + d_half, (k0_lo * cos_h - k0_hi * sin_h).to(tl.bfloat16))
    tl.store(
        k_cache_ptr + kv_dst_off + 32 + d_half, (k0_hi * cos_h + k0_lo * sin_h).to(tl.bfloat16)
    )

    v0 = tl.load(qkv_base + 1280 + d_full)
    tl.store(v_cache_ptr + kv_dst_off + d_full, v0)


def qwen35_attn_prologue(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    page_table: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    *,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    eps: float,
) -> None:
    """Apply QK zero-centered norm + partial RoPE and write K/V into 16-token paged cache."""
    rows = qkv.shape[0]
    _qwen35_attn_prologue_kernel[(rows,)](
        qkv,
        positions,
        req_slot_ids,
        page_table,
        q_norm_weight,
        k_norm_weight,
        cos_cache,
        sin_cache,
        q_out,
        gate_out,
        k_cache,
        v_cache,
        qkv.stride(0),
        page_table.stride(0),
        k_cache.stride(0),
        eps,
        PAGE_SIZE=16,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 3. Paged GQA Full Attention (H_q=2, H_kv=1, D=256, PAGE_SIZE=16) + Sigmoid Gate
# ---------------------------------------------------------------------------


@triton.jit
def _paged_gqa_decode_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    seq_lens_ptr,
    req_slot_ids_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    stride_pt_slot,
    stride_kv_page,
    stride_acc_seq,
    stride_acc_split,
    sm_scale,
    num_active_seqs,
    SPLIT_K: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)

    if seq_idx >= num_active_seqs:
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    if seq_len <= 0:
        m_base = seq_idx * SPLIT_K * 2 + split_idx * 2
        tl.store(partial_m_ptr + m_base + 0, -1.0e30)
        tl.store(partial_m_ptr + m_base + 1, -1.0e30)
        tl.store(partial_l_ptr + m_base + 0, 0.0)
        tl.store(partial_l_ptr + m_base + 1, 0.0)
        return

    slot = tl.load(req_slot_ids_ptr + seq_idx).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + SPLIT_K - 1) // SPLIT_K
    p_start = split_idx * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)

    m_base = seq_idx * SPLIT_K * 2 + split_idx * 2
    acc_base = seq_idx * stride_acc_seq + split_idx * stride_acc_split
    if p_start >= p_end:
        tl.store(partial_m_ptr + m_base + 0, -1.0e30)
        tl.store(partial_m_ptr + m_base + 1, -1.0e30)
        tl.store(partial_l_ptr + m_base + 0, 0.0)
        tl.store(partial_l_ptr + m_base + 1, 0.0)
        return

    q0 = tl.load(q_ptr + seq_idx * 512 + d).to(tl.float32) * sm_scale
    q1 = tl.load(q_ptr + seq_idx * 512 + 256 + d).to(tl.float32) * sm_scale

    m0 = -1.0e30
    l0 = 0.0
    acc0 = tl.zeros([256], dtype=tl.float32)

    m1 = -1.0e30
    l1 = 0.0
    acc1 = tl.zeros([256], dtype=tl.float32)

    offs_p = tl.arange(0, PAGE_SIZE)
    for page_idx in range(p_start, p_end):
        phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
        tok_pos = page_idx * PAGE_SIZE + offs_p
        valid = tok_pos < seq_len

        kv_ptrs = phys_page * stride_kv_page + offs_p[:, None] * 256 + d[None, :]
        k_tile = tl.load(k_cache_ptr + kv_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(v_cache_ptr + kv_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)

        s0 = tl.where(valid, tl.sum(k_tile * q0[None, :], axis=1), -1.0e30)
        m0_new = tl.maximum(m0, tl.max(s0, axis=0))
        alpha0 = tl.exp(m0 - m0_new)
        p0 = tl.exp(s0 - m0_new)
        l0 = l0 * alpha0 + tl.sum(p0, axis=0)
        acc0 = acc0 * alpha0 + tl.sum(v_tile * p0[:, None], axis=0)
        m0 = m0_new

        s1 = tl.where(valid, tl.sum(k_tile * q1[None, :], axis=1), -1.0e30)
        m1_new = tl.maximum(m1, tl.max(s1, axis=0))
        alpha1 = tl.exp(m1 - m1_new)
        p1 = tl.exp(s1 - m1_new)
        l1 = l1 * alpha1 + tl.sum(p1, axis=0)
        acc1 = acc1 * alpha1 + tl.sum(v_tile * p1[:, None], axis=0)
        m1 = m1_new

    tl.store(partial_m_ptr + m_base + 0, m0)
    tl.store(partial_m_ptr + m_base + 1, m1)
    tl.store(partial_l_ptr + m_base + 0, l0)
    tl.store(partial_l_ptr + m_base + 1, l1)
    tl.store(partial_acc_ptr + acc_base + d, acc0)
    tl.store(partial_acc_ptr + acc_base + 256 + d, acc1)


@triton.jit
def _paged_gqa_decode_reduce_gated_kernel(
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    gate_ptr,
    out_ptr,
    stride_acc_seq,
    stride_acc_split,
    num_active_seqs,
    SPLIT_K: tl.constexpr,
    N_Q_LOCAL: tl.constexpr = 2,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    row_stride = N_Q_LOCAL * 256

    if seq_idx >= num_active_seqs:
        tl.store(
            out_ptr + seq_idx * row_stride + head_idx * 256 + d,
            tl.zeros([256], dtype=tl.bfloat16),
        )
        return

    splits = tl.arange(0, SPLIT_K)
    m_vals = tl.load(
        partial_m_ptr + seq_idx * SPLIT_K * N_Q_LOCAL + splits * N_Q_LOCAL + head_idx
    )
    l_vals = tl.load(
        partial_l_ptr + seq_idx * SPLIT_K * N_Q_LOCAL + splits * N_Q_LOCAL + head_idx
    )
    m_max = tl.max(m_vals, axis=0)
    has_any = l_vals > 0.0
    scales = tl.where(has_any, tl.exp(m_vals - m_max), 0.0)
    l_sum = tl.sum(l_vals * scales, axis=0)

    acc = tl.zeros([256], dtype=tl.float32)
    for s in range(SPLIT_K):
        l_s = tl.load(partial_l_ptr + seq_idx * SPLIT_K * N_Q_LOCAL + s * N_Q_LOCAL + head_idx)
        if l_s > 0.0:
            m_s = tl.load(
                partial_m_ptr + seq_idx * SPLIT_K * N_Q_LOCAL + s * N_Q_LOCAL + head_idx
            )
            w_s = tl.exp(m_s - m_max)
            part = tl.load(
                partial_acc_ptr
                + seq_idx * stride_acc_seq
                + s * stride_acc_split
                + head_idx * 256
                + d
            )
            acc += part * w_s

    inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    attn_bf16 = (acc * inv_l).to(tl.bfloat16)
    gate = tl.load(gate_ptr + seq_idx * row_stride + head_idx * 256 + d).to(tl.float32)
    gated = (attn_bf16.to(tl.float32) * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(out_ptr + seq_idx * row_stride + head_idx * 256 + d, gated)


@triton.jit
def _paged_gqa_prefill_varlen_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    req_slot_ids_ptr,
    out_ptr,
    stride_pt_slot,
    stride_kv_page,
    sm_scale,
    BLOCK_M: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    q_blk = tl.program_id(0).to(tl.int64)
    seq_idx = tl.program_id(1).to(tl.int64)
    head_idx = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    q_len = q_end - q_start
    m_off = q_blk * BLOCK_M
    if m_off >= q_len:
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int64)
    start_pos = seq_len - q_len
    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)

    offs_m = m_off + tl.arange(0, BLOCK_M)
    valid_m = offs_m < q_len
    q_abs_pos = start_pos + offs_m

    d_lo = tl.arange(0, 128)
    d_hi = 128 + tl.arange(0, 128)
    q_row_ptrs = q_ptr + (q_start + offs_m[:, None]) * 512 + head_idx * 256
    q_lo = tl.load(q_row_ptrs + d_lo[None, :], mask=valid_m[:, None], other=0.0)
    q_hi = tl.load(q_row_ptrs + d_hi[None, :], mask=valid_m[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

    max_kv_pos = tl.minimum(seq_len, start_pos + m_off + BLOCK_M)
    num_kv_pages = (max_kv_pos + PAGE_SIZE - 1) // PAGE_SIZE
    offs_n = tl.arange(0, PAGE_SIZE)

    for page_idx in range(0, num_kv_pages):
        phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
        kv_pos = page_idx * PAGE_SIZE + offs_n
        valid_n = kv_pos < seq_len

        kv_base = phys_page * stride_kv_page + offs_n[:, None] * 256
        k_lo = tl.load(k_cache_ptr + kv_base + d_lo[None, :], mask=valid_n[:, None], other=0.0)
        k_hi = tl.load(k_cache_ptr + kv_base + d_hi[None, :], mask=valid_n[:, None], other=0.0)

        qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale
        causal_mask = (q_abs_pos[:, None] >= kv_pos[None, :]) & valid_n[None, :]
        qk = tl.where(causal_mask, qk, -1.0e30)

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_lo = tl.load(v_cache_ptr + kv_base + d_lo[None, :], mask=valid_n[:, None], other=0.0)
        v_hi = tl.load(v_cache_ptr + kv_base + d_hi[None, :], mask=valid_n[:, None], other=0.0)
        p_bf16 = p.to(tl.bfloat16)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
    out_lo_bf16 = (acc_lo * inv_l).to(tl.bfloat16)
    out_hi_bf16 = (acc_hi * inv_l).to(tl.bfloat16)

    gate_row_ptrs = gate_ptr + (q_start + offs_m[:, None]) * 512 + head_idx * 256
    g_lo = tl.load(gate_row_ptrs + d_lo[None, :], mask=valid_m[:, None], other=0.0).to(tl.float32)
    g_hi = tl.load(gate_row_ptrs + d_hi[None, :], mask=valid_m[:, None], other=0.0).to(tl.float32)

    out_row_ptrs = out_ptr + (q_start + offs_m[:, None]) * 512 + head_idx * 256
    tl.store(
        out_row_ptrs + d_lo[None, :],
        (out_lo_bf16.to(tl.float32) * tl.sigmoid(g_lo)).to(tl.bfloat16),
        mask=valid_m[:, None],
    )
    tl.store(
        out_row_ptrs + d_hi[None, :],
        (out_hi_bf16.to(tl.float32) * tl.sigmoid(g_hi)).to(tl.bfloat16),
        mask=valid_m[:, None],
    )


def paged_gqa_decode_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    partial_acc: torch.Tensor,
    partial_m: torch.Tensor,
    partial_l: torch.Tensor,
    out: torch.Tensor,
    num_active_seqs: int,
    sm_scale: float,
) -> torch.Tensor:
    """Split-K Paged GQA decode (H_q=2, H_kv=1, D=256) fused with output sigmoid gate."""
    batch_rows = q.shape[0]
    split_k = partial_acc.shape[1]
    _paged_gqa_decode_splitk_kernel[(batch_rows, split_k)](
        q,
        k_cache,
        v_cache,
        page_table,
        seq_lens,
        req_slot_ids,
        partial_acc,
        partial_m,
        partial_l,
        page_table.stride(0),
        k_cache.stride(0),
        partial_acc.stride(0),
        partial_acc.stride(1),
        sm_scale,
        num_active_seqs,
        SPLIT_K=16,
        PAGE_SIZE=16,
        num_warps=4,
    )
    _paged_gqa_decode_reduce_gated_kernel[(batch_rows, 2)](
        partial_acc,
        partial_m,
        partial_l,
        gate,
        out,
        partial_acc.stride(0),
        partial_acc.stride(1),
        num_active_seqs,
        SPLIT_K=16,
        num_warps=4,
    )
    return out


def paged_gqa_prefill_varlen_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    out: torch.Tensor,
    num_seqs: int,
    max_q_len: int,
    sm_scale: float,
) -> torch.Tensor:
    """Varlen FlashAttention-2 prefill over 16-token paged KV cache + sigmoid output gate."""
    grid = (triton.cdiv(max_q_len, 64), num_seqs, 2)
    _paged_gqa_prefill_varlen_gated_kernel[grid](
        q,
        gate,
        k_cache,
        v_cache,
        page_table,
        query_start_loc,
        seq_lens,
        req_slot_ids,
        out,
        page_table.stride(0),
        k_cache.stride(0),
        sm_scale,
        BLOCK_M=64,
        PAGE_SIZE=16,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Linear Attention (Qwen3_5MoeGatedDeltaNet): Causal Conv1d + Gated Delta Rule
# ---------------------------------------------------------------------------


@triton.jit
def _causal_conv1d_decode_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    num_active_rows,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)

    if row >= num_active_rows:
        tl.store(qkv_out_ptr + row * 1024 + c, tl.zeros([BLOCK_C], dtype=tl.bfloat16))
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(qkvzba_ptr + row * stride_in_row + c).to(tl.float32)

    state_base = conv_state_ptr + slot * stride_state_slot + c * 3
    if pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(state_base + 0).to(tl.float32)
        s1 = tl.load(state_base + 1).to(tl.float32)
        s2 = tl.load(state_base + 2).to(tl.float32)

    tl.store(state_base + 0, s1.to(tl.bfloat16))
    tl.store(state_base + 1, s2.to(tl.bfloat16))
    tl.store(state_base + 2, x.to(tl.bfloat16))

    w0 = tl.load(conv_w_ptr + c * 4 + 0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3).to(tl.float32)

    acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
    y = acc * tl.sigmoid(acc)
    tl.store(qkv_out_ptr + row * 1024 + c, y.to(tl.bfloat16))


@triton.jit
def _causal_conv1d_prefill_varlen_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    BLOCK_C: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    state_base = conv_state_ptr + slot * stride_state_slot + c * 3

    if start_pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(state_base + 0).to(tl.float32)
        s1 = tl.load(state_base + 1).to(tl.float32)
        s2 = tl.load(state_base + 2).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(qkvzba_ptr + row * stride_in_row + c).to(tl.float32)
        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
        y = acc * tl.sigmoid(acc)
        tl.store(qkv_out_ptr + row * 1024 + c, y.to(tl.bfloat16))
        s0 = s1
        s1 = s2
        s2 = x

    tl.store(state_base + 0, s0.to(tl.bfloat16))
    tl.store(state_base + 1, s1.to(tl.bfloat16))
    tl.store(state_base + 2, s2.to(tl.bfloat16))


@triton.jit
def _gated_delta_decode_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    num_active_rows,
    BLOCK_V: tl.constexpr,
):
    # qkv_conv row (1024): [0:256] Q (2 heads * 128), [256:512] K (2 heads * 128), [512:1024] V (4 heads * 128)
    # qkvzba row (1544):   [1024:1536] Z (4 heads * 128), [1536:1540] B (4), [1540:1544] A (4)
    row = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // 2

    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    if row >= num_active_rows:
        tl.store(attn_out_ptr + row * 512 + v_head * 128 + offs_v, tl.zeros([BLOCK_V], dtype=tl.bfloat16))
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)

    q = tl.load(qkv_conv_ptr + row * 1024 + k_head * 128 + offs_k).to(tl.float32)
    k = tl.load(qkv_conv_ptr + row * 1024 + 256 + k_head * 128 + offs_k).to(tl.float32)
    v = tl.load(qkv_conv_ptr + row * 1024 + 512 + v_head * 128 + offs_v).to(tl.float32)

    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845  # 128 ** -0.5
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

    b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 1536 + v_head).to(tl.float32)
    a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 1540 + v_head).to(tl.float32)
    a_log = tl.load(a_log_ptr + v_head).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    beta = tl.sigmoid(b_raw)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    decay = tl.exp(-tl.exp(a_log) * softplus)

    # The register tile is [K, V] but ssm_state is stored [V, K], the layout the SM120 CUDA
    # GDN kernels use, so both paths can update the same state tensor.
    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[None, :] * 128
        + offs_k[:, None]
    )
    if pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs).to(tl.float32)

    state = state * decay
    kv_mem = tl.sum(state * k[:, None], axis=0)
    delta = (v - kv_mem) * beta
    state = state + k[:, None] * delta[None, :]
    out_v = tl.sum(state * q[:, None], axis=0)

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))
    tl.store(attn_out_ptr + row * 512 + v_head * 128 + offs_v, out_v.to(tl.bfloat16))


@triton.jit
def _gated_delta_prefill_varlen_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    BLOCK_V: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // 2

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    # ssm_state is stored [V, K]; see `_gated_delta_decode_kernel`.
    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[None, :] * 128
        + offs_k[:, None]
    )
    if start_pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs).to(tl.float32)

    neg_a = -tl.exp(tl.load(a_log_ptr + v_head).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    for row in range(q_start, q_end):
        q = tl.load(qkv_conv_ptr + row * 1024 + k_head * 128 + offs_k).to(tl.float32)
        k = tl.load(qkv_conv_ptr + row * 1024 + 256 + k_head * 128 + offs_k).to(tl.float32)
        v = tl.load(qkv_conv_ptr + row * 1024 + 512 + v_head * 128 + offs_v).to(tl.float32)

        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

        b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 1536 + v_head).to(tl.float32)
        a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 1540 + v_head).to(tl.float32)
        beta = tl.sigmoid(b_raw)
        sp_in = a_raw + dt_bias
        softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        decay = tl.exp(neg_a * softplus)

        state = state * decay
        kv_mem = tl.sum(state * k[:, None], axis=0)
        delta = (v - kv_mem) * beta
        state = state + k[:, None] * delta[None, :]
        out_v = tl.sum(state * q[:, None], axis=0)
        tl.store(attn_out_ptr + row * 512 + v_head * 128 + offs_v, out_v.to(tl.bfloat16))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


@triton.jit
def _rmsnorm_gated_silu_kernel(
    x_ptr,
    qkvzba_ptr,
    w_ptr,
    out_ptr,
    stride_qkvzba_row,
    eps,
    num_active_rows,
    USE_SIGMOID: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 128)

    if row >= num_active_rows:
        tl.store(out_ptr + row * 512 + v_head * 128 + d, tl.zeros([128], dtype=tl.bfloat16))
        return

    x = tl.load(x_ptr + row * 512 + v_head * 128 + d).to(tl.float32)
    z = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 1024 + v_head * 128 + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 128.0) + eps)
    normed = (x * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    gate = tl.sigmoid(z) if USE_SIGMOID else (z * tl.sigmoid(z))
    tl.store(out_ptr + row * 512 + v_head * 128 + d, (normed * gate).to(tl.bfloat16))


@triton.jit
def _rmsnorm_gated_grouped_kernel(
    x_ptr,
    qkvzba_ptr,
    w_ptr,
    out_ptr,
    stride_qkvzba_row,
    eps,
    num_active_rows,
    N_GROUPS: tl.constexpr = 4,
    USE_SIGMOID: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 128)
    row_cols: tl.constexpr = N_GROUPS * 512

    if row >= num_active_rows:
        tl.store(out_ptr + row * row_cols + v_head * 128 + d, tl.zeros([128], dtype=tl.bfloat16))
        return

    gi = v_head // 4
    lh = v_head % 4
    x = tl.load(x_ptr + row * row_cols + v_head * 128 + d).to(tl.float32)
    z = tl.load(
        qkvzba_ptr + row * stride_qkvzba_row + gi * 1544 + 1024 + lh * 128 + d
    ).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 128.0) + eps)
    normed = (x * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    gate = tl.sigmoid(z) if USE_SIGMOID else (z * tl.sigmoid(z))
    tl.store(out_ptr + row * row_cols + v_head * 128 + d, (normed * gate).to(tl.bfloat16))


def linear_attn_decode_step(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    qkv_conv_buf: torch.Tensor,
    raw_out_buf: torch.Tensor,
    gated_out_buf: torch.Tensor,
    num_active_rows: int,
    eps: float,
    qk_norm_buf: torch.Tensor | None = None,
    use_sigmoid_gate: bool = False,
) -> torch.Tensor:
    """Fused decode step for Qwen3_5 / Qwen4 GatedDeltaNet (TP=8: 2 K-heads, 4 V-heads)."""
    batch_rows = qkvzba.shape[0]
    if batch_rows == 0:
        return gated_out_buf
    gate_mode = 1 if use_sigmoid_gate else 0
    if parse_qwen_fused_gdn_enabled():
        ext = get_qwen35_cuda_ext()
        stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
        mode_cfg = parse_qwen_gdn_decode_mode()
        if mode_cfg == "cluster2" or (mode_cfg == "auto" and batch_rows > 32):
            ext.launch_gdn_decode_cluster2_vk(
                qkvzba,
                conv_state,
                conv_weight,
                a_log,
                dt_bias,
                ssm_state,
                norm_weight,
                positions,
                req_slot_ids,
                gated_out_buf,
                num_active_rows,
                float(eps),
                stream_handle,
                gate_mode,
            )
            return gated_out_buf

        split_mode = 0 if (mode_cfg == "split_2op" or (mode_cfg == "auto" and batch_rows > 8)) else 1
        qk_scratch = (
            qk_norm_buf
            if qk_norm_buf is not None
            else torch.empty((batch_rows, 512), dtype=torch.float32, device=qkvzba.device)
        )
        v_conv_scratch = qkv_conv_buf.reshape(-1)[: batch_rows * 512]
        ext.launch_gdn_decode_split_vk(
            qkvzba,
            conv_state,
            conv_weight,
            a_log,
            dt_bias,
            ssm_state,
            norm_weight,
            positions,
            req_slot_ids,
            qk_scratch,
            v_conv_scratch,
            raw_out_buf,
            gated_out_buf,
            num_active_rows,
            float(eps),
            split_mode,
            stream_handle,
            gate_mode,
        )
        return gated_out_buf

    _causal_conv1d_decode_kernel[(batch_rows, 1024 // 128)](
        qkvzba,
        conv_state,
        conv_weight,
        positions,
        req_slot_ids,
        qkv_conv_buf,
        qkvzba.stride(0),
        conv_state.stride(0),
        num_active_rows,
        BLOCK_C=128,
        num_warps=4,
    )
    _gated_delta_decode_kernel[(batch_rows, 4 * (128 // 16))](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        ssm_state,
        positions,
        req_slot_ids,
        raw_out_buf,
        qkvzba.stride(0),
        ssm_state.stride(0),
        ssm_state.stride(1),
        num_active_rows,
        BLOCK_V=16,
        num_warps=4,
    )
    _rmsnorm_gated_silu_kernel[(batch_rows, 4)](
        raw_out_buf,
        qkvzba,
        norm_weight,
        gated_out_buf,
        qkvzba.stride(0),
        eps,
        num_active_rows,
        USE_SIGMOID=use_sigmoid_gate,
        num_warps=4,
    )
    return gated_out_buf


def linear_attn_decode_step_grouped(
    qkvzba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    a_logs: torch.Tensor,
    dt_biases: torch.Tensor,
    ssm_states: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    gated_out_buf: torch.Tensor,
    num_active_rows: int,
    eps: float,
    use_sigmoid_gate: bool = False,
) -> torch.Tensor | None:
    """Single-launch multi-group (`grid.z = n_groups`) SM120 Cluster-2 GDN decode."""
    batch_rows = int(qkvzba.shape[0])
    n_groups = int(conv_states.shape[0])
    if batch_rows == 0 or n_groups <= 1 or not parse_qwen_fused_gdn_enabled():
        return None
    mode_cfg = parse_qwen_gdn_decode_mode()
    if mode_cfg not in ("auto", "cluster2"):
        return None
    ext = get_qwen35_cuda_ext()
    stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
    ext.launch_gdn_decode_cluster2_vk_grouped(
        qkvzba,
        conv_states,
        conv_weights,
        a_logs,
        dt_biases,
        ssm_states,
        norm_weight,
        positions,
        req_slot_ids,
        gated_out_buf,
        num_active_rows,
        float(eps),
        stream_handle,
        1 if use_sigmoid_gate else 0,
    )
    return gated_out_buf


@lru_cache(maxsize=1)
def _flashinfer_cutlass_moe_fn() -> Any:
    """Return `flashinfer.fused_moe.cutlass_fused_moe` if available, else None."""
    try:
        from flashinfer.fused_moe import cutlass_fused_moe
    except ImportError:
        return None
    return cutlass_fused_moe


@lru_cache(maxsize=1)
def _flashinfer_gdn_prefill_fn() -> Any:
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule
    except ImportError:
        return None
    return chunk_gated_delta_rule


@triton.jit
def _sm120_gdn_chunk_wy_prep_kernel(
    k_norm_ptr,
    v_in_ptr,
    g_log_ptr,
    beta_ptr,
    query_start_loc_ptr,
    g_cum_out_ptr,
    w_out_ptr,
    u_out_ptr,
    a_ws_ptr,
    CHUNK: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)
    k_head = v_head // 2

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * CHUNK
    if c_start >= q_end:
        return

    offs_c = tl.arange(0, CHUNK)
    rows = c_start + offs_c
    valid = rows < q_end
    offs_d = tl.arange(0, 128)

    k = tl.load(
        k_norm_ptr + (rows[:, None] * 2 + k_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        v_in_ptr + (rows[:, None] * 4 + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    beta = tl.where(
        valid,
        tl.load(beta_ptr + rows * 4 + v_head, mask=valid, other=0.0).to(tl.float32),
        0.0,
    )
    g_step = tl.where(
        valid,
        tl.load(g_log_ptr + rows * 4 + v_head, mask=valid, other=0.0).to(tl.float32),
        0.0,
    )
    g_cum = tl.cumsum(g_step, axis=0)
    tl.store(g_cum_out_ptr + rows * 4 + v_head, g_cum, mask=valid)

    k_bf16 = k.to(tl.bfloat16)
    kkt = tl.dot(k_bf16, tl.trans(k_bf16))
    strict_lower = offs_c[:, None] > offs_c[None, :]
    g_diff = tl.where(strict_lower, g_cum[:, None] - g_cum[None, :], -1.0e20)
    a_mat = tl.where(strict_lower, beta[:, None] * tl.exp(g_diff) * kkt, 0.0)

    chunk_slot = (c_start // CHUNK) + seq_idx
    a_base = a_ws_ptr + (chunk_slot * 4 + v_head) * (CHUNK * CHUNK)
    tl.store(a_base + offs_c[:, None] * CHUNK + offs_c[None, :], a_mat)
    for i in range(1, CHUNK):
        row_a = tl.load(a_base + i * CHUNK + offs_c)
        row_a = tl.where(offs_c < i, row_a, 0.0)
        sub = tl.load(
            a_base + offs_c[:, None] * CHUNK + offs_c[None, :],
            mask=(offs_c[:, None] < i),
            other=0.0,
        )
        new_row = -row_a - tl.sum(row_a[:, None] * sub, axis=0)
        tl.store(a_base + i * CHUNK + offs_c, tl.where(offs_c < i, new_row, 0.0))

    inv_a = tl.load(a_base + offs_c[:, None] * CHUNK + offs_c[None, :])
    inv_a = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, inv_a)

    k_scaled = (k * (beta * tl.exp(g_cum))[:, None]).to(tl.bfloat16)
    v_scaled = (v * beta[:, None]).to(tl.bfloat16)
    inv_a_bf16 = inv_a.to(tl.bfloat16)
    w_mat = tl.dot(inv_a_bf16, k_scaled)
    u_mat = tl.dot(inv_a_bf16, v_scaled)

    tl.store(
        w_out_ptr + (rows[:, None] * 4 + v_head) * 128 + offs_d[None, :],
        w_mat.to(tl.bfloat16),
        mask=valid[:, None],
    )
    tl.store(
        u_out_ptr + (rows[:, None] * 4 + v_head) * 128 + offs_d[None, :],
        u_mat.to(tl.bfloat16),
        mask=valid[:, None],
    )


@triton.jit
def _sm120_gdn_chunk_recurrence_kernel(
    q_norm_ptr,
    k_norm_ptr,
    g_cum_ptr,
    w_ptr,
    u_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    raw_out_ptr,
    cached_ssm_state_ptr,
    restore_slot_ids_ptr,
    save_slot_ids_ptr,
    stride_ssm_slot,
    stride_ssm_head,
    stride_cached_ssm_slot,
    stride_cached_ssm_head,
    num_cached_slots,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_RESTORE: tl.constexpr,
    HAS_SAVE: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // 2

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_c = tl.arange(0, CHUNK)

    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[None, :] * 128
        + offs_k[:, None]
    )
    restore_slot = -1
    if HAS_RESTORE:
        restore_slot = tl.load(restore_slot_ids_ptr + seq_idx).to(tl.int32)
    if HAS_RESTORE and (restore_slot >= 0 and restore_slot < num_cached_slots):
        r_ptrs = (
            cached_ssm_state_ptr
            + restore_slot.to(tl.int64) * stride_cached_ssm_slot
            + v_head * stride_cached_ssm_head
            + offs_v[None, :] * 128
            + offs_k[:, None]
        )
        state = tl.load(r_ptrs).to(tl.float32)
    elif start_pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs).to(tl.float32)

    causal = offs_c[:, None] >= offs_c[None, :]
    num_chunks = (q_end - q_start + CHUNK - 1) // CHUNK
    for ci in range(0, num_chunks):
        c_start = q_start + ci * CHUNK
        rows = c_start + offs_c
        valid = rows < q_end
        last_row = tl.minimum(c_start + CHUNK, q_end) - 1

        q = tl.load(
            q_norm_ptr + (rows[:, None] * 2 + k_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k = tl.load(
            k_norm_ptr + (rows[:, None] * 2 + k_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + (rows[:, None] * 4 + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        u = tl.load(
            u_ptr + (rows[:, None] * 4 + v_head) * 128 + offs_v[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        g_cum = tl.load(g_cum_ptr + rows * 4 + v_head, mask=valid, other=0.0)
        g_last = tl.load(g_cum_ptr + last_row * 4 + v_head)

        state_bf16 = state.to(tl.bfloat16)
        v_new = u - tl.dot(w, state_bf16)
        v_new_bf16 = v_new.to(tl.bfloat16)

        o_inter = tl.dot(q, state_bf16) * tl.exp(g_cum)[:, None]
        qkt = tl.dot(q, tl.trans(k))
        g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e20)
        attn = tl.where(causal, qkt * tl.exp(g_diff), 0.0).to(tl.bfloat16)
        o_intra = tl.dot(attn, v_new_bf16)

        tl.store(
            raw_out_ptr + rows[:, None] * 512 + v_head * 128 + offs_v[None, :],
            (o_inter + o_intra).to(tl.bfloat16),
            mask=valid[:, None],
        )

        k_decay = (
            k.to(tl.float32) * tl.where(valid, tl.exp(g_last - g_cum), 0.0)[:, None]
        ).to(tl.bfloat16)
        state = state * tl.exp(g_last) + tl.dot(tl.trans(k_decay), v_new_bf16)
        if HAS_SAVE:
            save_slot = tl.load(save_slot_ids_ptr + last_row).to(tl.int32)
            if save_slot >= 0 and save_slot < num_cached_slots:
                s_ptrs = (
                    cached_ssm_state_ptr
                    + save_slot.to(tl.int64) * stride_cached_ssm_slot
                    + v_head * stride_cached_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(s_ptrs, state.to(cached_ssm_state_ptr.dtype.element_ty))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


def _get_or_alloc_buf(
    ws: dict[str, torch.Tensor] | None,
    key: str,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    if ws is not None:
        buf = ws.get(key)
        if buf is not None and buf.dtype == dtype and buf.device == device and buf.numel() >= numel:
            return buf.view(-1)[:numel].view(shape)
        buf = torch.empty(shape, dtype=dtype, device=device)
        ws[key] = buf
        return buf
    return torch.empty(shape, dtype=dtype, device=device)


def linear_attn_prefill_varlen(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    qkv_conv_buf: torch.Tensor,
    raw_out_buf: torch.Tensor,
    gated_out_buf: torch.Tensor,
    num_seqs: int,
    eps: float,
    qk_norm_buf: torch.Tensor | None = None,
    cached_conv_state: torch.Tensor | None = None,
    cached_ssm_state: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    use_sigmoid_gate: bool = False,
    max_seq_len: int = 0,
    save_chunk_aligned: bool = False,
    has_save_slots: bool | None = None,
    prefill_ws: dict[str, torch.Tensor] | None = None,
    cu_seqlens_i64: torch.Tensor | None = None,
) -> torch.Tensor:
    """Varlen prefill for Qwen3_5 / Qwen4 GatedDeltaNet (SM120).

    Uses fused CUDA prefill conv1d + post-conv prep paired with Chunk-64 WY
    Tensor-Core prefill (FlashInfer primary, Triton Chunk-64 WY fallback) for
    long sequences, and fused CUDA recurrent for short / unaligned-save batches.
    """
    total_rows = qkvzba.shape[0]
    if total_rows == 0 or num_seqs == 0:
        return gated_out_buf
    gate_mode = 1 if use_sigmoid_gate else 0
    if parse_qwen_fused_gdn_enabled():
        ext = get_qwen35_cuda_ext()
        stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
        prefill_mode = parse_qwen_gdn_prefill_mode()
        eff_max_len = max_seq_len if max_seq_len > 0 else total_rows
        has_ckpt = cached_ssm_state is not None and save_slot_ids is not None
        need_save_ckpts = has_ckpt and (has_save_slots is not False)
        can_use_chunked = (
            prefill_mode != "recurrent"
            and (not need_save_ckpts or save_chunk_aligned)
            and (eff_max_len >= 128 or prefill_mode in ("flashinfer", "triton_wy"))
        )

        if can_use_chunked:
            fi_fn = _flashinfer_gdn_prefill_fn() if prefill_mode in ("auto", "flashinfer") else None
            use_flashinfer = (
                fi_fn is not None
                and prefill_mode != "triton_wy"
                and (
                    prefill_mode == "flashinfer"
                    or eff_max_len >= 128
                )
            )
            device = qkvzba.device

            q_buf = _get_or_alloc_buf(prefill_ws, "q_norm", (total_rows, 2, 128), dtype=torch.bfloat16, device=device)
            k_buf = _get_or_alloc_buf(prefill_ws, "k_norm", (total_rows, 2, 128), dtype=torch.bfloat16, device=device)
            v_buf = _get_or_alloc_buf(prefill_ws, "v_conv", (total_rows, 4, 128), dtype=torch.bfloat16, device=device)
            g_buf = _get_or_alloc_buf(prefill_ws, "g_buf", (total_rows, 4), dtype=torch.float32, device=device)
            beta_buf = _get_or_alloc_buf(prefill_ws, "beta_buf", (total_rows, 4), dtype=torch.float32, device=device)

            ext.launch_gdn_prefill_conv_prep(
                qkvzba,
                conv_state,
                conv_weight,
                a_log,
                dt_bias,
                query_start_loc,
                positions,
                req_slot_ids,
                q_buf,
                k_buf,
                v_buf,
                g_buf,
                beta_buf,
                cached_conv_state,
                restore_slot_ids,
                save_slot_ids if need_save_ckpts else None,
                num_seqs,
                eff_max_len,
                1.0 if use_flashinfer else 0.08838834764831845,
                1 if use_flashinfer else 0,
                stream_handle,
            )

            if use_flashinfer:
                state_dtype = ssm_state.dtype
                init_states = _get_or_alloc_buf(
                    prefill_ws, "fi_init", (num_seqs, 4, 128, 128), dtype=state_dtype, device=device
                )
                final_states = _get_or_alloc_buf(
                    prefill_ws, "fi_final", (num_seqs, 4, 128, 128), dtype=state_dtype, device=device
                )
                ext.launch_gdn_ssm_state_gather(
                    ssm_state,
                    cached_ssm_state,
                    restore_slot_ids,
                    query_start_loc,
                    positions,
                    req_slot_ids,
                    init_states,
                    num_seqs,
                    stream_handle,
                )
                cu_i64 = (
                    cu_seqlens_i64[: num_seqs + 1]
                    if cu_seqlens_i64 is not None
                    else query_start_loc[: num_seqs + 1].to(torch.int64)
                )
                state_ckpts: torch.Tensor | None = None
                ckpt_cu: torch.Tensor | None = None
                ckpt_every = 0
                if need_save_ckpts:
                    max_ckpts = total_rows // 64
                    if max_ckpts > 0:
                        seq_lens = query_start_loc[1 : num_seqs + 1] - query_start_loc[:num_seqs]
                        ckpt_counts = torch.div(seq_lens, 64, rounding_mode="floor")
                        ckpt_cu = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
                        torch.cumsum(ckpt_counts, dim=0, out=ckpt_cu[1:])
                        state_ckpts = _get_or_alloc_buf(
                            prefill_ws,
                            "fi_ckpts",
                            (max_ckpts, 4, 128, 128),
                            dtype=state_dtype,
                            device=device,
                        )
                        ckpt_every = 64

                raw_view = raw_out_buf[:total_rows].view(total_rows, 4, 128)
                fi_fn(
                    q_buf,
                    k_buf,
                    v_buf,
                    g=g_buf,
                    beta=beta_buf,
                    scale=0.08838834764831845,
                    initial_state=init_states,
                    output_final_state=True,
                    cu_seqlens=cu_i64,
                    output=raw_view,
                    output_state=final_states,
                    state_checkpoints=state_ckpts,
                    checkpoint_cu_starts=ckpt_cu if ckpt_every > 0 else None,
                    checkpoint_every_n_tokens=ckpt_every,
                )
                ext.launch_gdn_ssm_state_scatter(
                    final_states,
                    ssm_state,
                    state_ckpts,
                    ckpt_cu if ckpt_every > 0 else None,
                    cached_ssm_state if ckpt_every > 0 else None,
                    save_slot_ids if ckpt_every > 0 else None,
                    query_start_loc,
                    req_slot_ids,
                    ckpt_every,
                    num_seqs,
                    stream_handle,
                )
            else:
                max_chunks = triton.cdiv(eff_max_len, 64)
                max_chunk_slots = triton.cdiv(total_rows, 64) + num_seqs + 1
                g_cum = _get_or_alloc_buf(prefill_ws, "wy_g_cum", (total_rows, 4), dtype=torch.float32, device=device)
                w_buf = _get_or_alloc_buf(prefill_ws, "wy_w", (total_rows, 4, 128), dtype=torch.bfloat16, device=device)
                u_buf = _get_or_alloc_buf(prefill_ws, "wy_u", (total_rows, 4, 128), dtype=torch.bfloat16, device=device)
                a_ws = _get_or_alloc_buf(
                    prefill_ws, "wy_a_ws", (max_chunk_slots * 4, 64, 64), dtype=torch.float32, device=device
                )
                _sm120_gdn_chunk_wy_prep_kernel[(num_seqs, max_chunks, 4)](
                    k_buf,
                    v_buf,
                    g_buf,
                    beta_buf,
                    query_start_loc,
                    g_cum,
                    w_buf,
                    u_buf,
                    a_ws,
                    CHUNK=64,
                    num_warps=4,
                )
                has_restore = cached_ssm_state is not None and restore_slot_ids is not None
                _sm120_gdn_chunk_recurrence_kernel[(num_seqs, 4 * 4)](
                    q_buf,
                    k_buf,
                    g_cum,
                    w_buf,
                    u_buf,
                    ssm_state,
                    query_start_loc,
                    positions,
                    req_slot_ids,
                    raw_out_buf,
                    cached_ssm_state if (has_restore or need_save_ckpts) else ssm_state,
                    restore_slot_ids if has_restore else req_slot_ids,
                    save_slot_ids if need_save_ckpts else req_slot_ids,
                    ssm_state.stride(0),
                    ssm_state.stride(1),
                    cached_ssm_state.stride(0) if cached_ssm_state is not None else 0,
                    cached_ssm_state.stride(1) if cached_ssm_state is not None else 0,
                    int(cached_ssm_state.shape[0]) if cached_ssm_state is not None else 0,
                    CHUNK=64,
                    BLOCK_V=32,
                    HAS_RESTORE=has_restore,
                    HAS_SAVE=need_save_ckpts,
                    num_warps=4,
                    num_stages=1,
                )

            ext.launch_gdn_rmsnorm_gated(
                raw_out_buf,
                qkvzba,
                norm_weight,
                gated_out_buf,
                total_rows,
                float(eps),
                gate_mode,
                stream_handle,
            )
            return gated_out_buf

        qk_scratch = (
            qk_norm_buf
            if qk_norm_buf is not None
            else torch.empty((total_rows, 512), dtype=torch.float32, device=qkvzba.device)
        )
        ext.launch_gdn_prefill_vk(
            qkvzba,
            conv_state,
            conv_weight,
            a_log,
            dt_bias,
            ssm_state,
            norm_weight,
            query_start_loc,
            positions,
            req_slot_ids,
            qk_scratch,
            qkv_conv_buf,
            raw_out_buf,
            gated_out_buf,
            cached_conv_state,
            cached_ssm_state,
            restore_slot_ids,
            save_slot_ids,
            num_seqs,
            float(eps),
            stream_handle,
            gate_mode,
        )
        return gated_out_buf

    if cached_conv_state is not None or cached_ssm_state is not None:
        raise RuntimeError(
            "Recurrent prefix checkpointing requires XENGINE_QWEN_ENABLE_FUSED_GDN=1"
        )

    _causal_conv1d_prefill_varlen_kernel[(num_seqs, 1024 // 32)](
        qkvzba,
        conv_state,
        conv_weight,
        query_start_loc,
        positions,
        req_slot_ids,
        qkv_conv_buf,
        qkvzba.stride(0),
        conv_state.stride(0),
        BLOCK_C=32,
        num_warps=2,
    )
    _gated_delta_prefill_varlen_kernel[(num_seqs, 4 * (128 // 4))](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        ssm_state,
        query_start_loc,
        positions,
        req_slot_ids,
        raw_out_buf,
        qkvzba.stride(0),
        ssm_state.stride(0),
        ssm_state.stride(1),
        BLOCK_V=4,
        num_warps=2,
    )
    _rmsnorm_gated_silu_kernel[(total_rows, 4)](
        raw_out_buf,
        qkvzba,
        norm_weight,
        gated_out_buf,
        qkvzba.stride(0),
        eps,
        total_rows,
        USE_SIGMOID=use_sigmoid_gate,
        num_warps=4,
    )
    return gated_out_buf


def linear_attn_prefill_varlen_grouped(
    qkvzba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    a_logs: torch.Tensor,
    dt_biases: torch.Tensor,
    ssm_states: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    gated_out_buf: torch.Tensor,
    num_seqs: int,
    eps: float,
    cached_conv_states: torch.Tensor | None = None,
    cached_ssm_states: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    use_sigmoid_gate: bool = False,
    max_seq_len: int = 0,
    has_save_slots: bool | None = None,
    prefill_ws: dict[str, torch.Tensor] | None = None,
    cu_seqlens_i64: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Multi-group batched FlashInfer GDN prefill (`g > 1` groups in one `chunk_gated_delta_rule`).

    Returns `gated_out_buf[:total_rows]` if batched FlashInfer was executed, else `None`
    so the caller falls back to the per-group loop (e.g., short seqs or APC checkpointing).
    """
    total_rows = int(qkvzba.shape[0])
    n_groups = int(conv_states.shape[0])
    if total_rows == 0 or num_seqs == 0 or n_groups <= 1:
        return None
    if not parse_qwen_fused_gdn_enabled():
        return None
    prefill_mode = parse_qwen_gdn_prefill_mode()
    if prefill_mode not in ("auto", "flashinfer"):
        return None
    eff_max_len = max_seq_len if max_seq_len > 0 else total_rows
    if eff_max_len < 128 and prefill_mode != "flashinfer":
        return None
    if has_save_slots:
        return None
    fi_fn = _flashinfer_gdn_prefill_fn()
    if fi_fn is None:
        return None

    device = qkvzba.device
    ext = get_qwen35_cuda_ext()
    stream_handle = torch.cuda.current_stream(device).cuda_stream
    state_dtype = ssm_states.dtype

    q_tmp = _get_or_alloc_buf(prefill_ws, "q_norm", (total_rows, 2, 128), dtype=torch.bfloat16, device=device)
    k_tmp = _get_or_alloc_buf(prefill_ws, "k_norm", (total_rows, 2, 128), dtype=torch.bfloat16, device=device)
    v_tmp = _get_or_alloc_buf(prefill_ws, "v_conv", (total_rows, 4, 128), dtype=torch.bfloat16, device=device)
    g_tmp = _get_or_alloc_buf(prefill_ws, "g_buf", (total_rows, 4), dtype=torch.float32, device=device)
    b_tmp = _get_or_alloc_buf(prefill_ws, "beta_buf", (total_rows, 4), dtype=torch.float32, device=device)

    q_all = _get_or_alloc_buf(prefill_ws, "grp_q", (total_rows, n_groups, 2, 128), dtype=torch.bfloat16, device=device)
    k_all = _get_or_alloc_buf(prefill_ws, "grp_k", (total_rows, n_groups, 2, 128), dtype=torch.bfloat16, device=device)
    v_all = _get_or_alloc_buf(prefill_ws, "grp_v", (total_rows, n_groups, 4, 128), dtype=torch.bfloat16, device=device)
    g_all = _get_or_alloc_buf(prefill_ws, "grp_g", (total_rows, n_groups, 4), dtype=torch.float32, device=device)
    b_all = _get_or_alloc_buf(prefill_ws, "grp_b", (total_rows, n_groups, 4), dtype=torch.float32, device=device)

    init_tmp = _get_or_alloc_buf(prefill_ws, "fi_init", (num_seqs, 4, 128, 128), dtype=state_dtype, device=device)
    final_tmp = _get_or_alloc_buf(prefill_ws, "fi_final", (num_seqs, 4, 128, 128), dtype=state_dtype, device=device)
    init_all = _get_or_alloc_buf(
        prefill_ws, "grp_fi_init", (num_seqs, n_groups * 4, 128, 128), dtype=state_dtype, device=device
    )
    final_all = _get_or_alloc_buf(
        prefill_ws, "grp_fi_final", (num_seqs, n_groups * 4, 128, 128), dtype=state_dtype, device=device
    )
    raw_all = _get_or_alloc_buf(
        prefill_ws, "grp_raw_out", (total_rows, n_groups * 4, 128), dtype=torch.bfloat16, device=device
    )

    for gi in range(n_groups):
        qkvzba_g = qkvzba[:, gi * 1544 : (gi + 1) * 1544]
        ext.launch_gdn_prefill_conv_prep(
            qkvzba_g,
            conv_states[gi],
            conv_weights[gi],
            a_logs[gi],
            dt_biases[gi],
            query_start_loc,
            positions,
            req_slot_ids,
            q_tmp,
            k_tmp,
            v_tmp,
            g_tmp,
            b_tmp,
            cached_conv_states[gi] if cached_conv_states is not None else None,
            restore_slot_ids,
            None,
            num_seqs,
            eff_max_len,
            1.0,
            1,
            stream_handle,
        )
        q_all[:, gi].copy_(q_tmp)
        k_all[:, gi].copy_(k_tmp)
        v_all[:, gi].copy_(v_tmp)
        g_all[:, gi].copy_(g_tmp)
        b_all[:, gi].copy_(b_tmp)

        ext.launch_gdn_ssm_state_gather(
            ssm_states[gi],
            cached_ssm_states[gi] if cached_ssm_states is not None else None,
            restore_slot_ids,
            query_start_loc,
            positions,
            req_slot_ids,
            init_tmp,
            num_seqs,
            stream_handle,
        )
        init_all[:, gi * 4 : (gi + 1) * 4].copy_(init_tmp)

    cu_i64 = (
        cu_seqlens_i64[: num_seqs + 1]
        if cu_seqlens_i64 is not None
        else query_start_loc[: num_seqs + 1].to(torch.int64)
    )
    fi_fn(
        q_all.view(total_rows, n_groups * 2, 128),
        k_all.view(total_rows, n_groups * 2, 128),
        v_all.view(total_rows, n_groups * 4, 128),
        g=g_all.view(total_rows, n_groups * 4),
        beta=b_all.view(total_rows, n_groups * 4),
        scale=0.08838834764831845,
        initial_state=init_all,
        output_final_state=True,
        cu_seqlens=cu_i64,
        output=raw_all,
        output_state=final_all,
        state_checkpoints=None,
        checkpoint_cu_starts=None,
        checkpoint_every_n_tokens=0,
    )
    for gi in range(n_groups):
        final_tmp.copy_(final_all[:, gi * 4 : (gi + 1) * 4])
        ext.launch_gdn_ssm_state_scatter(
            final_tmp,
            ssm_states[gi],
            None,
            None,
            None,
            None,
            query_start_loc,
            req_slot_ids,
            0,
            num_seqs,
            stream_handle,
        )
    _rmsnorm_gated_grouped_kernel[(total_rows, n_groups * 4)](
        raw_all,
        qkvzba,
        norm_weight,
        gated_out_buf,
        qkvzba.stride(0),
        eps,
        total_rows,
        N_GROUPS=n_groups,
        USE_SIGMOID=use_sigmoid_gate,
        num_warps=4,
    )
    return gated_out_buf[:total_rows]


def linear_attn_spec_verify_grouped(
    qkvzba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    a_logs: torch.Tensor,
    dt_biases: torch.Tensor,
    ssm_states: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    gated_out_buf: torch.Tensor,
    num_seqs: int,
    max_q_len: int,
    eps: float,
    cached_conv_states: torch.Tensor | None = None,
    cached_ssm_states: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    use_sigmoid_gate: bool = False,
    dummy_slot: int = -1,
) -> torch.Tensor | None:
    """Single-launch multi-group (`grid.z = n_groups`) SM120 Cluster-8 GDN chain-MTP verify."""
    total_rows = int(qkvzba.shape[0])
    n_groups = int(conv_states.shape[0])
    if (
        total_rows == 0
        or num_seqs == 0
        or n_groups <= 1
        or not parse_qwen_fused_gdn_enabled()
        or not (1 <= max_q_len <= 16)
        or num_seqs > 16
    ):
        return None
    ext = get_qwen35_cuda_ext()
    stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
    ext.launch_gdn_verify_mtp_vk_grouped(
        qkvzba,
        conv_states,
        conv_weights,
        a_logs,
        dt_biases,
        ssm_states,
        norm_weight,
        query_start_loc,
        positions,
        req_slot_ids,
        gated_out_buf,
        cached_conv_states,
        cached_ssm_states,
        restore_slot_ids,
        save_slot_ids,
        num_seqs,
        float(eps),
        stream_handle,
        1 if use_sigmoid_gate else 0,
        dummy_slot,
    )
    return gated_out_buf[:total_rows]


def linear_attn_spec_verify(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    qkv_conv_buf: torch.Tensor,
    raw_out_buf: torch.Tensor,
    gated_out_buf: torch.Tensor,
    num_seqs: int,
    max_q_len: int,
    eps: float,
    qk_norm_buf: torch.Tensor | None = None,
    cached_conv_state: torch.Tensor | None = None,
    cached_ssm_state: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    use_sigmoid_gate: bool = False,
    use_tree_wy: bool = False,
    tree_parents: np.ndarray | None = None,
    tree_commit_out: dict[str, Any] | None = None,
) -> torch.Tensor:
    """SM120 speculative verification for GatedDeltaNet.

    Dispatches:
      - Chain MTP (`1 <= max_q_len <= 16`, `not use_tree_wy`): single-launch fused CUDA
        `launch_gdn_verify_mtp_vk` fusing conv1d + Q/K L2-norm + `[V, K]` recurrence +
        per-token rollback checkpoints + gated RMSNorm epilogue.
      - Tree-WY (`use_tree_wy=True` or `tree_parents is not None`): snapshot-free
        `gdn_tree_wy_verify` (Ozaki 3-way BF16 split + O(log D) algebraic inversion)
        writing compact `(kn, v, g, beta)` lazy-commit scratch into `tree_commit_out`.
      - Fallback (`max_q_len > 16` or fused GDN disabled): `linear_attn_prefill_varlen`.
    """
    total_rows = qkvzba.shape[0]
    if total_rows == 0 or num_seqs == 0:
        return gated_out_buf
    gate_mode = 1 if use_sigmoid_gate else 0

    if use_tree_wy or tree_parents is not None:
        from xengine_worker.kernels_sm120.tree_gdn import gdn_tree_wy_verify

        ext = get_qwen35_cuda_ext()
        stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
        device = qkvzba.device
        if total_rows != num_seqs * max_q_len:
            raise ValueError(
                f"Tree-WY GDN verify requires uniform width per sequence "
                f"(total_rows={total_rows}, num_seqs={num_seqs}, max_q_len={max_q_len})"
            )
        n_nodes = max_q_len
        # Run conv1d + SiLU on a cloned conv_state so persistent state is only mutated on commit.
        conv_tmp = conv_state.clone()
        _causal_conv1d_prefill_varlen_kernel[(num_seqs, 1024 // 32)](
            qkvzba,
            conv_tmp,
            conv_weight,
            query_start_loc,
            positions,
            req_slot_ids,
            qkv_conv_buf,
            qkvzba.stride(0),
            conv_tmp.stride(0),
            BLOCK_C=32,
            num_warps=2,
        )
        seq_starts = query_start_loc[:num_seqs].to(torch.int64)
        seq_slots = req_slot_ids.index_select(0, seq_starts).to(torch.int32)
        seq_start_pos = positions.index_select(0, seq_starts).to(torch.int32)
        h0_indices = torch.where(
            seq_start_pos == 0,
            torch.full_like(seq_slots, -1),
            seq_slots,
        )
        if tree_parents is not None:
            p_arr = np.asarray(tree_parents, dtype=np.int32)
            if p_arr.ndim == 1:
                p_arr = np.broadcast_to(p_arr[None, :], (num_seqs, n_nodes)).copy()
            parents_gpu = torch.from_numpy(p_arr).to(
                device=device, dtype=torch.int32, non_blocking=True
            )
        else:
            chain = torch.arange(-1, n_nodes - 1, dtype=torch.int32, device=device)
            parents_gpu = chain.unsqueeze(0).expand(num_seqs, n_nodes).contiguous()

        scratch_rows = torch.arange(num_seqs, dtype=torch.int32, device=device)
        kn_buf = torch.empty((num_seqs, n_nodes, 2, 128), dtype=torch.float32, device=device)
        v_buf = torch.empty((num_seqs, n_nodes, 4, 128), dtype=torch.float32, device=device)
        g_buf = torch.empty((num_seqs, n_nodes, 4), dtype=torch.float32, device=device)
        beta_buf = torch.empty((num_seqs, n_nodes, 4), dtype=torch.float32, device=device)

        q_view = qkv_conv_buf[:total_rows, :256].view(total_rows, 2, 128).contiguous()
        k_view = qkv_conv_buf[:total_rows, 256:512].view(total_rows, 2, 128).contiguous()
        v_view = qkv_conv_buf[:total_rows, 512:1024].view(total_rows, 4, 128).contiguous()
        b_view = qkvzba[:total_rows, 1536:1540].contiguous()
        a_view = qkvzba[:total_rows, 1540:1544].contiguous()
        raw_view = raw_out_buf[:total_rows].view(total_rows, 4, 128)

        gdn_tree_wy_verify(
            a_log=a_log,
            a=a_view,
            dt_bias=dt_bias.float(),
            q=q_view,
            k=k_view,
            v=v_view,
            b=b_view,
            ssm_states=ssm_state,
            cache_indices=h0_indices,
            parents=parents_gpu,
            scratch_rows=scratch_rows,
            kn_buf=kn_buf,
            v_buf=v_buf,
            g_buf=g_buf,
            beta_buf=beta_buf,
            n_nodes=n_nodes,
            out=raw_view,
        )
        if tree_commit_out is not None:
            tree_commit_out["batch"] = {
                "num_seqs": num_seqs,
                "n_nodes": n_nodes,
                "seq_slots": seq_slots,
                "seq_start_pos": seq_start_pos,
                "scratch_rows": scratch_rows,
                "kn_buf": kn_buf,
                "v_buf": v_buf,
                "g_buf": g_buf,
                "beta_buf": beta_buf,
                "qkv_in": qkvzba[:total_rows, :1024].detach().clone(),
            }
        ext.launch_gdn_rmsnorm_gated(
            raw_out_buf,
            qkvzba,
            norm_weight,
            gated_out_buf,
            total_rows,
            float(eps),
            gate_mode,
            stream_handle,
        )
        return gated_out_buf

    if parse_qwen_fused_gdn_enabled() and 1 <= max_q_len <= 16 and num_seqs <= 16:
        ext = get_qwen35_cuda_ext()
        stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
        ext.launch_gdn_verify_mtp_vk(
            qkvzba,
            conv_state,
            conv_weight,
            a_log,
            dt_bias,
            ssm_state,
            norm_weight,
            query_start_loc,
            positions,
            req_slot_ids,
            gated_out_buf,
            cached_conv_state,
            cached_ssm_state,
            restore_slot_ids,
            save_slot_ids,
            num_seqs,
            float(eps),
            stream_handle,
            gate_mode,
        )
        return gated_out_buf

    return linear_attn_prefill_varlen(
        qkvzba,
        conv_state,
        conv_weight,
        a_log,
        dt_bias,
        ssm_state,
        norm_weight,
        query_start_loc,
        positions,
        req_slot_ids,
        qkv_conv_buf=qkv_conv_buf,
        raw_out_buf=raw_out_buf,
        gated_out_buf=gated_out_buf,
        num_seqs=num_seqs,
        eps=eps,
        qk_norm_buf=qk_norm_buf,
        cached_conv_state=cached_conv_state,
        cached_ssm_state=cached_ssm_state,
        restore_slot_ids=restore_slot_ids,
        save_slot_ids=save_slot_ids,
        use_sigmoid_gate=use_sigmoid_gate,
        max_seq_len=max_q_len,
    )


@triton.jit
def _sm120_tree_conv_commit_kernel(
    conv_state_ptr,
    qkv_in_ptr,
    seq_slots_ptr,
    seq_start_pos_ptr,
    accepted_paths_ptr,
    commit_lengths_ptr,
    stride_conv_slot,
    stride_qkv_row,
    n_nodes,
    BLOCK_C: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < 1024

    slot = tl.load(seq_slots_ptr + seq_idx).to(tl.int64)
    start_pos = tl.load(seq_start_pos_ptr + seq_idx).to(tl.int32)
    n_acc = tl.load(commit_lengths_ptr + seq_idx).to(tl.int32)
    st_base = conv_state_ptr + slot * stride_conv_slot + c * 3

    if start_pos == 0:
        prev1 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
        prev2 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
    else:
        prev1 = tl.load(st_base + 1, mask=mask, other=0.0).to(tl.bfloat16)
        prev2 = tl.load(st_base + 2, mask=mask, other=0.0).to(tl.bfloat16)

    if n_acc <= 0:
        if start_pos == 0:
            z = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
            tl.store(st_base + 0, z, mask=mask)
            tl.store(st_base + 1, z, mask=mask)
            tl.store(st_base + 2, z, mask=mask)
        return

    base_row = seq_idx * n_nodes
    p_last = tl.load(accepted_paths_ptr + seq_idx * n_nodes + (n_acc - 1)).to(tl.int64)
    s2 = tl.load(qkv_in_ptr + (base_row + p_last) * stride_qkv_row + c, mask=mask, other=0.0).to(
        tl.bfloat16
    )
    if n_acc >= 2:
        p_m2 = tl.load(accepted_paths_ptr + seq_idx * n_nodes + (n_acc - 2)).to(tl.int64)
        s1 = tl.load(qkv_in_ptr + (base_row + p_m2) * stride_qkv_row + c, mask=mask, other=0.0).to(
            tl.bfloat16
        )
    else:
        s1 = prev2
    if n_acc >= 3:
        p_m3 = tl.load(accepted_paths_ptr + seq_idx * n_nodes + (n_acc - 3)).to(tl.int64)
        s0 = tl.load(qkv_in_ptr + (base_row + p_m3) * stride_qkv_row + c, mask=mask, other=0.0).to(
            tl.bfloat16
        )
    elif n_acc == 2:
        s0 = prev2
    else:
        s0 = prev1

    tl.store(st_base + 0, s0, mask=mask)
    tl.store(st_base + 1, s1, mask=mask)
    tl.store(st_base + 2, s2, mask=mask)


@triton.jit
def _sm120_zero_init_ssm_slots_kernel(
    ssm_state_ptr,
    seq_slots_ptr,
    seq_start_pos_ptr,
    stride_ssm_slot,
    stride_ssm_head,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    hv = tl.program_id(1).to(tl.int64)
    v_blk = tl.program_id(2).to(tl.int64)
    start_pos = tl.load(seq_start_pos_ptr + seq_idx).to(tl.int32)
    if start_pos != 0:
        return
    slot = tl.load(seq_slots_ptr + seq_idx).to(tl.int64)
    offs_v = v_blk * 16 + tl.arange(0, 16)
    offs_k = tl.arange(0, 128)
    ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + hv * stride_ssm_head
        + offs_v[:, None] * 128
        + offs_k[None, :]
    )
    tl.store(ptrs, tl.zeros([16, 128], dtype=ssm_state_ptr.dtype.element_ty))


def linear_attn_tree_commit(
    *,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    batch_commit: dict[str, Any],
    accepted_paths: np.ndarray,
    commit_lengths: np.ndarray,
) -> None:
    """Apply batched snapshot-free lazy commit for verified sequences' accepted paths."""
    from xengine_worker.kernels_sm120.tree_gdn import gdn_tree_lazy_commit

    device = ssm_state.device
    num_seqs = int(batch_commit["num_seqs"])
    n_nodes = int(batch_commit["n_nodes"])
    seq_slots: torch.Tensor = batch_commit["seq_slots"]
    seq_start_pos: torch.Tensor = batch_commit["seq_start_pos"]

    _sm120_zero_init_ssm_slots_kernel[(num_seqs, 4, 8)](
        ssm_state,
        seq_slots,
        seq_start_pos,
        ssm_state.stride(0),
        ssm_state.stride(1),
        num_warps=4,
    )

    paths_gpu = torch.from_numpy(np.asarray(accepted_paths, dtype=np.int32)).to(
        device=device, non_blocking=True
    )
    lens_gpu = torch.from_numpy(np.asarray(commit_lengths, dtype=np.int32)).to(
        device=device, non_blocking=True
    )
    gdn_tree_lazy_commit(
        ssm_states=ssm_state,
        cache_indices=seq_slots,
        scratch_rows=batch_commit["scratch_rows"],
        accepted_paths=paths_gpu,
        commit_lengths=lens_gpu,
        kn_buf=batch_commit["kn_buf"],
        v_buf=batch_commit["v_buf"],
        g_buf=batch_commit["g_buf"],
        beta_buf=batch_commit["beta_buf"],
        n_nodes=n_nodes,
    )
    qkv_in: torch.Tensor = batch_commit["qkv_in"]
    _sm120_tree_conv_commit_kernel[(num_seqs, 1024 // 128)](
        conv_state,
        qkv_in,
        seq_slots,
        seq_start_pos,
        paths_gpu,
        lens_gpu,
        conv_state.stride(0),
        qkv_in.stride(0),
        n_nodes,
        BLOCK_C=128,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 5. Sparse MoE (256 experts, top-8 softmax router + shared expert, TP=8 inter=64)
# ---------------------------------------------------------------------------


@triton.jit
def _router_softmax256_topk8_and_shared_act_kernel(
    router_shared_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    shared_gate_scale_ptr,
    shared_inter_ptr,
    stride_rs_row,
    num_active_rows,
    INTER_LOCAL: tl.constexpr = 64,
    PACKED: tl.constexpr = False,
):
    # router_shared row (264 + 2 * INTER_LOCAL cols):
    # [0:256]                                  router logits
    # [256]                                    shared_expert_gate logit (padded to [256:264])
    # [264 : 264 + INTER_LOCAL]                shared_expert gate_proj
    # [264 + INTER_LOCAL : 264 + 2*INTER_LOCAL] shared_expert up_proj
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, 256)
    c_inter = tl.arange(0, INTER_LOCAL)

    if row >= num_active_rows:
        for k in tl.static_range(0, 8):
            tl.store(topk_ids_ptr + row * 8 + k, 256)
            tl.store(topk_weights_ptr + row * 8 + k, tl.zeros([], dtype=tl.bfloat16))
        tl.store(shared_gate_scale_ptr + row, 0.0)
        tl.store(
            shared_inter_ptr + row * INTER_LOCAL + c_inter,
            tl.zeros([INTER_LOCAL], dtype=tl.bfloat16),
        )
        return

    base = router_shared_ptr + row * stride_rs_row
    logits = tl.load(base + e).to(tl.float32)
    max_l = tl.max(logits, axis=0)
    exp_l = tl.exp(logits - max_l)
    probs = exp_l / tl.sum(exp_l, axis=0)

    k8 = tl.arange(0, 8)
    top_vals = tl.zeros([8], dtype=tl.float32)
    top_ids = tl.full([8], 256, dtype=tl.int32)
    # Nonnegative finite FP32 probabilities sort by their bit patterns.
    # Smaller expert IDs win ties. Offset by one so zero can mark a removed
    # expert even when softmax underflows to zero for the remaining experts.
    if PACKED:
        cur = (probs.to(tl.int32, bitcast=True).to(tl.int64) << 8) + (256 - e)
    else:
        cur = probs
    w_sum = 0.0
    for k in tl.static_range(0, 8):
        if PACKED:
            best = tl.max(cur, axis=0)
            raw = best - 1
            best_idx = 255 - (raw & 255).to(tl.int32)
            best_val = (raw >> 8).to(tl.int32).to(tl.float32, bitcast=True)
            cur = tl.where(cur == best, 0, cur)
        else:
            best_val = tl.max(cur, axis=0)
            is_best = cur == best_val
            best_idx = tl.min(tl.where(is_best, e, 256), axis=0).to(tl.int32)
            cur = tl.where(e == best_idx, -1.0, cur)
        top_vals = tl.where(k8 == k, best_val, top_vals)
        top_ids = tl.where(k8 == k, best_idx, top_ids)
        w_sum += best_val

    w_denom = tl.where(w_sum > 0.0, w_sum, 1.0)
    tl.store(topk_ids_ptr + row * 8 + k8, top_ids)
    tl.store(topk_weights_ptr + row * 8 + k8, (top_vals / w_denom).to(tl.bfloat16))

    sg_logit = tl.load(base + 256).to(tl.float32)
    tl.store(shared_gate_scale_ptr + row, tl.sigmoid(sg_logit))

    sh_gate = tl.load(base + 264 + c_inter).to(tl.float32)
    sh_up = tl.load(base + 264 + INTER_LOCAL + c_inter).to(tl.float32)
    sh_act = (sh_gate * tl.sigmoid(sh_gate)) * sh_up
    tl.store(shared_inter_ptr + row * INTER_LOCAL + c_inter, sh_act.to(tl.bfloat16))


@triton.jit
def _fused_moe_gate_up_silu_kernel(
    x_ptr,
    w_gate_up_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 64,
    UP_FIRST: tl.constexpr = False,
):
    tile_id = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    tok_ids = tl.where(valid_m, pair_ids // 8, 0)

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_expert_base = w_gate_up_ptr + expert_id * stride_we
    gate_n = (INTER_LOCAL + offs_n) if UP_FIRST else offs_n
    up_n = offs_n if UP_FIRST else (INTER_LOCAL + offs_n)

    acc_gate = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k_off in range(0, 2048, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wg_tile = tl.load(w_expert_base + gate_n[:, None] * stride_wn + offs_k[None, :])
        wu_tile = tl.load(w_expert_base + up_n[:, None] * stride_wn + offs_k[None, :])
        acc_gate += tl.dot(x_tile, tl.trans(wg_tile))
        acc_up += tl.dot(x_tile, tl.trans(wu_tile))

    act = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
    tl.store(
        moe_inter_ptr + pair_ids[:, None] * INTER_LOCAL + offs_n[None, :],
        act.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _fused_moe_down_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    stride_we,
    stride_wn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 64,
):
    tile_id = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k_off in range(0, INTER_LOCAL, 64):
        offs_k = k_off + tl.arange(0, 64)
        inter_tile = tl.load(
            moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wd_tile = tl.load(
            w_down_ptr + expert_id * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :]
        )
        acc += tl.dot(inter_tile, tl.trans(wd_tile))

    weights = tl.load(topk_weights_ptr + safe_pairs, mask=valid_m, other=0.0).to(tl.float32)
    out_tile = acc * weights[:, None]
    tl.store(
        pair_out_ptr + safe_pairs[:, None] * 2048 + offs_n[None, :],
        out_tile.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _moe_combine_top8_and_shared_kernel(
    pair_out_ptr,
    shared_out_ptr,
    shared_gate_scale_ptr,
    out_ptr,
    num_active_rows,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)

    if row >= num_active_rows:
        tl.store(out_ptr + row * 2048 + cols, tl.zeros([BLOCK_COL], dtype=tl.bfloat16))
        return

    acc = tl.zeros([BLOCK_COL], dtype=tl.float32)
    pair_base = pair_out_ptr + row * 8 * 2048 + cols
    for k in tl.static_range(0, 8):
        acc += tl.load(pair_base + k * 2048).to(tl.float32)

    sh_scale = tl.load(shared_gate_scale_ptr + row).to(tl.float32)
    sh_val = tl.load(shared_out_ptr + row * 2048 + cols).to(tl.float32)
    total = acc + sh_scale * sh_val
    tl.store(out_ptr + row * 2048 + cols, total.to(tl.bfloat16))


@triton.jit
def _add_shared_expert_inplace_kernel(
    moe_out_ptr,
    shared_out_ptr,
    shared_gate_scale_ptr,
    num_active_rows,
    BLOCK_COL: tl.constexpr = 512,
    HIDDEN: tl.constexpr = 2048,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)
    if row >= num_active_rows:
        tl.store(moe_out_ptr + row * HIDDEN + cols, tl.zeros([BLOCK_COL], dtype=tl.bfloat16))
        return
    base = tl.load(moe_out_ptr + row * HIDDEN + cols).to(tl.float32)
    sh_scale = tl.load(shared_gate_scale_ptr + row).to(tl.float32)
    sh_val = tl.load(shared_out_ptr + row * HIDDEN + cols).to(tl.float32)
    tl.store(moe_out_ptr + row * HIDDEN + cols, (base + sh_scale * sh_val).to(tl.bfloat16))


@triton.jit
def _moe_gate_up_silu_gemv_kernel(
    x_ptr,
    w_gate_up_ptr,
    topk_ids_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 64,
    UP_FIRST: tl.constexpr = False,
):
    pair = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    tok = pair // 8
    expert_id = tl.load(topk_ids_ptr + pair).to(tl.int64)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)

    # Inactive rows carry the sentinel expert id 256 from the router kernel.
    if expert_id >= 256:
        tl.store(
            moe_inter_ptr + pair * INTER_LOCAL + offs_n,
            tl.zeros([BLOCK_N], dtype=tl.bfloat16),
        )
        return

    w_expert_base = w_gate_up_ptr + expert_id * stride_we
    gate_n = (INTER_LOCAL + offs_n) if UP_FIRST else offs_n
    up_n = offs_n if UP_FIRST else (INTER_LOCAL + offs_n)
    acc_gate = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
    for k_off in range(0, 2048, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + tok * stride_x_row + offs_k).to(tl.float32)
        wg = tl.load(w_expert_base + gate_n[:, None] * stride_wn + offs_k[None, :]).to(tl.float32)
        wu = tl.load(w_expert_base + up_n[:, None] * stride_wn + offs_k[None, :]).to(tl.float32)
        acc_gate += wg * x[None, :]
        acc_up += wu * x[None, :]
    gate = tl.sum(acc_gate, 1)
    up = tl.sum(acc_up, 1)
    act = (gate * tl.sigmoid(gate)) * up
    tl.store(moe_inter_ptr + pair * INTER_LOCAL + offs_n, act.to(tl.bfloat16))


@triton.jit
def _moe_down_combine_gemv_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    shared_out_ptr,
    shared_gate_scale_ptr,
    out_ptr,
    stride_we,
    stride_wn,
    num_active_rows,
    BLOCK_N: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 64,
):
    row = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)

    if row >= num_active_rows:
        tl.store(out_ptr + row * 2048 + offs_n, tl.zeros([BLOCK_N], dtype=tl.bfloat16))
        return

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k in tl.static_range(0, 8):
        pair = row * 8 + k
        expert_id = tl.load(topk_ids_ptr + pair).to(tl.int64)
        valid = expert_id < 256
        safe_expert = tl.where(valid, expert_id, 0)
        weight = tl.where(valid, tl.load(topk_weights_ptr + pair).to(tl.float32), 0.0)
        pair_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for k_off in range(0, INTER_LOCAL, 64):
            offs_k = k_off + tl.arange(0, 64)
            inter = tl.load(moe_inter_ptr + pair * INTER_LOCAL + offs_k).to(tl.float32)
            wd = tl.load(
                w_down_ptr
                + safe_expert * stride_we
                + offs_n[:, None] * stride_wn
                + offs_k[None, :]
            ).to(tl.float32)
            pair_acc += tl.sum(wd * inter[None, :], 1)
        acc += weight * pair_acc

    sh_scale = tl.load(shared_gate_scale_ptr + row).to(tl.float32)
    sh_val = tl.load(shared_out_ptr + row * 2048 + offs_n).to(tl.float32)
    tl.store(out_ptr + row * 2048 + offs_n, (acc + sh_scale * sh_val).to(tl.bfloat16))


@triton.jit
def _moe_gate_up_silu_fp8_block128_gemv_kernel(
    x_ptr,
    w_gate_up_ptr,
    w_gate_up_scale_ptr,
    topk_ids_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    stride_wse,
    stride_wsn,
    BLOCK_N: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 256,
    SCALE_N: tl.constexpr = 2,
):
    pair = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    tok = pair // 8
    expert_id = tl.load(topk_ids_ptr + pair).to(tl.int64)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)

    if expert_id >= 256:
        tl.store(
            moe_inter_ptr + pair * INTER_LOCAL + offs_n,
            tl.zeros([BLOCK_N], dtype=tl.bfloat16),
        )
        return

    n_blk_s = (n_blk * BLOCK_N) // 128
    w_expert_base = w_gate_up_ptr + expert_id * stride_we
    ws_expert_base = w_gate_up_scale_ptr + expert_id * stride_wse
    acc_gate = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_N], dtype=tl.float32)
    for kb in range(0, 16):
        offs_k = kb * 128 + tl.arange(0, 128)
        x = tl.load(x_ptr + tok * stride_x_row + offs_k).to(tl.float32)
        wg = tl.load(w_expert_base + offs_n[:, None] * stride_wn + offs_k[None, :]).to(tl.float32)
        wu = tl.load(
            w_expert_base + (INTER_LOCAL + offs_n[:, None]) * stride_wn + offs_k[None, :]
        ).to(tl.float32)
        sg = tl.load(ws_expert_base + n_blk_s * stride_wsn + kb).to(tl.float32)
        su = tl.load(ws_expert_base + (SCALE_N + n_blk_s) * stride_wsn + kb).to(tl.float32)
        acc_gate += tl.sum(wg * x[None, :], 1) * sg
        acc_up += tl.sum(wu * x[None, :], 1) * su
    act = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
    tl.store(moe_inter_ptr + pair * INTER_LOCAL + offs_n, act.to(tl.bfloat16))


@triton.jit
def _moe_down_combine_fp8_block128_gemv_kernel(
    moe_inter_ptr,
    w_down_ptr,
    w_down_scale_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    shared_out_ptr,
    shared_gate_scale_ptr,
    out_ptr,
    stride_we,
    stride_wn,
    stride_wse,
    stride_wsn,
    num_active_rows,
    BLOCK_N: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 256,
):
    row = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)

    if row >= num_active_rows:
        tl.store(out_ptr + row * 2048 + offs_n, tl.zeros([BLOCK_N], dtype=tl.bfloat16))
        return

    n_blk_s = (n_blk * BLOCK_N) // 128
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k in tl.static_range(0, 8):
        pair = row * 8 + k
        expert_id = tl.load(topk_ids_ptr + pair).to(tl.int64)
        valid = expert_id < 256
        safe_expert = tl.where(valid, expert_id, 0)
        weight = tl.where(valid, tl.load(topk_weights_ptr + pair).to(tl.float32), 0.0)
        pair_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        ws_exp_base = w_down_scale_ptr + safe_expert * stride_wse + n_blk_s * stride_wsn
        for k_off in range(0, INTER_LOCAL, 64):
            offs_k = k_off + tl.arange(0, 64)
            inter = tl.load(moe_inter_ptr + pair * INTER_LOCAL + offs_k).to(tl.float32)
            wd = tl.load(
                w_down_ptr
                + safe_expert * stride_we
                + offs_n[:, None] * stride_wn
                + offs_k[None, :]
            ).to(tl.float32)
            sd = tl.load(ws_exp_base + (k_off // 128)).to(tl.float32)
            pair_acc += tl.sum(wd * inter[None, :], 1) * sd
        acc += weight * pair_acc

    sh_scale = tl.load(shared_gate_scale_ptr + row).to(tl.float32)
    sh_val = tl.load(shared_out_ptr + row * 2048 + offs_n).to(tl.float32)
    tl.store(out_ptr + row * 2048 + offs_n, (acc + sh_scale * sh_val).to(tl.bfloat16))


@triton.jit
def _fused_moe_gate_up_silu_fp8_block128_kernel(
    x_ptr,
    w_gate_up_ptr,
    w_gate_up_scale_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    stride_wse,
    stride_wsn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 256,
    SCALE_N: tl.constexpr = 2,
):
    tile_id = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    tok_ids = tl.where(valid_m, pair_ids // 8, 0)

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    n_blk_s = (col_blk * BLOCK_N) // 128
    w_expert_base = w_gate_up_ptr + expert_id * stride_we
    ws_expert_base = w_gate_up_scale_ptr + expert_id * stride_wse

    acc_gate = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for kb in range(0, 16):
        offs_k = kb * 128 + tl.arange(0, 128)
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wg_tile = tl.load(w_expert_base + offs_n[:, None] * stride_wn + offs_k[None, :]).to(
            tl.bfloat16
        )
        wu_tile = tl.load(
            w_expert_base + (INTER_LOCAL + offs_n[:, None]) * stride_wn + offs_k[None, :]
        ).to(tl.bfloat16)
        sg = tl.load(ws_expert_base + n_blk_s * stride_wsn + kb).to(tl.float32)
        su = tl.load(ws_expert_base + (SCALE_N + n_blk_s) * stride_wsn + kb).to(tl.float32)
        acc_gate += tl.dot(x_tile, tl.trans(wg_tile)) * sg
        acc_up += tl.dot(x_tile, tl.trans(wu_tile)) * su

    act = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
    tl.store(
        moe_inter_ptr + pair_ids[:, None] * INTER_LOCAL + offs_n[None, :],
        act.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _fused_moe_down_fp8_block128_kernel(
    moe_inter_ptr,
    w_down_ptr,
    w_down_scale_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    stride_we,
    stride_wn,
    stride_wse,
    stride_wsn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INTER_LOCAL: tl.constexpr = 256,
):
    tile_id = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    n_blk_s = (n_blk * BLOCK_N) // 128
    ws_exp_base = w_down_scale_ptr + expert_id * stride_wse + n_blk_s * stride_wsn
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k_off in range(0, INTER_LOCAL, 64):
        offs_k = k_off + tl.arange(0, 64)
        inter_tile = tl.load(
            moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wd_tile = tl.load(
            w_down_ptr + expert_id * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :]
        ).to(tl.bfloat16)
        sd = tl.load(ws_exp_base + (k_off // 128)).to(tl.float32)
        acc += tl.dot(inter_tile, tl.trans(wd_tile)) * sd

    weights = tl.load(topk_weights_ptr + safe_pairs, mask=valid_m, other=0.0).to(tl.float32)
    out_tile = acc * weights[:, None]
    tl.store(
        pair_out_ptr + safe_pairs[:, None] * 2048 + offs_n[None, :],
        out_tile.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _skinny_linear_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    num_rows,
    n_out,
    stride_x_row,
    stride_w_row,
    stride_out_row,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n_blk = tl.program_id(0).to(tl.int64)
    offs_m = tl.arange(0, 16)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < num_rows
    mask_n = offs_n < n_out
    acc = tl.zeros([16, BLOCK_N], dtype=tl.float32)
    for k_off in range(0, K, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_x_row + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * stride_w_row + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc += tl.dot(x_tile, tl.trans(w_tile))
    tl.store(
        out_ptr + offs_m[:, None] * stride_out_row + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


SKINNY_LINEAR_MAX_ROWS = 16
MOE_GEMV_MAX_ROWS = 4


def skinny_linear(x: torch.Tensor, w: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """`out = x @ w.T` for decode-sized row counts (CUDA-Graph-safe).

    On sm_120 cuBLAS routes 2 <= M <= 16 BF16 GEMMs with K=2048 to sm80 wmma 16x16 tiles
    that run ~2x slower than its own M=1 GEMV; a single 16-row tile keeps these
    projections memory-bound for those buckets. M=1 stays on the cuBLAS GEMV: it is only
    slightly slower and keeps single-sequence greedy decoding within the 2-ULP vLLM
    parity gate of `test_qwen35_e2e_tp8.py`.
    """
    rows = x.shape[0]
    n_out, k = w.shape
    if rows == 1 or rows > SKINNY_LINEAR_MAX_ROWS or k % 256 != 0:
        return torch.matmul(x, w.t(), out=out)
    _skinny_linear_kernel[(triton.cdiv(n_out, 16),)](
        x,
        w,
        out,
        rows,
        n_out,
        x.stride(0),
        w.stride(0),
        out.stride(0),
        K=k,
        BLOCK_N=16,
        BLOCK_K=256,
        num_warps=4,
        num_stages=3,
    )
    return out


def max_moe_tiles_for_rows(rows: int) -> int:
    """Deterministic upper bound on non-empty 16-token expert tiles for `rows * 8` pairs."""
    pairs = rows * 8
    return min(pairs, (pairs // 16) + 256)


def sparse_moe_tp8_forward(
    normed_x: torch.Tensor,
    w_router_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_experts_gate_up: torch.Tensor,
    w_experts_down: torch.Tensor,
    *,
    router_shared_buf: torch.Tensor,
    topk_ids_buf: torch.Tensor,
    topk_weights_buf: torch.Tensor,
    shared_gate_scale_buf: torch.Tensor,
    shared_inter_buf: torch.Tensor,
    shared_out_buf: torch.Tensor,
    sorted_pair_ids_buf: torch.Tensor,
    expert_ids_per_tile_buf: torch.Tensor,
    num_valid_tiles_buf: torch.Tensor,
    moe_inter_buf: torch.Tensor,
    pair_out_buf: torch.Tensor,
    moe_out_buf: torch.Tensor,
    num_active_rows: int,
    w_experts_gate_up_scale: torch.Tensor | None = None,
    w_experts_down_scale: torch.Tensor | None = None,
    offload_staging: tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
    ]
    | None = None,
    fc1_up_first: bool = False,
) -> torch.Tensor:
    """Execute Qwen3_5 / Qwen4 SparseMoeBlock local TP shard (TP in {1,2,4,8}, BF16 & FP8 block-128)."""
    rows = normed_x.shape[0]
    inter_local = int(w_shared_down.shape[1])
    if inter_local not in (64, 128, 256, 512):
        raise ValueError(f"Unsupported local MoE intermediate width: {inter_local}")
    if 2 <= rows <= MOE_GEMV_MAX_ROWS:
        skinny_linear(normed_x, w_router_shared_gu, out=router_shared_buf[:rows])
    else:
        torch.matmul(normed_x, w_router_shared_gu.t(), out=router_shared_buf[:rows])
    _router_softmax256_topk8_and_shared_act_kernel[(rows,)](
        router_shared_buf,
        topk_ids_buf,
        topk_weights_buf,
        shared_gate_scale_buf,
        shared_inter_buf,
        router_shared_buf.stride(0),
        num_active_rows,
        INTER_LOCAL=inter_local,
        PACKED=rows == 8 and inter_local == 64,
        num_warps=4,
    )
    torch.matmul(shared_inter_buf[:rows], w_shared_down.t(), out=shared_out_buf[:rows])

    active_topk_ids = topk_ids_buf
    eff_w_gu = w_experts_gate_up
    eff_w_d = w_experts_down
    eff_w_gu_s = w_experts_gate_up_scale
    eff_w_d_s = w_experts_down_scale
    if w_experts_gate_up.device.type == "cpu":
        if offload_staging is None:
            raise ValueError("Host-offloaded experts require `offload_staging` GPU buffers")
        staging_gu, staging_gu_s, staging_d, staging_d_s, remapped_ids = offload_staging
        raw_ids = topk_ids_buf[: rows * 8]
        valid_mask = raw_ids < 256
        active_ids = raw_ids[valid_mask]
        uniq_gpu, inv = torch.unique(active_ids, return_inverse=True)
        n_uniq = int(uniq_gpu.numel())
        if n_uniq > 0:
            uniq_cpu = uniq_gpu.to(device="cpu", dtype=torch.int64)
            staging_gu[:n_uniq].copy_(
                w_experts_gate_up.index_select(0, uniq_cpu), non_blocking=True
            )
            staging_d[:n_uniq].copy_(
                w_experts_down.index_select(0, uniq_cpu), non_blocking=True
            )
            if (
                w_experts_gate_up_scale is not None
                and w_experts_down_scale is not None
                and staging_gu_s is not None
                and staging_d_s is not None
            ):
                staging_gu_s[:n_uniq].copy_(
                    w_experts_gate_up_scale.index_select(0, uniq_cpu), non_blocking=True
                )
                staging_d_s[:n_uniq].copy_(
                    w_experts_down_scale.index_select(0, uniq_cpu), non_blocking=True
                )
        remapped_slice = remapped_ids[: rows * 8]
        remapped_slice.fill_(256)
        if n_uniq > 0:
            remapped_slice[valid_mask] = inv.to(dtype=remapped_slice.dtype)
        active_topk_ids = remapped_ids
        eff_w_gu = staging_gu
        eff_w_d = staging_d
        eff_w_gu_s = staging_gu_s
        eff_w_d_s = staging_d_s

    is_fp8 = eff_w_gu.dtype == torch.float8_e4m3fn
    if is_fp8:
        if eff_w_gu_s is None or eff_w_d_s is None:
            raise ValueError("FP8 block-128 MoE weights require gate_up and down scale tensors")
        scale_n = max(1, inter_local // 128)

    if rows <= MOE_GEMV_MAX_ROWS:
        # With <= 32 routed pairs every 16-row expert tile holds ~1 valid row, so the tiled
        # path wastes most of each tile and launches too few CTAs; per-pair GEMVs skip the
        # align pass and fuse down-projection with the top-8 + shared-expert combine.
        if is_fp8:
            assert eff_w_gu_s is not None and eff_w_d_s is not None
            _moe_gate_up_silu_fp8_block128_gemv_kernel[(rows * 8, inter_local // 4)](
                normed_x,
                eff_w_gu,
                eff_w_gu_s,
                active_topk_ids,
                moe_inter_buf,
                normed_x.stride(0),
                eff_w_gu.stride(0),
                eff_w_gu.stride(1),
                eff_w_gu_s.stride(0),
                eff_w_gu_s.stride(1),
                BLOCK_N=4,
                INTER_LOCAL=inter_local,
                SCALE_N=scale_n,
                num_warps=4,
            )
            _moe_down_combine_fp8_block128_gemv_kernel[(rows, 2048 // 32)](
                moe_inter_buf,
                eff_w_d,
                eff_w_d_s,
                active_topk_ids,
                topk_weights_buf,
                shared_out_buf,
                shared_gate_scale_buf,
                moe_out_buf,
                eff_w_d.stride(0),
                eff_w_d.stride(1),
                eff_w_d_s.stride(0),
                eff_w_d_s.stride(1),
                num_active_rows,
                BLOCK_N=32,
                INTER_LOCAL=inter_local,
                num_warps=2,
            )
        else:
            _moe_gate_up_silu_gemv_kernel[(rows * 8, inter_local // 4)](
                normed_x,
                eff_w_gu,
                active_topk_ids,
                moe_inter_buf,
                normed_x.stride(0),
                eff_w_gu.stride(0),
                eff_w_gu.stride(1),
                BLOCK_N=4,
                BLOCK_K=512,
                INTER_LOCAL=inter_local,
                UP_FIRST=fc1_up_first,
                num_warps=4,
            )
            _moe_down_combine_gemv_kernel[(rows, 2048 // 16)](
                moe_inter_buf,
                eff_w_d,
                active_topk_ids,
                topk_weights_buf,
                shared_out_buf,
                shared_gate_scale_buf,
                moe_out_buf,
                eff_w_d.stride(0),
                eff_w_d.stride(1),
                num_active_rows,
                BLOCK_N=16,
                INTER_LOCAL=inter_local,
                num_warps=2,
            )
        return moe_out_buf[:rows]

    if not is_fp8 and fc1_up_first and rows >= 2048 and w_experts_gate_up.is_cuda:
        fi_moe = _flashinfer_cutlass_moe_fn()
        if fi_moe is not None:
            tw_f32 = (
                topk_weights_buf[: rows * 8].view(rows, 8)
                if topk_weights_buf.dtype == torch.float32
                else topk_weights_buf[: rows * 8].view(rows, 8).to(torch.float32)
            )
            fi_moe(
                normed_x,
                active_topk_ids[: rows * 8].view(rows, 8),
                tw_f32,
                eff_w_gu,
                eff_w_d,
                output_dtype=torch.bfloat16,
                quant_scales=[],
                output=moe_out_buf[:rows],
            )
            _add_shared_expert_inplace_kernel[(rows, 2048 // 512)](
                moe_out_buf,
                shared_out_buf,
                shared_gate_scale_buf,
                num_active_rows,
                BLOCK_COL=512,
                num_warps=4,
            )
            return moe_out_buf[:rows]

    max_tiles = max_moe_tiles_for_rows(rows)
    ext = get_qwen35_cuda_ext()
    stream_handle = torch.cuda.current_stream(normed_x.device).cuda_stream
    ext.launch_moe_align_block_size(
        active_topk_ids[: rows * 8],
        sorted_pair_ids_buf[: max_tiles * 16],
        expert_ids_per_tile_buf[:max_tiles],
        num_valid_tiles_buf,
        rows * 8,
        stream_handle,
    )
    if is_fp8:
        assert eff_w_gu_s is not None and eff_w_d_s is not None
        _fused_moe_gate_up_silu_fp8_block128_kernel[(max_tiles, inter_local // 16)](
            normed_x,
            eff_w_gu,
            eff_w_gu_s,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            moe_inter_buf,
            normed_x.stride(0),
            eff_w_gu.stride(0),
            eff_w_gu.stride(1),
            eff_w_gu_s.stride(0),
            eff_w_gu_s.stride(1),
            BLOCK_M=16,
            BLOCK_N=16,
            INTER_LOCAL=inter_local,
            SCALE_N=scale_n,
            num_warps=4,
        )
        _fused_moe_down_fp8_block128_kernel[(max_tiles, 2048 // 64)](
            moe_inter_buf,
            eff_w_d,
            eff_w_d_s,
            topk_weights_buf,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            pair_out_buf,
            eff_w_d.stride(0),
            eff_w_d.stride(1),
            eff_w_d_s.stride(0),
            eff_w_d_s.stride(1),
            BLOCK_M=16,
            BLOCK_N=64,
            INTER_LOCAL=inter_local,
            num_warps=4,
        )
    else:
        moe_bn = 64 if (inter_local >= 128 or rows > 32) else 32
        _fused_moe_gate_up_silu_kernel[(max_tiles, inter_local // moe_bn)](
            normed_x,
            eff_w_gu,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            moe_inter_buf,
            normed_x.stride(0),
            eff_w_gu.stride(0),
            eff_w_gu.stride(1),
            BLOCK_M=16,
            BLOCK_N=moe_bn,
            BLOCK_K=128,
            INTER_LOCAL=inter_local,
            UP_FIRST=fc1_up_first,
            num_warps=4,
            num_stages=3,
        )
        _fused_moe_down_kernel[(max_tiles, 2048 // 64)](
            moe_inter_buf,
            eff_w_d,
            topk_weights_buf,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            pair_out_buf,
            eff_w_d.stride(0),
            eff_w_d.stride(1),
            BLOCK_M=16,
            BLOCK_N=64,
            INTER_LOCAL=inter_local,
            num_warps=4,
            num_stages=3,
        )
    _moe_combine_top8_and_shared_kernel[(rows, 2048 // 256)](
        pair_out_buf,
        shared_out_buf,
        shared_gate_scale_buf,
        moe_out_buf,
        num_active_rows,
        BLOCK_COL=256,
        num_warps=4,
    )
    return moe_out_buf[:rows]



# ---------------------------------------------------------------------------
# Qwen3.8-Flash-Next (`qwen4_exp`) SM120 Ops:
# - 6-V-head GatedDeltaNet (`2 K-heads, 6 V-heads`, TP=8)
# - 512-Expert Top-10 Router + Shared Expert + NVFP4 (`b12x`) & BF16 TP=8 MoE
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _flashinfer_b12x_moe_fn() -> Any:
    """Return `flashinfer.fused_moe.b12x_fused_moe` if available, else None."""
    try:
        from flashinfer.fused_moe import b12x_fused_moe
    except ImportError:
        return None
    return b12x_fused_moe


def linear_attn_decode_step_vk6(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    qkv_conv_buf: torch.Tensor,
    raw_out_buf: torch.Tensor,
    gated_out_buf: torch.Tensor,
    num_active_rows: int,
    eps: float,
    qk_norm_buf: torch.Tensor | None = None,
    use_sigmoid_gate: bool = False,
) -> torch.Tensor:
    """Fused SM120 decode step for Qwen3.8-Flash-Next GatedDeltaNet (TP=8: 2 K-heads, 6 V-heads)."""
    batch_rows = qkvzba.shape[0]
    if batch_rows == 0:
        return gated_out_buf
    ext = get_qwen35_cuda_ext()
    stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
    qk_scratch = (
        qk_norm_buf
        if qk_norm_buf is not None
        else torch.empty((batch_rows, 512), dtype=torch.float32, device=qkvzba.device)
    )
    v_conv_scratch = qkv_conv_buf.reshape(-1)[: batch_rows * 768]
    ext.launch_gdn_decode_split_vk6(
        qkvzba,
        conv_state,
        conv_weight,
        a_log,
        dt_bias,
        ssm_state,
        norm_weight,
        positions,
        req_slot_ids,
        qk_scratch,
        v_conv_scratch,
        raw_out_buf,
        gated_out_buf,
        num_active_rows,
        float(eps),
        stream_handle,
        1 if use_sigmoid_gate else 0,
    )
    return gated_out_buf


def linear_attn_prefill_varlen_vk6(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    qkv_conv_buf: torch.Tensor,
    raw_out_buf: torch.Tensor,
    gated_out_buf: torch.Tensor,
    num_seqs: int,
    eps: float,
    qk_norm_buf: torch.Tensor | None = None,
    cached_conv_state: torch.Tensor | None = None,
    cached_ssm_state: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    use_sigmoid_gate: bool = False,
    max_seq_len: int = 0,
    save_chunk_aligned: bool = False,
    has_save_slots: bool | None = None,
    prefill_ws: dict[str, torch.Tensor] | None = None,
    cu_seqlens_i64: torch.Tensor | None = None,
) -> torch.Tensor:
    """Varlen prefill for Qwen3.8-Flash-Next GatedDeltaNet (TP=8: 2 K-heads, 6 V-heads)."""
    total_rows = qkvzba.shape[0]
    if total_rows == 0 or num_seqs == 0:
        return gated_out_buf
    ext = get_qwen35_cuda_ext()
    stream_handle = torch.cuda.current_stream(qkvzba.device).cuda_stream
    gate_mode = 1 if use_sigmoid_gate else 0

    eff_max_len = max_seq_len if max_seq_len > 0 else total_rows
    need_save_ckpts = (
        cached_ssm_state is not None
        and save_slot_ids is not None
        and (has_save_slots is not False)
    )
    fi_fn = _flashinfer_gdn_prefill_fn()
    use_flashinfer = (
        fi_fn is not None
        and prefill_ws is not None
        and eff_max_len >= 64
        and (not need_save_ckpts or save_chunk_aligned)
    )
    if use_flashinfer and prefill_ws is not None:
        device = qkvzba.device
        q_buf = _get_or_alloc_buf(prefill_ws, "q_norm_vk6", (total_rows, 2, 128), dtype=torch.bfloat16, device=device)
        k_buf = _get_or_alloc_buf(prefill_ws, "k_norm_vk6", (total_rows, 2, 128), dtype=torch.bfloat16, device=device)
        v_buf = _get_or_alloc_buf(prefill_ws, "v_conv_vk6", (total_rows, 6, 128), dtype=torch.bfloat16, device=device)
        g_buf = _get_or_alloc_buf(prefill_ws, "g_buf_vk6", (total_rows, 6), dtype=torch.float32, device=device)
        beta_buf = _get_or_alloc_buf(prefill_ws, "beta_buf_vk6", (total_rows, 6), dtype=torch.float32, device=device)
        ext.launch_gdn_prefill_conv_prep_vk6(
            qkvzba,
            conv_state,
            conv_weight,
            a_log,
            dt_bias,
            query_start_loc,
            positions,
            req_slot_ids,
            q_buf,
            k_buf,
            v_buf,
            g_buf,
            beta_buf,
            cached_conv_state,
            restore_slot_ids,
            save_slot_ids if need_save_ckpts else None,
            num_seqs,
            eff_max_len,
            1.0,
            1,
            stream_handle,
        )
        state_dtype = ssm_state.dtype
        init_states = _get_or_alloc_buf(
            prefill_ws, "fi_init_vk6", (num_seqs, 6, 128, 128), dtype=state_dtype, device=device
        )
        final_states = _get_or_alloc_buf(
            prefill_ws, "fi_final_vk6", (num_seqs, 6, 128, 128), dtype=state_dtype, device=device
        )
        ext.launch_gdn_ssm_state_gather_vk6(
            ssm_state,
            cached_ssm_state,
            restore_slot_ids,
            query_start_loc,
            positions,
            req_slot_ids,
            init_states,
            num_seqs,
            stream_handle,
        )
        cu_i64 = (
            cu_seqlens_i64[: num_seqs + 1]
            if cu_seqlens_i64 is not None
            else query_start_loc[: num_seqs + 1].to(torch.int64)
        )
        state_ckpts: torch.Tensor | None = None
        ckpt_cu: torch.Tensor | None = None
        ckpt_every = 0
        if need_save_ckpts:
            max_ckpts = total_rows // 64
            if max_ckpts > 0:
                seq_lens = query_start_loc[1 : num_seqs + 1] - query_start_loc[:num_seqs]
                ckpt_counts = torch.div(seq_lens, 64, rounding_mode="floor")
                ckpt_cu = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
                torch.cumsum(ckpt_counts, dim=0, out=ckpt_cu[1:])
                state_ckpts = _get_or_alloc_buf(
                    prefill_ws,
                    "fi_ckpts_vk6",
                    (max_ckpts, 6, 128, 128),
                    dtype=state_dtype,
                    device=device,
                )
                ckpt_every = 64
        raw_view = raw_out_buf[:total_rows].view(total_rows, 6, 128)
        fi_fn(
            q_buf,
            k_buf,
            v_buf,
            g=g_buf,
            beta=beta_buf,
            scale=0.08838834764831845,
            initial_state=init_states,
            output_final_state=True,
            cu_seqlens=cu_i64,
            output=raw_view,
            output_state=final_states,
            state_checkpoints=state_ckpts,
            checkpoint_cu_starts=ckpt_cu if ckpt_every > 0 else None,
            checkpoint_every_n_tokens=ckpt_every,
        )
        ext.launch_gdn_ssm_state_scatter_vk6(
            final_states,
            ssm_state,
            state_ckpts,
            ckpt_cu if ckpt_every > 0 else None,
            cached_ssm_state if ckpt_every > 0 else None,
            save_slot_ids if ckpt_every > 0 else None,
            query_start_loc,
            req_slot_ids,
            num_seqs,
            ckpt_every,
            stream_handle,
        )
        ext.launch_gdn_rmsnorm_gated_vk6(
            raw_out_buf,
            qkvzba,
            norm_weight,
            gated_out_buf,
            total_rows,
            float(eps),
            stream_handle,
            gate_mode,
        )
        return gated_out_buf

    qk_scratch = (
        qk_norm_buf
        if qk_norm_buf is not None
        else torch.empty((total_rows, 512), dtype=torch.float32, device=qkvzba.device)
    )
    ext.launch_gdn_prefill_vk6(
        qkvzba,
        conv_state,
        conv_weight,
        a_log,
        dt_bias,
        ssm_state,
        norm_weight,
        query_start_loc,
        positions,
        req_slot_ids,
        qkv_conv_buf,
        qk_scratch,
        raw_out_buf,
        gated_out_buf,
        cached_conv_state,
        cached_ssm_state,
        restore_slot_ids,
        save_slot_ids,
        num_seqs,
        float(eps),
        stream_handle,
        gate_mode,
    )
    return gated_out_buf


@triton.jit
def _router_softmax512_topk10_and_shared_act_kernel(
    router_shared_ptr,
    topk_ids_out_ptr,
    topk_weights_out_ptr,
    shared_gate_scale_out_ptr,
    shared_inter_out_ptr,
    stride_rs_row,
    num_active_rows,
    INTER_LOCAL: tl.constexpr = 80,
    BLOCK_I: tl.constexpr = 128,
    SHARED_OFFSET: tl.constexpr = 520,
):
    row = tl.program_id(0).to(tl.int64)
    out_id_base = topk_ids_out_ptr + row * 10
    out_w_base = topk_weights_out_ptr + row * 10
    offs_i = tl.arange(0, BLOCK_I)
    mask_i = offs_i < INTER_LOCAL
    if row >= num_active_rows:
        tl.store(shared_gate_scale_out_ptr + row, 0.0)
        tl.store(
            shared_inter_out_ptr + row * INTER_LOCAL + offs_i,
            tl.zeros([BLOCK_I], dtype=tl.bfloat16),
            mask=mask_i,
        )
        for k in tl.static_range(0, 10):
            tl.store(out_id_base + k, -1)
            tl.store(out_w_base + k, 0.0)
        return

    row_ptr = router_shared_ptr + row * stride_rs_row

    # Shared-expert gate + SwiGLU (inter_local=80)
    sh_gate_raw = tl.load(row_ptr + 512).to(tl.float32)
    tl.store(shared_gate_scale_out_ptr + row, tl.sigmoid(sh_gate_raw))
    sh_g = tl.load(row_ptr + SHARED_OFFSET + offs_i, mask=mask_i, other=0.0).to(tl.float32)
    sh_u = tl.load(row_ptr + SHARED_OFFSET + INTER_LOCAL + offs_i, mask=mask_i, other=0.0).to(
        tl.float32
    )
    sh_inter = (sh_g * tl.sigmoid(sh_g)) * sh_u
    tl.store(
        shared_inter_out_ptr + row * INTER_LOCAL + offs_i,
        sh_inter.to(tl.bfloat16),
        mask=mask_i,
    )

    # Exact FP32 softmax over 512 experts + deterministic Top-10 + renormalization
    e_offs = tl.arange(0, 512)
    logits = tl.load(row_ptr + e_offs).to(tl.float32)
    m = tl.max(logits, axis=0)
    exps = tl.exp(logits - m)
    probs = exps / tl.sum(exps, axis=0)

    cur = probs
    w_sum = 0.0
    for k in tl.static_range(0, 10):
        val = tl.max(cur, axis=0)
        idx = tl.argmax(cur, axis=0)
        tl.store(out_w_base + k, val)
        tl.store(out_id_base + k, idx.to(tl.int32))
        w_sum += val
        cur = tl.where(e_offs == idx, -1.0, cur)

    inv_sum = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    for k in tl.static_range(0, 10):
        v = tl.load(out_w_base + k)
        tl.store(out_w_base + k, v * inv_sum)


@triton.jit
def _moe_gate_up_silu_gemv_512_kernel(
    x_ptr,
    w_gate_up_ptr,
    topk_ids_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    HIDDEN: tl.constexpr = 2560,
    INTER_LOCAL: tl.constexpr = 80,
    BLOCK_N: tl.constexpr = 4,
    BLOCK_K: tl.constexpr = 512,
    TOP_K: tl.constexpr = 10,
):
    pair_id = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    expert_id = tl.load(topk_ids_ptr + pair_id).to(tl.int64)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    if expert_id < 0 or expert_id >= 512:
        tl.store(
            moe_inter_ptr + pair_id * INTER_LOCAL + offs_n,
            tl.zeros([BLOCK_N], dtype=tl.bfloat16),
        )
        return
    tok_id = pair_id // TOP_K
    x_row = x_ptr + tok_id * stride_x_row
    w_base = w_gate_up_ptr + expert_id * stride_we
    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k_off in range(0, HIDDEN, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x_vec = tl.load(x_row + offs_k).to(tl.float32)
        wg = tl.load(w_base + offs_n[:, None] * stride_wn + offs_k[None, :]).to(tl.float32)
        wu = tl.load(w_base + (INTER_LOCAL + offs_n[:, None]) * stride_wn + offs_k[None, :]).to(
            tl.float32
        )
        acc_g += tl.sum(wg * x_vec[None, :], axis=1)
        acc_u += tl.sum(wu * x_vec[None, :], axis=1)
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(moe_inter_ptr + pair_id * INTER_LOCAL + offs_n, act.to(tl.bfloat16))


@triton.jit
def _moe_down_combine_gemv_512_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    shared_out_ptr,
    shared_gate_scale_ptr,
    moe_out_ptr,
    stride_we,
    stride_wn,
    num_active_rows,
    HIDDEN: tl.constexpr = 2560,
    INTER_LOCAL: tl.constexpr = 80,
    BLOCK_I: tl.constexpr = 128,
    BLOCK_N: tl.constexpr = 16,
    TOP_K: tl.constexpr = 10,
):
    row = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    if row >= num_active_rows:
        tl.store(moe_out_ptr + row * HIDDEN + offs_n, tl.zeros([BLOCK_N], dtype=tl.bfloat16))
        return
    offs_i = tl.arange(0, BLOCK_I)
    mask_i = offs_i < INTER_LOCAL
    sh_scale = tl.load(shared_gate_scale_ptr + row).to(tl.float32)
    acc = sh_scale * tl.load(shared_out_ptr + row * HIDDEN + offs_n).to(tl.float32)
    for k in tl.static_range(0, TOP_K):
        pair_id = row * TOP_K + k
        e_id = tl.load(topk_ids_ptr + pair_id).to(tl.int64)
        w_k = tl.load(topk_weights_ptr + pair_id).to(tl.float32)
        if e_id >= 0 and e_id < 512:
            inter = tl.load(
                moe_inter_ptr + pair_id * INTER_LOCAL + offs_i, mask=mask_i, other=0.0
            ).to(tl.float32)
            wd = tl.load(
                w_down_ptr + e_id * stride_we + offs_n[:, None] * stride_wn + offs_i[None, :],
                mask=mask_i[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += w_k * tl.sum(wd * inter[None, :], axis=1)
    tl.store(moe_out_ptr + row * HIDDEN + offs_n, acc.to(tl.bfloat16))


@triton.jit
def _fused_moe_gate_up_silu_512_kernel(
    x_ptr,
    w_gate_up_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    HIDDEN: tl.constexpr = 2560,
    INTER_LOCAL: tl.constexpr = 80,
    BLOCK_M: tl.constexpr = 16,
    BLOCK_N: tl.constexpr = 16,
    TOP_K: tl.constexpr = 10,
):
    tile_id = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return
    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    tok_ids = tl.where(valid_m, pair_ids // TOP_K, 0)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_gate_up_ptr + expert_id * stride_we
    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k_off in range(0, HIDDEN, 64):
        offs_k = k_off + tl.arange(0, 64)
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wg = tl.load(w_base + offs_n[:, None] * stride_wn + offs_k[None, :])
        wu = tl.load(w_base + (INTER_LOCAL + offs_n[:, None]) * stride_wn + offs_k[None, :])
        acc_g += tl.dot(x_tile, tl.trans(wg))
        acc_u += tl.dot(x_tile, tl.trans(wu))
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(
        moe_inter_ptr + tl.where(valid_m, pair_ids, 0)[:, None] * INTER_LOCAL + offs_n[None, :],
        act.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _fused_moe_down_512_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    stride_we,
    stride_wn,
    HIDDEN: tl.constexpr = 2560,
    INTER_LOCAL: tl.constexpr = 80,
    BLOCK_M: tl.constexpr = 16,
    BLOCK_N: tl.constexpr = 64,
):
    tile_id = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return
    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k_off in range(0, INTER_LOCAL, 16):
        offs_k = k_off + tl.arange(0, 16)
        inter_tile = tl.load(
            moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wd_tile = tl.load(
            w_down_ptr + expert_id * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :]
        )
        acc += tl.dot(inter_tile, tl.trans(wd_tile))
    weights = tl.load(topk_weights_ptr + safe_pairs, mask=valid_m, other=0.0).to(tl.float32)
    tl.store(
        pair_out_ptr + safe_pairs[:, None] * HIDDEN + offs_n[None, :],
        (acc * weights[:, None]).to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _moe_combine_top10_and_shared_kernel(
    pair_out_ptr,
    shared_out_ptr,
    shared_gate_scale_ptr,
    moe_out_ptr,
    num_active_rows,
    HIDDEN: tl.constexpr = 2560,
    BLOCK_COL: tl.constexpr = 512,
    TOP_K: tl.constexpr = 10,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)
    if row >= num_active_rows:
        tl.store(moe_out_ptr + row * HIDDEN + cols, tl.zeros([BLOCK_COL], dtype=tl.bfloat16))
        return
    sh_scale = tl.load(shared_gate_scale_ptr + row).to(tl.float32)
    acc = sh_scale * tl.load(shared_out_ptr + row * HIDDEN + cols).to(tl.float32)
    for k in tl.static_range(0, TOP_K):
        acc += tl.load(pair_out_ptr + (row * TOP_K + k) * HIDDEN + cols).to(tl.float32)
    tl.store(moe_out_ptr + row * HIDDEN + cols, acc.to(tl.bfloat16))


def max_moe_tiles_for_rows_512(rows: int, top_k: int = 10) -> int:
    pairs = rows * top_k
    return min(pairs, (pairs // 16) + 512)


@lru_cache(maxsize=1)
def _flashinfer_b12x_dispatch_mod() -> Any:
    """Return `flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch` if available."""
    try:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch
    except ImportError:
        return None
    return moe_dispatch


def build_b12x_nvfp4_weight_views(
    *,
    w1_u8: torch.Tensor,
    w1_sf_6d: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_sf_6d: torch.Tensor,
    w1_alpha_folded: torch.Tensor,
    w2_alpha_folded: torch.Tensor,
    hidden_size: int,
    inter_pad: int,
    num_experts: int,
) -> Any:
    """Construct zero-bloat b12x `_WeightViews` (`static_override=None`, micro+dynamic)."""
    md = _flashinfer_b12x_dispatch_mod()
    if md is None:
        return None
    from cutlass.cute.runtime import make_ptr
    import cutlass
    import cutlass.cute as cute

    w13_sf_c = md.convert_sf_from_mma_layout(
        w1_sf_6d, m=2 * inter_pad, k=hidden_size, num_groups=num_experts, sf_vec_size=16
    ).contiguous()
    down_sf_c = md.convert_sf_from_mma_layout(
        w2_sf_6d, m=hidden_size, k=inter_pad, num_groups=num_experts, sf_vec_size=16
    ).contiguous()
    w13 = w1_u8.permute(1, 2, 0).view(torch.float4_e2m1fn_x2)
    down = w2_u8.permute(1, 2, 0).view(torch.float4_e2m1fn_x2)
    bm_w13 = (
        w1_u8.reshape(num_experts * 2, inter_pad, hidden_size // 2)
        .permute(1, 2, 0)
        .view(torch.float4_e2m1fn_x2)
    )
    sf_dtype = cutlass.Float8E4M3FN
    return md._WeightViews(
        w13_fp4=w13,
        down_fp4=down,
        _legacy_builder=None,
        static_w13_fp4=bm_w13,
        static_down_fp4=down,
        intermediate_size=inter_pad,
        static_intermediate_size=inter_pad,
        static_w13_sf_storage=None,
        static_down_sf_storage=None,
        branch_major_w13_fp4=bm_w13,
        branch_major_down_fp4=down,
        tma_w13_fp4=w13,
        tma_down_fp4=down,
        static_family_w1_storage=None,
        static_family_w2_storage=None,
        sfb_w13_ptr=make_ptr(sf_dtype, w13_sf_c.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        sfb_down_ptr=make_ptr(
            sf_dtype, down_sf_c.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        w1_alpha=w1_alpha_folded,
        w2_alpha=w2_alpha_folded,
        w1_storage=w1_u8,
        w1_scale_storage=w13_sf_c,
        w2_storage=w2_u8,
        w2_scale_storage=down_sf_c,
        _w13_sf_storage=w13_sf_c,
        _down_sf_storage=down_sf_c,
        source_scales=False,
        _padded_scale_builder=None,
    )


def allocate_b12x_nvfp4_workspaces(
    *,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    inter_pad: int,
    max_step_tokens: int,
    device: torch.device,
) -> tuple[Any, Any]:
    """Allocate shared SM120 b12x micro (`M<=4`) and dynamic (`M>4`) workspaces."""
    md = _flashinfer_b12x_dispatch_mod()
    if md is None:
        return (None, None)
    micro_ws = md._get_cached_workspace(
        backend="static",
        state_E=num_experts,
        weight_E=num_experts,
        routed_rows=8 * top_k,
        k=hidden_size,
        n=inter_pad,
        num_topk=top_k,
        device=device,
        activation_precision="fp4",
        quant_mode="nvfp4",
        activation="silu",
    )
    dyn_ws = md._get_cached_workspace(
        backend="dynamic",
        state_E=num_experts,
        weight_E=num_experts,
        routed_rows=max_step_tokens * top_k,
        k=hidden_size,
        n=inter_pad,
        num_topk=top_k,
        device=device,
        activation_precision="fp4",
        quant_mode="nvfp4",
        activation="silu",
    )
    return (micro_ws, dyn_ws)


def sparse_moe_nvfp4_tp8_forward(
    normed_x: torch.Tensor,
    w_router_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    w1_input_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    w2_input_scale: torch.Tensor,
    *,
    router_shared_buf: torch.Tensor,
    topk_ids_buf: torch.Tensor,
    topk_weights_f32_buf: torch.Tensor,
    shared_gate_scale_buf: torch.Tensor,
    shared_inter_buf: torch.Tensor,
    shared_out_buf: torch.Tensor,
    moe_out_buf: torch.Tensor,
    num_active_rows: int,
    quant_mode: str = "nvfp4",
    w2_alpha_w4a16: torch.Tensor | None = None,
    b12x_weight_views: Any | None = None,
    b12x_micro_ws: Any | None = None,
    b12x_dyn_ws: Any | None = None,
) -> torch.Tensor:
    """Execute Qwen3.8-Flash-Next NVFP4 TP=8 SparseMoeBlock via SM120 `b12x`."""
    rows, hidden = normed_x.shape
    inter_local = int(w_shared_down.shape[1])
    if 2 <= rows <= MOE_GEMV_MAX_ROWS:
        skinny_linear(normed_x, w_router_shared_gu, out=router_shared_buf[:rows])
    else:
        torch.matmul(normed_x, w_router_shared_gu.t(), out=router_shared_buf[:rows])
    _router_softmax512_topk10_and_shared_act_kernel[(rows,)](
        router_shared_buf,
        topk_ids_buf,
        topk_weights_f32_buf,
        shared_gate_scale_buf,
        shared_inter_buf,
        router_shared_buf.stride(0),
        num_active_rows,
        INTER_LOCAL=inter_local,
        BLOCK_I=triton.next_power_of_2(inter_local),
        SHARED_OFFSET=520,
        num_warps=8,
    )
    torch.matmul(shared_inter_buf[:rows], w_shared_down.t(), out=shared_out_buf[:rows])

    tids = topk_ids_buf[: rows * 10].view(rows, 10)
    tw = topk_weights_f32_buf[: rows * 10].view(rows, 10)
    out = moe_out_buf[:rows]

    md = _flashinfer_b12x_dispatch_mod()
    if (
        quant_mode == "nvfp4"
        and md is not None
        and b12x_weight_views is not None
        and b12x_micro_ws is not None
        and b12x_dyn_ws is not None
    ):
        use_dm = rows <= 8
        ws = b12x_micro_ws if use_dm else b12x_dyn_ws
        prev_forced = md._FORCED_BACKEND
        if use_dm and rows > 6:
            # RTX 5090 (SM120) measured direct_micro at M=8 (80 pairs): 24.84 us vs 68.86 us dynamic (2.77x faster, cos=0.999988).
            md._FORCED_BACKEND = "direct_micro"
        try:
            md.launch_sm120_moe(
                a=normed_x,
                topk_ids=tids,
                topk_weights=tw,
                w1_weight=w1_fp4,
                w1_weight_sf=b12x_weight_views.w1_scale_storage,
                w1_alpha=b12x_weight_views.w1_alpha,
                input_global_scale=w1_input_scale,
                fc2_input_scale=w2_input_scale,
                w2_weight=w2_fp4,
                w2_weight_sf=b12x_weight_views.w2_scale_storage,
                w2_alpha=b12x_weight_views.w2_alpha,
                num_experts=512,
                top_k=10,
                num_local_experts=512,
                scatter_output=out,
                quant_mode="nvfp4",
                _workspace=ws,
                _weight_views=b12x_weight_views,
            )
        finally:
            if use_dm and rows > 6:
                md._FORCED_BACKEND = prev_forced
    else:
        b12x_moe = _flashinfer_b12x_moe_fn()
        if b12x_moe is None:
            raise RuntimeError(
                "flashinfer.fused_moe.b12x_fused_moe is required for SM120 NVFP4 MoE"
            )
        if quant_mode == "w4a16":
            b12x_moe(
                normed_x,
                w1_fp4,
                w1_sf,
                w2_fp4,
                w2_sf,
                tids,
                tw,
                512,
                10,
                w1_alpha=w1_alpha,
                w2_alpha=w2_alpha_w4a16 if w2_alpha_w4a16 is not None else w2_alpha,
                output=out,
                output_dtype=torch.bfloat16,
                quant_mode="w4a16",
                source_format="modelopt",
            )
        else:
            b12x_moe(
                normed_x,
                w1_fp4,
                w1_sf,
                w2_fp4,
                w2_sf,
                tids,
                tw,
                512,
                10,
                w1_alpha=w1_alpha,
                w2_alpha=w2_alpha,
                input_global_scale=w1_input_scale,
                fc2_input_scale=w2_input_scale,
                output=out,
                output_dtype=torch.bfloat16,
                quant_mode="nvfp4",
            )
    _add_shared_expert_inplace_kernel[(rows, hidden // 512)](
        out,
        shared_out_buf,
        shared_gate_scale_buf,
        num_active_rows,
        BLOCK_COL=512,
        HIDDEN=hidden,
        num_warps=4,
    )
    return out


def sparse_moe_bf16_512_tp8_forward(
    normed_x: torch.Tensor,
    w_router_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_experts_gate_up: torch.Tensor,
    w_experts_down: torch.Tensor,
    *,
    router_shared_buf: torch.Tensor,
    topk_ids_buf: torch.Tensor,
    topk_weights_f32_buf: torch.Tensor,
    shared_gate_scale_buf: torch.Tensor,
    shared_inter_buf: torch.Tensor,
    shared_out_buf: torch.Tensor,
    sorted_pair_ids_buf: torch.Tensor,
    expert_ids_per_tile_buf: torch.Tensor,
    num_valid_tiles_buf: torch.Tensor,
    moe_inter_buf: torch.Tensor,
    pair_out_buf: torch.Tensor,
    moe_out_buf: torch.Tensor,
    num_active_rows: int,
) -> torch.Tensor:
    """Execute 512-expert Top-10 BF16 TP=8 MoE (used by `Qwen3.8-Flash-Next` MTP layer 0)."""
    rows, hidden = normed_x.shape
    inter_local = int(w_shared_down.shape[1])
    if 2 <= rows <= MOE_GEMV_MAX_ROWS:
        skinny_linear(normed_x, w_router_shared_gu, out=router_shared_buf[:rows])
    else:
        torch.matmul(normed_x, w_router_shared_gu.t(), out=router_shared_buf[:rows])
    _router_softmax512_topk10_and_shared_act_kernel[(rows,)](
        router_shared_buf,
        topk_ids_buf,
        topk_weights_f32_buf,
        shared_gate_scale_buf,
        shared_inter_buf,
        router_shared_buf.stride(0),
        num_active_rows,
        INTER_LOCAL=inter_local,
        BLOCK_I=triton.next_power_of_2(inter_local),
        SHARED_OFFSET=520,
        num_warps=8,
    )
    torch.matmul(shared_inter_buf[:rows], w_shared_down.t(), out=shared_out_buf[:rows])

    if rows <= MOE_GEMV_MAX_ROWS:
        _moe_gate_up_silu_gemv_512_kernel[(rows * 10, inter_local // 4)](
            normed_x,
            w_experts_gate_up,
            topk_ids_buf,
            moe_inter_buf,
            normed_x.stride(0),
            w_experts_gate_up.stride(0),
            w_experts_gate_up.stride(1),
            HIDDEN=hidden,
            INTER_LOCAL=inter_local,
            BLOCK_N=4,
            BLOCK_K=512,
            TOP_K=10,
            num_warps=4,
        )
        _moe_down_combine_gemv_512_kernel[(rows, hidden // 16)](
            moe_inter_buf,
            w_experts_down,
            topk_ids_buf,
            topk_weights_f32_buf,
            shared_out_buf,
            shared_gate_scale_buf,
            moe_out_buf,
            w_experts_down.stride(0),
            w_experts_down.stride(1),
            num_active_rows,
            HIDDEN=hidden,
            INTER_LOCAL=inter_local,
            BLOCK_I=triton.next_power_of_2(inter_local),
            BLOCK_N=16,
            TOP_K=10,
            num_warps=2,
        )
        return moe_out_buf[:rows]

    max_tiles = max_moe_tiles_for_rows_512(rows, top_k=10)
    ext = get_qwen35_cuda_ext()
    stream_handle = torch.cuda.current_stream(normed_x.device).cuda_stream
    ext.launch_moe_align_block_size_512(
        topk_ids_buf[: rows * 10],
        sorted_pair_ids_buf[: max_tiles * 16],
        expert_ids_per_tile_buf[:max_tiles],
        num_valid_tiles_buf,
        rows * 10,
        stream_handle,
    )
    _fused_moe_gate_up_silu_512_kernel[(max_tiles, inter_local // 16)](
        normed_x,
        w_experts_gate_up,
        sorted_pair_ids_buf,
        expert_ids_per_tile_buf,
        num_valid_tiles_buf,
        moe_inter_buf,
        normed_x.stride(0),
        w_experts_gate_up.stride(0),
        w_experts_gate_up.stride(1),
        HIDDEN=hidden,
        INTER_LOCAL=inter_local,
        BLOCK_M=16,
        BLOCK_N=16,
        TOP_K=10,
        num_warps=4,
    )
    _fused_moe_down_512_kernel[(max_tiles, hidden // 64)](
        moe_inter_buf,
        w_experts_down,
        topk_weights_f32_buf,
        sorted_pair_ids_buf,
        expert_ids_per_tile_buf,
        num_valid_tiles_buf,
        pair_out_buf,
        w_experts_down.stride(0),
        w_experts_down.stride(1),
        HIDDEN=hidden,
        INTER_LOCAL=inter_local,
        BLOCK_M=16,
        BLOCK_N=64,
        num_warps=4,
    )
    _moe_combine_top10_and_shared_kernel[(rows, hidden // 512)](
        pair_out_buf,
        shared_out_buf,
        shared_gate_scale_buf,
        moe_out_buf,
        num_active_rows,
        HIDDEN=hidden,
        BLOCK_COL=512,
        TOP_K=10,
        num_warps=4,
    )
    return moe_out_buf[:rows]
