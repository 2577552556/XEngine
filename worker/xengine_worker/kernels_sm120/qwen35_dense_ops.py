# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SM120 Triton kernels for dense Qwen3.5 (`qwen3_5`, e.g. MiMo-V2.6-Distill-Qwen-9B).

Pure-Triton CUDA-Graph-safe kernels for:
- Zero-centered RMSNorm & fused residual-add + zero-centered RMSNorm (`1.0 + weight`)
- Fused SwiGLU (`silu(gate) * up`) over concatenated `[rows, 2 * inter]`
- Multi-KV-head attention prologue: QK zero-centered norm, partial RoPE (`rotary_dim=64`),
  gate split, and paged KV cache scatter (supports both 1D RoPE and row-indexed 3D mRoPE)
- Multi-KV-head Split-K & Tensor-Core grouped paged GQA decode + sigmoid gate
- Multi-KV-head varlen & tiled causal paged GQA prefill + sigmoid gate (APC/chunked-safe)
- GatedDeltaNet (`linear_attention`, `head_dim=128`, `conv_k=4`, SiLU/sigmoid output gate)
  decode and varlen prefill with APC recurrent checkpoint save/restore
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from xengine_worker.kernels_sm120.qwen35_bf16_sm120_cuda import get_bf16_sm120_cuda_mod


@lru_cache(maxsize=1)
def _flashinfer_gdn_prefill_fn() -> Any:
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule
    except ImportError:
        return None
    return chunk_gated_delta_rule


# ---------------------------------------------------------------------------
# 1. Zero-centered RMSNorm (`(x * rsqrt(mean(x^2) + eps)) * (1.0 + weight)`)
# ---------------------------------------------------------------------------


@triton.jit
def _group_zero_centered_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    amax_ptr,
    eps,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TRACK_AMAX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < GROUP_SIZE
    row_off = row * (N_GROUPS * GROUP_SIZE) + g * GROUP_SIZE + offs
    w_off = g * GROUP_SIZE + offs

    x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / GROUP_SIZE) + eps)
    y = x * inv_rms * (1.0 + w)
    y_bf = y.to(tl.bfloat16)
    tl.store(out_ptr + row_off, y_bf, mask=mask)
    if TRACK_AMAX:
        m = tl.max(tl.abs(y_bf.to(tl.float32)), axis=0)
        tl.atomic_max(amax_ptr, m)


def group_zero_centered_rmsnorm(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    group_size: int,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
    amax_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-centered RMSNorm `(1.0 + w)` over `[rows, n_groups * group_size]`."""
    rows, total_d = x.shape
    n_groups = total_d // group_size
    if out is None:
        out = torch.empty_like(x)
    track_amax = amax_out is not None
    if track_amax:
        assert amax_out is not None
        amax_out.zero_()
    block_d = triton.next_power_of_2(group_size)
    num_warps = 4 if block_d <= 2048 else (16 if block_d >= 8192 else 8)
    _group_zero_centered_rmsnorm_kernel[(rows, n_groups)](
        x,
        w,
        out,
        amax_out if track_amax else out,
        eps,
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        BLOCK_D=block_d,
        TRACK_AMAX=track_amax,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _add_zero_centered_rmsnorm_kernel(
    residual_ptr,
    delta_ptr,
    w_ptr,
    out_ptr,
    amax_ptr,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TRACK_AMAX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HIDDEN_SIZE
    row_off = row * HIDDEN_SIZE + offs

    res = tl.load(residual_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    delta = tl.load(delta_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    h = (res + delta).to(tl.bfloat16)
    tl.store(residual_ptr + row_off, h, mask=mask)

    hf = h.to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(hf * hf, axis=0) * (1.0 / HIDDEN_SIZE) + eps)
    y = hf * inv_rms * (1.0 + w)
    y_bf = y.to(tl.bfloat16)
    tl.store(out_ptr + row_off, y_bf, mask=mask)
    if TRACK_AMAX:
        m = tl.max(tl.abs(y_bf.to(tl.float32)), axis=0)
        tl.atomic_max(amax_ptr, m)


def add_zero_centered_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
    amax_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place `residual += delta` (BF16), then zero-centered RMSNorm `(1.0 + w)` into `out`."""
    rows, hidden = residual.shape
    if out is None:
        out = torch.empty_like(residual)
    track_amax = amax_out is not None
    if track_amax:
        assert amax_out is not None
        amax_out.zero_()
    block_d = triton.next_power_of_2(hidden)
    num_warps = 4 if block_d <= 4096 else (16 if block_d >= 8192 else 8)
    _add_zero_centered_rmsnorm_kernel[(rows,)](
        residual,
        delta,
        weight,
        out,
        amax_out if track_amax else out,
        eps,
        HIDDEN_SIZE=hidden,
        BLOCK_D=block_d,
        TRACK_AMAX=track_amax,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU (`silu(gate) * up`)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_swiglu_bf16_kernel(
    gate_up_ptr,
    out_ptr,
    amax_ptr,
    stride_gu_row,
    stride_out_row,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TRACK_AMAX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < INTER

    g_ptr = gate_up_ptr + row * stride_gu_row + offs
    u_ptr = gate_up_ptr + row * stride_gu_row + INTER + offs
    g = tl.load(g_ptr, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    y_bf = y.to(tl.bfloat16)
    tl.store(out_ptr + row * stride_out_row + offs, y_bf, mask=mask)
    if TRACK_AMAX:
        m = tl.max(tl.abs(y_bf.to(tl.float32)), axis=0)
        tl.atomic_max(amax_ptr, m)


def fused_swiglu_bf16(
    gate_up: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    amax_out: torch.Tensor | None = None,
    backend: str = "triton_fused",
) -> torch.Tensor:
    """Compute `silu(gate) * up` from concatenated `[rows, 2 * inter]` BF16 tensor."""
    rows, two_inter = gate_up.shape
    inter = two_inter // 2
    if backend == "eager":
        g, u = gate_up.split(inter, dim=-1)
        res = F.silu(g) * u
        if out is not None:
            out[:rows].copy_(res)
            return out[:rows]
        return res
    if out is None:
        out = torch.empty((rows, inter), dtype=gate_up.dtype, device=gate_up.device)
    track_amax = amax_out is not None
    if track_amax:
        assert amax_out is not None
        amax_out.zero_()
    block_n = 512
    grid = (rows, triton.cdiv(inter, block_n))
    _fused_swiglu_bf16_kernel[grid](
        gate_up,
        out,
        amax_out if track_amax else out,
        gate_up.stride(0),
        out.stride(0),
        INTER=inter,
        BLOCK_N=block_n,
        TRACK_AMAX=track_amax,
        num_warps=8,
    )
    return out[:rows]


# ---------------------------------------------------------------------------
# 3. Full-Attention Prologue: Multi-KV QK Zero-Centered Norm + Partial RoPE + KV Write
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_attn_prologue_multi_kv_kernel(
    qkv_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    slot_mapping_ptr,
    q_out_ptr,
    gate_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    stride_qkv_row,
    stride_qkv_kv,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    stride_ks_head,
    stride_ks_page,
    eps,
    num_active_rows,
    N_KV_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    FP8_KV: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    gid = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    items_per_kv = N_Q_PER_KV + 1
    kv_h = gid // items_per_kv
    local_item = gid % items_per_kv
    pos = tl.load(positions_ptr + row).to(tl.int64)
    d = tl.arange(0, 256)
    half_d = tl.arange(0, 32)
    qkv_group_base = qkv_ptr + row * stride_qkv_row + kv_h * stride_qkv_kv

    if local_item < N_Q_PER_KV:
        q_head = kv_h * N_Q_PER_KV + local_item
        base = qkv_group_base + local_item * 512
        q = tl.load(base + d).to(tl.float32)
        g = tl.load(base + 256 + d)
        qw = tl.load(q_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 256.0) + eps)
        q = q * inv_rms * (1.0 + qw)

        out_base = q_out_ptr + (row * (N_KV_HEADS * N_Q_PER_KV) + q_head) * 256
        tl.store(out_base + d, q.to(tl.bfloat16))
        tl.store(
            gate_out_ptr + (row * (N_KV_HEADS * N_Q_PER_KV) + q_head) * 256 + d,
            g,
        )

        # Partial RoPE (rotary_dim=64, rotate_half on [0:32], [32:64])
        q0 = tl.load(out_base + half_d).to(tl.float32)
        q1 = tl.load(out_base + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(out_base + half_d, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(out_base + 32 + half_d, (q1 * c1 + q0 * s1).to(tl.bfloat16))
    else:
        kv_slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if kv_slot < 0:
            return
        page_id = kv_slot // PAGE_SIZE
        page_off = kv_slot % PAGE_SIZE
        k_base = qkv_group_base + N_Q_PER_KV * 512
        v_base = k_base + 256

        k = tl.load(k_base + d).to(tl.float32)
        kw = tl.load(k_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 256.0) + eps)
        k = k * inv_rms * (1.0 + kw)

        kv_off = kv_h * stride_kv_head + page_id * stride_kv_page + page_off * stride_kv_tok
        k_dst = k_cache_ptr + kv_off
        v_dst = v_cache_ptr + kv_off

        if FP8_KV:
            kw0 = tl.load(k_norm_w_ptr + half_d).to(tl.float32)
            kw1 = tl.load(k_norm_w_ptr + 32 + half_d).to(tl.float32)
            k0 = tl.load(k_base + half_d).to(tl.float32) * inv_rms * (1.0 + kw0)
            k1 = tl.load(k_base + 32 + half_d).to(tl.float32) * inv_rms * (1.0 + kw1)
            c0 = tl.load(cos_ptr + pos * 64 + half_d).to(tl.float32)
            s0 = tl.load(sin_ptr + pos * 64 + half_d).to(tl.float32)
            c1 = tl.load(cos_ptr + pos * 64 + 32 + half_d).to(tl.float32)
            s1 = tl.load(sin_ptr + pos * 64 + 32 + half_d).to(tl.float32)
            kr0 = k0 * c0 - k1 * s0
            kr1 = k1 * c1 + k0 * s1

            k_tail_max = tl.max(tl.where(d >= 64, tl.abs(k), 0.0), axis=0)
            k_rot_max = tl.maximum(tl.max(tl.abs(kr0), axis=0), tl.max(tl.abs(kr1), axis=0))
            ks = tl.maximum(tl.maximum(k_tail_max, k_rot_max) * (1.0 / 448.0), 1.0e-12)
            inv_ks = 1.0 / ks
            tl.store(k_dst + d, tl.minimum(tl.maximum(k * inv_ks, -448.0), 448.0).to(tl.float8e4nv))
            tl.store(k_dst + half_d, tl.minimum(tl.maximum(kr0 * inv_ks, -448.0), 448.0).to(tl.float8e4nv))
            tl.store(k_dst + 32 + half_d, tl.minimum(tl.maximum(kr1 * inv_ks, -448.0), 448.0).to(tl.float8e4nv))

            v = tl.load(v_base + d).to(tl.float32)
            vs = tl.maximum(tl.max(tl.abs(v), axis=0) * (1.0 / 448.0), 1.0e-12)
            inv_vs = 1.0 / vs
            tl.store(v_dst + d, tl.minimum(tl.maximum(v * inv_vs, -448.0), 448.0).to(tl.float8e4nv))

            s_off = kv_h * stride_ks_head + page_id * stride_ks_page + page_off
            tl.store(k_scale_ptr + s_off, ks)
            tl.store(v_scale_ptr + s_off, vs)
        else:
            tl.store(k_dst + d, k.to(tl.bfloat16))
            tl.store(v_dst + d, tl.load(v_base + d))

            k0 = tl.load(k_dst + half_d).to(tl.float32)
            k1 = tl.load(k_dst + 32 + half_d).to(tl.float32)
            c0 = tl.load(cos_ptr + pos * 64 + half_d).to(tl.float32)
            s0 = tl.load(sin_ptr + pos * 64 + half_d).to(tl.float32)
            c1 = tl.load(cos_ptr + pos * 64 + 32 + half_d).to(tl.float32)
            s1 = tl.load(sin_ptr + pos * 64 + 32 + half_d).to(tl.float32)
            tl.store(k_dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
            tl.store(k_dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))


def qwen35_attn_prologue_multi_kv(
    qkv_all: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    *,
    num_active_rows: int,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    n_kv_heads: int,
    n_q_per_kv: int,
    page_size: int = 16,
    eps: float = 1e-6,
    k_scale_layer: torch.Tensor | None = None,
    v_scale_layer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch multi-KV-head attention prologue for `[rows, n_kv_heads, qkv_group_dim]`."""
    rows = qkv_all.shape[0]
    fp8_kv = k_scale_layer is not None and v_scale_layer is not None
    if (
        not fp8_kv
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and positions.dtype == torch.int32
        and slot_mapping.dtype == torch.int32
        and qkv_all.stride(2) == 1
        and k_cache_layer.dtype == torch.bfloat16
    ):
        sm120_mod = get_bf16_sm120_cuda_mod()
        if sm120_mod is not None:
            sm120_mod.attn_prologue_vec_cuda(
                qkv_all,
                q_norm_w,
                k_norm_w,
                cos,
                sin,
                positions,
                slot_mapping,
                q_out,
                gate_out,
                k_cache_layer,
                v_cache_layer,
                num_active_rows,
                n_kv_heads,
                n_q_per_kv,
                page_size,
                eps,
            )
            return q_out[:rows], gate_out[:rows]
    ks_ptr = k_scale_layer if fp8_kv else k_cache_layer
    vs_ptr = v_scale_layer if fp8_kv else v_cache_layer
    assert ks_ptr is not None and vs_ptr is not None
    _qwen35_attn_prologue_multi_kv_kernel[(rows, n_kv_heads * (n_q_per_kv + 1))](
        qkv_all,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        positions,
        slot_mapping,
        q_out,
        gate_out,
        k_cache_layer,
        v_cache_layer,
        ks_ptr,
        vs_ptr,
        qkv_all.stride(0),
        qkv_all.stride(1),
        k_cache_layer.stride(0),
        k_cache_layer.stride(1),
        k_cache_layer.stride(2),
        k_scale_layer.stride(0) if fp8_kv and k_scale_layer is not None else 0,
        k_scale_layer.stride(1) if fp8_kv and k_scale_layer is not None else 0,
        eps,
        num_active_rows,
        N_KV_HEADS=n_kv_heads,
        N_Q_PER_KV=n_q_per_kv,
        PAGE_SIZE=page_size,
        FP8_KV=fp8_kv,
        num_warps=4,
    )
    return q_out[:rows], gate_out[:rows]


# ---------------------------------------------------------------------------
# 4. Multi-KV-head Paged GQA Decode + Sigmoid Gate (CUDA-Graph safe)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_paged_gqa_decode_multi_kv_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    kv_h = head // N_Q_PER_KV
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    lse_slot = (row * N_Q_HEADS + head) * NUM_SPLITS + split_id
    out_base = partial_out_ptr + lse_slot * 256

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)

    if p_start >= p_end:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        kv_base = kv_head_off + phys_page * stride_kv_page + p_offs[:, None] * stride_kv_tok + d[None, :]
        k_blk = tl.load(k_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.float32)
        v_blk = tl.load(v_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(k_blk * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p_exp = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=0)
        acc = acc * alpha + tl.sum(p_exp[:, None] * v_blk, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(partial_lse_ptr + lse_slot, tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30))
    tl.store(out_base + d, acc * inv_l)


@triton.jit
def _qwen35_paged_gqa_decode_multi_kv_grouped_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    stride_ks_head,
    stride_ks_page,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    FP8_KV: tl.constexpr = False,
):
    """Tensor-Core grouped GQA decode loading each KV page once per KV head (BF16 or dynamic FP8 KV)."""
    row = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    h_offs = tl.arange(0, 16)
    h_mask = h_offs < N_Q_PER_KV
    q_head_ids = kv_h * N_Q_PER_KV + h_offs
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    lse_slots = (row * N_Q_HEADS + q_head_ids) * NUM_SPLITS + split_id

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slots, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_mask)
        tl.store(
            partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
            tl.zeros([16, 256], dtype=tl.float32),
            mask=h_mask[:, None],
        )
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)

    if p_start >= p_end:
        tl.store(partial_lse_ptr + lse_slots, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_mask)
        tl.store(
            partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
            tl.zeros([16, 256], dtype=tl.float32),
            mask=h_mask[:, None],
        )
        return

    q_tile = tl.load(
        q_ptr + (row * N_Q_HEADS + q_head_ids[:, None]) * 256 + d[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head
    ks_head_off = kv_h * stride_ks_head

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        kv_base = kv_head_off + phys_page * stride_kv_page + p_offs[:, None] * stride_kv_tok + d[None, :]
        k_blk = tl.load(k_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        v_blk = tl.load(v_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.bfloat16)

        scores = tl.dot(q_tile, tl.trans(k_blk)) * 0.0625
        if FP8_KV:
            s_base = ks_head_off + phys_page * stride_ks_page + p_offs
            ks_blk = tl.load(k_scale_ptr + s_base, mask=valid, other=1.0).to(tl.float32)
            vs_blk = tl.load(v_scale_ptr + s_base, mask=valid, other=1.0).to(tl.float32)
            scores = scores * ks_blk[None, :]
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p_exp = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        if FP8_KV:
            p_for_v = (p_exp * vs_blk[None, :]).to(tl.bfloat16)
        else:
            p_for_v = p_exp.to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_for_v, v_blk)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(partial_lse_ptr + lse_slots, tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30), mask=h_mask)
    tl.store(
        partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
        acc * inv_l[:, None],
        mask=h_mask[:, None],
    )


@triton.jit
def _qwen35_paged_gqa_decode_multi_kv_reduce_gated_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    gate_ptr,
    out_ptr,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    dst_base = out_ptr + (row * N_Q_HEADS + head) * 256

    if row >= num_active_rows:
        tl.store(dst_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    lse_base = (row * N_Q_HEADS + head) * NUM_SPLITS
    s_offs = tl.arange(0, NUM_SPLITS)
    lses = tl.load(partial_lse_ptr + lse_base + s_offs)
    m_max = tl.max(lses, axis=0)
    ws = tl.where(lses > -1.0e20, tl.exp(lses - m_max), 0.0)
    w_sum = tl.maximum(tl.sum(ws, axis=0), 1.0e-30)

    if NUM_SPLITS <= 32:
        norm_ws = ws / w_sum
        p_mat = tl.load(partial_out_ptr + (lse_base + s_offs[:, None]) * 256 + d[None, :])
        acc = tl.sum(norm_ws[:, None] * p_mat, axis=0)
    else:
        acc = tl.zeros([256], dtype=tl.float32)
        for s0 in tl.static_range(0, NUM_SPLITS, 32):
            s_c = s0 + tl.arange(0, 32)
            lse_c = tl.load(partial_lse_ptr + lse_base + s_c)
            w_c = tl.where(lse_c > -1.0e20, tl.exp(lse_c - m_max), 0.0) / w_sum
            p_mat = tl.load(partial_out_ptr + (lse_base + s_c[:, None]) * 256 + d[None, :])
            acc += tl.sum(w_c[:, None] * p_mat, axis=0)

    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    out_val = acc * tl.sigmoid(g)
    tl.store(dst_base + d, out_val.to(tl.bfloat16))


@triton.jit
def _qwen35_paged_gqa_decode_multi_kv_grouped_4p_fp8_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    stride_ks_head,
    stride_ks_page,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """4-page (BLOCK_N=64) native FP8 Q@K grouped paged GQA decode (1.43x-1.56x faster at 8K-32K)."""
    row = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    h_offs = tl.arange(0, 16)
    h_mask = h_offs < N_Q_PER_KV
    q_head_ids = kv_h * N_Q_PER_KV + h_offs
    d = tl.arange(0, 256)
    lse_slots = (row * N_Q_HEADS + q_head_ids) * NUM_SPLITS + split_id

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slots, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_mask)
        tl.store(
            partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
            tl.zeros([16, 256], dtype=tl.float32),
            mask=h_mask[:, None],
        )
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)

    if p_start >= p_end:
        tl.store(partial_lse_ptr + lse_slots, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_mask)
        tl.store(
            partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
            tl.zeros([16, 256], dtype=tl.float32),
            mask=h_mask[:, None],
        )
        return

    q_f = tl.load(
        q_ptr + (row * N_Q_HEADS + q_head_ids[:, None]) * 256 + d[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    q_sc = tl.maximum(tl.max(tl.abs(q_f)), 1.0e-6) * (1.0 / 448.0)
    q_fp8 = tl.minimum(tl.maximum(q_f * (1.0 / q_sc), -448.0), 448.0).to(tl.float8e4nv)
    qk_sc = 0.09016844005556021 * q_sc

    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head
    ks_head_off = kv_h * stride_ks_head
    bt_base = block_table_ptr + row * stride_bt_row

    n4 = tl.arange(0, 64)
    p4_sel = n4 // 16
    t4_sel = n4 % 16
    p_offs = tl.arange(0, 16)
    p_bulk_end = p_start + ((p_end - p_start) // 4) * 4

    for p_idx in range(p_start, p_bulk_end, 4):
        pp = tl.load(bt_base + p_idx + p4_sel).to(tl.int64)
        tok_pos = (p_idx + p4_sel) * 16 + t4_sel
        valid = tok_pos < seq_len
        kv_base = kv_head_off + pp[:, None] * stride_kv_page + t4_sel[:, None] * stride_kv_tok + d[None, :]
        s_base = ks_head_off + pp * stride_ks_page + t4_sel
        k_blk = tl.load(k_cache_ptr + kv_base, mask=valid[:, None], other=0.0)
        ks_blk = tl.load(k_scale_ptr + s_base, mask=valid, other=1.0).to(tl.float32)
        vs_blk = tl.load(v_scale_ptr + s_base, mask=valid, other=1.0).to(tl.float32)
        scores = tl.dot(q_fp8, tl.trans(k_blk)) * (qk_sc * ks_blk[None, :])
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.where(valid[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        v_blk = tl.load(v_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        acc = tl.dot((p_exp * vs_blk[None, :]).to(tl.bfloat16), v_blk, acc * alpha[:, None])
        m_i = m_new

    for p_idx in range(p_bulk_end, p_end):
        pp = tl.load(bt_base + p_idx).to(tl.int64)
        tok_pos = p_idx * 16 + p_offs
        valid = tok_pos < seq_len
        kv_base = kv_head_off + pp * stride_kv_page + p_offs[:, None] * stride_kv_tok + d[None, :]
        s_base = ks_head_off + pp * stride_ks_page + p_offs
        k_blk = tl.load(k_cache_ptr + kv_base, mask=valid[:, None], other=0.0)
        ks_blk = tl.load(k_scale_ptr + s_base, mask=valid, other=1.0).to(tl.float32)
        vs_blk = tl.load(v_scale_ptr + s_base, mask=valid, other=1.0).to(tl.float32)
        scores = tl.dot(q_fp8, tl.trans(k_blk)) * (qk_sc * ks_blk[None, :])
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.where(valid[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        v_blk = tl.load(v_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        acc = tl.dot((p_exp * vs_blk[None, :]).to(tl.bfloat16), v_blk, acc * alpha[:, None])
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    ln2: tl.constexpr = 0.6931471805599453
    tl.store(
        partial_lse_ptr + lse_slots,
        tl.where(l_i > 0.0, m_i * ln2 + tl.log(l_i), -1.0e30),
        mask=h_mask,
    )
    tl.store(
        partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
        acc * inv_l[:, None],
        mask=h_mask[:, None],
    )


def qwen35_paged_gqa_decode_multi_kv_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_active_rows: int,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
    out_buf: torch.Tensor,
    n_q_heads: int,
    n_q_per_kv: int,
    num_splits: int = 8,
    page_size: int = 16,
    use_grouped: bool = False,
    k_scale_layer: torch.Tensor | None = None,
    v_scale_layer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-KV-head Split-K paged GQA decode + sigmoid output gate into `out_buf`."""
    rows = q.shape[0]
    n_kv_heads = n_q_heads // n_q_per_kv
    fp8_kv = k_scale_layer is not None and v_scale_layer is not None
    if fp8_kv and use_grouped and 4 <= n_q_per_kv <= 16 and page_size == 16:
        assert k_scale_layer is not None and v_scale_layer is not None
        _qwen35_paged_gqa_decode_multi_kv_grouped_4p_fp8_splitk_kernel[
            (rows, n_kv_heads, num_splits)
        ](
            q,
            k_cache_layer,
            v_cache_layer,
            k_scale_layer,
            v_scale_layer,
            block_table,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            k_scale_layer.stride(0),
            k_scale_layer.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            N_Q_PER_KV=n_q_per_kv,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            num_warps=4,
            num_stages=2,
        )
    elif use_grouped and 4 <= n_q_per_kv <= 16 and page_size == 16:
        ks_ptr = k_scale_layer if fp8_kv else k_cache_layer
        vs_ptr = v_scale_layer if fp8_kv else v_cache_layer
        assert ks_ptr is not None and vs_ptr is not None
        _qwen35_paged_gqa_decode_multi_kv_grouped_splitk_kernel[(rows, n_kv_heads, num_splits)](
            q,
            k_cache_layer,
            v_cache_layer,
            ks_ptr,
            vs_ptr,
            block_table,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            k_scale_layer.stride(0) if fp8_kv and k_scale_layer is not None else 0,
            k_scale_layer.stride(1) if fp8_kv and k_scale_layer is not None else 0,
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            N_Q_PER_KV=n_q_per_kv,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            FP8_KV=fp8_kv,
            num_warps=4,
            num_stages=2,
        )
    else:
        _qwen35_paged_gqa_decode_multi_kv_splitk_kernel[(rows, n_q_heads, num_splits)](
            q,
            k_cache_layer,
            v_cache_layer,
            block_table,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            N_Q_PER_KV=n_q_per_kv,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
    _qwen35_paged_gqa_decode_multi_kv_reduce_gated_kernel[(rows, n_q_heads)](
        partial_out_buf,
        partial_lse_buf,
        gate,
        out_buf,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out_buf[:rows]


@triton.jit
def _qwen35_paged_gqa_verify_multi_kv_grouped_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    positions_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    WIDTH: tl.constexpr,
    M_TILE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Split-KV grouped causal paged GQA verify kernel for speculative decoding.

    Fuses all `WIDTH` verify positions x `N_Q_PER_KV` Q-heads into a single
    `[M_TILE, 256]` Tensor-Core tile (`M_TILE=16` for `WIDTH=4, N_Q_PER_KV=4`)
    and parallelizes across `NUM_SPLITS` KV splits (e.g. 128-256 CTAs on 170 SMs),
    reading each KV page ONCE for all `WIDTH * N_Q_PER_KV` queries.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    m_offs = tl.arange(0, M_TILE)
    n_valid_m: tl.constexpr = WIDTH * N_Q_PER_KV
    m_mask = m_offs < n_valid_m
    t_idx = m_offs // N_Q_PER_KV
    h_idx = m_offs % N_Q_PER_KV
    row_ids = seq_idx * WIDTH + t_idx
    q_head_ids = kv_h * N_Q_PER_KV + h_idx
    d = tl.arange(0, 256)
    lse_slots = (row_ids * N_Q_HEADS + q_head_ids) * NUM_SPLITS + split_id

    if seq_idx * WIDTH >= num_active_rows:
        tl.store(
            partial_lse_ptr + lse_slots,
            tl.full([M_TILE], -1.0e30, dtype=tl.float32),
            mask=m_mask,
        )
        tl.store(
            partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
            tl.zeros([M_TILE, 256], dtype=tl.float32),
            mask=m_mask[:, None],
        )
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)

    if p_start >= p_end:
        tl.store(
            partial_lse_ptr + lse_slots,
            tl.full([M_TILE], -1.0e30, dtype=tl.float32),
            mask=m_mask,
        )
        tl.store(
            partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
            tl.zeros([M_TILE, 256], dtype=tl.float32),
            mask=m_mask[:, None],
        )
        return

    q_pos = tl.load(positions_ptr + row_ids, mask=m_mask, other=0).to(tl.int64)
    q_blk = tl.load(
        q_ptr + (row_ids[:, None] * N_Q_HEADS + q_head_ids[:, None]) * 256 + d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([M_TILE], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([M_TILE], dtype=tl.float32)
    acc = tl.zeros([M_TILE, 256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head
    bt_base = block_table_ptr + seq_idx * stride_bt_row
    p_offs = tl.arange(0, PAGE_SIZE)

    for p_idx in range(p_start, p_end):
        pp = tl.load(bt_base + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        tok_valid = tok_pos < seq_len
        kv_base = kv_head_off + pp * stride_kv_page + p_offs[:, None] * stride_kv_tok + d[None, :]
        k_blk = tl.load(k_cache_ptr + kv_base, mask=tok_valid[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(q_blk, tl.trans(k_blk)) * 0.0625
        causal_valid = (tok_pos[None, :] <= q_pos[:, None]) & tok_valid[None, :]
        scores = tl.where(causal_valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_new > -1.0e20, tl.exp(m_i - m_new), 0.0)
        p_exp = tl.where(causal_valid, tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        v_blk = tl.load(v_cache_ptr + kv_base, mask=tok_valid[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_blk)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(
        partial_lse_ptr + lse_slots,
        tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30),
        mask=m_mask,
    )
    tl.store(
        partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
        acc * inv_l[:, None],
        mask=m_mask[:, None],
    )


def qwen35_paged_gqa_verify_multi_kv_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_seqs: int,
    width: int,
    num_active_rows: int,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
    out_buf: torch.Tensor,
    n_q_heads: int,
    n_q_per_kv: int,
    num_splits: int = 32,
    page_size: int = 16,
) -> torch.Tensor:
    """Split-KV grouped causal paged GQA verify + sigmoid output gate."""
    rows = num_seqs * width
    n_kv_heads = n_q_heads // n_q_per_kv
    m_raw = width * n_q_per_kv
    m_tile = 16
    while m_tile < m_raw:
        m_tile *= 2
    _qwen35_paged_gqa_verify_multi_kv_grouped_splitk_kernel[(num_seqs, n_kv_heads, num_splits)](
        q,
        k_cache_layer,
        v_cache_layer,
        block_table,
        seq_lens,
        positions,
        partial_out_buf,
        partial_lse_buf,
        block_table.stride(0),
        k_cache_layer.stride(0),
        k_cache_layer.stride(1),
        k_cache_layer.stride(2),
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        N_Q_PER_KV=n_q_per_kv,
        WIDTH=width,
        M_TILE=m_tile,
        NUM_SPLITS=num_splits,
        PAGE_SIZE=page_size,
        num_warps=4,
        num_stages=2,
    )
    _qwen35_paged_gqa_decode_multi_kv_reduce_gated_kernel[(rows, n_q_heads)](
        partial_out_buf,
        partial_lse_buf,
        gate,
        out_buf,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out_buf[:rows]


# ---------------------------------------------------------------------------
# 5. Multi-KV-head Paged GQA Prefill (Varlen + Grouped-4 2-Page Causal + Sigmoid Gate)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_paged_gqa_prefill_grouped4_2p_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """4-Q-head-grouped 2-page-tiled causal paged GQA prefill + sigmoid gate.

    Loads each KV page once for all `N_Q_PER_KV=4` query heads (`BLOCK_M=64`),
    processes 2 KV pages (`BLOCK_N=32`) per inner iteration over strictly past pages
    without causal masking, and handles boundary pages causally.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    kv_h = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_q_len = q_end - q_start
    t_base = q_blk * BLOCK_T
    if t_base >= seq_q_len:
        return

    BLOCK_M: tl.constexpr = BLOCK_T * N_Q_PER_KV
    m_idx = tl.arange(0, BLOCK_M)
    t_local = m_idx // N_Q_PER_KV
    qh_local = m_idx % N_Q_PER_KV
    row_ids = q_start + t_base + t_local
    m_valid = (t_base + t_local) < seq_q_len
    q_head = kv_h * N_Q_PER_KV + qh_local

    q_pos = tl.load(positions_ptr + row_ids, mask=m_valid, other=-1).to(tl.int64)
    last_valid_row = tl.minimum(q_end - 1, q_start + t_base + BLOCK_T - 1)
    max_q_pos = tl.load(positions_ptr + last_valid_row).to(tl.int64)
    min_q_pos = tl.load(positions_ptr + q_start + t_base).to(tl.int64)
    num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
    full_pages = min_q_pos // PAGE_SIZE
    full_pairs = (full_pages // 2) * 2

    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)
    n2_offs = tl.arange(0, 32)
    p2_sel = n2_offs // 16
    t2_sel = n2_offs % 16

    q_tile = tl.load(
        q_ptr + (row_ids[:, None] * N_Q_HEADS + q_head[:, None]) * 256 + d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head
    bt_base = block_table_ptr + seq_idx * stride_bt_row
    qk_scale_log2: tl.constexpr = 0.09016844005556021

    for p_idx in range(0, full_pairs, 2):
        pp0 = tl.load(bt_base + p_idx).to(tl.int64)
        pp1 = tl.load(bt_base + p_idx + 1).to(tl.int64)
        pp = tl.where(p2_sel == 0, pp0, pp1)
        kv_base = (
            kv_head_off
            + pp[:, None] * stride_kv_page
            + t2_sel[:, None] * stride_kv_tok
            + d[None, :]
        )
        k_blk = tl.load(k_cache_ptr + kv_base).to(tl.bfloat16)
        v_blk = tl.load(v_cache_ptr + kv_base).to(tl.bfloat16)

        scores = tl.dot(q_tile, tl.trans(k_blk)) * qk_scale_log2
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.math.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        acc = tl.dot(p_exp.to(tl.bfloat16), v_blk, acc * alpha[:, None])
        m_i = m_new

    for p_idx in range(full_pairs, num_pages):
        phys_page = tl.load(bt_base + p_idx).to(tl.int64)
        k_pos = p_idx * PAGE_SIZE + p_offs
        kv_base = (
            kv_head_off
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        k_blk = tl.load(k_cache_ptr + kv_base).to(tl.bfloat16)
        v_blk = tl.load(v_cache_ptr + kv_base).to(tl.bfloat16)

        scores = tl.dot(q_tile, tl.trans(k_blk)) * qk_scale_log2
        causal = m_valid[:, None] & (k_pos[None, :] <= q_pos[:, None])
        scores = tl.where(causal, scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        acc = tl.dot(p_exp.to(tl.bfloat16), v_blk, acc * alpha[:, None])
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g_tile = tl.load(
        gate_ptr + (row_ids[:, None] * N_Q_HEADS + q_head[:, None]) * 256 + d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    out_tile = (acc * inv_l[:, None]) * tl.sigmoid(g_tile)
    tl.store(
        out_ptr + (row_ids[:, None] * N_Q_HEADS + q_head[:, None]) * 256 + d[None, :],
        out_tile.to(tl.bfloat16),
        mask=m_valid[:, None],
    )


@triton.jit
def _qwen35_paged_gqa_prefill_grouped4_2p_splitd_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """4-Q-head-grouped 2-page Split-D (128+128) causal paged GQA prefill + sigmoid gate.

    Splits D=256 into two 128-wide halves so `BLOCK_T=32` (`BLOCK_M=128`) fits in SM120
    101 KB SMEM with `num_stages=2`, halving KV HBM traffic and doubling TC utilization.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    kv_h = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_q_len = q_end - q_start
    t_base = q_blk * BLOCK_T
    if t_base >= seq_q_len:
        return

    BLOCK_M: tl.constexpr = BLOCK_T * N_Q_PER_KV
    m_idx = tl.arange(0, BLOCK_M)
    t_local = m_idx // N_Q_PER_KV
    qh_local = m_idx % N_Q_PER_KV
    row_ids = q_start + t_base + t_local
    m_valid = (t_base + t_local) < seq_q_len
    q_head = kv_h * N_Q_PER_KV + qh_local

    q_pos = tl.load(positions_ptr + row_ids, mask=m_valid, other=-1).to(tl.int64)
    last_valid_row = tl.minimum(q_end - 1, q_start + t_base + BLOCK_T - 1)
    max_q_pos = tl.load(positions_ptr + last_valid_row).to(tl.int64)
    min_q_pos = tl.load(positions_ptr + q_start + t_base).to(tl.int64)
    num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
    full_pages = min_q_pos // PAGE_SIZE
    full_pairs = (full_pages // 2) * 2

    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    p_offs = tl.arange(0, PAGE_SIZE)
    n2_offs = tl.arange(0, 32)
    p2_sel = n2_offs // 16
    t2_sel = n2_offs % 16

    qk_scale_log2: tl.constexpr = 0.09016844005556021
    q_row_base = (row_ids[:, None] * N_Q_HEADS + q_head[:, None]) * 256
    q0 = (
        tl.load(q_ptr + q_row_base + d0[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
        * qk_scale_log2
    ).to(tl.bfloat16)
    q1 = (
        tl.load(q_ptr + q_row_base + d1[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
        * qk_scale_log2
    ).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head
    bt_base = block_table_ptr + seq_idx * stride_bt_row

    for p_idx in range(0, full_pairs, 2):
        pp = tl.load(bt_base + p_idx + p2_sel).to(tl.int64)
        kv_row = kv_head_off + pp[:, None] * stride_kv_page + t2_sel[:, None] * stride_kv_tok
        k0 = tl.load(k_cache_ptr + kv_row + d0[None, :]).to(tl.bfloat16)
        k1 = tl.load(k_cache_ptr + kv_row + d1[None, :]).to(tl.bfloat16)
        scores = tl.dot(q0, tl.trans(k0))
        scores = tl.dot(q1, tl.trans(k1), scores)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.math.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        p_bf = p_exp.to(tl.bfloat16)
        v0 = tl.load(v_cache_ptr + kv_row + d0[None, :]).to(tl.bfloat16)
        v1 = tl.load(v_cache_ptr + kv_row + d1[None, :]).to(tl.bfloat16)
        acc0 = tl.dot(p_bf, v0, acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf, v1, acc1 * alpha[:, None])
        m_i = m_new

    for p_idx in range(full_pairs, num_pages):
        phys_page = tl.load(bt_base + p_idx).to(tl.int64)
        k_pos = p_idx * PAGE_SIZE + p_offs
        kv_row = kv_head_off + phys_page * stride_kv_page + p_offs[:, None] * stride_kv_tok
        k0 = tl.load(k_cache_ptr + kv_row + d0[None, :]).to(tl.bfloat16)
        k1 = tl.load(k_cache_ptr + kv_row + d1[None, :]).to(tl.bfloat16)
        scores = tl.dot(q0, tl.trans(k0))
        scores = tl.dot(q1, tl.trans(k1), scores)

        causal = m_valid[:, None] & (k_pos[None, :] <= q_pos[:, None])
        scores = tl.where(causal, scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        p_bf = p_exp.to(tl.bfloat16)
        v0 = tl.load(v_cache_ptr + kv_row + d0[None, :]).to(tl.bfloat16)
        v1 = tl.load(v_cache_ptr + kv_row + d1[None, :]).to(tl.bfloat16)
        acc0 = tl.dot(p_bf, v0, acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf, v1, acc1 * alpha[:, None])
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g0 = tl.load(gate_ptr + q_row_base + d0[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
    g1 = tl.load(gate_ptr + q_row_base + d1[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
    tl.store(
        out_ptr + q_row_base + d0[None, :],
        ((acc0 * inv_l[:, None]) * tl.sigmoid(g0)).to(tl.bfloat16),
        mask=m_valid[:, None],
    )
    tl.store(
        out_ptr + q_row_base + d1[None, :],
        ((acc1 * inv_l[:, None]) * tl.sigmoid(g1)).to(tl.bfloat16),
        mask=m_valid[:, None],
    )


@triton.jit
def _qwen35_paged_gqa_prefill_multi_kv_tiled_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Tiled FlashAttention-style causal paged GQA prefill + sigmoid gate.

    Supports both fresh prefill (`positions = 0..L-1`) and chunked/APC prefill
    (`positions = C..C+L-1`) using `k_pos <= q_pos` causal masking.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)
    kv_h = head // N_Q_PER_KV

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_q_len = q_end - q_start
    m_base = q_blk * BLOCK_M
    if m_base >= seq_q_len:
        return

    m_offs = tl.arange(0, BLOCK_M)
    row_ids = q_start + m_base + m_offs
    m_valid = (m_base + m_offs) < seq_q_len
    q_pos = tl.load(positions_ptr + row_ids, mask=m_valid, other=-1).to(tl.int64)

    last_valid_row = tl.minimum(q_end - 1, q_start + m_base + BLOCK_M - 1)
    max_q_pos = tl.load(positions_ptr + last_valid_row).to(tl.int64)
    num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE

    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    q_tile = tl.load(
        q_ptr + (row_ids[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        k_pos = p_idx * PAGE_SIZE + p_offs
        kv_base = kv_head_off + phys_page * stride_kv_page + p_offs[:, None] * stride_kv_tok + d[None, :]
        k_blk = tl.load(k_cache_ptr + kv_base).to(tl.bfloat16)
        v_blk = tl.load(v_cache_ptr + kv_base).to(tl.bfloat16)

        scores = tl.dot(q_tile, tl.trans(k_blk)) * 0.0625
        causal = m_valid[:, None] & (k_pos[None, :] <= q_pos[:, None])
        scores = tl.where(causal, scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p_exp = tl.where(causal, tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_blk)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g_tile = tl.load(
        gate_ptr + (row_ids[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    out_tile = (acc * inv_l[:, None]) * tl.sigmoid(g_tile)
    tl.store(
        out_ptr + (row_ids[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        out_tile.to(tl.bfloat16),
        mask=m_valid[:, None],
    )


@triton.jit
def _qwen35_paged_gqa_prefill_grouped4_4p_fp8_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    stride_ks_head,
    stride_ks_page,
    N_Q_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """4-Q-head-grouped 4-page (BLOCK_N=64) dynamic FP8 KV causal paged GQA prefill + sigmoid gate."""
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    kv_h = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_q_len = q_end - q_start
    t_base = q_blk * BLOCK_T
    if t_base >= seq_q_len:
        return

    BLOCK_M: tl.constexpr = BLOCK_T * N_Q_PER_KV
    m_idx = tl.arange(0, BLOCK_M)
    t_local = m_idx // N_Q_PER_KV
    qh_local = m_idx % N_Q_PER_KV
    row_ids = q_start + t_base + t_local
    m_valid = (t_base + t_local) < seq_q_len
    q_head = kv_h * N_Q_PER_KV + qh_local

    q_pos = tl.load(positions_ptr + row_ids, mask=m_valid, other=-1).to(tl.int64)
    last_valid_row = tl.minimum(q_end - 1, q_start + t_base + BLOCK_T - 1)
    max_q_pos = tl.load(positions_ptr + last_valid_row).to(tl.int64)
    min_q_pos = tl.load(positions_ptr + q_start + t_base).to(tl.int64)
    num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
    full_pages = min_q_pos // PAGE_SIZE
    full_quads = (full_pages // 4) * 4

    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)
    n4_offs = tl.arange(0, 64)
    p4_sel = n4_offs // 16
    t4_sel = n4_offs % 16

    q_f = tl.load(
        q_ptr + (row_ids[:, None] * N_Q_HEADS + q_head[:, None]) * 256 + d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    q_max = tl.maximum(tl.max(tl.abs(q_f)), 1.0e-6)
    q_scale = q_max * (1.0 / 448.0)
    q_fp8 = tl.minimum(tl.maximum(q_f * (1.0 / q_scale), -448.0), 448.0).to(tl.float8e4nv)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head
    ks_head_off = kv_h * stride_ks_head
    bt_base = block_table_ptr + seq_idx * stride_bt_row
    qk_scale_log2 = 0.09016844005556021 * q_scale

    for p_idx in range(0, full_quads, 4):
        pp = tl.load(bt_base + p_idx + p4_sel).to(tl.int64)
        kv_base = kv_head_off + pp[:, None] * stride_kv_page + t4_sel[:, None] * stride_kv_tok + d[None, :]
        s_base = ks_head_off + pp * stride_ks_page + t4_sel
        k_blk = tl.load(k_cache_ptr + kv_base)
        ks_blk = tl.load(k_scale_ptr + s_base).to(tl.float32)
        vs_blk = tl.load(v_scale_ptr + s_base).to(tl.float32)

        scores = tl.dot(q_fp8, tl.trans(k_blk)) * (qk_scale_log2 * ks_blk[None, :])
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.math.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        v_blk = tl.load(v_cache_ptr + kv_base)
        pv_w = p_exp * vs_blk[None, :]
        pv_sc = tl.maximum(tl.max(pv_w), 1.0e-12) * (1.0 / 448.0)
        p_fp8 = (pv_w * (1.0 / pv_sc)).to(tl.float8e4nv)
        acc = acc * alpha[:, None] + tl.dot(p_fp8, v_blk) * pv_sc
        m_i = m_new

    for p_idx in range(full_quads, num_pages):
        phys_page = tl.load(bt_base + p_idx).to(tl.int64)
        k_pos = p_idx * PAGE_SIZE + p_offs
        kv_base = kv_head_off + phys_page * stride_kv_page + p_offs[:, None] * stride_kv_tok + d[None, :]
        s_base = ks_head_off + phys_page * stride_ks_page + p_offs
        k_blk = tl.load(k_cache_ptr + kv_base)
        ks_blk = tl.load(k_scale_ptr + s_base).to(tl.float32)
        vs_blk = tl.load(v_scale_ptr + s_base).to(tl.float32)

        scores = tl.dot(q_fp8, tl.trans(k_blk)) * (qk_scale_log2 * ks_blk[None, :])
        causal = m_valid[:, None] & (k_pos[None, :] <= q_pos[:, None])
        scores = tl.where(causal, scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p_exp = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        v_blk = tl.load(v_cache_ptr + kv_base).to(tl.bfloat16)
        acc = tl.dot((p_exp * vs_blk[None, :]).to(tl.bfloat16), v_blk, acc * alpha[:, None])
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g_tile = tl.load(
        gate_ptr + (row_ids[:, None] * N_Q_HEADS + q_head[:, None]) * 256 + d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    out_tile = (acc * inv_l[:, None]) * tl.sigmoid(g_tile)
    tl.store(
        out_ptr + (row_ids[:, None] * N_Q_HEADS + q_head[:, None]) * 256 + d[None, :],
        out_tile.to(tl.bfloat16),
        mask=m_valid[:, None],
    )


def qwen35_paged_gqa_prefill_multi_kv_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    *,
    out_buf: torch.Tensor,
    num_seqs: int,
    max_seq_len: int,
    n_q_heads: int,
    n_q_per_kv: int,
    page_size: int = 16,
    k_scale_layer: torch.Tensor | None = None,
    v_scale_layer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch multi-KV-head causal paged GQA prefill + sigmoid gate."""
    rows = q.shape[0]
    fp8_kv = k_scale_layer is not None and v_scale_layer is not None
    if fp8_kv and n_q_per_kv == 4 and page_size == 16:
        assert k_scale_layer is not None and v_scale_layer is not None
        n_kv_heads = n_q_heads // n_q_per_kv
        block_t = 8
        max_q_blks = triton.cdiv(max(1, max_seq_len), block_t)
        _qwen35_paged_gqa_prefill_grouped4_4p_fp8_gated_kernel[(num_seqs, max_q_blks, n_kv_heads)](
            q,
            gate,
            k_cache_layer,
            v_cache_layer,
            k_scale_layer,
            v_scale_layer,
            block_table,
            query_start_loc,
            positions,
            out_buf,
            block_table.stride(0),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            k_scale_layer.stride(0),
            k_scale_layer.stride(1),
            N_Q_HEADS=n_q_heads,
            N_Q_PER_KV=n_q_per_kv,
            PAGE_SIZE=page_size,
            BLOCK_T=block_t,
            num_warps=4,
            num_stages=2,
        )
        return out_buf[:rows]
    if n_q_per_kv == 4 and page_size == 16 and max_seq_len >= 16:
        n_kv_heads = n_q_heads // n_q_per_kv
        q_blks_32 = triton.cdiv(max(1, max_seq_len), 32)
        if max_seq_len >= 32 and (num_seqs * q_blks_32 * n_kv_heads) >= 170:
            _qwen35_paged_gqa_prefill_grouped4_2p_splitd_gated_kernel[
                (num_seqs, q_blks_32, n_kv_heads)
            ](
                q,
                gate,
                k_cache_layer,
                v_cache_layer,
                block_table,
                query_start_loc,
                positions,
                out_buf,
                block_table.stride(0),
                k_cache_layer.stride(0),
                k_cache_layer.stride(1),
                k_cache_layer.stride(2),
                N_Q_HEADS=n_q_heads,
                N_Q_PER_KV=n_q_per_kv,
                PAGE_SIZE=page_size,
                BLOCK_T=32,
                num_warps=8,
                num_stages=2,
            )
            return out_buf[:rows]
        block_t = 16
        max_q_blks = triton.cdiv(max(1, max_seq_len), block_t)
        _qwen35_paged_gqa_prefill_grouped4_2p_gated_kernel[(num_seqs, max_q_blks, n_kv_heads)](
            q,
            gate,
            k_cache_layer,
            v_cache_layer,
            block_table,
            query_start_loc,
            positions,
            out_buf,
            block_table.stride(0),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            N_Q_HEADS=n_q_heads,
            N_Q_PER_KV=n_q_per_kv,
            PAGE_SIZE=page_size,
            BLOCK_T=block_t,
            num_warps=4,
            num_stages=2,
        )
        return out_buf[:rows]
    block_m = 32 if max_seq_len >= 32 else 16
    max_q_blks = triton.cdiv(max(1, max_seq_len), block_m)
    _qwen35_paged_gqa_prefill_multi_kv_tiled_gated_kernel[(num_seqs, max_q_blks, n_q_heads)](
        q,
        gate,
        k_cache_layer,
        v_cache_layer,
        block_table,
        query_start_loc,
        positions,
        out_buf,
        block_table.stride(0),
        k_cache_layer.stride(0),
        k_cache_layer.stride(1),
        k_cache_layer.stride(2),
        N_Q_HEADS=n_q_heads,
        N_Q_PER_KV=n_q_per_kv,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return out_buf[:rows]


# ---------------------------------------------------------------------------
# 6. GatedDeltaNet (`linear_attention`, arbitrary n_k_heads / n_v_heads)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_causal_conv1d_decode_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    num_active_rows,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    if row >= num_active_rows:
        tl.store(qkv_out_ptr + row * CONV_DIM + c, tl.zeros([BLOCK_C], dtype=tl.bfloat16), mask=mask)
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=mask, other=0.0).to(tl.float32)

    state_base = conv_state_ptr + slot * stride_state_slot + c * 3
    if pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(state_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.float32)

    tl.store(state_base + 0, s1.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 2, x.to(tl.bfloat16), mask=mask)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
    y = acc * tl.sigmoid(acc)
    tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen35_causal_conv1d_prefill_varlen_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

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
        s0 = tl.load(state_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
        y = acc * tl.sigmoid(acc)
        tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=mask)
        s0 = s1
        s1 = s2
        s2 = x
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                save_base = save_conv_state_ptr + save_slot * stride_state_slot + c * 3
                tl.store(save_base + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(save_base + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(save_base + 2, s2.to(tl.bfloat16), mask=mask)

    tl.store(state_base + 0, s0.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 1, s1.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 2, s2.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen35_gated_delta_decode_kernel(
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
    N_K_HEADS: tl.constexpr,
    N_V_HEADS: tl.constexpr,
):
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    row = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // V_PER_K

    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    if row >= num_active_rows:
        tl.store(
            attn_out_ptr + row * V_DIM + v_head * 128 + offs_v,
            tl.zeros([BLOCK_V], dtype=tl.bfloat16),
        )
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)

    q = tl.load(qkv_conv_ptr + row * CONV_DIM + k_head * 128 + offs_k).to(tl.float32)
    k = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM + k_head * 128 + offs_k).to(tl.float32)
    v = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_v).to(tl.float32)

    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

    b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + B_OFF + v_head).to(tl.float32)
    a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + A_OFF + v_head).to(tl.float32)
    a_log = tl.load(a_log_ptr + v_head).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    beta = tl.sigmoid(b_raw)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    decay = tl.exp(-tl.exp(a_log) * softplus)

    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[:, None] * 128
        + offs_k[None, :]
    )
    if pos == 0:
        state = tl.zeros([BLOCK_V, 128], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs).to(tl.float32)

    state = state * decay
    kv_mem = tl.sum(state * k[None, :], axis=1)
    delta = (v - kv_mem) * beta
    state = state + delta[:, None] * k[None, :]
    out_v = tl.sum(state * q[None, :], axis=1)

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))
    tl.store(attn_out_ptr + row * V_DIM + v_head * 128 + offs_v, out_v.to(tl.bfloat16))


@triton.jit
def _qwen35_gated_delta_prefill_varlen_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    BLOCK_V: tl.constexpr,
    N_K_HEADS: tl.constexpr,
    N_V_HEADS: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // V_PER_K

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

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
        q = tl.load(qkv_conv_ptr + row * CONV_DIM + k_head * 128 + offs_k).to(tl.float32)
        k = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM + k_head * 128 + offs_k).to(tl.float32)
        v = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_v).to(
            tl.float32
        )

        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

        b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + B_OFF + v_head).to(tl.float32)
        a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + A_OFF + v_head).to(tl.float32)
        beta = tl.sigmoid(b_raw)
        sp_in = a_raw + dt_bias
        softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        decay = tl.exp(neg_a * softplus)

        state = state * decay
        kv_mem = tl.sum(state * k[:, None], axis=0)
        delta = (v - kv_mem) * beta
        state = state + k[:, None] * delta[None, :]
        out_v = tl.sum(state * q[:, None], axis=0)
        tl.store(attn_out_ptr + row * V_DIM + v_head * 128 + offs_v, out_v.to(tl.bfloat16))
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                save_ptrs = (
                    save_ssm_state_ptr
                    + save_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(save_ptrs, state.to(save_ssm_state_ptr.dtype.element_ty))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


@triton.jit
def _qwen35_gated_delta_prefill_ranges_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    range_starts_ptr,
    range_ends_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    BLOCK_V: tl.constexpr,
    N_K_HEADS: tl.constexpr,
    N_V_HEADS: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    """Range-based sequential GDN prefill for tiny prefixes (<=63 tok) & mixed decode rows."""
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // V_PER_K

    q_start = tl.load(range_starts_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(range_ends_ptr + seq_idx).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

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
        q = tl.load(qkv_conv_ptr + row * CONV_DIM + k_head * 128 + offs_k).to(tl.float32)
        k = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM + k_head * 128 + offs_k).to(tl.float32)
        v = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_v).to(
            tl.float32
        )

        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

        b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + B_OFF + v_head).to(tl.float32)
        a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + A_OFF + v_head).to(tl.float32)
        beta = tl.sigmoid(b_raw)
        sp_in = a_raw + dt_bias
        softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        decay = tl.exp(neg_a * softplus)

        state = state * decay
        kv_mem = tl.sum(state * k[:, None], axis=0)
        delta = (v - kv_mem) * beta
        state = state + k[:, None] * delta[None, :]
        out_v = tl.sum(state * q[:, None], axis=0)
        tl.store(attn_out_ptr + row * V_DIM + v_head * 128 + offs_v, out_v.to(tl.bfloat16))
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                save_ptrs = (
                    save_ssm_state_ptr
                    + save_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(save_ptrs, state.to(save_ssm_state_ptr.dtype.element_ty))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


@triton.jit
def _qwen35_rmsnorm_gated_kernel(
    x_ptr,
    qkvzba_ptr,
    w_ptr,
    out_ptr,
    amax_ptr,
    stride_qkvzba_row,
    eps,
    num_active_rows,
    CONV_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    USE_SILU: tl.constexpr = True,
    TRACK_AMAX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 128)

    if row >= num_active_rows:
        tl.store(out_ptr + row * V_DIM + v_head * 128 + d, tl.zeros([128], dtype=tl.bfloat16))
        return

    x = tl.load(x_ptr + row * V_DIM + v_head * 128 + d).to(tl.float32)
    z = tl.load(qkvzba_ptr + row * stride_qkvzba_row + CONV_DIM + v_head * 128 + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 128.0) + eps)
    normed = (x * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    gate = z * tl.sigmoid(z) if USE_SILU else tl.sigmoid(z)
    y_bf = (normed * gate).to(tl.bfloat16)
    tl.store(out_ptr + row * V_DIM + v_head * 128 + d, y_bf)
    if TRACK_AMAX:
        m = tl.max(tl.abs(y_bf.to(tl.float32)), axis=0)
        tl.atomic_max(amax_ptr, m)


def qwen35_gdn_decode(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    gated_norm_w: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    num_active_rows: int,
    qkv_conv_buf: torch.Tensor,
    attn_raw_buf: torch.Tensor,
    attn_normed_buf: torch.Tensor,
    eps: float = 1e-6,
    n_k_heads: int = 16,
    n_v_heads: int = 32,
    gate_silu: bool = True,
) -> torch.Tensor:
    """CUDA-Graph-safe GatedDeltaNet decode for arbitrary `(n_k_heads, n_v_heads)`."""
    rows = qkvzba.shape[0]
    v_dim = n_v_heads * 128
    conv_dim = (n_k_heads * 2 + n_v_heads) * 128
    _qwen35_causal_conv1d_decode_kernel[(rows, conv_dim // 128)](
        qkvzba,
        conv_state,
        conv_w,
        positions,
        req_slot_ids,
        qkv_conv_buf,
        qkvzba.stride(0),
        conv_state.stride(0),
        num_active_rows,
        CONV_DIM=conv_dim,
        BLOCK_C=128,
        num_warps=4,
    )
    _qwen35_gated_delta_decode_kernel[(rows, n_v_heads * 8)](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        ssm_state,
        positions,
        req_slot_ids,
        attn_raw_buf,
        qkvzba.stride(0),
        ssm_state.stride(0),
        ssm_state.stride(1),
        num_active_rows,
        BLOCK_V=16,
        N_K_HEADS=n_k_heads,
        N_V_HEADS=n_v_heads,
        num_warps=4,
    )
    sm120_mod = get_bf16_sm120_cuda_mod() if (n_v_heads % 4 == 0 and qkvzba.stride(1) == 1) else None
    if sm120_mod is not None:
        sm120_mod.rmsnorm_gated_vec_cuda(
            attn_raw_buf[:rows],
            qkvzba,
            gated_norm_w,
            attn_normed_buf[:rows],
            qkvzba.stride(0),
            conv_dim,
            n_v_heads,
            num_active_rows,
            eps,
            gate_silu,
        )
        return attn_normed_buf[:rows]
    _qwen35_rmsnorm_gated_kernel[(rows, n_v_heads)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        attn_normed_buf,
        qkvzba.stride(0),
        eps,
        num_active_rows,
        CONV_DIM=conv_dim,
        V_DIM=v_dim,
        USE_SILU=gate_silu,
        TRACK_AMAX=False,
        num_warps=2,
    )
    return attn_normed_buf[:rows]


@triton.jit
def _qwen35_causal_conv1d_prefill_tiled_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    t_blk = tl.program_id(1).to(tl.int64)
    c_blk = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_len = q_end - q_start
    t_base = t_blk * BLOCK_T
    if t_base >= seq_len:
        return

    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    if t_blk == 0:
        start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
        if start_pos == 0:
            s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
            s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
            s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        else:
            slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
            state_base = conv_state_ptr + slot * stride_state_slot + c * 3
            s0 = tl.load(state_base + 0, mask=c_mask, other=0.0).to(tl.float32)
            s1 = tl.load(state_base + 1, mask=c_mask, other=0.0).to(tl.float32)
            s2 = tl.load(state_base + 2, mask=c_mask, other=0.0).to(tl.float32)
    else:
        r_prev = q_start + t_base
        s0 = tl.load(qkvzba_ptr + (r_prev - 3) * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)
        s1 = tl.load(qkvzba_ptr + (r_prev - 2) * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)
        s2 = tl.load(qkvzba_ptr + (r_prev - 1) * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)

    t_end = tl.minimum(t_base + BLOCK_T, seq_len)
    for t in range(t_base, t_end):
        row = q_start + t
        x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
        y = acc * tl.sigmoid(acc)
        tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=c_mask)
        s0 = s1
        s1 = s2
        s2 = x
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                save_base = save_conv_state_ptr + save_slot * stride_state_slot + c * 3
                tl.store(save_base + 0, s0.to(tl.bfloat16), mask=c_mask)
                tl.store(save_base + 1, s1.to(tl.bfloat16), mask=c_mask)
                tl.store(save_base + 2, s2.to(tl.bfloat16), mask=c_mask)


@triton.jit
def _qwen35_causal_conv1d_save_ckpts_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    t_blk = tl.program_id(1).to(tl.int64)
    c_blk = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_len = q_end - q_start
    end_t = (t_blk + 1) * BLOCK_T - 1
    if end_t >= seq_len:
        return

    row = q_start + end_t
    save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
    if save_slot < 0:
        return

    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM
    n0 = tl.load(qkvzba_ptr + (row - 2) * stride_in_row + c, mask=mask, other=0.0)
    n1 = tl.load(qkvzba_ptr + (row - 1) * stride_in_row + c, mask=mask, other=0.0)
    n2 = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=mask, other=0.0)
    dst = save_conv_state_ptr + save_slot * stride_state_slot + c * 3
    tl.store(dst + 0, n0, mask=mask)
    tl.store(dst + 1, n1, mask=mask)
    tl.store(dst + 2, n2, mask=mask)


@triton.jit
def _qwen35_causal_conv1d_state_update_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_len = q_end - q_start
    if seq_len <= 0:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    state_base = conv_state_ptr + slot * stride_state_slot + c * 3
    if seq_len >= 3:
        n0 = tl.load(qkvzba_ptr + (q_end - 3) * stride_in_row + c, mask=mask, other=0.0)
        n1 = tl.load(qkvzba_ptr + (q_end - 2) * stride_in_row + c, mask=mask, other=0.0)
        n2 = tl.load(qkvzba_ptr + (q_end - 1) * stride_in_row + c, mask=mask, other=0.0)
    else:
        start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
        if start_pos == 0:
            s1 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
            s2 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
        else:
            s1 = tl.load(state_base + 1, mask=mask, other=0.0)
            s2 = tl.load(state_base + 2, mask=mask, other=0.0)
        if seq_len == 2:
            n0 = s2
            n1 = tl.load(qkvzba_ptr + (q_end - 2) * stride_in_row + c, mask=mask, other=0.0)
            n2 = tl.load(qkvzba_ptr + (q_end - 1) * stride_in_row + c, mask=mask, other=0.0)
        else:
            n0 = s1
            n1 = s2
            n2 = tl.load(qkvzba_ptr + (q_end - 1) * stride_in_row + c, mask=mask, other=0.0)
    tl.store(state_base + 0, n0, mask=mask)
    tl.store(state_base + 1, n1, mask=mask)
    tl.store(state_base + 2, n2, mask=mask)


@triton.jit
def _qwen35_gdn_pack_fi_inputs_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    fi_row_map_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    g_out_ptr,
    beta_out_ptr,
    stride_qkvzba_row,
    Q_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    CONV_DIM: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    N_V_HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_ROW_MAP: tl.constexpr = False,
):
    """Single-launch fused Q/K/V split + (g, beta) preparation for FlashInfer GDN."""
    fi_r = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    orig_r = tl.load(fi_row_map_ptr + fi_r).to(tl.int64) if USE_ROW_MAP else fi_r

    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    val = tl.load(qkv_conv_ptr + orig_r * CONV_DIM + c)
    if c_blk < (Q_DIM // BLOCK_C):
        tl.store(q_out_ptr + fi_r * Q_DIM + c, val)
    elif c_blk < ((2 * Q_DIM) // BLOCK_C):
        tl.store(k_out_ptr + fi_r * Q_DIM + (c - Q_DIM), val)
    else:
        tl.store(v_out_ptr + fi_r * V_DIM + (c - 2 * Q_DIM), val)

    if c_blk == 0:
        h = tl.arange(0, BLOCK_H)
        mask = h < N_V_HEADS
        b_raw = tl.load(qkvzba_ptr + orig_r * stride_qkvzba_row + B_OFF + h, mask=mask, other=0.0).to(tl.float32)
        a_raw = tl.load(qkvzba_ptr + orig_r * stride_qkvzba_row + A_OFF + h, mask=mask, other=0.0).to(tl.float32)
        a_log = tl.load(a_log_ptr + h, mask=mask, other=0.0).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + h, mask=mask, other=0.0).to(tl.float32)
        beta = tl.sigmoid(b_raw)
        sp_in = a_raw + dt_bias
        sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        g = -tl.exp(a_log) * sp
        tl.store(g_out_ptr + fi_r * N_V_HEADS + h, g, mask=mask)
        tl.store(beta_out_ptr + fi_r * N_V_HEADS + h, beta, mask=mask)


@triton.jit
def _qwen35_gdn_scatter_fi_output_kernel(
    fi_out_ptr,
    fi_row_map_ptr,
    attn_raw_ptr,
    V_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    fi_r = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    orig_r = tl.load(fi_row_map_ptr + fi_r).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    val = tl.load(fi_out_ptr + fi_r * V_DIM + c)
    tl.store(attn_raw_ptr + orig_r * V_DIM + c, val)


@triton.jit
def _qwen35_gdn_gather_init_states_kernel(
    ssm_state_ptr,
    orig_starts_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    init_s_ptr,
    stride_ssm_slot: tl.int64,
    stride_ssm_head: tl.int64,
    stride_init_seq: tl.int64,
    stride_init_head: tl.int64,
    BLOCK_ELEMS: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    blk = tl.program_id(2).to(tl.int64)
    q_start = tl.load(orig_starts_ptr + seq_idx).to(tl.int64)
    offs = blk * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
    dst = init_s_ptr + seq_idx * stride_init_seq + v_head * stride_init_head + offs
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    if start_pos == 0:
        tl.store(dst, tl.zeros([BLOCK_ELEMS], dtype=init_s_ptr.dtype.element_ty))
    else:
        slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
        src = ssm_state_ptr + slot * stride_ssm_slot + v_head * stride_ssm_head + offs
        tl.store(dst, tl.load(src))


@triton.jit
def _qwen35_gdn_scatter_final_states_kernel(
    final_s_ptr,
    ssm_state_ptr,
    orig_starts_ptr,
    req_slot_ids_ptr,
    stride_fin_seq: tl.int64,
    stride_fin_head: tl.int64,
    stride_ssm_slot: tl.int64,
    stride_ssm_head: tl.int64,
    BLOCK_ELEMS: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    blk = tl.program_id(2).to(tl.int64)
    q_start = tl.load(orig_starts_ptr + seq_idx).to(tl.int64)
    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    offs = blk * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
    src = final_s_ptr + seq_idx * stride_fin_seq + v_head * stride_fin_head + offs
    dst = ssm_state_ptr + slot * stride_ssm_slot + v_head * stride_ssm_head + offs
    tl.store(dst, tl.load(src))


@triton.jit
def _qwen35_gdn_scatter_ckpt_states_kernel(
    state_ckpts_ptr,
    ckpt_cu_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    orig_starts_ptr,
    stride_ckpt_idx: tl.int64,
    stride_ckpt_head: tl.int64,
    stride_save_slot: tl.int64,
    stride_save_head: tl.int64,
    CKPT_EVERY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    local_k = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    c_start = tl.load(ckpt_cu_ptr + seq_idx).to(tl.int64)
    c_end = tl.load(ckpt_cu_ptr + seq_idx + 1).to(tl.int64)
    if local_k >= (c_end - c_start):
        return
    q_start = tl.load(orig_starts_ptr + seq_idx).to(tl.int64)
    row = q_start + (local_k + 1) * CKPT_EVERY - 1
    save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
    if save_slot < 0:
        return
    ckpt_idx = c_start + local_k
    src_base = state_ckpts_ptr + ckpt_idx * stride_ckpt_idx + v_head * stride_ckpt_head
    dst_base = save_ssm_state_ptr + save_slot * stride_save_slot + v_head * stride_save_head
    offs = tl.arange(0, BLOCK).to(tl.int64)
    for sub in tl.static_range(0, 16384 // BLOCK):
        idx = sub * BLOCK + offs
        tl.store(dst_base + idx, tl.load(src_base + idx))


@triton.jit
def _qwen35_gdn_conv1d_pack_fi_fused_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    a_log_ptr,
    dt_bias_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    g_out_ptr,
    b_out_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    Q_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    CONV_DIM: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    N_V_HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
    FUSE_QK_L2NORM: tl.constexpr = False,
):
    """Fused GDN prefill conv1d + conv_state update + FlashInfer Q/K/V/g/beta pack + optional QK L2 norm."""
    seq_idx = tl.program_id(0).to(tl.int64)
    t_blk = tl.program_id(1).to(tl.int64)
    c_blk = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_len = q_end - q_start
    t_base = t_blk * BLOCK_T
    if t_base >= seq_len:
        return

    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    c_start = c_blk * BLOCK_C

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    if t_blk == 0:
        start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
        if start_pos == 0:
            s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
            s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
            s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        else:
            slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
            state_base = conv_state_ptr + slot * stride_state_slot + c * 3
            s0 = tl.load(state_base + 0, mask=c_mask, other=0.0).to(tl.float32)
            s1 = tl.load(state_base + 1, mask=c_mask, other=0.0).to(tl.float32)
            s2 = tl.load(state_base + 2, mask=c_mask, other=0.0).to(tl.float32)
    else:
        r_prev = q_start + t_base
        s0 = tl.load(qkvzba_ptr + (r_prev - 3) * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)
        s1 = tl.load(qkvzba_ptr + (r_prev - 2) * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)
        s2 = tl.load(qkvzba_ptr + (r_prev - 1) * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)

    h = tl.arange(0, BLOCK_H)
    h_mask = h < N_V_HEADS
    neg_a = -tl.exp(tl.load(a_log_ptr + h, mask=h_mask, other=0.0).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h, mask=h_mask, other=0.0).to(tl.float32)

    t_end = tl.minimum(t_base + BLOCK_T, seq_len)
    for t in range(t_base, t_end):
        row = q_start + t
        x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
        y = (acc * tl.sigmoid(acc)).to(tl.bfloat16)
        if FUSE_QK_L2NORM and (c_start < 2 * Q_DIM):
            y_f = y.to(tl.float32)
            inv_n = tl.rsqrt(tl.sum(y_f * y_f, axis=0) + 1.0e-6)
            y = (y_f * inv_n).to(tl.bfloat16)
        if c_start < Q_DIM:
            tl.store(q_out_ptr + row * Q_DIM + c, y, mask=c_mask)
        elif c_start < 2 * Q_DIM:
            tl.store(k_out_ptr + row * Q_DIM + (c - Q_DIM), y, mask=c_mask)
        else:
            tl.store(v_out_ptr + row * V_DIM + (c - 2 * Q_DIM), y, mask=c_mask)
        s0 = s1
        s1 = s2
        s2 = x
        if c_blk == 0:
            b_raw = tl.load(
                qkvzba_ptr + row * stride_in_row + B_OFF + h, mask=h_mask, other=0.0
            ).to(tl.float32)
            a_raw = tl.load(
                qkvzba_ptr + row * stride_in_row + A_OFF + h, mask=h_mask, other=0.0
            ).to(tl.float32)
            beta = tl.sigmoid(b_raw)
            sp_in = a_raw + dt_b
            sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
            tl.store(g_out_ptr + row * N_V_HEADS + h, neg_a * sp, mask=h_mask)
            tl.store(b_out_ptr + row * N_V_HEADS + h, beta, mask=h_mask)
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                save_base = save_conv_state_ptr + save_slot * stride_state_slot + c * 3
                tl.store(save_base + 0, s0.to(tl.bfloat16), mask=c_mask)
                tl.store(save_base + 1, s1.to(tl.bfloat16), mask=c_mask)
                tl.store(save_base + 2, s2.to(tl.bfloat16), mask=c_mask)

    if t_end == seq_len:
        slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
        state_base = conv_state_ptr + slot * stride_state_slot + c * 3
        tl.store(state_base + 0, s0.to(tl.bfloat16), mask=c_mask)
        tl.store(state_base + 1, s1.to(tl.bfloat16), mask=c_mask)
        tl.store(state_base + 2, s2.to(tl.bfloat16), mask=c_mask)


def qwen35_gdn_prefill_varlen(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    gated_norm_w: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    num_seqs: int,
    qkv_conv_buf: torch.Tensor,
    attn_raw_buf: torch.Tensor,
    attn_normed_buf: torch.Tensor,
    eps: float = 1e-6,
    max_seq_len: int = 0,
    n_k_heads: int = 16,
    n_v_heads: int = 32,
    save_conv_state: torch.Tensor | None = None,
    save_ssm_state: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    save_chunk_aligned: bool = False,
    gdn_fi_ws: dict[str, torch.Tensor] | None = None,
    gdn_hybrid_plan: dict[str, Any] | None = None,
    amax_out: torch.Tensor | None = None,
    gate_silu: bool = True,
) -> torch.Tensor:
    """Varlen GatedDeltaNet prefill with hybrid misaligned-prefix + FlashInfer SM120 CuTe path."""
    rows = qkvzba.shape[0]
    v_dim = n_v_heads * 128
    q_dim = n_k_heads * 128
    conv_dim = q_dim * 2 + v_dim
    has_save = (
        save_slot_ids is not None
        and save_conv_state is not None
        and save_ssm_state is not None
    )
    eff_max_len = max_seq_len if max_seq_len > 0 else rows
    fi_fn = _flashinfer_gdn_prefill_fn()

    has_hybrid = gdn_hybrid_plan is not None and int(gdn_hybrid_plan["fi_num_seqs"]) > 0
    use_flashinfer = fi_fn is not None and (
        has_hybrid
        or (eff_max_len >= 64 and (not has_save or save_chunk_aligned))
    )

    if use_flashinfer:
        device = qkvzba.device
        block_t = 64
        max_t_blks = triton.cdiv(eff_max_len, block_t)
        conv_bc = 256 if (q_dim % 256 == 0 and v_dim % 256 == 0) else 128

        # Check if we can use the single-launch fused conv1d + state_update + FI pack kernel
        # (eliminates qkv_conv_buf HBM round-trip and collapses 3 kernels into 1)
        if has_hybrid:
            assert gdn_hybrid_plan is not None
            n_pre = int(gdn_hybrid_plan["pre_num_seqs"])
            fi_num_seqs = int(gdn_hybrid_plan["fi_num_seqs"])
            fi_rows = int(gdn_hybrid_plan["fi_total_rows"])
            fi_max_len = int(gdn_hybrid_plan["fi_max_len"])
            fi_cu_i64 = gdn_hybrid_plan["fi_cu_i64"]
            fi_orig_starts = gdn_hybrid_plan["fi_orig_starts"]
            fi_row_map = gdn_hybrid_plan["fi_row_map"]
            use_row_map = bool(gdn_hybrid_plan["use_row_map"])
            fi_has_save = has_save and bool(gdn_hybrid_plan["fi_has_save"])
            fi_cu_cpu = gdn_hybrid_plan.get("fi_cu_cpu")
            fi_state_indices = gdn_hybrid_plan.get("fi_state_indices")
            fi_ckpt_every_plan = int(gdn_hybrid_plan.get("fi_ckpt_every", 64))
            fi_ckpt_cu_plan = gdn_hybrid_plan.get("fi_ckpt_cu")
        else:
            n_pre = 0
            fi_num_seqs = num_seqs
            fi_rows = rows
            fi_max_len = eff_max_len
            fi_cu_i64 = query_start_loc[: num_seqs + 1].to(torch.int64)
            fi_orig_starts = query_start_loc
            fi_row_map = req_slot_ids
            use_row_map = False
            fi_has_save = has_save
            fi_cu_cpu = None
            fi_state_indices = None
            fi_ckpt_every_plan = 64
            fi_ckpt_cu_plan = None

        if gdn_fi_ws is not None and gdn_fi_ws["q"].shape[0] >= fi_rows:
            q_in = gdn_fi_ws["q"][:fi_rows]
            k_in = gdn_fi_ws["k"][:fi_rows]
            v_in = gdn_fi_ws["v"][:fi_rows]
            g_in = gdn_fi_ws["g"][:fi_rows]
            b_in = gdn_fi_ws["beta"][:fi_rows]
            init_s = gdn_fi_ws["init_s"][:fi_num_seqs]
            final_s = gdn_fi_ws["final_s"][:fi_num_seqs]
            fi_out_ws = gdn_fi_ws["out"][:fi_rows] if use_row_map else None
        else:
            q_in = torch.empty((fi_rows, n_k_heads, 128), dtype=torch.bfloat16, device=device)
            k_in = torch.empty((fi_rows, n_k_heads, 128), dtype=torch.bfloat16, device=device)
            v_in = torch.empty((fi_rows, n_v_heads, 128), dtype=torch.bfloat16, device=device)
            g_in = torch.empty((fi_rows, n_v_heads), dtype=torch.float32, device=device)
            b_in = torch.empty((fi_rows, n_v_heads), dtype=torch.float32, device=device)
            init_s = torch.empty((fi_num_seqs, n_v_heads, 128, 128), dtype=ssm_state.dtype, device=device)
            final_s = torch.empty((fi_num_seqs, n_v_heads, 128, 128), dtype=ssm_state.dtype, device=device)
            fi_out_ws = (
                torch.empty((fi_rows, n_v_heads, 128), dtype=torch.bfloat16, device=device)
                if use_row_map
                else None
            )

        fused_qkl2 = False
        if (not use_row_map) and (n_pre == 0) and (fi_rows == rows):
            fused_qkl2 = (q_dim % 128 == 0) and (v_dim % 128 == 0)
            f_bc = 128 if fused_qkl2 else conv_bc
            _qwen35_gdn_conv1d_pack_fi_fused_kernel[
                (num_seqs, max_t_blks, conv_dim // f_bc)
            ](
                qkvzba,
                conv_state,
                conv_w,
                a_log,
                dt_bias,
                query_start_loc,
                positions,
                req_slot_ids,
                q_in,
                k_in,
                v_in,
                g_in,
                b_in,
                save_conv_state if has_save else conv_state,
                save_slot_ids if has_save else req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                Q_DIM=q_dim,
                V_DIM=v_dim,
                CONV_DIM=conv_dim,
                B_OFF=conv_dim + v_dim,
                A_OFF=conv_dim + v_dim + n_v_heads,
                N_V_HEADS=n_v_heads,
                BLOCK_H=triton.next_power_of_2(n_v_heads),
                BLOCK_T=block_t,
                BLOCK_C=f_bc,
                HAS_SAVE_STATES=has_save,
                FUSE_QK_L2NORM=fused_qkl2,
                num_warps=(2 if fused_qkl2 else 4),
            )
        else:
            _qwen35_causal_conv1d_prefill_tiled_kernel[
                (num_seqs, max_t_blks, conv_dim // conv_bc)
            ](
                qkvzba,
                conv_state,
                conv_w,
                query_start_loc,
                positions,
                req_slot_ids,
                qkv_conv_buf,
                save_conv_state if has_save else conv_state,
                save_slot_ids if has_save else req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_T=block_t,
                BLOCK_C=conv_bc,
                HAS_SAVE_STATES=has_save,
                num_warps=4,
            )
            _qwen35_causal_conv1d_state_update_kernel[(num_seqs, conv_dim // 128)](
                qkvzba,
                conv_state,
                query_start_loc,
                positions,
                req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_C=128,
                num_warps=4,
            )

            # Phase 1: run tiny misaligned prefixes (<=63 tokens) & mixed decode rows on Triton
            if n_pre > 0:
                assert gdn_hybrid_plan is not None
                _qwen35_gated_delta_prefill_ranges_kernel[(n_pre, n_v_heads * 4)](
                    qkv_conv_buf,
                    qkvzba,
                    a_log,
                    dt_bias,
                    ssm_state,
                    gdn_hybrid_plan["pre_starts"],
                    gdn_hybrid_plan["pre_ends"],
                    positions,
                    req_slot_ids,
                    attn_raw_buf,
                    save_ssm_state if has_save else ssm_state,
                    save_slot_ids if has_save else req_slot_ids,
                    qkvzba.stride(0),
                    ssm_state.stride(0),
                    ssm_state.stride(1),
                    BLOCK_V=32,
                    N_K_HEADS=n_k_heads,
                    N_V_HEADS=n_v_heads,
                    HAS_SAVE_STATES=has_save,
                    num_warps=4,
                )

            pack_bc = 256 if (q_dim % 256 == 0 and v_dim % 256 == 0) else 128
            _qwen35_gdn_pack_fi_inputs_kernel[(fi_rows, conv_dim // pack_bc)](
                qkv_conv_buf,
                qkvzba,
                a_log,
                dt_bias,
                fi_row_map,
                q_in,
                k_in,
                v_in,
                g_in,
                b_in,
                qkvzba.stride(0),
                Q_DIM=q_dim,
                V_DIM=v_dim,
                CONV_DIM=conv_dim,
                B_OFF=conv_dim + v_dim,
                A_OFF=conv_dim + v_dim + n_v_heads,
                N_V_HEADS=n_v_heads,
                BLOCK_H=triton.next_power_of_2(n_v_heads),
                BLOCK_C=pack_bc,
                USE_ROW_MAP=use_row_map,
                num_warps=4,
            )
        use_inplace_pool = fi_state_indices is not None
        if not use_inplace_pool:
            _qwen35_gdn_gather_init_states_kernel[(fi_num_seqs, n_v_heads, 4)](
                ssm_state,
                fi_orig_starts,
                positions,
                req_slot_ids,
                init_s,
                ssm_state.stride(0),
                ssm_state.stride(1),
                init_s.stride(0),
                init_s.stride(1),
                BLOCK_ELEMS=4096,
                num_warps=8,
            )

        state_ckpts: torch.Tensor | None = None
        ckpt_cu: torch.Tensor | None = None
        ckpt_every = 0
        if fi_has_save:
            stride_ck = fi_ckpt_every_plan if fi_ckpt_every_plan in (64, 256) else 64
            max_ckpts = fi_rows // stride_ck
            if max_ckpts > 0:
                if fi_ckpt_cu_plan is not None:
                    ckpt_cu = fi_ckpt_cu_plan
                else:
                    seq_lens_t = (fi_cu_i64[1 : fi_num_seqs + 1] - fi_cu_i64[:fi_num_seqs]).to(torch.int32)
                    ckpt_counts = torch.div(seq_lens_t, stride_ck, rounding_mode="floor")
                    ckpt_cu = torch.zeros(fi_num_seqs + 1, dtype=torch.int32, device=device)
                    torch.cumsum(ckpt_counts, dim=0, out=ckpt_cu[1:])
                if gdn_fi_ws is not None and gdn_fi_ws["ckpts"].shape[0] >= max_ckpts:
                    state_ckpts = gdn_fi_ws["ckpts"][:max_ckpts]
                else:
                    state_ckpts = torch.empty(
                        (max_ckpts, n_v_heads, 128, 128), dtype=ssm_state.dtype, device=device
                    )
                ckpt_every = stride_ck

        raw_view = (
            fi_out_ws
            if use_row_map
            else attn_raw_buf[:fi_rows].view(fi_rows, n_v_heads, 128)
        )
        assert raw_view is not None
        fi_kwargs: dict[str, Any] = {
            "g": g_in,
            "beta": b_in,
            "scale": 0.08838834764831845,
            "initial_state": ssm_state if use_inplace_pool else init_s,
            "output_final_state": True,
            "cu_seqlens": fi_cu_i64,
            "use_qk_l2norm_in_kernel": not fused_qkl2,
            "gate_domain": "log",
            "output": raw_view,
            "output_state": ssm_state if use_inplace_pool else final_s,
            "state_checkpoints": state_ckpts,
            "checkpoint_cu_starts": ckpt_cu if ckpt_every > 0 else None,
            "checkpoint_every_n_tokens": ckpt_every,
            "max_seqlen": fi_max_len,
        }
        if fi_cu_cpu is not None:
            fi_kwargs["cu_seqlens_cpu"] = fi_cu_cpu
        if use_inplace_pool:
            fi_kwargs["state_indices"] = fi_state_indices
        if fi_num_seqs <= 4 and fi_max_len >= 1024 and ckpt_every in (0, 256):
            fi_kwargs["_cp_chunk_len"] = 512
        fi_fn(q_in, k_in, v_in, **fi_kwargs)
        if use_row_map:
            scat_bc = 256 if (v_dim % 256 == 0) else 128
            _qwen35_gdn_scatter_fi_output_kernel[(fi_rows, v_dim // scat_bc)](
                raw_view,
                fi_row_map,
                attn_raw_buf,
                V_DIM=v_dim,
                BLOCK_C=scat_bc,
                num_warps=4,
            )
        if not use_inplace_pool:
            _qwen35_gdn_scatter_final_states_kernel[(fi_num_seqs, n_v_heads, 4)](
                final_s,
                ssm_state,
                fi_orig_starts,
                req_slot_ids,
                final_s.stride(0),
                final_s.stride(1),
                ssm_state.stride(0),
                ssm_state.stride(1),
                BLOCK_ELEMS=4096,
                num_warps=8,
            )
        if ckpt_every > 0:
            assert (
                state_ckpts is not None
                and ckpt_cu is not None
                and save_ssm_state is not None
                and save_slot_ids is not None
            )
            max_ckpts_per_seq = fi_max_len // ckpt_every
            if max_ckpts_per_seq > 0:
                _qwen35_gdn_scatter_ckpt_states_kernel[
                    (fi_num_seqs, max_ckpts_per_seq, n_v_heads)
                ](
                    state_ckpts,
                    ckpt_cu,
                    save_ssm_state,
                    save_slot_ids,
                    fi_orig_starts,
                    state_ckpts.stride(0),
                    state_ckpts.stride(1),
                    save_ssm_state.stride(0),
                    save_ssm_state.stride(1),
                    CKPT_EVERY=ckpt_every,
                    BLOCK=2048,
                    num_warps=8,
                )
    else:
        _qwen35_causal_conv1d_prefill_varlen_kernel[(num_seqs, conv_dim // 128)](
            qkvzba,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            qkv_conv_buf,
            save_conv_state if has_save else conv_state,
            save_slot_ids if has_save else req_slot_ids,
            qkvzba.stride(0),
            conv_state.stride(0),
            CONV_DIM=conv_dim,
            BLOCK_C=128,
            HAS_SAVE_STATES=has_save,
            num_warps=4,
        )
        _qwen35_gated_delta_prefill_varlen_kernel[(num_seqs, n_v_heads * 4)](
            qkv_conv_buf,
            qkvzba,
            a_log,
            dt_bias,
            ssm_state,
            query_start_loc,
            positions,
            req_slot_ids,
            attn_raw_buf,
            save_ssm_state if has_save else ssm_state,
            save_slot_ids if has_save else req_slot_ids,
            qkvzba.stride(0),
            ssm_state.stride(0),
            ssm_state.stride(1),
            BLOCK_V=32,
            N_K_HEADS=n_k_heads,
            N_V_HEADS=n_v_heads,
            HAS_SAVE_STATES=has_save,
            num_warps=4,
        )
    track_amax = amax_out is not None
    if track_amax:
        assert amax_out is not None
        amax_out.zero_()
    elif n_v_heads % 4 == 0 and qkvzba.stride(1) == 1:
        sm120_mod = get_bf16_sm120_cuda_mod()
        if sm120_mod is not None:
            sm120_mod.rmsnorm_gated_vec_cuda(
                attn_raw_buf[:rows],
                qkvzba,
                gated_norm_w,
                attn_normed_buf[:rows],
                qkvzba.stride(0),
                conv_dim,
                n_v_heads,
                rows,
                eps,
                gate_silu,
            )
            return attn_normed_buf[:rows]
    _qwen35_rmsnorm_gated_kernel[(rows, n_v_heads)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        amax_out if track_amax else attn_normed_buf,
        qkvzba.stride(0),
        eps,
        rows,
        CONV_DIM=conv_dim,
        V_DIM=v_dim,
        USE_SILU=gate_silu,
        TRACK_AMAX=track_amax,
        num_warps=2,
    )
    return attn_normed_buf[:rows]


# ---------------------------------------------------------------------------
# 7. Batch GDN Recurrent Checkpoint Restore (APC)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_gdn_ssm_rollback_kernel(
    ssm_states_ptr,
    ssm_scratch_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    stride_dst_layer: tl.int64,
    stride_dst_slot: tl.int64,
    stride_src_layer: tl.int64,
    stride_src_slot: tl.int64,
    elems_per_slot: tl.int64,
    TILE_ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rb_idx = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)

    dst_slot = tl.load(dst_slots_ptr + rb_idx).to(tl.int64)
    src_slot = tl.load(src_slots_ptr + rb_idx).to(tl.int64)
    dst_base = ssm_states_ptr + layer * stride_dst_layer + dst_slot * stride_dst_slot
    src_base = ssm_scratch_ptr + layer * stride_src_layer + src_slot * stride_src_slot

    offs = tl.arange(0, BLOCK).to(tl.int64)
    tile_start = tile * TILE_ELEMS
    for sub in tl.static_range(0, TILE_ELEMS // BLOCK):
        idx = tile_start + sub * BLOCK + offs
        mask = idx < elems_per_slot
        vals = tl.load(src_base + idx, mask=mask)
        tl.store(dst_base + idx, vals, mask=mask)


@triton.jit
def _qwen35_gdn_conv_rollback_kernel(
    conv_states_ptr,
    conv_scratch_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    stride_dst_layer: tl.int64,
    stride_dst_slot: tl.int64,
    stride_src_layer: tl.int64,
    stride_src_slot: tl.int64,
    elems_per_slot: tl.int64,
    BLOCK: tl.constexpr,
):
    rb_idx = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)

    dst_slot = tl.load(dst_slots_ptr + rb_idx).to(tl.int64)
    src_slot = tl.load(src_slots_ptr + rb_idx).to(tl.int64)
    dst_base = conv_states_ptr + layer * stride_dst_layer + dst_slot * stride_dst_slot
    src_base = conv_scratch_ptr + layer * stride_src_layer + src_slot * stride_src_slot

    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < elems_per_slot
    vals = tl.load(src_base + idx, mask=mask)
    tl.store(dst_base + idx, vals, mask=mask)


def qwen35_batch_rollback_states(
    *,
    conv_states: torch.Tensor,
    conv_scratch: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_scratch: torch.Tensor,
    dst_slots: torch.Tensor,
    src_slots: torch.Tensor,
    num_rb: int,
) -> None:
    """Batch-restore GDN conv1d and SSM recurrent checkpoints across all linear layers."""
    if num_rb <= 0:
        return
    num_lin = ssm_states.shape[0]
    ssm_elems = ssm_states.stride(1)
    if ssm_elems % 32768 == 0:
        ssm_tile, ssm_block, ssm_warps = 32768, 4096, 8
    else:
        ssm_tile, ssm_block, ssm_warps = 4096, 1024, 4
    _qwen35_gdn_ssm_rollback_kernel[(num_rb, num_lin, triton.cdiv(ssm_elems, ssm_tile))](
        ssm_states,
        ssm_scratch,
        dst_slots,
        src_slots,
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_scratch.stride(0),
        ssm_scratch.stride(1),
        ssm_elems,
        TILE_ELEMS=ssm_tile,
        BLOCK=ssm_block,
        num_warps=ssm_warps,
    )
    conv_elems = conv_states.stride(1)
    _qwen35_gdn_conv_rollback_kernel[(num_rb, num_lin, triton.cdiv(conv_elems, 1024))](
        conv_states,
        conv_scratch,
        dst_slots,
        src_slots,
        conv_states.stride(0),
        conv_states.stride(1),
        conv_scratch.stride(0),
        conv_scratch.stride(1),
        conv_elems,
        BLOCK=1024,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 8. SM120 Per-Tensor Dynamic FP8 Linear (W8A16 TC Decode + Fast-Accum W8A8 Prefill)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_fp8_w8a16_tc_gemm_kernel(
    x_ptr,
    w_ptr,
    w_scale_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SCALAR_SCALE: tl.constexpr = False,
    OUT_FP32: tl.constexpr = False,
):
    """W8A16 Tensor-Core GEMM for M <= 64: streams FP8 weights once per N-tile."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w_tile = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    if SCALAR_SCALE:
        ws = tl.load(w_scale_ptr).to(tl.float32)
        y = acc * ws
    else:
        ws = tl.load(w_scale_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
        y = acc * ws[None, :]
    if OUT_FP32:
        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
            y,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
            y.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


@triton.jit
def _qwen35_fp8_w8a16_gemv_kernel(
    x_ptr,
    w_ptr,
    w_scale_ptr,
    out_ptr,
    N,
    K: tl.constexpr,
    stride_wn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SCALAR_SCALE: tl.constexpr = False,
    OUT_FP32: tl.constexpr = False,
):
    """High-bandwidth FP8 W8A16 GEMV for M == 1 (1,687 GB/s on RTX 5090 lm_head)."""
    pid_n = tl.program_id(0).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        x_v = tl.load(x_ptr + k_offs).to(tl.float32)
        w_t = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w_t * x_v[None, :], axis=1)
    if SCALAR_SCALE:
        ws = tl.load(w_scale_ptr).to(tl.float32)
        y = acc * ws
    else:
        ws = tl.load(w_scale_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
        y = acc * ws
    if OUT_FP32:
        tl.store(out_ptr + n_offs, y, mask=n_mask)
    else:
        tl.store(out_ptr + n_offs, y.to(tl.bfloat16), mask=n_mask)


@triton.jit
def _qwen35_fp8_w8a16_splitk_s1_kernel(
    x_ptr,
    w_ptr,
    w_scale_ptr,
    partial_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Split-K W8A16 TC GEMM stage 1: saturates all 170 SMs on small-N projections (N<=16384)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)
    K_PER: tl.constexpr = K // SPLIT_K
    k_start = pid_k * K_PER
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K_PER, BLOCK_K):
        k_offs = k_start + k0 + tl.arange(0, BLOCK_K)
        x_t = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w_t = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc += tl.dot(x_t, tl.trans(w_t))

    ws = tl.load(w_scale_ptr).to(tl.float32)
    tl.store(
        partial_ptr + (pid_k * M + m_offs[:, None]) * N + n_offs[None, :],
        acc * ws,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _qwen35_fp8_w8a16_splitk_reduce_kernel(
    partial_ptr,
    out_ptr,
    M,
    N,
    stride_om,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for s in tl.static_range(0, SPLIT_K):
        acc += tl.load(partial_ptr + (s * M + m) * N + n_offs, mask=n_mask, other=0.0)
    tl.store(out_ptr + m * stride_om + n_offs, acc.to(tl.bfloat16), mask=n_mask)


@triton.jit
def _qwen35_fp8_gate_up_swiglu_decode_kernel(
    x_ptr,
    w_ptr,
    w_scale_ptr,
    out_ptr,
    M,
    INTER,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused W8A16 gate_up + SwiGLU for decode (M <= 16): shares x loads & skips [M, 2*INTER] HBM."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < INTER

    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        x_t = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        wg_t = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        wu_t = tl.load(
            w_ptr + (INTER + n_offs[:, None]) * stride_wn + k_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc_g += tl.dot(x_t, tl.trans(wg_t))
        acc_u += tl.dot(x_t, tl.trans(wu_t))

    ws = tl.load(w_scale_ptr).to(tl.float32)
    g = acc_g * ws
    u = acc_u * ws
    y = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16)
    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        y,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _qwen35_amax_tensor_kernel(
    x_ptr,
    amax_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cur_max = tl.max(tl.abs(vals), axis=0)
    tl.atomic_max(amax_ptr, cur_max)


@triton.jit
def _qwen35_quantize_tensor_fp8_kernel(
    x_ptr,
    amax_ptr,
    x_fp8_ptr,
    x_scale_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    amax = tl.load(amax_ptr)
    scale = tl.maximum(amax * (1.0 / 448.0), 1.0e-12)
    if pid == 0:
        tl.store(x_scale_ptr, scale)
    inv_scale = 1.0 / scale
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(x_fp8_ptr + offs, q, mask=mask)


def quantize_weight_per_channel_fp8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 weight to per-channel FP8 E4M3FN `(w_fp8, w_scale_1d, w_scale_1n)`."""
    w_f32 = w_bf16.float()
    w_scale_1d = (w_f32.abs().amax(dim=1) / 448.0).clamp(min=1e-12).contiguous()
    w_fp8 = (w_f32 / w_scale_1d[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, w_scale_1d, w_scale_1d.view(1, -1).contiguous()


def quantize_weight_per_channel_fp8_chunked(
    w_cpu: torch.Tensor,
    device: torch.device,
    *,
    chunk_rows: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient chunked per-channel FP8 quantization directly onto `device` (for large lm_head)."""
    n_rows, k_dim = w_cpu.shape
    w_fp8 = torch.empty((n_rows, k_dim), dtype=torch.float8_e4m3fn, device=device)
    w_scale = torch.empty((n_rows,), dtype=torch.float32, device=device)
    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        chunk = w_cpu[start:end].to(device=device, dtype=torch.float32, non_blocking=False)
        sc = (chunk.abs().amax(dim=1) / 448.0).clamp(min=1e-12)
        w_scale[start:end].copy_(sc)
        w_fp8[start:end].copy_((chunk / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
    return w_fp8, w_scale


def quantize_weight_per_tensor_fp8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 weight to per-tensor FP8 E4M3FN `(w_fp8, w_scale_scalar)`."""
    w_f32 = w_bf16.float()
    w_scale = (w_f32.abs().amax() / 448.0).clamp(min=1e-12).view(1).contiguous()
    w_fp8 = (w_f32 / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, w_scale


def qwen35_fp8_lm_head(
    h_sel: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale_1d: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    """High-bandwidth batch-invariant per-channel FP8 W8A16 lm_head (`[M, K]` BF16 -> `[M, V]` FP32)."""
    rows, k_dim = h_sel.shape
    n_dim = w_fp8.shape[0]
    bm = 16
    bn = 32
    bk = 128
    _qwen35_fp8_w8a16_tc_gemm_kernel[(triton.cdiv(n_dim, bn), triton.cdiv(rows, bm))](
        h_sel,
        w_fp8,
        w_scale_1d,
        out,
        rows,
        n_dim,
        K=k_dim,
        stride_xm=h_sel.stride(0),
        stride_wn=w_fp8.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        SCALAR_SCALE=False,
        OUT_FP32=True,
        num_warps=4,
        num_stages=3,
    )
    return out


def qwen35_fp8_gate_up_swiglu_decode(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale_scalar: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    """Fused W8A16 `gate_up + SwiGLU` decode kernel for `M <= 16` into `out[:M, :inter]`."""
    rows, k_dim = x.shape
    inter = w_fp8.shape[0] // 2
    bn, bk = 64, 128
    _qwen35_fp8_gate_up_swiglu_decode_kernel[(triton.cdiv(inter, bn), triton.cdiv(rows, 16))](
        x,
        w_fp8,
        w_scale_scalar,
        out,
        rows,
        inter,
        K=k_dim,
        stride_xm=x.stride(0),
        stride_wn=w_fp8.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=16,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=4,
        num_stages=3,
    )
    return out[:rows]


def qwen35_fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale_1d: torch.Tensor,
    w_scale_1n: torch.Tensor,
    *,
    out: torch.Tensor,
    x_fp8_buf: torch.Tensor,
    x_scale_buf: torch.Tensor,
    x_amax_buf: torch.Tensor | None = None,
    precomputed_amax: bool = False,
    w8a16_splitk_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM120 FP8 linear: Split-K/TC W8A16 for M<=64, fast-accum per-tensor W8A8 _scaled_mm for M>64."""
    rows, k_dim = x.shape
    n_dim = w_fp8.shape[0]
    is_scalar_w = w_scale_1d.numel() == 1
    if rows <= 128 and (k_dim % 128 == 0):
        # Split-K W8A16 for decode (M <= 16) on small-N projections so all 170 SMs stay saturated
        if (
            rows <= 16
            and is_scalar_w
            and w8a16_splitk_buf is not None
            and n_dim <= 16384
        ):
            sk = 0
            if n_dim <= 4096 and (k_dim % 1536 == 0):
                sk = 6
            elif n_dim <= 4096 and (k_dim % 1024 == 0):
                sk = 4
            elif n_dim <= 16384 and (k_dim % 512 == 0):
                sk = 2
            if sk > 1 and (k_dim // sk) % 256 == 0:
                _qwen35_fp8_w8a16_splitk_s1_kernel[(triton.cdiv(n_dim, 64), 1, sk)](
                    x,
                    w_fp8,
                    w_scale_1d,
                    w8a16_splitk_buf,
                    rows,
                    n_dim,
                    K=k_dim,
                    stride_xm=x.stride(0),
                    stride_wn=w_fp8.stride(0),
                    SPLIT_K=sk,
                    BLOCK_M=16,
                    BLOCK_N=64,
                    BLOCK_K=256,
                    num_warps=8,
                    num_stages=2,
                )
                _qwen35_fp8_w8a16_splitk_reduce_kernel[(triton.cdiv(n_dim, 256), rows)](
                    w8a16_splitk_buf,
                    out,
                    rows,
                    n_dim,
                    out.stride(0),
                    SPLIT_K=sk,
                    BLOCK_N=256,
                    num_warps=4,
                )
                return out

        if rows <= 16:
            bm, bn, bk, nw, num_stages = 16, 64, 128, 4, 3
        elif rows <= 32:
            bm, bn, bk, nw, num_stages = 32, 64, 128, 8, 3
        else:
            bm, bn, bk, nw, num_stages = 64, 128, 128, 8, 3
        grid = (triton.cdiv(n_dim, bn), triton.cdiv(rows, bm))
        _qwen35_fp8_w8a16_tc_gemm_kernel[grid](
            x,
            w_fp8,
            w_scale_1d,
            out,
            rows,
            n_dim,
            K=k_dim,
            stride_xm=x.stride(0),
            stride_wn=w_fp8.stride(0),
            stride_om=out.stride(0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            SCALAR_SCALE=is_scalar_w,
            OUT_FP32=False,
            num_warps=nw,
            num_stages=num_stages,
        )
        return out

    x_fp8 = x_fp8_buf.view(-1)[: rows * k_dim].view(rows, k_dim)
    x_scale = x_scale_buf.view(-1)[:1]
    n_elems = rows * k_dim
    amax_t = x_amax_buf if x_amax_buf is not None else x_scale_buf.view(-1)[1:2]
    if not precomputed_amax:
        amax_t.zero_()
        _qwen35_amax_tensor_kernel[(triton.cdiv(n_elems, 4096),)](
            x,
            amax_t,
            n_elems,
            BLOCK=4096,
            num_warps=8,
        )
    _qwen35_quantize_tensor_fp8_kernel[(triton.cdiv(n_elems, 4096),)](
        x,
        amax_t,
        x_fp8,
        x_scale,
        n_elems,
        BLOCK=4096,
        num_warps=8,
    )
    torch._scaled_mm(
        x_fp8,
        w_fp8.T,
        scale_a=x_scale,
        scale_b=w_scale_1n,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
        out=out,
    )
    return out


# ---------------------------------------------------------------------------
# 9. SM120 Coalesced Split-Plane Per-Channel INT6 W6A16 (0x4300 Magic-Bitcast)
# ---------------------------------------------------------------------------


def quantize_weight_per_channel_int6(
    w_bf16: torch.Tensor,
    *,
    sub_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[N, K]` BF16 weight into coalesced split-plane INT6 `(w_lo, w_hi, w_scale)`.

    Layout per `K_GRP = 4 * sub_k` block:
      - `w_lo [N, K // 2]` uint8: `lo0 = (a & 0xF) | ((b & 0xF) << 4)`, `lo1 = (c & 0xF) | ((d & 0xF) << 4)`
      - `w_hi [N, K // 4]` uint8: `((a>>4)&3) | (((b>>4)&3)<<2) | (((c>>4)&3)<<4) | (((d>>4)&3)<<6)`
      - `w_scale [N]` float32: per-channel scale (`amax / 31.0`), `u = clamp(round(w/scale), -32, 31) + 32`.
    """
    n_rows, k_dim = w_bf16.shape
    k_grp = 4 * sub_k
    assert k_dim % k_grp == 0
    wf = w_bf16.float()
    w_scale = (wf.abs().amax(dim=1) / 31.0).clamp(min=1e-12).contiguous()
    u = ((wf / w_scale[:, None]).round().clamp(-32, 31).to(torch.int32) + 32).to(torch.uint8)
    u4 = u.view(n_rows, k_dim // k_grp, 4, sub_k)
    a, b, c, d = u4[:, :, 0], u4[:, :, 1], u4[:, :, 2], u4[:, :, 3]
    lo0 = (a & 0xF) | ((b & 0xF) << 4)
    lo1 = (c & 0xF) | ((d & 0xF) << 4)
    w_lo = torch.stack([lo0, lo1], dim=2).reshape(n_rows, k_dim // 2).contiguous()
    w_hi = (
        ((a >> 4) & 3)
        | (((b >> 4) & 3) << 2)
        | (((c >> 4) & 3) << 4)
        | (((d >> 4) & 3) << 6)
    ).reshape(n_rows, k_dim // 4).contiguous()
    return w_lo, w_hi, w_scale


def quantize_weight_per_channel_int6_chunked(
    w_cpu: torch.Tensor,
    device: torch.device,
    *,
    sub_k: int = 128,
    chunk_rows: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-efficient chunked per-channel INT6 quantization directly onto `device` (for lm_head)."""
    n_rows, k_dim = w_cpu.shape
    k_grp = 4 * sub_k
    assert k_dim % k_grp == 0
    w_lo = torch.empty((n_rows, k_dim // 2), dtype=torch.uint8, device=device)
    w_hi = torch.empty((n_rows, k_dim // 4), dtype=torch.uint8, device=device)
    w_scale = torch.empty((n_rows,), dtype=torch.float32, device=device)
    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        chunk = w_cpu[start:end].to(device=device, dtype=torch.float32, non_blocking=False)
        sc = (chunk.abs().amax(dim=1) / 31.0).clamp(min=1e-12)
        u = ((chunk / sc[:, None]).round().clamp(-32, 31).to(torch.int32) + 32).to(torch.uint8)
        u4 = u.view(end - start, k_dim // k_grp, 4, sub_k)
        a, b, c, d = u4[:, :, 0], u4[:, :, 1], u4[:, :, 2], u4[:, :, 3]
        lo0 = (a & 0xF) | ((b & 0xF) << 4)
        lo1 = (c & 0xF) | ((d & 0xF) << 4)
        w_lo[start:end].copy_(torch.stack([lo0, lo1], dim=2).reshape(end - start, k_dim // 2))
        w_hi[start:end].copy_(
            (
                ((a >> 4) & 3)
                | (((b >> 4) & 3) << 2)
                | (((c >> 4) & 3) << 4)
                | (((d >> 4) & 3) << 6)
            ).reshape(end - start, k_dim // 4)
        )
        w_scale[start:end].copy_(sc)
    return w_lo, w_hi, w_scale


@triton.jit
def _qwen35_int6_w6a16_tc_gemm_kernel(
    x_ptr,
    wlo_ptr,
    whi_ptr,
    ws_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wlo_n,
    stride_whi_n,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_K: tl.constexpr,
    OUT_FP32: tl.constexpr = False,
):
    """Coalesced split-plane INT6 W6A16 TC GEMM using IEEE-754 BF16 `0x4300 | u` magic bitcast."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    ks = tl.arange(0, SUB_K)
    bias16 = tl.full([1, 1], 0x4300, dtype=tl.uint16)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    x_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    K_GRP: tl.constexpr = SUB_K * 4

    for grp in range(0, K // K_GRP):
        kb = grp * K_GRP
        lob = grp * (SUB_K * 2)
        hib = grp * SUB_K
        xa = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + ks)[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.bfloat16)
        xb = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xc = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 2 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xd = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 3 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        x_sum += tl.sum(
            xa.to(tl.float32) + xb.to(tl.float32) + xc.to(tl.float32) + xd.to(tl.float32), axis=1
        )

        lo0 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        lo1 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + SUB_K + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        hi = tl.load(
            whi_ptr + n_offs[:, None] * stride_whi_n + (hib + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        acc = tl.dot(
            xa, tl.trans((bias16 | (lo0 & 0xF) | ((hi & 3) << 4)).to(tl.bfloat16, bitcast=True)), acc
        )
        acc = tl.dot(
            xb,
            tl.trans((bias16 | (lo0 >> 4) | (((hi >> 2) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )
        acc = tl.dot(
            xc,
            tl.trans((bias16 | (lo1 & 0xF) | (((hi >> 4) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )
        acc = tl.dot(
            xd,
            tl.trans((bias16 | (lo1 >> 4) | (((hi >> 6) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )

    ws = tl.load(ws_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
    y = (acc - 160.0 * x_sum[:, None]) * ws[None, :]
    if OUT_FP32:
        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
            y,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
            y.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


@triton.jit
def _qwen35_int6_w6a16_splitk_s1_kernel(
    x_ptr,
    wlo_ptr,
    whi_ptr,
    ws_ptr,
    partial_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wlo_n,
    stride_whi_n,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_K: tl.constexpr,
):
    """Split-K coalesced INT6 W6A16 TC GEMM stage 1 for small-N projections (N<=4096)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)
    K_PER: tl.constexpr = K // SPLIT_K
    K_GRP: tl.constexpr = SUB_K * 4
    k_start = pid_k * K_PER
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    ks = tl.arange(0, SUB_K)
    bias16 = tl.full([1, 1], 0x4300, dtype=tl.uint16)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    x_sum = tl.zeros([BLOCK_M], dtype=tl.float32)

    for grp in range(0, K_PER // K_GRP):
        kb = k_start + grp * K_GRP
        lob = (k_start // 2) + grp * (SUB_K * 2)
        hib = (k_start // 4) + grp * SUB_K
        xa = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + ks)[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.bfloat16)
        xb = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xc = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 2 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xd = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 3 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        x_sum += tl.sum(
            xa.to(tl.float32) + xb.to(tl.float32) + xc.to(tl.float32) + xd.to(tl.float32), axis=1
        )

        lo0 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        lo1 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + SUB_K + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        hi = tl.load(
            whi_ptr + n_offs[:, None] * stride_whi_n + (hib + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        acc = tl.dot(
            xa, tl.trans((bias16 | (lo0 & 0xF) | ((hi & 3) << 4)).to(tl.bfloat16, bitcast=True)), acc
        )
        acc = tl.dot(
            xb,
            tl.trans((bias16 | (lo0 >> 4) | (((hi >> 2) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )
        acc = tl.dot(
            xc,
            tl.trans((bias16 | (lo1 & 0xF) | (((hi >> 4) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )
        acc = tl.dot(
            xd,
            tl.trans((bias16 | (lo1 >> 4) | (((hi >> 6) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )

    ws = tl.load(ws_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
    tl.store(
        partial_ptr + (pid_k * M + m_offs[:, None]) * N + n_offs[None, :],
        (acc - 160.0 * x_sum[:, None]) * ws[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _qwen35_int6_gate_up_swiglu_decode_kernel(
    x_ptr,
    wlo_ptr,
    whi_ptr,
    ws_ptr,
    out_ptr,
    M,
    INTER,
    K: tl.constexpr,
    stride_xm,
    stride_wlo_n,
    stride_whi_n,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_K: tl.constexpr,
):
    """Fused coalesced INT6 W6A16 `gate_up + SwiGLU` decode kernel (`M <= 16`)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < INTER
    ks = tl.arange(0, SUB_K)
    bias16 = tl.full([1, 1], 0x4300, dtype=tl.uint16)

    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    x_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    K_GRP: tl.constexpr = SUB_K * 4

    for grp in range(0, K // K_GRP):
        kb = grp * K_GRP
        lob = grp * (SUB_K * 2)
        hib = grp * SUB_K
        xa = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + ks)[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.bfloat16)
        xb = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xc = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 2 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xd = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 3 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        x_sum += tl.sum(
            xa.to(tl.float32) + xb.to(tl.float32) + xc.to(tl.float32) + xd.to(tl.float32), axis=1
        )

        glo0 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        glo1 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + SUB_K + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        ghi = tl.load(
            whi_ptr + n_offs[:, None] * stride_whi_n + (hib + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        acc_g = tl.dot(
            xa,
            tl.trans((bias16 | (glo0 & 0xF) | ((ghi & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc_g,
        )
        acc_g = tl.dot(
            xb,
            tl.trans(
                (bias16 | (glo0 >> 4) | (((ghi >> 2) & 3) << 4)).to(tl.bfloat16, bitcast=True)
            ),
            acc_g,
        )
        acc_g = tl.dot(
            xc,
            tl.trans(
                (bias16 | (glo1 & 0xF) | (((ghi >> 4) & 3) << 4)).to(tl.bfloat16, bitcast=True)
            ),
            acc_g,
        )
        acc_g = tl.dot(
            xd,
            tl.trans(
                (bias16 | (glo1 >> 4) | (((ghi >> 6) & 3) << 4)).to(tl.bfloat16, bitcast=True)
            ),
            acc_g,
        )

        ulo0 = tl.load(
            wlo_ptr + (INTER + n_offs[:, None]) * stride_wlo_n + (lob + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        ulo1 = tl.load(
            wlo_ptr + (INTER + n_offs[:, None]) * stride_wlo_n + (lob + SUB_K + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        uhi = tl.load(
            whi_ptr + (INTER + n_offs[:, None]) * stride_whi_n + (hib + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        acc_u = tl.dot(
            xa,
            tl.trans((bias16 | (ulo0 & 0xF) | ((uhi & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc_u,
        )
        acc_u = tl.dot(
            xb,
            tl.trans(
                (bias16 | (ulo0 >> 4) | (((uhi >> 2) & 3) << 4)).to(tl.bfloat16, bitcast=True)
            ),
            acc_u,
        )
        acc_u = tl.dot(
            xc,
            tl.trans(
                (bias16 | (ulo1 & 0xF) | (((uhi >> 4) & 3) << 4)).to(tl.bfloat16, bitcast=True)
            ),
            acc_u,
        )
        acc_u = tl.dot(
            xd,
            tl.trans(
                (bias16 | (ulo1 >> 4) | (((uhi >> 6) & 3) << 4)).to(tl.bfloat16, bitcast=True)
            ),
            acc_u,
        )

    wsg = tl.load(ws_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
    wsu = tl.load(ws_ptr + INTER + n_offs, mask=n_mask, other=1.0).to(tl.float32)
    g = (acc_g - 160.0 * x_sum[:, None]) * wsg[None, :]
    u = (acc_u - 160.0 * x_sum[:, None]) * wsu[None, :]
    y = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16)
    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        y,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def qwen35_int6_linear(
    x: torch.Tensor,
    w_lo: torch.Tensor,
    w_hi: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out: torch.Tensor,
    splitk_buf: torch.Tensor | None = None,
    sub_k: int = 64,
) -> torch.Tensor:
    """Coalesced INT6 W6A16 linear for decode (`M <= 16`) with Split-K for small-N projections."""
    rows, k_dim = x.shape
    n_dim = w_lo.shape[0]
    k_grp = sub_k * 4
    if rows <= 16 and splitk_buf is not None and n_dim <= 16384:
        sk = 0
        bn = 64
        if n_dim <= 4096:
            if k_dim % (8 * k_grp) == 0 and splitk_buf.shape[0] >= 8:
                sk = 8
            elif k_dim % (6 * k_grp) == 0 and splitk_buf.shape[0] >= 6:
                sk = 6
            elif k_dim % (4 * k_grp) == 0 and splitk_buf.shape[0] >= 4:
                sk = 4
        elif k_dim % (2 * k_grp) == 0 and splitk_buf.shape[0] >= 2:
            sk = 2
            bn = 32
        if sk > 1:
            _qwen35_int6_w6a16_splitk_s1_kernel[(triton.cdiv(n_dim, bn), 1, sk)](
                x,
                w_lo,
                w_hi,
                w_scale,
                splitk_buf,
                rows,
                n_dim,
                K=k_dim,
                stride_xm=x.stride(0),
                stride_wlo_n=w_lo.stride(0),
                stride_whi_n=w_hi.stride(0),
                SPLIT_K=sk,
                BLOCK_M=16,
                BLOCK_N=bn,
                SUB_K=sub_k,
                num_warps=4,
                num_stages=2,
            )
            _qwen35_fp8_w8a16_splitk_reduce_kernel[(triton.cdiv(n_dim, 256), rows)](
                splitk_buf,
                out,
                rows,
                n_dim,
                out.stride(0),
                SPLIT_K=sk,
                BLOCK_N=256,
                num_warps=4,
            )
            return out

    bn = 32
    _qwen35_int6_w6a16_tc_gemm_kernel[(triton.cdiv(n_dim, bn), triton.cdiv(rows, 16))](
        x,
        w_lo,
        w_hi,
        w_scale,
        out,
        rows,
        n_dim,
        K=k_dim,
        stride_xm=x.stride(0),
        stride_wlo_n=w_lo.stride(0),
        stride_whi_n=w_hi.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=16,
        BLOCK_N=bn,
        SUB_K=sub_k,
        OUT_FP32=False,
        num_warps=4,
        num_stages=2,
    )
    return out


def qwen35_int6_gate_up_swiglu_decode(
    x: torch.Tensor,
    w_lo: torch.Tensor,
    w_hi: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out: torch.Tensor,
    sub_k: int = 64,
) -> torch.Tensor:
    """Fused coalesced INT6 W6A16 `gate_up + SwiGLU` decode kernel (`M <= 16`)."""
    rows, k_dim = x.shape
    inter = w_lo.shape[0] // 2
    bn = 32
    _qwen35_int6_gate_up_swiglu_decode_kernel[(triton.cdiv(inter, bn), triton.cdiv(rows, 16))](
        x,
        w_lo,
        w_hi,
        w_scale,
        out,
        rows,
        inter,
        K=k_dim,
        stride_xm=x.stride(0),
        stride_wlo_n=w_lo.stride(0),
        stride_whi_n=w_hi.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=16,
        BLOCK_N=bn,
        SUB_K=sub_k,
        num_warps=4,
        num_stages=2,
    )
    return out[:rows]


def qwen35_int6_lm_head(
    h_sel: torch.Tensor,
    w_lo: torch.Tensor,
    w_hi: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out: torch.Tensor,
    sub_k: int = 128,
) -> torch.Tensor:
    """High-bandwidth coalesced INT6 W6A16 lm_head (`1,667 GB/s`, `[M, K]` BF16 -> `[M, V]` FP32)."""
    rows, k_dim = h_sel.shape
    n_dim = w_lo.shape[0]
    bn = 32
    _qwen35_int6_w6a16_tc_gemm_kernel[(triton.cdiv(n_dim, bn), triton.cdiv(rows, 16))](
        h_sel,
        w_lo,
        w_hi,
        w_scale,
        out,
        rows,
        n_dim,
        K=k_dim,
        stride_xm=h_sel.stride(0),
        stride_wlo_n=w_lo.stride(0),
        stride_whi_n=w_hi.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=16,
        BLOCK_N=bn,
        SUB_K=sub_k,
        OUT_FP32=True,
        num_warps=4,
        num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# 10. Fused 2-Stage INT6 lm_head + Exact Top-2 + LogSumExp (Zero Logits HBM!)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_int6_lm_head_top2_s1_kernel(
    x_ptr,
    wlo_ptr,
    whi_ptr,
    ws_ptr,
    b_max1_ptr,
    b_id1_ptr,
    b_max2_ptr,
    b_id2_ptr,
    b_lse_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wlo_n,
    stride_whi_n,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_K: tl.constexpr,
):
    """Stage 1: INT6 lm_head emitting per-block (max1, id1, max2, id2, lse) without writing logits."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    ks = tl.arange(0, SUB_K)
    bias16 = tl.full([1, 1], 0x4300, dtype=tl.uint16)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    x_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    K_GRP: tl.constexpr = SUB_K * 4
    for grp in range(0, K // K_GRP):
        kb = grp * K_GRP
        lob = grp * (SUB_K * 2)
        hib = grp * SUB_K
        xa = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + ks)[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.bfloat16)
        xb = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xc = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 2 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        xd = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 3 * SUB_K + ks)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        x_sum += tl.sum(
            xa.to(tl.float32) + xb.to(tl.float32) + xc.to(tl.float32) + xd.to(tl.float32), axis=1
        )
        lo0 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        lo1 = tl.load(
            wlo_ptr + n_offs[:, None] * stride_wlo_n + (lob + SUB_K + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        hi = tl.load(
            whi_ptr + n_offs[:, None] * stride_whi_n + (hib + ks)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        acc = tl.dot(
            xa, tl.trans((bias16 | (lo0 & 0xF) | ((hi & 3) << 4)).to(tl.bfloat16, bitcast=True)), acc
        )
        acc = tl.dot(
            xb,
            tl.trans((bias16 | (lo0 >> 4) | (((hi >> 2) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )
        acc = tl.dot(
            xc,
            tl.trans((bias16 | (lo1 & 0xF) | (((hi >> 4) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )
        acc = tl.dot(
            xd,
            tl.trans((bias16 | (lo1 >> 4) | (((hi >> 6) & 3) << 4)).to(tl.bfloat16, bitcast=True)),
            acc,
        )

    ws = tl.load(ws_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
    y = tl.where(n_mask[None, :], (acc - 160.0 * x_sum[:, None]) * ws[None, :], -1.0e30)
    m1, local_i1 = tl.max(y, axis=1, return_indices=True)
    y_no1 = tl.where(tl.arange(0, BLOCK_N)[None, :] == local_i1[:, None], -1.0e30, y)
    m2, local_i2 = tl.max(y_no1, axis=1, return_indices=True)
    lse = m1 + tl.log(tl.sum(tl.where(n_mask[None, :], tl.exp(y - m1[:, None]), 0.0), axis=1))
    out_slot = m_offs * NUM_BLOCKS + pid_n
    tl.store(b_max1_ptr + out_slot, m1, mask=m_mask)
    tl.store(b_id1_ptr + out_slot, (pid_n * BLOCK_N + local_i1).to(tl.int32), mask=m_mask)
    tl.store(b_max2_ptr + out_slot, m2, mask=m_mask)
    tl.store(b_id2_ptr + out_slot, (pid_n * BLOCK_N + local_i2).to(tl.int32), mask=m_mask)
    tl.store(b_lse_ptr + out_slot, lse, mask=m_mask)


@triton.jit
def _qwen35_lm_head_top2_reduce_kernel(
    b_max1_ptr,
    b_id1_ptr,
    b_max2_ptr,
    b_id2_ptr,
    b_lse_ptr,
    out_tokens_ptr,
    out_logprobs_ptr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Stage 2: Reduce per-block (max1, id1, max2, id2, lse) into exact global top-2 & logprobs."""
    row = tl.program_id(0).to(tl.int64)
    b = tl.arange(0, BLOCK_B)
    mask = b < NUM_BLOCKS
    base = row * NUM_BLOCKS + b

    m1 = tl.load(b_max1_ptr + base, mask=mask, other=-1.0e30)
    i1 = tl.load(b_id1_ptr + base, mask=mask, other=0)
    lse = tl.load(b_lse_ptr + base, mask=mask, other=-1.0e30)

    g_m1, g_b1 = tl.max(m1, axis=0, return_indices=True)
    g_id1 = tl.load(b_id1_ptr + row * NUM_BLOCKS + g_b1)
    repl_m2 = tl.load(b_max2_ptr + row * NUM_BLOCKS + g_b1)
    repl_i2 = tl.load(b_id2_ptr + row * NUM_BLOCKS + g_b1)

    is_b1 = b == g_b1
    cand2_m = tl.where(is_b1, repl_m2, m1)
    cand2_i = tl.where(is_b1, repl_i2, i1)
    g_m2, g_b2 = tl.max(cand2_m, axis=0, return_indices=True)
    g_id2 = tl.sum(tl.where(b == g_b2, cand2_i, 0), axis=0)

    lse_max = tl.max(lse, axis=0)
    g_lse = lse_max + tl.log(tl.sum(tl.where(mask, tl.exp(lse - lse_max), 0.0), axis=0))
    lp1 = (g_m1 - g_lse).to(tl.float32).to(tl.int32, bitcast=True)
    lp2 = (g_m2 - g_lse).to(tl.float32).to(tl.int32, bitcast=True)

    tl.store(out_tokens_ptr + row * 2 + 0, g_id1)
    tl.store(out_tokens_ptr + row * 2 + 1, g_id2)
    tl.store(out_logprobs_ptr + row * 2 + 0, lp1)
    tl.store(out_logprobs_ptr + row * 2 + 1, lp2)


def qwen35_int6_lm_head_top2(
    h_sel: torch.Tensor,
    w_lo: torch.Tensor,
    w_hi: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    b_max1: torch.Tensor,
    b_id1: torch.Tensor,
    b_max2: torch.Tensor,
    b_id2: torch.Tensor,
    b_lse: torch.Tensor,
    out_tokens: torch.Tensor,
    out_logprobs: torch.Tensor,
    sub_k: int = 128,
) -> None:
    """Fused 2-stage INT6 lm_head + exact global top-2 + logsumexp (zero `[M, V]` HBM write)."""
    rows, k_dim = h_sel.shape
    n_dim = w_lo.shape[0]
    bn = 64
    num_blocks = triton.cdiv(n_dim, bn)
    _qwen35_int6_lm_head_top2_s1_kernel[(num_blocks, triton.cdiv(rows, 16))](
        h_sel,
        w_lo,
        w_hi,
        w_scale,
        b_max1,
        b_id1,
        b_max2,
        b_id2,
        b_lse,
        rows,
        n_dim,
        K=k_dim,
        stride_xm=h_sel.stride(0),
        stride_wlo_n=w_lo.stride(0),
        stride_whi_n=w_hi.stride(0),
        NUM_BLOCKS=num_blocks,
        BLOCK_M=16,
        BLOCK_N=bn,
        SUB_K=sub_k,
        num_warps=4,
        num_stages=2,
    )
    _qwen35_lm_head_top2_reduce_kernel[(rows,)](
        b_max1,
        b_id1,
        b_max2,
        b_id2,
        b_lse,
        out_tokens,
        out_logprobs,
        NUM_BLOCKS=num_blocks,
        BLOCK_B=triton.next_power_of_2(num_blocks),
        num_warps=8,
    )


@triton.jit
def _qwen35_bf16_gate_up_swiglu_decode_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    INTER,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused pure BF16 batch-invariant `gate_up + SwiGLU` decode (`M<=16`, zero gate_up HBM)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    u_offs = INTER + n_offs
    m_mask = m_offs < M
    n_mask = n_offs < INTER
    k_offs = tl.arange(0, BLOCK_K)
    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for kb in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + k_offs)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        wg = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + (kb + k_offs)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc_g = tl.dot(x, tl.trans(wg), acc_g)
        wu = tl.load(
            w_ptr + u_offs[:, None] * stride_wn + (kb + k_offs)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc_u = tl.dot(x, tl.trans(wu), acc_u)

    y = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        y.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


# ---------------------------------------------------------------------------
# 11. SM120 128B-Coalesced `2g128` Asymmetric MSE-Clipped INT4 W4A16 (BF16-FMA)
# ---------------------------------------------------------------------------


def quantize_weight_2g128_int4_asym_mse(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[N, K]` BF16 weight into 128B-coalesced `2g128` asymmetric MSE-clipped INT4.

    Each 256-K block packs two 128-element groups into 128 contiguous bytes:
      `w_q4[n, grp2*128 + j] = (u_g0[j] & 0xF) | ((u_g1[j] & 0xF) << 4)`
    with per-128-group BF16 `(w_sc, w_off)` where `w_off = lo - 128.0 * w_sc` so that
    `(0x4300 | u).bitcast(bf16) * w_sc + w_off` reconstructs `u * w_sc + lo` in 1 BF16 FMA.
    """
    n_rows, k_dim = w_bf16.shape
    assert k_dim % 256 == 0
    wg = w_bf16.float().view(n_rows, k_dim // 128, 128)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    mid = 0.5 * (wmax + wmin)
    half = (0.5 * (wmax - wmin)).clamp(min=1e-12)
    best_err = torch.full_like(half, 1e30)
    best_lo = wmin
    best_sc = (wmax - wmin).clamp(min=1e-12) / 15.0
    for alpha in (1.0, 0.94, 0.88, 0.82, 0.76):
        lo = mid - half * alpha
        sc = (2.0 * half * alpha) / 15.0
        dq = ((wg - lo) / sc).round().clamp(0, 15) * sc + lo
        err = (wg - dq).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_lo = torch.where(better, lo, best_lo)
        best_sc = torch.where(better, sc, best_sc)
    u = ((wg - best_lo) / best_sc).round().clamp(0, 15).to(torch.uint8)
    u2 = u.view(n_rows, k_dim // 256, 2, 128)
    w_q4 = ((u2[:, :, 0] & 0xF) | ((u2[:, :, 1] & 0xF) << 4)).reshape(n_rows, k_dim // 2).contiguous()
    w_sc = best_sc.squeeze(-1).to(torch.bfloat16).contiguous()
    w_off = (best_lo.squeeze(-1) - 16.0 * w_sc.float()).to(torch.bfloat16).contiguous()
    return w_q4, w_sc, w_off


@triton.jit
def _qwen35_int4_2g128_tc_gemm_kernel(
    x_ptr,
    qw_ptr,
    sc_ptr,
    off_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_qwn,
    stride_scn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """128B-coalesced `2g128` BF16-FMA INT4 W4A16 TC GEMM (`1,514 GB/s` on MLP gate_up)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    k128 = tl.arange(0, 128)
    bias16 = tl.full([1, 1], 0x4180, dtype=tl.uint16)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for grp2 in range(0, K // 256):
        kb = grp2 * 256
        qb = grp2 * 128
        g0 = grp2 * 2
        x0 = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + k128)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        x1 = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 128 + k128)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        b = tl.load(
            qw_ptr + n_offs[:, None] * stride_qwn + (qb + k128)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        s0 = tl.load(sc_ptr + n_offs * stride_scn + g0, mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        o0 = tl.load(off_ptr + n_offs * stride_scn + g0, mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        s1 = tl.load(sc_ptr + n_offs * stride_scn + (g0 + 1), mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        o1 = tl.load(off_ptr + n_offs * stride_scn + (g0 + 1), mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        w0 = (bias16 | ((b & 0xF) << 3)).to(tl.bfloat16, bitcast=True) * s0 + o0
        w1 = (bias16 | ((b >> 4) << 3)).to(tl.bfloat16, bitcast=True) * s1 + o1
        acc = tl.dot(x0, tl.trans(w0), acc)
        acc = tl.dot(x1, tl.trans(w1), acc)

    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _qwen35_int4_2g128_splitk_s1_kernel(
    x_ptr,
    qw_ptr,
    sc_ptr,
    off_ptr,
    partial_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_qwn,
    stride_scn,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-K 128B-coalesced `2g128` BF16-FMA INT4 W4A16 stage 1."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)
    K_PER: tl.constexpr = K // SPLIT_K
    g2_start = (pid_k * K_PER) // 256
    g2_cnt: tl.constexpr = K_PER // 256
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    k128 = tl.arange(0, 128)
    bias16 = tl.full([1, 1], 0x4180, dtype=tl.uint16)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for gi in range(0, g2_cnt):
        grp2 = g2_start + gi
        kb = grp2 * 256
        qb = grp2 * 128
        g0 = grp2 * 2
        x0 = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + k128)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        x1 = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + 128 + k128)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        b = tl.load(
            qw_ptr + n_offs[:, None] * stride_qwn + (qb + k128)[None, :],
            mask=n_mask[:, None],
            other=0,
        ).to(tl.uint16)
        s0 = tl.load(sc_ptr + n_offs * stride_scn + g0, mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        o0 = tl.load(off_ptr + n_offs * stride_scn + g0, mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        s1 = tl.load(sc_ptr + n_offs * stride_scn + (g0 + 1), mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        o1 = tl.load(off_ptr + n_offs * stride_scn + (g0 + 1), mask=n_mask, other=0.0).to(tl.bfloat16)[:, None]
        w0 = (bias16 | ((b & 0xF) << 3)).to(tl.bfloat16, bitcast=True) * s0 + o0
        w1 = (bias16 | ((b >> 4) << 3)).to(tl.bfloat16, bitcast=True) * s1 + o1
        acc = tl.dot(x0, tl.trans(w0), acc)
        acc = tl.dot(x1, tl.trans(w1), acc)

    tl.store(
        partial_ptr + (pid_k * M + m_offs[:, None]) * N + n_offs[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def qwen35_int4_2g128_linear(
    x: torch.Tensor,
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_off: torch.Tensor,
    *,
    out: torch.Tensor,
    splitk_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """128B-coalesced `2g128` BF16-FMA INT4 W4A16 linear for decode (`M <= 16`)."""
    rows, k_dim = x.shape
    n_dim = w_q4.shape[0]
    if rows <= 16 and splitk_buf is not None and n_dim <= 16384:
        sk = 0
        bn = 32
        if n_dim <= 4096:
            if k_dim % (6 * 256) == 0 and splitk_buf.shape[0] >= 6:
                sk = 6
            elif k_dim % (4 * 256) == 0 and splitk_buf.shape[0] >= 4:
                sk = 4
        elif k_dim % (2 * 256) == 0 and splitk_buf.shape[0] >= 2:
            sk = 2
        if sk > 1:
            _qwen35_int4_2g128_splitk_s1_kernel[(triton.cdiv(n_dim, bn), 1, sk)](
                x,
                w_q4,
                w_sc,
                w_off,
                splitk_buf,
                rows,
                n_dim,
                K=k_dim,
                stride_xm=x.stride(0),
                stride_qwn=w_q4.stride(0),
                stride_scn=w_sc.stride(0),
                SPLIT_K=sk,
                BLOCK_M=16,
                BLOCK_N=bn,
                num_warps=4,
                num_stages=2,
            )
            _qwen35_fp8_w8a16_splitk_reduce_kernel[(triton.cdiv(n_dim, 256), rows)](
                splitk_buf,
                out,
                rows,
                n_dim,
                out.stride(0),
                SPLIT_K=sk,
                BLOCK_N=256,
                num_warps=4,
            )
            return out

    bn = 32
    _qwen35_int4_2g128_tc_gemm_kernel[(triton.cdiv(n_dim, bn), triton.cdiv(rows, 16))](
        x,
        w_q4,
        w_sc,
        w_off,
        out,
        rows,
        n_dim,
        K=k_dim,
        stride_xm=x.stride(0),
        stride_qwn=w_q4.stride(0),
        stride_scn=w_sc.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=16,
        BLOCK_N=bn,
        num_warps=4,
        num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# 12. Pure BF16 Batch-Invariant Decode GEMM & Fused 2-Stage BF16 lm_head_top2
# ---------------------------------------------------------------------------


@triton.jit
def _qwen35_bf16_tc_gemm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pure BF16 batch-invariant Tensor Core GEMM (fixed K-loop reduction order across all M)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    k_offs = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for kb in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + k_offs)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + (kb + k_offs)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc)

    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _qwen35_bf16_splitk_s1_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pure BF16 batch-invariant Split-K stage 1 (fixed SK per shape across all decode M<=16)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)
    K_PER: tl.constexpr = K // SPLIT_K
    k_start = pid_k * K_PER
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    k_offs = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for ko in range(0, K_PER, BLOCK_K):
        kb = k_start + ko
        x = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + k_offs)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + (kb + k_offs)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc)

    tl.store(
        partial_ptr + (pid_k * M + m_offs[:, None]) * N + n_offs[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def qwen35_bf16_linear_bi(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    *,
    out: torch.Tensor,
    is_decode: bool = False,
    splitk_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure BF16 batch-invariant linear: Split-K/TC for decode (M<=16) and short prefill (M<=128)."""
    rows, k_dim = x.shape
    n_dim = w_bf16.shape[0]
    if (
        is_decode
        and rows in (1, 2, 3, 4)
        and (k_dim % 16 == 0)
        and x.is_contiguous()
        and w_bf16.is_contiguous()
        and out.is_contiguous()
    ):
        sm120_mod = get_bf16_sm120_cuda_mod()
        if sm120_mod is not None:
            sm120_mod.bf16_gemv_256b_pdl(x, w_bf16, out, None)
            return out
    if is_decode and rows <= 16 and (k_dim % 128 == 0):
        if splitk_buf is not None and n_dim <= 16384:
            sk = 0
            bn = 32
            if n_dim <= 4096:
                if k_dim % (6 * 128) == 0 and splitk_buf.shape[0] >= 6:
                    sk = 6
                elif k_dim % (4 * 128) == 0 and splitk_buf.shape[0] >= 4:
                    sk = 4
            elif k_dim % (2 * 128) == 0 and splitk_buf.shape[0] >= 2:
                sk = 2
            if sk > 1:
                _qwen35_bf16_splitk_s1_kernel[(triton.cdiv(n_dim, bn), 1, sk)](
                    x,
                    w_bf16,
                    splitk_buf,
                    rows,
                    n_dim,
                    K=k_dim,
                    stride_xm=x.stride(0),
                    stride_wn=w_bf16.stride(0),
                    SPLIT_K=sk,
                    BLOCK_M=16,
                    BLOCK_N=bn,
                    BLOCK_K=128,
                    num_warps=4,
                    num_stages=2,
                )
                _qwen35_fp8_w8a16_splitk_reduce_kernel[(triton.cdiv(n_dim, 256), rows)](
                    splitk_buf,
                    out,
                    rows,
                    n_dim,
                    out.stride(0),
                    SPLIT_K=sk,
                    BLOCK_N=256,
                    num_warps=4,
                )
                return out
        _qwen35_bf16_tc_gemm_kernel[(triton.cdiv(n_dim, 32), triton.cdiv(rows, 16))](
            x,
            w_bf16,
            out,
            rows,
            n_dim,
            K=k_dim,
            stride_xm=x.stride(0),
            stride_wn=w_bf16.stride(0),
            stride_om=out.stride(0),
            BLOCK_M=16,
            BLOCK_N=32,
            BLOCK_K=128,
            num_warps=4,
            num_stages=2,
        )
        return out

    if (not is_decode) and rows <= 128 and (k_dim % 64 == 0):
        _qwen35_bf16_tc_gemm_kernel[(triton.cdiv(n_dim, 64), triton.cdiv(rows, 64))](
            x,
            w_bf16,
            out,
            rows,
            n_dim,
            K=k_dim,
            stride_xm=x.stride(0),
            stride_wn=w_bf16.stride(0),
            stride_om=out.stride(0),
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=64,
            num_warps=4,
            num_stages=3,
        )
        return out

    return torch.mm(x, w_bf16.T, out=out)


@triton.jit
def _qwen35_bf16_lm_head_top2_s1_kernel(
    x_ptr,
    w_ptr,
    b_max1_ptr,
    b_id1_ptr,
    b_max2_ptr,
    b_id2_ptr,
    b_lse_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Stage 1: Pure BF16 batch-invariant lm_head emitting per-block (max1, id1, max2, id2, lse)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N
    k_offs = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for kb in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + k_offs)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + (kb + k_offs)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc)

    y = tl.where(n_mask[None, :], acc, -1.0e30)
    m1, local_i1 = tl.max(y, axis=1, return_indices=True)
    y_no1 = tl.where(tl.arange(0, BLOCK_N)[None, :] == local_i1[:, None], -1.0e30, y)
    m2, local_i2 = tl.max(y_no1, axis=1, return_indices=True)
    lse = m1 + tl.log(tl.sum(tl.where(n_mask[None, :], tl.exp(y - m1[:, None]), 0.0), axis=1))
    out_slot = m_offs * NUM_BLOCKS + pid_n
    tl.store(b_max1_ptr + out_slot, m1, mask=m_mask)
    tl.store(b_id1_ptr + out_slot, (pid_n * BLOCK_N + local_i1).to(tl.int32), mask=m_mask)
    tl.store(b_max2_ptr + out_slot, m2, mask=m_mask)
    tl.store(b_id2_ptr + out_slot, (pid_n * BLOCK_N + local_i2).to(tl.int32), mask=m_mask)
    tl.store(b_lse_ptr + out_slot, lse, mask=m_mask)


def qwen35_bf16_lm_head_top2(
    h_sel: torch.Tensor,
    w_bf16: torch.Tensor,
    *,
    b_max1: torch.Tensor,
    b_id1: torch.Tensor,
    b_max2: torch.Tensor,
    b_id2: torch.Tensor,
    b_lse: torch.Tensor,
    out_tokens: torch.Tensor,
    out_logprobs: torch.Tensor,
) -> None:
    """Fused 2-stage pure BF16 lm_head + exact global top-2 + logsumexp (zero `[M, V]` HBM write)."""
    rows, k_dim = h_sel.shape
    n_dim = w_bf16.shape[0]
    bn = 64
    num_blocks = triton.cdiv(n_dim, bn)
    _qwen35_bf16_lm_head_top2_s1_kernel[(num_blocks, triton.cdiv(rows, 16))](
        h_sel,
        w_bf16,
        b_max1,
        b_id1,
        b_max2,
        b_id2,
        b_lse,
        rows,
        n_dim,
        K=k_dim,
        stride_xm=h_sel.stride(0),
        stride_wn=w_bf16.stride(0),
        NUM_BLOCKS=num_blocks,
        BLOCK_M=16,
        BLOCK_N=bn,
        BLOCK_K=128,
        num_warps=4,
        num_stages=2,
    )
    _qwen35_lm_head_top2_reduce_kernel[(rows,)](
        b_max1,
        b_id1,
        b_max2,
        b_id2,
        b_lse,
        out_tokens,
        out_logprobs,
        NUM_BLOCKS=num_blocks,
        BLOCK_B=triton.next_power_of_2(num_blocks),
        num_warps=8,
    )


@triton.jit
def _qwen35_bf16_gate_up_swiglu_decode_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    INTER,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused pure BF16 batch-invariant `gate_up + SwiGLU` decode (`M<=16`, zero gate_up HBM)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    u_offs = INTER + n_offs
    m_mask = m_offs < M
    n_mask = n_offs < INTER
    k_offs = tl.arange(0, BLOCK_K)
    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for kb in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + (kb + k_offs)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        wg = tl.load(
            w_ptr + n_offs[:, None] * stride_wn + (kb + k_offs)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc_g = tl.dot(x, tl.trans(wg), acc_g)
        wu = tl.load(
            w_ptr + u_offs[:, None] * stride_wn + (kb + k_offs)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc_u = tl.dot(x, tl.trans(wu), acc_u)

    y = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        y.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def qwen35_bf16_gate_up_swiglu_decode(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    """Fused pure BF16 batch-invariant `gate_up + SwiGLU` decode (`M<=16`)."""
    rows, k_dim = x.shape
    inter = w_bf16.shape[0] // 2
    if (
        rows in (1, 2, 3, 4)
        and (k_dim % 16 == 0)
        and x.is_contiguous()
        and w_bf16.is_contiguous()
    ):
        sm120_mod = get_bf16_sm120_cuda_mod()
        if sm120_mod is not None:
            out_s = out[:rows]
            if out_s.is_contiguous():
                sm120_mod.bf16_gate_up_swiglu_256b_pdl(x, w_bf16, out_s)
                return out_s
    bn = 32
    _qwen35_bf16_gate_up_swiglu_decode_kernel[(triton.cdiv(inter, bn), triton.cdiv(rows, 16))](
        x,
        w_bf16,
        out,
        rows,
        inter,
        K=k_dim,
        stride_xm=x.stride(0),
        stride_wn=w_bf16.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=16,
        BLOCK_N=bn,
        BLOCK_K=128,
        num_warps=4,
        num_stages=2,
    )
    return out[:rows]


@triton.jit
def _qwen35_zero_ssm_slots_kernel(
    ssm_states_ptr,
    slots_ptr,
    stride_layer: tl.int64,
    stride_slot: tl.int64,
    elems_per_slot: tl.int64,
    TILE_ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    z_idx = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)
    slot = tl.load(slots_ptr + z_idx).to(tl.int64)
    base = ssm_states_ptr + layer * stride_layer + slot * stride_slot
    offs = tl.arange(0, BLOCK).to(tl.int64)
    tile_start = tile * TILE_ELEMS
    zeros = tl.zeros([BLOCK], dtype=ssm_states_ptr.dtype.element_ty)
    for sub in tl.static_range(0, TILE_ELEMS // BLOCK):
        idx = tile_start + sub * BLOCK + offs
        tl.store(base + idx, zeros, mask=idx < elems_per_slot)


def qwen35_zero_ssm_slots(
    ssm_states: torch.Tensor,
    slots_gpu: torch.Tensor,
    num_slots: int,
) -> None:
    """Single-launch zeroing of `ssm_states[:, slot]` across all linear layers for `pos == 0`."""
    if num_slots <= 0:
        return
    num_lin = ssm_states.shape[0]
    elems = ssm_states.stride(1)
    tile, blk, nw = (32768, 4096, 8) if (elems % 32768 == 0) else (4096, 1024, 4)
    _qwen35_zero_ssm_slots_kernel[(num_slots, num_lin, triton.cdiv(elems, tile))](
        ssm_states,
        slots_gpu,
        ssm_states.stride(0),
        ssm_states.stride(1),
        elems,
        TILE_ELEMS=tile,
        BLOCK=blk,
        num_warps=nw,
    )
