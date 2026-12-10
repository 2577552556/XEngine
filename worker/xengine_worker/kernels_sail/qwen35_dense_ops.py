# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SAIL / PPU-ZW810E Triton kernels for dense Qwen3.5 (`qwen3_5`, e.g. StartLux-Decision-27B).

Provides:
- `add_zero_centered_rmsnorm`: fused in-place residual add + zero-centered RMSNorm (`1.0 + w`)
- `fused_swiglu_bf16`: fused SwiGLU `silu(gate) * up` over concatenated `[rows, 2 * inter]`
- `qwen35_attn_prologue_multi_kv`: single-launch multi-KV-head QK zero-centered RMSNorm,
  partial RoPE (`rotary_dim=64`), gate split, and paged KV cache scatter
- `qwen35_paged_gqa_decode_multi_kv_gated`: single-launch multi-KV-head split-K paged GQA
  decode + sigmoid output gate writing directly into `[rows, n_q_heads * 256]`
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _add_zero_centered_rmsnorm_kernel(
    residual_ptr,
    delta_ptr,
    w_ptr,
    out_ptr,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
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
    tl.store(out_ptr + row_off, y.to(tl.bfloat16), mask=mask)


def add_zero_centered_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place `residual += delta`, then zero-centered RMSNorm `(1.0 + weight)` into `out`."""
    rows, hidden = residual.shape
    if out is None:
        out = torch.empty_like(residual)
    block_d = triton.next_power_of_2(hidden)
    num_warps = 4 if block_d <= 2048 else (16 if block_d >= 8192 else 8)
    _add_zero_centered_rmsnorm_kernel[(rows,)](
        residual,
        delta,
        weight,
        out,
        eps,
        HIDDEN_SIZE=hidden,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _fused_swiglu_bf16_kernel(
    gate_up_ptr,
    out_ptr,
    stride_gu_row,
    stride_out_row,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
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
    tl.store(out_ptr + row * stride_out_row + offs, y.to(tl.bfloat16), mask=mask)


def fused_swiglu_bf16(
    gate_up: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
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
    block_n = 512
    grid = (rows, triton.cdiv(inter, block_n))
    _fused_swiglu_bf16_kernel[grid](
        gate_up,
        out,
        gate_up.stride(0),
        out.stride(0),
        INTER=inter,
        BLOCK_N=block_n,
        num_warps=8,
    )
    return out[:rows]


# ---------------------------------------------------------------------------
# Multi-KV-head fused QK-norm + partial RoPE + gate split + paged KV scatter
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
    stride_qkv_row,
    stride_qkv_kv,
    stride_kv_head,
    stride_kv_page,
    stride_kv_tok,
    eps,
    num_active_rows,
    N_KV_HEADS: tl.constexpr,
    N_Q_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch multi-KV-head attention prologue for `[rows, n_kv_heads, qkv_group_dim]`."""
    rows = qkv_all.shape[0]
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
        qkv_all.stride(0),
        qkv_all.stride(1),
        k_cache_layer.stride(0),
        k_cache_layer.stride(1),
        k_cache_layer.stride(2),
        eps,
        num_active_rows,
        N_KV_HEADS=n_kv_heads,
        N_Q_PER_KV=n_q_per_kv,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return q_out[:rows], gate_out[:rows]


# ---------------------------------------------------------------------------
# Multi-KV-head fused Split-K Paged GQA Decode + Sigmoid Gate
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
        p_exp = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p_exp, axis=0)
        acc = acc * alpha + tl.sum(p_exp[:, None] * v_blk, axis=0)
        m_i = m_new

    tl.store(partial_lse_ptr + lse_slot, m_i + tl.log(l_i))
    tl.store(out_base + d, acc / l_i)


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
    ws = tl.exp(lses - m_max)
    w_sum = tl.sum(ws, axis=0)

    acc = tl.zeros([256], dtype=tl.float32)
    for s in range(NUM_SPLITS):
        w_s = tl.exp(tl.load(partial_lse_ptr + lse_base + s) - m_max) / w_sum
        p_s = tl.load(partial_out_ptr + (lse_base + s) * 256 + d)
        acc += w_s * p_s

    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    out_val = acc * tl.sigmoid(g)
    tl.store(dst_base + d, out_val.to(tl.bfloat16))


@triton.jit
def _qwen35_paged_gqa_decode_multi_kv_grouped_splitk_kernel(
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
    """Tensor-Core grouped GQA decode: loads each KV page ONCE for all `N_Q_PER_KV` Q heads."""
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

    # Load all N_Q_PER_KV Q heads into [16, 256] BF16 tile
    q_tile = tl.load(
        q_ptr + (row * N_Q_HEADS + q_head_ids[:, None]) * 256 + d[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)
    kv_head_off = kv_h * stride_kv_head

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        kv_base = kv_head_off + phys_page * stride_kv_page + p_offs[:, None] * stride_kv_tok + d[None, :]
        k_blk = tl.load(k_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        v_blk = tl.load(v_cache_ptr + kv_base, mask=valid[:, None], other=0.0).to(tl.bfloat16)

        # Tensor-Core [16, 256] @ [256, 16] -> [16, 16]
        scores = tl.dot(q_tile, tl.trans(k_blk)) * 0.0625
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p_exp = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_blk)
        m_i = m_new

    tl.store(partial_lse_ptr + lse_slots, m_i + tl.log(l_i), mask=h_mask)
    tl.store(
        partial_out_ptr + lse_slots[:, None] * 256 + d[None, :],
        acc / l_i[:, None],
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
) -> torch.Tensor:
    """Single-launch multi-KV-head Split-K paged GQA decode + sigmoid gate directly into `out_buf`."""
    rows = q.shape[0]
    n_kv_heads = n_q_heads // n_q_per_kv
    if rows >= 2 and n_q_per_kv >= 4 and n_q_per_kv <= 16 and page_size == 16:
        _qwen35_paged_gqa_decode_multi_kv_grouped_splitk_kernel[(rows, n_kv_heads, num_splits)](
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
