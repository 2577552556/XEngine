# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1-Flash compute kernels for T-Head PPU-ZW810E (`SAIL 1.7` + `Triton-for-SAIL`).

Provides:
1. HGGC C++/CUDA low-latency decode/verify kernels (`rmsnorm_bf16`, `mhc_*`, `rope_inplace`,
   `inplace_act_quant`, `inplace_fp4_quant`, `dsv41_router_topk`, `mxfp4_moe_gemv_*`,
   `engram_lookup_dequant`, `sparse_attn_tp8_hggc`).
2. `triton-for-sail` AIU Tensor-Core kernels for prefill/batched execution:
   - `_mxfp4_moe_grouped_gate_up_kernel` & `_mxfp4_moe_grouped_down_kernel` (branchless integer
     bitshift E2M1+UE8M0 -> IEEE BF16 unpacking directly into `tl.dot` on `810E` AIUs!).
   - `_triton_sparse_attn_tp8_kernel` (paged sparse MQA `h_local=8->16`, `d=512`, `attn_sink`).
3. `flash_mla.flash_mla_sparse_fwd` wrapper with analytical `log2`-LSE `attn_sink` rescaling.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from xengine_worker.kernels_sail.ppu_collectives import get_sail_ops_extension

_HAS_FLASH_MLA: bool | None = None


def is_flash_mla_available() -> bool:
    global _HAS_FLASH_MLA
    if _HAS_FLASH_MLA is None:
        try:
            from flash_mla import flash_mla_sparse_fwd

            _HAS_FLASH_MLA = bool(callable(flash_mla_sparse_fwd))
        except BaseException:
            _HAS_FLASH_MLA = False
    return _HAS_FLASH_MLA


# ---------------------------------------------------------------------------
# Triton-for-SAIL Branchless E2M1 + UE8M0 -> IEEE BF16 Helper & Grouped MoE
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e2m1_ue8m0_to_bf16(nibble_i32, scale_u8_i32):
    """Exact branchless FP32 decode of 4-bit E2M1 + 8-bit UE8M0 to BF16 (no int16 bitcast)."""
    mag = nibble_i32 & 7
    exp_part = tl.exp2((scale_u8_i32 - 127 + (mag >> 1) - 1).to(tl.float32))
    mant_mul = tl.where((mag > 1) & ((mag & 1) != 0), 1.5, 1.0)
    val = tl.where((mag == 0) | (scale_u8_i32 == 0), 0.0, exp_part * mant_mul)
    val = tl.where((nibble_i32 & 8) != 0, -val, val)
    return val.to(tl.bfloat16)


@triton.jit
def _mxfp4_moe_grouped_gate_up_kernel(
    x_ptr,
    w13_packed_ptr,
    w13_scale_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    topk_weights_ptr,
    out_inter_ptr,
    top_k: tl.constexpr,
    hidden_dim: tl.constexpr,
    inter_per_rank: tl.constexpr,
    swiglu_limit: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile_id = tl.program_id(0)
    n_tile = tl.program_id(1)
    num_valid = tl.load(num_valid_tiles_ptr)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id)
    offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + offs_m)
    valid_m = pair_ids >= 0
    safe_pair = tl.where(valid_m, pair_ids, 0)
    token_ids = safe_pair // top_k

    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = offs_n < inter_per_rank
    safe_n = tl.where(valid_n, offs_n, 0)

    expert_rows = 2 * inter_per_rank
    row_gate = expert_id.to(tl.int64) * expert_rows + safe_n.to(tl.int64)
    row_up = row_gate + inter_per_rank
    packed_k = hidden_dim // 2
    scale_k = hidden_dim // 32

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    offs_k32 = tl.arange(0, 32)
    for k_base in range(0, hidden_dim, 64):
        x_base = x_ptr + token_ids[:, None].to(tl.int64) * hidden_dim + k_base
        a_even = tl.load(
            x_base + (2 * offs_k32)[None, :],
            mask=valid_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        a_odd = tl.load(
            x_base + (2 * offs_k32 + 1)[None, :],
            mask=valid_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        pk_off = (k_base // 2) + offs_k32
        sc_off = (k_base // 32) + (offs_k32 // 16)

        bg_u8 = tl.load(
            w13_packed_ptr + row_gate[:, None] * packed_k + pk_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        sg_u8 = tl.load(
            w13_scale_ptr + row_gate[:, None] * scale_k + sc_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        bg_lo = _decode_e2m1_ue8m0_to_bf16(bg_u8 & 0xF, sg_u8)
        bg_hi = _decode_e2m1_ue8m0_to_bf16((bg_u8 >> 4) & 0xF, sg_u8)
        acc_gate = tl.dot(a_even, tl.trans(bg_lo), acc_gate)
        acc_gate = tl.dot(a_odd, tl.trans(bg_hi), acc_gate)

        bu_u8 = tl.load(
            w13_packed_ptr + row_up[:, None] * packed_k + pk_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        su_u8 = tl.load(
            w13_scale_ptr + row_up[:, None] * scale_k + sc_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        bu_lo = _decode_e2m1_ue8m0_to_bf16(bu_u8 & 0xF, su_u8)
        bu_hi = _decode_e2m1_ue8m0_to_bf16((bu_u8 >> 4) & 0xF, su_u8)
        acc_up = tl.dot(a_even, tl.trans(bu_lo), acc_up)
        acc_up = tl.dot(a_odd, tl.trans(bu_hi), acc_up)

    if swiglu_limit > 0.0:
        acc_up = tl.minimum(tl.maximum(acc_up, -swiglu_limit), swiglu_limit)
        acc_gate = tl.minimum(acc_gate, swiglu_limit)
    silu_gate = acc_gate * tl.sigmoid(acc_gate)
    route_w = tl.load(topk_weights_ptr + safe_pair, mask=valid_m, other=0.0).to(tl.float32)
    inter_val = (silu_gate * acc_up) * route_w[:, None]

    out_ptrs = (
        out_inter_ptr
        + safe_pair[:, None].to(tl.int64) * inter_per_rank
        + safe_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, inter_val.to(tl.bfloat16), mask=valid_m[:, None] & valid_n[None, :])


@triton.jit
def _mxfp4_moe_grouped_down_kernel(
    inter_ptr,
    w2_packed_ptr,
    w2_scale_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    hidden_dim: tl.constexpr,
    inter_per_rank: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile_id = tl.program_id(0)
    n_tile = tl.program_id(1)
    num_valid = tl.load(num_valid_tiles_ptr)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id)
    offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + offs_m)
    valid_m = pair_ids >= 0
    safe_pair = tl.where(valid_m, pair_ids, 0)

    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = offs_n < hidden_dim
    safe_n = tl.where(valid_n, offs_n, 0)

    w_row = expert_id.to(tl.int64) * hidden_dim + safe_n.to(tl.int64)
    packed_k = inter_per_rank // 2
    scale_k = inter_per_rank // 32

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k32 = tl.arange(0, 32)
    for k_base in range(0, inter_per_rank, 64):
        valid_k = (k_base + 2 * offs_k32) < inter_per_rank
        a_base = inter_ptr + safe_pair[:, None].to(tl.int64) * inter_per_rank + k_base
        a_even = tl.load(
            a_base + (2 * offs_k32)[None, :],
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        a_odd = tl.load(
            a_base + (2 * offs_k32 + 1)[None, :],
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        pk_off = (k_base // 2) + offs_k32
        sc_off = (k_base // 32) + (offs_k32 // 16)
        b_u8 = tl.load(
            w2_packed_ptr + w_row[:, None] * packed_k + pk_off[None, :],
            mask=valid_n[:, None] & valid_k[None, :],
            other=0,
        ).to(tl.int32)
        s_u8 = tl.load(
            w2_scale_ptr + w_row[:, None] * scale_k + sc_off[None, :],
            mask=valid_n[:, None] & valid_k[None, :],
            other=0,
        ).to(tl.int32)
        b_lo = _decode_e2m1_ue8m0_to_bf16(b_u8 & 0xF, s_u8)
        b_hi = _decode_e2m1_ue8m0_to_bf16((b_u8 >> 4) & 0xF, s_u8)
        acc = tl.dot(a_even, tl.trans(b_lo), acc)
        acc = tl.dot(a_odd, tl.trans(b_hi), acc)

    out_ptrs = (
        pair_out_ptr
        + safe_pair[:, None].to(tl.int64) * hidden_dim
        + safe_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=valid_m[:, None] & valid_n[None, :])


@triton.jit
def _moe_combine_pairs_and_shared_kernel(
    pair_out_ptr,
    shared_out_ptr,
    out_ptr,
    top_k: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d_tile = tl.program_id(1)
    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden_dim

    acc = tl.load(
        shared_out_ptr + row.to(tl.int64) * hidden_dim + offs_d,
        mask=mask_d,
        other=0.0,
    ).to(tl.float32)
    for k in range(top_k):
        p_idx = row * top_k + k
        acc += tl.load(
            pair_out_ptr + p_idx.to(tl.int64) * hidden_dim + offs_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    tl.store(
        out_ptr + row.to(tl.int64) * hidden_dim + offs_d,
        acc.to(tl.bfloat16),
        mask=mask_d,
    )


# ---------------------------------------------------------------------------
# Triton-for-SAIL Paged Sparse MQA (`h_local=8->16`, `d=512`, Fused `attn_sink`)
# ---------------------------------------------------------------------------


@triton.jit
def _triton_sparse_attn_tp8_kernel(
    q_ptr,
    kv_arena_ptr,
    attn_sink_ptr,
    topk_idxs_ptr,
    out_ptr,
    max_topk,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
    sink = tl.load(attn_sink_ptr + safe_h, mask=valid_h, other=-1.0e30).to(tl.float32)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    offs_t = tl.arange(0, BLOCK_K)
    for t_base in range(0, max_topk, BLOCK_K):
        t_idx = t_base + offs_t
        in_range = t_idx < max_topk
        slots = tl.load(
            topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
            mask=in_range,
            other=-1,
        )
        valid_t = in_range & (slots >= 0)
        safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)

        kv_tile = tl.load(
            kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
            mask=valid_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
        scores = tl.where(valid_t[None, :], scores, -float("inf"))

        block_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
        m_i = m_new

    denom = l_i + tl.exp(sink - m_i)
    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    out_tile = (acc_o * inv_denom[:, None]).to(tl.bfloat16)
    out_ptrs = out_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    tl.store(out_ptrs, out_tile, mask=valid_h[:, None])


@triton.jit(
    do_not_specialize=("max_topk", "sm_scale"),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "kv_arena_ptr",
        "attn_sink_ptr",
        "topk_idxs_ptr",
        "out_ptr",
    ),
)
def _triton_sparse_attn_fast_kernel(
    q_ptr,
    kv_arena_ptr,
    attn_sink_ptr,
    topk_idxs_ptr,
    out_ptr,
    max_topk,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    """Paged sparse MQA with empty-block (`slots < 0`) early-skip for causal prefill & cr=2."""
    row = tl.program_id(0)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
    sink = tl.load(attn_sink_ptr + safe_h, mask=valid_h, other=-1.0e30).to(tl.float32)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    offs_t = tl.arange(0, BLOCK_K)
    for t_base in range(0, max_topk, BLOCK_K):
        t_idx = t_base + offs_t
        in_range = t_idx < max_topk
        slots = tl.load(
            topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
            mask=in_range,
            other=-1,
        )
        if tl.max(slots, axis=0) >= 0:
            valid_t = in_range & (slots >= 0)
            safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)
            kv_tile = tl.load(
                kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
            scores = tl.where(valid_t[None, :], scores, -float("inf"))
            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
            m_i = m_new

    has_any = m_i > -1.0e29
    safe_m = tl.where(has_any, m_i, 0.0)
    denom = l_i + tl.exp(sink - safe_m)
    inv_denom = tl.where(has_any & (denom > 0.0), 1.0 / denom, 0.0)
    out_tile = (acc_o * inv_denom[:, None]).to(tl.bfloat16)
    out_ptrs = out_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    tl.store(out_ptrs, out_tile, mask=valid_h[:, None])


@triton.jit
def _triton_sparse_attn_splitk_stage1_kernel(
    q_ptr,
    kv_arena_ptr,
    topk_idxs_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    max_topk,
    split_k,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    """Flash-Decoding Split-K Stage-1 on AIU Tensor Cores (`grid = (rows, split_k)`)."""
    row = tl.program_id(0)
    sp = tl.program_id(1)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    chunk_blocks = tl.cdiv(tl.cdiv(max_topk, BLOCK_K), split_k)
    t_start = sp * chunk_blocks * BLOCK_K
    t_end = tl.minimum(max_topk, t_start + chunk_blocks * BLOCK_K)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    if t_start < t_end:
        q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
        offs_t = tl.arange(0, BLOCK_K)
        for t_base in range(t_start, t_end, BLOCK_K):
            t_idx = t_base + offs_t
            in_range = t_idx < t_end
            slots = tl.load(
                topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
                mask=in_range,
                other=-1,
            )
            valid_t = in_range & (slots >= 0)
            safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)
            kv_tile = tl.load(
                kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
            scores = tl.where(valid_t[None, :], scores, -float("inf"))
            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
            m_i = m_new

    base_part = (row.to(tl.int64) * split_k + sp) * 8
    tl.store(partial_m_ptr + base_part + safe_h, m_i, mask=valid_h)
    tl.store(partial_l_ptr + base_part + safe_h, l_i, mask=valid_h)
    tl.store(
        partial_acc_ptr + (base_part + safe_h[:, None]) * 512 + offs_d[None, :],
        acc_o,
        mask=valid_h[:, None],
    )


@triton.jit(
    do_not_specialize=(
        "weight_scale",
        "compress_ratio",
        "lat_pp",
        "bt_width",
        "eff_max_c",
        "rows",
    ),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "w_ptr",
        "k_cache_ptr",
        "mla_bt_row_ptr",
        "pos_ptr",
        "scores_ptr",
    ),
)
def _triton_indexer_paged_score_kernel(
    q_ptr,  # [rows, 4, 128] bf16
    w_ptr,  # [rows, 4] bf16
    k_cache_ptr,  # [num_pages, lat_pp, 128] bf16
    mla_bt_row_ptr,  # [bt_width] int32 (single sequence row)
    pos_ptr,  # [rows] int32
    scores_ptr,  # [rows, eff_max_c] fp32
    weight_scale,
    compress_ratio,
    lat_pp,
    bt_width,
    eff_max_c,
    rows,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Tiled AIU Tensor-Core paged Indexer scoring (`9.7x-9.9x` faster than SIMT for long prefill)."""
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, 128)
    mask_m = offs_m < rows
    mask_c = offs_c < eff_max_c

    pos = tl.load(pos_ptr + offs_m, mask=mask_m, other=-1)
    comp_len = tl.maximum((pos + 1) // compress_ratio, 0)
    max_cl = tl.max(comp_len, axis=0)
    c_start = pid_c * BLOCK_C

    if c_start >= max_cl:
        tl.store(
            scores_ptr + offs_m[:, None].to(tl.int64) * eff_max_c + offs_c[None, :],
            tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32),
            mask=mask_m[:, None] & mask_c[None, :],
        )
        return

    page_col = offs_c // lat_pp
    in_page = offs_c - page_col * lat_pp
    valid_pcol = mask_c & (page_col < bt_width)
    phys_p = tl.load(
        mla_bt_row_ptr + tl.where(valid_pcol, page_col, 0),
        mask=valid_pcol,
        other=0,
    )
    valid_k = valid_pcol & (phys_p > 0)
    k_slot = tl.where(valid_k, phys_p.to(tl.int64) * lat_pp + in_page, 0)
    k_tile = tl.load(
        k_cache_ptr + k_slot[:, None] * 128 + offs_d[None, :],
        mask=valid_k[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    k_t = tl.trans(k_tile)

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for h in tl.static_range(4):
        q_h = tl.load(
            q_ptr + (offs_m[:, None].to(tl.int64) * 4 + h) * 128 + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w_h = (
            tl.load(w_ptr + offs_m.to(tl.int64) * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            * weight_scale
        )
        dot = tl.dot(q_h, k_t).to(tl.bfloat16).to(tl.float32)
        acc += tl.maximum(dot, 0.0) * w_h[:, None]

    valid_entry = (
        mask_m[:, None]
        & mask_c[None, :]
        & (offs_c[None, :] < comp_len[:, None])
        & valid_k[None, :]
    )
    acc = tl.where(valid_entry, acc, 0.0)
    tl.store(
        scores_ptr + offs_m[:, None].to(tl.int64) * eff_max_c + offs_c[None, :],
        acc,
        mask=mask_m[:, None] & mask_c[None, :],
    )


@triton.jit(
    do_not_specialize=("max_topk", "split_k", "sm_scale"),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "kv_arena_ptr",
        "topk_idxs_ptr",
        "partial_acc_ptr",
        "partial_m_ptr",
        "partial_l_ptr",
    ),
)
def _triton_sparse_attn_splitk_fast_stage1_kernel(
    q_ptr,
    kv_arena_ptr,
    topk_idxs_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    max_topk,
    split_k,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    """Gen-6 Flash-Decoding Split-K Stage-1 with empty-block (`slots < 0`) early-skip."""
    row = tl.program_id(0)
    sp = tl.program_id(1)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    chunk_blocks = tl.cdiv(tl.cdiv(max_topk, BLOCK_K), split_k)
    t_start = sp * chunk_blocks * BLOCK_K
    t_end = tl.minimum(max_topk, t_start + chunk_blocks * BLOCK_K)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    if t_start < t_end:
        q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
        offs_t = tl.arange(0, BLOCK_K)
        for t_base in range(t_start, t_end, BLOCK_K):
            t_idx = t_base + offs_t
            in_range = t_idx < t_end
            slots = tl.load(
                topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
                mask=in_range,
                other=-1,
            )
            if tl.max(slots, axis=0) >= 0:
                valid_t = in_range & (slots >= 0)
                safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)
                kv_tile = tl.load(
                    kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
                scores = tl.where(valid_t[None, :], scores, -float("inf"))
                block_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, block_max)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
                m_i = m_new

    base_part = (row.to(tl.int64) * split_k + sp) * 8
    tl.store(partial_m_ptr + base_part + safe_h, m_i, mask=valid_h)
    tl.store(partial_l_ptr + base_part + safe_h, l_i, mask=valid_h)
    tl.store(
        partial_acc_ptr + (base_part + safe_h[:, None]) * 512 + offs_d[None, :],
        acc_o,
        mask=valid_h[:, None],
    )


@triton.jit(
    do_not_specialize=(
        "weight_scale",
        "compress_ratio",
        "lat_pp",
        "bt_width",
        "compact_c",
        "cand_block_size",
        "rows",
    ),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "w_ptr",
        "k_cache_ptr",
        "mla_bt_row_ptr",
        "active_blk_ids_ptr",
        "pos_ptr",
        "scores_ptr",
    ),
)
def _triton_indexer_paged_score_compact_kernel(
    q_ptr,  # [rows, 4, 128] bf16
    w_ptr,  # [rows, 4] bf16
    k_cache_ptr,  # [num_pages, lat_pp, 128] bf16
    mla_bt_row_ptr,  # [bt_width] int32 (single sequence row)
    active_blk_ids_ptr,  # [num_active_blks] int32
    pos_ptr,  # [rows] int32
    scores_ptr,  # [rows, compact_c] fp32
    weight_scale,
    compress_ratio,
    lat_pp,
    bt_width,
    compact_c,
    cand_block_size,
    rows,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Gen-6 Candidate-Sparse AIU Tensor-Core paged Indexer scoring over compact active blocks."""
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_ci = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, 128)
    mask_m = offs_m < rows
    mask_ci = offs_ci < compact_c

    pos = tl.load(pos_ptr + offs_m, mask=mask_m, other=-1)
    comp_len = tl.maximum((pos + 1) // compress_ratio, 0)
    max_cl = tl.max(comp_len, axis=0)

    blk_slot = offs_ci // cand_block_size
    in_blk = offs_ci - blk_slot * cand_block_size
    orig_blk = tl.load(
        active_blk_ids_ptr + tl.where(mask_ci, blk_slot, 0),
        mask=mask_ci,
        other=0,
    )
    orig_c = orig_blk * cand_block_size + in_blk

    if tl.min(tl.where(mask_ci, orig_c, max_cl), axis=0) >= max_cl:
        tl.store(
            scores_ptr + offs_m[:, None].to(tl.int64) * compact_c + offs_ci[None, :],
            tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32),
            mask=mask_m[:, None] & mask_ci[None, :],
        )
        return

    page_col = orig_c // lat_pp
    in_page = orig_c - page_col * lat_pp
    valid_pcol = mask_ci & (page_col < bt_width)
    phys_p = tl.load(
        mla_bt_row_ptr + tl.where(valid_pcol, page_col, 0),
        mask=valid_pcol,
        other=0,
    )
    valid_k = valid_pcol & (phys_p > 0)
    k_slot = tl.where(valid_k, phys_p.to(tl.int64) * lat_pp + in_page, 0)
    k_tile = tl.load(
        k_cache_ptr + k_slot[:, None] * 128 + offs_d[None, :],
        mask=valid_k[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    k_t = tl.trans(k_tile)

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for h in tl.static_range(4):
        q_h = tl.load(
            q_ptr + (offs_m[:, None].to(tl.int64) * 4 + h) * 128 + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w_h = (
            tl.load(w_ptr + offs_m.to(tl.int64) * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            * weight_scale
        )
        dot = tl.dot(q_h, k_t).to(tl.bfloat16).to(tl.float32)
        acc += tl.maximum(dot, 0.0) * w_h[:, None]

    valid_entry = (
        mask_m[:, None]
        & mask_ci[None, :]
        & (orig_c[None, :] < comp_len[:, None])
        & valid_k[None, :]
    )
    acc = tl.where(valid_entry, acc, 0.0)
    tl.store(
        scores_ptr + offs_m[:, None].to(tl.int64) * compact_c + offs_ci[None, :],
        acc,
        mask=mask_m[:, None] & mask_ci[None, :],
    )


def watched_sail_triton_kernels() -> list[tuple[str, object]]:
    return [
        ("sail_moe_gate_up", _mxfp4_moe_grouped_gate_up_kernel),
        ("sail_moe_down", _mxfp4_moe_grouped_down_kernel),
        ("sail_moe_combine", _moe_combine_pairs_and_shared_kernel),
        ("sail_sparse_attn_tp8", _triton_sparse_attn_tp8_kernel),
        ("sail_sparse_attn_fast", _triton_sparse_attn_fast_kernel),
        ("sail_sparse_attn_splitk", _triton_sparse_attn_splitk_stage1_kernel),
        ("sail_sparse_attn_splitk_fast", _triton_sparse_attn_splitk_fast_stage1_kernel),
        ("sail_indexer_paged_tc", _triton_indexer_paged_score_kernel),
        ("sail_indexer_paged_tc_compact", _triton_indexer_paged_score_compact_kernel),
    ]


def make_ozaki2_bf16(w_f32: torch.Tensor) -> torch.Tensor:
    """Split an FP32 `[N, K]` weight matrix into `[2 * N, K]` BF16 (`w_hi`, `w_lo`) for exact FP32 TC GEMM."""
    wf = w_f32.float()
    w_hi = wf.to(torch.bfloat16)
    w_lo = (wf - w_hi.float()).to(torch.bfloat16)
    return torch.cat([w_hi, w_lo], dim=0).contiguous()


# ---------------------------------------------------------------------------
# High-Level Operator Wrappers (Zero `.item()` / `.cpu()` / Host Sync)
# ---------------------------------------------------------------------------


def rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-20,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    y = torch.empty_like(x) if out is None else out
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_rmsnorm_bf16(x, weight, y, float(eps), stream_handle)
    return y


def act_quant_ue8m0(
    src: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    dst = src if out is None else out
    stream_handle = torch.cuda.current_stream(src.device).cuda_stream
    ext.launch_act_quant_ue8m0_bf16(src, dst, stream_handle)
    return dst


def inplace_act_quant_ue8m0(x: torch.Tensor) -> torch.Tensor:
    return act_quant_ue8m0(x, out=x)


def inplace_fp4_quant(
    x: torch.Tensor,
    *,
    block_size: int = 32,
    is_e4m3_scale: bool = False,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_inplace_fp4_quant_bf16(
        x, block_size, 1 if is_e4m3_scale else 0, stream_handle
    )
    return x


def apply_rope_inplace(
    x: torch.Tensor,
    cos_sin_table: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    rope_dim: int = 64,
    inverse: bool = False,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_rope_inplace_bf16(
        x,
        cos_sin_table,
        positions_i32,
        rope_dim,
        1 if inverse else 0,
        stream_handle,
    )
    return x


def mhc_mixes_sinkhorn(
    x: torch.Tensor,
    hc_fn_f32: torch.Tensor,
    hc_fn_bf16: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    raw_proj_buf: torch.Tensor | None = None,
    split_k_part_buf: torch.Tensor | None = None,
    split_k_counters_buf: torch.Tensor | None = None,
    hc_fn_ozaki_bf16: torch.Tensor | None = None,
    ozaki_proj_buf: torch.Tensor | None = None,
    split_k: int = 1,
    fused_max_rows: int = 16,
    backend: str = "legacy_2pass",
    norm_eps: float = 1.0e-20,
    hc_eps: float = 1.0e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    if backend == "vec_1pass_ozaki":
        # For large prefill (`rows > 256`), Tensor-Core Ozaki 2xBF16->FP32 beats SIMT even if
        # `fused_max_rows` was set to 4096 under legacy_2pass!
        vec_max_rows = min(fused_max_rows, 256)
        if rows <= vec_max_rows:
            eff_sk = split_k
            while eff_sk > 1 and rows * eff_sk > 512:
                eff_sk //= 2
            if (
                eff_sk > 1
                and (
                    split_k_part_buf is None
                    or split_k_part_buf.numel() < rows * eff_sk * 25
                    or split_k_counters_buf is None
                    or split_k_counters_buf.numel() < rows
                )
            ):
                eff_sk = 1
            dummy_part = pre_out if split_k_part_buf is None else split_k_part_buf
            dummy_cnt = (
                torch.zeros((max(1, rows),), dtype=torch.int32, device=x.device)
                if (split_k_counters_buf is None and eff_sk > 1)
                else (
                    split_k_counters_buf
                    if split_k_counters_buf is not None
                    else torch.empty((0,), dtype=torch.int32, device=x.device)
                )
            )
            ext.launch_mhc_vec_single_splitk_bf16(
                x,
                hc_fn_f32,
                hc_scale,
                hc_base,
                dummy_part,
                dummy_cnt,
                pre_out,
                post_out,
                comb_out,
                eff_sk,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
            return pre_out, post_out, comb_out

        if hc_fn_ozaki_bf16 is not None:
            oz_proj = (
                ozaki_proj_buf[:rows]
                if (ozaki_proj_buf is not None and ozaki_proj_buf.shape[0] >= rows)
                else torch.empty((rows, 48), dtype=torch.float32, device=x.device)
            )
            ext.launch_gemm_bf16_f32_nt(x.view(rows, -1), hc_fn_ozaki_bf16, oz_proj)
            ext.launch_mhc_sinkhorn_ozaki_vec(
                x,
                oz_proj,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
            return pre_out, post_out, comb_out

    if rows <= fused_max_rows:
        eff_sk = split_k
        while eff_sk > 1 and rows * eff_sk > 256:
            eff_sk //= 2
        if (
            eff_sk > 1
            and split_k_part_buf is not None
            and split_k_part_buf.numel() >= rows * eff_sk * 25
        ):
            ext.launch_mhc_fused_mixes_splitk_bf16(
                x,
                hc_fn_f32,
                hc_scale,
                hc_base,
                split_k_part_buf,
                pre_out,
                post_out,
                comb_out,
                eff_sk,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
        else:
            ext.launch_mhc_fused_mixes_bf16(
                x,
                hc_fn_f32,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
    else:
        x_flat = x.view(rows, -1)
        if raw_proj_buf is not None and raw_proj_buf.shape[0] >= rows:
            proj = raw_proj_buf[:rows]
            # Chunked FP32 projection (`<= 512` rows = `<= 40 MB` temporary) for exact FP32 parity
            for lo in range(0, rows, 512):
                hi = min(rows, lo + 512)
                torch.matmul(x_flat[lo:hi].float(), hc_fn_f32.t(), out=proj[lo:hi])
        else:
            proj = torch.matmul(x_flat, hc_fn_bf16.t()).float()
        ext.launch_mhc_sinkhorn_from_proj(
            x,
            proj,
            hc_scale,
            hc_base,
            pre_out,
            post_out,
            comb_out,
            float(norm_eps),
            float(hc_eps),
            sinkhorn_iters,
            stream_handle,
        )
    return pre_out, post_out, comb_out


def mhc_pre_rmsnorm(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    aux_out: torch.Tensor | None = None,
    norm_eps: float = 1.0e-20,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    dummy_aux = normed_out if aux_out is None else aux_out
    ext.launch_mhc_pre_rmsnorm_bf16(
        x,
        pre_mix,
        norm_weight,
        normed_out,
        dummy_aux,
        1 if aux_out is not None else 0,
        float(norm_eps),
        stream_handle,
    )
    return normed_out


def mhc_pre_rmsnorm_quant(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    quant_out: torch.Tensor,
    write_normed: bool = True,
    norm_eps: float = 1.0e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_mhc_pre_rmsnorm_quant_bf16(
        x,
        pre_mix,
        norm_weight,
        normed_out,
        quant_out,
        1 if write_normed else 0,
        float(norm_eps),
        stream_handle,
    )
    return normed_out, quant_out


def fused_qkv_a_epilogue(
    qkv_a: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    swa_write_slots: torch.Tensor,
    *,
    qr_unquant_out: torch.Tensor,
    qr_quant_out: torch.Tensor,
    kv_arena: torch.Tensor,
    layer_swa_base: int,
    rope_dim: int = 64,
    write_qr_unquant: bool = False,
    eps: float = 1.0e-20,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(qkv_a.device).cuda_stream
    ext.launch_fused_qkv_a_epilogue_bf16(
        qkv_a,
        q_norm_w,
        kv_norm_w,
        cos_sin,
        positions_i32,
        swa_write_slots,
        qr_unquant_out,
        qr_quant_out,
        kv_arena.view(-1, kv_arena.shape[-1]),
        rope_dim,
        1 if write_qr_unquant else 0,
        int(layer_swa_base),
        float(eps),
        stream_handle,
    )


def fused_q_idx_epilogue(
    q_and_idx: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    q_out: torch.Tensor,
    q_idx_out: torch.Tensor,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(q_and_idx.device).cuda_stream
    ext.launch_fused_q_idx_epilogue_bf16(
        q_and_idx, cos_sin, positions_i32, q_out, q_idx_out, stream_handle
    )


def fused_inv_rope_act_quant(
    attn_o: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    rope_dim: int = 64,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(attn_o.device).cuda_stream
    ext.launch_fused_inv_rope_act_quant_bf16(
        attn_o, cos_sin, positions_i32, rope_dim, stream_handle
    )
    return attn_o


def engram_gated_residual(
    h_stream: torch.Tensor,
    kv_proj: torch.Tensor,
    qk_prod_f32: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(h_stream.device).cuda_stream
    ext.launch_engram_gated_residual_bf16(
        h_stream, kv_proj, qk_prod_f32, float(norm_eps), stream_handle
    )
    return h_stream


def indexer_paged_score(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_cache: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    weight_scale: float,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(q_idx.device).cuda_stream
    ext.launch_indexer_paged_score_bf16(
        q_idx,
        w_idx,
        k_cache,
        mla_bt,
        row_seq_ids,
        positions_i32,
        scores_out,
        float(weight_scale),
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        stream_handle,
    )
    return scores_out


def indexer_topk512_slots(
    scores_red: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    shared_full_topk: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
    mla_arena_base: int,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    ext.launch_indexer_topk512_slots(
        scores_red,
        mla_bt,
        row_seq_ids,
        positions_i32,
        shared_full_topk,
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        int(mla_arena_base),
        stream_handle,
    )
    return shared_full_topk


def indexer_paged_score_tc(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_cache: torch.Tensor,
    mla_bt_row: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    weight_scale: float,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
) -> torch.Tensor:
    """Single-sequence AIU Tensor-Core paged Indexer scoring (`BLOCK_M=64, BLOCK_C=128, nw=8`)."""
    rows = int(q_idx.shape[0])
    if rows <= 0 or eff_max_c <= 0:
        return scores_out
    grid = (triton.cdiv(rows, 64), triton.cdiv(eff_max_c, 128))
    _triton_indexer_paged_score_kernel[grid](
        q_idx,
        w_idx,
        k_cache,
        mla_bt_row,
        positions_i32,
        scores_out,
        float(weight_scale),
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        rows,
        BLOCK_M=64,
        BLOCK_C=128,
        num_warps=8,
    )
    return scores_out


def indexer_candidate_blocks(
    scores_red: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    cand_blk_mask: torch.Tensor,
    compress_ratio: int,
    eff_max_c: int,
    block_size: int = 8,
    topk_blocks: int = 2048,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    ext.launch_indexer_candidate_blocks(
        scores_red,
        positions_i32,
        cand_blk_mask,
        int(compress_ratio),
        int(eff_max_c),
        int(block_size),
        int(topk_blocks),
        stream_handle,
    )
    return cand_blk_mask


def indexer_longctx_topk512_slots(
    scores_red: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    shared_full_topk: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
    mla_arena_base: int,
    cand_blk_mask: torch.Tensor | None = None,
    cand_block_size: int = 8,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    use_cand = 1 if cand_blk_mask is not None else 0
    mask_t = cand_blk_mask if cand_blk_mask is not None else positions_i32
    ext.launch_indexer_longctx_topk512_slots(
        scores_red,
        mask_t,
        mla_bt,
        row_seq_ids,
        positions_i32,
        shared_full_topk,
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        int(mla_arena_base),
        use_cand,
        int(cand_block_size),
        stream_handle,
    )
    return shared_full_topk


def mhc_post(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(sub_out.device).cuda_stream
    ext.launch_mhc_post_bf16(sub_out, residual, post_mix, comb_mix, out, stream_handle)
    return out


def compressor_cr2_fused(
    x_norm: torch.Tensor,
    *,
    wkv_gate_f32: torch.Tensor,
    wkv_gate_ozaki_bf16: torch.Tensor | None,
    use_ozaki: bool,
    kv_gate_f32_buf: torch.Tensor,
    ozaki_buf: torch.Tensor | None,
    comp_state: torch.Tensor,
    positions_i32: torch.Tensor,
    mla_write_pages: torch.Tensor,
    row_comp_slots: torch.Tensor,
    row_seq_ids: torch.Tensor,
    qsl_gpu: torch.Tensor,
    norm_weight: torch.Tensor,
    latent_out: torch.Tensor,
    group_pos_out: torch.Tensor,
    mla_in_page_slots_out: torch.Tensor,
    uniform_width: int,
    lat_pp: int,
    norm_eps: float = 1.0e-20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x_norm.shape[0]
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x_norm.device).cuda_stream
    if use_ozaki and wkv_gate_ozaki_bf16 is not None:
        oz_out = (
            ozaki_buf[:rows]
            if (ozaki_buf is not None and ozaki_buf.shape[0] >= rows)
            else torch.empty((rows, 2048), dtype=torch.float32, device=x_norm.device)
        )
        ext.launch_gemm_bf16_f32_nt(x_norm, wkv_gate_ozaki_bf16, oz_out)
        proj_buf = oz_out
        is_ozaki2 = 1
    else:
        kv_g = kv_gate_f32_buf[:rows]
        torch.matmul(x_norm.float(), wkv_gate_f32.t(), out=kv_g)
        proj_buf = kv_g
        is_ozaki2 = 0
    ext.launch_compressor_cr2_fused(
        proj_buf,
        is_ozaki2,
        comp_state,
        positions_i32,
        mla_write_pages,
        row_comp_slots,
        row_seq_ids,
        qsl_gpu,
        norm_weight,
        latent_out,
        group_pos_out,
        mla_in_page_slots_out,
        int(uniform_width),
        int(lat_pp),
        float(norm_eps),
        stream_handle,
    )
    return latent_out, group_pos_out, mla_in_page_slots_out


def dspark_verify_prep(
    out_top2_tokens: torch.Tensor,
    verify_token_ids: torch.Tensor,
    verify_positions: torch.Tensor,
    verify_swa_slots: torch.Tensor,
    seq_meta: torch.Tensor,
    *,
    out_acc_lens: torch.Tensor,
    ctx_swa_slots: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_positions: torch.Tensor,
    draft_last_ctx_pos: torch.Tensor,
    b: int,
    width: int,
    k: int,
    noise_token_id: int,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(out_top2_tokens.device).cuda_stream
    ext.launch_dspark_sail_verify_prep(
        out_top2_tokens,
        verify_token_ids,
        verify_positions,
        verify_swa_slots,
        seq_meta,
        out_acc_lens,
        ctx_swa_slots,
        draft_tokens,
        draft_positions,
        draft_last_ctx_pos,
        int(b),
        int(width),
        int(k),
        int(noise_token_id),
        stream_handle,
    )


def fused_mtp_ctx_kv_epilogue(
    kv_in: torch.Tensor,
    kv_norm_w: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    ctx_swa_slots: torch.Tensor,
    *,
    kv_arena: torch.Tensor,
    layer_swa_base: int,
    rope_dim: int = 64,
    eps: float = 1.0e-20,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(kv_in.device).cuda_stream
    ext.launch_fused_mtp_ctx_kv_epilogue_bf16(
        kv_in,
        kv_norm_w,
        cos_sin,
        positions_i32,
        ctx_swa_slots,
        kv_arena.view(-1, kv_arena.shape[-1]),
        int(rope_dim),
        int(layer_swa_base),
        float(eps),
        stream_handle,
    )


_DEQ_W_FALLBACK_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_dequant_acblas_scratch(
    dev: torch.device,
    chunk_t: int,
    max_bm: int,
    inter_per_rank: int,
    hidden_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = dev.index or 0
    cached = _DEQ_W_FALLBACK_CACHE.get(key)
    req_w = chunk_t * (2 * inter_per_rank) * hidden_dim
    req_a = chunk_t * max_bm * hidden_dim
    req_gu = chunk_t * max_bm * (2 * inter_per_rank)
    req_i = chunk_t * max_bm * inter_per_rank
    if (
        cached is None
        or cached[0].numel() < req_w
        or cached[1].numel() < req_a
        or cached[2].numel() < req_gu
        or cached[3].numel() < req_i
    ):
        cached = (
            torch.zeros((req_w,), dtype=torch.bfloat16, device=dev),
            torch.zeros((req_a,), dtype=torch.bfloat16, device=dev),
            torch.zeros((req_gu,), dtype=torch.float32, device=dev),
            torch.zeros((req_i,), dtype=torch.bfloat16, device=dev),
        )
        _DEQ_W_FALLBACK_CACHE[key] = cached
    return cached


def dsv41_moe_tp8_forward(
    x: torch.Tensor,
    *,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    shared_w13_bf16: torch.Tensor,
    shared_w2_bf16: torch.Tensor,
    experts_w13_packed: torch.Tensor,
    experts_w13_scale: torch.Tensor,
    experts_w2_packed: torch.Tensor,
    experts_w2_scale: torch.Tensor,
    top_k: int,
    route_scale: float,
    swiglu_limit: float,
    router_logits_buf: torch.Tensor,
    topk_weights_buf: torch.Tensor,
    topk_ids_buf: torch.Tensor,
    shared_gu_buf: torch.Tensor,
    shared_out_buf: torch.Tensor,
    moe_inter_buf: torch.Tensor,
    sorted_pair_ids_buf: torch.Tensor,
    expert_ids_per_tile_buf: torch.Tensor,
    num_valid_tiles_buf: torch.Tensor,
    pair_out_buf: torch.Tensor,
    moe_out_buf: torch.Tensor,
    act_quant_x_buf: torch.Tensor | None = None,
    x_quant_precomputed: torch.Tensor | None = None,
    deq_w_buf: torch.Tensor | None = None,
    tile_a_buf: torch.Tensor | None = None,
    tile_gu_buf: torch.Tensor | None = None,
    tile_inter_buf: torch.Tensor | None = None,
    gate_weight_ozaki_bf16: torch.Tensor | None = None,
    router_ozaki_buf: torch.Tensor | None = None,
    router_mode: str = "fp32",
    gemv_max_rows: int = 16,
    gemv_threads: int = 256,
    block_m: int = 32,
    num_warps: int = 4,
    prefill_backend: str = "triton_grouped",
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """TP=8 routed MXFP4 + shared BF16 MoE forward (returns unreduced local BF16 sum)."""
    rows, hidden_dim = x.shape
    num_experts = gate_weight.shape[0]
    inter_per_rank = shared_w2_bf16.shape[1]
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream

    # 1. Router logits (`fp32` exact or `ozaki_bf16` / `ozaki_fast_fp4` 2xBF16->FP32 Tensor Core) + Top-K
    fast_fp4 = router_mode == "ozaki_fast_fp4"
    use_ozaki_rtr = router_mode in ("ozaki_bf16", "ozaki_fast_fp4")
    if use_ozaki_rtr and gate_weight_ozaki_bf16 is not None:
        r_logits = (
            router_ozaki_buf.view(-1)[: rows * 2 * num_experts].view(rows, 2 * num_experts)
            if (router_ozaki_buf is not None and router_ozaki_buf.numel() >= rows * 2 * num_experts)
            else torch.empty((rows, 2 * num_experts), dtype=torch.float32, device=x.device)
        )
        ext.launch_gemm_bf16_f32_nt(x, gate_weight_ozaki_bf16, r_logits)
    else:
        r_logits = router_logits_buf.view(-1)[: rows * num_experts].view(rows, num_experts)
        torch.matmul(x.float(), gate_weight.t(), out=r_logits)
    t_weights = topk_weights_buf.view(-1)[: rows * top_k].view(rows, top_k)
    t_ids = topk_ids_buf.view(-1)[: rows * top_k].view(rows, top_k)
    if gate_bias_vl is not None and is_image_mask is not None:
        raw_logits = (
            r_logits[:, :num_experts] + r_logits[:, num_experts:]
            if r_logits.shape[1] == 2 * num_experts
            else r_logits
        )
        scores = torch.sqrt(torch.nn.functional.softplus(raw_logits.float()).clamp_min(0.0))
        row_bias = torch.where(
            is_image_mask[:rows].unsqueeze(1),
            gate_bias_vl.unsqueeze(0),
            gate_bias.unsqueeze(0),
        )
        _, top_idx = torch.topk(scores + row_bias, k=top_k, dim=-1, sorted=False)
        top_w = scores.gather(1, top_idx)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)) * float(route_scale)
        t_ids.copy_(top_idx.to(torch.int32))
        t_weights.copy_(top_w.to(torch.float32))
    else:
        ext.launch_dsv41_router_topk(
            r_logits, gate_bias, t_weights, t_ids, top_k, float(route_scale), stream_handle
        )

    do_ue8m0 = act_quant_x_buf is not None or x_quant_precomputed is not None
    if x_quant_precomputed is not None:
        x_in = x_quant_precomputed[:rows]
    elif act_quant_x_buf is not None:
        x_in = act_quant_ue8m0(x, out=act_quant_x_buf[:rows])
    else:
        x_in = x

    # 2. Shared expert (`[rows, 5120] -> [rows, 2 * 288] -> fused clamped SwiGLU + UE8M0 -> [rows, 5120]`)
    sh_gu = shared_gu_buf[:rows]
    torch.matmul(x_in, shared_w13_bf16.t(), out=sh_gu)
    sh_act = moe_inter_buf.view(-1)[: rows * inter_per_rank].view(rows, inter_per_rank)
    ext.launch_shared_swiglu_quant_bf16(
        sh_gu,
        sh_act,
        float(swiglu_limit),
        1 if do_ue8m0 else 0,
        stream_handle,
    )
    sh_out = shared_out_buf[:rows]
    torch.matmul(sh_act, shared_w2_bf16.t(), out=sh_out)

    # 3. Routed MXFP4 experts
    out = moe_out_buf[:rows]
    num_pairs = rows * top_k
    inter = moe_inter_buf[:num_pairs]
    gemv_thr_arg = -gemv_threads if fast_fp4 else gemv_threads
    if rows <= gemv_max_rows:
        ext.launch_mxfp4_moe_gemv_gate_up(
            x_in,
            experts_w13_packed,
            experts_w13_scale,
            t_ids,
            t_weights,
            inter,
            float(swiglu_limit),
            gemv_thr_arg,
            stream_handle,
        )
        if do_ue8m0:
            inplace_act_quant_ue8m0(inter)
        ext.launch_mxfp4_moe_gemv_down_combine(
            inter,
            experts_w2_packed,
            experts_w2_scale,
            t_ids,
            sh_out,
            out,
            top_k,
            gemv_thr_arg,
            stream_handle,
        )
    elif prefill_backend in ("dequant_acblas", "dequant_acblas_exact") and (
        not torch.cuda.is_current_stream_capturing() or deq_w_buf is not None
    ):
        is_exact = prefill_backend == "dequant_acblas_exact"
        if is_exact and rows >= 4096:
            eff_bm = 128
        else:
            eff_bm = 64 if rows >= 1024 else (32 if rows >= 256 else block_m)
        max_tiles = (num_pairs + eff_bm - 1) // eff_bm + num_experts
        ext.launch_moe_align_block_size(
            t_ids.view(-1),
            sorted_pair_ids_buf[: max_tiles * eff_bm],
            expert_ids_per_tile_buf[:max_tiles],
            num_valid_tiles_buf,
            num_experts,
            eff_bm,
            stream_handle,
        )
        upper_tiles = min(
            max_tiles,
            min(num_experts, num_pairs) + max(0, num_pairs - num_experts) // eff_bm,
        )
        if is_exact and not torch.cuda.is_current_stream_capturing() and rows >= 512:
            eff_tiles = min(upper_tiles, int(num_valid_tiles_buf[0].item()))
        else:
            eff_tiles = upper_tiles
        chunk_t = 128 if (is_exact and eff_bm <= 64 and rows >= 1024) else 64
        w13_rows = 2 * inter_per_rank
        need_a = chunk_t * eff_bm * hidden_dim
        need_gu = chunk_t * eff_bm * w13_rows
        need_i = chunk_t * eff_bm * inter_per_rank
        if (
            deq_w_buf is None
            or tile_a_buf is None
            or tile_a_buf.numel() < need_a
            or tile_gu_buf is None
            or tile_gu_buf.dtype != torch.float32
            or tile_gu_buf.numel() < need_gu
            or tile_inter_buf is None
            or tile_inter_buf.numel() < need_i
        ):
            deq_w_buf, tile_a_buf, tile_gu_buf, tile_inter_buf = _get_dequant_acblas_scratch(
                x.device, chunk_t, max(64, eff_bm), inter_per_rank, hidden_dim
            )
        p_out = pair_out_buf[:num_pairs]
        for t_off in range(0, eff_tiles, chunk_t):
            ct = min(chunk_t, eff_tiles - t_off)
            deq_ct_arg = ct
            ta_v = tile_a_buf.view(-1)[: ct * eff_bm * hidden_dim].view(ct, eff_bm, hidden_dim)
            dw13_v = deq_w_buf.view(-1)[: ct * w13_rows * hidden_dim].view(
                ct, w13_rows, hidden_dim
            )
            tgu_v = tile_gu_buf.view(-1)[: ct * eff_bm * w13_rows].view(ct, eff_bm, w13_rows)
            ti_v = tile_inter_buf.view(-1)[: ct * eff_bm * inter_per_rank].view(
                ct, eff_bm, inter_per_rank
            )
            dw2_v = deq_w_buf.view(-1)[: ct * hidden_dim * inter_per_rank].view(
                ct, hidden_dim, inter_per_rank
            )

            ext.launch_moe_gather_tile_inputs_bf16(
                x_in,
                sorted_pair_ids_buf,
                num_valid_tiles_buf,
                ta_v,
                t_off,
                ct,
                eff_bm,
                top_k,
                stream_handle,
            )
            ext.launch_dequant_mxfp4_tiles_bf16(
                experts_w13_packed,
                experts_w13_scale,
                expert_ids_per_tile_buf,
                num_valid_tiles_buf,
                dw13_v,
                t_off,
                deq_ct_arg,
                stream_handle,
            )
            ext.launch_bmm_bf16_f32_nt(ta_v, dw13_v, tgu_v)
            ext.launch_moe_tile_swiglu_quant_bf16(
                tgu_v,
                sorted_pair_ids_buf,
                num_valid_tiles_buf,
                t_weights.view(-1),
                ti_v,
                t_off,
                ct,
                eff_bm,
                float(swiglu_limit),
                1 if do_ue8m0 else 0,
                stream_handle,
            )
            ext.launch_dequant_mxfp4_tiles_bf16(
                experts_w2_packed,
                experts_w2_scale,
                expert_ids_per_tile_buf,
                num_valid_tiles_buf,
                dw2_v,
                t_off,
                deq_ct_arg,
                stream_handle,
            )
            torch.bmm(ti_v, dw2_v.transpose(1, 2), out=ta_v)
            ext.launch_moe_scatter_tile_outputs_bf16(
                ta_v,
                sorted_pair_ids_buf,
                num_valid_tiles_buf,
                p_out,
                t_off,
                ct,
                eff_bm,
                stream_handle,
            )
        ext.launch_moe_combine_pairs_shared_bf16(
            p_out, sh_out, out, top_k, stream_handle
        )
    else:
        max_tiles = (num_pairs + block_m - 1) // block_m + num_experts
        ext.launch_moe_align_block_size(
            t_ids.view(-1),
            sorted_pair_ids_buf[: max_tiles * block_m],
            expert_ids_per_tile_buf[:max_tiles],
            num_valid_tiles_buf,
            num_experts,
            block_m,
            stream_handle,
        )
        block_n_gu = 64
        _mxfp4_moe_grouped_gate_up_kernel[
            (max_tiles, triton.cdiv(inter_per_rank, block_n_gu))
        ](
            x_in,
            experts_w13_packed,
            experts_w13_scale,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            t_weights.view(-1),
            inter,
            top_k=top_k,
            hidden_dim=hidden_dim,
            inter_per_rank=inter_per_rank,
            swiglu_limit=float(swiglu_limit),
            BLOCK_M=block_m,
            BLOCK_N=block_n_gu,
            num_warps=num_warps,
        )
        if do_ue8m0:
            inplace_act_quant_ue8m0(inter)
        block_n_dn = 64
        p_out = pair_out_buf[:num_pairs]
        _mxfp4_moe_grouped_down_kernel[
            (max_tiles, triton.cdiv(hidden_dim, block_n_dn))
        ](
            inter,
            experts_w2_packed,
            experts_w2_scale,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            p_out,
            hidden_dim=hidden_dim,
            inter_per_rank=inter_per_rank,
            BLOCK_M=block_m,
            BLOCK_N=block_n_dn,
            num_warps=num_warps,
        )
        _moe_combine_pairs_and_shared_kernel[(rows, triton.cdiv(hidden_dim, 256))](
            p_out,
            sh_out,
            out,
            top_k=top_k,
            hidden_dim=hidden_dim,
            BLOCK_D=256,
            num_warps=4,
        )
    return out


def sparse_attn_tp8_forward(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    out: torch.Tensor,
    partial_acc: torch.Tensor,
    partial_m: torch.Tensor,
    partial_l: torch.Tensor,
    q_pad64_buf: torch.Tensor | None = None,
    sm_scale: float,
    backend: str = "auto",
) -> torch.Tensor:
    """Execute paged sparse MQA (`q: [M, 8, 512]`, `kv_arena: [S_tot, 1, 512]`, `topk_idxs: [M, K]`)."""
    rows = q.shape[0]
    max_topk = topk_idxs.shape[1]
    eff_backend = backend
    if eff_backend == "auto":
        # HGGC Split-K MQA (`8` heads native) for decode/verify (`rows <= 32`);
        # FlashMLA AIU Tensor-Core (`topk % 128 == 0`) or Triton TP8 for large prefill (`rows > 32`).
        if rows <= 32:
            eff_backend = "hggc_tp8"
        elif is_flash_mla_available() and (max_topk % 128 == 0):
            eff_backend = "flash_mla"
        else:
            eff_backend = "triton_tp8"

    if (
        eff_backend == "flash_mla"
        and is_flash_mla_available()
        and (max_topk % 128 == 0)
        and not torch.cuda.is_current_stream_capturing()
    ):
        from flash_mla import flash_mla_sparse_fwd

        if q_pad64_buf is not None and q_pad64_buf.shape[0] >= rows:
            q_pad = q_pad64_buf[:rows]
            q_pad[:, :8, :].copy_(q)
            q_pad[:, 8:, :].zero_()
        else:
            q_pad = torch.zeros((rows, 64, 512), dtype=torch.bfloat16, device=q.device)
            q_pad[:, :8, :] = q
        out_pad, _max_logits, lse = flash_mla_sparse_fwd(
            q_pad, kv_arena, topk_idxs.unsqueeze(1), float(sm_scale), d_v=512
        )
        lse_nat = lse[:, :8].float() * math.log(2.0)
        scale_sink = torch.where(
            torch.isfinite(lse_nat),
            torch.sigmoid(lse_nat - attn_sink.view(1, 8)),
            torch.zeros_like(lse_nat),
        )
        out.copy_((out_pad[:, :8, :].float() * scale_sink.unsqueeze(-1)).to(torch.bfloat16))
        return out

    if eff_backend in ("triton_splitk", "triton_splitk_fast"):
        use_fast = eff_backend == "triton_splitk_fast"
        if rows <= 32 and max_topk >= 256:
            sk = 8 if rows <= 8 else 4
            if (
                partial_acc.shape[0] >= rows * sk * 8
                and partial_m.numel() >= rows * sk * 8
                and partial_l.numel() >= rows * sk * 8
            ):
                ext = get_sail_ops_extension()
                stream_handle = torch.cuda.current_stream(q.device).cuda_stream
                stage1_kernel = (
                    _triton_sparse_attn_splitk_fast_stage1_kernel
                    if use_fast
                    else _triton_sparse_attn_splitk_stage1_kernel
                )
                stage1_kernel[(rows, sk)](
                    q,
                    kv_arena,
                    topk_idxs,
                    partial_acc,
                    partial_m,
                    partial_l,
                    max_topk,
                    sk,
                    float(sm_scale),
                    BLOCK_K=64,
                    num_warps=4,
                )
                ext.launch_sparse_attn_tp8_reduce(
                    partial_acc,
                    partial_m,
                    partial_l,
                    attn_sink,
                    out,
                    sk,
                    stream_handle,
                )
                return out
        fallback_kernel = (
            _triton_sparse_attn_fast_kernel if use_fast else _triton_sparse_attn_tp8_kernel
        )
        fallback_kernel[(rows,)](
            q,
            kv_arena,
            attn_sink,
            topk_idxs,
            out,
            max_topk,
            float(sm_scale),
            BLOCK_K=64,
            num_warps=4,
        )
        return out

    if eff_backend == "triton_tp8":
        _triton_sparse_attn_tp8_kernel[(rows,)](
            q,
            kv_arena,
            attn_sink,
            topk_idxs,
            out,
            max_topk,
            float(sm_scale),
            BLOCK_K=64,
            num_warps=4,
        )
        return out

    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(q.device).cuda_stream
    ext.launch_sparse_attn_tp8_bf16(
        q,
        kv_arena,
        attn_sink,
        topk_idxs,
        partial_acc,
        partial_m,
        partial_l,
        out,
        float(sm_scale),
        stream_handle,
    )
    return out


def fused_qr_norm_quant(
    qr_inout: torch.Tensor,
    q_norm_weight: torch.Tensor,
    *,
    qr_quant_out: torch.Tensor,
    write_unquant: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(qr_inout.device).cuda_stream
    ext.launch_fused_qr_norm_quant_bf16(
        qr_inout,
        q_norm_weight,
        qr_quant_out,
        1 if write_unquant else 0,
        float(eps),
        stream_handle,
    )
    return qr_quant_out


def fused_kv_norm_rope_quant_store(
    wkv_in: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    swa_write_slots: torch.Tensor,
    *,
    kv_arena: torch.Tensor,
    layer_swa_base: int,
    rope_dim: int = 64,
    eps: float = 1e-6,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(wkv_in.device).cuda_stream
    ext.launch_fused_kv_norm_rope_quant_store_bf16(
        wkv_in,
        kv_norm_weight,
        cos_sin,
        positions,
        swa_write_slots,
        kv_arena,
        int(rope_dim),
        int(layer_swa_base),
        float(eps),
        stream_handle,
    )


def fill_layer_swa_topk(
    base_swa_win_slots: torch.Tensor,
    out_topk: torch.Tensor,
    *,
    layer_swa_base: int,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(base_swa_win_slots.device).cuda_stream
    ext.launch_fill_layer_swa_topk_i32(
        base_swa_win_slots,
        out_topk,
        int(layer_swa_base),
        stream_handle,
    )


def cand_mask_tile_union_compact(
    cand_blk_mask: torch.Tensor,
    *,
    active_blk_ids_out: torch.Tensor,
    num_active_blks_out: torch.Tensor,
    num_blk: int,
) -> int:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(cand_blk_mask.device).cuda_stream
    ext.launch_cand_mask_tile_union_compact(
        cand_blk_mask,
        active_blk_ids_out,
        num_active_blks_out,
        int(num_blk),
        stream_handle,
    )
    return int(num_active_blks_out[0].item())


def indexer_paged_score_tc_compact(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_cache: torch.Tensor,
    mla_bt_row: torch.Tensor,
    active_blk_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    weight_scale: float,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    compact_c: int,
    cand_block_size: int = 8,
) -> torch.Tensor:
    rows = int(q_idx.shape[0])
    if rows <= 0 or compact_c <= 0:
        return scores_out
    block_m = 64
    block_c = 64
    grid = (triton.cdiv(rows, block_m), triton.cdiv(compact_c, block_c))
    _triton_indexer_paged_score_compact_kernel[grid](
        q_idx,
        w_idx,
        k_cache,
        mla_bt_row,
        active_blk_ids,
        positions,
        scores_out,
        float(weight_scale),
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(compact_c),
        int(cand_block_size),
        rows,
        BLOCK_M=block_m,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return scores_out


def indexer_longctx_topk512_compact_slots(
    scores_red: torch.Tensor,
    cand_blk_mask: torch.Tensor,
    active_blk_ids: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    shared_full_topk: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    compact_c: int,
    mla_arena_base: int,
    cand_block_size: int = 8,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    ext.launch_indexer_longctx_topk512_compact_slots(
        scores_red,
        cand_blk_mask,
        active_blk_ids,
        mla_bt,
        row_seq_ids,
        positions,
        shared_full_topk,
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(compact_c),
        int(mla_arena_base),
        int(cand_block_size),
        stream_handle,
    )
