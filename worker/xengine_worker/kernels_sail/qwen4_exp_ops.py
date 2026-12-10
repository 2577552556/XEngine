# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SAIL / PPU-ZW810E Triton & PyTorch kernels for Qwen3.8-Flash-Next (`qwen4_exp`).

Covers:
- Zero-centered RMSNorm & grouped zero-centered RMSNorm (`1.0 + weight`)
- Gated Residual (Hyper-Connections) pre-mix and post-injection
- Gated DeltaNet (`linear_attention`, 2 K-heads / 6 V-heads per TP=8 rank,
  head_dim=128, conv_k=4, sigmoid output gate)
- Per-Layer Embedding (PLE) dilated depthwise conv1d (`k=4, dilation=3, state_len=9`)
- Qwen Sparse Attention (QSA): partial RoPE (rotary_dim=64), paged GQA (3 Q / 1 KV
  per TP=8 rank, head_dim=256), sigmoid output gate, and block-4 top-512 QSA indexer
- BF16 512-expert Top-10 MoE + sigmoid-gated shared expert (`inter_local=80` at TP=8)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)
_INV_SQRT_256 = 1.0 / math.sqrt(256.0)
_INV_SQRT_2560 = 1.0 / math.sqrt(2560.0)

_SAIL_MOE_EP_ALIGN_FN = None
_SAIL_MOE_EP_ALIGN_PROBED = False


def _get_sail_moe_ep_align_fn():
    global _SAIL_MOE_EP_ALIGN_FN, _SAIL_MOE_EP_ALIGN_PROBED
    if not _SAIL_MOE_EP_ALIGN_PROBED:
        _SAIL_MOE_EP_ALIGN_PROBED = True
        try:
            from xengine_worker.kernels_sail.ppu_collectives import get_sail_ops_extension

            ext = get_sail_ops_extension()
            _SAIL_MOE_EP_ALIGN_FN = getattr(ext, "launch_moe_ep_align_block_size", None)
        except Exception:
            _SAIL_MOE_EP_ALIGN_FN = None
    return _SAIL_MOE_EP_ALIGN_FN


# ---------------------------------------------------------------------------
# 1. Zero-centered RMSNorm (`(x * rsqrt(mean(x^2) + eps)) * (1.0 + w)`)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_group_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    eps,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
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
    tl.store(out_ptr + row_off, y.to(tl.bfloat16), mask=mask)


def group_zero_centered_rmsnorm(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    group_size: int,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, total_d = x.shape
    n_groups = total_d // group_size
    if out is None:
        out = torch.empty_like(x)
    block_d = triton.next_power_of_2(group_size)
    _qwen4_group_rmsnorm_kernel[(rows, n_groups)](
        x,
        w,
        out,
        eps,
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Gated Residual (Hyper-Connections, hc_count=4, hidden_size=2560)
# ---------------------------------------------------------------------------


@triton.jit
def _gated_residual_mix_mean_kernel(
    mix_raw_ptr,
    normed_ptr,
    mixed_out_ptr,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    base = row * (HC_COUNT * HIDDEN)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(0, HC_COUNT):
        m = tl.load(mix_raw_ptr + base + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        n = tl.load(normed_ptr + base + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(m) * n
    acc = acc * (1.0 / HC_COUNT)
    tl.store(mixed_out_ptr + row * HIDDEN + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_hc_up_mix_gemv_kernel(
    mix_low_ptr,
    w_up_ptr,
    normed_ptr,
    out_ptr,
    HC_COUNT: tl.constexpr,
    LR: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    ml_base = mix_low_ptr + row * LR
    norm_base = normed_ptr + row * (HC_COUNT * HIDDEN)

    mixed_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(0, HC_COUNT):
        mr = tl.zeros([BLOCK_H], dtype=tl.float32)
        w_s_base = w_up_ptr + (s * HIDDEN + h_offs[:, None]) * LR
        for k0 in tl.static_range(0, LR, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            ml = tl.load(ml_base + k_offs).to(tl.float32)
            w = tl.load(w_s_base + k_offs[None, :]).to(tl.float32)
            mr += tl.sum(w * ml[None, :], axis=1)
        n = tl.load(norm_base + s * HIDDEN + h_offs).to(tl.float32)
        mixed_acc += tl.sigmoid(mr) * n

    tl.store(out_ptr + row * HIDDEN + h_offs, (mixed_acc * (1.0 / HC_COUNT)).to(tl.bfloat16))


def gated_residual_up_mix_mean(
    mix_low: torch.Tensor,
    w_up: torch.Tensor,
    normed: torch.Tensor,
    *,
    hc_count: int = 4,
    hidden: int = 2560,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused `sigmoid(mix_low @ w_up^T) * normed` mean for small-batch decode (`rows <= 4`)."""
    rows, lr = mix_low.shape
    if out is None:
        out = torch.empty((rows, hidden), dtype=mix_low.dtype, device=mix_low.device)
    block_h = 32
    _qwen4_hc_up_mix_gemv_kernel[(rows, hidden // block_h)](
        mix_low,
        w_up,
        normed,
        out,
        HC_COUNT=hc_count,
        LR=lr,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        BLOCK_K=64,
        num_warps=4,
    )
    return out


def gated_residual_mix_mean(
    mix_raw: torch.Tensor,
    normed: torch.Tensor,
    *,
    hc_count: int = 4,
    hidden: int = 2560,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows = mix_raw.shape[0]
    if out is None:
        out = torch.empty((rows, hidden), dtype=mix_raw.dtype, device=mix_raw.device)
    block_h = 256
    _gated_residual_mix_mean_kernel[(rows, triton.cdiv(hidden, block_h))](
        mix_raw,
        normed,
        out,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _gated_residual_inject_kernel(
    hyper_in_ptr,
    sub_out_ptr,
    inj_w_ptr,
    hyper_out_ptr,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    sub = tl.load(sub_out_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    base_hyper = row * (HC_COUNT * HIDDEN)
    for s in tl.static_range(0, HC_COUNT):
        w = tl.load(inj_w_ptr + row * HC_COUNT + s).to(tl.float32)
        h_in = tl.load(hyper_in_ptr + base_hyper + s * HIDDEN + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            hyper_out_ptr + base_hyper + s * HIDDEN + offs,
            (h_in + sub * w).to(tl.bfloat16),
            mask=mask,
        )


@triton.jit
def _qwen4_hc_down_act_kernel(
    down_inj_ptr,
    mix_low_ptr,
    inj_out_ptr,
    stride_in_row,
    LR: tl.constexpr,
    HC_COUNT: tl.constexpr,
    INV_HC: tl.constexpr,
    BLOCK_LR: tl.constexpr,
    HAS_INJECT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = down_inj_ptr + row * stride_in_row
    offs = tl.arange(0, BLOCK_LR)
    mask = offs < LR
    x = tl.load(in_base + offs, mask=mask, other=0.0).to(tl.float32) * INV_HC
    y = x * tl.sigmoid(x)
    tl.store(mix_low_ptr + row * LR + offs, y.to(tl.bfloat16), mask=mask)
    if HAS_INJECT:
        s_offs = tl.arange(0, HC_COUNT)
        w = tl.load(in_base + LR + s_offs).to(tl.float32) * INV_HC
        inj = 2.0 * tl.sigmoid(w)
        tl.store(inj_out_ptr + row * HC_COUNT + s_offs, inj.to(tl.bfloat16))


def gated_residual_down_act(
    down_inj: torch.Tensor,
    *,
    hc_lowrank: int = 320,
    hc_count: int = 4,
    has_inject: bool = True,
    mix_low_out: torch.Tensor | None = None,
    inj_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused `silu(down_inj[:, :lr] / hc_count)` + `2*sigmoid(down_inj[:, lr:] / hc_count)`."""
    rows = down_inj.shape[0]
    mix_low = (
        torch.empty((rows, hc_lowrank), dtype=down_inj.dtype, device=down_inj.device)
        if mix_low_out is None
        else mix_low_out[:rows]
    )
    if has_inject:
        inj = (
            torch.empty((rows, hc_count), dtype=down_inj.dtype, device=down_inj.device)
            if inj_out is None
            else inj_out[:rows]
        )
    else:
        inj = mix_low  # dummy pointer, never accessed when HAS_INJECT=False
    _qwen4_hc_down_act_kernel[(rows,)](
        down_inj,
        mix_low,
        inj,
        down_inj.stride(0),
        LR=hc_lowrank,
        HC_COUNT=hc_count,
        INV_HC=1.0 / float(hc_count),
        BLOCK_LR=triton.next_power_of_2(hc_lowrank),
        HAS_INJECT=has_inject,
        num_warps=4,
    )
    return mix_low, (inj if has_inject else None)


@triton.jit
def _qwen4_inject_and_group_rmsnorm_kernel(
    hyper_ptr,
    sub_out_ptr,
    inj_w_ptr,
    norm_w_ptr,
    normed_out_ptr,
    eps,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HIDDEN
    h_off = row * (HC_COUNT * HIDDEN) + s * HIDDEN + offs
    h_in = tl.load(hyper_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
    sub = tl.load(sub_out_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    w_inj = tl.load(inj_w_ptr + row * HC_COUNT + s).to(tl.float32)
    h_new_bf16 = (h_in + sub * w_inj).to(tl.bfloat16)
    tl.store(hyper_ptr + h_off, h_new_bf16, mask=mask)

    x = h_new_bf16.to(tl.float32)
    w_norm = tl.load(norm_w_ptr + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / HIDDEN) + eps)
    y = x * inv_rms * (1.0 + w_norm)
    tl.store(normed_out_ptr + h_off, y.to(tl.bfloat16), mask=mask)


def gated_residual_inject_and_rmsnorm(
    hyper_in: torch.Tensor,
    sub_out: torch.Tensor,
    inj_weights: torch.Tensor,
    next_norm_w: torch.Tensor,
    *,
    eps: float = 1e-6,
    normed_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused in-place `gated_residual_inject` + next-block `group_zero_centered_rmsnorm`."""
    rows, hidden = sub_out.shape
    hc_count = inj_weights.shape[1]
    if normed_out is None:
        normed_out = torch.empty_like(hyper_in)
    block_d = triton.next_power_of_2(hidden)
    _qwen4_inject_and_group_rmsnorm_kernel[(rows, hc_count)](
        hyper_in,
        sub_out,
        inj_weights,
        next_norm_w,
        normed_out,
        eps,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return hyper_in, normed_out


def gated_residual_inject(
    hyper_in: torch.Tensor,
    sub_out: torch.Tensor,
    inj_weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, hidden = sub_out.shape
    hc_count = inj_weights.shape[1]
    if out is None:
        out = hyper_in
    block_h = 256
    _gated_residual_inject_kernel[(rows, triton.cdiv(hidden, block_h))](
        hyper_in,
        sub_out,
        inj_weights,
        out,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Gated DeltaNet (`linear_attention`, 2 K-heads / 6 V-heads per TP=8 rank)
#    qkv_conv: [T, 1280] = Q(256) | K(256) | V(768)
#    qkvzba:   [T, 2060] = QKV(1280) | Z(768) | B(6) | A(6)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_causal_conv1d_decode_kernel(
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
def _qwen4_causal_conv1d_prefill_varlen_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    aux_save_conv_state_ptr,
    aux_save_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
    HAS_AUX_SAVE_STATES: tl.constexpr = False,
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
        if HAS_AUX_SAVE_STATES:
            aux_slot = tl.load(aux_save_slot_ids_ptr + row).to(tl.int64)
            if aux_slot >= 0:
                aux_base = aux_save_conv_state_ptr + aux_slot * stride_state_slot + c * 3
                tl.store(aux_base + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(aux_base + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(aux_base + 2, s2.to(tl.bfloat16), mask=mask)

    tl.store(state_base + 0, s0.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 1, s1.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 2, s2.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_causal_conv1d_prefill_tiled_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-read sliding-window 2D-parallel 4-tap causal conv1d + SiLU.

    Reads pre-chunk ``conv_state`` read-only for ``t_blk == 0`` (and the 3
    preceding in-chunk rows for ``t_blk > 0``) so all token tiles execute in
    parallel with zero race conditions while loading each input row once
    instead of 4x. ``_qwen4_causal_conv1d_state_update_kernel`` commits the
    final 3 tokens to ``conv_state`` afterward.
    """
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
        s0 = tl.load(qkvzba_ptr + (r_prev - 3) * stride_in_row + c, mask=c_mask, other=0.0).to(
            tl.float32
        )
        s1 = tl.load(qkvzba_ptr + (r_prev - 2) * stride_in_row + c, mask=c_mask, other=0.0).to(
            tl.float32
        )
        s2 = tl.load(qkvzba_ptr + (r_prev - 1) * stride_in_row + c, mask=c_mask, other=0.0).to(
            tl.float32
        )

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


@triton.jit
def _qwen4_causal_conv1d_state_update_kernel(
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
    """Commit the final 3 raw tokens of each prefill chunk into ``conv_state``."""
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
def _qwen4_gated_delta_decode_kernel(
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
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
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
    tl.store(attn_out_ptr + row * V_DIM + v_head * 128 + offs_v, out_v.to(tl.bfloat16))


@triton.jit
def _qwen4_gated_delta_prefill_varlen_kernel(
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
    aux_save_ssm_state_ptr,
    aux_save_slot_ids_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    BLOCK_V: tl.constexpr,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
    HAS_SAVE_STATES: tl.constexpr = False,
    HAS_AUX_SAVE_STATES: tl.constexpr = False,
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
        if HAS_AUX_SAVE_STATES:
            aux_slot = tl.load(aux_save_slot_ids_ptr + row).to(tl.int64)
            if aux_slot >= 0:
                aux_ptrs = (
                    aux_save_ssm_state_ptr
                    + aux_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(aux_ptrs, state.to(aux_save_ssm_state_ptr.dtype.element_ty))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


@triton.jit
def _qwen4_rmsnorm_gated_sigmoid_kernel(
    x_ptr,
    qkvzba_ptr,
    w_ptr,
    out_ptr,
    stride_qkvzba_row,
    eps,
    num_active_rows,
    CONV_DIM: tl.constexpr = 1280,
    V_DIM: tl.constexpr = 768,
    USE_SILU: tl.constexpr = False,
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
    # Exact match to Qwen4 (sigmoid) and Qwen3.5 (swish/silu):
    normed = (x * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    gate = z * tl.sigmoid(z) if USE_SILU else tl.sigmoid(z)
    tl.store(out_ptr + row * V_DIM + v_head * 128 + d, (normed * gate).to(tl.bfloat16))


def qwen4_linear_attn_decode(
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
    n_k_heads: int = 2,
    n_v_heads: int = 6,
    gate_silu: bool = False,
) -> torch.Tensor:
    rows = qkvzba.shape[0]
    v_dim = n_v_heads * 128
    conv_dim = (n_k_heads * 2 + n_v_heads) * 128
    _qwen4_causal_conv1d_decode_kernel[(rows, conv_dim // 128)](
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
    _qwen4_gated_delta_decode_kernel[(rows, n_v_heads * 4)](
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
        BLOCK_V=32,
        N_K_HEADS=n_k_heads,
        N_V_HEADS=n_v_heads,
        num_warps=4,
    )
    _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, n_v_heads)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        qkvzba.stride(0),
        eps,
        num_active_rows,
        CONV_DIM=conv_dim,
        V_DIM=v_dim,
        USE_SILU=gate_silu,
        num_warps=2,
    )
    return attn_normed_buf[:rows]


@triton.jit
def _qwen4_gdn_inv16_inreg(a_bb):
    offs = tl.arange(0, 16)
    inv = tl.zeros((16, 16), dtype=tl.float32)
    for i in range(1, 16):
        rmask = offs == i
        ra = tl.sum(tl.where(rmask[:, None], a_bb, 0.0), axis=0)
        ra = tl.where(offs < i, ra, 0.0)
        nr = -ra - tl.sum(ra[:, None] * inv, axis=0)
        inv = tl.where(
            rmask[:, None],
            tl.where(offs[None, :] < i, nr[None, :], 0.0),
            inv,
        )
    return tl.where(offs[:, None] == offs[None, :], 1.0, inv)


@triton.jit
def _qwen4_gdn_load_wy_blk16(
    qkv_conv_ptr,
    qkvzba_ptr,
    q_norm_out_ptr,
    k_norm_out_ptr,
    g_cum_out_ptr,
    rows,
    vm,
    g_off,
    k_head,
    v_head,
    neg_a,
    dt_bias,
    stride_qkvzba_row,
    CONV_DIM: tl.constexpr,
    Q_DIM: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    N_V_HEADS: tl.constexpr,
):
    offs_d = tl.arange(0, 128)
    q = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    k = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)

    q = q * tl.rsqrt(tl.sum(q * q, axis=1, keep_dims=True) + 1.0e-6) * 0.08838834764831845
    k = k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) + 1.0e-6)

    b_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + B_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    a_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + A_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)

    beta = tl.where(vm, tl.sigmoid(b_raw), 0.0)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    g_step = tl.where(vm, neg_a * softplus, 0.0)
    g_cum = g_off + tl.cumsum(g_step, axis=0)
    g_end = g_off + tl.sum(g_step, axis=0)

    tl.store(
        q_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        q.to(tl.bfloat16),
        mask=vm[:, None],
    )
    tl.store(
        k_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        k.to(tl.bfloat16),
        mask=vm[:, None],
    )
    tl.store(g_cum_out_ptr + rows * N_V_HEADS + v_head, g_cum, mask=vm)

    k_bf16 = k.to(tl.bfloat16)
    k_scaled = (k * (beta * tl.exp(g_cum))[:, None]).to(tl.bfloat16)
    v_scaled = (v * beta[:, None]).to(tl.bfloat16)
    return k_bf16, k_scaled, v_scaled, beta, g_cum, g_end


@triton.jit
def _qwen4_gdn_chunk_wy_prep_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    query_start_loc_ptr,
    q_norm_out_ptr,
    k_norm_out_ptr,
    g_cum_out_ptr,
    w_out_ptr,
    u_out_ptr,
    stride_qkvzba_row,
    CHUNK: tl.constexpr,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
):
    tl.static_assert(CHUNK == 64)
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)
    k_head = v_head // V_PER_K

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    offs16 = tl.arange(0, 16)
    offs_d = tl.arange(0, 128)
    neg_a = -tl.exp(tl.load(a_log_ptr + v_head).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    r0 = c_start + offs16
    v0m = r0 < q_end
    r1 = c_start + 16 + offs16
    v1m = r1 < q_end
    r2 = c_start + 32 + offs16
    v2m = r2 < q_end
    r3 = c_start + 48 + offs16
    v3m = r3 < q_end

    k0, ks0, vs0, b0, g0, ge0 = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r0,
        v0m,
        0.0,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )
    k1, ks1, vs1, b1, g1, ge1 = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r1,
        v1m,
        ge0,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )
    k2, ks2, vs2, b2, g2, ge2 = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r2,
        v2m,
        ge1,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )
    k3, ks3, vs3, b3, g3, _ = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r3,
        v3m,
        ge2,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )

    # Exact block-16 recursive inversion of unit lower-triangular (I + A) in registers
    # with IEEE-FP32 block-triangular merges (16 -> 32 -> 64): eliminates global a_ws
    # cross-warp coherence hazards and avoids Neumann-power cancellation on correlated keys.
    sl16 = offs16[:, None] > offs16[None, :]
    a00 = tl.where(
        sl16,
        b0[:, None] * tl.exp(tl.where(sl16, g0[:, None] - g0[None, :], -1.0e20)) * tl.dot(k0, tl.trans(k0)),
        0.0,
    )
    a11 = tl.where(
        sl16,
        b1[:, None] * tl.exp(tl.where(sl16, g1[:, None] - g1[None, :], -1.0e20)) * tl.dot(k1, tl.trans(k1)),
        0.0,
    )
    a22 = tl.where(
        sl16,
        b2[:, None] * tl.exp(tl.where(sl16, g2[:, None] - g2[None, :], -1.0e20)) * tl.dot(k2, tl.trans(k2)),
        0.0,
    )
    a33 = tl.where(
        sl16,
        b3[:, None] * tl.exp(tl.where(sl16, g3[:, None] - g3[None, :], -1.0e20)) * tl.dot(k3, tl.trans(k3)),
        0.0,
    )

    l00 = _qwen4_gdn_inv16_inreg(a00)
    l11 = _qwen4_gdn_inv16_inreg(a11)
    l22 = _qwen4_gdn_inv16_inreg(a22)
    l33 = _qwen4_gdn_inv16_inreg(a33)

    a10 = b1[:, None] * tl.exp(g1[:, None] - g0[None, :]) * tl.dot(k1, tl.trans(k0))
    a20 = b2[:, None] * tl.exp(g2[:, None] - g0[None, :]) * tl.dot(k2, tl.trans(k0))
    a21 = b2[:, None] * tl.exp(g2[:, None] - g1[None, :]) * tl.dot(k2, tl.trans(k1))
    a30 = b3[:, None] * tl.exp(g3[:, None] - g0[None, :]) * tl.dot(k3, tl.trans(k0))
    a31 = b3[:, None] * tl.exp(g3[:, None] - g1[None, :]) * tl.dot(k3, tl.trans(k1))
    a32 = b3[:, None] * tl.exp(g3[:, None] - g2[None, :]) * tl.dot(k3, tl.trans(k2))

    l10 = -tl.dot(tl.dot(l11, a10, input_precision="ieee"), l00, input_precision="ieee")
    l32 = -tl.dot(tl.dot(l33, a32, input_precision="ieee"), l22, input_precision="ieee")

    t20 = tl.dot(l22, a20, input_precision="ieee")
    t21 = tl.dot(l22, a21, input_precision="ieee")
    t30 = tl.dot(l32, a20, input_precision="ieee") + tl.dot(l33, a30, input_precision="ieee")
    t31 = tl.dot(l32, a21, input_precision="ieee") + tl.dot(l33, a31, input_precision="ieee")

    l20 = -(tl.dot(t20, l00, input_precision="ieee") + tl.dot(t21, l10, input_precision="ieee"))
    l21 = -tl.dot(t21, l11, input_precision="ieee")
    l30 = -(tl.dot(t30, l00, input_precision="ieee") + tl.dot(t31, l10, input_precision="ieee"))
    l31 = -tl.dot(t31, l11, input_precision="ieee")

    l00b = l00.to(tl.bfloat16)
    l10b = l10.to(tl.bfloat16)
    l11b = l11.to(tl.bfloat16)
    l20b = l20.to(tl.bfloat16)
    l21b = l21.to(tl.bfloat16)
    l22b = l22.to(tl.bfloat16)
    l30b = l30.to(tl.bfloat16)
    l31b = l31.to(tl.bfloat16)
    l32b = l32.to(tl.bfloat16)
    l33b = l33.to(tl.bfloat16)

    w0 = tl.dot(l00b, ks0)
    w1 = tl.dot(l10b, ks0) + tl.dot(l11b, ks1)
    w2 = tl.dot(l20b, ks0) + tl.dot(l21b, ks1) + tl.dot(l22b, ks2)
    w3 = tl.dot(l30b, ks0) + tl.dot(l31b, ks1) + tl.dot(l32b, ks2) + tl.dot(l33b, ks3)

    u0 = tl.dot(l00b, vs0)
    u1 = tl.dot(l10b, vs0) + tl.dot(l11b, vs1)
    u2 = tl.dot(l20b, vs0) + tl.dot(l21b, vs1) + tl.dot(l22b, vs2)
    u3 = tl.dot(l30b, vs0) + tl.dot(l31b, vs1) + tl.dot(l32b, vs2) + tl.dot(l33b, vs3)

    tl.store(
        w_out_ptr + (r0[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w0.to(tl.bfloat16),
        mask=v0m[:, None],
    )
    tl.store(
        w_out_ptr + (r1[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w1.to(tl.bfloat16),
        mask=v1m[:, None],
    )
    tl.store(
        w_out_ptr + (r2[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w2.to(tl.bfloat16),
        mask=v2m[:, None],
    )
    tl.store(
        w_out_ptr + (r3[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w3.to(tl.bfloat16),
        mask=v3m[:, None],
    )
    tl.store(
        u_out_ptr + (r0[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u0.to(tl.bfloat16),
        mask=v0m[:, None],
    )
    tl.store(
        u_out_ptr + (r1[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u1.to(tl.bfloat16),
        mask=v1m[:, None],
    )
    tl.store(
        u_out_ptr + (r2[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u2.to(tl.bfloat16),
        mask=v2m[:, None],
    )
    tl.store(
        u_out_ptr + (r3[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u3.to(tl.bfloat16),
        mask=v3m[:, None],
    )


@triton.jit
def _qwen4_gdn_wy_s1_norm_kkt_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    query_start_loc_ptr,
    q_norm_out_ptr,
    k_norm_out_ptr,
    g_cum_out_ptr,
    a_mat_out_ptr,
    stride_qkvzba_row,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 1: L2-norm Q/K, cumsum decay g_cum, and 64x128x64 TC K@K^T -> A64."""
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)
    k_head = v_head // V_PER_K

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    offs64 = tl.arange(0, 64)
    offs_d = tl.arange(0, 128)
    rows = c_start + offs64
    vm = rows < q_end

    q = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=1, keep_dims=True) + 1.0e-6) * 0.08838834764831845
    tl.store(
        q_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        q.to(tl.bfloat16),
        mask=vm[:, None],
    )

    k = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    k = k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) + 1.0e-6)
    k_bf16 = k.to(tl.bfloat16)
    tl.store(
        k_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        k_bf16,
        mask=vm[:, None],
    )

    neg_a = -tl.exp(tl.load(a_log_ptr + v_head).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)
    b_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + B_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    a_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + A_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    beta = tl.where(vm, tl.sigmoid(b_raw), 0.0)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    g_step = tl.where(vm, neg_a * softplus, 0.0)
    g_cum = tl.cumsum(g_step, axis=0)
    tl.store(g_cum_out_ptr + rows * N_V_HEADS + v_head, g_cum, mask=vm)

    kkt = tl.dot(k_bf16, tl.trans(k_bf16))
    sl64 = offs64[:, None] > offs64[None, :]
    g_diff = tl.where(sl64, g_cum[:, None] - g_cum[None, :], -1.0e20)
    a64 = tl.where(sl64, beta[:, None] * tl.exp(g_diff) * kkt, 0.0)

    chunk_slot = (c_start // 64) + seq_idx
    a_base = a_mat_out_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    tl.store(a_base + offs64[:, None] * 64 + offs64[None, :], a64)


@triton.jit
def _qwen4_gdn_wy_s2a_inv16_kernel(
    a_mat_ptr,
    query_start_loc_ptr,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 2A: 4x-parallel exact 16x16 in-register forward substitution."""
    seq_idx = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)
    chunk_idx = cb // 4
    blk_id = cb % 4

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    chunk_slot = (c_start // 64) + seq_idx
    a_base = a_mat_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    o16 = tl.arange(0, 16)
    off = blk_id * 16
    ptrs = a_base + (off + o16[:, None]) * 64 + (off + o16[None, :])
    a_bb = tl.load(ptrs)
    l_bb = _qwen4_gdn_inv16_inreg(a_bb)
    tl.store(ptrs, l_bb)


@triton.jit
def _qwen4_gdn_wy_s2b_merge_kernel(
    a_mat_ptr,
    l64_bf16_out_ptr,
    query_start_loc_ptr,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 2B: exact IEEE-FP32 16->32->64 block-triangular merge -> L64 BF16."""
    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    chunk_slot = (c_start // 64) + seq_idx
    a_base = a_mat_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    l_base = l64_bf16_out_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    o16 = tl.arange(0, 16)

    l00 = tl.load(a_base + (0 + o16[:, None]) * 64 + (0 + o16[None, :]))
    l11 = tl.load(a_base + (16 + o16[:, None]) * 64 + (16 + o16[None, :]))
    l22 = tl.load(a_base + (32 + o16[:, None]) * 64 + (32 + o16[None, :]))
    l33 = tl.load(a_base + (48 + o16[:, None]) * 64 + (48 + o16[None, :]))
    a10 = tl.load(a_base + (16 + o16[:, None]) * 64 + (0 + o16[None, :]))
    a20 = tl.load(a_base + (32 + o16[:, None]) * 64 + (0 + o16[None, :]))
    a21 = tl.load(a_base + (32 + o16[:, None]) * 64 + (16 + o16[None, :]))
    a30 = tl.load(a_base + (48 + o16[:, None]) * 64 + (0 + o16[None, :]))
    a31 = tl.load(a_base + (48 + o16[:, None]) * 64 + (16 + o16[None, :]))
    a32 = tl.load(a_base + (48 + o16[:, None]) * 64 + (32 + o16[None, :]))

    l10 = -tl.dot(tl.dot(l11, a10, input_precision="ieee"), l00, input_precision="ieee")
    l32 = -tl.dot(tl.dot(l33, a32, input_precision="ieee"), l22, input_precision="ieee")
    t20 = tl.dot(l22, a20, input_precision="ieee")
    t21 = tl.dot(l22, a21, input_precision="ieee")
    t30 = tl.dot(l32, a20, input_precision="ieee") + tl.dot(l33, a30, input_precision="ieee")
    t31 = tl.dot(l32, a21, input_precision="ieee") + tl.dot(l33, a31, input_precision="ieee")
    l20 = -(tl.dot(t20, l00, input_precision="ieee") + tl.dot(t21, l10, input_precision="ieee"))
    l21 = -tl.dot(t21, l11, input_precision="ieee")
    l30 = -(tl.dot(t30, l00, input_precision="ieee") + tl.dot(t31, l10, input_precision="ieee"))
    l31 = -tl.dot(t31, l11, input_precision="ieee")

    z16 = tl.zeros([16, 16], dtype=tl.bfloat16)
    tl.store(l_base + (0 + o16[:, None]) * 64 + (0 + o16[None, :]), l00.to(tl.bfloat16))
    tl.store(l_base + (0 + o16[:, None]) * 64 + (16 + o16[None, :]), z16)
    tl.store(l_base + (0 + o16[:, None]) * 64 + (32 + o16[None, :]), z16)
    tl.store(l_base + (0 + o16[:, None]) * 64 + (48 + o16[None, :]), z16)
    tl.store(l_base + (16 + o16[:, None]) * 64 + (0 + o16[None, :]), l10.to(tl.bfloat16))
    tl.store(l_base + (16 + o16[:, None]) * 64 + (16 + o16[None, :]), l11.to(tl.bfloat16))
    tl.store(l_base + (16 + o16[:, None]) * 64 + (32 + o16[None, :]), z16)
    tl.store(l_base + (16 + o16[:, None]) * 64 + (48 + o16[None, :]), z16)
    tl.store(l_base + (32 + o16[:, None]) * 64 + (0 + o16[None, :]), l20.to(tl.bfloat16))
    tl.store(l_base + (32 + o16[:, None]) * 64 + (16 + o16[None, :]), l21.to(tl.bfloat16))
    tl.store(l_base + (32 + o16[:, None]) * 64 + (32 + o16[None, :]), l22.to(tl.bfloat16))
    tl.store(l_base + (32 + o16[:, None]) * 64 + (48 + o16[None, :]), z16)
    tl.store(l_base + (48 + o16[:, None]) * 64 + (0 + o16[None, :]), l30.to(tl.bfloat16))
    tl.store(l_base + (48 + o16[:, None]) * 64 + (16 + o16[None, :]), l31.to(tl.bfloat16))
    tl.store(l_base + (48 + o16[:, None]) * 64 + (32 + o16[None, :]), l32.to(tl.bfloat16))
    tl.store(l_base + (48 + o16[:, None]) * 64 + (48 + o16[None, :]), l33.to(tl.bfloat16))


@triton.jit
def _qwen4_gdn_wy_s3_apply_wu_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    k_norm_ptr,
    g_cum_ptr,
    l64_bf16_ptr,
    query_start_loc_ptr,
    w_out_ptr,
    u_out_ptr,
    stride_qkvzba_row,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 3: two full 64x64x128 TC GEMMs W = L @ k_scaled, U = L @ v_scaled."""
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM

    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    offs64 = tl.arange(0, 64)
    offs_d = tl.arange(0, 128)
    rows = c_start + offs64
    vm = rows < q_end
    chunk_slot = (c_start // 64) + seq_idx

    l64 = tl.load(
        l64_bf16_ptr
        + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
        + offs64[:, None] * 64
        + offs64[None, :]
    )
    b_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + B_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    beta = tl.where(vm, tl.sigmoid(b_raw), 0.0)
    g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=vm, other=0.0)

    k = tl.load(
        k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    w = tl.dot(l64, (k * (beta * tl.exp(g_cum))[:, None]).to(tl.bfloat16))
    tl.store(
        w_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w.to(tl.bfloat16),
        mask=vm[:, None],
    )

    v = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    u = tl.dot(l64, (v * beta[:, None]).to(tl.bfloat16))
    tl.store(
        u_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u.to(tl.bfloat16),
        mask=vm[:, None],
    )


def _run_qwen4_gdn_chunk_wy_prep(
    qkv_conv_buf: torch.Tensor,
    qkvzba: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    query_start_loc: torch.Tensor,
    gdn_wy_ws: dict[str, torch.Tensor],
    *,
    num_seqs: int,
    max_chunks: int,
    total_rows: int,
    n_k_heads: int,
    n_v_heads: int,
) -> None:
    """Run 4-stage zero-spill IEEE WY prep (aliasing idle h_chunks) or single-kernel fallback."""
    h_chunks = gdn_wy_ws.get("h_chunks")
    needed_slots = (total_rows + 63) // 64 + num_seqs
    needed_bf16 = needed_slots * n_v_heads * 12288
    if (
        num_seqs * max_chunks >= 4
        and h_chunks is not None
        and h_chunks.dtype == torch.bfloat16
        and h_chunks.is_contiguous()
        and h_chunks.numel() >= needed_bf16
    ):
        # Disjoint byte regions inside idle h_chunks (32KB/slot): [0..16KB) FP32 A64, [16KB..24KB) BF16 L64.
        a_mat = h_chunks.view(torch.float32).view(-1)[: needed_slots * n_v_heads * 4096]
        l64_buf = h_chunks.view(-1)[needed_slots * n_v_heads * 8192 : needed_bf16]
        _qwen4_gdn_wy_s1_norm_kkt_kernel[(num_seqs, max_chunks, n_v_heads)](
            qkv_conv_buf,
            qkvzba,
            a_log,
            dt_bias,
            query_start_loc,
            gdn_wy_ws["q_norm"],
            gdn_wy_ws["k_norm"],
            gdn_wy_ws["g_cum"],
            a_mat,
            qkvzba.stride(0),
            N_K_HEADS=n_k_heads,
            N_V_HEADS=n_v_heads,
            num_warps=4,
        )
        _qwen4_gdn_wy_s2a_inv16_kernel[(num_seqs, max_chunks * 4, n_v_heads)](
            a_mat,
            query_start_loc,
            N_V_HEADS=n_v_heads,
            num_warps=1,
        )
        _qwen4_gdn_wy_s2b_merge_kernel[(num_seqs, max_chunks, n_v_heads)](
            a_mat,
            l64_buf,
            query_start_loc,
            N_V_HEADS=n_v_heads,
            num_warps=2,
        )
        _qwen4_gdn_wy_s3_apply_wu_kernel[(num_seqs, max_chunks, n_v_heads)](
            qkv_conv_buf,
            qkvzba,
            gdn_wy_ws["k_norm"],
            gdn_wy_ws["g_cum"],
            l64_buf,
            query_start_loc,
            gdn_wy_ws["w"],
            gdn_wy_ws["u"],
            qkvzba.stride(0),
            N_K_HEADS=n_k_heads,
            N_V_HEADS=n_v_heads,
            num_warps=4,
        )
        return
    _qwen4_gdn_chunk_wy_prep_kernel[(num_seqs, max_chunks, n_v_heads)](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        query_start_loc,
        gdn_wy_ws["q_norm"],
        gdn_wy_ws["k_norm"],
        gdn_wy_ws["g_cum"],
        gdn_wy_ws["w"],
        gdn_wy_ws["u"],
        qkvzba.stride(0),
        CHUNK=64,
        N_K_HEADS=n_k_heads,
        N_V_HEADS=n_v_heads,
        num_warps=4,
    )


@triton.jit
def _qwen4_causal_conv1d_save_checkpoints_kernel(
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
    """Save exact 3-tap conv1d states at any APC checkpoint row(s) inside a chunk."""
    seq_idx = tl.program_id(0).to(tl.int64)
    t_blk = tl.program_id(1).to(tl.int64)
    c_blk = tl.program_id(2).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    t_start = q_start + t_blk * BLOCK_T
    if t_start >= q_end:
        return

    offs_t = tl.arange(0, BLOCK_T)
    rows_t = t_start + offs_t
    valid_t = rows_t < q_end
    save_ids_t = tl.load(save_slot_ids_ptr + rows_t, mask=valid_t, other=-1)
    if tl.max(save_ids_t, axis=0) < 0:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    state_base = conv_state_ptr + slot * stride_state_slot + c * 3

    for local_m in range(0, BLOCK_T):
        row_m = t_start + local_m
        if row_m < q_end:
            save_slot = tl.load(save_slot_ids_ptr + row_m).to(tl.int64)
            if save_slot >= 0:
                rel = row_m - q_start
                s2 = tl.load(qkvzba_ptr + row_m * stride_in_row + c, mask=mask, other=0.0).to(
                    tl.bfloat16
                )
                if rel >= 1:
                    s1 = tl.load(
                        qkvzba_ptr + (row_m - 1) * stride_in_row + c, mask=mask, other=0.0
                    ).to(tl.bfloat16)
                elif start_pos > 0:
                    s1 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.bfloat16)
                else:
                    s1 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)

                if rel >= 2:
                    s0 = tl.load(
                        qkvzba_ptr + (row_m - 2) * stride_in_row + c, mask=mask, other=0.0
                    ).to(tl.bfloat16)
                elif rel == 1:
                    if start_pos > 0:
                        s0 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.bfloat16)
                    else:
                        s0 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
                else:
                    if start_pos > 0:
                        s0 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.bfloat16)
                    else:
                        s0 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)

                save_base = save_conv_state_ptr + save_slot * stride_state_slot + c * 3
                tl.store(save_base + 0, s0, mask=mask)
                tl.store(save_base + 1, s1, mask=mask)
                tl.store(save_base + 2, s2, mask=mask)


@triton.jit
def _qwen4_gdn_chunk_recurrence_kernel(
    q_norm_ptr,
    k_norm_ptr,
    g_cum_ptr,
    w_ptr,
    u_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    stride_ssm_slot,
    stride_ssm_head,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    V_DIM: tl.constexpr = N_V_HEADS * 128
    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)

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
    if start_pos == 0:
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
            q_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k = tl.load(
            k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        u = tl.load(
            u_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_v[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)
        g_last = tl.load(g_cum_ptr + last_row * N_V_HEADS + v_head)

        state_bf16 = state.to(tl.bfloat16)
        v_new = u - tl.dot(w, state_bf16)
        v_new_bf16 = v_new.to(tl.bfloat16)

        o_inter = tl.dot(q, state_bf16) * tl.exp(g_cum)[:, None]
        qkt = tl.dot(q, tl.trans(k))
        g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e20)
        attn = tl.where(causal, qkt * tl.exp(g_diff), 0.0).to(tl.bfloat16)
        o_intra = tl.dot(attn, v_new_bf16)

        tl.store(
            attn_out_ptr + rows[:, None] * V_DIM + v_head * 128 + offs_v[None, :],
            (o_inter + o_intra).to(tl.bfloat16),
            mask=valid[:, None],
        )

        k_decay = (
            k.to(tl.float32) * tl.where(valid, tl.exp(g_last - g_cum), 0.0)[:, None]
        ).to(tl.bfloat16)
        state = state * tl.exp(g_last) + tl.dot(tl.trans(k_decay), v_new_bf16)
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + last_row).to(tl.int64)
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
def _qwen4_gdn_chunk_stage1_recurrence_kernel(
    k_norm_ptr,
    g_cum_ptr,
    w_ptr,
    u_inout_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    h_chunks_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    stride_ssm_slot,
    stride_ssm_head,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    """Stage 1 of 2-stage FLA chunk recurrence: serial state scan only.

    Snapshots chunk-entry states into ``h_chunks_ptr`` and overwrites
    ``u_inout_ptr`` in-place with ``v_new = u - w @ state`` so Stage 2 can
    compute ``o_inter + o_intra`` in parallel across all chunks and heads.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)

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
    if start_pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs).to(tl.float32)

    num_chunks = (q_end - q_start + CHUNK - 1) // CHUNK
    for ci in range(0, num_chunks):
        c_start = q_start + ci * CHUNK
        rows = c_start + offs_c
        valid = rows < q_end
        last_row = tl.minimum(c_start + CHUNK, q_end) - 1

        state_bf16 = state.to(tl.bfloat16)
        chunk_slot = (c_start // CHUNK) + seq_idx
        h_ptrs = (
            h_chunks_ptr
            + ((chunk_slot * N_V_HEADS + v_head) * 128 + offs_k[:, None]) * 128
            + offs_v[None, :]
        )
        tl.store(h_ptrs, state_bf16)

        k = tl.load(
            k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        u_ptrs = u_inout_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_v[None, :]
        u = tl.load(u_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)
        g_last = tl.load(g_cum_ptr + last_row * N_V_HEADS + v_head)

        v_new_bf16 = (u - tl.dot(w, state_bf16)).to(tl.bfloat16)
        tl.store(u_ptrs, v_new_bf16, mask=valid[:, None])

        k_decay = (
            k.to(tl.float32) * tl.where(valid, tl.exp(g_last - g_cum), 0.0)[:, None]
        ).to(tl.bfloat16)
        state = state * tl.exp(g_last) + tl.dot(tl.trans(k_decay), v_new_bf16)
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + last_row).to(tl.int64)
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
def _qwen4_gdn_chunk_stage2_output_kernel(
    q_norm_ptr,
    k_norm_ptr,
    g_cum_ptr,
    h_chunks_ptr,
    v_new_ptr,
    query_start_loc_ptr,
    attn_out_ptr,
    CHUNK: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
):
    """Stage 2 of 2-stage FLA chunk recurrence: fully parallel o_inter + o_intra."""
    V_DIM: tl.constexpr = N_V_HEADS * 128
    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * CHUNK
    if c_start >= q_end:
        return

    offs_c = tl.arange(0, CHUNK)
    rows = c_start + offs_c
    valid = rows < q_end
    offs_d = tl.arange(0, 128)

    q = tl.load(
        q_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    k = tl.load(
        k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    v_new = tl.load(
        v_new_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)

    chunk_slot = (c_start // CHUNK) + seq_idx
    h_mat = tl.load(
        h_chunks_ptr
        + ((chunk_slot * N_V_HEADS + v_head) * 128 + offs_d[:, None]) * 128
        + offs_d[None, :]
    )
    o_inter = tl.dot(q, h_mat) * tl.exp(g_cum)[:, None]

    causal = offs_c[:, None] >= offs_c[None, :]
    qkt = tl.dot(q, tl.trans(k))
    g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e20)
    attn = tl.where(causal, qkt * tl.exp(g_diff), 0.0).to(tl.bfloat16)
    o_intra = tl.dot(attn, v_new)

    tl.store(
        attn_out_ptr + rows[:, None] * V_DIM + v_head * 128 + offs_d[None, :],
        (o_inter + o_intra).to(tl.bfloat16),
        mask=valid[:, None],
    )


@triton.jit
def _qwen4_gdn_save_any_checkpoints_kernel(
    k_norm_ptr,
    g_cum_ptr,
    h_chunks_ptr,
    v_new_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    query_start_loc_ptr,
    stride_ssm_slot,
    stride_ssm_head,
    CHUNK: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
):
    """Save exact GDN SSM checkpoints at arbitrary (including non-64-aligned) token rows.

    Runs in parallel across all `(seq, chunk, v_head)` blocks after Stage 1 populates
    `h_chunks` and `v_new`. Chunks with no checkpoint exit after one 64-int scan, while
    chunks with an interior checkpoint reconstruct the exact prefix state via
    `h_entry * exp(g_m) + sum_{j<=m} (k_j * exp(g_m - g_j)) @ v_new_j^T`.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * CHUNK
    if c_start >= q_end:
        return

    offs_c = tl.arange(0, CHUNK)
    rows = c_start + offs_c
    valid = rows < q_end
    save_ids = tl.load(save_slot_ids_ptr + rows, mask=valid, other=-1)
    if tl.max(save_ids, axis=0) < 0:
        return

    offs_d = tl.arange(0, 128)
    chunk_slot = (c_start // CHUNK) + seq_idx
    h_entry = tl.load(
        h_chunks_ptr
        + ((chunk_slot * N_V_HEADS + v_head) * 128 + offs_d[:, None]) * 128
        + offs_d[None, :]
    ).to(tl.float32)
    k = tl.load(
        k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    v_new = tl.load(
        v_new_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)

    for local_m in range(0, CHUNK):
        row_m = c_start + local_m
        if row_m < q_end:
            save_slot = tl.load(save_slot_ids_ptr + row_m).to(tl.int64)
            if save_slot >= 0:
                g_m = tl.load(g_cum_ptr + row_m * N_V_HEADS + v_head)
                in_prefix = offs_c <= local_m
                k_dec = (k * tl.where(in_prefix, tl.exp(g_m - g_cum), 0.0)[:, None]).to(tl.bfloat16)
                state_m = h_entry * tl.exp(g_m) + tl.dot(tl.trans(k_dec), v_new)
                save_ptrs = (
                    save_ssm_state_ptr
                    + save_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_d[None, :] * 128
                    + offs_d[:, None]
                )
                tl.store(save_ptrs, state_m.to(save_ssm_state_ptr.dtype.element_ty))


def qwen4_linear_attn_prefill_varlen(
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
    gdn_wy_ws: dict[str, torch.Tensor] | None = None,
    n_k_heads: int = 2,
    n_v_heads: int = 6,
    save_conv_state: torch.Tensor | None = None,
    save_ssm_state: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    save_chunk_aligned: bool = False,
    aux_save_conv_state: torch.Tensor | None = None,
    aux_save_ssm_state: torch.Tensor | None = None,
    aux_save_slot_ids: torch.Tensor | None = None,
    aux_save_chunk_aligned: bool = False,
    mixed_split: tuple[int, int, int, int] | None = None,
    save_short_only: bool = False,
    gate_silu: bool = False,
) -> torch.Tensor:
    rows = qkvzba.shape[0]
    eff_max_len = max_seq_len if max_seq_len > 0 else rows
    v_dim = n_v_heads * 128
    conv_dim = (n_k_heads * 2 + n_v_heads) * 128
    conv_blks = conv_dim // 128
    has_save = save_slot_ids is not None and save_conv_state is not None and save_ssm_state is not None
    has_aux_save = (
        aux_save_slot_ids is not None
        and aux_save_conv_state is not None
        and aux_save_ssm_state is not None
    )
    h_chunks = gdn_wy_ws.get("h_chunks") if gdn_wy_ws is not None else None
    if mixed_split is not None and gdn_wy_ws is not None:
        n_short, _split_row, _short_max_q, long_max_q = mixed_split
        n_long = num_seqs - n_short
        long_has_save = has_aux_save or (has_save and not save_short_only)
        long_save_conv = aux_save_conv_state if has_aux_save else (save_conv_state if long_has_save else None)
        long_save_ssm = aux_save_ssm_state if has_aux_save else (save_ssm_state if long_has_save else None)
        long_save_slots = aux_save_slot_ids if has_aux_save else (save_slot_ids if long_has_save else None)
        long_save_aligned = aux_save_chunk_aligned if has_aux_save else save_chunk_aligned
        if (
            n_short > 0
            and n_long > 0
            and long_max_q >= 64
            and (not long_has_save or long_save_aligned or h_chunks is not None)
        ):
            # Region 0: short verify/decode prefix (len <= 8) via register-resident varlen kernels
            _qwen4_causal_conv1d_prefill_varlen_kernel[(n_short, conv_blks)](
                qkvzba,
                conv_state,
                conv_w,
                query_start_loc,
                positions,
                req_slot_ids,
                qkv_conv_buf,
                save_conv_state if has_save else conv_state,
                save_slot_ids if has_save else req_slot_ids,
                aux_save_conv_state if has_aux_save else conv_state,
                aux_save_slot_ids if has_aux_save else req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_C=128,
                HAS_SAVE_STATES=has_save,
                HAS_AUX_SAVE_STATES=has_aux_save,
                num_warps=4,
            )
            _qwen4_gated_delta_prefill_varlen_kernel[(n_short, n_v_heads * 4)](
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
                aux_save_ssm_state if has_aux_save else ssm_state,
                aux_save_slot_ids if has_aux_save else req_slot_ids,
                qkvzba.stride(0),
                ssm_state.stride(0),
                ssm_state.stride(1),
                BLOCK_V=32,
                N_K_HEADS=n_k_heads,
                N_V_HEADS=n_v_heads,
                HAS_SAVE_STATES=has_save,
                HAS_AUX_SAVE_STATES=has_aux_save,
                num_warps=4,
            )
            # Region 1: long prefill tail via chunk-64 tiled conv1d + WY + Stage 1/2
            qsl_long = query_start_loc[n_short:]
            max_chunks_long = triton.cdiv(long_max_q, 64)
            conv_tiled_bc = 256 if (conv_dim % 256 == 0) else 128
            _qwen4_causal_conv1d_prefill_tiled_kernel[
                (n_long, max_chunks_long, conv_dim // conv_tiled_bc)
            ](
                qkvzba,
                conv_state,
                conv_w,
                qsl_long,
                positions,
                req_slot_ids,
                qkv_conv_buf,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_T=64,
                BLOCK_C=conv_tiled_bc,
                num_warps=4,
            )
            if long_has_save:
                assert long_save_conv is not None and long_save_slots is not None
                _qwen4_causal_conv1d_save_checkpoints_kernel[(n_long, max_chunks_long, conv_blks)](
                    qkvzba,
                    conv_state,
                    long_save_conv,
                    long_save_slots,
                    qsl_long,
                    positions,
                    req_slot_ids,
                    qkvzba.stride(0),
                    conv_state.stride(0),
                    CONV_DIM=conv_dim,
                    BLOCK_T=64,
                    BLOCK_C=128,
                    num_warps=4,
                )
            _qwen4_causal_conv1d_state_update_kernel[(n_long, conv_blks)](
                qkvzba,
                conv_state,
                qsl_long,
                positions,
                req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_C=128,
                num_warps=4,
            )
            _run_qwen4_gdn_chunk_wy_prep(
                qkv_conv_buf,
                qkvzba,
                a_log,
                dt_bias,
                qsl_long,
                gdn_wy_ws,
                num_seqs=n_long,
                max_chunks=max_chunks_long,
                total_rows=rows,
                n_k_heads=n_k_heads,
                n_v_heads=n_v_heads,
            )
            use_split_long = h_chunks is not None and (
                max_chunks_long >= 2 or (long_has_save and not long_save_aligned)
            )
            if use_split_long:
                assert h_chunks is not None
                long_in_s1 = long_has_save and long_save_aligned
                stage1_heads = n_long * n_v_heads
                if stage1_heads <= 4:
                    stage1_bv, stage1_warps = 16, 4
                elif stage1_heads <= 8:
                    stage1_bv, stage1_warps = 32, 4
                else:
                    stage1_bv, stage1_warps = 64, 8
                _qwen4_gdn_chunk_stage1_recurrence_kernel[
                    (n_long, n_v_heads * (128 // stage1_bv))
                ](
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    gdn_wy_ws["w"],
                    gdn_wy_ws["u"],
                    ssm_state,
                    qsl_long,
                    positions,
                    req_slot_ids,
                    h_chunks,
                    long_save_ssm if long_in_s1 else ssm_state,
                    long_save_slots if long_in_s1 else req_slot_ids,
                    ssm_state.stride(0),
                    ssm_state.stride(1),
                    CHUNK=64,
                    BLOCK_V=stage1_bv,
                    N_V_HEADS=n_v_heads,
                    HAS_SAVE_STATES=long_in_s1,
                    num_warps=stage1_warps,
                )
                if long_has_save and not long_in_s1:
                    assert long_save_ssm is not None and long_save_slots is not None
                    _qwen4_gdn_save_any_checkpoints_kernel[(n_long, max_chunks_long, n_v_heads)](
                        gdn_wy_ws["k_norm"],
                        gdn_wy_ws["g_cum"],
                        h_chunks,
                        gdn_wy_ws["u"],
                        long_save_ssm,
                        long_save_slots,
                        qsl_long,
                        long_save_ssm.stride(0),
                        long_save_ssm.stride(1),
                        CHUNK=64,
                        N_V_HEADS=n_v_heads,
                        num_warps=4,
                    )
                _qwen4_gdn_chunk_stage2_output_kernel[(n_long, max_chunks_long, n_v_heads)](
                    gdn_wy_ws["q_norm"],
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    h_chunks,
                    gdn_wy_ws["u"],
                    qsl_long,
                    attn_raw_buf,
                    CHUNK=64,
                    N_V_HEADS=n_v_heads,
                    num_warps=8,
                )
            else:
                _qwen4_gdn_chunk_recurrence_kernel[(n_long, n_v_heads * 4)](
                    gdn_wy_ws["q_norm"],
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    gdn_wy_ws["w"],
                    gdn_wy_ws["u"],
                    ssm_state,
                    qsl_long,
                    positions,
                    req_slot_ids,
                    attn_raw_buf,
                    long_save_ssm if long_has_save else ssm_state,
                    long_save_slots if long_has_save else req_slot_ids,
                    ssm_state.stride(0),
                    ssm_state.stride(1),
                    CHUNK=64,
                    BLOCK_V=32,
                    N_V_HEADS=n_v_heads,
                    HAS_SAVE_STATES=long_has_save,
                    num_warps=4,
                )
            _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, n_v_heads)](
                attn_raw_buf,
                qkvzba,
                gated_norm_w,
                attn_normed_buf,
                qkvzba.stride(0),
                eps,
                rows,
                CONV_DIM=conv_dim,
                V_DIM=v_dim,
                num_warps=2,
            )
            return attn_normed_buf[:rows]
    use_fast_chunked = (
        eff_max_len >= 64
        and (not has_save or save_chunk_aligned or h_chunks is not None)
        and (not has_aux_save or aux_save_chunk_aligned or h_chunks is not None)
    )
    if use_fast_chunked:
        max_chunks = triton.cdiv(eff_max_len, 64)
        conv_tiled_bc = 256 if (conv_dim % 256 == 0) else 128
        _qwen4_causal_conv1d_prefill_tiled_kernel[
            (num_seqs, max_chunks, conv_dim // conv_tiled_bc)
        ](
            qkvzba,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            qkv_conv_buf,
            qkvzba.stride(0),
            conv_state.stride(0),
            CONV_DIM=conv_dim,
            BLOCK_T=64,
            BLOCK_C=conv_tiled_bc,
            num_warps=4,
        )
        if has_save:
            _qwen4_causal_conv1d_save_checkpoints_kernel[(num_seqs, max_chunks, conv_blks)](
                qkvzba,
                conv_state,
                save_conv_state,
                save_slot_ids,
                query_start_loc,
                positions,
                req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_T=64,
                BLOCK_C=128,
                num_warps=4,
            )
        if has_aux_save:
            _qwen4_causal_conv1d_save_checkpoints_kernel[(num_seqs, max_chunks, conv_blks)](
                qkvzba,
                conv_state,
                aux_save_conv_state,
                aux_save_slot_ids,
                query_start_loc,
                positions,
                req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_T=64,
                BLOCK_C=128,
                num_warps=4,
            )
        _qwen4_causal_conv1d_state_update_kernel[(num_seqs, conv_blks)](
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
    else:
        _qwen4_causal_conv1d_prefill_varlen_kernel[(num_seqs, conv_blks)](
            qkvzba,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            qkv_conv_buf,
            save_conv_state if has_save else conv_state,
            save_slot_ids if has_save else req_slot_ids,
            aux_save_conv_state if has_aux_save else conv_state,
            aux_save_slot_ids if has_aux_save else req_slot_ids,
            qkvzba.stride(0),
            conv_state.stride(0),
            CONV_DIM=conv_dim,
            BLOCK_C=128,
            HAS_SAVE_STATES=has_save,
            HAS_AUX_SAVE_STATES=has_aux_save,
            num_warps=4,
        )
    if gdn_wy_ws is not None and use_fast_chunked:
        max_chunks = triton.cdiv(eff_max_len, 64)
        _run_qwen4_gdn_chunk_wy_prep(
            qkv_conv_buf,
            qkvzba,
            a_log,
            dt_bias,
            query_start_loc,
            gdn_wy_ws,
            num_seqs=num_seqs,
            max_chunks=max_chunks,
            total_rows=rows,
            n_k_heads=n_k_heads,
            n_v_heads=n_v_heads,
        )
        use_split_stage = h_chunks is not None and (
            max_chunks >= 2
            or (has_save and not save_chunk_aligned)
            or (has_aux_save and not aux_save_chunk_aligned)
            or (has_save and has_aux_save)
        )
        if use_split_stage:
            assert h_chunks is not None
            save_in_stage1 = has_save and save_chunk_aligned
            aux_in_stage1 = (not save_in_stage1) and has_aux_save and aux_save_chunk_aligned
            stage1_has_save = save_in_stage1 or aux_in_stage1
            stage1_save_ssm = (
                save_ssm_state
                if save_in_stage1
                else (aux_save_ssm_state if aux_in_stage1 else ssm_state)
            )
            stage1_save_slots = (
                save_slot_ids
                if save_in_stage1
                else (aux_save_slot_ids if aux_in_stage1 else req_slot_ids)
            )
            stage1_heads = num_seqs * n_v_heads
            if stage1_heads <= 4:
                stage1_bv, stage1_warps = 16, 4
            elif stage1_heads <= 8:
                stage1_bv, stage1_warps = 32, 4
            else:
                stage1_bv, stage1_warps = 64, 8
            _qwen4_gdn_chunk_stage1_recurrence_kernel[(num_seqs, n_v_heads * (128 // stage1_bv))](
                gdn_wy_ws["k_norm"],
                gdn_wy_ws["g_cum"],
                gdn_wy_ws["w"],
                gdn_wy_ws["u"],
                ssm_state,
                query_start_loc,
                positions,
                req_slot_ids,
                h_chunks,
                stage1_save_ssm,
                stage1_save_slots,
                ssm_state.stride(0),
                ssm_state.stride(1),
                CHUNK=64,
                BLOCK_V=stage1_bv,
                N_V_HEADS=n_v_heads,
                HAS_SAVE_STATES=stage1_has_save,
                num_warps=stage1_warps,
            )
            if has_save and not save_in_stage1:
                assert save_ssm_state is not None and save_slot_ids is not None
                _qwen4_gdn_save_any_checkpoints_kernel[(num_seqs, max_chunks, n_v_heads)](
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    h_chunks,
                    gdn_wy_ws["u"],
                    save_ssm_state,
                    save_slot_ids,
                    query_start_loc,
                    save_ssm_state.stride(0),
                    save_ssm_state.stride(1),
                    CHUNK=64,
                    N_V_HEADS=n_v_heads,
                    num_warps=4,
                )
            if has_aux_save and not aux_in_stage1:
                assert aux_save_ssm_state is not None and aux_save_slot_ids is not None
                _qwen4_gdn_save_any_checkpoints_kernel[(num_seqs, max_chunks, n_v_heads)](
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    h_chunks,
                    gdn_wy_ws["u"],
                    aux_save_ssm_state,
                    aux_save_slot_ids,
                    query_start_loc,
                    aux_save_ssm_state.stride(0),
                    aux_save_ssm_state.stride(1),
                    CHUNK=64,
                    N_V_HEADS=n_v_heads,
                    num_warps=4,
                )
            _qwen4_gdn_chunk_stage2_output_kernel[(num_seqs, max_chunks, n_v_heads)](
                gdn_wy_ws["q_norm"],
                gdn_wy_ws["k_norm"],
                gdn_wy_ws["g_cum"],
                h_chunks,
                gdn_wy_ws["u"],
                query_start_loc,
                attn_raw_buf,
                CHUNK=64,
                N_V_HEADS=n_v_heads,
                num_warps=8,
            )
        else:
            single_has_save = has_save or has_aux_save
            single_save_ssm = (
                save_ssm_state if has_save else (aux_save_ssm_state if has_aux_save else ssm_state)
            )
            single_save_slots = (
                save_slot_ids if has_save else (aux_save_slot_ids if has_aux_save else req_slot_ids)
            )
            _qwen4_gdn_chunk_recurrence_kernel[(num_seqs, n_v_heads * 4)](
                gdn_wy_ws["q_norm"],
                gdn_wy_ws["k_norm"],
                gdn_wy_ws["g_cum"],
                gdn_wy_ws["w"],
                gdn_wy_ws["u"],
                ssm_state,
                query_start_loc,
                positions,
                req_slot_ids,
                attn_raw_buf,
                single_save_ssm,
                single_save_slots,
                ssm_state.stride(0),
                ssm_state.stride(1),
                CHUNK=64,
                BLOCK_V=32,
                N_V_HEADS=n_v_heads,
                HAS_SAVE_STATES=single_has_save,
                num_warps=4,
            )
    else:
        _qwen4_gated_delta_prefill_varlen_kernel[(num_seqs, n_v_heads * 4)](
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
            aux_save_ssm_state if has_aux_save else ssm_state,
            aux_save_slot_ids if has_aux_save else req_slot_ids,
            qkvzba.stride(0),
            ssm_state.stride(0),
            ssm_state.stride(1),
            BLOCK_V=32,
            N_K_HEADS=n_k_heads,
            N_V_HEADS=n_v_heads,
            HAS_SAVE_STATES=has_save,
            HAS_AUX_SAVE_STATES=has_aux_save,
            num_warps=4,
        )
    _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, n_v_heads)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        qkvzba.stride(0),
        eps,
        rows,
        CONV_DIM=conv_dim,
        V_DIM=v_dim,
        USE_SILU=gate_silu,
        num_warps=2,
    )
    return attn_normed_buf[:rows]


# ---------------------------------------------------------------------------
# 4. PLE Dilated Depthwise Conv1d (`kernel=4, dilation=3, state_len=9, C=10240`)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_ple_dilated_conv_decode_kernel(
    x_norm_ptr,
    res_ptr,
    conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    out_ptr,
    stride_state_slot,
    num_active_rows,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CHANNELS
    if row >= num_active_rows:
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(x_norm_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)

    st = conv_state_ptr + slot * stride_state_slot + c * 9
    if pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(st + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(st + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(st + 2, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(st + 3, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(st + 4, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(st + 5, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(st + 6, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(st + 7, mask=mask, other=0.0).to(tl.float32)
        s8 = tl.load(st + 8, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    # Taps at t-9 (s0), t-6 (s3), t-3 (s6), t (x)
    acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * x
    y = res + acc * tl.sigmoid(acc)
    tl.store(out_ptr + row * CHANNELS + c, y.to(tl.bfloat16), mask=mask)

    tl.store(st + 0, s1.to(tl.bfloat16), mask=mask)
    tl.store(st + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(st + 2, s3.to(tl.bfloat16), mask=mask)
    tl.store(st + 3, s4.to(tl.bfloat16), mask=mask)
    tl.store(st + 4, s5.to(tl.bfloat16), mask=mask)
    tl.store(st + 5, s6.to(tl.bfloat16), mask=mask)
    tl.store(st + 6, s7.to(tl.bfloat16), mask=mask)
    tl.store(st + 7, s8.to(tl.bfloat16), mask=mask)
    tl.store(st + 8, x.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_ple_dilated_conv_prefill_kernel(
    x_norm_ptr,
    res_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    out_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    aux_save_conv_state_ptr,
    aux_save_slot_ids_ptr,
    stride_state_slot,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
    HAS_AUX_SAVE_STATES: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CHANNELS

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    st = conv_state_ptr + slot * stride_state_slot + c * 9

    if start_pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(st + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(st + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(st + 2, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(st + 3, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(st + 4, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(st + 5, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(st + 6, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(st + 7, mask=mask, other=0.0).to(tl.float32)
        s8 = tl.load(st + 8, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(x_norm_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * x
        y = res + acc * tl.sigmoid(acc)
        tl.store(out_ptr + row * CHANNELS + c, y.to(tl.bfloat16), mask=mask)
        s0 = s1
        s1 = s2
        s2 = s3
        s3 = s4
        s4 = s5
        s5 = s6
        s6 = s7
        s7 = s8
        s8 = x
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                sv = save_conv_state_ptr + save_slot * stride_state_slot + c * 9
                tl.store(sv + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(sv + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(sv + 2, s2.to(tl.bfloat16), mask=mask)
                tl.store(sv + 3, s3.to(tl.bfloat16), mask=mask)
                tl.store(sv + 4, s4.to(tl.bfloat16), mask=mask)
                tl.store(sv + 5, s5.to(tl.bfloat16), mask=mask)
                tl.store(sv + 6, s6.to(tl.bfloat16), mask=mask)
                tl.store(sv + 7, s7.to(tl.bfloat16), mask=mask)
                tl.store(sv + 8, s8.to(tl.bfloat16), mask=mask)
        if HAS_AUX_SAVE_STATES:
            aux_slot = tl.load(aux_save_slot_ids_ptr + row).to(tl.int64)
            if aux_slot >= 0:
                av = aux_save_conv_state_ptr + aux_slot * stride_state_slot + c * 9
                tl.store(av + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(av + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(av + 2, s2.to(tl.bfloat16), mask=mask)
                tl.store(av + 3, s3.to(tl.bfloat16), mask=mask)
                tl.store(av + 4, s4.to(tl.bfloat16), mask=mask)
                tl.store(av + 5, s5.to(tl.bfloat16), mask=mask)
                tl.store(av + 6, s6.to(tl.bfloat16), mask=mask)
                tl.store(av + 7, s7.to(tl.bfloat16), mask=mask)
                tl.store(av + 8, s8.to(tl.bfloat16), mask=mask)

    tl.store(st + 0, s0.to(tl.bfloat16), mask=mask)
    tl.store(st + 1, s1.to(tl.bfloat16), mask=mask)
    tl.store(st + 2, s2.to(tl.bfloat16), mask=mask)
    tl.store(st + 3, s3.to(tl.bfloat16), mask=mask)
    tl.store(st + 4, s4.to(tl.bfloat16), mask=mask)
    tl.store(st + 5, s5.to(tl.bfloat16), mask=mask)
    tl.store(st + 6, s6.to(tl.bfloat16), mask=mask)
    tl.store(st + 7, s7.to(tl.bfloat16), mask=mask)
    tl.store(st + 8, s8.to(tl.bfloat16), mask=mask)


def qwen4_ple_dilated_conv(
    x_norm: torch.Tensor,
    res: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    is_decode: bool,
    num_active_rows: int,
    query_start_loc: torch.Tensor | None = None,
    num_seqs: int = 0,
    out: torch.Tensor | None = None,
    save_conv_state: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    aux_save_conv_state: torch.Tensor | None = None,
    aux_save_slot_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, channels = x_norm.shape
    if out is None:
        out = torch.empty_like(x_norm)
    block_c = 128
    n_blks = triton.cdiv(channels, block_c)
    if is_decode:
        _qwen4_ple_dilated_conv_decode_kernel[(rows, n_blks)](
            x_norm,
            res,
            conv_state,
            conv_w,
            positions,
            req_slot_ids,
            out,
            conv_state.stride(0),
            num_active_rows,
            CHANNELS=channels,
            BLOCK_C=block_c,
            num_warps=4,
        )
    else:
        assert query_start_loc is not None
        has_save = save_slot_ids is not None and save_conv_state is not None
        has_aux_save = aux_save_slot_ids is not None and aux_save_conv_state is not None
        _qwen4_ple_dilated_conv_prefill_kernel[(num_seqs, n_blks)](
            x_norm,
            res,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            out,
            save_conv_state if has_save else conv_state,
            save_slot_ids if has_save else req_slot_ids,
            aux_save_conv_state if has_aux_save else conv_state,
            aux_save_slot_ids if has_aux_save else req_slot_ids,
            conv_state.stride(0),
            CHANNELS=channels,
            BLOCK_C=block_c,
            HAS_SAVE_STATES=has_save,
            HAS_AUX_SAVE_STATES=has_aux_save,
            num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 5. QSA Full Attention (3 Q heads / 1 KV head per TP=8 rank, head_dim=256,
#    rotary_dim=64, paged KV block_size=16, sigmoid gate)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_attn_prologue_kernel(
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
    stride_kv_page,
    stride_kv_tok,
    eps,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    # qkv row (2048): [0:1536] Q+gate (3 heads * 512), [1536:1792] K (256), [1792:2048] V (256)
    row = tl.program_id(0).to(tl.int64)
    item = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    pos = tl.load(positions_ptr + row).to(tl.int64)
    d = tl.arange(0, 256)
    half_d = tl.arange(0, 32)

    if item < N_Q_HEADS:
        base = qkv_ptr + row * stride_qkv_row + item * 512
        q = tl.load(base + d).to(tl.float32)
        g = tl.load(base + 256 + d)
        qw = tl.load(q_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 256.0) + eps)
        q = q * inv_rms * (1.0 + qw)

        out_base = q_out_ptr + row * (N_Q_HEADS * 256) + item * 256
        tl.store(out_base + d, q.to(tl.bfloat16))
        tl.store(gate_out_ptr + row * (N_Q_HEADS * 256) + item * 256 + d, g)

        # Apply partial RoPE (rotary_dim=64, rotate_half on [0:32], [32:64])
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
        k_base = qkv_ptr + row * stride_qkv_row + N_Q_HEADS * 512
        v_base = k_base + 256

        k = tl.load(k_base + d).to(tl.float32)
        kw = tl.load(k_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 256.0) + eps)
        k = k * inv_rms * (1.0 + kw)

        k_dst = k_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        v_dst = v_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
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


@triton.jit
def _qwen4_attn_prologue_with_idx_decode_kernel(
    qkv_idx_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    idx_q_norm_w_ptr,
    idx_k_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slots_ptr,
    slot_mapping_ptr,
    q_out_ptr,
    gate_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    idx_k_comp_cache_ptr,
    idx_k_raw_tail_ptr,
    idx_q_out_ptr,
    stride_qkv_row,
    stride_kv_page,
    stride_kv_tok,
    stride_comp_page,
    stride_comp_blk,
    stride_tail_seq,
    eps,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    # qkv_idx row (2688):
    #   [0:1536] Q+gate (3*512), [1536:1792] K (256), [1792:2048] V (256),
    #   [2048:2560] q_idx (4*128), [2560:2688] k_idx (128)
    row = tl.program_id(0).to(tl.int64)
    item = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    pos = tl.load(positions_ptr + row).to(tl.int64)
    rope_pos = tl.load(rope_positions_ptr + row).to(tl.int64)
    half_d = tl.arange(0, 32)

    if item < N_Q_HEADS:
        d = tl.arange(0, 256)
        base = qkv_idx_ptr + row * stride_qkv_row + item * 512
        q = tl.load(base + d).to(tl.float32)
        g = tl.load(base + 256 + d)
        qw = tl.load(q_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 256.0) + eps)
        q = q * inv_rms * (1.0 + qw)

        out_base = q_out_ptr + row * (N_Q_HEADS * 256) + item * 256
        tl.store(out_base + d, q.to(tl.bfloat16))
        tl.store(gate_out_ptr + row * (N_Q_HEADS * 256) + item * 256 + d, g)

        q0 = tl.load(out_base + half_d).to(tl.float32)
        q1 = tl.load(out_base + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + rope_pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + rope_pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(out_base + half_d, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(out_base + 32 + half_d, (q1 * c1 + q0 * s1).to(tl.bfloat16))
    elif item == N_Q_HEADS:
        kv_slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if kv_slot < 0:
            return
        d = tl.arange(0, 256)
        page_id = kv_slot // PAGE_SIZE
        page_off = kv_slot % PAGE_SIZE
        k_base = qkv_idx_ptr + row * stride_qkv_row + N_Q_HEADS * 512
        v_base = k_base + 256

        k = tl.load(k_base + d).to(tl.float32)
        kw = tl.load(k_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 256.0) + eps)
        k = k * inv_rms * (1.0 + kw)

        k_dst = k_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        v_dst = v_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        tl.store(k_dst + d, k.to(tl.bfloat16))
        tl.store(v_dst + d, tl.load(v_base + d))

        k0 = tl.load(k_dst + half_d).to(tl.float32)
        k1 = tl.load(k_dst + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + rope_pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + rope_pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(k_dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(k_dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))
    elif item == N_Q_HEADS + 1:
        # Block-4 QSA indexer key cache maintenance (decode, 1 token per row)
        kv_slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if kv_slot < 0:
            return
        d128 = tl.arange(0, 128)
        req_slot = tl.load(req_slots_ptr + row).to(tl.int64)
        K_IDX_OFF: tl.constexpr = N_Q_HEADS * 512 + 1024
        raw_base = qkv_idx_ptr + row * stride_qkv_row + K_IDX_OFF
        rem = pos % 4
        tail_base = idx_k_raw_tail_ptr + req_slot * stride_tail_seq
        if rem < 3:
            tl.store(tail_base + rem * 128 + d128, tl.load(raw_base + d128))
        else:
            # Register-only mean + GemmaRMSNorm + 64-dim partial RoPE (no global RAW hazard)
            d64 = tl.arange(0, 64)
            m0 = (
                tl.load(tail_base + half_d).to(tl.float32)
                + tl.load(tail_base + 128 + half_d).to(tl.float32)
                + tl.load(tail_base + 256 + half_d).to(tl.float32)
                + tl.load(raw_base + half_d).to(tl.float32)
            ) * 0.25
            m1 = (
                tl.load(tail_base + 32 + half_d).to(tl.float32)
                + tl.load(tail_base + 128 + 32 + half_d).to(tl.float32)
                + tl.load(tail_base + 256 + 32 + half_d).to(tl.float32)
                + tl.load(raw_base + 32 + half_d).to(tl.float32)
            ) * 0.25
            m_hi = (
                tl.load(tail_base + 64 + d64).to(tl.float32)
                + tl.load(tail_base + 128 + 64 + d64).to(tl.float32)
                + tl.load(tail_base + 256 + 64 + d64).to(tl.float32)
                + tl.load(raw_base + 64 + d64).to(tl.float32)
            ) * 0.25
            ss = (
                tl.sum(m0 * m0, axis=0)
                + tl.sum(m1 * m1, axis=0)
                + tl.sum(m_hi * m_hi, axis=0)
            )
            inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
            k0 = m0 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + half_d).to(tl.float32))
            k1 = m1 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 32 + half_d).to(tl.float32))
            k_hi = m_hi * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 64 + d64).to(tl.float32))

            first_pos = tl.maximum(rope_pos - 3, 0)
            c0 = tl.load(cos_ptr + first_pos * 64 + half_d).to(tl.float32)
            s0 = tl.load(sin_ptr + first_pos * 64 + half_d).to(tl.float32)
            c1 = tl.load(cos_ptr + first_pos * 64 + 32 + half_d).to(tl.float32)
            s1 = tl.load(sin_ptr + first_pos * 64 + 32 + half_d).to(tl.float32)

            page_id = kv_slot // PAGE_SIZE
            b_off = (kv_slot % PAGE_SIZE) // 4
            dst = idx_k_comp_cache_ptr + page_id * stride_comp_page + b_off * stride_comp_blk
            tl.store(dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
            tl.store(dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))
            tl.store(dst + 64 + d64, k_hi.to(tl.bfloat16))
    else:
        # QSA indexer Q norm + 64-dim partial RoPE (items N_Q_HEADS+2..N_Q_HEADS+5 -> heads 0..3)
        qh = item - (N_Q_HEADS + 2)
        d64 = tl.arange(0, 64)
        Q_IDX_OFF: tl.constexpr = N_Q_HEADS * 512 + 512
        q_base = qkv_idx_ptr + row * stride_qkv_row + Q_IDX_OFF + qh * 128
        q0_raw = tl.load(q_base + half_d).to(tl.float32)
        q1_raw = tl.load(q_base + 32 + half_d).to(tl.float32)
        q_hi_raw = tl.load(q_base + 64 + d64).to(tl.float32)
        ss = (
            tl.sum(q0_raw * q0_raw, axis=0)
            + tl.sum(q1_raw * q1_raw, axis=0)
            + tl.sum(q_hi_raw * q_hi_raw, axis=0)
        )
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
        q0 = q0_raw * inv_rms * (1.0 + tl.load(idx_q_norm_w_ptr + half_d).to(tl.float32))
        q1 = q1_raw * inv_rms * (1.0 + tl.load(idx_q_norm_w_ptr + 32 + half_d).to(tl.float32))
        q_hi = q_hi_raw * inv_rms * (1.0 + tl.load(idx_q_norm_w_ptr + 64 + d64).to(tl.float32))

        c0 = tl.load(cos_ptr + rope_pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + rope_pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)

        q_dst = idx_q_out_ptr + (row * 4 + qh) * 128
        tl.store(q_dst + half_d, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(q_dst + 32 + half_d, (q1 * c1 + q0 * s1).to(tl.bfloat16))
        tl.store(q_dst + 64 + d64, q_hi.to(tl.bfloat16))


@triton.jit
def _qwen4_qsa_idx_compress_prefill_kernel(
    qkv_idx_ptr,
    idx_k_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    query_start_loc_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slots_ptr,
    block_table_ptr,
    idx_k_comp_cache_ptr,
    idx_k_raw_tail_ptr,
    stride_qkv_row,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_tail_seq,
    eps,
    K_IDX_OFF: tl.constexpr = 2560,
    USE_ROW_COS_SIN: tl.constexpr = False,
    HAS_ROPE_POS: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    blk_slot = tl.program_id(1).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    chunk_len = q_end - q_start
    if chunk_len <= 0:
        return

    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    rope_delta = (
        tl.load(rope_positions_ptr + q_start).to(tl.int64) - start_pos if HAS_ROPE_POS else 0
    )
    end_pos = start_pos + chunk_len
    req_slot = tl.load(req_slots_ptr + q_start).to(tl.int64)

    first_comp_blk = start_pos // 4
    num_comp_blks = (end_pos // 4) - first_comp_blk
    if blk_slot >= num_comp_blks and blk_slot > 0:
        return

    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    half_d = tl.arange(0, 32)
    tail_base = idx_k_raw_tail_ptr + req_slot * stride_tail_seq

    if blk_slot < num_comp_blks:
        b = first_comp_blk + blk_slot
        b_pos = b * 4
        acc0 = tl.zeros([32], dtype=tl.float32)
        acc1 = tl.zeros([32], dtype=tl.float32)
        acc_hi = tl.zeros([64], dtype=tl.float32)
        for j in tl.static_range(0, 4):
            t_pos = b_pos + j
            if t_pos < start_pos:
                src = tail_base + j * 128
            else:
                src = qkv_idx_ptr + (q_start + (t_pos - start_pos)) * stride_qkv_row + K_IDX_OFF
            acc0 += tl.load(src + half_d).to(tl.float32)
            acc1 += tl.load(src + 32 + half_d).to(tl.float32)
            acc_hi += tl.load(src + 64 + d64).to(tl.float32)
        m0 = acc0 * 0.25
        m1 = acc1 * 0.25
        m_hi = acc_hi * 0.25
        ss = (
            tl.sum(m0 * m0, axis=0)
            + tl.sum(m1 * m1, axis=0)
            + tl.sum(m_hi * m_hi, axis=0)
        )
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
        k0 = m0 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + half_d).to(tl.float32))
        k1 = m1 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 32 + half_d).to(tl.float32))
        k_hi = m_hi * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 64 + d64).to(tl.float32))

        cos_idx = (
            tl.maximum(q_start, q_start + (b_pos - start_pos))
            if USE_ROW_COS_SIN
            else tl.maximum(0, b_pos + rope_delta)
        )
        c0 = tl.load(cos_ptr + cos_idx * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + cos_idx * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)

        p_idx = b // 4
        b_off = b % 4
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        dst = idx_k_comp_cache_ptr + phys_page * stride_comp_page + b_off * stride_comp_blk
        tl.store(dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))
        tl.store(dst + 64 + d64, k_hi.to(tl.bfloat16))

    # Only blk_slot == 0 touches idx_k_raw_tail (reads above, then writes trailing tokens here)
    if blk_slot == 0:
        rem = end_pos % 4
        tail_start = end_pos - rem
        for j in tl.static_range(0, 3):
            if j < rem:
                t_pos = tail_start + j
                if t_pos >= start_pos:
                    vec = tl.load(
                        qkv_idx_ptr
                        + (q_start + (t_pos - start_pos)) * stride_qkv_row
                        + K_IDX_OFF
                        + d128
                    )
                    tl.store(tail_base + j * 128 + d128, vec)


@triton.jit
def _qwen4_qsa_idx_score_decode_kernel(
    idx_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    scores_out_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    num_active_rows,
    score_cols,
    BLOCK_B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    b_offs = tile * BLOCK_B + tl.arange(0, BLOCK_B)
    in_cols = b_offs < score_cols

    if row >= num_active_rows:
        tl.store(
            scores_out_ptr + row * stride_scores_row + b_offs,
            tl.full([BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=in_cols,
        )
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    n_valid = seq_len // 4
    valid = b_offs < n_valid
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = idx_q_ptr + row * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)
    s = tl.where(valid, s, -1.0e30)
    tl.store(scores_out_ptr + row * stride_scores_row + b_offs, s, mask=in_cols)


@triton.jit
def _qwen4_qsa_idx_score_hist_decode_kernel(
    idx_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    scores_out_ptr,
    hist_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    num_active_rows,
    score_cols,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Fused QSA Block-4 decode scorer + 12-bit (4096-bin) radix histogram.

    Skips tiles past ``n_valid = seq_len // 4`` with zero HBM traffic and omits
    bin 0 (``s == 0.0``) from global atomics to eliminate contention; bin 0's
    count is reconstructed exactly in ``_qwen4_qsa_idx_radix_thresh_kernel``.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    n_valid = seq_len // 4
    if tile * BLOCK_B >= n_valid:
        return

    b_offs = tile * BLOCK_B + tl.arange(0, BLOCK_B)
    valid = b_offs < n_valid
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = idx_q_ptr + row * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)

    tl.store(scores_out_ptr + row * stride_scores_row + b_offs, s, mask=valid)
    u = s.to(tl.uint32, bitcast=True)
    bins = ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32)
    tl.atomic_add(hist_ptr + row * NUM_BINS + bins, 1, mask=valid & (bins > 0))


@triton.jit
def _qwen4_qsa_idx_radix_thresh_kernel(
    hist_ptr,
    seq_lens_ptr,
    meta_ptr,
    num_active_rows,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    """Single-CTA per-row radix threshold finder + inline histogram reset."""
    row = tl.program_id(0).to(tl.int64)
    bin_ids = tl.arange(0, NUM_BINS)
    h = tl.load(hist_ptr + row * NUM_BINS + bin_ids)
    # Reset histogram in place so the next layer sees a clean zero buffer.
    tl.store(hist_ptr + row * NUM_BINS + bin_ids, tl.zeros([NUM_BINS], dtype=tl.int32))

    if row >= num_active_rows:
        tl.store(meta_ptr + row * 4 + 0, 0)
        tl.store(meta_ptr + row * 4 + 1, 0)
        tl.store(meta_ptr + row * 4 + 2, 0)
        tl.store(meta_ptr + row * 4 + 3, 0)
        return

    n_valid = (tl.load(seq_lens_ptr + row) // 4).to(tl.int32)
    pos_total = tl.sum(h, axis=0)
    h = tl.where(bin_ids == 0, tl.maximum(n_valid - pos_total, 0), h)

    total = tl.sum(h, axis=0)
    pref = tl.cumsum(h, axis=0)
    suf_inc = total - pref + h
    suf_exc = total - pref

    cand = tl.where(suf_inc >= TOPK, bin_ids, -1)
    b_thresh = tl.maximum(tl.max(cand, axis=0), 0)
    n_gt = tl.sum(tl.where(bin_ids == b_thresh, suf_exc, 0), axis=0)

    tl.store(meta_ptr + row * 4 + 0, b_thresh)
    tl.store(meta_ptr + row * 4 + 1, n_gt)
    tl.store(meta_ptr + row * 4 + 2, 0)
    tl.store(meta_ptr + row * 4 + 3, 0)


@triton.jit
def _qwen4_qsa_idx_radix_gather_kernel(
    scores_ptr,
    seq_lens_ptr,
    meta_ptr,
    out_idx_ptr,
    stride_s_row,
    stride_o_row,
    num_active_rows,
    score_cols,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Parallel early-exit gather of Top-K compressed block indices."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    n_valid = tl.load(seq_lens_ptr + row).to(tl.int64) // 4
    if tile * BLOCK >= n_valid:
        return

    offs = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_valid
    b_thresh = tl.load(meta_ptr + row * 4 + 0)
    n_gt = tl.load(meta_ptr + row * 4 + 1)
    n_eq_need = TOPK - n_gt

    s = tl.load(scores_ptr + row * stride_s_row + offs, mask=mask, other=-1.0e30)
    u = s.to(tl.uint32, bitcast=True)
    is_valid = mask & (s >= 0.0)
    b = tl.where(is_valid, ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32), -1)

    is_gt = is_valid & (b > b_thresh)
    cnt_gt = tl.sum(is_gt.to(tl.int32))
    if cnt_gt > 0:
        base_gt = tl.atomic_add(meta_ptr + row * 4 + 2, cnt_gt)
        pos_gt = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_idx_ptr + row * stride_o_row + pos_gt,
            offs.to(tl.int32),
            mask=is_gt & (pos_gt < TOPK),
        )

    is_eq = is_valid & (b == b_thresh)
    cnt_eq = tl.sum(is_eq.to(tl.int32))
    if cnt_eq > 0:
        base_eq = tl.atomic_add(meta_ptr + row * 4 + 3, cnt_eq)
        if base_eq < n_eq_need:
            pos_eq = base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            store_m = is_eq & (pos_eq < n_eq_need)
            tl.store(
                out_idx_ptr + row * stride_o_row + n_gt + pos_eq,
                offs.to(tl.int32),
                mask=store_m,
            )


@triton.jit
def _qwen4_paged_gqa_decode_sparse_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    topk_blocks_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, 256)

    lse_slot = (row * N_Q_HEADS + head) * NUM_SPLITS + split_id
    out_base = partial_out_ptr + lse_slot * 256

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    if seq_len <= BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(num_pages, p_start + pages_per_split)
        if p_start >= p_end:
            tl.store(partial_lse_ptr + lse_slot, -1.0e30)
            tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
            return
        for p_idx in range(p_start, p_end):
            phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            valid = tok_pos < seq_len
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1)
            scores = tl.where(valid, scores, -1.0e30)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
    else:
        # Sparse Top-512 compressed blocks (= 2048 tokens) distributed across NUM_SPLITS
        blks_per_split: tl.constexpr = TOPK_BLOCKS // NUM_SPLITS
        k_start = split_id * blks_per_split
        tok16 = tl.arange(0, 16)
        blk_step = tok16 // 4
        in_blk = tok16 % 4
        for it in range(0, blks_per_split // 4):
            k_base = k_start + it * 4
            b_ids = tl.load(topk_blocks_ptr + row * stride_tb_row + k_base + blk_step).to(tl.int64)
            p_idx16 = b_ids // 4
            p_off16 = (b_ids % 4) * 4 + in_blk
            phys_p16 = tl.load(block_table_ptr + row * stride_bt_row + p_idx16).to(tl.int64)
            k = tl.load(
                k_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            ).to(tl.float32)
            v = tl.load(
                v_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            ).to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        # Trailing open-group tokens (seq_len % 4 in 1..3) handled by split 0
        if split_id == 0:
            rem = seq_len % 4
            if rem > 0:
                tail_start = seq_len - rem
                p_last = tail_start // PAGE_SIZE
                tail_off = tail_start % PAGE_SIZE
                phys_last = tl.load(block_table_ptr + row * stride_bt_row + p_last).to(tl.int64)
                t4 = tl.arange(0, 4)
                v_tail = t4 < rem
                k_t = tl.load(
                    k_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + t4[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                ).to(tl.float32)
                v_t = tl.load(
                    v_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + t4[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                ).to(tl.float32)
                scores_t = tl.where(v_tail, tl.sum(k_t * q[None, :], axis=1), -1.0e30)
                m_ij = tl.max(scores_t, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(v_tail, tl.exp(scores_t - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc = acc * alpha + tl.sum(p[:, None] * v_t, axis=0)
                m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_base + d, acc * inv_l)
    tl.store(partial_lse_ptr + lse_slot, tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30))


@triton.jit
def _qwen4_paged_gqa_decode_sparse_splitk_grouped_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    topk_blocks_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
):
    """GQA-grouped sparse/dense decode: loads shared KV once per 16-head group via Tensor Cores."""
    row = tl.program_id(0).to(tl.int64)
    h_grp = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    h_offs = h_grp * 16 + tl.arange(0, 16)
    h_valid = h_offs < N_Q_HEADS
    d = tl.arange(0, 256)

    lse_slot = (row * N_Q_HEADS + h_offs) * NUM_SPLITS + split_id
    out_ptrs = partial_out_ptr + lse_slot[:, None] * 256 + d[None, :]

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_valid)
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    q_bf16 = tl.load(
        q_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)

    if seq_len <= BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(num_pages, p_start + pages_per_split)
        if p_start >= p_end:
            tl.store(
                partial_lse_ptr + lse_slot,
                tl.full([16], -1.0e30, dtype=tl.float32),
                mask=h_valid,
            )
            tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
            return
        for p_idx in range(p_start, p_end):
            phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            valid = tok_pos < seq_len
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
            scores = tl.where(valid[None, :], scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    else:
        blks_per_split: tl.constexpr = TOPK_BLOCKS // NUM_SPLITS
        k_start = split_id * blks_per_split
        tok16 = tl.arange(0, 16)
        blk_step = tok16 // 4
        in_blk = tok16 % 4
        for it in range(0, blks_per_split // 4):
            k_base = k_start + it * 4
            b_ids = tl.load(topk_blocks_ptr + row * stride_tb_row + k_base + blk_step).to(tl.int64)
            p_idx16 = b_ids // 4
            p_off16 = (b_ids % 4) * 4 + in_blk
            phys_p16 = tl.load(block_table_ptr + row * stride_bt_row + p_idx16).to(tl.int64)
            k = tl.load(
                k_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        if split_id == 0:
            rem = seq_len % 4
            if rem > 0:
                tail_start = seq_len - rem
                p_last = tail_start // PAGE_SIZE
                tail_off = tail_start % PAGE_SIZE
                phys_last = tl.load(block_table_ptr + row * stride_bt_row + p_last).to(tl.int64)
                t16 = tl.arange(0, 16)
                v_tail = t16 < rem
                safe_t = tl.where(v_tail, t16, 0)
                k_t = tl.load(
                    k_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + safe_t[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                )
                v_t = tl.load(
                    v_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + safe_t[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                )
                scores_t = tl.where(v_tail[None, :], tl.dot(q_bf16, tl.trans(k_t)) * 0.0625, -1.0e30)
                m_ij = tl.max(scores_t, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(v_tail[None, :], tl.exp(scores_t - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
                m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_ptrs, acc * inv_l[:, None], mask=h_valid[:, None])
    tl.store(
        partial_lse_ptr + lse_slot,
        tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30),
        mask=h_valid,
    )


def qwen4_attn_prologue_with_idx_decode(
    qkv_idx: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    idx_k_raw_tail: torch.Tensor,
    *,
    num_active_rows: int,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    idx_q_out: torch.Tensor,
    write_idx_q: bool = False,
    page_size: int = 16,
    eps: float = 1e-6,
    n_q_heads: int = 3,
    rope_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = qkv_idx.shape[0]
    n_items = (n_q_heads + 6) if write_idx_q else (n_q_heads + 2)
    eff_rope_positions = positions if rope_positions is None else rope_positions
    _qwen4_attn_prologue_with_idx_decode_kernel[(rows, n_items)](
        qkv_idx,
        q_norm_w,
        k_norm_w,
        idx_q_norm_w,
        idx_k_norm_w,
        cos,
        sin,
        positions,
        eff_rope_positions,
        req_slots,
        slot_mapping,
        q_out,
        gate_out,
        k_cache,
        v_cache,
        idx_k_comp_cache,
        idx_k_raw_tail,
        idx_q_out,
        qkv_idx.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        idx_k_comp_cache.stride(0),
        idx_k_comp_cache.stride(1),
        idx_k_raw_tail.stride(0),
        eps,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return q_out[:rows], gate_out[:rows], idx_q_out[:rows]


def qwen4_qsa_idx_compress_prefill(
    qkv_idx: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    block_table: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    idx_k_raw_tail: torch.Tensor,
    *,
    num_seqs: int,
    max_seq_len: int,
    eps: float = 1e-6,
    n_q_heads: int = 3,
    use_row_cos_sin: bool = False,
    rope_positions: torch.Tensor | None = None,
) -> None:
    max_blks = max(1, (max_seq_len + 3) // 4 + 1)
    has_rope_pos = rope_positions is not None
    _qwen4_qsa_idx_compress_prefill_kernel[(num_seqs, max_blks)](
        qkv_idx,
        idx_k_norm_w,
        cos,
        sin,
        query_start_loc,
        positions,
        rope_positions if rope_positions is not None else positions,
        req_slots,
        block_table,
        idx_k_comp_cache,
        idx_k_raw_tail,
        qkv_idx.stride(0),
        block_table.stride(0),
        idx_k_comp_cache.stride(0),
        idx_k_comp_cache.stride(1),
        idx_k_raw_tail.stride(0),
        eps,
        K_IDX_OFF=n_q_heads * 512 + 1024,
        USE_ROW_COS_SIN=use_row_cos_sin,
        HAS_ROPE_POS=has_rope_pos,
        num_warps=4,
    )


def qwen4_paged_gqa_decode_sparse_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_active_rows: int,
    max_seq_len: int,
    scores_buf: torch.Tensor,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
    out_buf: torch.Tensor,
    hist_buf: torch.Tensor | None = None,
    meta_buf: torch.Tensor | None = None,
    topk_buf: torch.Tensor | None = None,
    topk_blocks: int = 512,
    budget: int = 2048,
    num_splits: int = 8,
    page_size: int = 16,
    n_q_heads: int = 3,
) -> torch.Tensor:
    rows = q.shape[0]
    score_cols = max(topk_blocks, triton.cdiv(max(1, max_seq_len // 4), 64) * 64)
    score_cols = min(score_cols, scores_buf.shape[1])
    if (
        hist_buf is not None
        and meta_buf is not None
        and topk_buf is not None
        and hist_buf.shape[1] == 4096
        and topk_buf.shape[1] >= topk_blocks
    ):
        _qwen4_qsa_idx_score_hist_decode_kernel[(rows, triton.cdiv(score_cols, 64))](
            idx_q,
            idx_k_comp_cache,
            block_table,
            seq_lens,
            scores_buf,
            hist_buf,
            block_table.stride(0),
            idx_k_comp_cache.stride(0),
            idx_k_comp_cache.stride(1),
            scores_buf.stride(0),
            num_active_rows,
            score_cols,
            NUM_BINS=4096,
            SHIFT=19,
            BLOCK_B=64,
            num_warps=4,
        )
        _qwen4_qsa_idx_radix_thresh_kernel[(rows,)](
            hist_buf,
            seq_lens,
            meta_buf,
            num_active_rows,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            num_warps=8,
        )
        topk_idx = topk_buf[:rows, :topk_blocks]
        _qwen4_qsa_idx_radix_gather_kernel[(rows, triton.cdiv(score_cols, 1024))](
            scores_buf,
            seq_lens,
            meta_buf,
            topk_idx,
            scores_buf.stride(0),
            topk_idx.stride(0),
            num_active_rows,
            score_cols,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            SHIFT=19,
            BLOCK=1024,
            num_warps=4,
        )
    else:
        _qwen4_qsa_idx_score_decode_kernel[(rows, triton.cdiv(score_cols, 64))](
            idx_q,
            idx_k_comp_cache,
            block_table,
            seq_lens,
            scores_buf,
            block_table.stride(0),
            idx_k_comp_cache.stride(0),
            idx_k_comp_cache.stride(1),
            scores_buf.stride(0),
            num_active_rows,
            score_cols,
            BLOCK_B=64,
            num_warps=4,
        )
        topk_idx = torch.topk(
            scores_buf[:rows, :score_cols], k=topk_blocks, dim=-1, sorted=False
        ).indices.to(torch.int32)
    if n_q_heads >= 4 and page_size == 16 and rows >= 2 and topk_blocks % (num_splits * 4) == 0:
        _qwen4_paged_gqa_decode_sparse_splitk_grouped_kernel[
            (rows, triton.cdiv(n_q_heads, 16), num_splits)
        ](
            q,
            k_cache,
            v_cache,
            block_table,
            topk_idx,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            topk_idx.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            TOPK_BLOCKS=topk_blocks,
            BUDGET=budget,
            num_warps=4,
        )
    else:
        _qwen4_paged_gqa_decode_sparse_splitk_kernel[(rows, n_q_heads, num_splits)](
            q,
            k_cache,
            v_cache,
            block_table,
            topk_idx,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            topk_idx.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            TOPK_BLOCKS=topk_blocks,
            BUDGET=budget,
            num_warps=4,
        )
    _qwen4_paged_gqa_decode_reduce_gated_kernel[(rows, n_q_heads)](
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


def qwen4_attn_prologue(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    num_active_rows: int,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    page_size: int = 16,
    eps: float = 1e-6,
    n_q_heads: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = qkv.shape[0]
    _qwen4_attn_prologue_kernel[(rows, n_q_heads + 1)](
        qkv,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        positions,
        slot_mapping,
        q_out,
        gate_out,
        k_cache,
        v_cache,
        qkv.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        eps,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return q_out[:rows], gate_out[:rows]


@triton.jit
def _qwen4_paged_gqa_decode_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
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

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k_ptrs = (
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_base + d, acc * inv_l)
    tl.store(partial_lse_ptr + lse_slot, tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30))


@triton.jit
def _qwen4_paged_gqa_decode_reduce_gated_kernel(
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
    out_base = out_ptr + (row * N_Q_HEADS + head) * 256
    if row >= num_active_rows:
        tl.store(out_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_base = (row * N_Q_HEADS + head) * NUM_SPLITS
    lses = tl.load(partial_lse_ptr + lse_base + s_offs)
    m = tl.max(lses, axis=0)
    w = tl.where(lses > -1.0e20, tl.exp(lses - m), 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

    acc = tl.zeros([256], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(partial_lse_ptr + lse_base + s)
        ws = tl.where(lse_s > -1.0e20, tl.exp(lse_s - m) / tl.maximum(w_sum, 1.0e-30), 0.0)
        p_out = tl.load(partial_out_ptr + (lse_base + s) * 256 + d)
        acc += ws * p_out
    _ = w_norm

    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    tl.store(out_base + d, (acc * tl.sigmoid(g)).to(tl.bfloat16))


@triton.jit
def _qwen4_paged_gqa_decode_gated_nosplit_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Single-pass fused GQA decode + sigmoid gate for high-batch decode (rows >= 64)."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    out_base = out_ptr + (row * N_Q_HEADS + head) * 256
    if row >= num_active_rows:
        tl.store(out_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    p_offs = tl.arange(0, PAGE_SIZE)

    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    tl.store(out_base + d, ((acc * inv_l) * tl.sigmoid(g)).to(tl.bfloat16))


@triton.jit
def _qwen4_paged_gqa_decode_splitk_grouped_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """GQA-grouped split-K decode sharing each K/V page load across up to 16 Q heads."""
    row = tl.program_id(0).to(tl.int64)
    h_grp = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    h_offs = h_grp * 16 + tl.arange(0, 16)
    h_valid = h_offs < N_Q_HEADS
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    lse_slot = (row * N_Q_HEADS + h_offs) * NUM_SPLITS + split_id
    out_ptrs = partial_out_ptr + lse_slot[:, None] * 256 + d[None, :]

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_valid)
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)
    if p_start >= p_end:
        tl.store(partial_lse_ptr + lse_slot, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_valid)
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
        return

    q_bf16 = tl.load(
        q_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_ptrs, acc * inv_l[:, None], mask=h_valid[:, None])
    tl.store(
        partial_lse_ptr + lse_slot,
        tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30),
        mask=h_valid,
    )


@triton.jit
def _qwen4_paged_gqa_decode_gated_nosplit_grouped_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Single-pass GQA-grouped decode + sigmoid gate for high-batch TP<=4 decode."""
    row = tl.program_id(0).to(tl.int64)
    h_grp = tl.program_id(1).to(tl.int64)
    h_offs = h_grp * 16 + tl.arange(0, 16)
    h_valid = h_offs < N_Q_HEADS
    d = tl.arange(0, 256)
    out_ptrs = out_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :]
    if row >= num_active_rows:
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.bfloat16), mask=h_valid[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    p_offs = tl.arange(0, PAGE_SIZE)

    q_bf16 = tl.load(
        q_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(out_ptrs, ((acc * inv_l[:, None]) * tl.sigmoid(g)).to(tl.bfloat16), mask=h_valid[:, None])


def qwen4_paged_gqa_decode_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_active_rows: int,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
    out_buf: torch.Tensor,
    num_splits: int = 8,
    page_size: int = 16,
    n_q_heads: int = 3,
) -> torch.Tensor:
    rows = q.shape[0]
    use_grouped = n_q_heads >= 4 and page_size == 16 and rows >= 2
    if rows >= 64:
        if use_grouped:
            _qwen4_paged_gqa_decode_gated_nosplit_grouped_kernel[
                (rows, triton.cdiv(n_q_heads, 16))
            ](
                q,
                gate,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                out_buf,
                block_table.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                num_active_rows,
                N_Q_HEADS=n_q_heads,
                PAGE_SIZE=page_size,
                num_warps=4,
            )
            return out_buf[:rows]
        _qwen4_paged_gqa_decode_gated_nosplit_kernel[(rows, n_q_heads)](
            q,
            gate,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            out_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
        return out_buf[:rows]
    if use_grouped:
        _qwen4_paged_gqa_decode_splitk_grouped_kernel[
            (rows, triton.cdiv(n_q_heads, 16), num_splits)
        ](
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
    else:
        _qwen4_paged_gqa_decode_splitk_kernel[(rows, n_q_heads, num_splits)](
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
    _qwen4_paged_gqa_decode_reduce_gated_kernel[(rows, n_q_heads)](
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
def _qwen4_paged_gqa_prefill_varlen_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    # Find seq_idx via binary/linear scan? We pass row_seq_ids directly via query_start_loc_ptr!
    seq_idx = tl.load(query_start_loc_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    kv_len = pos + 1
    num_pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE

    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)
    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < kv_len
        k_ptrs = (
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    out = (acc * inv_l) * tl.sigmoid(g)
    tl.store(out_ptr + (row * N_Q_HEADS + head) * 256 + d, out.to(tl.bfloat16))


@triton.jit
def _qwen4_paged_gqa_prefill_tiled_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    offs_m = tl.arange(0, BLOCK_M)
    rows = m_start + offs_m
    valid_m = rows < q_end
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    q_pos = tl.load(positions_ptr + rows, mask=valid_m, other=0).to(tl.int64)
    max_q_pos = tl.max(tl.where(valid_m, q_pos, 0), axis=0)
    num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE

    q = tl.load(
        q_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    q_scaled = (q.to(tl.float32) * 0.0625).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        scores = tl.dot(q_scaled, tl.trans(k))
        causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
        scores = tl.where(causal_mask, scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    out = (acc * inv_l[:, None]) * tl.sigmoid(g)
    tl.store(
        out_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        out.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_qsa_idx_tile_q_prefill_kernel(
    qkv_idx_ptr,
    idx_q_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    query_start_loc_ptr,
    positions_ptr,
    tile_q_out_ptr,
    stride_qkv_row,
    max_q_blks,
    BLOCK_M: tl.constexpr,
    Q_IDX_OFF: tl.constexpr = 2048,
    USE_ROW_COS_SIN: tl.constexpr = False,
):
    """Compute mean normed+RoPE indexer Q [4, 128] per BLOCK_M prefill query tile."""
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    qh = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return
    m_end = tl.minimum(m_start + BLOCK_M, q_end)
    cnt = m_end - m_start

    half_d = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    qw0 = 1.0 + tl.load(idx_q_norm_w_ptr + half_d).to(tl.float32)
    qw1 = 1.0 + tl.load(idx_q_norm_w_ptr + 32 + half_d).to(tl.float32)
    qw_hi = 1.0 + tl.load(idx_q_norm_w_ptr + 64 + d64).to(tl.float32)

    acc0 = tl.zeros([32], dtype=tl.float32)
    acc1 = tl.zeros([32], dtype=tl.float32)
    acc_hi = tl.zeros([64], dtype=tl.float32)
    for r in range(m_start, m_end):
        cos_idx = r if USE_ROW_COS_SIN else tl.load(positions_ptr + r).to(tl.int64)
        base = qkv_idx_ptr + r * stride_qkv_row + Q_IDX_OFF + qh * 128
        r0 = tl.load(base + half_d).to(tl.float32)
        r1 = tl.load(base + 32 + half_d).to(tl.float32)
        r_hi = tl.load(base + 64 + d64).to(tl.float32)
        ss = tl.sum(r0 * r0, axis=0) + tl.sum(r1 * r1, axis=0) + tl.sum(r_hi * r_hi, axis=0)
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + 1.0e-6)
        q0 = r0 * inv_rms * qw0
        q1 = r1 * inv_rms * qw1
        q_hi = r_hi * inv_rms * qw_hi
        c0 = tl.load(cos_ptr + cos_idx * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + cos_idx * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)
        acc0 += q0 * c0 - q1 * s0
        acc1 += q1 * c1 + q0 * s1
        acc_hi += q_hi

    inv_cnt = 1.0 / cnt.to(tl.float32)
    tile_id = seq_idx * max_q_blks + q_blk
    dst = tile_q_out_ptr + (tile_id * 4 + qh) * 128
    tl.store(dst + half_d, (acc0 * inv_cnt).to(tl.bfloat16))
    tl.store(dst + 32 + half_d, (acc1 * inv_cnt).to(tl.bfloat16))
    tl.store(dst + 64 + d64, (acc_hi * inv_cnt).to(tl.bfloat16))


@triton.jit
def _qwen4_qsa_idx_score_prefill_tiles_kernel(
    tile_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    scores_out_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BUDGET: tl.constexpr,
):
    tile_id = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks

    b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    in_cols = b_offs < score_cols

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        tl.store(
            scores_out_ptr + tile_id * stride_scores_row + b_offs,
            tl.full([BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=in_cols,
        )
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    min_q_pos = tl.load(positions_ptr + m_start).to(tl.int64)
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        tl.store(
            scores_out_ptr + tile_id * stride_scores_row + b_offs,
            tl.full([BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=in_cols,
        )
        return

    n_valid = (max_q_pos + 1) // 4
    valid = b_offs < n_valid
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = tile_q_ptr + tile_id * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)
    # Force current tile's own blocks into Top-512 so local causal window is 100% exact
    is_local_tile = valid & ((b_offs * 4 + 3) >= min_q_pos)
    s = tl.where(is_local_tile, 1.0e20, tl.where(valid, s, -1.0e30))
    tl.store(scores_out_ptr + tile_id * stride_scores_row + b_offs, s, mask=in_cols)


@triton.jit
def _qwen4_paged_gqa_prefill_sparse_tiled_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    tile_topk_blocks_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    max_q_blks,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
):
    """Tiled Tensor-Core FlashAttention-2 QSA prefill with Block-4 Top-512 sparsity for pos >= BUDGET."""
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    offs_m = tl.arange(0, BLOCK_M)
    rows = m_start + offs_m
    valid_m = rows < q_end
    d = tl.arange(0, 256)

    q_pos = tl.load(positions_ptr + rows, mask=valid_m, other=0).to(tl.int64)
    max_q_pos = tl.max(tl.where(valid_m, q_pos, 0), axis=0)

    q = tl.load(
        q_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    q_scaled = (q.to(tl.float32) * 0.0625).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)

    if max_q_pos < BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
        for p_idx in range(0, num_pages):
            phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    else:
        tile_id = seq_idx * max_q_blks + q_blk
        tok16 = tl.arange(0, 16)
        blk_step = tok16 // 4
        in_blk = tok16 % 4
        for it in range(0, TOPK_BLOCKS // 4):
            k_base = it * 4
            b_ids = tl.load(
                tile_topk_blocks_ptr + tile_id * stride_tb_row + k_base + blk_step
            ).to(tl.int64)
            tok_pos = b_ids * 4 + in_blk
            p_idx16 = b_ids // 4
            p_off16 = (b_ids % 4) * 4 + in_blk
            phys_p16 = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx16).to(tl.int64)
            k = tl.load(
                k_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        # Trailing open-group tokens ((max_q_pos + 1) % 4 in 1..3)
        rem = (max_q_pos + 1) % 4
        if rem > 0:
            tail_start = (max_q_pos + 1) - rem
            p_last = tail_start // PAGE_SIZE
            tail_off = tail_start % PAGE_SIZE
            phys_last = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_last).to(tl.int64)
            valid_t = tok16 < rem
            safe_off = tl.where(valid_t, tail_off + tok16, 0)
            tok_pos_t = tail_start + tok16
            k_t = tl.load(
                k_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            v_t = tl.load(
                v_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            scores_t = tl.dot(q_scaled, tl.trans(k_t))
            causal_t = (
                (tok_pos_t[None, :] <= q_pos[:, None]) & valid_m[:, None] & valid_t[None, :]
            )
            scores_t = tl.where(causal_t, scores_t, -1.0e30)
            m_ij = tl.max(scores_t, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_t, tl.exp(scores_t - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    out = (acc * inv_l[:, None]) * tl.sigmoid(g)
    tl.store(
        out_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        out.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    tile_topk_blocks_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    max_q_blks,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BM_SUB: tl.constexpr,
    GH_REAL: tl.constexpr,
    GH_PAD: tl.constexpr,
    BN_BLKS: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
    DENSE_ONLY: tl.constexpr = False,
    USE_EXP2: tl.constexpr = True,
):
    """GQA-grouped sparse/dense QSA prefill sharing each K/V load across GH_REAL Q heads.

    Packs ``(BM_SUB tokens) x (GH_PAD heads)`` Q-rows per CTA (64 for TP=4/8, 128 for TP=2
    GQA-8), deduplicates Block-4 top-k & page-table loads 4x, and uses hardware ``exp2``.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    q_sub_idx = tl.program_id(1).to(tl.int64)
    h_grp = tl.program_id(2).to(tl.int64)

    SUBS_PER_TILE: tl.constexpr = BLOCK_M // BM_SUB
    q_blk = q_sub_idx // SUBS_PER_TILE
    sub_id = q_sub_idx % SUBS_PER_TILE

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M + sub_id * BM_SUB
    if m_start >= q_end:
        return

    QM_ROWS: tl.constexpr = BM_SUB * GH_PAD
    qm_offs = tl.arange(0, QM_ROWS)
    m_local = qm_offs // GH_PAD
    h_local = qm_offs % GH_PAD
    rows = m_start + m_local
    heads = h_grp * GH_REAL + h_local
    valid_m = (rows < q_end) & (h_local < GH_REAL) & (heads < N_Q_HEADS)
    d = tl.arange(0, 256)

    q_pos = tl.load(positions_ptr + rows, mask=valid_m, other=0).to(tl.int64)
    max_q_pos_sub = tl.max(tl.where(valid_m, q_pos, 0), axis=0)
    m_tile_last = tl.minimum(q_start + (q_blk + 1) * BLOCK_M, q_end) - 1
    max_q_pos_tile = tl.load(positions_ptr + m_tile_last).to(tl.int64)

    q = tl.load(
        q_ptr + (rows[:, None] * N_Q_HEADS + heads[:, None]) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    sm_scale: tl.constexpr = 0.0625 * 1.4426950408889634 if USE_EXP2 else 0.0625
    q_scaled = (q.to(tl.float32) * sm_scale).to(tl.bfloat16)

    m_i = tl.full([QM_ROWS], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([QM_ROWS], dtype=tl.float32)
    acc = tl.zeros([QM_ROWS, 256], dtype=tl.float32)

    if DENSE_ONLY or max_q_pos_tile < BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (max_q_pos_sub + 1 + PAGE_SIZE - 1) // PAGE_SIZE
        for p_idx in range(0, num_pages):
            phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(causal, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    else:
        tile_id = seq_idx * max_q_blks + q_blk
        BN_TOK: tl.constexpr = BN_BLKS * 4
        blk_offs = tl.arange(0, BN_BLKS)
        in_blk = tl.arange(0, 4)
        bt_base = block_table_ptr + seq_idx * stride_bt_row
        tb_base = tile_topk_blocks_ptr + tile_id * stride_tb_row
        for it in range(0, TOPK_BLOCKS // BN_BLKS):
            b_ids_blk = tl.load(tb_base + it * BN_BLKS + blk_offs).to(tl.int64)
            p_idx_blk = b_ids_blk // 4
            p_off_blk = (b_ids_blk % 4) * 4
            phys_blk = tl.load(bt_base + p_idx_blk).to(tl.int64)
            tok_pos = (b_ids_blk[:, None] * 4 + in_blk[None, :]).reshape([BN_TOK])
            row_ptrs = (
                phys_blk[:, None] * stride_kv_page
                + (p_off_blk[:, None] + in_blk[None, :]) * stride_kv_tok
            ).reshape([BN_TOK])
            k = tl.load(k_cache_ptr + row_ptrs[:, None] + d[None, :])
            v = tl.load(v_cache_ptr + row_ptrs[:, None] + d[None, :])
            scores = tl.dot(q_scaled, tl.trans(k))
            causal = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(causal, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        rem = (max_q_pos_tile + 1) % 4
        if rem > 0:
            tok16 = tl.arange(0, 16)
            tail_start = (max_q_pos_tile + 1) - rem
            p_last = tail_start // PAGE_SIZE
            tail_off = tail_start % PAGE_SIZE
            phys_last = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_last).to(tl.int64)
            valid_t = tok16 < rem
            safe_off = tl.where(valid_t, tail_off + tok16, 0)
            tok_pos_t = tail_start + tok16
            k_t = tl.load(
                k_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            v_t = tl.load(
                v_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            scores_t = tl.dot(q_scaled, tl.trans(k_t))
            causal_t = (
                (tok_pos_t[None, :] <= q_pos[:, None]) & valid_m[:, None] & valid_t[None, :]
            )
            scores_t = tl.where(causal_t, scores_t, -1.0e30)
            m_ij = tl.max(scores_t, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(causal_t, tl.math.exp2(scores_t - m_new[:, None]), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(causal_t, tl.exp(scores_t - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (rows[:, None] * N_Q_HEADS + heads[:, None]) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    out = (acc * inv_l[:, None]) * tl.sigmoid(g)
    tl.store(
        out_ptr + (rows[:, None] * N_Q_HEADS + heads[:, None]) * 256 + d[None, :],
        out.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_qsa_idx_score_prefill_tc_grouped_kernel(
    tile_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    scores_out_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BUDGET: tl.constexpr,
):
    """Tensor-Core grouped QSA prefill scorer: shares one compressed-K load across 32 Q-tiles."""
    seq_idx = tl.program_id(0).to(tl.int64)
    tg = tl.program_id(1).to(tl.int64)
    b_tile = tl.program_id(2).to(tl.int64)

    t_offs = tg * TILES_PER_CTA + tl.arange(0, TILES_PER_CTA)
    in_t = t_offs < max_q_blks
    b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    in_cols = b_offs < score_cols
    tile_ids = seq_idx * max_q_blks + t_offs
    out_mask = in_t[:, None] & in_cols[None, :]

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_starts = q_start + t_offs * BLOCK_M
    valid_t = in_t & (m_starts < q_end)
    m_lasts = tl.minimum(m_starts + BLOCK_M, q_end) - 1
    safe_ml = tl.where(valid_t, m_lasts, q_start)
    safe_ms = tl.where(valid_t, m_starts, q_start)
    max_q_pos = tl.load(positions_ptr + safe_ml, mask=valid_t, other=0).to(tl.int64)
    min_q_pos = tl.load(positions_ptr + safe_ms, mask=valid_t, other=0).to(tl.int64)
    active_t = valid_t & (max_q_pos >= BUDGET)

    group_max_pos = tl.max(tl.where(active_t, max_q_pos, 0), axis=0)
    group_n_valid = (group_max_pos + 1) // 4
    if group_max_pos < BUDGET or b_tile * BLOCK_B >= group_n_valid:
        tl.store(
            scores_out_ptr + tile_ids[:, None] * stride_scores_row + b_offs[None, :],
            tl.full([TILES_PER_CTA, BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=out_mask,
        )
        return

    valid_b = (b_offs < group_n_valid) & in_cols
    safe_b = tl.where(valid_b, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid_b[:, None],
        other=0.0,
    )

    acc = tl.zeros([TILES_PER_CTA, BLOCK_B], dtype=tl.float32)
    for h in tl.static_range(0, 4):
        qh = tl.load(
            tile_q_ptr + (tile_ids[:, None] * 4 + h) * 128 + d128[None, :],
            mask=active_t[:, None],
            other=0.0,
        )
        acc += tl.maximum(tl.dot(qh, tl.trans(k_comp)), 0.0)

    n_valid_t = (max_q_pos + 1) // 4
    in_bounds = active_t[:, None] & (b_offs[None, :] < n_valid_t[:, None]) & in_cols[None, :]
    is_local = in_bounds & ((b_offs[None, :] * 4 + 3) >= min_q_pos[:, None])
    s = tl.where(is_local, 1.0e20, tl.where(in_bounds, acc, -1.0e30))
    tl.store(
        scores_out_ptr + tile_ids[:, None] * stride_scores_row + b_offs[None, :],
        s,
        mask=out_mask,
    )


@triton.jit
def _qwen4_qsa_idx_score_hist_prefill_tiles_kernel(
    tile_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    scores_out_ptr,
    hist_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BUDGET: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """Fused QSA prefill/verify Block-4 scorer + 12-bit radix histogram with zero-traffic early exit."""
    tile_id = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        return

    n_valid = (max_q_pos + 1) // 4
    if b_tile * BLOCK_B >= n_valid:
        return

    min_q_pos = tl.load(positions_ptr + m_start).to(tl.int64)
    b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    valid = (b_offs < n_valid) & (b_offs < score_cols)
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = tile_q_ptr + tile_id * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)
    is_local_tile = valid & ((b_offs * 4 + 3) >= min_q_pos)
    s = tl.where(is_local_tile, 1.0e20, s)

    tl.store(scores_out_ptr + tile_id * stride_scores_row + b_offs, s, mask=valid)
    u = s.to(tl.uint32, bitcast=True)
    bins = ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32)
    tl.atomic_add(hist_ptr + tile_id * NUM_BINS + bins, 1, mask=valid & (bins > 0))


@triton.jit
def _qwen4_qsa_idx_radix_thresh_prefill_kernel(
    hist_ptr,
    query_start_loc_ptr,
    positions_ptr,
    meta_ptr,
    max_q_blks,
    BLOCK_M: tl.constexpr,
    BUDGET: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    """Single-CTA per-tile radix threshold finder + inline histogram reset."""
    tile_id = tl.program_id(0).to(tl.int64)
    bin_ids = tl.arange(0, NUM_BINS)
    h = tl.load(hist_ptr + tile_id * NUM_BINS + bin_ids)
    tl.store(hist_ptr + tile_id * NUM_BINS + bin_ids, tl.zeros([NUM_BINS], dtype=tl.int32))

    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        tl.store(meta_ptr + tile_id * 4 + 0, 0)
        tl.store(meta_ptr + tile_id * 4 + 1, 0)
        tl.store(meta_ptr + tile_id * 4 + 2, 0)
        tl.store(meta_ptr + tile_id * 4 + 3, 0)
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        tl.store(meta_ptr + tile_id * 4 + 0, 0)
        tl.store(meta_ptr + tile_id * 4 + 1, 0)
        tl.store(meta_ptr + tile_id * 4 + 2, 0)
        tl.store(meta_ptr + tile_id * 4 + 3, 0)
        return

    n_valid = ((max_q_pos + 1) // 4).to(tl.int32)
    pos_total = tl.sum(h, axis=0)
    h = tl.where(bin_ids == 0, tl.maximum(n_valid - pos_total, 0), h)

    total = tl.sum(h, axis=0)
    pref = tl.cumsum(h, axis=0)
    suf_inc = total - pref + h
    suf_exc = total - pref

    cand = tl.where(suf_inc >= TOPK, bin_ids, -1)
    b_thresh = tl.maximum(tl.max(cand, axis=0), 0)
    n_gt = tl.sum(tl.where(bin_ids == b_thresh, suf_exc, 0), axis=0)

    tl.store(meta_ptr + tile_id * 4 + 0, b_thresh)
    tl.store(meta_ptr + tile_id * 4 + 1, n_gt)
    tl.store(meta_ptr + tile_id * 4 + 2, 0)
    tl.store(meta_ptr + tile_id * 4 + 3, 0)


@triton.jit
def _qwen4_qsa_idx_radix_gather_prefill_kernel(
    scores_ptr,
    query_start_loc_ptr,
    positions_ptr,
    meta_ptr,
    out_idx_ptr,
    stride_s_row,
    stride_o_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    BUDGET: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Parallel early-exit gather of Top-K compressed block indices per prefill/verify tile."""
    tile_id = tl.program_id(0).to(tl.int64)
    chunk_tile = tl.program_id(1).to(tl.int64)
    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        return

    n_valid = (max_q_pos + 1) // 4
    if chunk_tile * BLOCK >= n_valid:
        return

    offs = chunk_tile * BLOCK + tl.arange(0, BLOCK)
    mask = (offs < n_valid) & (offs < score_cols)
    b_thresh = tl.load(meta_ptr + tile_id * 4 + 0)
    n_gt = tl.load(meta_ptr + tile_id * 4 + 1)
    n_eq_need = TOPK - n_gt

    s = tl.load(scores_ptr + tile_id * stride_s_row + offs, mask=mask, other=-1.0e30)
    u = s.to(tl.uint32, bitcast=True)
    is_valid = mask & (s >= 0.0)
    b = tl.where(is_valid, ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32), -1)

    is_gt = is_valid & (b > b_thresh)
    cnt_gt = tl.sum(is_gt.to(tl.int32))
    if cnt_gt > 0:
        base_gt = tl.atomic_add(meta_ptr + tile_id * 4 + 2, cnt_gt)
        pos_gt = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_idx_ptr + tile_id * stride_o_row + pos_gt,
            offs.to(tl.int32),
            mask=is_gt & (pos_gt < TOPK),
        )

    is_eq = is_valid & (b == b_thresh)
    cnt_eq = tl.sum(is_eq.to(tl.int32))
    if cnt_eq > 0:
        base_eq = tl.atomic_add(meta_ptr + tile_id * 4 + 3, cnt_eq)
        if base_eq < n_eq_need:
            pos_eq = base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            store_m = is_eq & (pos_eq < n_eq_need)
            tl.store(
                out_idx_ptr + tile_id * stride_o_row + n_gt + pos_eq,
                offs.to(tl.int32),
                mask=store_m,
            )


@triton.jit
def _qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    tile_topk_blocks_ptr,
    query_start_loc_ptr,
    positions_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    VERIFY_W: tl.constexpr,
    M_TILE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
    DENSE_ONLY: tl.constexpr,
):
    """GQA-grouped Split-K verify attention: packs (W tokens x N_Q_HEADS) into one Tensor Core tile."""
    seq_idx = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    m_offs = tl.arange(0, M_TILE)
    tok_rel = m_offs // N_Q_HEADS
    head_id = m_offs % N_Q_HEADS
    row_idx = q_start + tok_rel
    valid_m = (tok_rel < VERIFY_W) & (row_idx < q_end)
    safe_row = tl.where(valid_m, row_idx, q_start)

    d = tl.arange(0, 256)
    q_pos = tl.load(positions_ptr + safe_row, mask=valid_m, other=0).to(tl.int64)
    max_q_pos = tl.max(tl.where(valid_m, q_pos, 0), axis=0)

    q_bf16 = tl.load(
        q_ptr + (safe_row[:, None] * N_Q_HEADS + head_id[:, None]) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    lse_slot = (safe_row * N_Q_HEADS + head_id) * NUM_SPLITS + split_id
    out_ptrs = partial_out_ptr + lse_slot[:, None] * 256 + d[None, :]

    m_i = tl.full([M_TILE], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([M_TILE], dtype=tl.float32)
    acc = tl.zeros([M_TILE, 256], dtype=tl.float32)

    if DENSE_ONLY or max_q_pos < BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(num_pages, p_start + pages_per_split)
        if p_start >= p_end:
            tl.store(
                partial_lse_ptr + lse_slot,
                tl.full([M_TILE], -1.0e30, dtype=tl.float32),
                mask=valid_m,
            )
            tl.store(out_ptrs, tl.zeros([M_TILE, 256], dtype=tl.float32), mask=valid_m[:, None])
            return
        for p_idx in range(p_start, p_end):
            phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    else:
        blks_per_split: tl.constexpr = TOPK_BLOCKS // NUM_SPLITS
        k_start = split_id * blks_per_split
        tok16 = tl.arange(0, 16)
        blk_step = tok16 // 4
        in_blk = tok16 % 4
        for it in range(0, blks_per_split // 4):
            k_base = k_start + it * 4
            b_ids = tl.load(
                tile_topk_blocks_ptr + seq_idx * stride_tb_row + k_base + blk_step
            ).to(tl.int64)
            tok_pos = b_ids * 4 + in_blk
            p_idx16 = b_ids // 4
            p_off16 = (b_ids % 4) * 4 + in_blk
            phys_p16 = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx16).to(tl.int64)
            k = tl.load(
                k_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        if split_id == 0:
            rem = (max_q_pos + 1) % 4
            if rem > 0:
                tail_start = (max_q_pos + 1) - rem
                p_last = tail_start // PAGE_SIZE
                tail_off = tail_start % PAGE_SIZE
                phys_last = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_last).to(
                    tl.int64
                )
                valid_t = tok16 < rem
                safe_off = tl.where(valid_t, tail_off + tok16, 0)
                tok_pos_t = tail_start + tok16
                k_t = tl.load(
                    k_cache_ptr
                    + phys_last * stride_kv_page
                    + safe_off[:, None] * stride_kv_tok
                    + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                )
                v_t = tl.load(
                    v_cache_ptr
                    + phys_last * stride_kv_page
                    + safe_off[:, None] * stride_kv_tok
                    + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                )
                scores_t = tl.dot(q_bf16, tl.trans(k_t)) * 0.0625
                causal_t = (
                    (tok_pos_t[None, :] <= q_pos[:, None]) & valid_m[:, None] & valid_t[None, :]
                )
                scores_t = tl.where(causal_t, scores_t, -1.0e30)
                m_ij = tl.max(scores_t, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(causal_t, tl.exp(scores_t - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
                m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_ptrs, acc * inv_l[:, None], mask=valid_m[:, None])
    tl.store(
        partial_lse_ptr + lse_slot,
        tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30),
        mask=valid_m,
    )


@triton.jit
def _qwen4_paged_gqa_verify_reduce_gated_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    gate_ptr,
    query_start_loc_ptr,
    out_ptr,
    num_seqs,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-K LSE reduce + sigmoid gate for padded/ragged verify CUDA Graphs."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    out_base = out_ptr + (row * N_Q_HEADS + head) * 256
    active_rows = tl.load(query_start_loc_ptr + num_seqs).to(tl.int64)
    if row >= active_rows:
        tl.store(out_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_base = (row * N_Q_HEADS + head) * NUM_SPLITS
    lses = tl.load(partial_lse_ptr + lse_base + s_offs)
    m = tl.max(lses, axis=0)
    w = tl.where(lses > -1.0e20, tl.exp(lses - m), 0.0)
    w_sum = tl.sum(w, axis=0)

    acc = tl.zeros([256], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(partial_lse_ptr + lse_base + s)
        ws = tl.where(lse_s > -1.0e20, tl.exp(lse_s - m) / tl.maximum(w_sum, 1.0e-30), 0.0)
        p_out = tl.load(partial_out_ptr + (lse_base + s) * 256 + d)
        acc += ws * p_out

    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    tl.store(out_base + d, (acc * tl.sigmoid(g)).to(tl.bfloat16))


def _select_qwen4_verify_num_splits(
    *,
    num_seqs: int,
    rows: int,
    n_q_heads: int,
    topk_blocks: int,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
) -> int:
    """Pick Split-K count targeting ~64 SMs while fitting inside pre-allocated partial buffers."""
    if num_seqs <= 8:
        candidates = (8, 4, 2, 1)
    elif num_seqs <= 16:
        candidates = (4, 2, 1)
    else:
        candidates = (2, 1)
    out_cap = partial_out_buf.numel()
    lse_cap = partial_lse_buf.numel()
    for ns in candidates:
        if topk_blocks % (ns * 4) != 0:
            continue
        if rows * n_q_heads * ns * 256 <= out_cap and rows * n_q_heads * ns <= lse_cap:
            return ns
    return 0


def qwen4_paged_gqa_prefill_sparse_varlen_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    qkv_idx: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_seqs: int,
    max_seq_len: int,
    max_kv_pos: int,
    tile_q_buf: torch.Tensor,
    out_buf: torch.Tensor,
    scores_buf: torch.Tensor | None = None,
    hist_buf: torch.Tensor | None = None,
    meta_buf: torch.Tensor | None = None,
    topk_buf: torch.Tensor | None = None,
    partial_out_buf: torch.Tensor | None = None,
    partial_lse_buf: torch.Tensor | None = None,
    topk_blocks: int = 512,
    budget: int = 2048,
    page_size: int = 16,
    n_q_heads: int = 3,
    use_row_cos_sin: bool = False,
    rope_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Long-context (>2048) Block-4 Top-512 sparse tiled FlashAttention-2 prefill & verify."""
    rows = q.shape[0]
    block_m = 32
    max_q_blks = triton.cdiv(max_seq_len, block_m)
    n_tiles = num_seqs * max_q_blks
    tile_q = (
        tile_q_buf[:n_tiles]
        if n_tiles <= tile_q_buf.shape[0]
        else torch.empty((n_tiles, 4, 128), dtype=torch.bfloat16, device=q.device)
    )
    _qwen4_qsa_idx_tile_q_prefill_kernel[(num_seqs, max_q_blks, 4)](
        qkv_idx,
        idx_q_norm_w,
        cos,
        sin,
        query_start_loc,
        rope_positions if rope_positions is not None else positions,
        tile_q,
        qkv_idx.stride(0),
        max_q_blks,
        BLOCK_M=block_m,
        Q_IDX_OFF=n_q_heads * 512 + 512,
        USE_ROW_COS_SIN=use_row_cos_sin,
        num_warps=4,
    )
    score_cols = max(topk_blocks, triton.cdiv((max_kv_pos + 1) // 4, 64) * 64)
    use_radix = (
        scores_buf is not None
        and hist_buf is not None
        and meta_buf is not None
        and topk_buf is not None
        and n_tiles <= scores_buf.shape[0]
        and n_tiles <= hist_buf.shape[0]
        and n_tiles <= meta_buf.shape[0]
        and n_tiles <= topk_buf.shape[0]
        and hist_buf.shape[1] == 4096
        and topk_buf.shape[1] >= topk_blocks
    )
    if use_radix:
        assert (
            scores_buf is not None
            and hist_buf is not None
            and meta_buf is not None
            and topk_buf is not None
        )
        eff_score_cols = min(score_cols, scores_buf.shape[1])
        _qwen4_qsa_idx_score_hist_prefill_tiles_kernel[(n_tiles, triton.cdiv(eff_score_cols, 64))](
            tile_q,
            idx_k_comp_cache,
            block_table,
            query_start_loc,
            positions,
            scores_buf,
            hist_buf,
            block_table.stride(0),
            idx_k_comp_cache.stride(0),
            idx_k_comp_cache.stride(1),
            scores_buf.stride(0),
            max_q_blks,
            eff_score_cols,
            BLOCK_M=block_m,
            BLOCK_B=64,
            BUDGET=budget,
            NUM_BINS=4096,
            SHIFT=19,
            num_warps=4,
        )
        _qwen4_qsa_idx_radix_thresh_prefill_kernel[(n_tiles,)](
            hist_buf,
            query_start_loc,
            positions,
            meta_buf,
            max_q_blks,
            BLOCK_M=block_m,
            BUDGET=budget,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            num_warps=8,
        )
        tile_topk = topk_buf[:n_tiles, :topk_blocks]
        _qwen4_qsa_idx_radix_gather_prefill_kernel[(n_tiles, triton.cdiv(eff_score_cols, 1024))](
            scores_buf,
            query_start_loc,
            positions,
            meta_buf,
            tile_topk,
            scores_buf.stride(0),
            tile_topk.stride(0),
            max_q_blks,
            eff_score_cols,
            BLOCK_M=block_m,
            BUDGET=budget,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            SHIFT=19,
            BLOCK=1024,
            num_warps=4,
        )
    else:
        scores = torch.empty((n_tiles, score_cols), dtype=torch.float32, device=q.device)
        if max_q_blks >= 8:
            tpc = 32
            _qwen4_qsa_idx_score_prefill_tc_grouped_kernel[
                (num_seqs, triton.cdiv(max_q_blks, tpc), triton.cdiv(score_cols, 64))
            ](
                tile_q,
                idx_k_comp_cache,
                block_table,
                query_start_loc,
                positions,
                scores,
                block_table.stride(0),
                idx_k_comp_cache.stride(0),
                idx_k_comp_cache.stride(1),
                scores.stride(0),
                max_q_blks,
                score_cols,
                BLOCK_M=block_m,
                TILES_PER_CTA=tpc,
                BLOCK_B=64,
                BUDGET=budget,
                num_warps=4,
            )
        else:
            _qwen4_qsa_idx_score_prefill_tiles_kernel[(n_tiles, triton.cdiv(score_cols, 64))](
                tile_q,
                idx_k_comp_cache,
                block_table,
                query_start_loc,
                positions,
                scores,
                block_table.stride(0),
                idx_k_comp_cache.stride(0),
                idx_k_comp_cache.stride(1),
                scores.stride(0),
                max_q_blks,
                score_cols,
                BLOCK_M=block_m,
                BLOCK_B=64,
                BUDGET=budget,
                num_warps=4,
            )
        tile_topk = torch.topk(scores, k=topk_blocks, dim=-1, sorted=False).indices.to(torch.int32)

    if (
        max_q_blks == 1
        and 1 <= max_seq_len <= 8
        and n_q_heads >= 2
        and page_size == 16
        and partial_out_buf is not None
        and partial_lse_buf is not None
    ):
        verify_w = triton.next_power_of_2(max(1, max_seq_len))
        m_tile = triton.next_power_of_2(max(16, verify_w * n_q_heads))
        num_splits = _select_qwen4_verify_num_splits(
            num_seqs=num_seqs,
            rows=rows,
            n_q_heads=n_q_heads,
            topk_blocks=topk_blocks,
            partial_out_buf=partial_out_buf,
            partial_lse_buf=partial_lse_buf,
        )
        if m_tile <= 64 and num_splits > 0:
            _qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel[(num_seqs, num_splits)](
                q,
                k_cache,
                v_cache,
                block_table,
                tile_topk,
                query_start_loc,
                positions,
                partial_out_buf,
                partial_lse_buf,
                block_table.stride(0),
                tile_topk.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                N_Q_HEADS=n_q_heads,
                VERIFY_W=verify_w,
                M_TILE=m_tile,
                NUM_SPLITS=num_splits,
                PAGE_SIZE=page_size,
                TOPK_BLOCKS=topk_blocks,
                BUDGET=budget,
                DENSE_ONLY=False,
                num_warps=4,
            )
            _qwen4_paged_gqa_verify_reduce_gated_kernel[(rows, n_q_heads)](
                partial_out_buf,
                partial_lse_buf,
                gate,
                query_start_loc,
                out_buf,
                num_seqs,
                N_Q_HEADS=n_q_heads,
                NUM_SPLITS=num_splits,
                num_warps=4,
            )
            return out_buf[:rows]

    if max_seq_len >= 16 and page_size == 16 and topk_blocks % 16 == 0 and (
        n_q_heads % 4 == 0 or n_q_heads % 3 == 0
    ):
        if n_q_heads % 8 == 0:
            gh_real, gh_pad, bn_blks, sp_stages = 8, 8, 8, 1
        elif n_q_heads % 4 == 0:
            gh_real, gh_pad, bn_blks, sp_stages = 4, 4, 16, 2
        else:
            gh_real, gh_pad, bn_blks, sp_stages = 3, 4, 16, 2
        bm_sub = 16
        subs_per_tile = block_m // bm_sub
        n_h_grps = n_q_heads // gh_real
        _qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel[
            (num_seqs, max_q_blks * subs_per_tile, n_h_grps)
        ](
            q,
            gate,
            k_cache,
            v_cache,
            block_table,
            tile_topk,
            query_start_loc,
            positions,
            out_buf,
            block_table.stride(0),
            tile_topk.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            max_q_blks,
            N_Q_HEADS=n_q_heads,
            PAGE_SIZE=page_size,
            BLOCK_M=block_m,
            BM_SUB=bm_sub,
            GH_REAL=gh_real,
            GH_PAD=gh_pad,
            BN_BLKS=bn_blks,
            TOPK_BLOCKS=topk_blocks,
            BUDGET=budget,
            DENSE_ONLY=False,
            USE_EXP2=True,
            num_warps=8,
            num_stages=sp_stages,
        )
        return out_buf[:rows]

    _qwen4_paged_gqa_prefill_sparse_tiled_gated_kernel[(num_seqs, max_q_blks, n_q_heads)](
        q,
        gate,
        k_cache,
        v_cache,
        block_table,
        tile_topk,
        query_start_loc,
        positions,
        out_buf,
        block_table.stride(0),
        tile_topk.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        max_q_blks,
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        TOPK_BLOCKS=topk_blocks,
        BUDGET=budget,
        num_warps=4,
    )
    return out_buf[:rows]


def qwen4_paged_gqa_prefill_varlen_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    out_buf: torch.Tensor,
    partial_out_buf: torch.Tensor | None = None,
    partial_lse_buf: torch.Tensor | None = None,
    page_size: int = 16,
    query_start_loc: torch.Tensor | None = None,
    num_seqs: int = 0,
    max_seq_len: int = 0,
    n_q_heads: int = 3,
) -> torch.Tensor:
    rows = q.shape[0]
    if (
        query_start_loc is not None
        and num_seqs > 0
        and 1 <= max_seq_len <= 8
        and n_q_heads >= 2
        and page_size == 16
        and partial_out_buf is not None
        and partial_lse_buf is not None
    ):
        verify_w = triton.next_power_of_2(max(1, max_seq_len))
        m_tile = triton.next_power_of_2(max(16, verify_w * n_q_heads))
        num_splits = _select_qwen4_verify_num_splits(
            num_seqs=num_seqs,
            rows=rows,
            n_q_heads=n_q_heads,
            topk_blocks=512,
            partial_out_buf=partial_out_buf,
            partial_lse_buf=partial_lse_buf,
        )
        if m_tile <= 64 and num_splits > 0:
            _qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel[(num_seqs, num_splits)](
                q,
                k_cache,
                v_cache,
                block_table,
                query_start_loc,
                query_start_loc,
                positions,
                partial_out_buf,
                partial_lse_buf,
                block_table.stride(0),
                0,
                k_cache.stride(0),
                k_cache.stride(1),
                N_Q_HEADS=n_q_heads,
                VERIFY_W=verify_w,
                M_TILE=m_tile,
                NUM_SPLITS=num_splits,
                PAGE_SIZE=page_size,
                TOPK_BLOCKS=512,
                BUDGET=2048,
                DENSE_ONLY=True,
                num_warps=4,
            )
            _qwen4_paged_gqa_verify_reduce_gated_kernel[(rows, n_q_heads)](
                partial_out_buf,
                partial_lse_buf,
                gate,
                query_start_loc,
                out_buf,
                num_seqs,
                N_Q_HEADS=n_q_heads,
                NUM_SPLITS=num_splits,
                num_warps=4,
            )
            return out_buf[:rows]
    if query_start_loc is not None and num_seqs > 0 and max_seq_len >= 16:
        block_m = 32
        if page_size == 16 and (n_q_heads % 4 == 0 or n_q_heads % 3 == 0):
            bm_sub = 16
            max_q_blks = triton.cdiv(max_seq_len, block_m)
            subs_per_tile = block_m // bm_sub
            total_sub_tiles = num_seqs * max_q_blks * subs_per_tile
            if n_q_heads % 8 == 0 and total_sub_tiles >= 256:
                gh_real, gh_pad = 8, 8
            elif n_q_heads % 4 == 0:
                gh_real, gh_pad = 4, 4
            else:
                gh_real, gh_pad = 3, 4
            _qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel[
                (num_seqs, max_q_blks * subs_per_tile, n_q_heads // gh_real)
            ](
                q,
                gate,
                k_cache,
                v_cache,
                block_table,
                query_start_loc,
                query_start_loc,
                positions,
                out_buf,
                block_table.stride(0),
                0,
                k_cache.stride(0),
                k_cache.stride(1),
                max_q_blks,
                N_Q_HEADS=n_q_heads,
                PAGE_SIZE=page_size,
                BLOCK_M=block_m,
                BM_SUB=bm_sub,
                GH_REAL=gh_real,
                GH_PAD=gh_pad,
                BN_BLKS=16,
                TOPK_BLOCKS=512,
                BUDGET=2048,
                DENSE_ONLY=True,
                USE_EXP2=True,
                num_warps=8,
                num_stages=2,
            )
            return out_buf[:rows]
        _qwen4_paged_gqa_prefill_tiled_gated_kernel[
            (num_seqs, triton.cdiv(max_seq_len, block_m), n_q_heads)
        ](
            q,
            gate,
            k_cache,
            v_cache,
            block_table,
            query_start_loc,
            positions,
            out_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            N_Q_HEADS=n_q_heads,
            PAGE_SIZE=page_size,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return out_buf[:rows]
    _qwen4_paged_gqa_prefill_varlen_gated_kernel[(rows, n_q_heads)](
        q,
        gate,
        k_cache,
        v_cache,
        block_table,
        row_seq_ids,
        positions,
        out_buf,
        block_table.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return out_buf[:rows]


# ---------------------------------------------------------------------------
# 6. BF16 512-Expert Top-10 MoE (`inter_local = 80` per TP=8 rank, hidden=2560)
#    - Decode (rows <= 16): BLOCK_N=8, BLOCK_K=256 fused GEMV
#    - Batched / Prefill (rows > 16): 100% GPU Triton Grouped Tensor-Core GEMM
# ---------------------------------------------------------------------------


def max_qwen4_moe_tiles(rows: int, top_k: int = 10, num_experts: int = 512, block_m: int = 16) -> int:
    pairs = rows * top_k
    return min(pairs, (pairs // block_m) + num_experts)


@triton.jit
def _qwen4_moe_gate_up_silu_gemv_kernel(
    x_ptr,
    w_gu_ptr,
    topk_ids_ptr,
    mid_ptr,
    stride_w_e,
    stride_w_n,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Grid: (rows * TOP_K, INTER_LOCAL // BLOCK_N)
    pair = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    row = pair // TOP_K
    e_id = tl.load(topk_ids_ptr + pair).to(tl.int64)

    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    x_base = x_ptr + row * HIDDEN
    w_base = w_gu_ptr + e_id * stride_w_e

    for k0 in range(0, HIDDEN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_base + k_offs).to(tl.float32)
        wg = tl.load(w_base + n_offs[:, None] * stride_w_n + k_offs[None, :]).to(tl.float32)
        wu = tl.load(w_base + (INTER_LOCAL + n_offs[:, None]) * stride_w_n + k_offs[None, :]).to(
            tl.float32
        )
        acc_g += tl.sum(wg * x[None, :], axis=1)
        acc_u += tl.sum(wu * x[None, :], axis=1)

    val = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(mid_ptr + pair * INTER_LOCAL + n_offs, val.to(tl.bfloat16))


@triton.jit
def _qwen4_moe_router_shared_prep_kernel(
    rsgu_ptr,
    topk_w_out_ptr,
    topk_ids_out_ptr,
    shared_mid_out_ptr,
    shared_gate_out_ptr,
    stride_rsgu_row,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = rsgu_ptr + row * stride_rsgu_row

    # 1. Shared-expert gate + SwiGLU (inter_local = 80, BLOCK_I = 128)
    s_gate_raw = tl.load(row_ptr + NUM_EXPERTS).to(tl.float32)
    tl.store(shared_gate_out_ptr + row, tl.sigmoid(s_gate_raw))

    i_offs = tl.arange(0, BLOCK_I)
    i_mask = i_offs < INTER_LOCAL
    s_g = tl.load(row_ptr + NUM_EXPERTS + 1 + i_offs, mask=i_mask, other=0.0).to(tl.float32)
    s_u = tl.load(row_ptr + NUM_EXPERTS + 1 + INTER_LOCAL + i_offs, mask=i_mask, other=0.0).to(
        tl.float32
    )
    s_mid = (s_g * tl.sigmoid(s_g)) * s_u
    tl.store(shared_mid_out_ptr + row * INTER_LOCAL + i_offs, s_mid.to(tl.bfloat16), mask=i_mask)

    # 2. Exact FP32 softmax + Top-K + normalize (NUM_EXPERTS = 512, TOP_K = 10)
    e_offs = tl.arange(0, NUM_EXPERTS)
    logits = tl.load(row_ptr + e_offs).to(tl.float32)
    m = tl.max(logits, axis=0)
    exps = tl.exp(logits - m)
    probs = exps / tl.sum(exps, axis=0)

    cur = probs
    w_sum = 0.0
    out_w_base = topk_w_out_ptr + row * TOP_K
    out_i_base = topk_ids_out_ptr + row * TOP_K
    for k in tl.static_range(0, TOP_K):
        val = tl.max(cur, axis=0)
        idx = tl.argmax(cur, axis=0)
        tl.store(out_w_base + k, val)
        tl.store(out_i_base + k, idx.to(tl.int32))
        w_sum += val
        cur = tl.where(e_offs == idx, -1.0, cur)

    inv_sum = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    for k in tl.static_range(0, TOP_K):
        v = tl.load(out_w_base + k)
        tl.store(out_w_base + k, v * inv_sum)


@triton.jit
def _qwen4_moe_down_combine_gemv_kernel(
    mid_ptr,
    w_down_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    shared_out_ptr,
    shared_gate_ptr,
    out_ptr,
    stride_w_e,
    stride_w_h,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < HIDDEN
    i_offs = tl.arange(0, BLOCK_I)
    i_mask = i_offs < INTER_LOCAL

    s_gate = tl.load(shared_gate_ptr + row).to(tl.float32)
    acc = (
        tl.load(shared_out_ptr + row * HIDDEN + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        * s_gate
    )
    for k_idx in range(0, TOP_K):
        pair = row * TOP_K + k_idx
        e_id = tl.load(topk_ids_ptr + pair).to(tl.int64)
        rw = tl.load(topk_w_ptr + pair).to(tl.float32)
        mid = tl.load(mid_ptr + pair * INTER_LOCAL + i_offs, mask=i_mask, other=0.0).to(tl.float32)
        w = tl.load(
            w_down_ptr + e_id * stride_w_e + h_offs[:, None] * stride_w_h + i_offs[None, :],
            mask=h_mask[:, None] & i_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += rw * tl.sum(w * mid[None, :], axis=1)

    tl.store(out_ptr + row * HIDDEN + h_offs, acc.to(tl.bfloat16), mask=h_mask)


@triton.jit
def _qwen4_moe_count_kernel(
    topk_ids_ptr,
    counts_ptr,
    num_pairs,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + e, 1, mask=mask)


@triton.jit
def _qwen4_moe_prefix_tiles_kernel(
    counts_ptr,
    tile_beg_ptr,
    tile_cnt_ptr,
    cursor_ptr,
    num_valid_tiles_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    e = tl.arange(0, NUM_EXPERTS)
    c = tl.load(counts_ptr + e)
    tiles = (c + BLOCK_M - 1) // BLOCK_M
    tile_end = tl.cumsum(tiles, axis=0)
    tile_beg = tile_end - tiles
    tl.store(tile_beg_ptr + e, tile_beg)
    tl.store(tile_cnt_ptr + e, tiles)
    tl.store(cursor_ptr + e, tl.zeros([NUM_EXPERTS], dtype=tl.int32))
    tl.store(num_valid_tiles_ptr, tl.sum(tiles, axis=0))


@triton.jit
def _qwen4_moe_fill_tiles_kernel(
    tile_beg_ptr,
    tile_cnt_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    BLOCK_M: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    tb = tl.load(tile_beg_ptr + e).to(tl.int64)
    nt = tl.load(tile_cnt_ptr + e).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    neg_ones = tl.full([BLOCK_M], -1, dtype=tl.int32)
    for t in range(0, nt):
        tid = tb + t
        tl.store(expert_ids_per_tile_ptr + tid, e.to(tl.int32))
        tl.store(sorted_pair_ids_ptr + tid * BLOCK_M + offs_m, neg_ones)


@triton.jit
def _qwen4_moe_scatter_pairs_kernel(
    topk_ids_ptr,
    tile_beg_ptr,
    cursor_ptr,
    sorted_pair_ids_ptr,
    num_pairs,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    pos = tl.atomic_add(cursor_ptr + e, 1, mask=mask).to(tl.int64)
    tb = tl.load(tile_beg_ptr + e, mask=mask, other=0).to(tl.int64)
    slot = tb * BLOCK_M + pos
    tl.store(sorted_pair_ids_ptr + slot, offs.to(tl.int32), mask=mask)


@triton.jit
def _qwen4_moe_grouped_gate_up_silu_kernel(
    x_ptr,
    w_gu_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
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
    safe_pairs = tl.where(valid_m, pair_ids, 0)
    tok_ids = safe_pairs // TOP_K

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = offs_n < INTER_LOCAL
    safe_n = tl.where(valid_n, offs_n, 0)
    w_expert_base = w_gu_ptr + expert_id * stride_we

    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wg_tile = tl.load(
            w_expert_base + safe_n[:, None] * stride_wn + offs_k[None, :],
            mask=valid_n[:, None],
            other=0.0,
        )
        wu_tile = tl.load(
            w_expert_base + (INTER_LOCAL + safe_n[:, None]) * stride_wn + offs_k[None, :],
            mask=valid_n[:, None],
            other=0.0,
        )
        acc_g += tl.dot(x_tile, tl.trans(wg_tile))
        acc_u += tl.dot(x_tile, tl.trans(wu_tile))

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + safe_n[None, :],
        act.to(tl.bfloat16),
        mask=valid_m[:, None] & valid_n[None, :],
    )


@triton.jit
def _qwen4_moe_grouped_gate_up_silu_split80_kernel(
    x_ptr,
    w_gu_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact 64+16 split-N Gate/Up+SiLU grouped GEMM for INTER_LOCAL=80.

    Eliminates the 37.5% padded Tensor-Core waste of BLOCK_N=128 while still
    loading each ``x_tile`` once per K step.
    """
    tile_id = tl.program_id(0).to(tl.int64)
    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)
    tok_ids = safe_pairs // TOP_K

    n0 = tl.arange(0, 64)
    n1 = 64 + tl.arange(0, 16)
    w_base = w_gu_ptr + expert_id * stride_we

    acc_g0 = tl.zeros([BLOCK_M, 64], dtype=tl.float32)
    acc_u0 = tl.zeros([BLOCK_M, 64], dtype=tl.float32)
    acc_g1 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    acc_u1 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)

    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wg0 = tl.load(w_base + n0[:, None] * stride_wn + offs_k[None, :])
        wu0 = tl.load(w_base + (INTER_LOCAL + n0[:, None]) * stride_wn + offs_k[None, :])
        wg1 = tl.load(w_base + n1[:, None] * stride_wn + offs_k[None, :])
        wu1 = tl.load(w_base + (INTER_LOCAL + n1[:, None]) * stride_wn + offs_k[None, :])
        acc_g0 += tl.dot(x_tile, tl.trans(wg0))
        acc_u0 += tl.dot(x_tile, tl.trans(wu0))
        acc_g1 += tl.dot(x_tile, tl.trans(wg1))
        acc_u1 += tl.dot(x_tile, tl.trans(wu1))

    act0 = (acc_g0 * tl.sigmoid(acc_g0)) * acc_u0
    act1 = (acc_g1 * tl.sigmoid(acc_g1)) * acc_u1
    tl.store(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + n0[None, :],
        act0.to(tl.bfloat16),
        mask=valid_m[:, None],
    )
    tl.store(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + n1[None, :],
        act1.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_grouped_down_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    stride_we,
    stride_wn,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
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
    w_base = w_down_ptr + expert_id * stride_we

    # INTER_LOCAL = 80 = 64 + 16: two Tensor-Core dot tiles!
    k0 = tl.arange(0, 64)
    inter0 = tl.load(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + k0[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    wd0 = tl.load(w_base + offs_n[:, None] * stride_wn + k0[None, :])
    acc = tl.dot(inter0, tl.trans(wd0))

    k1 = 64 + tl.arange(0, 16)
    inter1 = tl.load(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + k1[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    wd1 = tl.load(w_base + offs_n[:, None] * stride_wn + k1[None, :])
    acc += tl.dot(inter1, tl.trans(wd1))

    weights = tl.load(topk_weights_ptr + safe_pairs, mask=valid_m, other=0.0).to(tl.float32)
    out_tile = acc * weights[:, None]
    tl.store(
        pair_out_ptr + safe_pairs[:, None] * HIDDEN + offs_n[None, :],
        out_tile.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_combine_top10_and_shared_kernel(
    pair_out_ptr,
    shared_out_ptr,
    shared_gate_ptr,
    out_ptr,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)
    s_gate = tl.load(shared_gate_ptr + row).to(tl.float32)
    acc = tl.load(shared_out_ptr + row * HIDDEN + cols).to(tl.float32) * s_gate
    pair_base = pair_out_ptr + row * TOP_K * HIDDEN + cols
    for k in tl.static_range(0, TOP_K):
        acc += tl.load(pair_base + k * HIDDEN).to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + cols, acc.to(tl.bfloat16))


def qwen4_bf16_moe_tp8_forward(
    x: torch.Tensor,
    w_router_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_experts_gu: torch.Tensor,
    w_experts_down: torch.Tensor,
    *,
    top_k: int = 10,
    mid_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    moe_ws: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """TP=8 BF16 512-expert Top-10 MoE + sigmoid-gated shared expert (CUDA-Graph safe)."""
    rows, hidden = x.shape
    num_experts = w_experts_down.shape[0]
    inter_local = w_experts_down.shape[2]
    dev = x.device

    # 1. Single fused GEMM for router (512) + shared_gate (1) + shared_gate_up (160)
    rsgu = F.linear(x, w_router_shared_gu)

    # 2. Single fused Triton kernel: FP32 softmax + Top-10 + normalize + shared SwiGLU + s_gate
    if moe_ws is not None and "topk_w_f32" in moe_ws:
        topk_w_f32 = moe_ws["topk_w_f32"][:rows]
        topk_ids_i32 = moe_ws["topk_ids_i32"][:rows]
        shared_mid = moe_ws["shared_mid"][:rows]
        shared_gate = moe_ws["shared_gate"][:rows]
    else:
        topk_w_f32 = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
        topk_ids_i32 = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
        shared_mid = torch.empty((rows, inter_local), dtype=x.dtype, device=dev)
        shared_gate = torch.empty((rows,), dtype=torch.float32, device=dev)

    _qwen4_moe_router_shared_prep_kernel[(rows,)](
        rsgu,
        topk_w_f32,
        topk_ids_i32,
        shared_mid,
        shared_gate,
        rsgu.stride(0),
        NUM_EXPERTS=num_experts,
        TOP_K=top_k,
        INTER_LOCAL=inter_local,
        BLOCK_I=triton.next_power_of_2(inter_local),
        num_warps=4,
    )
    shared_out = F.linear(shared_mid, w_shared_down)

    out = torch.empty_like(x) if out_buf is None else out_buf[:rows]
    num_pairs = rows * top_k

    # 3. Decode / small-to-medium batch (rows <= 128): CUDA-Graph-safe BF16 GEMV
    if rows <= 128:
        mid = (
            torch.empty((num_pairs, inter_local), dtype=x.dtype, device=dev)
            if (mid_buf is None or mid_buf.shape[0] < num_pairs)
            else mid_buf[:num_pairs]
        )
        block_n = 4 if rows <= 4 else (8 if rows <= 16 else 16)
        _qwen4_moe_gate_up_silu_gemv_kernel[(num_pairs, inter_local // block_n)](
            x,
            w_experts_gu,
            topk_ids_i32.reshape(-1),
            mid,
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER_LOCAL=inter_local,
            HIDDEN=hidden,
            BLOCK_N=block_n,
            BLOCK_K=256,
            num_warps=4,
        )
        block_h = 64
        _qwen4_moe_down_combine_gemv_kernel[(rows, triton.cdiv(hidden, block_h))](
            mid,
            w_experts_down,
            topk_ids_i32.reshape(-1),
            topk_w_f32.reshape(-1),
            shared_out,
            shared_gate,
            out,
            w_experts_down.stride(0),
            w_experts_down.stride(1),
            TOP_K=top_k,
            INTER_LOCAL=inter_local,
            HIDDEN=hidden,
            BLOCK_H=block_h,
            BLOCK_I=triton.next_power_of_2(inter_local),
            num_warps=4,
        )
        return out

    # 4. Prefill / large batch (rows > 64): 100% zero-sync GPU Triton Wide-Tile Grouped MoE GEMM
    if rows >= 1536:
        block_m, gu_warps = 64, 8
    elif rows >= 512:
        block_m, gu_warps = 32, 4
    else:
        block_m, gu_warps = 16, 4
    block_n_gu = 128
    block_n_dn = 128
    max_tiles = max_qwen4_moe_tiles(rows, top_k=top_k, num_experts=num_experts, block_m=block_m)
    assert moe_ws is not None
    counts = moe_ws["counts"]
    tile_beg = moe_ws["tile_beg"]
    tile_cnt = moe_ws["tile_cnt"]
    cursor = moe_ws["cursor"]
    num_valid_tiles = moe_ws["num_valid_tiles"]
    sorted_pair_ids = moe_ws["sorted_pair_ids"]
    expert_ids_per_tile = moe_ws["expert_ids_per_tile"]
    moe_inter = moe_ws["moe_inter"]
    pair_out = moe_ws["pair_out"]

    flat_ids = topk_ids_i32.reshape(-1)
    counts.zero_()
    _qwen4_moe_count_kernel[(triton.cdiv(num_pairs, 256),)](
        flat_ids, counts, num_pairs, BLOCK_P=256, num_warps=4
    )
    _qwen4_moe_prefix_tiles_kernel[(1,)](
        counts,
        tile_beg,
        tile_cnt,
        cursor,
        num_valid_tiles,
        NUM_EXPERTS=num_experts,
        BLOCK_M=block_m,
        num_warps=8,
    )
    _qwen4_moe_fill_tiles_kernel[(num_experts,)](
        tile_beg,
        tile_cnt,
        sorted_pair_ids,
        expert_ids_per_tile,
        BLOCK_M=block_m,
        num_warps=2,
    )
    _qwen4_moe_scatter_pairs_kernel[(triton.cdiv(num_pairs, 256),)](
        flat_ids,
        tile_beg,
        cursor,
        sorted_pair_ids,
        num_pairs,
        BLOCK_M=block_m,
        BLOCK_P=256,
        num_warps=4,
    )
    if rows >= 1536 and inter_local == 80:
        _qwen4_moe_grouped_gate_up_silu_split80_kernel[(max_tiles,)](
            x,
            w_experts_gu,
            sorted_pair_ids,
            expert_ids_per_tile,
            num_valid_tiles,
            moe_inter,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER_LOCAL=inter_local,
            HIDDEN=hidden,
            BLOCK_M=block_m,
            BLOCK_K=64,
            num_warps=4,
            num_stages=3,
        )
    else:
        _qwen4_moe_grouped_gate_up_silu_kernel[(max_tiles, triton.cdiv(inter_local, block_n_gu))](
            x,
            w_experts_gu,
            sorted_pair_ids,
            expert_ids_per_tile,
            num_valid_tiles,
            moe_inter,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER_LOCAL=inter_local,
            HIDDEN=hidden,
            BLOCK_M=block_m,
            BLOCK_N=block_n_gu,
            BLOCK_K=64,
            num_warps=gu_warps,
        )
    if rows >= 1536 and hidden % 256 == 0:
        dn_bn, dn_warps, dn_stages = 256, 8, 3
    else:
        dn_bn, dn_warps, dn_stages = block_n_dn, 4, 2
    _qwen4_moe_grouped_down_kernel[(max_tiles, hidden // dn_bn)](
        moe_inter,
        w_experts_down,
        topk_w_f32.reshape(-1),
        sorted_pair_ids,
        expert_ids_per_tile,
        num_valid_tiles,
        pair_out,
        w_experts_down.stride(0),
        w_experts_down.stride(1),
        INTER_LOCAL=inter_local,
        HIDDEN=hidden,
        BLOCK_M=block_m,
        BLOCK_N=dn_bn,
        num_warps=dn_warps,
        num_stages=dn_stages,
    )
    if rows >= 1536 and hidden % 512 == 0:
        comb_bc, comb_warps = 512, 8
    else:
        comb_bc, comb_warps = 64, 4
    _qwen4_moe_combine_top10_and_shared_kernel[(rows, hidden // comb_bc)](
        pair_out,
        shared_out,
        shared_gate,
        out,
        TOP_K=top_k,
        HIDDEN=hidden,
        BLOCK_COL=comb_bc,
        num_warps=comb_warps,
    )
    return out

@triton.jit
def _qwen4_local_gumbel_top2_kernel(
    logits_ptr,
    temps_ptr,
    seeds_ptr,
    vals_out_ptr,
    ids_out_ptr,
    stride_row,
    local_v,
    vocab_offset,
    vocab_size,
    BLOCK_V: tl.constexpr,
):
    """Per-rank fused Gumbel-Max Top-2 over sharded `[rows, local_v]` BF16 logits.

    Exact distributed categorical sampling for `top_k <= 0, top_p >= 1.0` without
    AllGathering the full vocabulary. Rows with `temp <= 0.0` evaluate raw logits
    so mixed greedy + stochastic batches work identically.
    """
    row = tl.program_id(0).to(tl.int64)
    temp = tl.load(temps_ptr + row).to(tl.float32)
    seed_i64 = tl.load(seeds_ptr + row).to(tl.int64)
    # Mix both 32-bit halves of the 64-bit step seed for Philox.
    seed_u32 = ((seed_i64 & 0xFFFFFFFF) ^ ((seed_i64 >> 32) & 0xFFFFFFFF)).to(tl.uint32)
    is_stoch = temp > 0.0
    inv_temp = tl.where(is_stoch, 1.0 / tl.maximum(temp, 1.0e-6), 1.0)

    best_v = -1.0e30
    best_i = 0
    sec_v = -1.0e30
    sec_i = 0

    offs_base = tl.arange(0, BLOCK_V)
    row_base = logits_ptr + row * stride_row
    n_tiles = tl.cdiv(local_v, BLOCK_V)
    for t in range(0, n_tiles):
        cols = t * BLOCK_V + offs_base
        g_cols = vocab_offset + cols
        valid = (cols < local_v) & (g_cols < vocab_size)
        x = tl.load(row_base + cols, mask=valid, other=-1.0e30).to(tl.float32)
        if is_stoch:
            u = tl.rand(seed_u32, g_cols.to(tl.uint32))
            u = tl.minimum(tl.maximum(u, 1.0e-7), 1.0 - 1.0e-7)
            gumbel = -tl.log(-tl.log(u))
            score = x * inv_temp + gumbel
        else:
            score = x
        score = tl.where(valid, score, -1.0e30)

        t_max_v, t_max_rel = tl.max(score, axis=0, return_indices=True)
        t_max_i = t * BLOCK_V + t_max_rel.to(tl.int32)
        score_no_max = tl.where(offs_base == t_max_rel, -1.0e30, score)
        t_sec_v, t_sec_rel = tl.max(score_no_max, axis=0, return_indices=True)
        t_sec_i = t * BLOCK_V + t_sec_rel.to(tl.int32)

        # Merge (t_max_v, t_max_i) into running (best, sec)
        if t_max_v > best_v:
            sec_v = best_v
            sec_i = best_i
            best_v = t_max_v
            best_i = t_max_i
        elif t_max_v > sec_v:
            sec_v = t_max_v
            sec_i = t_max_i

        # Merge (t_sec_v, t_sec_i) into running sec
        if t_sec_v > sec_v:
            sec_v = t_sec_v
            sec_i = t_sec_i

    tl.store(vals_out_ptr + row * 2 + 0, best_v)
    tl.store(vals_out_ptr + row * 2 + 1, sec_v)
    tl.store(ids_out_ptr + row * 2 + 0, best_i)
    tl.store(ids_out_ptr + row * 2 + 1, sec_i)


def qwen4_local_gumbel_top2(
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    rng_seeds: torch.Tensor,
    *,
    local_top2_vals_buf: torch.Tensor,
    local_top2_ids_buf: torch.Tensor,
    vocab_offset: int,
    vocab_size: int,
) -> None:
    """Compute per-rank Gumbel-Max Top-2 pairs for distributed categorical sampling."""
    rows, local_v = local_logits.shape
    if rows <= 0:
        return
    _qwen4_local_gumbel_top2_kernel[(rows,)](
        local_logits,
        temperatures,
        rng_seeds,
        local_top2_vals_buf,
        local_top2_ids_buf,
        local_logits.stride(0),
        local_v,
        vocab_offset,
        vocab_size,
        BLOCK_V=1024,
        num_warps=8,
    )


# ---------------------------------------------------------------------------
# Zero-AllToAll EP=8 BF16 MoE (64 full experts per rank, INTER=640)
# ---------------------------------------------------------------------------
# Because attention + SP-HC AllGather already replicate `x` and `topk_ids`
# across all 8 TP ranks, sharding the 512 experts by expert ID (`EP=8`) needs
# ZERO All-to-All dispatch/combine: each rank computes only its local 64
# experts (8x fewer pairs, 8x smaller `pair_out`, zero non-pow2 padding waste)
# plus its 1/8 TP-sharded shared expert, then reduces via the existing
# ReduceScatter (prefill) or AllReduce (decode).


@triton.jit
def _qwen4_moe_ep_gate_up_silu_gemv_kernel(
    x_ptr,
    w_gu_ptr,
    topk_ids_ptr,
    expert_to_local_ptr,
    mid_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    TOP_K: tl.constexpr,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e_global = tl.load(topk_ids_ptr + pair).to(tl.int64)
    e_local = tl.load(expert_to_local_ptr + e_global).to(tl.int64)
    if e_local < 0:
        return

    row = pair // TOP_K
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < INTER

    x_base = x_ptr + row * stride_x_row
    w_base = w_gu_ptr + e_local * stride_we
    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_v = tl.load(x_base + offs_k).to(tl.float32)
        wg = tl.load(
            w_base + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        wu = tl.load(
            w_base + (INTER + offs_n[:, None]) * stride_wn + offs_k[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc_g += tl.sum(wg * x_v[None, :], axis=1)
        acc_u += tl.sum(wu * x_v[None, :], axis=1)

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(mid_ptr + pair * INTER + offs_n, act.to(tl.bfloat16), mask=n_mask)


@triton.jit
def _qwen4_moe_ep_down_combine_gemv_kernel(
    mid_ptr,
    w_down_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    expert_to_local_ptr,
    shared_out_ptr,
    shared_gate_ptr,
    out_ptr,
    stride_w_e,
    stride_w_h,
    TOP_K: tl.constexpr,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < HIDDEN

    s_gate = tl.load(shared_gate_ptr + row).to(tl.float32)
    acc = (
        tl.load(shared_out_ptr + row * HIDDEN + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        * s_gate
    )
    for k_idx in range(0, TOP_K):
        pair = row * TOP_K + k_idx
        e_global = tl.load(topk_ids_ptr + pair).to(tl.int64)
        e_local = tl.load(expert_to_local_ptr + e_global).to(tl.int64)
        if e_local >= 0:
            rw = tl.load(topk_w_ptr + pair).to(tl.float32)
            w_e_base = w_down_ptr + e_local * stride_w_e
            m_base = mid_ptr + pair * INTER
            e_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for i0 in range(0, INTER, BLOCK_I):
                i_offs = i0 + tl.arange(0, BLOCK_I)
                i_mask = i_offs < INTER
                mid = tl.load(m_base + i_offs, mask=i_mask, other=0.0).to(tl.float32)
                w = tl.load(
                    w_e_base + h_offs[:, None] * stride_w_h + i_offs[None, :],
                    mask=h_mask[:, None] & i_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                e_acc += tl.sum(w * mid[None, :], axis=1)
            acc += rw * e_acc

    tl.store(out_ptr + row * HIDDEN + h_offs, acc.to(tl.bfloat16), mask=h_mask)


@triton.jit
def _qwen4_moe_ep_count_kernel(
    topk_ids_ptr,
    expert_to_local_ptr,
    counts_ptr,
    num_pairs,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e_global = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    e_loc = tl.load(expert_to_local_ptr + e_global, mask=mask, other=-1)
    is_loc = mask & (e_loc >= 0)
    safe_loc = tl.where(is_loc, e_loc, 0)
    tl.atomic_add(counts_ptr + safe_loc, 1, mask=is_loc)


@triton.jit
def _qwen4_moe_ep_scatter_pairs_kernel(
    topk_ids_ptr,
    expert_to_local_ptr,
    tile_beg_ptr,
    cursor_ptr,
    sorted_pair_ids_ptr,
    pair_to_slot_ptr,
    num_pairs,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e_global = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    e_loc = tl.load(expert_to_local_ptr + e_global, mask=mask, other=-1)
    is_loc = mask & (e_loc >= 0)
    safe_loc = tl.where(is_loc, e_loc, 0).to(tl.int64)
    pos = tl.atomic_add(cursor_ptr + safe_loc, 1, mask=is_loc).to(tl.int64)
    tb = tl.load(tile_beg_ptr + safe_loc, mask=is_loc, other=0).to(tl.int64)
    slot = tb * BLOCK_M + pos
    tl.store(sorted_pair_ids_ptr + slot, offs.to(tl.int32), mask=is_loc)
    out_slot = tl.where(is_loc, slot.to(tl.int32), -1)
    tl.store(pair_to_slot_ptr + offs, out_slot, mask=mask)


@triton.jit
def _qwen4_moe_ep_grouped_gate_up_silu_kernel(
    x_ptr,
    w_gu_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    TOP_K: tl.constexpr,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_N_FIRST: tl.constexpr = False,
    N_ALIGNED: tl.constexpr = False,
):
    if SWIZZLE_N_FIRST:
        col_blk = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1).to(tl.int64)
    else:
        tile_id = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    slot_ids = tile_id * BLOCK_M + offs_m
    pair_ids = tl.load(sorted_pair_ids_ptr + slot_ids).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)
    tok_ids = safe_pairs // TOP_K

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_gu_ptr + expert_id * stride_we

    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    if N_ALIGNED:
        for k0 in range(0, HIDDEN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
                mask=valid_m[:, None],
                other=0.0,
            )
            wg = tl.load(w_base + offs_n[:, None] * stride_wn + offs_k[None, :])
            wu = tl.load(w_base + (INTER + offs_n[:, None]) * stride_wn + offs_k[None, :])
            acc_g += tl.dot(x_tile, tl.trans(wg))
            acc_u += tl.dot(x_tile, tl.trans(wu))
        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            moe_inter_ptr + slot_ids[:, None] * INTER + offs_n[None, :],
            act.to(tl.bfloat16),
            mask=valid_m[:, None],
        )
    else:
        valid_n = offs_n < INTER
        safe_n = tl.where(valid_n, offs_n, 0)
        for k0 in range(0, HIDDEN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
                mask=valid_m[:, None],
                other=0.0,
            )
            wg = tl.load(
                w_base + safe_n[:, None] * stride_wn + offs_k[None, :],
                mask=valid_n[:, None],
                other=0.0,
            )
            wu = tl.load(
                w_base + (INTER + safe_n[:, None]) * stride_wn + offs_k[None, :],
                mask=valid_n[:, None],
                other=0.0,
            )
            acc_g += tl.dot(x_tile, tl.trans(wg))
            acc_u += tl.dot(x_tile, tl.trans(wu))
        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            moe_inter_ptr + slot_ids[:, None] * INTER + safe_n[None, :],
            act.to(tl.bfloat16),
            mask=valid_m[:, None] & valid_n[None, :],
        )


@triton.jit
def _qwen4_moe_ep_grouped_gate_up_single_acc_kernel(
    x_ptr,
    w_gu_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    gu_out_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    pad_row_idx,
    TOP_K: tl.constexpr,
    N_FULL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-accumulator BM=128 grouped gate+up GEMM (zero K-loop load mask via pad_row_idx).

    Splits gate+up into a unified `[2*INTER]` N dimension with one FP32 accumulator so
    `BM=128, BN=128, BK=64, num_warps=4, num_stages=3` reaches ~120 TFLOPs (~89% of PPU
    BF16 Tensor Core peak) without register spills.
    """
    col_blk = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    slot_ids = tile_id * BLOCK_M + offs_m
    pair_ids = tl.load(sorted_pair_ids_ptr + slot_ids).to(tl.int64)
    valid_m = pair_ids >= 0
    tok_ids = tl.where(valid_m, pair_ids // TOP_K, pad_row_idx)

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_gu_ptr + expert_id * stride_we + offs_n[:, None] * stride_wn
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :])
        w_tile = tl.load(w_base + offs_k[None, :])
        acc = tl.dot(x_tile, tl.trans(w_tile), acc)

    tl.store(
        gu_out_ptr + slot_ids[:, None] * N_FULL + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_ep_silu_mul_tiles_kernel(
    gu_ptr,
    sorted_pair_ids_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    BLOCK_M: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Apply SiLU(gate) * up over active grouped MoE tile slots (early-exits unused tiles)."""
    tile_id = tl.program_id(0).to(tl.int64)
    row_in_tile = tl.program_id(1).to(tl.int64)
    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return
    slot = tile_id * BLOCK_M + row_in_tile
    if tl.load(sorted_pair_ids_ptr + slot) < 0:
        return
    offs = tl.arange(0, BLOCK_I)
    mask = offs < INTER
    base = gu_ptr + slot * (2 * INTER)
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    tl.store(moe_inter_ptr + slot * INTER + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_moe_ep_grouped_down_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    stride_we,
    stride_wn,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_N_FIRST: tl.constexpr = False,
    EVICT_W: tl.constexpr = False,
):
    if SWIZZLE_N_FIRST:
        n_blk = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1).to(tl.int64)
    else:
        tile_id = tl.program_id(0).to(tl.int64)
        n_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    slot_ids = tile_id * BLOCK_M + offs_m
    pair_ids = tl.load(sorted_pair_ids_ptr + slot_ids).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_down_ptr + expert_id * stride_we
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, INTER, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        inter_t = tl.load(
            moe_inter_ptr + slot_ids[:, None] * INTER + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        if EVICT_W:
            wd = tl.load(
                w_base + offs_n[:, None] * stride_wn + offs_k[None, :],
                eviction_policy="evict_first",
            )
        else:
            wd = tl.load(w_base + offs_n[:, None] * stride_wn + offs_k[None, :])
        acc += tl.dot(inter_t, tl.trans(wd))

    weights = tl.load(topk_weights_ptr + safe_pairs, mask=valid_m, other=0.0).to(tl.float32)
    out_tile = acc * weights[:, None]
    tl.store(
        pair_out_ptr + slot_ids[:, None] * HIDDEN + offs_n[None, :],
        out_tile.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_ep_combine_top10_and_shared_kernel(
    pair_out_ptr,
    pair_to_slot_ptr,
    shared_out_ptr,
    shared_gate_ptr,
    out_ptr,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)
    s_gate = tl.load(shared_gate_ptr + row).to(tl.float32)
    acc = tl.load(shared_out_ptr + row * HIDDEN + cols).to(tl.float32) * s_gate
    p_base = row * TOP_K
    for k in tl.static_range(0, TOP_K):
        slot = tl.load(pair_to_slot_ptr + p_base + k).to(tl.int64)
        if slot >= 0:
            acc += tl.load(pair_out_ptr + slot * HIDDEN + cols).to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + cols, acc.to(tl.bfloat16))


def qwen4_bf16_moe_ep8_forward(
    x: torch.Tensor,
    w_router_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_experts_gu: torch.Tensor,
    w_experts_down: torch.Tensor,
    *,
    expert_to_local: torch.Tensor,
    num_global_experts: int = 512,
    top_k: int = 10,
    mid_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    moe_ws: dict[str, torch.Tensor] | None = None,
    x_zero_row_idx: int = -1,
) -> torch.Tensor:
    """Zero-AllToAll EP=8 BF16 MoE (64 full experts/rank, INTER=640) + TP=8 shared expert."""
    rows, hidden = x.shape
    num_local_experts = w_experts_down.shape[0]
    inter = w_experts_down.shape[2]
    shared_inter_local = w_shared_down.shape[1]
    dev = x.device

    rsgu = F.linear(x, w_router_shared_gu)
    if moe_ws is not None and "topk_w_f32" in moe_ws:
        topk_w_f32 = moe_ws["topk_w_f32"][:rows]
        topk_ids_i32 = moe_ws["topk_ids_i32"][:rows]
        shared_mid = moe_ws["shared_mid"][:rows]
        shared_gate = moe_ws["shared_gate"][:rows]
    else:
        topk_w_f32 = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
        topk_ids_i32 = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
        shared_mid = torch.empty((rows, shared_inter_local), dtype=x.dtype, device=dev)
        shared_gate = torch.empty((rows,), dtype=torch.float32, device=dev)

    prep_warps = 2 if (num_global_experts <= 256 and shared_inter_local <= 256) else 4
    _qwen4_moe_router_shared_prep_kernel[(rows,)](
        rsgu,
        topk_w_f32,
        topk_ids_i32,
        shared_mid,
        shared_gate,
        rsgu.stride(0),
        NUM_EXPERTS=num_global_experts,
        TOP_K=top_k,
        INTER_LOCAL=shared_inter_local,
        BLOCK_I=triton.next_power_of_2(shared_inter_local),
        num_warps=prep_warps,
    )
    shared_out = F.linear(shared_mid, w_shared_down)

    out = torch.empty_like(x) if out_buf is None else out_buf[:rows]
    num_pairs = rows * top_k

    # Decode / small batch (rows <= 16): CUDA-Graph-safe EP GEMV (zero A2A)
    if rows <= 16:
        mid = (
            torch.empty((num_pairs, inter), dtype=x.dtype, device=dev)
            if (mid_buf is None or mid_buf.shape[0] < num_pairs or mid_buf.shape[1] != inter)
            else mid_buf[:num_pairs]
        )
        block_n = 16 if rows <= 4 else 32
        _qwen4_moe_ep_gate_up_silu_gemv_kernel[(num_pairs, triton.cdiv(inter, block_n))](
            x,
            w_experts_gu,
            topk_ids_i32.reshape(-1),
            expert_to_local,
            mid,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER=inter,
            HIDDEN=hidden,
            BLOCK_N=block_n,
            BLOCK_K=256,
            num_warps=4,
        )
        block_h = 64
        _qwen4_moe_ep_down_combine_gemv_kernel[(rows, triton.cdiv(hidden, block_h))](
            mid,
            w_experts_down,
            topk_ids_i32.reshape(-1),
            topk_w_f32.reshape(-1),
            expert_to_local,
            shared_out,
            shared_gate,
            out,
            w_experts_down.stride(0),
            w_experts_down.stride(1),
            TOP_K=top_k,
            INTER=inter,
            HIDDEN=hidden,
            BLOCK_H=block_h,
            BLOCK_I=128,
            num_warps=4,
        )
        return out

    # Batched decode & prefill (rows > 16): zero-sync EP=8 persistent grouped MoE GEMM
    use_bm128_single_acc = (
        rows >= 3072
        and x_zero_row_idx >= rows
        and hidden % 128 == 0
        and inter % 128 == 0
        and moe_ws is not None
        and (
            max_qwen4_moe_tiles(
                rows, top_k=top_k, num_experts=num_local_experts, block_m=128
            )
            * 128
            <= moe_ws["sorted_pair_ids"].shape[0]
        )
    )
    if use_bm128_single_acc:
        block_m, gu_warps = 128, 4
    elif rows >= 1536:
        block_m, gu_warps = 64, 8
    elif rows >= 512:
        block_m, gu_warps = 32, 4
    else:
        block_m, gu_warps = 16, 4
    max_tiles = max_qwen4_moe_tiles(
        rows, top_k=top_k, num_experts=num_local_experts, block_m=block_m
    )
    assert moe_ws is not None
    counts = moe_ws["counts"][:num_local_experts]
    tile_beg = moe_ws["tile_beg"][:num_local_experts]
    tile_cnt = moe_ws["tile_cnt"][:num_local_experts]
    cursor = moe_ws["cursor"][:num_local_experts]
    num_valid_tiles = moe_ws["num_valid_tiles"]
    sorted_pair_ids = moe_ws["sorted_pair_ids"]
    expert_ids_per_tile = moe_ws["expert_ids_per_tile"]
    pair_to_slot = moe_ws["pair_to_slot"]
    moe_inter = moe_ws["moe_inter"]
    pair_out = moe_ws["pair_out"]

    flat_ids = topk_ids_i32.reshape(-1)
    moe_ep_align_fn = _get_sail_moe_ep_align_fn() if (
        num_local_experts <= 512 and num_pairs <= 65536
    ) else None
    if moe_ep_align_fn is not None:
        moe_ep_align_fn(
            flat_ids,
            expert_to_local,
            sorted_pair_ids,
            expert_ids_per_tile,
            pair_to_slot,
            num_valid_tiles,
            num_local_experts,
            block_m,
            torch.cuda.current_stream(dev).cuda_stream,
        )
    else:
        counts.zero_()
        _qwen4_moe_ep_count_kernel[(triton.cdiv(num_pairs, 256),)](
            flat_ids,
            expert_to_local,
            counts,
            num_pairs,
            BLOCK_P=256,
            num_warps=4,
        )
        _qwen4_moe_prefix_tiles_kernel[(1,)](
            counts,
            tile_beg,
            tile_cnt,
            cursor,
            num_valid_tiles,
            NUM_EXPERTS=num_local_experts,
            BLOCK_M=block_m,
            num_warps=4,
        )
        _qwen4_moe_fill_tiles_kernel[(num_local_experts,)](
            tile_beg,
            tile_cnt,
            sorted_pair_ids,
            expert_ids_per_tile,
            BLOCK_M=block_m,
            num_warps=2,
        )
        _qwen4_moe_ep_scatter_pairs_kernel[(triton.cdiv(num_pairs, 256),)](
            flat_ids,
            expert_to_local,
            tile_beg,
            cursor,
            sorted_pair_ids,
            pair_to_slot,
            num_pairs,
            BLOCK_M=block_m,
            BLOCK_P=256,
            num_warps=4,
        )
    if use_bm128_single_acc:
        # Alias unused `pair_out` ([max_slots, hidden >= 2*inter]) for single-acc GU output
        # so BM=128 reaches ~120 TFLOPs with zero extra HBM allocation.
        gu_slots = max_tiles * 128
        gu_out = pair_out.view(-1)[: gu_slots * (2 * inter)].view(gu_slots, 2 * inter)
        _qwen4_moe_ep_grouped_gate_up_single_acc_kernel[(2 * inter // 128, max_tiles)](
            x,
            w_experts_gu,
            sorted_pair_ids,
            expert_ids_per_tile,
            num_valid_tiles,
            gu_out,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            x_zero_row_idx,
            TOP_K=top_k,
            N_FULL=2 * inter,
            HIDDEN=hidden,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=64,
            num_warps=4,
            num_stages=3,
        )
        _qwen4_moe_ep_silu_mul_tiles_kernel[(max_tiles, 128)](
            gu_out,
            sorted_pair_ids,
            num_valid_tiles,
            moe_inter,
            BLOCK_M=128,
            INTER=inter,
            BLOCK_I=triton.next_power_of_2(inter),
            num_warps=4,
        )
        dn_bn, dn_bk, dn_warps, dn_stages, dn_swiz, dn_evict = 128, 64, 4, 3, True, False
    else:
        # PPU-ZW810E (256KB SMEM, 64 SMs): for verify & decode (BLOCK_M == 16),
        # N-first L2-swizzled occupancy-optimal tiles (BN=32, BK=128, W=2 on gate_up;
        # BN=64, BK=128, W=2, evict_first on down) double SM occupancy vs BN=64/128
        # and improve MoE latency 3.5%-11% across TP=2/4/8, while BLOCK_M=32/64
        # stays optimal for mid-M prefill chunks.
        use_swiz_verify = block_m == 16 and hidden % 128 == 0 and inter % 32 == 0
        use_swiz_mid = block_m == 32 and hidden % 128 == 0 and inter % 64 == 0
        if use_swiz_verify:
            gu_bn = 32
            gu_bk = 128
            gu_warps = 2
            gu_stages = 2
            gu_swiz = True
        elif use_swiz_mid:
            gu_bn, gu_bk, gu_warps, gu_stages, gu_swiz = 64, 128, 4, 2, True
        else:
            gu_bn = 128
            gu_bk = 128 if (block_m == 16 and hidden % 128 == 0) else 64
            gu_stages = 2 if (block_m == 16 and hidden % 128 == 0) else 3
            gu_swiz = block_m == 64 and inter % 128 == 0
        gu_n_blks = triton.cdiv(inter, gu_bn)
        gu_grid = (gu_n_blks, max_tiles) if gu_swiz else (max_tiles, gu_n_blks)
        _qwen4_moe_ep_grouped_gate_up_silu_kernel[gu_grid](
            x,
            w_experts_gu,
            sorted_pair_ids,
            expert_ids_per_tile,
            num_valid_tiles,
            moe_inter,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER=inter,
            HIDDEN=hidden,
            BLOCK_M=block_m,
            BLOCK_N=gu_bn,
            BLOCK_K=gu_bk,
            SWIZZLE_N_FIRST=gu_swiz,
            N_ALIGNED=(inter % gu_bn == 0),
            num_warps=gu_warps,
            num_stages=gu_stages,
        )
        dn_bk = 64
        dn_evict = False
        if use_swiz_verify:
            if inter % 128 == 0:
                dn_bn, dn_bk, dn_warps, dn_stages, dn_swiz, dn_evict = 64, 128, 2, 2, True, True
            else:
                use_compact_dn = (num_local_experts >= 128 and rows >= 96) or (
                    num_local_experts <= 64 and rows <= 64
                )
                dn_bn = 128
                dn_warps = 2 if use_compact_dn else 4
                dn_stages = 2 if use_compact_dn else 3
                dn_swiz = True
        elif use_swiz_mid:
            dn_bn, dn_warps, dn_stages, dn_swiz = 128, 4, 3, True
        elif block_m == 16 and hidden % 512 == 0 and (num_local_experts >= 64 or rows >= 96):
            dn_bn, dn_warps, dn_stages, dn_swiz = 512, 8, 2, False
        elif rows >= 1536 and hidden % 256 == 0:
            dn_bn, dn_warps, dn_stages, dn_swiz = 256, 8, 3, (block_m == 64)
        else:
            dn_bn, dn_warps, dn_stages, dn_swiz = 128, 4, 3, False
    dn_n_blks = hidden // dn_bn
    dn_grid = (dn_n_blks, max_tiles) if dn_swiz else (max_tiles, dn_n_blks)
    _qwen4_moe_ep_grouped_down_kernel[dn_grid](
        moe_inter,
        w_experts_down,
        topk_w_f32.reshape(-1),
        sorted_pair_ids,
        expert_ids_per_tile,
        num_valid_tiles,
        pair_out,
        w_experts_down.stride(0),
        w_experts_down.stride(1),
        INTER=inter,
        HIDDEN=hidden,
        BLOCK_M=block_m,
        BLOCK_N=dn_bn,
        BLOCK_K=dn_bk,
        SWIZZLE_N_FIRST=dn_swiz,
        EVICT_W=dn_evict,
        num_warps=dn_warps,
        num_stages=dn_stages,
    )
    comb_bc = 512 if (rows >= 1536 and hidden % 512 == 0) else 128
    comb_warps = 8 if comb_bc == 512 else 4
    _qwen4_moe_ep_combine_top10_and_shared_kernel[(rows, hidden // comb_bc)](
        pair_out,
        pair_to_slot,
        shared_out,
        shared_gate,
        out,
        TOP_K=top_k,
        HIDDEN=hidden,
        BLOCK_COL=comb_bc,
        num_warps=comb_warps,
    )
    return out


@triton.jit
def _qwen4_ple_masked_embed_kernel(
    table_ptr,
    ngram_ids_ptr,
    out_ptr,
    row_start: tl.int64,
    row_end: tl.int64,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused masked shard lookup for PLE n-gram embeddings.

    Supports both HBM-resident and UVA pinned-host-memory (`pin_memory=True`)
    `table_ptr` without host sync or CUDA Graph breaks, using 64-bit pointer
    offsets so multi-billion-element shards (>2^31 bf16 elements) never overflow.
    """
    pid = tl.program_id(0).to(tl.int64)
    gid = tl.load(ngram_ids_ptr + pid).to(tl.int64)
    in_range = (gid >= row_start) & (gid < row_end)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < HEAD_DIM
    if in_range:
        local_id = gid - row_start
        vals = tl.load(table_ptr + local_id * HEAD_DIM + offs, mask=mask, other=0.0)
    else:
        vals = tl.zeros((BLOCK_D,), dtype=tl.bfloat16)
    tl.store(out_ptr + pid * HEAD_DIM + offs, vals, mask=mask)


def qwen4_ple_masked_embed(
    ngram_shard: torch.Tensor,
    ngram_ids: torch.Tensor,
    *,
    out: torch.Tensor,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Gather masked PLE shard embeddings into `out` (`[rows, n_heads * head_dim]`).

    Works identically whether `ngram_shard` resides on device HBM or in
    page-locked host RAM (`pin_memory=True`, zero-copy UVA).
    """
    rows, n_heads = ngram_ids.shape
    head_dim = ngram_shard.shape[1]
    assert head_dim > 0 and head_dim <= 256, f"unsupported PLE head_dim={head_dim}"
    assert out.shape == (rows, n_heads * head_dim)
    _qwen4_ple_masked_embed_kernel[(rows * n_heads,)](
        ngram_shard,
        ngram_ids.contiguous(),
        out,
        row_start,
        row_end,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return out


@triton.jit
def _qwen4_ple_ngram_varlen_kernel(
    tok_ids_ptr,
    positions_ptr,
    req_slots_ptr,
    query_start_loc_ptr,
    ple_tok_hist_ptr,
    t1_out_ptr,
    t2_out_ptr,
    save_slot_ids_ptr,
    save_ple_tok_hist_ptr,
    eos_id: tl.int64,
    HAS_SAVE: tl.constexpr = False,
):
    """CUDA-Graph-safe varlen PLE 2-token history update, checkpoint save & EOS-aware n-gram shift."""
    seq_idx = tl.program_id(0).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slots_ptr + q_start).to(tl.int64)
    pos0 = tl.load(positions_ptr + q_start).to(tl.int32)
    if pos0 == 0:
        prev2 = eos_id
        prev1 = eos_id
    else:
        prev2 = tl.load(ple_tok_hist_ptr + slot * 2 + 0).to(tl.int64)
        prev1 = tl.load(ple_tok_hist_ptr + slot * 2 + 1).to(tl.int64)

    for row in range(q_start, q_end):
        cur = tl.load(tok_ids_ptr + row).to(tl.int64)
        is_cur_eos = cur == eos_id
        is_prev1_eos = prev1 == eos_id
        out_t1 = tl.where(is_cur_eos, eos_id, prev1)
        out_t2 = tl.where(is_cur_eos | is_prev1_eos, eos_id, prev2)
        tl.store(t1_out_ptr + row, out_t1)
        tl.store(t2_out_ptr + row, out_t2)
        prev2 = prev1
        prev1 = cur
        if HAS_SAVE:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                tl.store(save_ple_tok_hist_ptr + save_slot * 2 + 0, prev2)
                tl.store(save_ple_tok_hist_ptr + save_slot * 2 + 1, prev1)

    tl.store(ple_tok_hist_ptr + slot * 2 + 0, prev2)
    tl.store(ple_tok_hist_ptr + slot * 2 + 1, prev1)


def qwen4_ple_ngram_varlen(
    tok_ids: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    ple_tok_hist: torch.Tensor,
    *,
    num_seqs: int,
    eos_id: int,
    t1_out: torch.Tensor,
    t2_out: torch.Tensor,
    save_slot_ids: torch.Tensor | None = None,
    save_ple_tok_hist: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute EOS-aware shifted PLE n-gram tokens `(t1, t2)` for ragged/uniform batches."""
    rows = tok_ids.shape[0]
    has_save = save_slot_ids is not None and save_ple_tok_hist is not None
    _qwen4_ple_ngram_varlen_kernel[(num_seqs,)](
        tok_ids,
        positions,
        req_slots,
        query_start_loc,
        ple_tok_hist,
        t1_out,
        t2_out,
        save_slot_ids if has_save else positions,
        save_ple_tok_hist if has_save else ple_tok_hist,
        int(eos_id),
        HAS_SAVE=has_save,
        num_warps=1,
    )
    return t1_out[:rows], t2_out[:rows]


@triton.jit
def _qwen4_gdn_ssm_rollback_kernel(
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
def _qwen4_gdn_conv_rollback_kernel(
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


@triton.jit
def _qwen4_ple_rollback_kernel(
    ple_conv_state_ptr,
    ple_conv_scratch_ptr,
    ple_tok_hist_ptr,
    ple_hist_snap_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    hist_t0_ptr,
    hist_t1_ptr,
    hist_snap_flag_ptr,
    stride_dst_slot: tl.int64,
    stride_src_slot: tl.int64,
    elems_per_slot: tl.int64,
    HAS_HIST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rb_idx = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)

    dst_slot = tl.load(dst_slots_ptr + rb_idx).to(tl.int64)
    src_slot = tl.load(src_slots_ptr + rb_idx).to(tl.int64)

    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < elems_per_slot
    vals = tl.load(ple_conv_scratch_ptr + src_slot * stride_src_slot + idx, mask=mask)
    tl.store(ple_conv_state_ptr + dst_slot * stride_dst_slot + idx, vals, mask=mask)

    if HAS_HIST:
        if tile == 0:
            use_snap = tl.load(hist_snap_flag_ptr + rb_idx)
            h0_snap = tl.load(ple_hist_snap_ptr + dst_slot * 2 + 1).to(tl.int64)
            h0_imm = tl.load(hist_t0_ptr + rb_idx).to(tl.int64)
            h0 = tl.where(use_snap != 0, h0_snap, h0_imm)
            h1 = tl.load(hist_t1_ptr + rb_idx).to(tl.int64)
            tl.store(ple_tok_hist_ptr + dst_slot * 2 + 0, h0)
            tl.store(ple_tok_hist_ptr + dst_slot * 2 + 1, h1)


def qwen4_batch_rollback_states(
    *,
    conv_states: torch.Tensor,
    conv_scratch: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_scratch: torch.Tensor,
    dst_slots: torch.Tensor,
    src_slots: torch.Tensor,
    num_rb: int,
    ple_conv_state: torch.Tensor | None = None,
    ple_conv_scratch: torch.Tensor | None = None,
    ple_tok_hist: torch.Tensor | None = None,
    ple_hist_snap: torch.Tensor | None = None,
    hist_t0: torch.Tensor | None = None,
    hist_t1: torch.Tensor | None = None,
    hist_snap_flag: torch.Tensor | None = None,
) -> None:
    """Batch-rollback all rejected-draft recurrent GDN + PLE states across all layers."""
    if num_rb <= 0:
        return
    num_lin = ssm_states.shape[0]
    ssm_elems = ssm_states.stride(1)
    if ssm_elems % 32768 == 0:
        ssm_tile, ssm_block, ssm_warps = 32768, 4096, 8
    else:
        ssm_tile, ssm_block, ssm_warps = 4096, 1024, 4
    _qwen4_gdn_ssm_rollback_kernel[(num_rb, num_lin, triton.cdiv(ssm_elems, ssm_tile))](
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
    _qwen4_gdn_conv_rollback_kernel[(num_rb, num_lin, triton.cdiv(conv_elems, 1024))](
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
    if ple_conv_state is not None and ple_conv_scratch is not None:
        ple_elems = ple_conv_state.stride(0)
        has_hist = (
            ple_tok_hist is not None
            and ple_hist_snap is not None
            and hist_t0 is not None
            and hist_t1 is not None
            and hist_snap_flag is not None
        )
        _qwen4_ple_rollback_kernel[(num_rb, triton.cdiv(ple_elems, 1024))](
            ple_conv_state,
            ple_conv_scratch,
            ple_tok_hist if has_hist else dst_slots,
            ple_hist_snap if has_hist else dst_slots,
            dst_slots,
            src_slots,
            hist_t0 if has_hist else dst_slots,
            hist_t1 if has_hist else dst_slots,
            hist_snap_flag if has_hist else dst_slots,
            ple_conv_state.stride(0),
            ple_conv_scratch.stride(0),
            ple_elems,
            HAS_HIST=has_hist,
            BLOCK=1024,
            num_warps=4,
        )
