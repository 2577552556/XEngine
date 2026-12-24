# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit CUDA-Graph-safe SM120 Triton kernels for Qwen4-35B-A3B (TP=8, sm_120).

Implements:
1. 4-stream Hyper-Connections (`GroupedGemmaRMSNorm`, `GatedResidual` mix, combine, and
   BF16-rounded fused `combine_and_grouped_rmsnorm`), plus ungrouped 8192-dim `GemmaRMSNorm`
   for `mtp.pre_fc_norm_hidden`.
2. Layer-1 Per-Layer Embedding (`PLE`): 16-head SplitMix64 XOR/prime n-gram hashing with
   exact `prev1 == eos_id` boundary clamping, TP=8 vocab-sharded table lookup, signed-sqrt
   sigmoid gating, and 9-frame dilated (`k=4, d=3`) depthwise causal conv1d.
3. Qwen Sparse Attention (`QSA`): fused Q/Gate/K/V + 4-head indexer prologue, Block-4
   mean -> BF16 -> `GemmaRMSNorm(128)` -> NeoX RoPE(`4*b`) compressed-K cache, exact dense
   fast-path for `seq_len <= 2051`, and GPU-only Top-512 block + open-tail sparse paged GQA
   for `seq_len > 2051` (100% CUDA-Graph-safe with zero host syncs).

All runtime row/sequence/block counts are runtime scalar arguments (never `tl.constexpr`)
so Triton compiles each kernel once at startup with zero runtime JIT recompilations.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import triton
import triton.language as tl

from xengine_worker.kernels_sm120.primitives import rmsnorm as _prim_rmsnorm
from xengine_worker.kernels_sm120.primitives import stream_widen as _prim_stream_widen
from xengine_worker.kernels_sm120.qsa_grid import (
    decode_score_splits,
    plan_qsa_prefill_score_view,
    prefill_score_splits,
    verify_score_splits,
)

QSA_DENSE_MAX_SEQ_LEN = 2051  # 512 blocks * 4 + 3 open tail tokens


@lru_cache(maxsize=1)
def _flashinfer_top_k_varlen_fn() -> Any:
    """Return Blackwell CuTe-DSL `flashinfer.top_k_varlen` if supported, else None."""
    try:
        import inspect
        import flashinfer
    except ImportError:
        return None
    fn = getattr(flashinfer, "top_k_varlen", None)
    if fn is None:
        return None
    params = inspect.signature(fn).parameters
    if "compress_ratio" not in params or "out_indices" not in params or "backend" not in params:
        return None
    return fn


# ---------------------------------------------------------------------------
# 1. Stream Widening, Grouped/Ungrouped GemmaRMSNorm & 4-Stream Hyper-Connections
# ---------------------------------------------------------------------------


_widen_streams_4x_kernel = _prim_stream_widen._widen_streams_4x_kernel
_grouped_zero_centered_rmsnorm_kernel = (
    _prim_rmsnorm._grouped_rmsnorm_gemma_unit_offset_kernel
)
_ungrouped_zero_centered_rmsnorm_8192_kernel = (
    _prim_rmsnorm._rmsnorm_gemma_unit_offset_kernel
)


def widen_streams_4x(embed: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """Tile `[rows, 2048]` BF16 token embeddings into `[rows, 8192]` 4-stream HC tensor."""
    return _prim_stream_widen.widen_streams_4x(embed, out=out)


def grouped_zero_centered_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """`GroupedGemmaRMSNorm` across 4 independent 2048-dim streams (`[rows, 8192]`)."""
    return _prim_rmsnorm.grouped_rmsnorm_gemma_unit_offset(
        x, weight, num_groups=4, out=out, eps=eps
    )


def ungrouped_zero_centered_rmsnorm_8192(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Full-width 8192-dim `GemmaRMSNorm` for `mtp.pre_fc_norm_hidden`."""
    return _prim_rmsnorm.rmsnorm_gemma_unit_offset(x, weight, out=out, eps=eps)


@triton.jit
def _hc_down_silu_split_kernel(
    down_inj_ptr,
    low_out_ptr,
    inj_out_ptr,
    stride_in_row,
    stride_low_row,
    stride_inj_row,
    HAS_INJECT: tl.constexpr,
    HC_LOWRANK: tl.constexpr = 256,
    BLOCK_LR: tl.constexpr = 256,
    DI_COL_STRIDE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK_LR)
    mask = c < HC_LOWRANK
    d = tl.load(down_inj_ptr + row * stride_in_row + c * DI_COL_STRIDE, mask=mask, other=0.0).to(tl.float32)
    scaled = (d * 0.25).to(tl.bfloat16).to(tl.float32)
    low = scaled * tl.sigmoid(scaled)
    tl.store(low_out_ptr + row * stride_low_row + c, low.to(tl.bfloat16), mask=mask)
    if HAS_INJECT:
        c4 = tl.arange(0, 4)
        inj = tl.load(down_inj_ptr + row * stride_in_row + (HC_LOWRANK + c4) * DI_COL_STRIDE)
        tl.store(inj_out_ptr + row * stride_inj_row + c4, inj)


@triton.jit
def _hc_up_gate_mean_kernel(
    up_ptr,
    h_norm_ptr,
    mixed_out_ptr,
    stride_up_row,
    stride_hn_row,
    stride_out_row,
    HIDDEN: tl.constexpr = 2048,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * 512 + tl.arange(0, 512)
    up_base = up_ptr + row * stride_up_row
    hn_base = h_norm_ptr + row * stride_hn_row

    acc = tl.zeros([512], dtype=tl.float32)
    for b in tl.static_range(0, 4):
        u = tl.load(up_base + b * HIDDEN + cols).to(tl.float32)
        h = tl.load(hn_base + b * HIDDEN + cols).to(tl.float32)
        gate = tl.sigmoid(u).to(tl.bfloat16).to(tl.float32)
        prod = (gate * h).to(tl.bfloat16).to(tl.float32)
        acc += prod
    tl.store(mixed_out_ptr + row * stride_out_row + cols, (acc * 0.25).to(tl.bfloat16))


@triton.jit
def _qwen4_projection_kernel(
    x,
    weight,
    out,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = m < M
    acc = tl.zeros((BM, BLOCK_N), tl.float32)
    for start in range(0, K, BLOCK_K):
        k = start + tl.arange(0, BLOCK_K)
        a = tl.load(x + m[:, None] * K + k[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(weight + n[:, None] * K + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(out + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), mask=mm[:, None])


def qwen4_projection(x: torch.Tensor, weight: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """Project BF16 rows for Qwen4 HC up (`256->8192`) or attention output (`512/1024/2048->2048`).

    Inference only. The caller supplies a separate output buffer.
    """
    if x.ndim == 2 and weight.ndim == 2:
        rows = int(x.shape[0])
        n, k = int(weight.shape[0]), int(weight.shape[1])
        is_hc_up = (k, n) == (256, 8192) and 1 <= rows <= 64
        is_attn_out = n == 2048 and k in (512, 1024, 2048) and 1 <= rows <= 32
        if (
            (is_hc_up or is_attn_out)
            and x.shape[1] == k
            and out.shape == (rows, n)
            and x.is_cuda
            and x.device == weight.device == out.device
            and all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in (x, weight, out))
        ):
            bm = 16 if rows <= 16 else (32 if rows <= 32 else 64)
            if is_hc_up:
                bn, bk, nw = 64, 64, 2
            else:
                bn, bk, nw = 16, 128, (2 if k == 512 else 4)
            _qwen4_projection_kernel[(n // bn, triton.cdiv(rows, bm))](
                x,
                weight,
                out,
                rows,
                K=k,
                N=n,
                BM=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=nw,
                num_stages=3,
            )
            return out
    return torch.matmul(x, weight.t(), out=out)


@triton.jit
def _hc_down_gemv_260cta_kernel(
    h_ptr,
    w_ptr,
    di_ptr,
    low_ptr,
    inj_ptr,
    M,
    stride_h,
    stride_w,
    stride_di,
    stride_low,
    stride_inj,
    HAS_INJECT: tl.constexpr,
    MAX_M: tl.constexpr,
    BK: tl.constexpr = 1024,
    DI_COL_STRIDE: tl.constexpr = 1,
):
    n = tl.program_id(0)
    w_row = w_ptr + n.to(tl.int64) * stride_w
    acc0 = tl.zeros((BK,), dtype=tl.float32)
    acc1 = tl.zeros((BK,), dtype=tl.float32)
    acc2 = tl.zeros((BK,), dtype=tl.float32)
    acc3 = tl.zeros((BK,), dtype=tl.float32)
    for k0 in tl.static_range(0, 8192, BK):
        rk = k0 + tl.arange(0, BK)
        w = tl.load(w_row + rk).to(tl.float32)
        acc0 += w * tl.load(h_ptr + rk).to(tl.float32)
        if MAX_M >= 2:
            acc1 += w * tl.load(h_ptr + stride_h + rk, mask=(1 < M), other=0.0).to(tl.float32)
        if MAX_M >= 4:
            acc2 += w * tl.load(h_ptr + 2 * stride_h + rk, mask=(2 < M), other=0.0).to(tl.float32)
            acc3 += w * tl.load(h_ptr + 3 * stride_h + rk, mask=(3 < M), other=0.0).to(tl.float32)
    for m_i in tl.static_range(0, MAX_M):
        if m_i < M:
            dot = tl.sum(
                acc0 if m_i == 0 else (acc1 if m_i == 1 else (acc2 if m_i == 2 else acc3)),
                axis=0,
            )
            if n < 256:
                d_bf16 = dot.to(tl.bfloat16).to(tl.float32)
                scaled = (d_bf16 * 0.25).to(tl.bfloat16).to(tl.float32)
                tl.store(
                    low_ptr + m_i * stride_low + n,
                    (scaled * tl.sigmoid(scaled)).to(tl.bfloat16),
                )
            elif HAS_INJECT:
                v = dot.to(tl.bfloat16)
                tl.store(inj_ptr + m_i * stride_inj + (n - 256), v)
                tl.store(di_ptr + m_i * stride_di + n * DI_COL_STRIDE, v)


@triton.jit
def _hc_down_splitk_kernel(
    h_ptr,
    w_ptr,
    part_ptr,
    M,
    N,
    stride_h,
    stride_w,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    K_DIM: tl.constexpr = 8192,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    nm = rn < N
    k_chunk = K_DIM // SPLIT_K
    k_start = pid_k * k_chunk
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, k_chunk, BK):
        rk = k_start + k0 + tl.arange(0, BK)
        a = tl.load(h_ptr + rm[:, None] * stride_h + rk[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(w_ptr + rn[:, None] * stride_w + rk[None, :], mask=nm[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    off = (pid_k.to(tl.int64) * M + rm[:, None]) * N + rn[None, :]
    tl.store(part_ptr + off, acc, mask=mm[:, None] & nm[None, :])


@triton.jit
def _hc_down_splitk_reduce_silu_kernel(
    part_ptr,
    di_ptr,
    low_ptr,
    inj_ptr,
    M,
    N,
    stride_di,
    stride_low,
    stride_inj,
    HAS_INJECT: tl.constexpr,
    SPLIT_K: tl.constexpr,
    LR: tl.constexpr = 256,
    DI_COL_STRIDE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, LR)
    acc = tl.zeros((LR,), dtype=tl.float32)
    for sk in tl.static_range(0, SPLIT_K):
        acc += tl.load(part_ptr + (sk * M + row) * N + c)
    d_bf16 = acc.to(tl.bfloat16).to(tl.float32)
    scaled = (d_bf16 * 0.25).to(tl.bfloat16).to(tl.float32)
    low = (scaled * tl.sigmoid(scaled)).to(tl.bfloat16)
    tl.store(low_ptr + row * stride_low + c, low)
    if HAS_INJECT:
        c4 = tl.arange(0, 4)
        acc_inj = tl.zeros((4,), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            acc_inj += tl.load(part_ptr + (sk * M + row) * N + LR + c4)
        v = acc_inj.to(tl.bfloat16)
        tl.store(inj_ptr + row * stride_inj + c4, v)
        tl.store(di_ptr + row * stride_di + (LR + c4) * DI_COL_STRIDE, v)


@triton.jit
def _hc_fused_up_kernel(
    x,
    weight,
    h,
    out,
    M,
    BM: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    mm = m < M
    i = tl.arange(0, 4 * D)
    # Each CTA projects D adjacent columns from each of the four streams.
    n = (i // D) * 2048 + tl.program_id(0) * D + i % D
    acc = tl.zeros((BM, 4 * D), tl.float32)
    for start in range(0, 256, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(x + m[:, None] * 256 + k[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(weight + n[:, None] * 256 + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    # Preserve rounding at the original projection, gate and product boundaries.
    u = acc.to(tl.bfloat16).to(tl.float32)
    gate = tl.sigmoid(u).to(tl.bfloat16).to(tl.float32)
    v = tl.load(h + m[:, None] * 8192 + n[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    prod = (gate * v).to(tl.bfloat16).to(tl.float32)
    # Split the low stream bit first and accumulate in stream order.
    left, right = tl.split(tl.permute(tl.reshape(prod, (BM, 2, 2, D)), (0, 3, 1, 2)))
    p0, p2 = tl.split(left)
    p1, p3 = tl.split(right)
    col = tl.program_id(0) * D + tl.arange(0, D)
    tl.store(
        out + m[:, None] * 2048 + col[None, :],
        (((p0 + p1) + p2 + p3) * 0.25).to(tl.bfloat16),
        mask=mm[:, None],
    )


def hc_mix_from_normed(
    h_norm: torch.Tensor,
    w_down_inj: torch.Tensor,
    w_up: torch.Tensor,
    *,
    down_inj_buf: torch.Tensor,
    low_buf: torch.Tensor,
    up_buf: torch.Tensor,
    mixed_out: torch.Tensor,
    inj_out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute `GatedResidual.mix` given pre-normalized `h_norm [rows, 4 * hidden]`.

    Supply separate buffers. The up_buf scratch space may remain untouched or hold
    intermediate Split-K partials.
    """
    rows = h_norm.shape[0]
    if rows == 0:
        return mixed_out
    hidden = mixed_out.shape[1]
    hc_lowrank = low_buf.shape[1]
    if 1 <= rows <= 2 and hidden == 2560 and hc_lowrank == 320:
        from xengine_worker.kernels_sm120.qwen35_ops import get_qwen35_cuda_ext

        ext = get_qwen35_cuda_ext()
        stream_handle = torch.cuda.current_stream(h_norm.device).cuda_stream
        ext.launch_qwen4_hc_down_silu_split_gemv(
            h_norm,
            w_down_inj,
            low_buf[:rows],
            inj_out[:rows] if inj_out is not None else None,
            stream_handle,
        )
        ext.launch_qwen4_hc_up_gate_mean_gemv(
            low_buf[:rows],
            w_up,
            h_norm,
            mixed_out,
            stream_handle,
        )
        return mixed_out

    has_inject = inj_out is not None
    dummy_inj = low_buf if inj_out is None else inj_out
    di_slice = down_inj_buf[:rows, : w_down_inj.shape[0]]
    down_n = int(w_down_inj.shape[0])
    fast_2048_down = (
        1 <= rows <= 64
        and hidden == 2048
        and hc_lowrank == 256
        and h_norm.shape == (rows, 8192)
        and w_down_inj.shape == (260 if has_inject else 256, 8192)
        and h_norm.is_cuda
        and all(
            t.device == h_norm.device and t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in (h_norm, w_down_inj, low_buf, dummy_inj)
        )
    )
    if fast_2048_down and rows <= 3:
        max_m = 1 if rows == 1 else (2 if rows == 2 else 4)
        _hc_down_gemv_260cta_kernel[(down_n,)](
            h_norm,
            w_down_inj,
            di_slice,
            low_buf,
            dummy_inj,
            rows,
            h_norm.stride(0),
            w_down_inj.stride(0),
            di_slice.stride(0),
            low_buf.stride(0),
            dummy_inj.stride(0),
            DI_COL_STRIDE=di_slice.stride(1),
            HAS_INJECT=has_inject,
            MAX_M=max_m,
            BK=1024,
            num_warps=8,
        )
    elif (
        fast_2048_down
        and up_buf.device == h_norm.device
        and up_buf.dtype == torch.bfloat16
        and up_buf.is_contiguous()
        and up_buf.shape[0] >= rows
        and up_buf.shape[1] >= 8192
    ):
        bm = 16 if rows <= 16 else (32 if rows <= 32 else 64)
        split_k = 8
        # A contiguous BF16 slice can start at an odd storage offset or have
        # odd length. Align the start and narrow to exactly two BF16s per FP32.
        # At most 1 + 2 * 8 * 260 * rows elements fit in 8192 * rows.
        start = up_buf.storage_offset() % 2
        count = 2 * split_k * rows * down_n
        part_buf = up_buf[:rows].view(-1).narrow(0, start, count).view(torch.float32)
        _hc_down_splitk_kernel[(triton.cdiv(down_n, 16), split_k, triton.cdiv(rows, bm))](
            h_norm,
            w_down_inj,
            part_buf,
            rows,
            down_n,
            h_norm.stride(0),
            w_down_inj.stride(0),
            BM=bm,
            BN=16,
            BK=128,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=3,
        )
        _hc_down_splitk_reduce_silu_kernel[(rows,)](
            part_buf,
            di_slice,
            low_buf,
            dummy_inj,
            rows,
            down_n,
            di_slice.stride(0),
            low_buf.stride(0),
            dummy_inj.stride(0),
            DI_COL_STRIDE=di_slice.stride(1),
            HAS_INJECT=has_inject,
            SPLIT_K=split_k,
            num_warps=4,
        )
    else:
        block_lr = triton.next_power_of_2(hc_lowrank)
        torch.matmul(h_norm, w_down_inj.t(), out=di_slice)
        _hc_down_silu_split_kernel[(rows,)](
            di_slice,
            low_buf,
            dummy_inj,
            di_slice.stride(0),
            low_buf.stride(0),
            dummy_inj.stride(0),
            DI_COL_STRIDE=di_slice.stride(1),
            HAS_INJECT=has_inject,
            HC_LOWRANK=hc_lowrank,
            BLOCK_LR=block_lr,
            num_warps=4,
        )

    if (
        1 <= rows <= 64
        and h_norm.shape == (rows, 8192)
        and hc_lowrank == 256
        and w_up.shape == (8192, 256)
        and mixed_out.shape == (rows, 2048)
        and h_norm.is_cuda
        and all(
            t.device == h_norm.device and t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in (h_norm, low_buf, w_up, mixed_out)
        )
    ):
        bm = 16 if rows <= 16 else (32 if rows <= 32 else 64)
        _hc_fused_up_kernel[(256, triton.cdiv(rows, bm))](
            low_buf,
            w_up,
            h_norm,
            mixed_out,
            rows,
            BM=bm,
            D=8,
            BK=64,
            num_warps=4,
            num_stages=2,
        )
        return mixed_out
    qwen4_projection(low_buf[:rows], w_up, out=up_buf[:rows])
    _hc_up_gate_mean_kernel[(rows, hidden // 512)](
        up_buf,
        h_norm,
        mixed_out,
        up_buf.stride(0),
        h_norm.stride(0),
        mixed_out.stride(0),
        HIDDEN=hidden,
        num_warps=4,
    )
    return mixed_out


@triton.jit
def _hc_combine_kernel(
    sub_out_ptr,
    hyper_ptr,
    inj_logits_ptr,
    stride_sub_row,
    stride_hyper_row,
    stride_inj_row,
    HIDDEN: tl.constexpr = 2048,
    BLOCK_H: tl.constexpr = 2048,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    h_off = row * stride_hyper_row + branch * HIDDEN + cols

    sub = tl.load(sub_out_ptr + row * stride_sub_row + cols, mask=mask, other=0.0).to(tl.float32)
    hyp = tl.load(hyper_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
    inj = tl.load(inj_logits_ptr + row * stride_inj_row + branch).to(tl.float32)
    scale = (2.0 * tl.sigmoid(inj * 0.25)).to(tl.bfloat16).to(tl.float32)
    combined_bf16 = (hyp + sub * scale).to(tl.bfloat16)
    tl.store(hyper_ptr + h_off, combined_bf16, mask=mask)


@triton.jit
def _hc_combine_and_grouped_rmsnorm_kernel(
    sub_out_ptr,
    hyper_ptr,
    inj_logits_ptr,
    next_w_ptr,
    next_norm_out_ptr,
    stride_sub_row,
    stride_hyper_row,
    stride_inj_row,
    stride_norm_row,
    eps,
    HIDDEN: tl.constexpr = 2048,
    BLOCK_H: tl.constexpr = 2048,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    b_cols = branch * HIDDEN + cols
    h_off = row * stride_hyper_row + b_cols

    sub = tl.load(sub_out_ptr + row * stride_sub_row + cols, mask=mask, other=0.0).to(tl.float32)
    hyp = tl.load(hyper_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
    inj = tl.load(inj_logits_ptr + row * stride_inj_row + branch).to(tl.float32)
    scale = (2.0 * tl.sigmoid(inj * 0.25)).to(tl.bfloat16).to(tl.float32)

    # Mandatory Qwen4 rounding rule: round `hyper'` to BF16 BEFORE next GroupedGemmaRMSNorm!
    combined_bf16 = (hyp + sub * scale).to(tl.bfloat16)
    tl.store(hyper_ptr + h_off, combined_bf16, mask=mask)

    c_f32 = tl.where(mask, combined_bf16.to(tl.float32), 0.0)
    w = tl.load(next_w_ptr + b_cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(c_f32 * c_f32, axis=0) * (1.0 / HIDDEN) + eps)
    normed = (c_f32 * inv_rms) * (1.0 + w)
    tl.store(next_norm_out_ptr + row * stride_norm_row + b_cols, normed.to(tl.bfloat16), mask=mask)


def hc_combine(
    sub_out: torch.Tensor,
    hyper: torch.Tensor,
    inj_logits: torch.Tensor,
) -> None:
    """Update `hyper [rows, 4 * hidden]` in-place with `GatedResidual.combine`."""
    rows, hidden = sub_out.shape
    if rows > 0:
        block_h = triton.next_power_of_2(hidden)
        _hc_combine_kernel[(rows, 4)](
            sub_out,
            hyper,
            inj_logits,
            sub_out.stride(0),
            hyper.stride(0),
            inj_logits.stride(0),
            HIDDEN=hidden,
            BLOCK_H=block_h,
            num_warps=8,
        )


def hc_combine_and_grouped_rmsnorm(
    sub_out: torch.Tensor,
    hyper: torch.Tensor,
    inj_logits: torch.Tensor,
    next_hc_norm_w: torch.Tensor,
    *,
    next_h_norm_out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Update `hyper` in-place (rounded to BF16) and write next sublayer's `GroupedGemmaRMSNorm`."""
    rows, hidden = sub_out.shape
    if rows > 0:
        block_h = triton.next_power_of_2(hidden)
        _hc_combine_and_grouped_rmsnorm_kernel[(rows, 4)](
            sub_out,
            hyper,
            inj_logits,
            next_hc_norm_w,
            next_h_norm_out,
            sub_out.stride(0),
            hyper.stride(0),
            inj_logits.stride(0),
            next_h_norm_out.stride(0),
            eps,
            HIDDEN=hidden,
            BLOCK_H=block_h,
            num_warps=8,
        )
    return next_h_norm_out


@triton.jit
def _mtp_fuse_residual_broadcast_kernel(
    emb_proj_ptr,
    hid_proj_ptr,
    out_ptr,
    stride_emb_row,
    stride_hid_row,
    stride_out_row,
    HIDDEN: tl.constexpr = 2048,
    BLOCK_H: tl.constexpr = 2048,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    emb = tl.load(emb_proj_ptr + row * stride_emb_row + cols, mask=mask, other=0.0).to(tl.float32)
    hid = tl.load(
        hid_proj_ptr + row * stride_hid_row + branch * HIDDEN + cols, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(
        out_ptr + row * stride_out_row + branch * HIDDEN + cols,
        (emb + hid).to(tl.bfloat16),
        mask=mask,
    )


def mtp_fuse_residual_broadcast(
    emb_proj: torch.Tensor,
    hid_proj: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    """Compute `(emb_proj[:, None, :] + hid_proj.view(rows, 4, hidden)).view(rows, 4 * hidden)` in BF16."""
    rows, hidden = emb_proj.shape
    if rows > 0:
        block_h = triton.next_power_of_2(hidden)
        _mtp_fuse_residual_broadcast_kernel[(rows, 4)](
            emb_proj,
            hid_proj,
            out,
            emb_proj.stride(0),
            hid_proj.stride(0),
            out.stride(0),
            HIDDEN=hidden,
            BLOCK_H=block_h,
            num_warps=8,
        )
    return out


# ---------------------------------------------------------------------------
# 2. Layer-1 PLE: 16-Head N-Gram Hash + Sharded Lookup, Signed-Sqrt Gate, Dilated Conv1d
# ---------------------------------------------------------------------------


@triton.jit
def _ple_ngram_lookup_decode_kernel(
    tokens_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    ple_hist_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    ngram_shard_ptr,
    local_embed_out_ptr,
    row_start,
    row_end,
    eos_token_id,
    num_active_rows,
    ple_scale,
    PLE_HEAD_DIM: tl.constexpr = 128,
    BLOCK_D: tl.constexpr = 128,
    USE_SCALE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d < PLE_HEAD_DIM
    PLE_DIM: tl.constexpr = 16 * PLE_HEAD_DIM
    if row >= num_active_rows:
        for h in tl.static_range(0, 16):
            tl.store(
                local_embed_out_ptr + row * PLE_DIM + h * PLE_HEAD_DIM + d,
                tl.zeros([BLOCK_D], dtype=tl.bfloat16),
                mask=d_mask,
            )
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    t0 = tl.load(tokens_ptr + row).to(tl.int64)
    eos_i64 = eos_token_id.to(tl.int64)

    hist_base = ple_hist_ptr + slot * 2
    if pos == 0:
        prev2 = eos_i64
        prev1 = eos_i64
    else:
        prev2 = tl.load(hist_base + 0).to(tl.int64)
        prev1 = tl.load(hist_base + 1).to(tl.int64)

    tl.store(hist_base + 0, prev1)
    tl.store(hist_base + 1, t0)

    # Exact SGLang `_shift_right_ignore_eos`: clamp `t2` iff `prev1 == eos_id` (never on `t0`).
    t1 = prev1
    t2 = tl.where(prev1 == eos_i64, eos_i64, prev2)

    m0 = tl.load(multipliers_ptr + 0).to(tl.int64)
    m1 = tl.load(multipliers_ptr + 1).to(tl.int64)
    m2 = tl.load(multipliers_ptr + 2).to(tl.int64)
    mix2 = (t0 * m0) ^ (t1 * m1)
    mix3 = mix2 ^ (t2 * m2)

    rs = row_start.to(tl.int64)
    re = row_end.to(tl.int64)
    for h in tl.static_range(0, 16):
        vh = tl.load(vocab_sizes_ptr + h).to(tl.int64)
        off_h = tl.load(offsets_ptr + h).to(tl.int64)
        mix = mix2 if h < 8 else mix3
        gid = (mix % vh) + off_h
        in_shard = (gid >= rs) & (gid < re)
        local_row = tl.where(in_shard, gid - rs, tl.zeros([], dtype=tl.int64)).to(tl.int64)
        raw = tl.load(
            ngram_shard_ptr + local_row * PLE_HEAD_DIM + d,
            mask=in_shard & d_mask,
            other=0.0,
        )
        vec = (raw.to(tl.float32) * ple_scale).to(tl.bfloat16) if USE_SCALE else raw.to(tl.bfloat16)
        tl.store(local_embed_out_ptr + row * PLE_DIM + h * PLE_HEAD_DIM + d, vec, mask=d_mask)


@triton.jit
def _ple_ngram_lookup_varlen_kernel(
    tokens_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    ple_hist_ptr,
    cached_ple_hist_ptr,
    restore_slot_ids_ptr,
    save_slot_ids_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    ngram_shard_ptr,
    local_embed_out_ptr,
    row_start,
    row_end,
    eos_token_id,
    num_cached_slots,
    ple_scale,
    HAS_CKPT: tl.constexpr,
    PLE_HEAD_DIM: tl.constexpr = 128,
    BLOCK_D: tl.constexpr = 128,
    USE_SCALE: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    eos_i64 = eos_token_id.to(tl.int64)
    hist_base = ple_hist_ptr + slot * 2

    restored = False
    prev2 = eos_i64
    prev1 = eos_i64
    if HAS_CKPT:
        r_slot = tl.load(restore_slot_ids_ptr + seq_idx).to(tl.int32)
        if (r_slot >= 0) & (r_slot < num_cached_slots):
            c_base = cached_ple_hist_ptr + r_slot.to(tl.int64) * 2
            prev2 = tl.load(c_base + 0).to(tl.int64)
            prev1 = tl.load(c_base + 1).to(tl.int64)
            restored = True
    if (not restored) & (start_pos != 0):
        prev2 = tl.load(hist_base + 0).to(tl.int64)
        prev1 = tl.load(hist_base + 1).to(tl.int64)

    m0 = tl.load(multipliers_ptr + 0).to(tl.int64)
    m1 = tl.load(multipliers_ptr + 1).to(tl.int64)
    m2 = tl.load(multipliers_ptr + 2).to(tl.int64)
    rs = row_start.to(tl.int64)
    re = row_end.to(tl.int64)
    d = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d < PLE_HEAD_DIM
    PLE_DIM: tl.constexpr = 16 * PLE_HEAD_DIM

    for row in range(q_start, q_end):
        t0 = tl.load(tokens_ptr + row).to(tl.int64)
        t1 = prev1
        t2 = tl.where(prev1 == eos_i64, eos_i64, prev2)
        mix2 = (t0 * m0) ^ (t1 * m1)
        mix3 = mix2 ^ (t2 * m2)
        for h in tl.static_range(0, 16):
            vh = tl.load(vocab_sizes_ptr + h).to(tl.int64)
            off_h = tl.load(offsets_ptr + h).to(tl.int64)
            mix = mix2 if h < 8 else mix3
            gid = (mix % vh) + off_h
            in_shard = (gid >= rs) & (gid < re)
            local_row = tl.where(in_shard, gid - rs, tl.zeros([], dtype=tl.int64)).to(tl.int64)
            raw = tl.load(
                ngram_shard_ptr + local_row * PLE_HEAD_DIM + d,
                mask=in_shard & d_mask,
                other=0.0,
            )
            vec = (raw.to(tl.float32) * ple_scale).to(tl.bfloat16) if USE_SCALE else raw.to(tl.bfloat16)
            tl.store(local_embed_out_ptr + row * PLE_DIM + h * PLE_HEAD_DIM + d, vec, mask=d_mask)
        prev2 = prev1
        prev1 = t0
        if HAS_CKPT:
            s_slot = tl.load(save_slot_ids_ptr + row).to(tl.int32)
            if (s_slot >= 0) & (s_slot < num_cached_slots):
                cs_base = cached_ple_hist_ptr + s_slot.to(tl.int64) * 2
                tl.store(cs_base + 0, prev2)
                tl.store(cs_base + 1, prev1)

    tl.store(hist_base + 0, prev2)
    tl.store(hist_base + 1, prev1)


@triton.jit
def _ple_signed_sqrt_gate_kernel(
    key_normed_ptr,
    query_normed_ptr,
    value_ptr,
    gated_value_out_ptr,
    stride_kn_row,
    stride_qn_row,
    stride_val_row,
    stride_out_row,
    HIDDEN: tl.constexpr = 2048,
    BLOCK_H: tl.constexpr = 2048,
    INV_SQRT_HIDDEN: tl.constexpr = 0.02209708691207961,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    b_cols = branch * HIDDEN + cols

    kn = tl.load(key_normed_ptr + row * stride_kn_row + b_cols, mask=mask, other=0.0).to(tl.float32)
    qn = tl.load(query_normed_ptr + row * stride_qn_row + b_cols, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(kn * qn, axis=0) * INV_SQRT_HIDDEN
    sign = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
    ssqrt = tl.sqrt(tl.maximum(tl.abs(dot), 1.0e-6)) * sign
    gate = tl.sigmoid(ssqrt)

    val = tl.load(value_ptr + row * stride_val_row + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        gated_value_out_ptr + row * stride_out_row + b_cols,
        (gate * val).to(tl.bfloat16),
        mask=mask,
    )


@triton.jit
def _ple_dilated_conv1d_decode_kernel(
    gv_normed_ptr,
    gated_value_ptr,
    hyper_ptr,
    ple_conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    stride_gv_row,
    stride_hyper_row,
    stride_state_slot,
    num_active_rows,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * 256 + tl.arange(0, 256)

    if row >= num_active_rows:
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(gv_normed_ptr + row * stride_gv_row + c).to(tl.float32)
    gv = tl.load(gated_value_ptr + row * stride_gv_row + c).to(tl.float32)
    hyp = tl.load(hyper_ptr + row * stride_hyper_row + c).to(tl.float32)

    st_base = ple_conv_state_ptr + slot * stride_state_slot + c * 9
    if pos == 0:
        s0 = tl.zeros([256], dtype=tl.float32)
        s1 = tl.zeros([256], dtype=tl.float32)
        s2 = tl.zeros([256], dtype=tl.float32)
        s3 = tl.zeros([256], dtype=tl.float32)
        s4 = tl.zeros([256], dtype=tl.float32)
        s5 = tl.zeros([256], dtype=tl.float32)
        s6 = tl.zeros([256], dtype=tl.float32)
        s7 = tl.zeros([256], dtype=tl.float32)
        s8 = tl.zeros([256], dtype=tl.float32)
    else:
        s0 = tl.load(st_base + 0).to(tl.float32)
        s1 = tl.load(st_base + 1).to(tl.float32)
        s2 = tl.load(st_base + 2).to(tl.float32)
        s3 = tl.load(st_base + 3).to(tl.float32)
        s4 = tl.load(st_base + 4).to(tl.float32)
        s5 = tl.load(st_base + 5).to(tl.float32)
        s6 = tl.load(st_base + 6).to(tl.float32)
        s7 = tl.load(st_base + 7).to(tl.float32)
        s8 = tl.load(st_base + 8).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3).to(tl.float32)

    acc = (w0 * s0 + w1 * s3 + w2 * s6 + w3 * x).to(tl.bfloat16).to(tl.float32)
    conv_act = (acc * tl.sigmoid(acc)).to(tl.bfloat16).to(tl.float32)
    ple_out = (gv + conv_act).to(tl.bfloat16).to(tl.float32)
    tl.store(hyper_ptr + row * stride_hyper_row + c, (hyp + ple_out).to(tl.bfloat16))

    tl.store(st_base + 0, s1.to(tl.bfloat16))
    tl.store(st_base + 1, s2.to(tl.bfloat16))
    tl.store(st_base + 2, s3.to(tl.bfloat16))
    tl.store(st_base + 3, s4.to(tl.bfloat16))
    tl.store(st_base + 4, s5.to(tl.bfloat16))
    tl.store(st_base + 5, s6.to(tl.bfloat16))
    tl.store(st_base + 6, s7.to(tl.bfloat16))
    tl.store(st_base + 7, s8.to(tl.bfloat16))
    tl.store(st_base + 8, x.to(tl.bfloat16))


@triton.jit
def _ple_dilated_conv1d_varlen_kernel(
    gv_normed_ptr,
    gated_value_ptr,
    hyper_ptr,
    ple_conv_state_ptr,
    cached_ple_conv_ptr,
    restore_slot_ids_ptr,
    save_slot_ids_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    stride_gv_row,
    stride_hyper_row,
    stride_state_slot,
    stride_cached_slot,
    num_cached_slots,
    HAS_CKPT: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * 128 + tl.arange(0, 128)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    st_base = ple_conv_state_ptr + slot * stride_state_slot + c * 9

    s0 = tl.zeros([128], dtype=tl.float32)
    s1 = tl.zeros([128], dtype=tl.float32)
    s2 = tl.zeros([128], dtype=tl.float32)
    s3 = tl.zeros([128], dtype=tl.float32)
    s4 = tl.zeros([128], dtype=tl.float32)
    s5 = tl.zeros([128], dtype=tl.float32)
    s6 = tl.zeros([128], dtype=tl.float32)
    s7 = tl.zeros([128], dtype=tl.float32)
    s8 = tl.zeros([128], dtype=tl.float32)
    restored = False
    if HAS_CKPT:
        r_slot = tl.load(restore_slot_ids_ptr + seq_idx).to(tl.int32)
        if (r_slot >= 0) & (r_slot < num_cached_slots):
            c_base = cached_ple_conv_ptr + r_slot.to(tl.int64) * stride_cached_slot + c * 9
            s0 = tl.load(c_base + 0).to(tl.float32)
            s1 = tl.load(c_base + 1).to(tl.float32)
            s2 = tl.load(c_base + 2).to(tl.float32)
            s3 = tl.load(c_base + 3).to(tl.float32)
            s4 = tl.load(c_base + 4).to(tl.float32)
            s5 = tl.load(c_base + 5).to(tl.float32)
            s6 = tl.load(c_base + 6).to(tl.float32)
            s7 = tl.load(c_base + 7).to(tl.float32)
            s8 = tl.load(c_base + 8).to(tl.float32)
            restored = True
    if (not restored) & (start_pos != 0):
        s0 = tl.load(st_base + 0).to(tl.float32)
        s1 = tl.load(st_base + 1).to(tl.float32)
        s2 = tl.load(st_base + 2).to(tl.float32)
        s3 = tl.load(st_base + 3).to(tl.float32)
        s4 = tl.load(st_base + 4).to(tl.float32)
        s5 = tl.load(st_base + 5).to(tl.float32)
        s6 = tl.load(st_base + 6).to(tl.float32)
        s7 = tl.load(st_base + 7).to(tl.float32)
        s8 = tl.load(st_base + 8).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(gv_normed_ptr + row * stride_gv_row + c).to(tl.float32)
        gv = tl.load(gated_value_ptr + row * stride_gv_row + c).to(tl.float32)
        hyp = tl.load(hyper_ptr + row * stride_hyper_row + c).to(tl.float32)

        acc = (w0 * s0 + w1 * s3 + w2 * s6 + w3 * x).to(tl.bfloat16).to(tl.float32)
        conv_act = (acc * tl.sigmoid(acc)).to(tl.bfloat16).to(tl.float32)
        ple_out = (gv + conv_act).to(tl.bfloat16).to(tl.float32)
        tl.store(hyper_ptr + row * stride_hyper_row + c, (hyp + ple_out).to(tl.bfloat16))

        s0 = s1
        s1 = s2
        s2 = s3
        s3 = s4
        s4 = s5
        s5 = s6
        s6 = s7
        s7 = s8
        s8 = x

        if HAS_CKPT:
            s_slot = tl.load(save_slot_ids_ptr + row).to(tl.int32)
            if (s_slot >= 0) & (s_slot < num_cached_slots):
                cs_base = cached_ple_conv_ptr + s_slot.to(tl.int64) * stride_cached_slot + c * 9
                tl.store(cs_base + 0, s0.to(tl.bfloat16))
                tl.store(cs_base + 1, s1.to(tl.bfloat16))
                tl.store(cs_base + 2, s2.to(tl.bfloat16))
                tl.store(cs_base + 3, s3.to(tl.bfloat16))
                tl.store(cs_base + 4, s4.to(tl.bfloat16))
                tl.store(cs_base + 5, s5.to(tl.bfloat16))
                tl.store(cs_base + 6, s6.to(tl.bfloat16))
                tl.store(cs_base + 7, s7.to(tl.bfloat16))
                tl.store(cs_base + 8, s8.to(tl.bfloat16))

    tl.store(st_base + 0, s0.to(tl.bfloat16))
    tl.store(st_base + 1, s1.to(tl.bfloat16))
    tl.store(st_base + 2, s2.to(tl.bfloat16))
    tl.store(st_base + 3, s3.to(tl.bfloat16))
    tl.store(st_base + 4, s4.to(tl.bfloat16))
    tl.store(st_base + 5, s5.to(tl.bfloat16))
    tl.store(st_base + 6, s6.to(tl.bfloat16))
    tl.store(st_base + 7, s7.to(tl.bfloat16))
    tl.store(st_base + 8, s8.to(tl.bfloat16))


@triton.jit
def _ple_build_ngram_mix_decode_kernel(
    tokens_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    ple_hist_ptr,
    multipliers_ptr,
    mix_out_ptr,
    eos_token_id,
    num_active_rows,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_active_rows:
        return
    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    t0 = tl.load(tokens_ptr + row).to(tl.int64)
    eos_i64 = eos_token_id.to(tl.int64)

    hist_base = ple_hist_ptr + slot * 2
    if pos == 0:
        prev2 = eos_i64
        prev1 = eos_i64
    else:
        prev2 = tl.load(hist_base + 0).to(tl.int64)
        prev1 = tl.load(hist_base + 1).to(tl.int64)

    tl.store(hist_base + 0, prev1)
    tl.store(hist_base + 1, t0)

    t1 = prev1
    t2 = tl.where(prev1 == eos_i64, eos_i64, prev2)
    m0 = tl.load(multipliers_ptr + 0).to(tl.int64)
    m1 = tl.load(multipliers_ptr + 1).to(tl.int64)
    m2 = tl.load(multipliers_ptr + 2).to(tl.int64)
    mix2 = (t0 * m0) ^ (t1 * m1)
    mix3 = mix2 ^ (t2 * m2)
    tl.store(mix_out_ptr + row * 2 + 0, mix2)
    tl.store(mix_out_ptr + row * 2 + 1, mix3)


@triton.jit
def _ple_build_ngram_mix_varlen_kernel(
    tokens_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    ple_hist_ptr,
    cached_ple_hist_ptr,
    restore_slot_ids_ptr,
    save_slot_ids_ptr,
    multipliers_ptr,
    mix_out_ptr,
    eos_token_id,
    num_cached_slots,
    HAS_CKPT: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    eos_i64 = eos_token_id.to(tl.int64)
    hist_base = ple_hist_ptr + slot * 2

    restored = False
    prev2 = eos_i64
    prev1 = eos_i64
    if HAS_CKPT:
        r_slot = tl.load(restore_slot_ids_ptr + seq_idx).to(tl.int32)
        if (r_slot >= 0) & (r_slot < num_cached_slots):
            c_base = cached_ple_hist_ptr + r_slot.to(tl.int64) * 2
            prev2 = tl.load(c_base + 0).to(tl.int64)
            prev1 = tl.load(c_base + 1).to(tl.int64)
            restored = True
    if (not restored) & (start_pos != 0):
        prev2 = tl.load(hist_base + 0).to(tl.int64)
        prev1 = tl.load(hist_base + 1).to(tl.int64)

    m0 = tl.load(multipliers_ptr + 0).to(tl.int64)
    m1 = tl.load(multipliers_ptr + 1).to(tl.int64)
    m2 = tl.load(multipliers_ptr + 2).to(tl.int64)

    for row in range(q_start, q_end):
        t0 = tl.load(tokens_ptr + row).to(tl.int64)
        t1 = prev1
        t2 = tl.where(prev1 == eos_i64, eos_i64, prev2)
        mix2 = (t0 * m0) ^ (t1 * m1)
        mix3 = mix2 ^ (t2 * m2)
        tl.store(mix_out_ptr + row * 2 + 0, mix2)
        tl.store(mix_out_ptr + row * 2 + 1, mix3)
        prev2 = prev1
        prev1 = t0
        if HAS_CKPT:
            s_slot = tl.load(save_slot_ids_ptr + row).to(tl.int32)
            if (s_slot >= 0) & (s_slot < num_cached_slots):
                cs_base = cached_ple_hist_ptr + s_slot.to(tl.int64) * 2
                tl.store(cs_base + 0, prev2)
                tl.store(cs_base + 1, prev1)

    tl.store(hist_base + 0, prev2)
    tl.store(hist_base + 1, prev1)


@triton.jit
def _ple_gather_ngram_from_mix_kernel(
    mix_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    ngram_shard_ptr,
    local_embed_out_ptr,
    row_start,
    row_end,
    num_active_rows,
    ple_scale,
    PLE_HEAD_DIM: tl.constexpr = 128,
    BLOCK_D: tl.constexpr = 128,
    USE_SCALE: tl.constexpr = False,
):
    # Grid: (rows, 16) — pipelines all 16 n-gram heads x all tokens concurrently over PCIe/HBM.
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d < PLE_HEAD_DIM
    PLE_DIM: tl.constexpr = 16 * PLE_HEAD_DIM
    if row >= num_active_rows:
        tl.store(
            local_embed_out_ptr + row * PLE_DIM + h * PLE_HEAD_DIM + d,
            tl.zeros([BLOCK_D], dtype=tl.bfloat16),
            mask=d_mask,
        )
        return
    mix_idx = tl.where(h < 8, 0, 1).to(tl.int64)
    mix = tl.load(mix_ptr + row * 2 + mix_idx).to(tl.int64)
    vh = tl.load(vocab_sizes_ptr + h).to(tl.int64)
    off_h = tl.load(offsets_ptr + h).to(tl.int64)
    rs = row_start.to(tl.int64)
    re = row_end.to(tl.int64)
    gid = (mix % vh) + off_h
    in_shard = (gid >= rs) & (gid < re)
    local_row = tl.where(in_shard, gid - rs, tl.zeros([], dtype=tl.int64)).to(tl.int64)
    raw = tl.load(
        ngram_shard_ptr + local_row * PLE_HEAD_DIM + d,
        mask=in_shard & d_mask,
        other=0.0,
    )
    vec = (raw.to(tl.float32) * ple_scale).to(tl.bfloat16) if USE_SCALE else raw.to(tl.bfloat16)
    tl.store(local_embed_out_ptr + row * PLE_DIM + h * PLE_HEAD_DIM + d, vec, mask=d_mask)


def ple_ngram_lookup_decode(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    ple_hist: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    ngram_shard: torch.Tensor,
    *,
    local_embed_out: torch.Tensor,
    row_start: int,
    row_end: int,
    eos_token_id: int,
    num_active_rows: int,
    mix_buf: torch.Tensor | None = None,
    ple_scale: float = 1.0,
) -> torch.Tensor:
    rows = tokens.shape[0]
    if rows == 0:
        return local_embed_out
    ple_head_dim = int(ngram_shard.shape[1])
    block_d = triton.next_power_of_2(ple_head_dim)
    use_scale = ngram_shard.dtype == torch.float8_e4m3fn or ple_scale != 1.0
    if mix_buf is not None:
        _ple_build_ngram_mix_decode_kernel[(rows,)](
            tokens,
            positions,
            req_slot_ids,
            ple_hist,
            multipliers,
            mix_buf,
            eos_token_id,
            num_active_rows,
            num_warps=1,
        )
        _ple_gather_ngram_from_mix_kernel[(rows, 16)](
            mix_buf,
            vocab_sizes,
            offsets,
            ngram_shard,
            local_embed_out,
            row_start,
            row_end,
            num_active_rows,
            float(ple_scale),
            PLE_HEAD_DIM=ple_head_dim,
            BLOCK_D=block_d,
            USE_SCALE=use_scale,
            num_warps=4,
        )
        return local_embed_out
    _ple_ngram_lookup_decode_kernel[(rows,)](
        tokens,
        positions,
        req_slot_ids,
        ple_hist,
        multipliers,
        vocab_sizes,
        offsets,
        ngram_shard,
        local_embed_out,
        row_start,
        row_end,
        eos_token_id,
        num_active_rows,
        float(ple_scale),
        PLE_HEAD_DIM=ple_head_dim,
        BLOCK_D=block_d,
        USE_SCALE=use_scale,
        num_warps=4,
    )
    return local_embed_out


def ple_ngram_lookup_varlen(
    tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    ple_hist: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    ngram_shard: torch.Tensor,
    *,
    local_embed_out: torch.Tensor,
    row_start: int,
    row_end: int,
    eos_token_id: int,
    num_seqs: int,
    cached_ple_hist: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    mix_buf: torch.Tensor | None = None,
    ple_scale: float = 1.0,
) -> torch.Tensor:
    rows = tokens.shape[0]
    if rows == 0 or num_seqs == 0:
        return local_embed_out
    ple_head_dim = int(ngram_shard.shape[1])
    block_d = triton.next_power_of_2(ple_head_dim)
    use_scale = ngram_shard.dtype == torch.float8_e4m3fn or ple_scale != 1.0
    has_ckpt = (
        cached_ple_hist is not None
        and restore_slot_ids is not None
        and save_slot_ids is not None
    )
    if mix_buf is not None:
        _ple_build_ngram_mix_varlen_kernel[(num_seqs,)](
            tokens,
            query_start_loc,
            positions,
            req_slot_ids,
            ple_hist,
            cached_ple_hist if has_ckpt else ple_hist,
            restore_slot_ids if has_ckpt else positions,
            save_slot_ids if has_ckpt else positions,
            multipliers,
            mix_buf,
            eos_token_id,
            cached_ple_hist.shape[0] if has_ckpt else 0,
            HAS_CKPT=has_ckpt,
            num_warps=1,
        )
        _ple_gather_ngram_from_mix_kernel[(rows, 16)](
            mix_buf,
            vocab_sizes,
            offsets,
            ngram_shard,
            local_embed_out,
            row_start,
            row_end,
            rows,
            float(ple_scale),
            PLE_HEAD_DIM=ple_head_dim,
            BLOCK_D=block_d,
            USE_SCALE=use_scale,
            num_warps=4,
        )
        return local_embed_out
    _ple_ngram_lookup_varlen_kernel[(num_seqs,)](
        tokens,
        query_start_loc,
        positions,
        req_slot_ids,
        ple_hist,
        cached_ple_hist if has_ckpt else ple_hist,
        restore_slot_ids if has_ckpt else positions,
        save_slot_ids if has_ckpt else positions,
        multipliers,
        vocab_sizes,
        offsets,
        ngram_shard,
        local_embed_out,
        row_start,
        row_end,
        eos_token_id,
        cached_ple_hist.shape[0] if has_ckpt else 0,
        float(ple_scale),
        HAS_CKPT=has_ckpt,
        PLE_HEAD_DIM=ple_head_dim,
        BLOCK_D=block_d,
        USE_SCALE=use_scale,
        num_warps=4,
    )
    return local_embed_out


def ple_gate_and_conv_decode(
    ngram_embed: torch.Tensor,
    hyper: torch.Tensor,
    w_ple_kv: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    conv_w: torch.Tensor,
    ple_conv_state: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    ple_kv_buf: torch.Tensor,
    key_normed_buf: torch.Tensor,
    query_normed_buf: torch.Tensor,
    gated_value_buf: torch.Tensor,
    gv_normed_buf: torch.Tensor,
    num_active_rows: int,
    eps: float,
) -> None:
    rows = ngram_embed.shape[0]
    if rows == 0:
        return
    hc_hidden = hyper.shape[1]
    hidden = hc_hidden // 4
    block_h = triton.next_power_of_2(hidden)
    kv = ple_kv_buf[:rows]
    torch.matmul(ngram_embed, w_ple_kv.t(), out=kv)
    key = kv[:, :hc_hidden]
    value = kv[:, hc_hidden:]
    kn = key_normed_buf[:rows]
    qn = query_normed_buf[:rows]
    gv = gated_value_buf[:rows]
    gvn = gv_normed_buf[:rows]
    grouped_zero_centered_rmsnorm(key, norm_key_w, out=kn, eps=eps)
    grouped_zero_centered_rmsnorm(hyper, norm_query_w, out=qn, eps=eps)
    _ple_signed_sqrt_gate_kernel[(rows, 4)](
        kn,
        qn,
        value,
        gv,
        kn.stride(0),
        qn.stride(0),
        value.stride(0),
        gv.stride(0),
        HIDDEN=hidden,
        BLOCK_H=block_h,
        INV_SQRT_HIDDEN=hidden**-0.5,
        num_warps=8,
    )
    grouped_zero_centered_rmsnorm(gv, norm_conv_w, out=gvn, eps=eps)
    _ple_dilated_conv1d_decode_kernel[(rows, hc_hidden // 256)](
        gvn,
        gv,
        hyper,
        ple_conv_state,
        conv_w,
        positions,
        req_slot_ids,
        gvn.stride(0),
        hyper.stride(0),
        ple_conv_state.stride(0),
        num_active_rows,
        num_warps=4,
    )


def ple_gate_and_conv_varlen(
    ngram_embed: torch.Tensor,
    hyper: torch.Tensor,
    w_ple_kv: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    conv_w: torch.Tensor,
    ple_conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    ple_kv_buf: torch.Tensor,
    key_normed_buf: torch.Tensor,
    query_normed_buf: torch.Tensor,
    gated_value_buf: torch.Tensor,
    gv_normed_buf: torch.Tensor,
    num_seqs: int,
    eps: float,
    cached_ple_conv: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
) -> None:
    rows = ngram_embed.shape[0]
    if rows == 0 or num_seqs == 0:
        return
    hc_hidden = hyper.shape[1]
    hidden = hc_hidden // 4
    block_h = triton.next_power_of_2(hidden)
    kv = ple_kv_buf[:rows]
    torch.matmul(ngram_embed, w_ple_kv.t(), out=kv)
    key = kv[:, :hc_hidden]
    value = kv[:, hc_hidden:]
    kn = key_normed_buf[:rows]
    qn = query_normed_buf[:rows]
    gv = gated_value_buf[:rows]
    gvn = gv_normed_buf[:rows]
    grouped_zero_centered_rmsnorm(key, norm_key_w, out=kn, eps=eps)
    grouped_zero_centered_rmsnorm(hyper, norm_query_w, out=qn, eps=eps)
    _ple_signed_sqrt_gate_kernel[(rows, 4)](
        kn,
        qn,
        value,
        gv,
        kn.stride(0),
        qn.stride(0),
        value.stride(0),
        gv.stride(0),
        HIDDEN=hidden,
        BLOCK_H=block_h,
        INV_SQRT_HIDDEN=hidden**-0.5,
        num_warps=8,
    )
    grouped_zero_centered_rmsnorm(gv, norm_conv_w, out=gvn, eps=eps)
    has_ckpt = (
        cached_ple_conv is not None
        and restore_slot_ids is not None
        and save_slot_ids is not None
    )
    _ple_dilated_conv1d_varlen_kernel[(num_seqs, hc_hidden // 128)](
        gvn,
        gv,
        hyper,
        ple_conv_state,
        cached_ple_conv if has_ckpt else ple_conv_state,
        restore_slot_ids if has_ckpt else positions,
        save_slot_ids if has_ckpt else positions,
        conv_w,
        query_start_loc,
        positions,
        req_slot_ids,
        gvn.stride(0),
        hyper.stride(0),
        ple_conv_state.stride(0),
        cached_ple_conv.stride(0) if has_ckpt else ple_conv_state.stride(0),
        cached_ple_conv.shape[0] if has_ckpt else 0,
        HAS_CKPT=has_ckpt,
        num_warps=4,
    )


@triton.jit
def _copy_slot_idx_k_tail_kernel(
    idx_k_tail_ptr,
    saved_buf_ptr,
    slot_ptr,
    stride_tail_slot,
    SAVE: tl.constexpr,
):
    slot = tl.load(slot_ptr).to(tl.int64)
    base = idx_k_tail_ptr + slot * stride_tail_slot
    d128 = tl.arange(0, 128)
    for r in tl.static_range(0, 3):
        off = r * 128 + d128
        if SAVE:
            tl.store(saved_buf_ptr + off, tl.load(base + off))
        else:
            tl.store(base + off, tl.load(saved_buf_ptr + off))


def copy_slot_idx_k_tail(
    idx_k_tail: torch.Tensor,
    saved_buf: torch.Tensor,
    slot_gpu: torch.Tensor,
    *,
    save: bool,
) -> None:
    """Save or restore one slot's `[3, 128]` QSA `idx_k_tail` on GPU (CUDA-Graph-safe)."""
    _copy_slot_idx_k_tail_kernel[(1,)](
        idx_k_tail,
        saved_buf,
        slot_gpu,
        idx_k_tail.stride(0),
        SAVE=save,
        num_warps=4,
    )


@triton.jit
def _copy_slot_idx_k_tail_batch_kernel(
    idx_k_tail_ptr,
    saved_buf_ptr,
    slots_ptr,
    stride_tail_slot,
    stride_saved_row,
    num_slots,
    SAVE: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64)
    if idx >= num_slots:
        return
    slot = tl.load(slots_ptr + idx).to(tl.int64)
    base = idx_k_tail_ptr + slot * stride_tail_slot
    sbase = saved_buf_ptr + idx * stride_saved_row
    d128 = tl.arange(0, 128)
    for r in tl.static_range(0, 3):
        off = r * 128 + d128
        if SAVE:
            tl.store(sbase + off, tl.load(base + off))
        else:
            tl.store(base + off, tl.load(sbase + off))


def copy_slot_idx_k_tail_batch(
    idx_k_tail: torch.Tensor,
    saved_buf: torch.Tensor,
    slots_gpu: torch.Tensor,
    num_slots: int,
    *,
    save: bool,
) -> None:
    """Save or restore `num_slots` QSA `[3, 128]` `idx_k_tail` entries on GPU (CUDA-Graph-safe)."""
    if num_slots <= 0:
        return
    _copy_slot_idx_k_tail_batch_kernel[(num_slots,)](
        idx_k_tail,
        saved_buf,
        slots_gpu,
        idx_k_tail.stride(0),
        saved_buf.stride(0),
        num_slots,
        SAVE=save,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 3. QSA Prologue (Q/Gate/K/V + 4-Head Indexer Q + Block-4 Compressed-K Cache)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_qsa_qkv_and_idxq_prologue_kernel(
    qkv_idx_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slot_ids_ptr,
    page_table_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    idx_q_norm_w_ptr,
    cos_cache_ptr,
    sin_cache_ptr,
    q_out_ptr,
    gate_out_ptr,
    idx_q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    stride_in_row,
    stride_pt_slot,
    stride_kv_page,
    eps,
    DUMMY_SLOT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_Q_LOCAL: tl.constexpr = 2,
    N_KV_LOCAL: tl.constexpr = 1,
):
    # qkv_idx row layout (`N_Q_LOCAL * 512 + N_KV_LOCAL * 512 + 640` cols):
    # [0 : N_Q_LOCAL*512]                         interleaved (Q_h [256], Gate_h [256])
    # [N_Q_LOCAL*512 : +N_KV_LOCAL*256]           K_0 .. K_{N_KV_LOCAL-1}
    # [N_Q_LOCAL*512+N_KV_LOCAL*256 : +256*KV]    V_0 .. V_{N_KV_LOCAL-1}
    # [idx_q_off : idx_q_off + 512]               idx_q (4 heads * 128)
    # [idx_q_off + 512 : idx_q_off + 640]         idx_k_raw (128)
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    rope_pos = tl.load(rope_positions_ptr + row).to(tl.int64)
    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)

    d_full = tl.arange(0, 256)
    d128 = tl.arange(0, 128)
    d_half = tl.arange(0, 32)
    qw = 1.0 + tl.load(q_norm_w_ptr + d_full).to(tl.float32)
    kw = 1.0 + tl.load(k_norm_w_ptr + d_full).to(tl.float32)
    iqw = 1.0 + tl.load(idx_q_norm_w_ptr + d128).to(tl.float32)

    cos_h = tl.load(cos_cache_ptr + rope_pos * 32 + d_half).to(tl.bfloat16).to(tl.float32)
    sin_h = tl.load(sin_cache_ptr + rope_pos * 32 + d_half).to(tl.bfloat16).to(tl.float32)

    base = qkv_idx_ptr + row * stride_in_row
    # A 32-lane RoPE slice can read a different warp’s unfinished RMSNorm store.
    # Recompute the rotated lanes from input, rounding to BF16 before RoPE.
    q_row_stride = N_Q_LOCAL * 256
    for qh in tl.static_range(0, N_Q_LOCAL):
        g_h = tl.load(base + qh * 512 + 256 + d_full)
        tl.store(gate_out_ptr + row * q_row_stride + qh * 256 + d_full, g_h)
        q_h = tl.load(base + qh * 512 + d_full).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q_h * q_h, axis=0) * (1.0 / 256.0) + eps)
        q_dst = q_out_ptr + row * q_row_stride + qh * 256
        tl.store(q_dst + d_full, (q_h * q_inv * qw).to(tl.bfloat16), mask=d_full >= 64)
        q_lo = (
            (
                tl.load(base + qh * 512 + d_half).to(tl.float32)
                * q_inv
                * (1.0 + tl.load(q_norm_w_ptr + d_half).to(tl.float32))
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        q_hi = (
            (
                tl.load(base + qh * 512 + 32 + d_half).to(tl.float32)
                * q_inv
                * (1.0 + tl.load(q_norm_w_ptr + 32 + d_half).to(tl.float32))
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        tl.store(q_dst + d_half, (q_lo * cos_h - q_hi * sin_h).to(tl.bfloat16))
        tl.store(q_dst + 32 + d_half, (q_hi * cos_h + q_lo * sin_h).to(tl.bfloat16))

    # Graph padding shares a reserved slot. It must never compete for KV writes.
    if slot != DUMMY_SLOT:
        # K + partial RoPE + V write to paged cache (`[num_pages, 16, N_KV_LOCAL, 256]`)
        page_idx = pos // PAGE_SIZE
        page_off = pos % PAGE_SIZE
        phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
        k_in_off = N_Q_LOCAL * 512
        v_in_off = k_in_off + N_KV_LOCAL * 256
        for kvh in tl.static_range(0, N_KV_LOCAL):
            kv_dst_off = phys_page * stride_kv_page + page_off * (N_KV_LOCAL * 256) + kvh * 256
            k_h = tl.load(base + k_in_off + kvh * 256 + d_full).to(tl.float32)
            k_inv = tl.rsqrt(tl.sum(k_h * k_h, axis=0) * (1.0 / 256.0) + eps)
            tl.store(
                k_cache_ptr + kv_dst_off + d_full, (k_h * k_inv * kw).to(tl.bfloat16), mask=d_full >= 64
            )
            k_lo = (
                (
                    tl.load(base + k_in_off + kvh * 256 + d_half).to(tl.float32)
                    * k_inv
                    * (1.0 + tl.load(k_norm_w_ptr + d_half).to(tl.float32))
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            k_hi = (
                (
                    tl.load(base + k_in_off + kvh * 256 + 32 + d_half).to(tl.float32)
                    * k_inv
                    * (1.0 + tl.load(k_norm_w_ptr + 32 + d_half).to(tl.float32))
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            tl.store(k_cache_ptr + kv_dst_off + d_half, (k_lo * cos_h - k_hi * sin_h).to(tl.bfloat16))
            tl.store(
                k_cache_ptr + kv_dst_off + 32 + d_half, (k_hi * cos_h + k_lo * sin_h).to(tl.bfloat16)
            )
            v_h = tl.load(base + v_in_off + kvh * 256 + d_full)
            tl.store(v_cache_ptr + kv_dst_off + d_full, v_h)

    # 4-head indexer Q: GemmaRMSNorm(128) + partial NeoX RoPE(64)
    idx_q_off = N_Q_LOCAL * 512 + N_KV_LOCAL * 512
    iq_out_base = idx_q_out_ptr + row * 512
    for ih in tl.static_range(0, 4):
        iq = tl.load(base + idx_q_off + ih * 128 + d128).to(tl.float32)
        iq_inv = tl.rsqrt(tl.sum(iq * iq, axis=0) * (1.0 / 128.0) + eps)
        tl.store(
            iq_out_base + ih * 128 + d128, (iq * iq_inv * iqw).to(tl.bfloat16), mask=d128 >= 64
        )
        iq_lo = (
            (
                tl.load(base + idx_q_off + ih * 128 + d_half).to(tl.float32)
                * iq_inv
                * (1.0 + tl.load(idx_q_norm_w_ptr + d_half).to(tl.float32))
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        iq_hi = (
            (
                tl.load(base + idx_q_off + ih * 128 + 32 + d_half).to(tl.float32)
                * iq_inv
                * (1.0 + tl.load(idx_q_norm_w_ptr + 32 + d_half).to(tl.float32))
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        tl.store(iq_out_base + ih * 128 + d_half, (iq_lo * cos_h - iq_hi * sin_h).to(tl.bfloat16))
        tl.store(
            iq_out_base + ih * 128 + 32 + d_half,
            (iq_hi * cos_h + iq_lo * sin_h).to(tl.bfloat16),
        )


@triton.jit
def _qwen4_qsa_idxk_decode_kernel(
    qkv_idx_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slot_ids_ptr,
    page_table_ptr,
    idx_k_norm_w_ptr,
    cos_cache_ptr,
    sin_cache_ptr,
    idx_k_tail_ptr,
    idx_k_comp_cache_ptr,
    stride_in_row,
    stride_pt_slot,
    stride_tail_slot,
    stride_comp_page,
    eps,
    num_active_rows,
    IDX_K_OFFSET: tl.constexpr = 2048,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_active_rows:
        return
    pos = tl.load(positions_ptr + row).to(tl.int64)
    rope_pos = tl.load(rope_positions_ptr + row).to(tl.int64)
    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    d128 = tl.arange(0, 128)
    d_half = tl.arange(0, 32)

    k_raw = tl.load(qkv_idx_ptr + row * stride_in_row + IDX_K_OFFSET + d128)
    tail_base = idx_k_tail_ptr + slot * stride_tail_slot
    rem = pos % 4
    if pos == 0:
        z = tl.zeros([128], dtype=tl.bfloat16)
        tl.store(tail_base + 128 + d128, z)
        tl.store(tail_base + 256 + d128, z)

    if rem < 3:
        tl.store(tail_base + rem * 128 + d128, k_raw)
        return

    # `rem == 3`: complete aligned 4-token block `blk = pos // 4`
    blk = pos // 4
    t0 = tl.load(tail_base + 0 + d128).to(tl.float32)
    t1 = tl.load(tail_base + 128 + d128).to(tl.float32)
    t2 = tl.load(tail_base + 256 + d128).to(tl.float32)
    t3 = k_raw.to(tl.float32)
    k_mean = ((t0 + t1 + t2 + t3) * 0.25).to(tl.bfloat16).to(tl.float32)
    ikw = 1.0 + tl.load(idx_k_norm_w_ptr + d128).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(k_mean * k_mean, axis=0) * (1.0 / 128.0) + eps)

    page_idx = blk // 4  # 4 compressed blocks per 16-token KV page
    blk_in_page = blk % 4
    phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
    dst_ptr = idx_k_comp_cache_ptr + phys_page * stride_comp_page + blk_in_page * 128

    tl.store(dst_ptr + d128, (k_mean * inv_rms * ikw).to(tl.bfloat16))
    blk_rope_start = tl.maximum(rope_pos - 3, 0)
    cos_b = tl.load(cos_cache_ptr + blk_rope_start * 32 + d_half).to(tl.bfloat16).to(tl.float32)
    sin_b = tl.load(sin_cache_ptr + blk_rope_start * 32 + d_half).to(tl.bfloat16).to(tl.float32)
    k_lo = tl.load(dst_ptr + d_half).to(tl.float32)
    k_hi = tl.load(dst_ptr + 32 + d_half).to(tl.float32)
    tl.store(dst_ptr + d_half, (k_lo * cos_b - k_hi * sin_b).to(tl.bfloat16))
    tl.store(dst_ptr + 32 + d_half, (k_hi * cos_b + k_lo * sin_b).to(tl.bfloat16))


@triton.jit
def _qwen4_qsa_idxk_varlen_kernel(
    qkv_idx_ptr,
    query_start_loc_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slot_ids_ptr,
    page_table_ptr,
    idx_k_norm_w_ptr,
    cos_cache_ptr,
    sin_cache_ptr,
    idx_k_tail_ptr,
    cached_idx_k_tail_ptr,
    restore_slot_ids_ptr,
    save_slot_ids_ptr,
    idx_k_comp_cache_ptr,
    stride_in_row,
    stride_pt_slot,
    stride_tail_slot,
    stride_comp_page,
    eps,
    num_cached_slots,
    HAS_CKPT: tl.constexpr,
    IDX_K_OFFSET: tl.constexpr = 2048,
    USE_ROW_COS_SIN: tl.constexpr = False,
    HAS_ROPE_POS: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    start_pos_i64 = start_pos.to(tl.int64)
    rope_delta = (
        tl.load(rope_positions_ptr + q_start).to(tl.int64) - start_pos_i64 if HAS_ROPE_POS else 0
    )
    d128 = tl.arange(0, 128)
    d_half = tl.arange(0, 32)
    ikw = 1.0 + tl.load(idx_k_norm_w_ptr + d128).to(tl.float32)

    tail_base = idx_k_tail_ptr + slot * stride_tail_slot
    t0 = tl.zeros([128], dtype=tl.bfloat16)
    t1 = tl.zeros([128], dtype=tl.bfloat16)
    t2 = tl.zeros([128], dtype=tl.bfloat16)
    restored = False
    if HAS_CKPT:
        r_slot = tl.load(restore_slot_ids_ptr + seq_idx).to(tl.int32)
        if (r_slot >= 0) & (r_slot < num_cached_slots):
            c_base = cached_idx_k_tail_ptr + r_slot.to(tl.int64) * stride_tail_slot
            t0 = tl.load(c_base + 0 + d128)
            t1 = tl.load(c_base + 128 + d128)
            t2 = tl.load(c_base + 256 + d128)
            restored = True
    if (not restored) & (start_pos != 0):
        t0 = tl.load(tail_base + 0 + d128)
        t1 = tl.load(tail_base + 128 + d128)
        t2 = tl.load(tail_base + 256 + d128)

    for row in range(q_start, q_end):
        pos = tl.load(positions_ptr + row).to(tl.int64)
        k_raw = tl.load(qkv_idx_ptr + row * stride_in_row + IDX_K_OFFSET + d128)
        rem = pos % 4
        if rem == 0:
            t0 = k_raw
        elif rem == 1:
            t1 = k_raw
        elif rem == 2:
            t2 = k_raw
        else:
            blk = pos // 4
            blk_start = blk * 4
            k_mean = (
                (t0.to(tl.float32) + t1.to(tl.float32) + t2.to(tl.float32) + k_raw.to(tl.float32))
                * 0.25
            ).to(tl.bfloat16).to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(k_mean * k_mean, axis=0) * (1.0 / 128.0) + eps)
            page_idx = blk // 4
            blk_in_page = blk % 4
            phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
            dst_ptr = idx_k_comp_cache_ptr + phys_page * stride_comp_page + blk_in_page * 128
            tl.store(dst_ptr + d128, (k_mean * inv_rms * ikw).to(tl.bfloat16))
            cos_idx = (
                tl.maximum(q_start, q_start + (blk_start - start_pos_i64))
                if USE_ROW_COS_SIN
                else tl.maximum(0, blk_start + rope_delta)
            )
            cos_b = tl.load(cos_cache_ptr + cos_idx * 32 + d_half).to(tl.bfloat16).to(tl.float32)
            sin_b = tl.load(sin_cache_ptr + cos_idx * 32 + d_half).to(tl.bfloat16).to(tl.float32)
            k_lo = tl.load(dst_ptr + d_half).to(tl.float32)
            k_hi = tl.load(dst_ptr + 32 + d_half).to(tl.float32)
            tl.store(dst_ptr + d_half, (k_lo * cos_b - k_hi * sin_b).to(tl.bfloat16))
            tl.store(dst_ptr + 32 + d_half, (k_hi * cos_b + k_lo * sin_b).to(tl.bfloat16))

        if HAS_CKPT:
            s_slot = tl.load(save_slot_ids_ptr + row).to(tl.int32)
            if (s_slot >= 0) & (s_slot < num_cached_slots):
                cs_base = cached_idx_k_tail_ptr + s_slot.to(tl.int64) * stride_tail_slot
                tl.store(cs_base + 0 + d128, t0)
                tl.store(cs_base + 128 + d128, t1)
                tl.store(cs_base + 256 + d128, t2)

    tl.store(tail_base + 0 + d128, t0)
    tl.store(tail_base + 128 + d128, t1)
    tl.store(tail_base + 256 + d128, t2)


@triton.jit
def _qwen4_qsa_idxk_blocks_parallel_kernel(
    qkv_idx_ptr,
    query_start_loc_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slot_ids_ptr,
    page_table_ptr,
    idx_k_norm_w_ptr,
    cos_cache_ptr,
    sin_cache_ptr,
    idx_k_tail_ptr,
    idx_k_comp_cache_ptr,
    stride_in_row,
    stride_pt_slot,
    stride_tail_slot,
    stride_comp_page,
    eps,
    IDX_K_OFFSET: tl.constexpr = 2048,
    USE_ROW_COS_SIN: tl.constexpr = False,
    HAS_ROPE_POS: tl.constexpr = False,
):
    # Parallel Block-4 compressed-K writer for non-checkpointed varlen prefill:
    # grid = (cdiv(max_q_len, 4) + 1, num_seqs). Each CTA compresses one independent 4-token block.
    blk_rel = tl.program_id(0).to(tl.int64)
    seq_idx = tl.program_id(1).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    q_len = q_end - q_start
    if q_len <= 0:
        return

    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    rope_delta = (
        tl.load(rope_positions_ptr + q_start).to(tl.int64) - start_pos if HAS_ROPE_POS else 0
    )
    end_pos = start_pos + q_len - 1
    first_blk = start_pos // 4
    blk = first_blk + blk_rel
    blk_start = blk * 4
    if blk_start + 3 > end_pos:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    d_lo = tl.arange(0, 32)
    d_hi = 32 + tl.arange(0, 32)
    d_rest = 64 + tl.arange(0, 64)
    tail_base = idx_k_tail_ptr + slot * stride_tail_slot

    p0 = blk_start
    p1 = blk_start + 1
    p2 = blk_start + 2
    p3 = blk_start + 3

    ptr0 = (
        qkv_idx_ptr + (q_start + p0 - start_pos) * stride_in_row + IDX_K_OFFSET
        if p0 >= start_pos
        else tail_base + 0
    )
    ptr1 = (
        qkv_idx_ptr + (q_start + p1 - start_pos) * stride_in_row + IDX_K_OFFSET
        if p1 >= start_pos
        else tail_base + 128
    )
    ptr2 = (
        qkv_idx_ptr + (q_start + p2 - start_pos) * stride_in_row + IDX_K_OFFSET
        if p2 >= start_pos
        else tail_base + 256
    )
    ptr3 = qkv_idx_ptr + (q_start + p3 - start_pos) * stride_in_row + IDX_K_OFFSET

    km_lo = (
        (
            tl.load(ptr0 + d_lo).to(tl.float32)
            + tl.load(ptr1 + d_lo).to(tl.float32)
            + tl.load(ptr2 + d_lo).to(tl.float32)
            + tl.load(ptr3 + d_lo).to(tl.float32)
        )
        * 0.25
    ).to(tl.bfloat16).to(tl.float32)
    km_hi = (
        (
            tl.load(ptr0 + d_hi).to(tl.float32)
            + tl.load(ptr1 + d_hi).to(tl.float32)
            + tl.load(ptr2 + d_hi).to(tl.float32)
            + tl.load(ptr3 + d_hi).to(tl.float32)
        )
        * 0.25
    ).to(tl.bfloat16).to(tl.float32)
    km_rest = (
        (
            tl.load(ptr0 + d_rest).to(tl.float32)
            + tl.load(ptr1 + d_rest).to(tl.float32)
            + tl.load(ptr2 + d_rest).to(tl.float32)
            + tl.load(ptr3 + d_rest).to(tl.float32)
        )
        * 0.25
    ).to(tl.bfloat16).to(tl.float32)

    ssq = (
        tl.sum(km_lo * km_lo, axis=0)
        + tl.sum(km_hi * km_hi, axis=0)
        + tl.sum(km_rest * km_rest, axis=0)
    )
    inv_rms = tl.rsqrt(ssq * (1.0 / 128.0) + eps)

    ikw_lo = 1.0 + tl.load(idx_k_norm_w_ptr + d_lo).to(tl.float32)
    ikw_hi = 1.0 + tl.load(idx_k_norm_w_ptr + d_hi).to(tl.float32)
    ikw_rest = 1.0 + tl.load(idx_k_norm_w_ptr + d_rest).to(tl.float32)

    k_lo = (km_lo * inv_rms * ikw_lo).to(tl.bfloat16).to(tl.float32)
    k_hi = (km_hi * inv_rms * ikw_hi).to(tl.bfloat16).to(tl.float32)
    k_rest = (km_rest * inv_rms * ikw_rest).to(tl.bfloat16)

    cos_idx = (
        tl.maximum(q_start, q_start + (blk_start - start_pos))
        if USE_ROW_COS_SIN
        else tl.maximum(0, blk_start + rope_delta)
    )
    cos_b = tl.load(cos_cache_ptr + cos_idx * 32 + d_lo).to(tl.bfloat16).to(tl.float32)
    sin_b = tl.load(sin_cache_ptr + cos_idx * 32 + d_lo).to(tl.bfloat16).to(tl.float32)

    page_idx = blk // 4
    blk_in_page = blk % 4
    phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
    dst_ptr = idx_k_comp_cache_ptr + phys_page * stride_comp_page + blk_in_page * 128

    tl.store(dst_ptr + d_lo, (k_lo * cos_b - k_hi * sin_b).to(tl.bfloat16))
    tl.store(dst_ptr + d_hi, (k_hi * cos_b + k_lo * sin_b).to(tl.bfloat16))
    tl.store(dst_ptr + d_rest, k_rest)


@triton.jit
def _qwen4_qsa_idxk_update_tail_kernel(
    qkv_idx_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    idx_k_tail_ptr,
    stride_in_row,
    stride_tail_slot,
    IDX_K_OFFSET: tl.constexpr = 2048,
):
    # Updates persistent `idx_k_tail[slot, 0..2, 128]` for each sequence after parallel Block-4 writes.
    seq_idx = tl.program_id(0).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    q_len = q_end - q_start
    if q_len <= 0:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    end_pos = start_pos + q_len - 1
    d128 = tl.arange(0, 128)
    tail_base = idx_k_tail_ptr + slot * stride_tail_slot
    zeros = tl.zeros([128], dtype=tl.bfloat16)

    # For each slot rem in (0, 1, 2), find the last position `p <= end_pos` with `p % 4 == rem`.
    for rem in tl.static_range(0, 3):
        p_rem = end_pos - ((end_pos - rem) & 3)
        if (p_rem >= start_pos) & (p_rem <= end_pos):
            val = tl.load(
                qkv_idx_ptr + (q_start + p_rem - start_pos) * stride_in_row + IDX_K_OFFSET + d128
            )
            tl.store(tail_base + rem * 128 + d128, val)
        elif start_pos == 0:
            tl.store(tail_base + rem * 128 + d128, zeros)


def qwen4_qsa_prologue_decode(
    qkv_idx: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    page_table: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    *,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    idx_q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_tail: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    num_active_rows: int,
    eps: float,
    n_q_local: int = 2,
    n_kv_local: int = 1,
    rope_positions: torch.Tensor | None = None,
    dummy_slot: int = -1,
) -> None:
    rows = qkv_idx.shape[0]
    if rows == 0:
        return
    eff_rope_pos = rope_positions if rope_positions is not None else positions
    idx_k_offset = n_q_local * 512 + n_kv_local * 512 + 512
    _qwen4_qsa_qkv_and_idxq_prologue_kernel[(rows,)](
        qkv_idx,
        positions,
        eff_rope_pos,
        req_slot_ids,
        page_table,
        q_norm_w,
        k_norm_w,
        idx_q_norm_w,
        cos_cache,
        sin_cache,
        q_out,
        gate_out,
        idx_q_out,
        k_cache,
        v_cache,
        qkv_idx.stride(0),
        page_table.stride(0),
        k_cache.stride(0),
        eps,
        DUMMY_SLOT=dummy_slot,
        PAGE_SIZE=16,
        N_Q_LOCAL=n_q_local,
        N_KV_LOCAL=n_kv_local,
        num_warps=4,
    )
    _qwen4_qsa_idxk_decode_kernel[(rows,)](
        qkv_idx,
        positions,
        eff_rope_pos,
        req_slot_ids,
        page_table,
        idx_k_norm_w,
        cos_cache,
        sin_cache,
        idx_k_tail,
        idx_k_comp_cache,
        qkv_idx.stride(0),
        page_table.stride(0),
        idx_k_tail.stride(0),
        idx_k_comp_cache.stride(0),
        eps,
        num_active_rows,
        IDX_K_OFFSET=idx_k_offset,
        num_warps=4,
    )


def qwen4_qsa_prologue_varlen(
    qkv_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    page_table: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    *,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    idx_q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_tail: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    num_seqs: int,
    eps: float,
    cached_idx_k_tail: torch.Tensor | None = None,
    restore_slot_ids: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    n_q_local: int = 2,
    n_kv_local: int = 1,
    max_q_len: int = 0,
    rope_positions: torch.Tensor | None = None,
    use_row_cos_sin: bool = False,
    dummy_slot: int = -1,
) -> None:
    rows = qkv_idx.shape[0]
    if rows == 0 or num_seqs == 0:
        return
    eff_rope_pos = rope_positions if rope_positions is not None else positions
    has_rope_pos = (rope_positions is not None) and (not use_row_cos_sin)
    idx_k_offset = n_q_local * 512 + n_kv_local * 512 + 512
    _qwen4_qsa_qkv_and_idxq_prologue_kernel[(rows,)](
        qkv_idx,
        positions,
        eff_rope_pos,
        req_slot_ids,
        page_table,
        q_norm_w,
        k_norm_w,
        idx_q_norm_w,
        cos_cache,
        sin_cache,
        q_out,
        gate_out,
        idx_q_out,
        k_cache,
        v_cache,
        qkv_idx.stride(0),
        page_table.stride(0),
        k_cache.stride(0),
        eps,
        DUMMY_SLOT=dummy_slot,
        PAGE_SIZE=16,
        N_Q_LOCAL=n_q_local,
        N_KV_LOCAL=n_kv_local,
        num_warps=4,
    )
    has_ckpt = (
        cached_idx_k_tail is not None
        and restore_slot_ids is not None
        and save_slot_ids is not None
    )
    if not has_ckpt and rows >= 32:
        eff_max_q = max_q_len if max_q_len > 0 else rows
        _qwen4_qsa_idxk_blocks_parallel_kernel[(triton.cdiv(eff_max_q, 4) + 1, num_seqs)](
            qkv_idx,
            query_start_loc,
            positions,
            eff_rope_pos,
            req_slot_ids,
            page_table,
            idx_k_norm_w,
            cos_cache,
            sin_cache,
            idx_k_tail,
            idx_k_comp_cache,
            qkv_idx.stride(0),
            page_table.stride(0),
            idx_k_tail.stride(0),
            idx_k_comp_cache.stride(0),
            eps,
            IDX_K_OFFSET=idx_k_offset,
            USE_ROW_COS_SIN=use_row_cos_sin,
            HAS_ROPE_POS=has_rope_pos,
            num_warps=4,
        )
        _qwen4_qsa_idxk_update_tail_kernel[(num_seqs,)](
            qkv_idx,
            query_start_loc,
            positions,
            req_slot_ids,
            idx_k_tail,
            qkv_idx.stride(0),
            idx_k_tail.stride(0),
            IDX_K_OFFSET=idx_k_offset,
            num_warps=4,
        )
        return
    dummy_i32 = positions
    dummy_tail = idx_k_tail
    _qwen4_qsa_idxk_varlen_kernel[(num_seqs,)](
        qkv_idx,
        query_start_loc,
        positions,
        eff_rope_pos,
        req_slot_ids,
        page_table,
        idx_k_norm_w,
        cos_cache,
        sin_cache,
        idx_k_tail,
        cached_idx_k_tail if has_ckpt else dummy_tail,
        restore_slot_ids if has_ckpt else dummy_i32,
        save_slot_ids if has_ckpt else dummy_i32,
        idx_k_comp_cache,
        qkv_idx.stride(0),
        page_table.stride(0),
        idx_k_tail.stride(0),
        idx_k_comp_cache.stride(0),
        eps,
        cached_idx_k_tail.shape[0] if has_ckpt else 0,
        HAS_CKPT=has_ckpt,
        IDX_K_OFFSET=idx_k_offset,
        USE_ROW_COS_SIN=use_row_cos_sin,
        HAS_ROPE_POS=has_rope_pos,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 4. CUDA-Graph-Safe QSA Block-4 Scorer, Top-512 Mask & Sparse/Dense Paged GQA
# ---------------------------------------------------------------------------


@triton.jit
def _qsa_score_and_top512_mask_kernel(
    idx_q_ptr,
    idx_k_comp_cache_ptr,
    page_table_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    scores_scratch_ptr,
    page_mask_out_ptr,
    stride_iq_row,
    stride_comp_page,
    stride_pt_slot,
    stride_score_row,
    stride_mask_row,
    num_active_rows,
):
    # Each KV page (16 tokens) holds 4 compressed blocks -> 4 bits (nybble) in `page_mask_out`
    # (`uint8[rows, max_pages_per_seq]`). For `vis_len <= 2051`, early-exits immediately!
    row = tl.program_id(0).to(tl.int64)
    if row >= num_active_rows:
        return
    q_pos = tl.load(positions_ptr + row).to(tl.int32)
    vis_len = q_pos + 1
    if vis_len <= 2051:
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    num_blocks = vis_len // 4  # > 512
    num_pages = (num_blocks + 3) // 4

    d128 = tl.arange(0, 128)
    iq_base = idx_q_ptr + row * stride_iq_row
    q0 = tl.load(iq_base + 0 * 128 + d128).to(tl.float32)
    q1 = tl.load(iq_base + 1 * 128 + d128).to(tl.float32)
    q2 = tl.load(iq_base + 2 * 128 + d128).to(tl.float32)
    q3 = tl.load(iq_base + 3 * 128 + d128).to(tl.float32)

    score_base = scores_scratch_ptr + row * stride_score_row
    max_score = 0.0
    for b in range(0, num_blocks):
        p_idx = b // 4
        b_off = b % 4
        phys_p = tl.load(page_table_ptr + slot * stride_pt_slot + p_idx).to(tl.int64)
        kc = tl.load(
            idx_k_comp_cache_ptr + phys_p * stride_comp_page + b_off * 128 + d128
        ).to(tl.float32)
        s0 = tl.maximum(tl.sum(q0 * kc, axis=0), 0.0)
        s1 = tl.maximum(tl.sum(q1 * kc, axis=0), 0.0)
        s2 = tl.maximum(tl.sum(q2 * kc, axis=0), 0.0)
        s3 = tl.maximum(tl.sum(q3 * kc, axis=0), 0.0)
        sc = (s0 + s1 + s2 + s3) * 0.08838834764831845  # 128 ** -0.5
        tl.store(score_base + b, sc)
        max_score = tl.maximum(max_score, sc)

    # 30-step FP32 bisection for exact top-512 threshold
    lo = 0.0
    hi = max_score
    for _ in tl.static_range(0, 30):
        mid = 0.5 * (lo + hi)
        cnt = 0
        for b_base in range(0, num_blocks, 256):
            offs = b_base + tl.arange(0, 256)
            m = offs < num_blocks
            sv = tl.load(score_base + offs, mask=m, other=-1.0)
            cnt += tl.sum((sv > mid).to(tl.int32), axis=0)
        if cnt >= 512:
            lo = mid
        else:
            hi = mid

    # Count strictly greater than `hi` and fill remaining ties left-to-right
    strict_cnt = 0
    for b_base in range(0, num_blocks, 256):
        offs = b_base + tl.arange(0, 256)
        m = offs < num_blocks
        sv = tl.load(score_base + offs, mask=m, other=-1.0)
        strict_cnt += tl.sum((sv > hi).to(tl.int32), axis=0)

    rem_ties = 512 - strict_cnt
    mask_base = page_mask_out_ptr + row * stride_mask_row
    for p_idx in range(0, num_pages):
        nybble = 0
        for sub in tl.static_range(0, 4):
            b = p_idx * 4 + sub
            take = False
            if b < num_blocks:
                sc = tl.load(score_base + b)
                if sc > hi:
                    take = True
                elif (sc >= lo) & (rem_ties > 0):
                    take = True
                    rem_ties -= 1
            if take:
                nybble = nybble | (1 << sub)
        tl.store(mask_base + p_idx, nybble.to(tl.uint8))


@triton.jit
def _qwen4_paged_qsa_decode_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    seq_lens_ptr,
    req_slot_ids_ptr,
    page_mask_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    stride_q_row,
    stride_kv_page,
    stride_pt_slot,
    stride_mask_row,
    stride_acc_seq,
    stride_acc_split,
    sm_scale,
    num_active_seqs,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_Q_LOCAL: tl.constexpr = 2,
    N_KV_LOCAL: tl.constexpr = 1,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    q_head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    q_per_kv: tl.constexpr = N_Q_LOCAL // N_KV_LOCAL
    kv_head = q_head // q_per_kv

    p_meta_idx = seq_idx * NUM_SPLITS * N_Q_LOCAL + split_id * N_Q_LOCAL + q_head
    d = tl.arange(0, 256)
    p_acc_base = (
        partial_acc_ptr + seq_idx * stride_acc_seq + split_id * stride_acc_split + q_head * 256
    )

    if seq_idx >= num_active_seqs:
        tl.store(partial_m_ptr + p_meta_idx, -float("inf"))
        tl.store(partial_l_ptr + p_meta_idx, 0.0)
        tl.store(p_acc_base + d, tl.zeros([256], dtype=tl.float32))
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    start_page = split_id * pages_per_split
    end_page = tl.minimum(start_page + pages_per_split, num_pages)

    if start_page >= end_page:
        tl.store(partial_m_ptr + p_meta_idx, -float("inf"))
        tl.store(partial_l_ptr + p_meta_idx, 0.0)
        tl.store(p_acc_base + d, tl.zeros([256], dtype=tl.float32))
        return

    slot = tl.load(req_slot_ids_ptr + seq_idx).to(tl.int64)
    q = tl.load(q_ptr + seq_idx * stride_q_row + q_head * 256 + d).to(tl.float32) * sm_scale
    is_sparse = seq_len > 2051
    tail_start = (seq_len // 4) * 4

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)
    offs_t = tl.arange(0, PAGE_SIZE)
    sub_blk = offs_t // 4

    for page_idx in range(start_page, end_page):
        tok_pos = page_idx * PAGE_SIZE + offs_t
        has_tail = tok_pos >= tail_start
        nybble = 15
        if is_sparse:
            nybble = tl.load(
                page_mask_ptr + seq_idx * stride_mask_row + page_idx
            ).to(tl.int32)
        if (nybble != 0) | (page_idx == num_pages - 1):
            phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
            kv_base = phys_page * stride_kv_page + kv_head * 256
            blk_sel = ((nybble >> sub_blk) & 1) != 0
            valid_t = (tok_pos < seq_len) & (
                tl.where(is_sparse, blk_sel | has_tail, True)
            )
            if tl.sum(valid_t.to(tl.int32), axis=0) > 0:
                k_tile = tl.load(
                    k_cache_ptr + kv_base + offs_t[:, None] * (N_KV_LOCAL * 256) + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                ).to(tl.float32)
                scores = tl.sum(k_tile * q[None, :], axis=1)
                scores = tl.where(valid_t, scores, -float("inf"))

                block_max = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, block_max)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new)
                l_i = l_i * alpha + tl.sum(p, axis=0)

                v_tile = tl.load(
                    v_cache_ptr + kv_base + offs_t[:, None] * (N_KV_LOCAL * 256) + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                m_i = m_new

    tl.store(partial_m_ptr + p_meta_idx, m_i)
    tl.store(partial_l_ptr + p_meta_idx, l_i)
    tl.store(p_acc_base + d, acc)


@triton.jit
def _qsa_score_decode_splitk_kernel(
    idx_q_ptr,
    idx_k_comp_cache_ptr,
    page_table_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    scores_scratch_ptr,
    stride_iq_row,
    stride_comp_page,
    stride_pt_slot,
    stride_score_row,
    num_active_rows,
):
    # Parallel Block-4 indexer scoring for decode/verify: `(rows, splits)` CTAs,
    # 4 KV pages (= 16 compressed blocks) per whole-tile strided iteration with bit-exact FP32 math.
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return
    q_pos = tl.load(positions_ptr + row).to(tl.int32)
    vis_len = q_pos + 1
    if vis_len <= 2051:
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    num_blocks = vis_len // 4
    num_pages = (num_blocks + 3) // 4
    # Each CTA owns complete 4-page tiles; partial interior splits would overwrite
    # the next CTA's scores with masked page-0 entries.
    p_start = split_id * 4
    p_stride = tl.num_programs(1) * 4
    if p_start >= num_pages:
        return

    d128 = tl.arange(0, 128)
    iq_base = idx_q_ptr + row * stride_iq_row
    q0 = tl.load(iq_base + 0 * 128 + d128).to(tl.float32)
    q1 = tl.load(iq_base + 1 * 128 + d128).to(tl.float32)
    q2 = tl.load(iq_base + 2 * 128 + d128).to(tl.float32)
    q3 = tl.load(iq_base + 3 * 128 + d128).to(tl.float32)

    score_base = scores_scratch_ptr + row * stride_score_row
    offs_p4 = tl.arange(0, 4)
    offs_sub = tl.arange(0, 4)
    offs_b16 = tl.arange(0, 16)

    for p_base in range(p_start, num_pages, p_stride):
        p_idx = p_base + offs_p4
        p_valid = p_idx < num_pages
        phys_p = tl.load(
            page_table_ptr + slot * stride_pt_slot + p_idx, mask=p_valid, other=0
        ).to(tl.int64)
        blk_ptrs = tl.reshape(
            phys_p[:, None] * stride_comp_page + offs_sub[None, :] * 128, [16]
        )
        b_offs = p_base * 4 + offs_b16
        b_valid = b_offs < num_blocks
        kc = tl.load(
            idx_k_comp_cache_ptr + blk_ptrs[:, None] + d128[None, :],
            mask=b_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        s0 = tl.maximum(tl.sum(kc * q0[None, :], axis=1), 0.0)
        s1 = tl.maximum(tl.sum(kc * q1[None, :], axis=1), 0.0)
        s2 = tl.maximum(tl.sum(kc * q2[None, :], axis=1), 0.0)
        s3 = tl.maximum(tl.sum(kc * q3[None, :], axis=1), 0.0)
        sc = (s0 + s1 + s2 + s3) * 0.08838834764831845  # 128 ** -0.5
        tl.store(score_base + b_offs, sc, mask=b_valid)


@triton.jit
def _qsa_score_prefill_tiled_kernel(
    idx_q_ptr,
    idx_k_comp_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    scores_scratch_ptr,
    stride_iq_row,
    stride_comp_page,
    stride_pt_slot,
    stride_score_row,
    tile_start,
    tile_end,
):
    # Tensor-Core-tiled Block-4 indexer scoring for prefill/verify over `[tile_start, tile_end)`:
    # 16 query rows x 4 heads = [64, 128] x [128, 32] (8 KV pages = 32 blocks) per MMA,
    # writing local rows `global_row - tile_start` into bounded `scores_scratch_ptr`.
    q_blk = tl.program_id(0).to(tl.int64)
    seq_idx = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    t_start = tile_start.to(tl.int64)
    t_end = tile_end.to(tl.int64)
    eff_start = tl.maximum(q_start, t_start)
    eff_end = tl.minimum(q_end, t_end)
    q_len = eff_end - eff_start
    if q_len <= 0 or q_blk * 16 >= q_len:
        return

    offs_m = tl.arange(0, 16)
    row_in_seq = q_blk * 16 + offs_m
    valid_m = row_in_seq < q_len
    global_rows = eff_start + row_in_seq
    safe_rows = tl.where(valid_m, global_rows, eff_start)
    local_score_rows = safe_rows - t_start

    q_pos = tl.load(positions_ptr + safe_rows, mask=valid_m, other=-1).to(tl.int32)
    vis_lens = q_pos + 1
    max_vis_len = tl.max(vis_lens, axis=0)
    if max_vis_len <= 2051:
        return

    slot = tl.load(req_slot_ids_ptr + eff_start).to(tl.int64)
    row_num_blocks = vis_lens // 4
    row_sparse = valid_m & (vis_lens > 2051)
    max_num_blocks = max_vis_len // 4
    max_num_pages = (max_num_blocks + 3) // 4
    # Each CTA owns complete 8-page tiles; partial interior splits would overwrite
    # the next CTA's scores with masked page-0 entries.
    p_start = split_id * 8
    p_stride = tl.num_programs(2) * 8
    if p_start >= max_num_pages:
        return

    d128 = tl.arange(0, 128)
    r64 = tl.arange(0, 64)
    r_m = r64 // 4
    r_h = r64 % 4
    v64 = (q_blk * 16 + r_m) < q_len
    g64 = tl.where(v64, eff_start + q_blk * 16 + r_m, eff_start)
    q_tile = tl.load(
        idx_q_ptr + g64[:, None] * stride_iq_row + r_h[:, None] * 128 + d128[None, :],
        mask=v64[:, None],
        other=0.0,
    )

    offs_p8 = tl.arange(0, 8)
    offs_sub = tl.arange(0, 4)
    offs_b32 = tl.arange(0, 32)

    for p_base in range(p_start, max_num_pages, p_stride):
        p_idx = p_base + offs_p8
        p_valid = p_idx < max_num_pages
        phys_p = tl.load(
            page_table_ptr + slot * stride_pt_slot + p_idx, mask=p_valid, other=0
        ).to(tl.int64)
        blk_ptrs = tl.reshape(
            phys_p[:, None] * stride_comp_page + offs_sub[None, :] * 128, [32]
        )
        b_offs = p_base * 4 + offs_b32
        b_any = b_offs < max_num_blocks
        kc = tl.load(
            idx_k_comp_cache_ptr + blk_ptrs[:, None] + d128[None, :],
            mask=b_any[:, None],
            other=0.0,
        )
        dots = tl.dot(q_tile, tl.trans(kc))
        dots_pos = tl.maximum(dots, 0.0)
        sc = tl.sum(tl.reshape(dots_pos, [16, 4, 32]), axis=1) * 0.08838834764831845
        store_mask = row_sparse[:, None] & (b_offs[None, :] < row_num_blocks[:, None])
        tl.store(
            scores_scratch_ptr + local_score_rows[:, None] * stride_score_row + b_offs[None, :],
            sc,
            mask=store_mask,
        )


@triton.jit
def _qsa_select_top512_decode_kernel(
    scores_scratch_ptr,
    positions_ptr,
    top512_out_ptr,
    stride_score_row,
    stride_top_row,
    num_active_rows,
):
    # Integer-exact early-exit 8-bit uint32 bit-radix Top-512 selection. Shifting
    # non-negative IEEE-754 float32 scores left by 1 puts the full 8-bit exponent in
    # pass 0 and top 8 mantissa bits in pass 1, exiting as soon as strict_above + t_bin_count == 512.
    row = tl.program_id(0).to(tl.int64)
    if row >= num_active_rows:
        return
    q_pos = tl.load(positions_ptr + row).to(tl.int32)
    vis_len = q_pos + 1
    if vis_len <= 2051:
        return

    num_blocks = vis_len // 4
    score_base = scores_scratch_ptr + row * stride_score_row
    bins_idx = tl.arange(0, 256)
    offs_chunk = tl.arange(0, 4096)

    prefix = tl.zeros((), dtype=tl.uint32)
    strict_above = tl.zeros((), dtype=tl.int32)
    done = tl.zeros((), dtype=tl.int32)
    final_shift = tl.zeros((), dtype=tl.uint32)

    for pass_idx in tl.static_range(0, 4):
        shift = 24 - pass_idx * 8
        if done == 0:
            hist = tl.zeros([256], dtype=tl.int32)
            for b_base in range(0, num_blocks, 4096):
                offs = b_base + offs_chunk
                m = offs < num_blocks
                sv = tl.load(score_base + offs, mask=m, other=0.0)
                u = tl.where(
                    sv > 0.0,
                    sv.to(tl.uint32, bitcast=True) << 1,
                    tl.zeros((), dtype=tl.uint32),
                )
                if pass_idx == 0:
                    match = m
                else:
                    upper_shift = shift + 8
                    match = m & ((u >> upper_shift) == (prefix >> upper_shift))
                b_val = ((u >> shift) & 0xFF).to(tl.int32)
                hist += tl.histogram(b_val, 256, mask=match)
            total = tl.sum(hist, axis=0)
            suffix = total - tl.cumsum(hist, axis=0) + hist
            t_bin = tl.max(tl.where(strict_above + suffix >= 512, bins_idx, 0), axis=0)
            strict_above += tl.sum(tl.where(bins_idx > t_bin, hist, 0), axis=0)
            t_bin_count = tl.sum(tl.where(bins_idx == t_bin, hist, 0), axis=0)
            prefix = prefix | (t_bin.to(tl.uint32) << shift)
            final_shift = tl.full((), shift, dtype=tl.uint32)
            done = tl.where(strict_above + t_bin_count == 512, 1, 0)

    rem_ties = 512 - strict_above
    p_key = prefix >> final_shift
    out_base = top512_out_ptr + row * stride_top_row
    write_cursor = tl.zeros((), dtype=tl.int32)

    for b_base in range(0, num_blocks, 4096):
        offs = b_base + offs_chunk
        m = offs < num_blocks
        sv = tl.load(score_base + offs, mask=m, other=0.0)
        u = tl.where(
            sv > 0.0,
            sv.to(tl.uint32, bitcast=True) << 1,
            tl.zeros((), dtype=tl.uint32),
        )
        u_key = u >> final_shift
        is_gt = m & (u_key > p_key)
        is_eq = m & (u_key == p_key)
        eq_rank = tl.cumsum(is_eq.to(tl.int32), axis=0)
        take_eq = is_eq & (eq_rank <= rem_ties)
        take = is_gt | take_eq
        take_pos = write_cursor + tl.cumsum(take.to(tl.int32), axis=0) - 1
        tl.store(out_base + take_pos, offs.to(tl.int32), mask=take)
        write_cursor += tl.sum(take.to(tl.int32), axis=0)
        rem_ties = tl.maximum(rem_ties - tl.sum(take_eq.to(tl.int32), axis=0), 0)


@triton.jit
def _qsa_select_top512_mask_kernel(
    scores_scratch_ptr,
    positions_ptr,
    page_mask_out_ptr,
    page_group_mask_out_ptr,
    stride_score_row,
    stride_mask_row,
    stride_grp_row,
    num_active_rows,
    HAS_GROUP_MASK: tl.constexpr = False,
):
    # Integer-exact early-exit 8-bit uint32 bit-radix Top-512 selection -> vectorized
    # 4-bit nybble page mask (`uint8[rows, max_pages_per_seq]`) + optional 16-page
    # superblock bitmap (`uint16[rows, cdiv(max_pages_per_seq, 16)]`).
    row = tl.program_id(0).to(tl.int64)
    if row >= num_active_rows:
        return
    q_pos = tl.load(positions_ptr + row).to(tl.int32)
    vis_len = q_pos + 1
    if vis_len <= 2051:
        return

    num_blocks = vis_len // 4
    num_pages = (num_blocks + 3) // 4
    num_groups = (num_pages + 15) // 16
    score_base = scores_scratch_ptr + row * stride_score_row
    bins_idx = tl.arange(0, 256)
    offs_chunk = tl.arange(0, 1024)

    prefix = tl.zeros((), dtype=tl.uint32)
    strict_above = tl.zeros((), dtype=tl.int32)
    done = tl.zeros((), dtype=tl.int32)
    final_shift = tl.zeros((), dtype=tl.uint32)

    for pass_idx in tl.static_range(0, 4):
        shift = 24 - pass_idx * 8
        if done == 0:
            hist = tl.zeros([256], dtype=tl.int32)
            for b_base in range(0, num_blocks, 1024):
                offs = b_base + offs_chunk
                m = offs < num_blocks
                sv = tl.load(score_base + offs, mask=m, other=0.0)
                u = tl.where(
                    sv > 0.0,
                    sv.to(tl.uint32, bitcast=True) << 1,
                    tl.zeros((), dtype=tl.uint32),
                )
                if pass_idx == 0:
                    match = m
                else:
                    upper_shift = shift + 8
                    match = m & ((u >> upper_shift) == (prefix >> upper_shift))
                b_val = ((u >> shift) & 0xFF).to(tl.int32)
                hist += tl.histogram(b_val, 256, mask=match)
            total = tl.sum(hist, axis=0)
            suffix = total - tl.cumsum(hist, axis=0) + hist
            t_bin = tl.max(tl.where(strict_above + suffix >= 512, bins_idx, 0), axis=0)
            strict_above += tl.sum(tl.where(bins_idx > t_bin, hist, 0), axis=0)
            t_bin_count = tl.sum(tl.where(bins_idx == t_bin, hist, 0), axis=0)
            prefix = prefix | (t_bin.to(tl.uint32) << shift)
            final_shift = tl.full((), shift, dtype=tl.uint32)
            done = tl.where(strict_above + t_bin_count == 512, 1, 0)

    rem_ties = 512 - strict_above
    p_key = prefix >> final_shift
    mask_base = page_mask_out_ptr + row * stride_mask_row
    grp_base = page_group_mask_out_ptr + row * stride_grp_row
    bit_weights = tl.arange(0, 4)
    bit_shifts = (1 << bit_weights).to(tl.int32)
    grp_bit_shifts = (1 << tl.arange(0, 16)).to(tl.int32)
    offs_p256 = tl.arange(0, 256)
    offs_g16 = tl.arange(0, 16)

    for p_base in range(0, num_pages, 256):
        b_base = p_base * 4
        offs = b_base + offs_chunk
        m = offs < num_blocks
        sv = tl.load(score_base + offs, mask=m, other=0.0)
        u = tl.where(
            sv > 0.0,
            sv.to(tl.uint32, bitcast=True) << 1,
            tl.zeros((), dtype=tl.uint32),
        )
        u_key = u >> final_shift
        is_gt = m & (u_key > p_key)
        is_eq = m & (u_key == p_key)
        eq_rank = tl.cumsum(is_eq.to(tl.int32), axis=0)
        take_eq = is_eq & (eq_rank <= rem_ties)
        take = (is_gt | take_eq).to(tl.int32)
        nybbles = tl.sum(tl.reshape(take, [256, 4]) * bit_shifts[None, :], axis=1).to(tl.uint8)
        p_offs = p_base + offs_p256
        tl.store(mask_base + p_offs, nybbles, mask=p_offs < num_pages)
        if HAS_GROUP_MASK:
            p_nz = ((nybbles != 0) & (p_offs < num_pages)).to(tl.int32)
            grp_bits = tl.sum(
                tl.reshape(p_nz, [16, 16]) * grp_bit_shifts[None, :], axis=1
            ).to(tl.uint16)
            g_offs = (p_base // 16) + offs_g16
            tl.store(grp_base + g_offs, grp_bits, mask=g_offs < num_groups)
        rem_ties = tl.maximum(rem_ties - tl.sum(take_eq.to(tl.int32), axis=0), 0)


@triton.jit
def _qwen4_paged_qsa_decode_compact_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    seq_lens_ptr,
    req_slot_ids_ptr,
    top512_blocks_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    stride_q_row,
    stride_kv_page,
    stride_pt_slot,
    stride_top_row,
    stride_acc_seq,
    stride_acc_split,
    sm_scale,
    num_active_seqs,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_Q_LOCAL: tl.constexpr = 2,
    N_KV_LOCAL: tl.constexpr = 1,
    POS_IS_SEQLEN: tl.constexpr = False,
    Q_PAD: tl.constexpr = 2,
):
    # Constant-time O(512) QSA decode/verify attention with GQA head-sharing:
    # grid = (batch_rows, n_kv_local, NUM_SPLITS). Each CTA loads K/V once and updates
    # all Q_PER_KV query heads together (2x-8x K/V HBM bandwidth reduction).
    seq_idx = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    Q_PER_KV: tl.constexpr = N_Q_LOCAL // N_KV_LOCAL

    q_rel = tl.arange(0, Q_PAD)
    valid_q = q_rel < Q_PER_KV
    q_head_offs = kv_head * Q_PER_KV + tl.where(valid_q, q_rel, 0)
    d = tl.arange(0, 256)
    p_meta_base = seq_idx * NUM_SPLITS * N_Q_LOCAL + split_id * N_Q_LOCAL + q_head_offs
    p_acc_base = (
        partial_acc_ptr
        + seq_idx * stride_acc_seq
        + split_id * stride_acc_split
        + q_head_offs[:, None] * 256
        + d[None, :]
    )

    if seq_idx >= num_active_seqs:
        tl.store(
            partial_m_ptr + p_meta_base,
            tl.full([Q_PAD], -float("inf"), dtype=tl.float32),
            mask=valid_q,
        )
        tl.store(
            partial_l_ptr + p_meta_base,
            tl.zeros([Q_PAD], dtype=tl.float32),
            mask=valid_q,
        )
        tl.store(p_acc_base, tl.zeros([Q_PAD, 256], dtype=tl.float32), mask=valid_q[:, None])
        return

    raw_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    seq_len = raw_len + 1 if POS_IS_SEQLEN else raw_len
    slot = tl.load(req_slot_ids_ptr + seq_idx).to(tl.int64)
    q = (
        tl.load(
            q_ptr + seq_idx * stride_q_row + q_head_offs[:, None] * 256 + d[None, :],
            mask=valid_q[:, None],
            other=0.0,
        ).to(tl.float32)
        * sm_scale
    )

    m_i = tl.full([Q_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([Q_PAD], dtype=tl.float32)
    acc = tl.zeros([Q_PAD, 256], dtype=tl.float32)

    if seq_len <= 2051:
        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        start_page = split_id * pages_per_split
        end_page = tl.minimum(start_page + pages_per_split, num_pages)
        offs_t = tl.arange(0, PAGE_SIZE)
        for page_idx in range(start_page, end_page):
            tok_pos = page_idx * PAGE_SIZE + offs_t
            valid_t = tok_pos < seq_len
            phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
            kv_base = phys_page * stride_kv_page + kv_head * 256
            k_tile = tl.load(
                k_cache_ptr + kv_base + offs_t[:, None] * (N_KV_LOCAL * 256) + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            ).to(tl.float32)
            v_tile = tl.load(
                v_cache_ptr + kv_base + offs_t[:, None] * (N_KV_LOCAL * 256) + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            ).to(tl.float32)
            # scores: [Q_PER_KV, PAGE_SIZE]
            scores = tl.sum(q[:, None, :] * k_tile[None, :, :], axis=2)
            scores = tl.where(valid_t[None, :], scores, -float("inf"))
            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v_tile[None, :, :], axis=1)
            m_i = m_new
    else:
        # Sparse path: exactly 512 selected 4-token blocks split evenly across NUM_SPLITS
        # (32 blocks/split = 8 iterations of 4 blocks = 16 tokens), plus up to 3 tail tokens.
        BLKS_PER_SPLIT: tl.constexpr = 512 // NUM_SPLITS
        blk_start = split_id * BLKS_PER_SPLIT
        top_base = top512_blocks_ptr + seq_idx * stride_top_row + blk_start
        offs_4 = tl.arange(0, 4)
        for it in range(0, BLKS_PER_SPLIT, 4):
            blk_ids = tl.load(top_base + it + offs_4).to(tl.int64)
            p_idx = blk_ids // 4
            sub_tok0 = (blk_ids % 4) * 4
            phys_p = tl.load(page_table_ptr + slot * stride_pt_slot + p_idx).to(tl.int64)
            tok_ptrs = tl.reshape(
                phys_p[:, None] * stride_kv_page
                + (sub_tok0[:, None] + offs_4[None, :]) * (N_KV_LOCAL * 256)
                + kv_head * 256,
                [16],
            )
            k_tile = tl.load(k_cache_ptr + tok_ptrs[:, None] + d[None, :]).to(tl.float32)
            v_tile = tl.load(v_cache_ptr + tok_ptrs[:, None] + d[None, :]).to(tl.float32)
            scores = tl.sum(q[:, None, :] * k_tile[None, :, :], axis=2)
            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v_tile[None, :, :], axis=1)
            m_i = m_new

        if split_id == NUM_SPLITS - 1:
            tail_start = (seq_len // 4) * 4
            if tail_start < seq_len:
                last_page = (seq_len - 1) // PAGE_SIZE
                offs_t = tl.arange(0, PAGE_SIZE)
                tok_pos = last_page * PAGE_SIZE + offs_t
                valid_t = (tok_pos >= tail_start) & (tok_pos < seq_len)
                phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + last_page).to(tl.int64)
                kv_base = phys_page * stride_kv_page + kv_head * 256
                k_tile = tl.load(
                    k_cache_ptr + kv_base + offs_t[:, None] * (N_KV_LOCAL * 256) + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                ).to(tl.float32)
                v_tile = tl.load(
                    v_cache_ptr + kv_base + offs_t[:, None] * (N_KV_LOCAL * 256) + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                ).to(tl.float32)
                scores = tl.sum(q[:, None, :] * k_tile[None, :, :], axis=2)
                scores = tl.where(valid_t[None, :], scores, -float("inf"))
                block_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, block_max)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v_tile[None, :, :], axis=1)
                m_i = m_new

    tl.store(partial_m_ptr + p_meta_base, m_i, mask=valid_q)
    tl.store(partial_l_ptr + p_meta_base, l_i, mask=valid_q)
    tl.store(p_acc_base, acc, mask=valid_q[:, None])


@triton.jit
def _qwen4_paged_qsa_prefill_varlen_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    page_mask_ptr,
    page_group_mask_ptr,
    out_ptr,
    stride_q_row,
    stride_gate_row,
    stride_kv_page,
    stride_pt_slot,
    stride_mask_row,
    stride_grp_row,
    stride_out_row,
    sm_scale,
    BLOCK_N: tl.constexpr,
    N_Q_LOCAL: tl.constexpr = 2,
    N_KV_LOCAL: tl.constexpr = 1,
    HAS_GROUP_MASK: tl.constexpr = False,
):
    q_blk = tl.program_id(0).to(tl.int64)
    seq_idx = tl.program_id(1).to(tl.int64)
    q_head = tl.program_id(2).to(tl.int64)
    q_per_kv: tl.constexpr = N_Q_LOCAL // N_KV_LOCAL
    kv_head = q_head // q_per_kv

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    q_len = q_end - q_start
    if q_blk * 16 >= q_len:
        return

    offs_m = tl.arange(0, 16)
    row_in_seq = q_blk * 16 + offs_m
    valid_m = row_in_seq < q_len
    global_rows = q_start + row_in_seq
    safe_rows = tl.where(valid_m, global_rows, q_start)

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    q_pos = tl.load(positions_ptr + safe_rows, mask=valid_m, other=-1).to(tl.int32)
    vis_lens = q_pos + 1
    max_vis_len = tl.max(vis_lens, axis=0)
    any_sparse = max_vis_len > 2051

    d_lo = tl.arange(0, 128)
    d_hi = 128 + tl.arange(0, 128)
    q_lo = tl.load(
        q_ptr + global_rows[:, None] * stride_q_row + q_head * 256 + d_lo[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    q_hi = tl.load(
        q_ptr + global_rows[:, None] * stride_q_row + q_head * 256 + d_hi[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc_lo = tl.zeros([16, 128], dtype=tl.float32)
    acc_hi = tl.zeros([16, 128], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    sub_blk = offs_n // 4
    tail_starts = (vis_lens // 4) * 4
    min_tail_start = tl.min(tl.where(valid_m, tail_starts, max_vis_len), axis=0)
    is_row_sparse = valid_m & (vis_lens > 2051)
    is_row_dense = valid_m & (~is_row_sparse)
    row_num_pages = ((vis_lens // 4) + 3) // 4
    row_num_groups = (row_num_pages + 15) // 16
    num_pages_total = (max_vis_len + BLOCK_N - 1) // BLOCK_N

    if HAS_GROUP_MASK:
        if any_sparse:
            num_groups = (num_pages_total + 15) // 16
            for grp_idx in range(0, num_groups):
                grp_kv_end = (grp_idx + 1) * 16 * BLOCK_N
                load_grp = is_row_sparse & (grp_idx < row_num_groups)
                raw_grp = tl.load(
                    page_group_mask_ptr + safe_rows * stride_grp_row + grp_idx,
                    mask=load_grp,
                    other=0,
                ).to(tl.int32)
                grp_bits = tl.where(is_row_dense, 0xFFFF, raw_grp)
                grp_tail_beyond = grp_kv_end <= min_tail_start
                if (tl.max(grp_bits, axis=0) != 0) | (not grp_tail_beyond):
                    p_end = tl.minimum((grp_idx + 1) * 16, num_pages_total)
                    for page_idx in range(grp_idx * 16, p_end):
                        sub_p = page_idx - grp_idx * 16
                        kv_start = page_idx * BLOCK_N
                        page_has_bit = tl.max((grp_bits >> sub_p) & 1, axis=0) != 0
                        page_tail_beyond = kv_start + BLOCK_N <= min_tail_start
                        if page_has_bit | (not page_tail_beyond):
                            kv_pos = kv_start + offs_n
                            load_nyb = is_row_sparse & (page_idx < row_num_pages)
                            raw_nyb = tl.load(
                                page_mask_ptr + safe_rows * stride_mask_row + page_idx,
                                mask=load_nyb,
                                other=0,
                            ).to(tl.int32)
                            nybbles = tl.where(is_row_dense, 15, raw_nyb)
                            phys_page = tl.load(
                                page_table_ptr + slot * stride_pt_slot + page_idx
                            ).to(tl.int64)
                            valid_n = kv_pos < max_vis_len
                            kv_offs = (
                                phys_page * stride_kv_page
                                + offs_n * (N_KV_LOCAL * 256)
                                + kv_head * 256
                            )
                            k_lo = tl.load(
                                k_cache_ptr + kv_offs[:, None] + d_lo[None, :],
                                mask=valid_n[:, None],
                                other=0.0,
                            )
                            k_hi = tl.load(
                                k_cache_ptr + kv_offs[:, None] + d_hi[None, :],
                                mask=valid_n[:, None],
                                other=0.0,
                            )
                            scores = (
                                tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))
                            ) * sm_scale
                            causal = valid_m[:, None] & (kv_pos[None, :] <= q_pos[:, None])
                            blk_sel = ((nybbles[:, None] >> sub_blk[None, :]) & 1) != 0
                            in_tail = kv_pos[None, :] >= tail_starts[:, None]
                            causal = causal & (blk_sel | in_tail)
                            scores = tl.where(causal, scores, -float("inf"))

                            row_max = tl.max(scores, axis=1)
                            has_any = row_max > -float("inf")
                            m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
                            alpha = tl.where(has_any, tl.exp(m_i - m_new), 1.0)
                            p = tl.where(
                                causal & has_any[:, None], tl.exp(scores - m_new[:, None]), 0.0
                            )
                            l_i = l_i * alpha + tl.sum(p, axis=1)

                            p_bf16 = p.to(tl.bfloat16)
                            v_lo = tl.load(
                                v_cache_ptr + kv_offs[:, None] + d_lo[None, :],
                                mask=valid_n[:, None],
                                other=0.0,
                            )
                            v_hi = tl.load(
                                v_cache_ptr + kv_offs[:, None] + d_hi[None, :],
                                mask=valid_n[:, None],
                                other=0.0,
                            )
                            acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
                            acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
                            m_i = m_new
        else:
            for kv_start in range(0, max_vis_len, BLOCK_N):
                kv_pos = kv_start + offs_n
                page_idx = kv_start // BLOCK_N
                phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
                valid_n = kv_pos < max_vis_len
                kv_offs = phys_page * stride_kv_page + offs_n * (N_KV_LOCAL * 256) + kv_head * 256

                k_lo = tl.load(
                    k_cache_ptr + kv_offs[:, None] + d_lo[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                k_hi = tl.load(
                    k_cache_ptr + kv_offs[:, None] + d_hi[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                scores = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale

                causal = valid_m[:, None] & (kv_pos[None, :] <= q_pos[:, None])
                scores = tl.where(causal, scores, -float("inf"))

                row_max = tl.max(scores, axis=1)
                has_any = row_max > -float("inf")
                m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
                alpha = tl.where(has_any, tl.exp(m_i - m_new), 1.0)
                p = tl.where(causal & has_any[:, None], tl.exp(scores - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)

                p_bf16 = p.to(tl.bfloat16)
                v_lo = tl.load(
                    v_cache_ptr + kv_offs[:, None] + d_lo[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                v_hi = tl.load(
                    v_cache_ptr + kv_offs[:, None] + d_hi[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
                m_i = m_new
    else:
        for kv_start in range(0, max_vis_len, BLOCK_N):
            kv_pos = kv_start + offs_n
            page_idx = kv_start // BLOCK_N

            skip_page = False
            nybbles = tl.full([16], 15, dtype=tl.int32)
            if any_sparse:
                load_nyb = is_row_sparse & (page_idx < row_num_pages)
                raw_nyb = tl.load(
                    page_mask_ptr + safe_rows * stride_mask_row + page_idx,
                    mask=load_nyb,
                    other=0,
                ).to(tl.int32)
                nybbles = tl.where(is_row_dense, 15, raw_nyb)
                all_tail_beyond = kv_start + BLOCK_N <= min_tail_start
                if (tl.max(nybbles, axis=0) == 0) & all_tail_beyond:
                    skip_page = True

            if not skip_page:
                phys_page = tl.load(page_table_ptr + slot * stride_pt_slot + page_idx).to(tl.int64)
                valid_n = kv_pos < max_vis_len
                kv_offs = phys_page * stride_kv_page + offs_n * (N_KV_LOCAL * 256) + kv_head * 256

                k_lo = tl.load(
                    k_cache_ptr + kv_offs[:, None] + d_lo[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                k_hi = tl.load(
                    k_cache_ptr + kv_offs[:, None] + d_hi[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                scores = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale

                causal = valid_m[:, None] & (kv_pos[None, :] <= q_pos[:, None])
                if any_sparse:
                    blk_sel = ((nybbles[:, None] >> sub_blk[None, :]) & 1) != 0
                    in_tail = kv_pos[None, :] >= tail_starts[:, None]
                    causal = causal & (blk_sel | in_tail)
                scores = tl.where(causal, scores, -float("inf"))

                row_max = tl.max(scores, axis=1)
                has_any = row_max > -float("inf")
                m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
                alpha = tl.where(has_any, tl.exp(m_i - m_new), 1.0)
                p = tl.where(causal & has_any[:, None], tl.exp(scores - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)

                p_bf16 = p.to(tl.bfloat16)
                v_lo = tl.load(
                    v_cache_ptr + kv_offs[:, None] + d_lo[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                v_hi = tl.load(
                    v_cache_ptr + kv_offs[:, None] + d_hi[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
                m_i = m_new

    inv_l = 1.0 / tl.where(l_i > 0.0, l_i, 1.0)
    out_lo = (acc_lo * inv_l[:, None]).to(tl.bfloat16).to(tl.float32)
    out_hi = (acc_hi * inv_l[:, None]).to(tl.bfloat16).to(tl.float32)

    g_lo = tl.load(
        gate_ptr + global_rows[:, None] * stride_gate_row + q_head * 256 + d_lo[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    g_hi = tl.load(
        gate_ptr + global_rows[:, None] * stride_gate_row + q_head * 256 + d_hi[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)

    tl.store(
        out_ptr + global_rows[:, None] * stride_out_row + q_head * 256 + d_lo[None, :],
        (out_lo * tl.sigmoid(g_lo)).to(tl.bfloat16),
        mask=valid_m[:, None],
    )
    tl.store(
        out_ptr + global_rows[:, None] * stride_out_row + q_head * 256 + d_hi[None, :],
        (out_hi * tl.sigmoid(g_hi)).to(tl.bfloat16),
        mask=valid_m[:, None],
    )


def paged_qsa_decode_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    qsa_scores_buf: torch.Tensor,
    qsa_page_mask_buf: torch.Tensor,
    partial_acc: torch.Tensor,
    partial_m: torch.Tensor,
    partial_l: torch.Tensor,
    out: torch.Tensor,
    num_active_seqs: int,
    sm_scale: float,
    n_q_local: int = 2,
    n_kv_local: int = 1,
    qsa_top512_buf: torch.Tensor | None = None,
    pos_is_seqlen: bool = False,
    query_start_loc: torch.Tensor | None = None,
    num_seqs: int = 0,
    max_q_len: int = 0,
    qsa_vis_lens_buf: torch.Tensor | None = None,
    fi_topk_ws: dict[str, Any] | None = None,
) -> torch.Tensor:
    """CUDA-Graph-safe QSA decode/verify attention (exact dense <=2051, Block-4 Top-512 >2051)."""
    from xengine_worker.kernels_sm120.qwen35_ops import (
        _paged_gqa_decode_reduce_gated_kernel,
    )

    split_k = 16
    batch_rows = q.shape[0]
    if batch_rows == 0:
        return out
    top512_buf = (
        qsa_top512_buf
        if qsa_top512_buf is not None
        else torch.empty((batch_rows, 512), dtype=torch.int32, device=q.device)
    )
    if pos_is_seqlen and query_start_loc is not None and num_seqs > 0 and max_q_len > 1:
        tiled_splits = verify_score_splits(num_seqs, int(qsa_scores_buf.shape[1]))
        _qsa_score_prefill_tiled_kernel[(triton.cdiv(max_q_len, 16), num_seqs, tiled_splits)](
            idx_q,
            idx_k_comp_cache,
            page_table,
            query_start_loc,
            positions,
            req_slot_ids,
            qsa_scores_buf,
            idx_q.stride(0),
            idx_k_comp_cache.stride(0),
            page_table.stride(0),
            qsa_scores_buf.stride(0),
            0,
            batch_rows,
            num_warps=4,
        )
    else:
        score_splits = decode_score_splits(batch_rows, int(qsa_scores_buf.shape[1]))
        _qsa_score_decode_splitk_kernel[(batch_rows, score_splits)](
            idx_q,
            idx_k_comp_cache,
            page_table,
            positions,
            req_slot_ids,
            qsa_scores_buf,
            idx_q.stride(0),
            idx_k_comp_cache.stride(0),
            page_table.stride(0),
            qsa_scores_buf.stride(0),
            num_active_seqs,
            num_warps=4,
        )
    fi_topk = _flashinfer_top_k_varlen_fn()
    if fi_topk is not None and qsa_scores_buf.shape[1] >= 512 and batch_rows == num_active_seqs:
        if pos_is_seqlen:
            vis_lens = (
                qsa_vis_lens_buf[:batch_rows]
                if qsa_vis_lens_buf is not None
                else torch.empty((batch_rows,), dtype=torch.int32, device=q.device)
            )
            torch.add(positions[:batch_rows], 1, out=vis_lens)
        else:
            vis_lens = seq_lens[:batch_rows]
        fi_topk(
            qsa_scores_buf[:batch_rows],
            vis_lens,
            512,
            compress_ratio=4,
            out_indices=top512_buf[:batch_rows],
            backend="radix",
            workspace=fi_topk_ws,
        )
    else:
        _qsa_select_top512_decode_kernel[(batch_rows,)](
            qsa_scores_buf,
            positions,
            top512_buf,
            qsa_scores_buf.stride(0),
            top512_buf.stride(0),
            num_active_seqs,
            num_warps=8,
        )
    _qwen4_paged_qsa_decode_compact_splitk_kernel[(batch_rows, n_kv_local, split_k)](
        q,
        k_cache,
        v_cache,
        page_table,
        positions if pos_is_seqlen else seq_lens,
        req_slot_ids,
        top512_buf,
        partial_acc,
        partial_m,
        partial_l,
        q.stride(0),
        k_cache.stride(0),
        page_table.stride(0),
        top512_buf.stride(0),
        partial_acc.stride(0),
        partial_acc.stride(1),
        sm_scale,
        num_active_seqs,
        NUM_SPLITS=split_k,
        PAGE_SIZE=16,
        N_Q_LOCAL=n_q_local,
        N_KV_LOCAL=n_kv_local,
        POS_IS_SEQLEN=pos_is_seqlen,
        Q_PAD=triton.next_power_of_2(n_q_local // n_kv_local),
        num_warps=4,
    )
    _paged_gqa_decode_reduce_gated_kernel[(batch_rows, n_q_local)](
        partial_acc,
        partial_m,
        partial_l,
        gate,
        out,
        partial_acc.stride(0),
        partial_acc.stride(1),
        num_active_seqs,
        SPLIT_K=split_k,
        N_Q_LOCAL=n_q_local,
        num_warps=4,
    )
    return out


@triton.jit
def _qwen4_paged_qsa_prefill_compact_gqa_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    top512_blocks_ptr,
    out_ptr,
    stride_q_row,
    stride_gate_row,
    stride_kv_page,
    stride_pt_slot,
    stride_top_row,
    stride_out_row,
    sm_scale,
    num_active_rows,
    N_Q_LOCAL: tl.constexpr = 8,
    N_KV_LOCAL: tl.constexpr = 1,
):
    # Constant-time O(512) GQA-shared QSA prefill kernel:
    # grid = (rows, n_kv_local). Each CTA holds all Q_PER_KV query heads for one token
    # padded to 16 rows so tl.dot hits SM120 Tensor Cores while loading K/V ONLY ONCE
    # per KV head and ONLY for this token's exact 512 selected blocks (2048 tokens) + tail.
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    Q_PER_KV: tl.constexpr = N_Q_LOCAL // N_KV_LOCAL
    qh_rel = tl.arange(0, 16)
    valid_q = qh_rel < Q_PER_KV
    q_heads = kv_head * Q_PER_KV + tl.where(valid_q, qh_rel, 0)

    d_lo = tl.arange(0, 128)
    d_hi = 128 + tl.arange(0, 128)
    q_base = q_ptr + row * stride_q_row + q_heads[:, None] * 256
    q_lo = tl.load(q_base + d_lo[None, :], mask=valid_q[:, None], other=0.0)
    q_hi = tl.load(q_base + d_hi[None, :], mask=valid_q[:, None], other=0.0)

    pos = tl.load(positions_ptr + row).to(tl.int32)
    vis_len = pos + 1
    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc_lo = tl.zeros([16, 128], dtype=tl.float32)
    acc_hi = tl.zeros([16, 128], dtype=tl.float32)

    if vis_len <= 2051:
        offs64 = tl.arange(0, 64)
        for kv_start in range(0, vis_len, 64):
            kv_pos = kv_start + offs64
            valid_n = kv_pos < vis_len
            safe_pos = tl.where(valid_n, kv_pos, 0)
            page_idx = safe_pos // 16
            in_page = safe_pos % 16
            phys_page = tl.load(
                page_table_ptr + slot * stride_pt_slot + page_idx,
                mask=valid_n,
                other=0,
            ).to(tl.int64)
            kv_offs = phys_page * stride_kv_page + in_page * (N_KV_LOCAL * 256) + kv_head * 256
            k_lo = tl.load(k_cache_ptr + kv_offs[:, None] + d_lo[None, :], mask=valid_n[:, None], other=0.0)
            k_hi = tl.load(k_cache_ptr + kv_offs[:, None] + d_hi[None, :], mask=valid_n[:, None], other=0.0)
            scores = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale
            scores = tl.where(valid_n[None, :], scores, -float("inf"))
            row_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, row_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid_n[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf16 = p.to(tl.bfloat16)
            v_lo = tl.load(v_cache_ptr + kv_offs[:, None] + d_lo[None, :], mask=valid_n[:, None], other=0.0)
            v_hi = tl.load(v_cache_ptr + kv_offs[:, None] + d_hi[None, :], mask=valid_n[:, None], other=0.0)
            acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
            m_i = m_new
    else:
        top_base = top512_blocks_ptr + row * stride_top_row
        offs16 = tl.arange(0, 16)
        offs4 = tl.arange(0, 4)
        for b_base in range(0, 512, 16):
            blk_ids = tl.load(top_base + b_base + offs16).to(tl.int32)
            phys_blk = tl.load(
                page_table_ptr + slot * stride_pt_slot + (blk_ids // 4)
            ).to(tl.int64)
            blk_base = (
                phys_blk * stride_kv_page
                + ((blk_ids & 3) * 4) * (N_KV_LOCAL * 256)
                + kv_head * 256
            )
            kv_offs = tl.reshape(
                blk_base[:, None] + offs4[None, :] * (N_KV_LOCAL * 256), [64]
            )
            k_lo = tl.load(k_cache_ptr + kv_offs[:, None] + d_lo[None, :])
            k_hi = tl.load(k_cache_ptr + kv_offs[:, None] + d_hi[None, :])
            scores = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale
            row_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, row_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf16 = p.to(tl.bfloat16)
            v_lo = tl.load(v_cache_ptr + kv_offs[:, None] + d_lo[None, :])
            v_hi = tl.load(v_cache_ptr + kv_offs[:, None] + d_hi[None, :])
            acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
            m_i = m_new

        tail_start = (vis_len // 4) * 4
        tail_len = vis_len - tail_start
        if tail_len > 0:
            valid_t = offs16 < tail_len
            kv_pos_t = tail_start + tl.where(valid_t, offs16, 0)
            page_idx_t = kv_pos_t // 16
            in_page_t = kv_pos_t % 16
            phys_page_t = tl.load(
                page_table_ptr + slot * stride_pt_slot + page_idx_t,
                mask=valid_t,
                other=0,
            ).to(tl.int64)
            kv_offs_t = phys_page_t * stride_kv_page + in_page_t * (N_KV_LOCAL * 256) + kv_head * 256
            k_lo_t = tl.load(k_cache_ptr + kv_offs_t[:, None] + d_lo[None, :], mask=valid_t[:, None], other=0.0)
            k_hi_t = tl.load(k_cache_ptr + kv_offs_t[:, None] + d_hi[None, :], mask=valid_t[:, None], other=0.0)
            scores_t = (tl.dot(q_lo, tl.trans(k_lo_t)) + tl.dot(q_hi, tl.trans(k_hi_t))) * sm_scale
            scores_t = tl.where(valid_t[None, :], scores_t, -float("inf"))
            row_max_t = tl.max(scores_t, axis=1)
            m_new_t = tl.maximum(m_i, row_max_t)
            alpha_t = tl.exp(m_i - m_new_t)
            p_t = tl.where(valid_t[None, :], tl.exp(scores_t - m_new_t[:, None]), 0.0)
            l_i = l_i * alpha_t + tl.sum(p_t, axis=1)
            p_t_bf16 = p_t.to(tl.bfloat16)
            v_lo_t = tl.load(v_cache_ptr + kv_offs_t[:, None] + d_lo[None, :], mask=valid_t[:, None], other=0.0)
            v_hi_t = tl.load(v_cache_ptr + kv_offs_t[:, None] + d_hi[None, :], mask=valid_t[:, None], other=0.0)
            acc_lo = acc_lo * alpha_t[:, None] + tl.dot(p_t_bf16, v_lo_t)
            acc_hi = acc_hi * alpha_t[:, None] + tl.dot(p_t_bf16, v_hi_t)
            m_i = m_new_t

    inv_l = 1.0 / tl.where(l_i > 0.0, l_i, 1.0)
    out_lo = (acc_lo * inv_l[:, None]).to(tl.bfloat16).to(tl.float32)
    out_hi = (acc_hi * inv_l[:, None]).to(tl.bfloat16).to(tl.float32)

    g_base = gate_ptr + row * stride_gate_row + q_heads[:, None] * 256
    g_lo = tl.load(g_base + d_lo[None, :], mask=valid_q[:, None], other=0.0).to(tl.float32)
    g_hi = tl.load(g_base + d_hi[None, :], mask=valid_q[:, None], other=0.0).to(tl.float32)

    o_base = out_ptr + row * stride_out_row + q_heads[:, None] * 256
    tl.store(o_base + d_lo[None, :], (out_lo * tl.sigmoid(g_lo)).to(tl.bfloat16), mask=valid_q[:, None])
    tl.store(o_base + d_hi[None, :], (out_hi * tl.sigmoid(g_hi)).to(tl.bfloat16), mask=valid_q[:, None])


def paged_qsa_prefill_varlen_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    qsa_scores_buf: torch.Tensor,
    qsa_page_mask_buf: torch.Tensor,
    out: torch.Tensor,
    num_seqs: int,
    max_q_len: int,
    sm_scale: float,
    n_q_local: int = 2,
    n_kv_local: int = 1,
    qsa_page_group_mask_buf: torch.Tensor | None = None,
    qsa_top512_buf: torch.Tensor | None = None,
    max_kv_len: int = 0,
    qsa_vis_lens_buf: torch.Tensor | None = None,
    fi_topk_ws: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Varlen causal QSA prefill attention (CUDA-Graph-safe)."""
    rows = q.shape[0]
    if rows == 0 or num_seqs == 0:
        return out
    is_known_dense = 0 < max_kv_len <= 2051
    buf_rows, buf_cols = int(qsa_scores_buf.shape[0]), int(qsa_scores_buf.shape[1])
    score_tile_cap, eff_score_cols = plan_qsa_prefill_score_view(
        rows,
        max_kv_len,
        buf_rows,
        buf_cols,
        is_contiguous=qsa_scores_buf.is_contiguous(),
    )
    if eff_score_cols != buf_cols or score_tile_cap > buf_rows:
        active_scores_buf = qsa_scores_buf.reshape(-1)[: score_tile_cap * eff_score_cols].view(
            score_tile_cap, eff_score_cols
        )
    else:
        active_scores_buf = qsa_scores_buf
    if not is_known_dense:
        if qsa_top512_buf is not None and max_kv_len > 4096:
            fi_topk = _flashinfer_top_k_varlen_fn()
            use_fi = (
                fi_topk is not None
                and active_scores_buf.shape[1] >= 512
                and active_scores_buf.is_contiguous()
            )
            vis_lens: torch.Tensor | None = None
            if use_fi:
                vis_lens = (
                    qsa_vis_lens_buf[:rows]
                    if qsa_vis_lens_buf is not None
                    else torch.empty((rows,), dtype=torch.int32, device=q.device)
                )
                torch.add(positions[:rows], 1, out=vis_lens)
            for tile_start in range(0, rows, score_tile_cap):
                tile_end = min(rows, tile_start + score_tile_cap)
                tile_rows = tile_end - tile_start
                score_splits = prefill_score_splits(tile_rows, max_kv_len)
                tile_q_blocks = triton.cdiv(min(max_q_len, tile_rows), 16)
                _qsa_score_prefill_tiled_kernel[(tile_q_blocks, num_seqs, score_splits)](
                    idx_q,
                    idx_k_comp_cache,
                    page_table,
                    query_start_loc,
                    positions,
                    req_slot_ids,
                    active_scores_buf,
                    idx_q.stride(0),
                    idx_k_comp_cache.stride(0),
                    page_table.stride(0),
                    active_scores_buf.stride(0),
                    tile_start,
                    tile_end,
                    num_warps=4,
                )
                if use_fi and fi_topk is not None and vis_lens is not None:
                    fi_topk(
                        active_scores_buf[:tile_rows],
                        vis_lens[tile_start:tile_end],
                        512,
                        compress_ratio=4,
                        out_indices=qsa_top512_buf[tile_start:tile_end],
                        backend="radix",
                        workspace=fi_topk_ws,
                    )
                else:
                    _qsa_select_top512_decode_kernel[(tile_rows,)](
                        active_scores_buf,
                        positions[tile_start:tile_end],
                        qsa_top512_buf[tile_start:tile_end],
                        active_scores_buf.stride(0),
                        qsa_top512_buf.stride(0),
                        tile_rows,
                        num_warps=8,
                    )
            _qwen4_paged_qsa_prefill_compact_gqa_kernel[(rows, n_kv_local)](
                q,
                gate,
                k_cache,
                v_cache,
                page_table,
                positions,
                req_slot_ids,
                qsa_top512_buf,
                out,
                q.stride(0),
                gate.stride(0),
                k_cache.stride(0),
                page_table.stride(0),
                qsa_top512_buf.stride(0),
                out.stride(0),
                sm_scale,
                rows,
                N_Q_LOCAL=n_q_local,
                N_KV_LOCAL=n_kv_local,
                num_warps=4,
                num_stages=1,
            )
            return out
    has_group_mask = qsa_page_group_mask_buf is not None
    grp_buf = qsa_page_group_mask_buf if has_group_mask else qsa_page_mask_buf
    if not is_known_dense:
        for tile_start in range(0, rows, score_tile_cap):
            tile_end = min(rows, tile_start + score_tile_cap)
            tile_rows = tile_end - tile_start
            score_splits = prefill_score_splits(tile_rows, max_kv_len)
            tile_q_blocks = triton.cdiv(min(max_q_len, tile_rows), 16)
            _qsa_score_prefill_tiled_kernel[(tile_q_blocks, num_seqs, score_splits)](
                idx_q,
                idx_k_comp_cache,
                page_table,
                query_start_loc,
                positions,
                req_slot_ids,
                active_scores_buf,
                idx_q.stride(0),
                idx_k_comp_cache.stride(0),
                page_table.stride(0),
                active_scores_buf.stride(0),
                tile_start,
                tile_end,
                num_warps=4,
            )
            _qsa_select_top512_mask_kernel[(tile_rows,)](
                active_scores_buf,
                positions[tile_start:tile_end],
                qsa_page_mask_buf[tile_start:tile_end],
                grp_buf[tile_start:tile_end],
                active_scores_buf.stride(0),
                qsa_page_mask_buf.stride(0),
                grp_buf.stride(0),
                tile_rows,
                HAS_GROUP_MASK=has_group_mask,
                num_warps=4,
            )
    grid = (triton.cdiv(max_q_len, 16), num_seqs, n_q_local)
    _qwen4_paged_qsa_prefill_varlen_gated_kernel[grid](
        q,
        gate,
        k_cache,
        v_cache,
        page_table,
        query_start_loc,
        positions,
        req_slot_ids,
        qsa_page_mask_buf,
        grp_buf,
        out,
        q.stride(0),
        gate.stride(0),
        k_cache.stride(0),
        page_table.stride(0),
        qsa_page_mask_buf.stride(0),
        grp_buf.stride(0),
        out.stride(0),
        sm_scale,
        BLOCK_N=16,
        N_Q_LOCAL=n_q_local,
        N_KV_LOCAL=n_kv_local,
        HAS_GROUP_MASK=has_group_mask,
        num_warps=4,
    )
    return out


@triton.jit
def _gather_gdn_groups_kernel(
    src_ptr,
    dst_ptr,
    stride_src_group,
    stride_src_row,
    stride_dst_row,
    N_GROUPS: tl.constexpr,
    V_DIM: tl.constexpr = 512,
    BLOCK_V: tl.constexpr = 512,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V_DIM
    val = tl.load(src_ptr + g * stride_src_group + row * stride_src_row + cols, mask=mask, other=0.0)
    tl.store(dst_ptr + row * stride_dst_row + g * V_DIM + cols, val, mask=mask)


def gather_gdn_group_outputs(
    group_outs: torch.Tensor,
    *,
    out: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    """Pack `[N_GROUPS, >=rows, V_DIM]` GDN group outputs into `[rows, N_GROUPS*V_DIM]` in 1 launch."""
    n_groups = int(group_outs.shape[0])
    v_dim = int(group_outs.shape[2])
    if rows == 0:
        return out[:0]
    _gather_gdn_groups_kernel[(rows, n_groups)](
        group_outs,
        out,
        group_outs.stride(0),
        group_outs.stride(1),
        out.stride(0),
        N_GROUPS=n_groups,
        V_DIM=v_dim,
        BLOCK_V=triton.next_power_of_2(v_dim),
        num_warps=4,
    )
    return out[:rows]
