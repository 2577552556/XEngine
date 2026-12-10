# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SAIL / PPU-ZW810E Triton kernels for dense Qwen3.5 (`qwen3_5`, e.g. StartLux-Decision-27B).

Provides:
- `add_zero_centered_rmsnorm`: fused in-place residual add + zero-centered RMSNorm (`1.0 + w`)
- `fused_swiglu_bf16`: fused SwiGLU `silu(gate) * up` over concatenated `[rows, 2 * inter]`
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
    _add_zero_centered_rmsnorm_kernel[(rows,)](
        residual,
        delta,
        weight,
        out,
        eps,
        HIDDEN_SIZE=hidden,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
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
    block_n = 256
    grid = (rows, triton.cdiv(inter, block_n))
    _fused_swiglu_bf16_kernel[grid](
        gate_up,
        out,
        gate_up.stride(0),
        out.stride(0),
        INTER=inter,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out[:rows]
