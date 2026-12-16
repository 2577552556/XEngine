# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Hygon DCU BW1000 (`gfx936` / Wave64) native operator library.

Piecewise-optimal operator dispatch grounded in BW1000_H silicon measurements:
- `M <= 8` decode linear projections: custom Wave64 vectorized `uint4` skinny
  GEMV (`44.9 us / 1168.6 GB/s` BF16; `27.0 us / 1939.2 GB/s` eff FP8-b128 LUT;
  `42.0 us / 1249.9 GB/s` eff MXFP4-b32 LUT).
- `M > 8` prefill / large-batch projections: bulk LUT dequant to BF16 followed
  by `F.linear` (`hipblasLt` 301.6 TFLOPS BF16 Matrix Core on `gfx936`).
- RMSNorm (standard & zero-centered), SwiGLU, NeoX RoPE: vectorized Wave64 HIP
  kernels with exact PyTorch CPU/GPU parity fallback.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

from xengine_worker.dcu_config import DcuRuntimeConfig, should_use_dcu_skinny_gemv
from xengine_worker.kernels_dcu.hip_runtime import (
    current_hip_stream_ptr,
    get_dcu_kernel_library,
)


def dcu_linear_bf16(
    x: Any,
    weight: Any,
    *,
    dcu_config: DcuRuntimeConfig | None = None,
    out: Any | None = None,
) -> Any:
    """Compute `Y = X @ W^T` in BF16, routing `M <= skinny_gemv_max_m` to Wave64 GEMV."""
    import torch
    import torch.nn.functional as F

    cfg = dcu_config if dcu_config is not None else DcuRuntimeConfig()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    m_rows, k_in = int(x2d.shape[0]), int(x2d.shape[1])
    n_out = int(weight.shape[0])

    lib = get_dcu_kernel_library(cfg.gfx_arch) if x2d.is_cuda else None
    if (
        lib is not None
        and x2d.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x2d.is_contiguous()
        and weight.is_contiguous()
        and should_use_dcu_skinny_gemv(m_rows, n_out, k_in, cfg, is_quantized_weight=False)
    ):
        y2d = (
            out.reshape(m_rows, n_out)
            if out is not None
            else torch.empty((m_rows, n_out), dtype=torch.bfloat16, device=x2d.device)
        )
        err = int(
            lib.raw.xengine_dcu_skinny_gemv_bf16(
                ctypes.c_void_p(int(x2d.data_ptr())),
                ctypes.c_void_p(int(weight.data_ptr())),
                ctypes.c_void_p(int(y2d.data_ptr())),
                m_rows,
                n_out,
                k_in,
                current_hip_stream_ptr(x2d.device),
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_skinny_gemv_bf16 failed with hipError_t={err}")
        return y2d.reshape(*orig_shape[:-1], n_out)

    if out is not None:
        y2d = out.reshape(m_rows, n_out)
        torch.mm(x2d, weight.t(), out=y2d)
        return out
    y = F.linear(x2d, weight)
    return y.reshape(*orig_shape[:-1], n_out)


def _dequant_fp8_block128_torch(weight_fp8_u8: Any, scale_fp32: Any) -> Any:
    """Reference block-128 FP8-E4M3FN -> BF16 dequantization in pure PyTorch."""
    import torch

    n_out, k_in = int(weight_fp8_u8.shape[0]), int(weight_fp8_u8.shape[1])
    if hasattr(torch, "float8_e4m3fn"):
        w_f32 = weight_fp8_u8.view(torch.float8_e4m3fn).to(torch.float32)
    else:
        w_f32 = weight_fp8_u8.to(torch.float32)
    s_exp = scale_fp32.repeat_interleave(128, dim=0)[:n_out].repeat_interleave(128, dim=1)[:, :k_in]
    return (w_f32 * s_exp).to(torch.bfloat16)


def dcu_linear_fp8_block128(
    x: Any,
    weight_fp8_u8: Any,
    weight_scale_fp32: Any,
    *,
    dcu_config: DcuRuntimeConfig | None = None,
    out: Any | None = None,
) -> Any:
    """Compute `Y = X @ dequant(W_fp8, scale_128)^T` on BW1000_H (no native FP8 hipblasLt)."""
    import torch
    import torch.nn.functional as F

    cfg = dcu_config if dcu_config is not None else DcuRuntimeConfig()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    m_rows, k_in = int(x2d.shape[0]), int(x2d.shape[1])
    n_out = int(weight_fp8_u8.shape[0])

    w_u8 = weight_fp8_u8.view(torch.uint8).contiguous()
    s_f32 = weight_scale_fp32.to(torch.float32).contiguous()
    lib = get_dcu_kernel_library(cfg.gfx_arch) if x2d.is_cuda else None

    if (
        lib is not None
        and x2d.dtype == torch.bfloat16
        and x2d.is_contiguous()
        and cfg.fp8_dequant_mode == "lds_lut_dequant"
        and should_use_dcu_skinny_gemv(m_rows, n_out, k_in, cfg, is_quantized_weight=True)
    ):
        y2d = (
            out.reshape(m_rows, n_out)
            if out is not None
            else torch.empty((m_rows, n_out), dtype=torch.bfloat16, device=x2d.device)
        )
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        err = int(
            lib.raw.xengine_dcu_skinny_gemv_fp8_b128(
                ctypes.c_void_p(int(x2d.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(w_u8.data_ptr())), u8p),
                ctypes.cast(ctypes.c_void_p(int(s_f32.data_ptr())), f32p),
                ctypes.c_void_p(int(y2d.data_ptr())),
                m_rows,
                n_out,
                k_in,
                current_hip_stream_ptr(x2d.device),
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_skinny_gemv_fp8_b128 failed with hipError_t={err}")
        return y2d.reshape(*orig_shape[:-1], n_out)

    # Large-M prefill path: fast bulk LUT dequant -> hipblasLt BF16 (301.6 TFLOPS)
    if lib is not None and (k_in & 15) == 0:
        w_bf16 = torch.empty((n_out, k_in), dtype=torch.bfloat16, device=x2d.device)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        err = int(
            lib.raw.xengine_dcu_dequant_fp8_b128_to_bf16(
                ctypes.cast(ctypes.c_void_p(int(w_u8.data_ptr())), u8p),
                ctypes.cast(ctypes.c_void_p(int(s_f32.data_ptr())), f32p),
                ctypes.c_void_p(int(w_bf16.data_ptr())),
                n_out,
                k_in,
                current_hip_stream_ptr(x2d.device),
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_dequant_fp8_b128_to_bf16 failed with hipError_t={err}")
    else:
        w_bf16 = _dequant_fp8_block128_torch(w_u8, s_f32)

    y = F.linear(x2d.to(torch.bfloat16), w_bf16)
    if out is not None:
        out.copy_(y.reshape_as(out))
        return out
    return y.reshape(*orig_shape[:-1], n_out)


def _dequant_mxfp4_block32_torch(weight_fp4_packed: Any, scale_ue8m0: Any) -> Any:
    """Reference MXFP4-E2M1 block-32 -> BF16 dequantization in pure PyTorch."""
    import torch

    lut = torch.tensor(
        [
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
        ],
        dtype=torch.float32,
        device=weight_fp4_packed.device,
    )
    lo = weight_fp4_packed & 0x0F
    hi = (weight_fp4_packed >> 4) & 0x0F
    n_out, half_k = int(weight_fp4_packed.shape[0]), int(weight_fp4_packed.shape[1])
    k_in = half_k * 2
    unpacked = torch.stack((lut[lo.long()], lut[hi.long()]), dim=-1).reshape(n_out, k_in)
    exp_f32 = torch.ldexp(
        torch.ones_like(scale_ue8m0, dtype=torch.float32),
        scale_ue8m0.to(torch.int32) - 127,
    )
    scales = exp_f32.repeat_interleave(32, dim=1)[:, :k_in]
    return (unpacked * scales).to(torch.bfloat16)


def dcu_linear_mxfp4_block32(
    x: Any,
    weight_fp4_packed: Any,
    scale_ue8m0: Any,
    *,
    dcu_config: DcuRuntimeConfig | None = None,
    out: Any | None = None,
) -> Any:
    """Compute `Y = X @ dequant(W_mxfp4, scale_ue8m0)^T` on BW1000_H."""
    import torch
    import torch.nn.functional as F

    cfg = dcu_config if dcu_config is not None else DcuRuntimeConfig()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    m_rows, k_in = int(x2d.shape[0]), int(x2d.shape[1])
    n_out = int(weight_fp4_packed.shape[0])

    w_u8 = weight_fp4_packed.view(torch.uint8).contiguous()
    s_u8 = scale_ue8m0.view(torch.uint8).contiguous()
    lib = get_dcu_kernel_library(cfg.gfx_arch) if x2d.is_cuda else None

    if (
        lib is not None
        and x2d.dtype == torch.bfloat16
        and x2d.is_contiguous()
        and (k_in & 31) == 0
        and should_use_dcu_skinny_gemv(m_rows, n_out, k_in, cfg, is_quantized_weight=True)
    ):
        y2d = (
            out.reshape(m_rows, n_out)
            if out is not None
            else torch.empty((m_rows, n_out), dtype=torch.bfloat16, device=x2d.device)
        )
        u8p = ctypes.POINTER(ctypes.c_uint8)
        err = int(
            lib.raw.xengine_dcu_skinny_gemv_mxfp4_b32(
                ctypes.c_void_p(int(x2d.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(w_u8.data_ptr())), u8p),
                ctypes.cast(ctypes.c_void_p(int(s_u8.data_ptr())), u8p),
                ctypes.c_void_p(int(y2d.data_ptr())),
                m_rows,
                n_out,
                k_in,
                current_hip_stream_ptr(x2d.device),
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_skinny_gemv_mxfp4_b32 failed with hipError_t={err}")
        return y2d.reshape(*orig_shape[:-1], n_out)

    w_bf16 = _dequant_mxfp4_block32_torch(w_u8, s_u8)
    y = F.linear(x2d.to(torch.bfloat16), w_bf16)
    if out is not None:
        out.copy_(y.reshape_as(out))
        return out
    return y.reshape(*orig_shape[:-1], n_out)


def dcu_rmsnorm(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    residual: Any | None = None,
    out: Any | None = None,
    zero_centered: bool = False,
    dcu_config: DcuRuntimeConfig | None = None,
) -> Any:
    """Wave64 BF16 RMSNorm (standard or zero-centered) with optional in-place residual add."""
    import torch

    cfg = dcu_config if dcu_config is not None else DcuRuntimeConfig()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    rows, hidden_size = int(x2d.shape[0]), int(x2d.shape[1])
    res2d = residual.reshape(rows, hidden_size) if residual is not None else None

    lib = get_dcu_kernel_library(cfg.gfx_arch) if x2d.is_cuda else None
    if (
        lib is not None
        and x2d.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x2d.is_contiguous()
        and (hidden_size & 7) == 0
        and (res2d is None or (res2d.dtype == torch.bfloat16 and res2d.is_contiguous()))
    ):
        y2d = (
            out.reshape(rows, hidden_size)
            if out is not None
            else torch.empty_like(x2d)
        )
        err = int(
            lib.raw.xengine_dcu_rmsnorm_bf16(
                ctypes.c_void_p(int(x2d.data_ptr())),
                ctypes.c_void_p(int(res2d.data_ptr())) if res2d is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(int(weight.data_ptr())),
                ctypes.c_void_p(int(y2d.data_ptr())),
                rows,
                hidden_size,
                float(eps),
                1 if zero_centered else 0,
                current_hip_stream_ptr(x2d.device),
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_rmsnorm_bf16 failed with hipError_t={err}")
        return y2d.reshape(orig_shape)

    if res2d is not None:
        summed = (x2d.to(torch.float32) + res2d.to(torch.float32)).to(x2d.dtype)
        res2d.copy_(summed)
        base = summed.to(torch.float32)
    else:
        base = x2d.to(torch.float32)
    inv_rms = torch.rsqrt(base.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w_f32 = (1.0 + weight.to(torch.float32)) if zero_centered else weight.to(torch.float32)
    res_out = (base * inv_rms * w_f32).to(x2d.dtype).reshape(orig_shape)
    if out is not None:
        out.copy_(res_out)
        return out
    return res_out


def dcu_swiglu(
    gate_up: Any,
    *,
    out: Any | None = None,
    dcu_config: DcuRuntimeConfig | None = None,
) -> Any:
    """Wave64 fused `silu(gate) * up` over interleaved `[..., 2 * inter_size]`."""
    import torch
    import torch.nn.functional as F

    cfg = dcu_config if dcu_config is not None else DcuRuntimeConfig()
    orig_shape = gate_up.shape
    inter_size = int(orig_shape[-1]) // 2
    gu2d = gate_up.reshape(-1, 2 * inter_size)
    rows = int(gu2d.shape[0])

    lib = get_dcu_kernel_library(cfg.gfx_arch) if gu2d.is_cuda else None
    if (
        lib is not None
        and gu2d.dtype == torch.bfloat16
        and gu2d.is_contiguous()
        and (inter_size & 7) == 0
    ):
        y2d = (
            out.reshape(rows, inter_size)
            if out is not None
            else torch.empty((rows, inter_size), dtype=torch.bfloat16, device=gu2d.device)
        )
        err = int(
            lib.raw.xengine_dcu_swiglu_bf16(
                ctypes.c_void_p(int(gu2d.data_ptr())),
                ctypes.c_void_p(int(y2d.data_ptr())),
                rows,
                inter_size,
                current_hip_stream_ptr(gu2d.device),
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_swiglu_bf16 failed with hipError_t={err}")
        return y2d.reshape(*orig_shape[:-1], inter_size)

    gate, up = gu2d.split(inter_size, dim=-1)
    res_out = (F.silu(gate.to(torch.float32)) * up.to(torch.float32)).to(gu2d.dtype)
    res_out = res_out.reshape(*orig_shape[:-1], inter_size)
    if out is not None:
        out.copy_(res_out)
        return out
    return res_out


def dcu_rope_neox(
    qk: Any,
    cos_table: Any,
    sin_table: Any,
    positions: Any,
    *,
    rotary_dim: int | None = None,
    dcu_config: DcuRuntimeConfig | None = None,
) -> Any:
    """In-place NeoX half-split rotary positional embedding `[T, H, D]`."""
    import torch

    cfg = dcu_config if dcu_config is not None else DcuRuntimeConfig()
    num_tokens, num_heads, head_dim = int(qk.shape[0]), int(qk.shape[1]), int(qk.shape[2])
    rdim = head_dim if rotary_dim is None else int(rotary_dim)

    lib = get_dcu_kernel_library(cfg.gfx_arch) if qk.is_cuda else None
    if (
        lib is not None
        and qk.dtype == torch.bfloat16
        and qk.is_contiguous()
        and cos_table.dtype == torch.float32
        and sin_table.dtype == torch.float32
        and positions.dtype == torch.int64
        and (rdim & 1) == 0
    ):
        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_int64)
        err = int(
            lib.raw.xengine_dcu_rope_neox_bf16(
                ctypes.c_void_p(int(qk.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(cos_table.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(sin_table.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(positions.data_ptr())), i64p),
                num_tokens,
                num_heads,
                head_dim,
                rdim,
                current_hip_stream_ptr(qk.device),
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_rope_neox_bf16 failed with hipError_t={err}")
        return qk

    half = rdim // 2
    cos = cos_table.index_select(0, positions.long()).unsqueeze(1)
    sin = sin_table.index_select(0, positions.long()).unsqueeze(1)
    x0 = qk[..., :half].to(torch.float32)
    x1 = qk[..., half:rdim].to(torch.float32)
    qk[..., :half] = (x0 * cos - x1 * sin).to(qk.dtype)
    qk[..., half:rdim] = (x1 * cos + x0 * sin).to(qk.dtype)
    return qk


def dcu_moe_forward(
    hidden: Any,
    topk_ids: Any,
    topk_weights: Any,
    gate_up_weights: list[Any],
    down_weights: list[Any],
    *,
    gate_up_scales: list[Any] | None = None,
    down_scales: list[Any] | None = None,
    weight_format: str = "bf16",
    dcu_config: DcuRuntimeConfig | None = None,
) -> Any:
    """Routed MoE forward on BW1000_H supporting BF16, FP8-b128 LUT, and MXFP4-b32 LUT."""
    import torch

    cfg = dcu_config if dcu_config is not None else DcuRuntimeConfig()
    num_tokens, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1])
    num_experts = len(gate_up_weights)
    acc = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=hidden.device)

    for expert_id in range(num_experts):
        mask = topk_ids == expert_id
        token_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
        if int(token_idx.shape[0]) == 0:
            continue
        x_e = hidden.index_select(0, token_idx)
        if weight_format == "fp8" and gate_up_scales is not None and down_scales is not None:
            gu = dcu_linear_fp8_block128(
                x_e, gate_up_weights[expert_id], gate_up_scales[expert_id], dcu_config=cfg
            )
            act = dcu_swiglu(gu, dcu_config=cfg)
            down = dcu_linear_fp8_block128(
                act, down_weights[expert_id], down_scales[expert_id], dcu_config=cfg
            )
        elif weight_format == "mxfp4" and gate_up_scales is not None and down_scales is not None:
            gu = dcu_linear_mxfp4_block32(
                x_e, gate_up_weights[expert_id], gate_up_scales[expert_id], dcu_config=cfg
            )
            act = dcu_swiglu(gu, dcu_config=cfg)
            down = dcu_linear_mxfp4_block32(
                act, down_weights[expert_id], down_scales[expert_id], dcu_config=cfg
            )
        else:
            gu = dcu_linear_bf16(x_e, gate_up_weights[expert_id], dcu_config=cfg)
            act = dcu_swiglu(gu, dcu_config=cfg)
            down = dcu_linear_bf16(act, down_weights[expert_id], dcu_config=cfg)

        w_e = topk_weights[token_idx, slot_idx].to(torch.float32).unsqueeze(-1)
        acc.index_add_(0, token_idx, down.to(torch.float32) * w_e)

    return acc.to(hidden.dtype)


def dcu_paged_gqa_decode(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    block_table: Any,
    seq_lens: Any,
    *,
    softmax_scale: float | None = None,
) -> Any:
    """Zero-host-sync paged GQA decode attention `[B, Hq, D]` on BW1000_H."""
    import torch
    import torch.nn.functional as F

    batch, num_q_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    block_size = int(k_cache.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)
    max_blocks = int(block_table.shape[1])
    max_ctx = max_blocks * block_size

    safe_bt = block_table.clamp(min=0).long()
    k_flat = k_cache.index_select(0, safe_bt.reshape(-1)).reshape(
        batch, max_ctx, num_kv_heads, head_dim
    )
    v_flat = v_cache.index_select(0, safe_bt.reshape(-1)).reshape(
        batch, max_ctx, num_kv_heads, head_dim
    )
    repeats = max(1, num_q_heads // num_kv_heads)
    if repeats > 1:
        k_flat = k_flat.repeat_interleave(repeats, dim=2)
        v_flat = v_flat.repeat_interleave(repeats, dim=2)

    pos = torch.arange(max_ctx, device=q.device).unsqueeze(0)
    valid = pos < seq_lens.long().unsqueeze(1)
    attn_mask = torch.zeros((batch, 1, 1, max_ctx), dtype=q.dtype, device=q.device)
    attn_mask = attn_mask.masked_fill(~valid.unsqueeze(1).unsqueeze(2), float("-inf"))

    out = F.scaled_dot_product_attention(
        q.unsqueeze(2),
        k_flat.transpose(1, 2),
        v_flat.transpose(1, 2),
        attn_mask=attn_mask,
        scale=scale,
    )
    return out.squeeze(2)


def dcu_paged_mla_decode(
    q_nope: Any,
    q_rope: Any,
    kv_latent_cache: Any,
    k_rope_cache: Any,
    block_table: Any,
    seq_lens: Any,
    *,
    softmax_scale: float,
) -> Any:
    """Zero-host-sync absorbed paged MLA decode `[B, Hq, kv_lora_rank]` on BW1000_H."""
    import torch

    batch, kv_rank = int(q_nope.shape[0]), int(q_nope.shape[2])
    block_size = int(kv_latent_cache.shape[1])
    rope_dim = int(q_rope.shape[2])
    max_blocks = int(block_table.shape[1])
    max_ctx = max_blocks * block_size

    safe_bt = block_table.clamp(min=0).long()
    kv_flat = kv_latent_cache.index_select(0, safe_bt.reshape(-1)).reshape(batch, max_ctx, kv_rank)
    kr_flat = k_rope_cache.index_select(0, safe_bt.reshape(-1)).reshape(batch, max_ctx, rope_dim)

    scores = (
        torch.einsum("bhd,bsd->bhs", q_nope.to(torch.float32), kv_flat.to(torch.float32))
        + torch.einsum("bhr,bsr->bhs", q_rope.to(torch.float32), kr_flat.to(torch.float32))
    ) * float(softmax_scale)

    pos = torch.arange(max_ctx, device=q_nope.device).unsqueeze(0)
    valid = pos < seq_lens.long().unsqueeze(1)
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhs,bsd->bhd", probs, kv_flat.to(torch.float32))
    return out.to(q_nope.dtype)


def dcu_gdn_recurrent_step(
    state: Any,
    q: Any,
    k: Any,
    v: Any,
    decay: Any,
    beta: Any,
) -> tuple[Any, Any]:
    """Single-step Gated DeltaNet recurrence for Qwen4 linear-attention layers on BW1000_H."""
    import torch

    st = state.to(torch.float32) * decay.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    pred = torch.einsum("bhdk,bhk->bhd", st, k_f)
    delta = (v_f - pred) * beta.to(torch.float32).unsqueeze(-1)
    new_state = st + torch.einsum("bhd,bhk->bhdk", delta, k_f)
    out = torch.einsum("bhdk,bhk->bhd", new_state, q.to(torch.float32))
    return out.to(q.dtype), new_state.to(state.dtype)
