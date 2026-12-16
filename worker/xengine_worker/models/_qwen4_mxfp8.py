# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""ModelOpt MXFP8 dense projections for mixed-precision Qwen4 checkpoints."""

import torch


def decode_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Expand E8M0 block scales before TP slicing (80 columns can straddle blocks)."""
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("MXFP8 requires a rank-2 E4M3 matrix")
    rows, cols = weight.shape
    if cols % 32 or scale.shape != (rows, cols // 32) or scale.dtype != torch.uint8:
        raise ValueError("MXFP8 requires one U8 E8M0 scale per 32 columns")
    if (scale == 255).any():
        raise ValueError("MXFP8 E8M0 scale contains NaN")
    factors = torch.exp2(scale.float() - 127.0)
    return (weight.float().view(rows, cols // 32, 32) * factors.unsqueeze(-1)).view(
        rows, cols
    ).bfloat16()


def unpack_nvfp4_embedding(
    packed: torch.Tensor, scales: torch.Tensor, global_scale: float
) -> torch.Tensor:
    """Decode consecutive low/high E2M1 nibbles using one E4M3 scale per 16 entries."""
    if packed.ndim != 2 or packed.dtype != torch.uint8 or packed.size(1) % 8:
        raise ValueError("Expected a packed U8 NVFP4 embedding matrix")
    rows, width = packed.shape
    if scales.shape != (rows, width // 8) or scales.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected one E4M3 scale per 16 NVFP4 values")
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    table = torch.tensor(levels + tuple(-v for v in levels), device=packed.device)
    idx = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    vals = table[idx].view(rows, width // 8, 16)
    return (vals * (scales.float() * global_scale).unsqueeze(-1)).view(rows, width * 2).bfloat16()
