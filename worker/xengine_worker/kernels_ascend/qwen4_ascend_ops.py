# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Qwen4-35B-A3B (`qwen4_moe`) compute kernels for Huawei Ascend 910C (`torch_npu` + Ascend C).

Shares `libxengine_ascend_ops.so` (pure C ABI, NPUGraph-safe) with `dsv41_ascend_ops.py` and
provides dedicated Ascend C kernels for:
- 4-stream Hyper-Connections (GroupedGemmaRMSNorm, down/up mix, fused combine+norm)
- Per-Layer Embedding (16-head n-gram lookup, signed-sqrt sigmoid gate, dilated k=4 d=3 conv1d)
- GatedDeltaNet (causal conv1d, UB-resident FP32 128x128 delta recurrence + RMSNorm*sigmoid(z),
  and CANN `npu_chunk_gated_delta_rule` prefill integration)
- Qwen Sparse Attention (fused prologue, Block-4 compressed-K, Block-4 ReLU indexer score,
  paged GQA + Split-K dense & sparse + FIA TND prefill)
- 256-expert Top-8 MoE (fused router + shared SwiGLU + BF16 FRACTAL_NZ `npu_grouped_matmul`)
- Fused batch state rollback and MTP helpers
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import ctypes
from dataclasses import dataclass
from typing import Any

import torch

from xengine_worker.kernels_ascend.dsv41_ascend_ops import (
    cast_weight_nz,
    get_ascend_ops_extension,
    get_npu_vector_core_num,
    is_ascend_no_aclnn_mode,
)
from xengine_worker.models._qwen4_common import (
    QWEN4_LONGCTX_PREFILL_TILE_M,
    plan_qwen4_qsa_prefill_sparse_split,
    should_use_ascend_async_taskq,
    should_use_qwen4_qsa_cube_idx_score,
)

_QWEN4_OPS_BRIDGE: Qwen4AscendOps | None = None
_QWEN4_OPS_AOT_PATH: str = ""


def build_qwen4_neox_cos_sin_table(
    max_pos: int,
    *,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    device: torch.device,
) -> torch.Tensor:
    """Precompute BF16-exact NeoX half-split cos/sin table `[max_pos, rotary_dim]` in FP32.

    Matches HuggingFace Qwen4 1D text mRoPE: `inv_freq = 1 / (theta ** (arange(0, 64, 2) / 64))`,
    cos/sin rounded to BF16 before rotation and stored as FP32 `[cos(32), sin(32)]` for direct
    vector loads in Ascend C.
    """
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim))
    )
    pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).to(torch.bfloat16).to(torch.float32)
    sin = torch.sin(freqs).to(torch.bfloat16).to(torch.float32)
    table = torch.empty((max_pos, rotary_dim), dtype=torch.float32)
    table[:, :half] = cos
    table[:, half:] = sin
    return table.to(device=device, non_blocking=False).contiguous()


def _gemma_rmsnorm_neox_rope64(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_row: torch.Tensor,
    sin_row: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Apply GemmaRMSNorm (`1 + w`), BF16 round, and partial NeoX RoPE(64) on `[..., D]`."""
    x_f = x.float()
    inv_rms = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + eps)
    normed = (x_f * inv_rms * (1.0 + weight.float())).to(torch.bfloat16).float()
    c = cos_row.float()
    s = sin_row.float()
    while c.ndim < normed.ndim:
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    x_lo = normed[..., :32]
    x_hi = normed[..., 32:64]
    rot_lo = x_lo * c - x_hi * s
    rot_hi = x_hi * c + x_lo * s
    return torch.cat([rot_lo, rot_hi, normed[..., 64:]], dim=-1).to(torch.bfloat16)


def qwen4_qsa_prologue_multimodal(
    qkv_idx: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos_sin_table: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    qsl: torch.Tensor,
    req_slots: torch.Tensor,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    idx_q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_tails: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    *,
    num_seqs: int,
    n_q: int,
    n_kv: int = 1,
    eps: float = 1.0e-6,
    is_decode: bool = False,
    save_idx_k_tails: torch.Tensor | None = None,
    mm_cos_row: torch.Tensor | None = None,
    mm_sin_row: torch.Tensor | None = None,
    rope_positions: torch.Tensor | None = None,
    pos_np: Any | None = None,
    rope_pos_np: Any | None = None,
    slot_mapping_np: Any | None = None,
    qsl_np: Any | None = None,
    req_slots_np: Any | None = None,
) -> None:
    """Pure-PyTorch Qwen4 QSA prologue supporting per-row 3D mRoPE (`mm_cos_row`/`mm_sin_row`)
    and post-vision decode/verify 1D mRoPE delta (`rope_positions`) with exact Ascend C parity."""
    rows = int(qkv_idx.shape[0])
    if rows == 0 or num_seqs == 0:
        return
    use_row_cs = mm_cos_row is not None and mm_sin_row is not None
    if use_row_cs:
        assert mm_cos_row is not None and mm_sin_row is not None
        cos_row = mm_cos_row[:rows]
        sin_row = mm_sin_row[:rows]
    else:
        eff_rp = (
            rope_positions[:rows] if rope_positions is not None else positions[:rows]
        ).to(torch.int64).clamp(min=0, max=int(cos_sin_table.shape[0]) - 1)
        cs = cos_sin_table.index_select(0, eff_rp)
        cos_row = cs[:, :32]
        sin_row = cs[:, 32:64]

    k_col = n_q * 512
    v_col = k_col + n_kv * 256
    iq_col = v_col + n_kv * 256
    ik_col = iq_col + 512

    q_gate = qkv_idx[:, :k_col].view(rows, n_q, 2, 256)
    q_raw = q_gate[:, :, 0, :]
    gate_out.copy_(q_gate[:, :, 1, :])
    q_out.copy_(_gemma_rmsnorm_neox_rope64(q_raw, q_norm_w, cos_row, sin_row, eps=eps))

    k_raw = qkv_idx[:, k_col:v_col].view(rows, n_kv, 256)
    v_raw = qkv_idx[:, v_col:iq_col].view(rows, n_kv, 256)
    k_rot = _gemma_rmsnorm_neox_rope64(k_raw, k_norm_w, cos_row, sin_row, eps=eps)

    valid_mask = slot_mapping[:rows] >= 0
    valid_rows = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_rows.numel() > 0:
        valid_slots = slot_mapping.index_select(0, valid_rows).to(torch.int64)
        if n_kv == 1:
            k_flat = k_cache.view(-1, 256)
            v_flat = v_cache.view(-1, 256)
            k_flat.index_copy_(0, valid_slots, k_rot.index_select(0, valid_rows)[:, 0, :])
            v_flat.index_copy_(0, valid_slots, v_raw.index_select(0, valid_rows)[:, 0, :])
        else:
            for kh in range(n_kv):
                k_flat = k_cache[kh].view(-1, 256)
                v_flat = v_cache[kh].view(-1, 256)
                k_flat.index_copy_(0, valid_slots, k_rot.index_select(0, valid_rows)[:, kh, :])
                v_flat.index_copy_(0, valid_slots, v_raw.index_select(0, valid_rows)[:, kh, :])

    iq_raw = qkv_idx[:, iq_col:ik_col].view(rows, 4, 128)
    idx_q_out.copy_(_gemma_rmsnorm_neox_rope64(iq_raw, idx_q_norm_w, cos_row, sin_row, eps=eps))

    idx_k_raw = qkv_idx[:, ik_col : ik_col + 128]
    pos_arr = pos_np if pos_np is not None else positions[:rows].detach().to("cpu").numpy()
    rope_arr = (
        rope_pos_np
        if rope_pos_np is not None
        else (
            rope_positions[:rows].detach().to("cpu").numpy()
            if rope_positions is not None
            else pos_arr
        )
    )
    slot_map_arr = (
        slot_mapping_np
        if slot_mapping_np is not None
        else slot_mapping[:rows].detach().to("cpu").numpy()
    )
    req_slots_arr = (
        req_slots_np
        if req_slots_np is not None
        else req_slots[:num_seqs].detach().to("cpu").numpy()
    )
    if is_decode:
        qsl_arr = list(range(num_seqs + 1))
    elif qsl_np is not None:
        qsl_arr = [int(qsl_np[i]) for i in range(num_seqs + 1)]
    else:
        qsl_arr = [int(x) for x in qsl[: num_seqs + 1].detach().to("cpu").numpy()]

    max_cs_idx = int(cos_sin_table.shape[0]) - 1
    for s_i in range(num_seqs):
        q0 = int(qsl_arr[s_i])
        q1 = int(qsl_arr[s_i + 1])
        q_len = q1 - q0
        if q_len <= 0:
            continue
        req_slot = int(req_slots_arr[s_i])
        tail = idx_k_tails[req_slot].clone()
        for rel in range(q_len):
            t = q0 + rel
            kv_slot = int(slot_map_arr[t])
            pos = int(pos_arr[t])
            if kv_slot >= 0:
                rem = pos & 3
                if rem < 3:
                    tail[rem].copy_(idx_k_raw[t])
                else:
                    k_mean = (
                        (
                            tail[0].float()
                            + tail[1].float()
                            + tail[2].float()
                            + idx_k_raw[t].float()
                        )
                        * 0.25
                    ).to(torch.bfloat16)
                    if use_row_cs:
                        cs_row = max(q0, t - 3)
                        c_b = cos_row[cs_row]
                        s_b = sin_row[cs_row]
                    else:
                        first_rp = max(0, min(max_cs_idx, int(rope_arr[t]) - 3))
                        cs_b = cos_sin_table[first_rp]
                        c_b = cs_b[:32]
                        s_b = cs_b[32:64]
                    k_comp = _gemma_rmsnorm_neox_rope64(
                        k_mean, idx_k_norm_w, c_b, s_b, eps=eps
                    )
                    phys_page = kv_slot >> 4
                    blk_in_page = (pos >> 2) & 3
                    idx_k_comp_cache[phys_page, blk_in_page].copy_(k_comp)
            if save_idx_k_tails is not None and rel < q_len - 1 and rel < 4:
                save_idx_k_tails[s_i * 4 + rel].copy_(tail)
        idx_k_tails[req_slot].copy_(tail)


class Qwen4AscendOps:
    """C-ABI bindings to Qwen4 Ascend C kernels in `libxengine_ascend_ops.so`."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._aiv_cores = get_npu_vector_core_num()

        lib.xengine_launch_qwen4_grouped_gemma_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_grouped_gemma_rmsnorm.restype = None

        lib.xengine_launch_qwen4_ungrouped_gemma_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_ungrouped_gemma_rmsnorm.restype = None

        lib.xengine_launch_qwen4_hc_down_act.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_hc_down_act.restype = None

        lib.xengine_launch_qwen4_hc_up_mix_mean.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_hc_up_mix_mean.restype = None

        lib.xengine_launch_qwen4_hc_combine_and_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_hc_combine_and_rmsnorm.restype = None

        lib.xengine_launch_qwen4_ple_ngram_lookup.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_ple_ngram_lookup.restype = None

        lib.xengine_launch_qwen4_ple_signed_sqrt_gate_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_ple_signed_sqrt_gate_norm.restype = None

        lib.xengine_launch_qwen4_ple_dilated_conv1d_add.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_ple_dilated_conv1d_add.restype = None

        if hasattr(lib, "xengine_launch_qwen4_ple_dilated_conv1d_add_prefill"):
            lib.xengine_launch_qwen4_ple_dilated_conv1d_add_prefill.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_ple_dilated_conv1d_add_prefill.restype = None

        lib.xengine_launch_qwen4_gdn_conv1d.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_gdn_conv1d.restype = None

        if hasattr(lib, "xengine_launch_qwen4_gdn_conv1d_prefill"):
            lib.xengine_launch_qwen4_gdn_conv1d_prefill.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_conv1d_prefill.restype = None

        self.has_gdn_conv1d_prefill_apc: bool = hasattr(
            lib, "xengine_launch_qwen4_gdn_conv1d_prefill_apc"
        )
        if self.has_gdn_conv1d_prefill_apc:
            lib.xengine_launch_qwen4_gdn_conv1d_prefill_apc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_conv1d_prefill_apc.restype = None

        lib.xengine_launch_qwen4_gdn_delta_recurrence_gated_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_gdn_delta_recurrence_gated_norm.restype = None

        self.has_gdn_delta_recurrence_delta = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm"
        )
        if self.has_gdn_delta_recurrence_delta:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm.restype = None

        self.has_gdn_delta_recurrence_splitv = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm.restype = None

        self.has_gdn_delta_recurrence_splitv_delta = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv_delta:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm.restype = None

        self.has_gdn_delta_recurrence_splitv_apc = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv_apc:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm.restype = None

        self.has_gdn_delta_recurrence_splitv_apc_delta = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv_apc_delta:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm.restype = None

        lib.xengine_launch_qwen4_gdn_prefill_prep.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_gdn_prefill_prep.restype = None

        self.has_gdn_wy_kernels = (
            hasattr(lib, "xengine_launch_qwen4_gdn_wy_pack")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_prep_schur")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_pack_2x2_tril")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_unpack_add")
        )
        self.has_gdn_wy_fused_kernels = (
            self.has_gdn_wy_kernels
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_pack_from_conv")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_neg_add_diag")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated")
        )
        self.has_gdn_wy_neg_add_diag_masked = (
            self.has_gdn_wy_fused_kernels
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_neg_add_diag_masked")
        )
        self.has_gdn_wy_cube_schur_wu = (
            self.has_gdn_wy_fused_kernels
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_schur_wu_cube")
        )
        self.has_gdn_wy_cube_scan = (
            self.has_gdn_wy_cube_schur_wu
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_blk_scan_cube")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_prop_vny_cube")
        )
        if self.has_gdn_wy_kernels:
            lib.xengine_launch_qwen4_gdn_wy_pack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_wy_pack.restype = None

            lib.xengine_launch_qwen4_gdn_wy128_prep_schur.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_wy128_prep_schur.restype = None

            lib.xengine_launch_qwen4_gdn_wy_pack_2x2_tril.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_wy_pack_2x2_tril.restype = None

            lib.xengine_launch_qwen4_gdn_wy_unpack_add.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_wy_unpack_add.restype = None

        if self.has_gdn_wy_fused_kernels:
            lib.xengine_launch_qwen4_gdn_wy_pack_from_conv.argtypes = (
                [ctypes.c_void_p] * 15
                + [ctypes.c_int32] * 6
                + [ctypes.c_float, ctypes.c_int32, ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_gdn_wy_pack_from_conv.restype = None

            lib.xengine_launch_qwen4_gdn_wy_neg_add_diag.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_gdn_wy_neg_add_diag.restype = None

            if self.has_gdn_wy_neg_add_diag_masked:
                lib.xengine_launch_qwen4_gdn_wy_neg_add_diag_masked.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                ]
                lib.xengine_launch_qwen4_gdn_wy_neg_add_diag_masked.restype = None

            lib.xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated.argtypes = (
                [ctypes.c_void_p] * 6
                + [ctypes.c_int32] * 5
                + [ctypes.c_float, ctypes.c_int32, ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated.restype = None

        if self.has_gdn_wy_cube_schur_wu:
            lib.xengine_launch_qwen4_gdn_wy128_schur_wu_cube.argtypes = (
                [ctypes.c_void_p] * 10
                + [ctypes.c_int32, ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_gdn_wy128_schur_wu_cube.restype = None

        if self.has_gdn_wy_cube_scan:
            lib.xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube.argtypes = (
                [ctypes.c_void_p] * 9
                + [ctypes.c_int32] * 3
                + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube.restype = None

            lib.xengine_launch_qwen4_gdn_wy128_blk_scan_cube.argtypes = (
                [ctypes.c_void_p] * 4
                + [ctypes.c_int32] * 3
                + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_gdn_wy128_blk_scan_cube.restype = None

            lib.xengine_launch_qwen4_gdn_wy128_prop_vny_cube.argtypes = (
                [ctypes.c_void_p] * 8
                + [ctypes.c_int32] * 3
                + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_gdn_wy128_prop_vny_cube.restype = None

        lib.xengine_launch_qwen4_gdn_rmsnorm_gated.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_gdn_rmsnorm_gated.restype = None

        lib.xengine_launch_qwen4_qsa_prologue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_qsa_prologue.restype = None

        lib.xengine_launch_qwen4_qsa_idx_score.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_qsa_idx_score.restype = None

        self.has_qsa_tile_mean_and_sort = hasattr(
            lib, "xengine_launch_qwen4_qsa_tile_mean_idx_q"
        ) and hasattr(lib, "xengine_launch_qwen4_qsa_sort_int32_rows")
        if self.has_qsa_tile_mean_and_sort:
            lib.xengine_launch_qwen4_qsa_tile_mean_idx_q.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_qsa_tile_mean_idx_q.restype = None
            lib.xengine_launch_qwen4_qsa_sort_int32_rows.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_qsa_sort_int32_rows.restype = None

        self.has_qsa_cube_idx_score_epilogue = hasattr(
            lib, "xengine_launch_qwen4_qsa_cube_idx_score_epilogue"
        )
        if self.has_qsa_cube_idx_score_epilogue:
            lib.xengine_launch_qwen4_qsa_cube_idx_score_epilogue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_qsa_cube_idx_score_epilogue.restype = None

        lib.xengine_launch_qwen4_qsa_gather_sparse_kv.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_qsa_gather_sparse_kv.restype = None

        lib.xengine_launch_qwen4_qsa_paged_gqa_fwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_qsa_paged_gqa_fwd.restype = None

        lib.xengine_launch_qwen4_qsa_paged_gqa_splitk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_qsa_paged_gqa_splitk.restype = None

        lib.xengine_launch_qwen4_qsa_sigmoid_gate_mul.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_qsa_sigmoid_gate_mul.restype = None

        lib.xengine_launch_qwen4_router_softmax_topk8_shared.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_router_softmax_topk8_shared.restype = None

        lib.xengine_launch_qwen4_batch_rollback_states.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_batch_rollback_states.restype = None

        self.has_batch_rollback_states_delta = hasattr(
            lib, "xengine_launch_qwen4_batch_rollback_states_delta"
        )
        if self.has_batch_rollback_states_delta:
            lib.xengine_launch_qwen4_batch_rollback_states_delta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.xengine_launch_qwen4_batch_rollback_states_delta.restype = None

        self.has_gdn_delta_rollback = (
            self.has_gdn_delta_recurrence_delta
            and self.has_gdn_delta_recurrence_splitv_delta
            and self.has_batch_rollback_states_delta
        )

        lib.xengine_launch_qwen4_mtp_fuse_streams.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_mtp_fuse_streams.restype = None

        lib.xengine_launch_qwen4_mtp_idx_k_tail_copy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.xengine_launch_qwen4_mtp_idx_k_tail_copy.restype = None

        if hasattr(lib, "xengine_launch_qwen4_stage_verify_rollback_mtp"):
            lib.xengine_launch_qwen4_stage_verify_rollback_mtp.argtypes = (
                [ctypes.c_void_p] * 20 + [ctypes.c_int32] * 10 + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_stage_verify_rollback_mtp.restype = None

        if hasattr(lib, "xengine_launch_qwen4_unpack_step_inputs"):
            lib.xengine_launch_qwen4_unpack_step_inputs.argtypes = (
                [ctypes.c_void_p] * 11 + [ctypes.c_int32] * 19 + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_unpack_step_inputs.restype = None

        if hasattr(lib, "xengine_launch_qwen4_stage_prefill_mtp"):
            lib.xengine_launch_qwen4_stage_prefill_mtp.argtypes = (
                [ctypes.c_void_p] * 20 + [ctypes.c_int32] * 11 + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_stage_prefill_mtp.restype = None

        if hasattr(lib, "xengine_launch_qwen4_pack_step_outputs"):
            lib.xengine_launch_qwen4_pack_step_outputs.argtypes = (
                [ctypes.c_void_p] * 5 + [ctypes.c_int32] * 4 + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_pack_step_outputs.restype = None

        if hasattr(lib, "xengine_launch_qwen4_mix_w8a8_moe"):
            lib.xengine_launch_qwen4_mix_w8a8_moe.argtypes = (
                [ctypes.c_void_p] * 31
                + [ctypes.c_int32] * 12
                + [ctypes.c_float, ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_mix_w8a8_moe.restype = None

        self.has_moe_unpermute_add_shared = hasattr(
            lib, "xengine_launch_qwen4_moe_unpermute_add_shared"
        )
        if self.has_moe_unpermute_add_shared:
            lib.xengine_launch_qwen4_moe_unpermute_add_shared.argtypes = (
                [ctypes.c_void_p] * 6 + [ctypes.c_int32] * 5 + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_moe_unpermute_add_shared.restype = None

        self.has_qsa_gather_contig_kv = hasattr(
            lib, "xengine_launch_qwen4_qsa_gather_contig_kv"
        )
        if self.has_qsa_gather_contig_kv:
            lib.xengine_launch_qwen4_qsa_gather_contig_kv.argtypes = (
                [ctypes.c_void_p] * 7 + [ctypes.c_int32] * 5 + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_qsa_gather_contig_kv.restype = None

        self.has_mix_w8a8_moe_prefill = hasattr(
            lib, "xengine_launch_qwen4_mix_w8a8_moe_prefill"
        )
        if self.has_mix_w8a8_moe_prefill:
            lib.xengine_launch_qwen4_mix_w8a8_moe_prefill.argtypes = (
                [ctypes.c_void_p] * 23 + [ctypes.c_int32] * 8 + [ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_mix_w8a8_moe_prefill.restype = None

        self.has_p2p_ar_hc_combine_rmsnorm = hasattr(
            lib, "xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm"
        )
        if self.has_p2p_ar_hc_combine_rmsnorm:
            lib.xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm.argtypes = (
                [ctypes.c_void_p] * 7
                + [ctypes.c_int32] * 4
                + [ctypes.c_float, ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm.restype = None

        self.has_p2p_rs_hc_combine_rmsnorm_mc = hasattr(
            lib, "xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc"
        )
        if self.has_p2p_rs_hc_combine_rmsnorm_mc:
            lib.xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc.argtypes = (
                [ctypes.c_void_p] * 7
                + [ctypes.c_int32] * 4
                + [ctypes.c_float, ctypes.c_void_p]
            )
            lib.xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc.restype = None

        has_tq_sym = hasattr(lib, "xengine_has_torch_npu_async_taskq")
        tq_ready = False
        if has_tq_sym:
            lib.xengine_has_torch_npu_async_taskq.argtypes = []
            lib.xengine_has_torch_npu_async_taskq.restype = ctypes.c_int32
            tq_ready = int(lib.xengine_has_torch_npu_async_taskq()) == 1
        self._async_taskq_supported = should_use_ascend_async_taskq(
            has_symbol=has_tq_sym,
            native_ready=tq_ready,
            no_aclnn=is_ascend_no_aclnn_mode(),
        )
        # Opt into async TaskQueue strictly inside eager prefill/draft scopes so captured
        # NPUGraphs and graph-replay launch() tails stay bit-for-bit identical to direct dispatch.
        self._use_async_taskq = False

    @property
    def has_async_taskq(self) -> bool:
        return self._async_taskq_supported

    @contextlib.contextmanager
    def async_taskq_context(self, dsv_ext: Any | None = None) -> Iterator[None]:
        if not self._async_taskq_supported:
            yield
            return
        prev_q4 = self._use_async_taskq
        prev_dsv = bool(getattr(dsv_ext, "_use_async_taskq", False)) if dsv_ext is not None else False
        dsv_ok = bool(getattr(dsv_ext, "_async_taskq_supported", False)) if dsv_ext is not None else False
        self._use_async_taskq = True
        if dsv_ext is not None and dsv_ok:
            dsv_ext._use_async_taskq = True
        try:
            yield
        finally:
            self._use_async_taskq = prev_q4
            if dsv_ext is not None and dsv_ok:
                dsv_ext._use_async_taskq = prev_dsv

    def _stream_ptr(self, device: torch.device) -> int:
        if self._use_async_taskq:
            return 0
        return int(torch.npu.current_stream(device).npu_stream)

    def grouped_gemma_rmsnorm(
        self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, *, eps: float = 1.0e-6
    ) -> torch.Tensor:
        hidden_size = int(x.shape[-1]) // 4 if x.ndim == 2 else int(x.shape[-1])
        self._lib.xengine_launch_qwen4_grouped_gemma_rmsnorm(
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            int(x.shape[0]),
            hidden_size,
            float(eps),
            self._stream_ptr(x.device),
        )
        return out

    def ungrouped_gemma_rmsnorm(
        self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, *, eps: float = 1.0e-6
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_ungrouped_gemma_rmsnorm(
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            int(x.shape[0]),
            int(x.shape[-1]),
            float(eps),
            self._stream_ptr(x.device),
        )
        return out

    def hc_down_act(
        self,
        down_inj: torch.Tensor,
        low_out: torch.Tensor,
        inj_out: torch.Tensor | None = None,
    ) -> None:
        self._lib.xengine_launch_qwen4_hc_down_act(
            down_inj.data_ptr(),
            low_out.data_ptr(),
            0 if inj_out is None else inj_out.data_ptr(),
            int(down_inj.shape[0]),
            int(down_inj.shape[1]),
            int(low_out.shape[-1]),
            self._stream_ptr(down_inj.device),
        )

    def hc_up_mix_mean(
        self, up: torch.Tensor, h_norm: torch.Tensor, mixed_out: torch.Tensor
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_hc_up_mix_mean(
            up.data_ptr(),
            h_norm.data_ptr(),
            mixed_out.data_ptr(),
            int(up.shape[0]),
            int(mixed_out.shape[-1]),
            self._stream_ptr(up.device),
        )
        return mixed_out

    def hc_combine_and_rmsnorm(
        self,
        hyper: torch.Tensor,
        sub_out: torch.Tensor,
        inj: torch.Tensor,
        *,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_hc_combine_and_rmsnorm(
            hyper.data_ptr(),
            sub_out.data_ptr(),
            inj.data_ptr(),
            0 if next_w is None else next_w.data_ptr(),
            0 if next_h_norm is None else next_h_norm.data_ptr(),
            int(hyper.shape[0]),
            int(sub_out.shape[-1]),
            float(eps),
            self._stream_ptr(hyper.device),
        )

    def ple_ngram_lookup(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        tok_hist: torch.Tensor,
        tok_triples: torch.Tensor,
        layer_mult: torch.Tensor,
        vocab_sizes: torch.Tensor,
        offsets: torch.Tensor,
        ngram_shard: torch.Tensor,
        out_emb: torch.Tensor,
        *,
        num_seqs: int,
        num_rows: int,
        row_start: int,
        row_end: int,
        eos_id: int,
        is_decode: bool,
        save_tok_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_ple_ngram_lookup(
            tokens.data_ptr(),
            positions.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            tok_hist.data_ptr(),
            0 if save_tok_hist is None else save_tok_hist.data_ptr(),
            tok_triples.data_ptr(),
            layer_mult.data_ptr(),
            vocab_sizes.data_ptr(),
            offsets.data_ptr(),
            ngram_shard.data_ptr(),
            out_emb.data_ptr(),
            int(num_seqs),
            int(num_rows),
            int(row_start),
            int(row_end),
            int(eos_id),
            1 if is_decode else 0,
            1 if save_tok_hist is not None else 0,
            int(out_emb.shape[-1]),
            self._stream_ptr(tokens.device),
        )
        return out_emb

    def ple_signed_sqrt_gate_norm(
        self,
        key_raw: torch.Tensor,
        val: torch.Tensor,
        hyper: torch.Tensor,
        norm_key_w: torch.Tensor,
        norm_query_w: torch.Tensor,
        norm_conv_w: torch.Tensor,
        gv_out: torch.Tensor,
        gvn_out: torch.Tensor,
        *,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_ple_signed_sqrt_gate_norm(
            key_raw.data_ptr(),
            val.data_ptr(),
            hyper.data_ptr(),
            norm_key_w.data_ptr(),
            norm_query_w.data_ptr(),
            norm_conv_w.data_ptr(),
            gv_out.data_ptr(),
            gvn_out.data_ptr(),
            int(val.shape[0]),
            int(val.shape[-1]),
            float(eps),
            self._stream_ptr(val.device),
        )

    def ple_dilated_conv1d_add(
        self,
        gv: torch.Tensor,
        gvn: torch.Tensor,
        conv_w: torch.Tensor,
        conv_state: torch.Tensor,
        hyper: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_seqs: int,
        is_decode: bool,
        save_state: torch.Tensor | None = None,
    ) -> None:
        num_rows = int(gv.shape[0])
        hc_hidden = int(conv_state.shape[-1])
        if (
            not is_decode
            and save_state is None
            and num_rows >= 32
            and num_seqs <= 512
            and hasattr(self._lib, "xengine_launch_qwen4_ple_dilated_conv1d_add_prefill")
        ):
            self._lib.xengine_launch_qwen4_ple_dilated_conv1d_add_prefill(
                gv.data_ptr(),
                gvn.data_ptr(),
                conv_w.data_ptr(),
                conv_state.data_ptr(),
                hyper.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(num_seqs),
                num_rows,
                hc_hidden,
                self._stream_ptr(gv.device),
            )
            return
        self._lib.xengine_launch_qwen4_ple_dilated_conv1d_add(
            gv.data_ptr(),
            gvn.data_ptr(),
            conv_w.data_ptr(),
            conv_state.data_ptr(),
            0 if save_state is None else save_state.data_ptr(),
            hyper.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            positions.data_ptr(),
            int(num_seqs),
            hc_hidden,
            1 if is_decode else 0,
            1 if save_state is not None else 0,
            self._stream_ptr(gv.device),
        )

    def gdn_conv1d(
        self,
        qkvzba: torch.Tensor,
        conv_w: torch.Tensor,
        conv_states: torch.Tensor,
        out: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_seqs: int,
        conv_dim: int,
        is_decode: bool,
        save_states: torch.Tensor | None = None,
        apc_conv_states: torch.Tensor | None = None,
        apc_src_rows: torch.Tensor | None = None,
        apc_dst_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_rows = int(qkvzba.shape[0])
        if (
            not is_decode
            and save_states is None
            and num_rows >= 32
            and num_seqs <= 512
        ):
            if (
                apc_conv_states is not None
                and apc_src_rows is not None
                and apc_dst_ids is not None
                and self.has_gdn_conv1d_prefill_apc
            ):
                num_apc_ckpts = int(apc_dst_ids.numel())
                self._lib.xengine_launch_qwen4_gdn_conv1d_prefill_apc(
                    qkvzba.data_ptr(),
                    conv_w.data_ptr(),
                    conv_states.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    apc_conv_states.data_ptr(),
                    apc_src_rows.data_ptr(),
                    apc_dst_ids.data_ptr(),
                    int(num_seqs),
                    num_rows,
                    num_apc_ckpts,
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    self._stream_ptr(qkvzba.device),
                )
                return out
            if hasattr(self._lib, "xengine_launch_qwen4_gdn_conv1d_prefill"):
                self._lib.xengine_launch_qwen4_gdn_conv1d_prefill(
                    qkvzba.data_ptr(),
                    conv_w.data_ptr(),
                    conv_states.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    int(num_seqs),
                    num_rows,
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    self._stream_ptr(qkvzba.device),
                )
                return out
        self._lib.xengine_launch_qwen4_gdn_conv1d(
            qkvzba.data_ptr(),
            conv_w.data_ptr(),
            conv_states.data_ptr(),
            0 if save_states is None else save_states.data_ptr(),
            out.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            positions.data_ptr(),
            int(num_seqs),
            int(conv_dim),
            int(qkvzba.shape[1]),
            1 if is_decode else 0,
            1 if save_states is not None else 0,
            self._stream_ptr(qkvzba.device),
        )
        return out

    def gdn_delta_recurrence_gated_norm(
        self,
        qkv_conv: torch.Tensor,
        qkvzba: torch.Tensor,
        ssm_states: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_seqs: int,
        n_k: int,
        n_v: int,
        conv_dim: int,
        eps: float = 1.0e-6,
        gate_is_sigmoid: bool = True,
        is_decode: bool = True,
        save_ssm_states: torch.Tensor | None = None,
        save_ssm_deltas: torch.Tensor | None = None,
        apc_ssm_states: torch.Tensor | None = None,
        apc_save_row: torch.Tensor | None = None,
        apc_save_dst: torch.Tensor | None = None,
        y_raw: torch.Tensor | None = None,
        v_splits: int = 1,
    ) -> torch.Tensor:
        if (
            apc_ssm_states is not None
            and apc_save_row is not None
            and apc_save_dst is not None
            and self.has_gdn_delta_recurrence_splitv_apc
            and y_raw is not None
            and v_splits in (2, 4, 8)
            and n_v <= 32
        ):
            if save_ssm_deltas is not None and self.has_gdn_delta_recurrence_splitv_apc_delta:
                self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm(
                    qkv_conv.data_ptr(),
                    qkvzba.data_ptr(),
                    ssm_states.data_ptr(),
                    0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                    save_ssm_deltas.data_ptr(),
                    apc_ssm_states.data_ptr(),
                    apc_save_row.data_ptr(),
                    apc_save_dst.data_ptr(),
                    a_log.data_ptr(),
                    dt_bias.data_ptr(),
                    norm_w.data_ptr(),
                    y_raw.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    int(qkv_conv.shape[0]),
                    int(num_seqs),
                    int(n_k),
                    int(n_v),
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    float(eps),
                    1 if gate_is_sigmoid else 0,
                    1 if is_decode else 0,
                    1 if save_ssm_states is not None else 0,
                    int(v_splits),
                    self._stream_ptr(qkv_conv.device),
                )
                return out
            self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm(
                qkv_conv.data_ptr(),
                qkvzba.data_ptr(),
                ssm_states.data_ptr(),
                0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                apc_ssm_states.data_ptr(),
                apc_save_row.data_ptr(),
                apc_save_dst.data_ptr(),
                a_log.data_ptr(),
                dt_bias.data_ptr(),
                norm_w.data_ptr(),
                y_raw.data_ptr(),
                out.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(qkv_conv.shape[0]),
                int(num_seqs),
                int(n_k),
                int(n_v),
                int(conv_dim),
                int(qkvzba.shape[1]),
                float(eps),
                1 if gate_is_sigmoid else 0,
                1 if is_decode else 0,
                1 if save_ssm_states is not None else 0,
                int(v_splits),
                self._stream_ptr(qkv_conv.device),
            )
            return out
        if (
            self.has_gdn_delta_recurrence_splitv
            and y_raw is not None
            and v_splits in (2, 4, 8)
            and n_v <= 32
        ):
            if save_ssm_deltas is not None and self.has_gdn_delta_recurrence_splitv_delta:
                self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm(
                    qkv_conv.data_ptr(),
                    qkvzba.data_ptr(),
                    ssm_states.data_ptr(),
                    0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                    save_ssm_deltas.data_ptr(),
                    a_log.data_ptr(),
                    dt_bias.data_ptr(),
                    norm_w.data_ptr(),
                    y_raw.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    int(qkv_conv.shape[0]),
                    int(num_seqs),
                    int(n_k),
                    int(n_v),
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    float(eps),
                    1 if gate_is_sigmoid else 0,
                    1 if is_decode else 0,
                    1 if save_ssm_states is not None else 0,
                    int(v_splits),
                    self._stream_ptr(qkv_conv.device),
                )
                return out
            self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm(
                qkv_conv.data_ptr(),
                qkvzba.data_ptr(),
                ssm_states.data_ptr(),
                0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                a_log.data_ptr(),
                dt_bias.data_ptr(),
                norm_w.data_ptr(),
                y_raw.data_ptr(),
                out.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(qkv_conv.shape[0]),
                int(num_seqs),
                int(n_k),
                int(n_v),
                int(conv_dim),
                int(qkvzba.shape[1]),
                float(eps),
                1 if gate_is_sigmoid else 0,
                1 if is_decode else 0,
                1 if save_ssm_states is not None else 0,
                int(v_splits),
                self._stream_ptr(qkv_conv.device),
            )
            return out
        if save_ssm_deltas is not None and self.has_gdn_delta_recurrence_delta:
            self._lib.xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm(
                qkv_conv.data_ptr(),
                qkvzba.data_ptr(),
                ssm_states.data_ptr(),
                0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                save_ssm_deltas.data_ptr(),
                a_log.data_ptr(),
                dt_bias.data_ptr(),
                norm_w.data_ptr(),
                out.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(num_seqs),
                int(n_k),
                int(n_v),
                int(conv_dim),
                int(qkvzba.shape[1]),
                float(eps),
                1 if gate_is_sigmoid else 0,
                1 if is_decode else 0,
                1 if save_ssm_states is not None else 0,
                self._stream_ptr(qkv_conv.device),
            )
            return out
        self._lib.xengine_launch_qwen4_gdn_delta_recurrence_gated_norm(
            qkv_conv.data_ptr(),
            qkvzba.data_ptr(),
            ssm_states.data_ptr(),
            0 if save_ssm_states is None else save_ssm_states.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            norm_w.data_ptr(),
            out.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            positions.data_ptr(),
            int(num_seqs),
            int(n_k),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(eps),
            1 if gate_is_sigmoid else 0,
            1 if is_decode else 0,
            1 if save_ssm_states is not None else 0,
            self._stream_ptr(qkv_conv.device),
        )
        return out

    def gdn_prefill_prep(
        self,
        qkv_conv: torch.Tensor,
        qkvzba: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        beta_out: torch.Tensor,
        g_out: torch.Tensor,
        *,
        n_k: int,
        n_v: int,
        conv_dim: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_prefill_prep(
            qkv_conv.data_ptr(),
            qkvzba.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            q_out.data_ptr(),
            k_out.data_ptr(),
            v_out.data_ptr(),
            beta_out.data_ptr(),
            g_out.data_ptr(),
            int(qkv_conv.shape[0]),
            int(n_k),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            self._stream_ptr(qkv_conv.device),
        )

    def gdn_wy_pack(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        q_nk_out: torch.Tensor,
        k_nk_out: torch.Tensor,
        k_beta_out: torch.Tensor,
        v_beta_out: torch.Tensor,
        k_decay_out: torch.Tensor,
        q_decay_out: torch.Tensor,
        g_cum_out: torch.Tensor,
        beta_out: torch.Tensor,
        g_last_exp_out: torch.Tensor,
        *,
        n_chunks: int,
        n_k: int,
        n_v: int,
        scale: float = 128.0**-0.5,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_pack(
            q_in.data_ptr(),
            k_in.data_ptr(),
            v_in.data_ptr(),
            beta_in.data_ptr(),
            g_in.data_ptr(),
            q_nk_out.data_ptr(),
            k_nk_out.data_ptr(),
            k_beta_out.data_ptr(),
            v_beta_out.data_ptr(),
            k_decay_out.data_ptr(),
            q_decay_out.data_ptr(),
            g_cum_out.data_ptr(),
            beta_out.data_ptr(),
            g_last_exp_out.data_ptr(),
            int(n_chunks),
            int(n_k),
            int(n_v),
            float(scale),
            self._stream_ptr(q_in.device),
        )

    def gdn_wy128_prep_schur(
        self,
        kk_in: torch.Tensor,
        qk_in: torch.Tensor,
        g_cum_in: torch.Tensor,
        beta_in: torch.Tensor,
        qk_causal_out: torch.Tensor,
        t16_even_out: torch.Tensor,
        t16_odd_out: torch.Tensor,
        neg_b16_out: torch.Tensor,
        neg_b32_out: torch.Tensor,
        neg_b64_out: torch.Tensor,
        *,
        n_chunks: int,
        n_k: int,
        n_v: int,
        scale: float = 128.0**-0.5,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_prep_schur(
            kk_in.data_ptr(),
            qk_in.data_ptr(),
            g_cum_in.data_ptr(),
            beta_in.data_ptr(),
            qk_causal_out.data_ptr(),
            t16_even_out.data_ptr(),
            t16_odd_out.data_ptr(),
            neg_b16_out.data_ptr(),
            neg_b32_out.data_ptr(),
            neg_b64_out.data_ptr(),
            int(n_chunks),
            int(n_k),
            int(n_v),
            float(scale),
            int(kk_in.stride(0)),
            self._stream_ptr(kk_in.device),
        )

    def gdn_wy128_schur_wu_cube(
        self,
        zero128: torch.Tensor,
        t16_even: torch.Tensor,
        t16_odd: torch.Tensor,
        neg_b16: torch.Tensor,
        neg_b32: torch.Tensor,
        neg_b64: torch.Tensor,
        k_beta: torch.Tensor,
        v_beta: torch.Tensor,
        w_out: torch.Tensor,
        u_out: torch.Tensor,
        *,
        num_mats: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_schur_wu_cube(
            zero128.data_ptr(),
            t16_even.data_ptr(),
            t16_odd.data_ptr(),
            neg_b16.data_ptr(),
            neg_b32.data_ptr(),
            neg_b64.data_ptr(),
            k_beta.data_ptr(),
            v_beta.data_ptr(),
            w_out.data_ptr(),
            u_out.data_ptr(),
            int(num_mats),
            self._stream_ptr(t16_even.device),
        )

    def gdn_wy128_mb_blk_reduce_cube(
        self,
        zero128: torch.Tensor,
        eye64: torch.Tensor,
        g_diag16: torch.Tensor,
        w_neg: torch.Tensor,
        u: torch.Tensor,
        k_decay: torch.Tensor,
        s_in: torch.Tensor,
        s_all: torch.Tensor,
        p_loc: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
        blk_sz: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube(
            zero128.data_ptr(),
            eye64.data_ptr(),
            g_diag16.data_ptr(),
            w_neg.data_ptr(),
            u.data_ptr(),
            k_decay.data_ptr(),
            s_in.data_ptr(),
            s_all.data_ptr(),
            p_loc.data_ptr(),
            int(n_chunks),
            int(n_v),
            int(blk_sz),
            self._stream_ptr(w_neg.device),
        )

    def gdn_wy128_blk_scan_cube(
        self,
        eye64: torch.Tensor,
        p_loc: torch.Tensor,
        s_all: torch.Tensor,
        s_in: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
        blk_sz: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_blk_scan_cube(
            eye64.data_ptr(),
            p_loc.data_ptr(),
            s_all.data_ptr(),
            s_in.data_ptr(),
            int(n_chunks),
            int(n_v),
            int(blk_sz),
            self._stream_ptr(s_all.device),
        )

    def gdn_wy128_prop_vny_cube(
        self,
        eye64: torch.Tensor,
        w_neg: torch.Tensor,
        u: torch.Tensor,
        q_decay: torch.Tensor,
        qkc: torch.Tensor,
        p_loc: torch.Tensor,
        s_all: torch.Tensor,
        y_out: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
        blk_sz: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_prop_vny_cube(
            eye64.data_ptr(),
            w_neg.data_ptr(),
            u.data_ptr(),
            q_decay.data_ptr(),
            qkc.data_ptr(),
            p_loc.data_ptr(),
            s_all.data_ptr(),
            y_out.data_ptr(),
            int(n_chunks),
            int(n_v),
            int(blk_sz),
            self._stream_ptr(w_neg.device),
        )

    def gdn_wy_pack_2x2_tril(
        self,
        l0: torch.Tensor,
        l1: torch.Tensor,
        off: torch.Tensor,
        dst_even: torch.Tensor,
        *,
        dst_odd: torch.Tensor | None = None,
        num_mats: int,
        s: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_pack_2x2_tril(
            l0.data_ptr(),
            l1.data_ptr(),
            off.data_ptr(),
            dst_even.data_ptr(),
            dst_odd.data_ptr() if dst_odd is not None else 0,
            int(num_mats),
            int(s),
            self._stream_ptr(l0.device),
        )

    def gdn_wy_unpack_add(
        self,
        y1: torch.Tensor,
        y2: torch.Tensor,
        y_out: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_unpack_add(
            y1.data_ptr(),
            y2.data_ptr(),
            y_out.data_ptr(),
            int(n_chunks),
            int(n_v),
            self._stream_ptr(y1.device),
        )

    def gdn_wy_pack_from_conv(
        self,
        qkv_conv: torch.Tensor,
        qkvzba: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q_nk_out: torch.Tensor,
        k_nk_out: torch.Tensor,
        k_beta_out: torch.Tensor,
        v_beta_out: torch.Tensor,
        k_decay_out: torch.Tensor,
        q_decay_out: torch.Tensor,
        g_cum_out: torch.Tensor,
        beta_out: torch.Tensor,
        g_last_exp_out: torch.Tensor,
        *,
        g_diag16_out: torch.Tensor | None = None,
        chunk_meta: torch.Tensor | None = None,
        valid_tokens: int,
        n_chunks: int,
        n_k: int,
        n_v: int,
        conv_dim: int,
        scale: float = 128.0**-0.5,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_pack_from_conv(
            qkv_conv.data_ptr(),
            qkvzba.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            q_nk_out.data_ptr(),
            k_nk_out.data_ptr(),
            k_beta_out.data_ptr(),
            v_beta_out.data_ptr(),
            k_decay_out.data_ptr(),
            q_decay_out.data_ptr(),
            g_cum_out.data_ptr(),
            beta_out.data_ptr(),
            g_last_exp_out.data_ptr(),
            0 if g_diag16_out is None else g_diag16_out.data_ptr(),
            0 if chunk_meta is None else chunk_meta.data_ptr(),
            int(valid_tokens),
            int(n_chunks),
            int(n_k),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(scale),
            int(q_nk_out.stride(0)),
            self._stream_ptr(qkv_conv.device),
        )

    def gdn_wy_neg_add_diag(
        self,
        m: torch.Tensor,
        g_last_exp: torch.Tensor,
        *,
        num_mats: int,
        keep_mask: torch.Tensor | None = None,
        n_v: int = 1,
    ) -> None:
        if keep_mask is not None and self.has_gdn_wy_neg_add_diag_masked:
            self._lib.xengine_launch_qwen4_gdn_wy_neg_add_diag_masked(
                m.data_ptr(),
                g_last_exp.data_ptr(),
                keep_mask.data_ptr(),
                int(num_mats),
                int(n_v),
                self._stream_ptr(m.device),
            )
            return
        self._lib.xengine_launch_qwen4_gdn_wy_neg_add_diag(
            m.data_ptr(),
            g_last_exp.data_ptr(),
            int(num_mats),
            self._stream_ptr(m.device),
        )

    def gdn_wy_unpack_add_rmsnorm_gated(
        self,
        y1: torch.Tensor,
        y2: torch.Tensor | None,
        qkvzba: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        *,
        chunk_meta: torch.Tensor | None = None,
        valid_tokens: int,
        n_chunks: int,
        n_v: int,
        conv_dim: int,
        eps: float = 1.0e-6,
        gate_is_sigmoid: bool = True,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated(
            y1.data_ptr(),
            0 if y2 is None else y2.data_ptr(),
            qkvzba.data_ptr(),
            norm_w.data_ptr(),
            out.data_ptr(),
            0 if chunk_meta is None else chunk_meta.data_ptr(),
            int(valid_tokens),
            int(n_chunks),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(eps),
            1 if gate_is_sigmoid else 0,
            self._stream_ptr(y1.device),
        )

    def gdn_rmsnorm_gated(
        self,
        y: torch.Tensor,
        qkvzba: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        *,
        n_v: int,
        conv_dim: int,
        eps: float = 1.0e-6,
        gate_is_sigmoid: bool = True,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_gdn_rmsnorm_gated(
            y.data_ptr(),
            qkvzba.data_ptr(),
            norm_w.data_ptr(),
            out.data_ptr(),
            int(y.shape[0]),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(eps),
            1 if gate_is_sigmoid else 0,
            self._stream_ptr(y.device),
        )
        return out

    def qsa_prologue(
        self,
        qkv_idx: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        idx_q_norm_w: torch.Tensor,
        idx_k_norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        q_out: torch.Tensor,
        gate_out: torch.Tensor,
        idx_q_out: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        idx_k_tails: torch.Tensor,
        idx_k_comp_cache: torch.Tensor,
        *,
        num_seqs: int,
        n_q: int,
        n_kv: int = 1,
        eps: float = 1.0e-6,
        is_decode: bool = True,
        save_idx_k_tails: torch.Tensor | None = None,
    ) -> None:
        kv_head_stride = int(k_cache[0].numel()) if (int(n_kv) > 1 and k_cache.ndim == 4) else 0
        self._lib.xengine_launch_qwen4_qsa_prologue(
            qkv_idx.data_ptr(),
            q_norm_w.data_ptr(),
            k_norm_w.data_ptr(),
            idx_q_norm_w.data_ptr(),
            idx_k_norm_w.data_ptr(),
            cos_sin.data_ptr(),
            positions.data_ptr(),
            slot_mapping.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            q_out.data_ptr(),
            gate_out.data_ptr(),
            idx_q_out.data_ptr(),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            idx_k_tails.data_ptr(),
            0 if save_idx_k_tails is None else save_idx_k_tails.data_ptr(),
            idx_k_comp_cache.data_ptr(),
            int(num_seqs),
            int(qkv_idx.shape[0]),
            int(n_q),
            int(n_kv),
            kv_head_stride,
            int(qkv_idx.shape[1]),
            float(eps),
            1 if is_decode else 0,
            1 if save_idx_k_tails is not None else 0,
            self._stream_ptr(qkv_idx.device),
        )

    def qsa_idx_score(
        self,
        idx_q: torch.Tensor,
        idx_k_comp: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        tok_to_seq: torch.Tensor,
        scores_out: torch.Tensor,
        *,
        min_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_idx_score(
            idx_q.data_ptr(),
            idx_k_comp.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            tok_to_seq.data_ptr(),
            0 if min_pos is None else min_pos.data_ptr(),
            scores_out.data_ptr(),
            int(idx_q.shape[0]),
            int(block_table.shape[1]),
            int(scores_out.shape[1]),
            0 if min_pos is None else 1,
            self._stream_ptr(idx_q.device),
        )
        return scores_out

    def qsa_tile_mean_idx_q(
        self,
        idx_q: torch.Tensor,
        tile_begs: torch.Tensor,
        tile_lens: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_tile_mean_idx_q(
            idx_q.data_ptr(),
            tile_begs.data_ptr(),
            tile_lens.data_ptr(),
            out.data_ptr(),
            int(out.shape[0]),
            self._stream_ptr(idx_q.device),
        )
        return out

    def qsa_cube_idx_score_epilogue(
        self,
        dots: torch.Tensor,
        max_pos: torch.Tensor,
        scores_out: torch.Tensor,
        *,
        min_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_cube_idx_score_epilogue(
            dots.data_ptr(),
            max_pos.data_ptr(),
            0 if min_pos is None else min_pos.data_ptr(),
            scores_out.data_ptr(),
            int(scores_out.shape[0]),
            int(scores_out.shape[1]),
            0 if min_pos is None else 1,
            self._stream_ptr(dots.device),
        )
        return scores_out

    def qsa_sort_int32_rows(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_sort_int32_rows(
            inp.data_ptr(),
            out.data_ptr(),
            int(inp.shape[0]),
            int(inp.shape[1]),
            self._stream_ptr(inp.device),
        )
        return out

    def qsa_gather_sparse_kv(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        tok_to_seq: torch.Tensor,
        sparse_blks: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
    ) -> None:
        self._lib.xengine_launch_qwen4_qsa_gather_sparse_kv(
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            tok_to_seq.data_ptr(),
            sparse_blks.data_ptr(),
            k_out.data_ptr(),
            v_out.data_ptr(),
            int(sparse_blks.shape[0]),
            int(block_table.shape[1]),
            int(sparse_blks.shape[1]),
            int(k_out.shape[1]),
            self._stream_ptr(k_cache.device),
        )

    def qsa_paged_gqa_gated(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        tok_to_seq: torch.Tensor,
        out: torch.Tensor,
        *,
        sparse_blks: torch.Tensor | None = None,
        part_o: torch.Tensor | None = None,
        part_m: torch.Tensor | None = None,
        part_l: torch.Tensor | None = None,
        num_splits: int = 1,
        sm_scale: float = 0.0625,
    ) -> torch.Tensor:
        if k_cache.ndim == 4:
            n_kv = int(k_cache.shape[0])
            g_q = int(q.shape[1]) // n_kv
            for kh in range(n_kv):
                q_sub = q[:, kh * g_q : (kh + 1) * g_q].contiguous()
                g_sub = gate[:, kh * g_q : (kh + 1) * g_q].contiguous()
                o_sub = torch.empty_like(q_sub)
                self.qsa_paged_gqa_gated(
                    q_sub,
                    g_sub,
                    k_cache[kh],
                    v_cache[kh],
                    block_table,
                    positions,
                    tok_to_seq,
                    o_sub,
                    sparse_blks=sparse_blks,
                    part_o=part_o,
                    part_m=part_m,
                    part_l=part_l,
                    num_splits=num_splits,
                    sm_scale=sm_scale,
                )
                out[:, kh * g_q : (kh + 1) * g_q].copy_(o_sub)
            return out
        num_rows = int(q.shape[0])
        hq = int(q.shape[1])
        max_pages = int(block_table.shape[1])
        max_sb = 0 if sparse_blks is None else int(sparse_blks.shape[1])
        sb_ptr = 0 if sparse_blks is None else sparse_blks.data_ptr()
        if (
            num_splits > 1
            and part_o is not None
            and part_m is not None
            and part_l is not None
            and num_rows * num_splits <= self._aiv_cores
        ):
            self._lib.xengine_launch_qwen4_qsa_paged_gqa_splitk(
                q.data_ptr(),
                gate.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                block_table.data_ptr(),
                positions.data_ptr(),
                tok_to_seq.data_ptr(),
                sb_ptr,
                part_o.data_ptr(),
                part_m.data_ptr(),
                part_l.data_ptr(),
                out.data_ptr(),
                num_rows,
                hq,
                max_pages,
                max_sb,
                int(num_splits),
                float(sm_scale),
                self._stream_ptr(q.device),
            )
            return out
        self._lib.xengine_launch_qwen4_qsa_paged_gqa_fwd(
            q.data_ptr(),
            gate.data_ptr(),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            tok_to_seq.data_ptr(),
            sb_ptr,
            out.data_ptr(),
            num_rows,
            hq,
            max_pages,
            max_sb,
            float(sm_scale),
            self._stream_ptr(q.device),
        )
        return out

    def qsa_sigmoid_gate_mul(
        self, attn_out: torch.Tensor, gate: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_sigmoid_gate_mul(
            attn_out.data_ptr(),
            gate.data_ptr(),
            out.data_ptr(),
            int(attn_out.numel()),
            self._stream_ptr(attn_out.device),
        )
        return out

    def moe_unpermute_add_shared(
        self,
        dn: torch.Tensor,
        row_idx: torch.Tensor,
        topk_w: torch.Tensor,
        out: torch.Tensor,
        *,
        shared_partial: torch.Tensor | None = None,
        shared_gate: torch.Tensor | None = None,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        if not self.has_moe_unpermute_add_shared:
            raise RuntimeError("xengine_launch_qwen4_moe_unpermute_add_shared symbol unavailable")
        hidden = int(dn.shape[1])
        rows_pad = int(out.shape[0])
        if rows_pad < int(num_tokens):
            raise ValueError(f"out rows {rows_pad} < num_tokens {num_tokens}")
        sh_ptr = int(shared_partial.data_ptr()) if shared_partial is not None else 0
        sg_ptr = (
            int(shared_gate.data_ptr())
            if (shared_partial is not None and shared_gate is not None)
            else 0
        )
        self._lib.xengine_launch_qwen4_moe_unpermute_add_shared(
            dn.data_ptr(),
            row_idx.data_ptr(),
            topk_w.data_ptr(),
            sh_ptr,
            sg_ptr,
            out.data_ptr(),
            int(num_tokens),
            rows_pad,
            int(dn.shape[0]),
            int(top_k),
            hidden,
            self._stream_ptr(dn.device),
        )
        return out

    def qsa_gather_contig_kv(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        mask_out: torch.Tensor | None = None,
        row_stride: int = 1,
    ) -> None:
        if not self.has_qsa_gather_contig_kv:
            raise RuntimeError("xengine_launch_qwen4_qsa_gather_contig_kv symbol unavailable")
        num_seqs = int(k_out.shape[0])
        max_contig_kv = int(k_out.shape[1])
        page_tok = int(k_cache.shape[1])
        if page_tok <= 0 or (max_contig_kv % page_tok) != 0:
            raise ValueError(
                f"k_out kv_cap {max_contig_kv} must be a multiple of page_tok {page_tok}"
            )
        max_contig_pages = max_contig_kv // page_tok
        mask_ptr = int(mask_out.data_ptr()) if mask_out is not None else 0
        if mask_out is not None and (max_contig_kv % 32) != 0:
            raise ValueError(f"mask_out width {max_contig_kv} must be 32-byte aligned")
        self._lib.xengine_launch_qwen4_qsa_gather_contig_kv(
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            k_out.data_ptr(),
            v_out.data_ptr(),
            mask_ptr,
            num_seqs,
            int(block_table.shape[1]),
            max_contig_pages,
            int(k_cache.shape[0]),
            int(row_stride),
            self._stream_ptr(k_cache.device),
        )

    def router_softmax_topk8_shared(
        self,
        router_shared: torch.Tensor,
        topk_w: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_gate: torch.Tensor,
        shared_act: torch.Tensor,
        *,
        num_experts: int = 256,
        top_k: int = 8,
    ) -> None:
        self._lib.xengine_launch_qwen4_router_softmax_topk8_shared(
            router_shared.data_ptr(),
            topk_w.data_ptr(),
            topk_ids.data_ptr(),
            shared_gate.data_ptr(),
            shared_act.data_ptr(),
            int(router_shared.shape[0]),
            int(num_experts),
            int(top_k),
            int(shared_act.shape[1]),
            int(router_shared.shape[1]),
            self._stream_ptr(router_shared.device),
        )

    def batch_rollback_states(
        self,
        ssm_states: torch.Tensor,
        save_ssm: torch.Tensor,
        conv_states: torch.Tensor,
        save_conv: torch.Tensor,
        idx_k_tails: torch.Tensor,
        save_idx_k: torch.Tensor,
        ple_conv: torch.Tensor,
        save_ple_conv: torch.Tensor,
        ple_hist: torch.Tensor,
        save_ple_hist: torch.Tensor,
        dst_slots: torch.Tensor,
        src_slots: torch.Tensor,
        *,
        num_rb: int,
        save_ssm_deltas: torch.Tensor | None = None,
    ) -> None:
        if num_rb <= 0:
            return
        if save_ssm_deltas is not None and self.has_batch_rollback_states_delta:
            self._lib.xengine_launch_qwen4_batch_rollback_states_delta(
                ssm_states.data_ptr(),
                save_ssm.data_ptr(),
                save_ssm_deltas.data_ptr(),
                conv_states.data_ptr(),
                save_conv.data_ptr(),
                idx_k_tails.data_ptr(),
                save_idx_k.data_ptr(),
                ple_conv.data_ptr(),
                save_ple_conv.data_ptr(),
                ple_hist.data_ptr(),
                save_ple_hist.data_ptr(),
                dst_slots.data_ptr(),
                src_slots.data_ptr(),
                int(num_rb),
                int(ssm_states.shape[0]),
                int(idx_k_tails.shape[0]),
                int(ssm_states.shape[1]),
                int(save_conv.shape[1]),
                int(save_ssm.shape[1]),
                int(ssm_states.shape[2]),
                int(conv_states.shape[3]),
                int(ple_conv.shape[-1]),
                self._stream_ptr(ssm_states.device),
            )
            return
        self._lib.xengine_launch_qwen4_batch_rollback_states(
            ssm_states.data_ptr(),
            save_ssm.data_ptr(),
            conv_states.data_ptr(),
            save_conv.data_ptr(),
            idx_k_tails.data_ptr(),
            save_idx_k.data_ptr(),
            ple_conv.data_ptr(),
            save_ple_conv.data_ptr(),
            ple_hist.data_ptr(),
            save_ple_hist.data_ptr(),
            dst_slots.data_ptr(),
            src_slots.data_ptr(),
            int(num_rb),
            int(ssm_states.shape[0]),
            int(idx_k_tails.shape[0]),
            int(ssm_states.shape[1]),
            int(save_ssm.shape[1]),
            int(ssm_states.shape[2]),
            int(conv_states.shape[3]),
            int(ple_conv.shape[-1]),
            self._stream_ptr(ssm_states.device),
        )

    def mtp_fuse_streams(
        self, fc_emb: torch.Tensor, fc_hid: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_mtp_fuse_streams(
            fc_emb.data_ptr(),
            fc_hid.data_ptr(),
            out.data_ptr(),
            int(fc_emb.shape[0]),
            int(fc_emb.shape[-1]),
            self._stream_ptr(fc_emb.device),
        )
        return out

    @property
    def has_stage_verify_rollback_mtp(self) -> bool:
        return hasattr(self._lib, "xengine_launch_qwen4_stage_verify_rollback_mtp")

    @property
    def has_packed_step_io(self) -> bool:
        return (
            hasattr(self._lib, "xengine_launch_qwen4_unpack_step_inputs")
            and hasattr(self._lib, "xengine_launch_qwen4_stage_prefill_mtp")
            and hasattr(self._lib, "xengine_launch_qwen4_pack_step_outputs")
        )

    def unpack_step_inputs(
        self,
        *,
        packed_i32: torch.Tensor,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        slots_i64: torch.Tensor,
        qsl: torch.Tensor,
        tok_to_seq: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        sample_rows: torch.Tensor,
        total_tokens: int,
        copy_rows: int,
        num_seqs: int,
        copy_seqs: int,
        active_pages: int,
        bt_pack_stride: int,
        page_block_tokens: int,
        dummy_slot: int,
        dummy_kv_page: int,
        off_pos: int,
        off_rs: int,
        off_qsl: int,
        off_sr: int,
        off_bt: int,
        num_sample_pack: int = 0,
        sample_pad_len: int = 0,
        use_dev_tok: bool = False,
        write_qsl_tts: bool = True,
        write_slots_i64: bool = False,
        host_packed_i32: torch.Tensor | None = None,
        host_pack_bytes: int = 0,
        stream_ptr: int = 0,
    ) -> None:
        flags = (
            (1 if use_dev_tok else 0)
            | (2 if write_qsl_tts else 0)
            | (4 if write_slots_i64 else 0)
        )
        s_ptr = stream_ptr if stream_ptr != 0 else self._stream_ptr(packed_i32.device)
        self._lib.xengine_launch_qwen4_unpack_step_inputs(
            host_packed_i32.data_ptr() if host_packed_i32 is not None else 0,
            packed_i32.data_ptr(),
            token_ids.data_ptr(),
            positions.data_ptr(),
            req_slots.data_ptr(),
            slots_i64.data_ptr(),
            qsl.data_ptr(),
            tok_to_seq.data_ptr(),
            block_table.data_ptr(),
            slot_mapping.data_ptr(),
            sample_rows.data_ptr(),
            int(host_pack_bytes),
            int(total_tokens),
            int(copy_rows),
            int(num_seqs),
            int(copy_seqs),
            int(active_pages),
            int(block_table.shape[1]),
            int(bt_pack_stride),
            int(page_block_tokens),
            int(dummy_slot),
            int(dummy_kv_page),
            int(off_pos),
            int(off_rs),
            int(off_qsl),
            int(off_sr),
            int(off_bt),
            int(num_sample_pack),
            int(sample_pad_len),
            int(flags),
            s_ptr,
        )

    def stage_prefill_mtp(
        self,
        *,
        out_tokens: torch.Tensor,
        runner_tokens: torch.Tensor,
        runner_positions: torch.Tensor,
        runner_req_slots: torch.Tensor,
        runner_slot_mapping: torch.Tensor,
        runner_tok_to_seq: torch.Tensor,
        runner_qsl: torch.Tensor,
        runner_bt: torch.Tensor,
        slot_last_tok: torch.Tensor,
        mtp_tokens: torch.Tensor,
        mtp_positions: torch.Tensor,
        mtp_req_slots: torch.Tensor,
        mtp_slot_mapping: torch.Tensor,
        mtp_row_seq_ids: torch.Tensor,
        mtp_qsl: torch.Tensor,
        mtp_bt: torch.Tensor,
        mtp_batch_last_rows: torch.Tensor,
        mtp_tail_req_slots: torch.Tensor,
        mtp_tail_positions: torch.Tensor,
        mtp_tail_slot_mapping: torch.Tensor,
        num_seqs: int,
        p_seq_b: int,
        total_tokens: int,
        p_rows_b: int,
        k_draft: int,
        active_pages: int,
        page_block_tokens: int,
        dummy_slot: int,
        dummy_kv_page: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_stage_prefill_mtp(
            out_tokens.data_ptr(),
            runner_tokens.data_ptr(),
            runner_positions.data_ptr(),
            runner_req_slots.data_ptr(),
            runner_slot_mapping.data_ptr(),
            runner_tok_to_seq.data_ptr(),
            runner_qsl.data_ptr(),
            runner_bt.data_ptr(),
            slot_last_tok.data_ptr(),
            mtp_tokens.data_ptr(),
            mtp_positions.data_ptr(),
            mtp_req_slots.data_ptr(),
            mtp_slot_mapping.data_ptr(),
            mtp_row_seq_ids.data_ptr(),
            mtp_qsl.data_ptr(),
            mtp_bt.data_ptr(),
            mtp_batch_last_rows.data_ptr(),
            mtp_tail_req_slots.data_ptr(),
            mtp_tail_positions.data_ptr(),
            mtp_tail_slot_mapping.data_ptr(),
            int(num_seqs),
            int(p_seq_b),
            int(total_tokens),
            int(p_rows_b),
            int(k_draft),
            int(runner_bt.shape[1]),
            int(active_pages),
            int(page_block_tokens),
            int(dummy_slot),
            int(dummy_kv_page),
            int(mtp_tail_positions.shape[1]),
            self._stream_ptr(out_tokens.device),
        )

    def pack_step_outputs(
        self,
        *,
        out_tokens: torch.Tensor,
        out_logprobs: torch.Tensor,
        draft_tokens: torch.Tensor,
        packed_out: torch.Tensor,
        num_out: int,
        num_seqs: int,
        k_draft: int,
        host_packed_out: torch.Tensor | None = None,
    ) -> None:
        self._lib.xengine_launch_qwen4_pack_step_outputs(
            out_tokens.data_ptr(),
            out_logprobs.data_ptr(),
            draft_tokens.data_ptr(),
            packed_out.data_ptr(),
            host_packed_out.data_ptr() if host_packed_out is not None else 0,
            int(num_out),
            int(num_seqs),
            int(k_draft),
            int(draft_tokens.shape[1]),
            self._stream_ptr(out_tokens.device),
        )

    def stage_verify_rollback_mtp(
        self,
        *,
        out_tokens: torch.Tensor,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        qsl: torch.Tensor,
        runner_bt: torch.Tensor,
        rb_dst: torch.Tensor,
        rb_src: torch.Tensor,
        mtp_tokens: torch.Tensor,
        mtp_positions: torch.Tensor,
        mtp_req_slots: torch.Tensor,
        mtp_slot_mapping: torch.Tensor,
        mtp_row_seq_ids: torch.Tensor,
        mtp_accept_src_rows: torch.Tensor,
        mtp_qsl: torch.Tensor,
        mtp_bt: torch.Tensor,
        mtp_batch_last_rows: torch.Tensor,
        mtp_tail_req_slots: torch.Tensor,
        mtp_tail_positions: torch.Tensor,
        mtp_tail_slot_mapping: torch.Tensor,
        num_seqs: int,
        mtp_bucket: int,
        total_verify_rows: int,
        k_draft: int,
        active_pages: int,
        page_block_tokens: int,
        dummy_slot: int,
        dummy_kv_page: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_stage_verify_rollback_mtp(
            out_tokens.data_ptr(),
            token_ids.data_ptr(),
            positions.data_ptr(),
            req_slots.data_ptr(),
            qsl.data_ptr(),
            runner_bt.data_ptr(),
            rb_dst.data_ptr(),
            rb_src.data_ptr(),
            mtp_tokens.data_ptr(),
            mtp_positions.data_ptr(),
            mtp_req_slots.data_ptr(),
            mtp_slot_mapping.data_ptr(),
            mtp_row_seq_ids.data_ptr(),
            mtp_accept_src_rows.data_ptr(),
            mtp_qsl.data_ptr(),
            mtp_bt.data_ptr(),
            mtp_batch_last_rows.data_ptr(),
            mtp_tail_req_slots.data_ptr(),
            mtp_tail_positions.data_ptr(),
            mtp_tail_slot_mapping.data_ptr(),
            int(num_seqs),
            int(mtp_bucket),
            int(total_verify_rows),
            int(k_draft),
            int(runner_bt.shape[1]),
            int(active_pages),
            int(page_block_tokens),
            int(dummy_slot),
            int(dummy_kv_page),
            int(mtp_tail_positions.shape[1]),
            self._stream_ptr(out_tokens.device),
        )

    def mtp_idx_k_tail_copy(
        self,
        tails: torch.Tensor,
        saved: torch.Tensor,
        req_slots: torch.Tensor,
        *,
        num_seqs: int,
        restore: bool,
    ) -> None:
        self._lib.xengine_launch_qwen4_mtp_idx_k_tail_copy(
            tails.data_ptr(),
            saved.data_ptr(),
            req_slots.data_ptr(),
            int(num_seqs),
            1 if restore else 0,
            self._stream_ptr(tails.device),
        )

    def p2p_ar_hc_combine_rmsnorm(
        self,
        local_in: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        hyper: torch.Tensor,
        inj: torch.Tensor,
        *,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        rank: int,
        world_size: int,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm(
            local_in.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            hyper.data_ptr(),
            inj.data_ptr(),
            0 if next_w is None else next_w.data_ptr(),
            0 if next_h_norm is None else next_h_norm.data_ptr(),
            int(local_in.shape[0]),
            int(local_in.shape[1]),
            int(rank),
            int(world_size),
            float(eps),
            self._stream_ptr(local_in.device),
        )

    def p2p_rs_hc_combine_rmsnorm_mc(
        self,
        local_in: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        hyper: torch.Tensor,
        inj: torch.Tensor,
        *,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        rank: int,
        world_size: int,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc(
            local_in.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            hyper.data_ptr(),
            inj.data_ptr(),
            0 if next_w is None else next_w.data_ptr(),
            0 if next_h_norm is None else next_h_norm.data_ptr(),
            int(hyper.shape[0]),
            int(local_in.shape[1]),
            int(rank),
            int(world_size),
            float(eps),
            self._stream_ptr(local_in.device),
        )

    def has_mix_w8a8_moe(self) -> bool:
        return hasattr(self._lib, "xengine_launch_qwen4_mix_w8a8_moe")

    def mix_w8a8_moe(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13_nz: torch.Tensor,
        w13_sc: torch.Tensor,
        w2_nz: torch.Tensor,
        w2_sc: torch.Tensor,
        ws: Qwen4MixMoeWorkspace,
        out: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int = 8,
        shared_partial: torch.Tensor | None = None,
        shared_gate: torch.Tensor | None = None,
        peer_ptrs: torch.Tensor | None = None,
        epoch: torch.Tensor | None = None,
        use_mc_p2p: bool = False,
        hyper: torch.Tensor | None = None,
        inj: torch.Tensor | None = None,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        eps: float = 1.0e-6,
    ) -> torch.Tensor:
        has_shared = 1 if (shared_partial is not None and shared_gate is not None) else 0
        slot_cap = (32 if use_mc_p2p else 8) * 1024 * 1024
        do_p2p = (
            1
            if (
                peer_ptrs is not None
                and epoch is not None
                and world_size > 1
                and world_size * int(x.numel()) * 2 <= slot_cap
            )
            else 0
        )
        fuse_hc = do_p2p and hyper is not None and inj is not None
        rows_t = int(x.shape[0])
        hidden_h = int(x.shape[1])
        inter_i = int(w2_nz.shape[2]) * int(w2_nz.shape[5]) * 32
        from xengine_worker.models._qwen4_common import should_use_qwen4_mix_moe_prefill

        if should_use_qwen4_mix_moe_prefill(
            rows=rows_t,
            hidden_size=hidden_h,
            inter_size=inter_i,
            do_p2p_ar=bool(do_p2p),
            has_prefill_kernel=self.has_mix_w8a8_moe_prefill,
        ):
            self._lib.xengine_launch_qwen4_mix_w8a8_moe_prefill(
                x.data_ptr(),
                topk_ids.data_ptr(),
                topk_w.data_ptr(),
                shared_partial.data_ptr() if has_shared and shared_partial is not None else 0,
                shared_gate.data_ptr() if has_shared and shared_gate is not None else 0,
                w13_nz.data_ptr(),
                w13_sc.data_ptr(),
                w2_nz.data_ptr(),
                w2_sc.data_ptr(),
                ws.x_i8.data_ptr(),
                ws.x_sc.data_ptr(),
                ws.slot_eid.data_ptr(),
                ws.slot_cnt.data_ptr(),
                ws.slot_xsc.data_ptr(),
                ws.tok_map.data_ptr(),
                ws.num_act.data_ptr(),
                ws.route_ws.data_ptr(),
                ws.a13_zz.data_ptr(),
                ws.c13_i32.data_ptr(),
                ws.a2_zz.data_ptr(),
                ws.a2_sc.data_ptr(),
                ws.c2_i32.data_ptr(),
                out.data_ptr(),
                rows_t,
                hidden_h,
                inter_i,
                int(e_lo),
                int(e_loc),
                int(top_k),
                int(ws.max_slots),
                has_shared,
                self._stream_ptr(x.device),
            )
            return out
        self._lib.xengine_launch_qwen4_mix_w8a8_moe(
            x.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            shared_partial.data_ptr() if has_shared and shared_partial is not None else 0,
            shared_gate.data_ptr() if has_shared and shared_gate is not None else 0,
            w13_nz.data_ptr(),
            w13_sc.data_ptr(),
            w2_nz.data_ptr(),
            w2_sc.data_ptr(),
            peer_ptrs.data_ptr() if do_p2p and peer_ptrs is not None else 0,
            epoch.data_ptr() if do_p2p and epoch is not None else 0,
            ws.x_i8.data_ptr(),
            ws.x_sc.data_ptr(),
            ws.slot_eid.data_ptr(),
            ws.slot_cnt.data_ptr(),
            ws.slot_tok.data_ptr(),
            ws.slot_xsc.data_ptr(),
            ws.tok_map.data_ptr(),
            ws.num_act.data_ptr(),
            ws.route_ws.data_ptr(),
            ws.a13_zz.data_ptr(),
            ws.c13_i32.data_ptr(),
            ws.a2_zz.data_ptr(),
            ws.a2_sc.data_ptr(),
            ws.c2_i32.data_ptr(),
            ws.y_local.data_ptr(),
            out.data_ptr(),
            hyper.data_ptr() if fuse_hc and hyper is not None else 0,
            inj.data_ptr() if fuse_hc and inj is not None else 0,
            next_w.data_ptr() if fuse_hc and next_w is not None else 0,
            next_h_norm.data_ptr() if fuse_hc and next_h_norm is not None else 0,
            int(x.shape[0]),
            int(x.shape[1]),
            int(w2_nz.shape[2]) * int(w2_nz.shape[5]) * 32,
            int(rank),
            int(world_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(ws.max_slots),
            has_shared,
            do_p2p,
            1 if (do_p2p and use_mc_p2p) else 0,
            float(eps),
            self._stream_ptr(x.device),
        )
        return out


class Qwen4MixMoeWorkspace:
    """Pre-allocated static NPU workspace for `qwen4_mix_w8a8_moe` (reused across all layers)."""

    def __init__(
        self,
        *,
        max_tokens: int = 256,
        hidden_size: int = 2048,
        inter_size: int = 512,
        max_slots: int = 768,
        device: torch.device,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.max_slots = max(int(max_slots), 768)
        eff_slots = self.max_slots
        self.x_i8 = torch.empty((max_tokens, hidden_size), dtype=torch.int8, device=device)
        self.x_sc = torch.empty((max_tokens,), dtype=torch.float32, device=device)
        self.slot_eid = torch.empty((2 * eff_slots,), dtype=torch.int32, device=device)
        self.slot_cnt = torch.empty((eff_slots,), dtype=torch.int32, device=device)
        self.slot_tok = torch.empty((eff_slots, 16), dtype=torch.int32, device=device)
        self.slot_xsc = torch.empty((eff_slots, 16), dtype=torch.float32, device=device)
        self.tok_map = torch.empty((max_tokens, 16), dtype=torch.int32, device=device)
        self.num_act = torch.empty((8,), dtype=torch.int32, device=device)
        self.route_ws = torch.empty((256 + 128 * 1024,), dtype=torch.int32, device=device)
        self.a13_zz = torch.empty((eff_slots, 16, hidden_size), dtype=torch.int8, device=device)
        self.c13_i32 = torch.empty((eff_slots, 2 * inter_size, 16), dtype=torch.int32, device=device)
        self.a2_zz = torch.empty((eff_slots, 16, inter_size), dtype=torch.int8, device=device)
        self.a2_sc = torch.empty((eff_slots, 16), dtype=torch.float32, device=device)
        self.c2_i32 = torch.empty((eff_slots, hidden_size, 16), dtype=torch.int32, device=device)
        self.y_local = torch.empty((max_tokens, hidden_size), dtype=torch.bfloat16, device=device)


def quant_pack_qwen4_w8a8_nz(
    w_e_n_k: torch.Tensor,
    *,
    return_gmm: bool = False,
    gmm_only: bool = False,
    use_nz: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Per-output-channel symmetric INT8 quantization + optional 64 KB direct-L0A zZ fractal packing.

    When `return_gmm=True`, also returns `(w_gmm_i8, sc_bf16)` in `[E, K, N]` FRACTAL_NZ layout
    for single-launch CANN W8A8 Cube `npu_grouped_matmul`. When `gmm_only=True`, skips MIX zZ
    packing and returns `(sc_f32, w_gmm_i8, sc_bf16)` directly (supports arbitrary K such as I=640).
    """
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import pack_cube_w8a8_nz

    wf = w_e_n_k.float()
    sc = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) / 127.0
    q = torch.round(wf / sc).clamp(-127.0, 127.0).to(torch.int8)
    sc_f32 = sc.squeeze(-1).contiguous()
    if gmm_only:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return sc_f32, w_gmm_i8, sc_bf16
    w_mix_nz = pack_cube_w8a8_nz(q)
    if return_gmm:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return w_mix_nz, sc_f32, w_gmm_i8, sc_bf16
    return w_mix_nz, sc_f32


def pack_qwen4_prequant_w8a8_nz(
    q_e_n_k_i8: torch.Tensor,
    sc_e_n_f32: torch.Tensor,
    *,
    return_gmm: bool = False,
    gmm_only: bool = False,
    use_nz: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Pack pre-quantized per-output-channel symmetric INT8 weights `[E, N, K]` + FP32 scales `[E, N]`.

    Preserves ModelSlim `W8A8_DYNAMIC` quantized integer values and per-channel scales directly
    without dequantize+requantize precision loss.
    """
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import pack_cube_w8a8_nz

    q = q_e_n_k_i8.to(torch.int8).contiguous()
    sc_f32 = sc_e_n_f32.to(torch.float32)
    if sc_f32.ndim == 3 and sc_f32.shape[-1] == 1:
        sc_f32 = sc_f32.squeeze(-1)
    sc_f32 = sc_f32.contiguous()
    if gmm_only:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return sc_f32, w_gmm_i8, sc_bf16
    w_mix_nz = pack_cube_w8a8_nz(q)
    if return_gmm:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return w_mix_nz, sc_f32, w_gmm_i8, sc_bf16
    return w_mix_nz, sc_f32


def get_qwen4_ascend_ops(
    *, force_rebuild: bool = False, aot_ops_lib: str = ""
) -> Qwen4AscendOps:
    """Return the singleton `Qwen4AscendOps` bound to `libxengine_ascend_ops.so`."""
    global _QWEN4_OPS_BRIDGE, _QWEN4_OPS_AOT_PATH
    if _QWEN4_OPS_BRIDGE is not None and not force_rebuild:
        if not aot_ops_lib or str(aot_ops_lib) == _QWEN4_OPS_AOT_PATH:
            return _QWEN4_OPS_BRIDGE
    ext = get_ascend_ops_extension(force_rebuild=force_rebuild, aot_ops_lib=aot_ops_lib)
    if ext is None:
        raise RuntimeError(
            "Failed to build/load libxengine_ascend_ops.so for Qwen4AscendStepRunner"
        )
    if not aot_ops_lib and not hasattr(ext._lib, "xengine_launch_qwen4_gdn_conv1d_prefill"):
        ext = get_ascend_ops_extension(force_rebuild=True)
        if ext is None or not hasattr(ext._lib, "xengine_launch_qwen4_qsa_gather_sparse_kv"):
            raise RuntimeError(
                "libxengine_ascend_ops.so is missing Qwen4 symbols even after rebuild"
            )
    _QWEN4_OPS_BRIDGE = Qwen4AscendOps(ext._lib)
    _QWEN4_OPS_AOT_PATH = str(aot_ops_lib)
    return _QWEN4_OPS_BRIDGE


_IS_ASCEND_950_CACHE: bool | None = None


def _is_ascend_950() -> bool:
    global _IS_ASCEND_950_CACHE
    if _IS_ASCEND_950_CACHE is None:
        from xengine_worker.kernels_ascend.dsv41_ascend_ops import _detect_soc_version

        _IS_ASCEND_950_CACHE = _detect_soc_version().startswith("Ascend950")
    return _IS_ASCEND_950_CACHE


def _qwen4_moe_unpermute_safe(
    dn: torch.Tensor,
    row_idx: torch.Tensor,
    topk_w: torch.Tensor,
    zero_row: torch.Tensor,
    *,
    num_tokens: int,
    top_k: int,
    ops: Qwen4AscendOps | None = None,
    shared_partial: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted MoE token unpermute (+ optional shared add) immune to Ascend 950PR `-1` NaNs."""
    hidden = int(dn.shape[1])
    if (
        ops is not None
        and getattr(ops, "has_moe_unpermute_add_shared", False)
        and dn.dtype == torch.bfloat16
        and dn.is_contiguous()
        and row_idx.dtype == torch.int32
        and row_idx.is_contiguous()
        and topk_w.dtype == torch.float32
        and topk_w.is_contiguous()
        and (hidden % 16) == 0
        and 0 < int(top_k) <= 64
        and (
            shared_partial is None
            or (shared_partial.dtype == torch.bfloat16 and shared_partial.is_contiguous())
        )
        and (
            shared_gate is None
            or (shared_gate.dtype == torch.bfloat16 and shared_gate.is_contiguous())
        )
        and (
            out is None
            or (
                out.dtype == torch.bfloat16
                and out.is_contiguous()
                and int(out.shape[0]) >= int(num_tokens)
                and int(out.shape[1]) == hidden
            )
        )
    ):
        dst = (
            out
            if out is not None
            else torch.empty((num_tokens, hidden), dtype=dn.dtype, device=dn.device)
        )
        return ops.moe_unpermute_add_shared(
            dn,
            row_idx,
            topk_w,
            dst,
            shared_partial=shared_partial,
            shared_gate=shared_gate,
            num_tokens=num_tokens,
            top_k=top_k,
        )

    import torch_npu

    dn_pad = torch.cat([dn, zero_row], dim=0)
    safe_idx = torch.where(row_idx >= 0, row_idx, dn.shape[0])
    if not _is_ascend_950():
        routed = torch_npu.npu_moe_token_unpermute(
            dn_pad, safe_idx, probs=topk_w.to(torch.bfloat16)
        )
    else:
        # On Ascend 950PR (`dav_3510`), `npu_moe_token_unpermute` produces NaN when
        # multiple `-1` sentinels alias `zero_row` at small batch sizes (e.g. decode M=1..4).
        y_sel = dn_pad.index_select(0, safe_idx.to(torch.int64)).view(num_tokens, top_k, hidden)
        if num_tokens >= 64:
            routed = torch.bmm(topk_w.to(dn.dtype).unsqueeze(1), y_sel).squeeze(1)
        else:
            routed = (y_sel.float() * topk_w.float().unsqueeze(-1)).sum(dim=1).to(dn.dtype)
    if shared_partial is not None:
        if shared_gate is not None:
            routed = routed + shared_partial * shared_gate
        else:
            routed = routed + shared_partial
    return routed


def qwen4_moe_w8a8_grouped_matmul(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    w13_i8: torch.Tensor,
    w13_sc_bf16: torch.Tensor,
    w13_sc_f32: torch.Tensor | None,
    w2_i8: torch.Tensor,
    w2_sc_bf16: torch.Tensor,
    zero_row: torch.Tensor,
    *,
    num_experts: int,
    e_lo: int,
    e_hi: int,
    ops: Qwen4AscendOps | None = None,
    shared_partial: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch W8A8 Cube MoE via CANN grouped matmul + fused Ascend C unpermute."""
    import torch_npu

    num_tokens = int(x.shape[0])
    top_k = int(topk_ids.shape[1])
    x_i8, row_idx, group_list, x_sc = torch_npu.npu_moe_init_routing_v2(
        x,
        topk_ids,
        active_num=num_tokens * top_k,
        expert_capacity=0,
        expert_num=num_experts,
        drop_pad_mode=0,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        quant_mode=1,
        active_expert_range=[e_lo, e_hi],
        row_idx_type=0,
    )
    use_swiq = (
        w13_sc_f32 is not None
        and hasattr(torch_npu, "npu_grouped_matmul_swiglu_quant")
        and (
            not hasattr(torch_npu, "get_npu_format")
            or int(torch_npu.get_npu_format(w13_i8)) == 29
        )
    )
    if use_swiq:
        act_i8, act_sc, _ = torch_npu.npu_grouped_matmul_swiglu_quant(
            x_i8,
            w13_i8,
            group_list,
            w13_sc_f32,
            x_sc,
        )
    else:
        gu = torch_npu.npu_grouped_matmul(
            [x_i8],
            [w13_i8],
            scale=[w13_sc_bf16],
            per_token_scale=[x_sc],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=0,
            output_dtype=torch.bfloat16,
        )[0]
        act = torch_npu.npu_swiglu(gu, dim=-1)
        from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_dynamic_quant_i8

        act_i8, act_sc = dense_dynamic_quant_i8(act)
    dn = torch_npu.npu_grouped_matmul(
        [act_i8],
        [w2_i8],
        scale=[w2_sc_bf16],
        per_token_scale=[act_sc],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
        output_dtype=torch.bfloat16,
    )[0]
    return _qwen4_moe_unpermute_safe(
        dn,
        row_idx,
        topk_w,
        zero_row,
        num_tokens=num_tokens,
        top_k=top_k,
        ops=ops,
        shared_partial=shared_partial,
        shared_gate=shared_gate,
        out=out,
    )


def qwen4_moe_bf16_grouped_matmul(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    zero_row: torch.Tensor,
    *,
    num_experts: int,
    e_lo: int,
    e_hi: int,
    ops: Qwen4AscendOps | None = None,
    shared_partial: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-AllToAll EP BF16 MoE using CANN `npu_moe_init_routing_v2` + `npu_grouped_matmul`."""
    import torch_npu

    num_tokens = int(x.shape[0])
    top_k = int(topk_ids.shape[1])
    exp_x, row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
        x,
        topk_ids,
        active_num=num_tokens * top_k,
        expert_num=num_experts,
        drop_pad_mode=0,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        quant_mode=-1,
        active_expert_range=[e_lo, e_hi],
        row_idx_type=0,
    )
    gu = torch_npu.npu_grouped_matmul(
        [exp_x],
        [w_gate_up],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
    )[0]
    act = torch_npu.npu_swiglu(gu, dim=-1)
    dn = torch_npu.npu_grouped_matmul(
        [act],
        [w_down],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
    )[0]
    return _qwen4_moe_unpermute_safe(
        dn,
        row_idx,
        topk_w,
        zero_row,
        num_tokens=num_tokens,
        top_k=top_k,
        ops=ops,
        shared_partial=shared_partial,
        shared_gate=shared_gate,
        out=out,
    )


def select_qwen4_wy_cube_scan_blk_sz(n_chunks: int) -> int:
    """Choose super-block size for 2-level Pure-AIC Cube WY-128 prefix scan."""
    nc = int(n_chunks)
    if nc >= 4 and (nc % 4) == 0:
        return 4
    if nc >= 2 and (nc % 2) == 0:
        return 2
    return 1


class Qwen4ApcGdnGraphCache:
    """Stateless multi-segment NPUGraph cache for APC chunked GDN prefill.

    When Ascend C WY Schur kernels are available and `node_tokens == 128`, captures
    Chunk-128 Block-16 Schur + Absorbed-S0 Pruned-M Hillis-Steele Parallel Prefix Scan WY
    Cube+AIV NPUGraphs for all `K in (32, 24, 16, 8, 4, 2, 1)` with fused conv-to-WY
    zero-padded packing, aliased scan/state workspaces, BF16 checkpoint emission, and fused
    WY unpack+gated RMSNorm.
    """

    def __init__(
        self,
        *,
        n_k: int,
        n_v: int,
        device: torch.device,
        node_tokens: int = 128,
        seg_counts: tuple[int, ...] = (32, 24, 16, 8, 4, 2, 1),
        ops: Qwen4AscendOps | None = None,
        allow_cube_wy: bool = True,
        enable_batched_multi_seq: bool = False,
        short_scan_limit: int = 8,
    ) -> None:
        self.n_k = int(n_k)
        self.n_v = int(n_v)
        self.device = device
        self.node_tokens = int(node_tokens)
        self.seg_counts = tuple(sorted((int(k) for k in seg_counts if int(k) > 0), reverse=True))
        self._ops = ops
        self.use_wy_graphs = bool(
            ops is not None
            and getattr(ops, "has_gdn_wy_kernels", False)
            and self.node_tokens == 128
            and self.n_k > 0
            and self.n_v > 0
            and (self.n_v % self.n_k) == 0
            and self.n_v <= 32
        )
        self.use_wy_fused_io = bool(
            self.use_wy_graphs
            and ops is not None
            and getattr(ops, "has_gdn_wy_fused_kernels", False)
        )
        self.use_wy_cube_schur_wu = bool(
            allow_cube_wy
            and self.use_wy_fused_io
            and ops is not None
            and getattr(ops, "has_gdn_wy_cube_schur_wu", False)
        )
        self.use_wy_cube_scan = bool(
            allow_cube_wy
            and self.use_wy_cube_schur_wu
            and ops is not None
            and getattr(ops, "has_gdn_wy_cube_scan", False)
        )
        self.enable_batched_multi_seq = bool(
            enable_batched_multi_seq and self.use_wy_fused_io and not self.use_wy_cube_scan
        )
        self.short_scan_limit = int(short_scan_limit)
        max_k = self.seg_counts[0] if self.seg_counts else 1
        max_tok = max_k * self.node_tokens
        self.s_in_buf = torch.zeros((1, self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
        self.len_seg_t = torch.tensor([self.node_tokens], dtype=torch.int32, device=device)
        self.wy_k_set: set[int] = set()
        self.wy_chunk_keep_mask: torch.Tensor | None = None
        if self.use_wy_graphs:
            max_chunks = max_k
            bnk_max = max_chunks * self.n_k
            bnv_max = max_chunks * self.n_v
            # Keep every BMM input 100% contiguous (CANN aclnnBmm inserts hidden contiguous
            # copies on strided batch views, adding +0.56..0.88 ms/36L).
            self.wy_zero128 = torch.zeros((128, 128), dtype=torch.bfloat16, device=device)
            self.wy_eye64 = (
                torch.eye(64, dtype=torch.bfloat16, device=device)
                if self.use_wy_cube_scan
                else None
            )
            self.wy_g_diag16 = (
                torch.zeros((bnv_max, 16, 16), dtype=torch.bfloat16, device=device)
                if self.use_wy_cube_scan
                else None
            )
            if self.enable_batched_multi_seq:
                self.wy_chunk_keep_mask = torch.ones(
                    (max_chunks, 1, 1, 1), dtype=torch.bfloat16, device=device
                )
            if self.use_wy_fused_io:
                # Contiguous wy_k_nk + contiguous stacked [k_nk; q_nk] fuses kk+qk into 1 BMM
                # (0.321 ms vs 0.860 ms) with zero strided BMM inputs.
                self.wy_kq_nk = torch.empty((bnk_max, 256, 128), dtype=torch.bfloat16, device=device)
                self.wy_q_nk = self.wy_kq_nk[:, 128:, :]
                self.wy_k_nk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_kkqk = torch.empty((bnk_max, 256, 128), dtype=torch.bfloat16, device=device)
                self.wy_kk = self.wy_kkqk[:, :128, :]
                self.wy_qk = self.wy_kkqk[:, 128:, :]
            else:
                self.wy_kq_nk = None
                self.wy_kkqk = None
                self.wy_q_nk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_k_nk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_kk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_qk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_q_decay = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_w = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_y1 = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_k_beta = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_v_beta = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_k_decay = torch.empty((max_chunks, self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_g_cum = torch.empty((max_chunks, self.n_v, 128), dtype=torch.float32, device=device)
            self.wy_beta = torch.empty((max_chunks, self.n_v, 128), dtype=torch.float32, device=device)
            self.wy_g_last_exp = torch.empty((max_chunks, self.n_v, 1, 1), dtype=torch.bfloat16, device=device)
            self.wy_qkc = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            # Block-16 -> 32 -> 64 -> 128 Schur complement buffers
            self.wy_t16_even = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
            self.wy_t16_odd = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
            self.wy_nb16 = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
            self.wy_nb32 = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
            self.wy_nb64 = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
            if not self.use_wy_cube_schur_wu:
                self.wy_tmp16 = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
                self.wy_off16 = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
                self.wy_t32_even = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_t32_odd = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_tmp32 = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_off32 = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_t64_even = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
                self.wy_t64_odd = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
                self.wy_tmp64 = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
                self.wy_off64 = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
            self.wy_t128 = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_u = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            # Single contiguous state buffer [S_0, S_1, ..., S_{max_chunks}] so
            # wy_s_chunks = [S_0..S_{nc-1}] and wy_s_out_bf16 = [S_1..S_{nc}] alias zero-copy.
            self.wy_s_all = torch.empty(
                (max_chunks + 1, self.n_v, 128, 128), dtype=torch.bfloat16, device=device
            )
            self.wy_s_chunks = self.wy_s_all[:max_chunks]
            self.wy_s_out_bf16 = self.wy_s_all[1:]
            self.s_out_buf = self.wy_s_out_bf16
            if not self.use_wy_cube_scan:
                self.wy_vn = torch.empty((max_chunks, self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_tmp_vn = torch.empty((self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_tmp_ds = torch.empty((self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_y2 = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            else:
                self.wy_vn = None
                self.wy_tmp_vn = None
                self.wy_tmp_ds = None
                self.wy_y2 = None
            self.wy_eye = (
                torch.eye(128, dtype=torch.bfloat16, device=device)
                .view(1, 1, 128, 128)
                .expand(max_chunks, self.n_v, 128, 128)
                .contiguous()
                if not self.use_wy_fused_io
                else None
            )
            self.y_out_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.q_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.k_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.v_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.beta_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.g_buf = torch.empty((0,), dtype=torch.float32, device=device)
        else:
            self.y_out_buf = torch.empty((max_tok, self.n_v, 128), dtype=torch.bfloat16, device=device)
            self.s_out_buf = torch.empty((max_k, self.n_v, 128, 128), dtype=torch.float32, device=device)
            self.q_buf = torch.empty((max_tok, self.n_k, 128), dtype=torch.bfloat16, device=device)
            self.k_buf = torch.empty((max_tok, self.n_k, 128), dtype=torch.bfloat16, device=device)
            self.v_buf = torch.empty((max_tok, self.n_v, 128), dtype=torch.bfloat16, device=device)
            self.beta_buf = torch.empty((max_tok, self.n_v), dtype=torch.bfloat16, device=device)
            self.g_buf = torch.empty((max_tok, self.n_v), dtype=torch.float32, device=device)
        self.graphs: dict[int, Any] = {}
        self.short_scan_graphs: dict[tuple[int, int], Any] = {}

    def clear(self) -> None:
        self.graphs.clear()
        self.short_scan_graphs.clear()
        self.wy_k_set.clear()

    def get_wy_graph(self, graph_k: int, max_seq_chunks: int) -> Any:
        if (
            self.short_scan_limit > 0
            and max_seq_chunks <= self.short_scan_limit
            and (graph_k, self.short_scan_limit) in self.short_scan_graphs
        ):
            return self.short_scan_graphs[(graph_k, self.short_scan_limit)]
        return self.graphs[graph_k]

    def capture(self, *, graph_pool: Any = None) -> None:
        import torch_npu

        self.graphs.clear()
        self.short_scan_graphs.clear()
        self.wy_k_set.clear()
        nt = self.node_tokens
        scale = 128.0**-0.5

        self.s_in_buf.zero_()

        wy_ops: Qwen4AscendOps | None = None
        if self.use_wy_graphs:
            assert self._ops is not None
            wy_ops = self._ops
            if self.wy_kq_nk is not None:
                self.wy_kq_nk.zero_()
            else:
                self.wy_q_nk.zero_()
            self.wy_k_nk.zero_()
            self.wy_k_beta.zero_()
            self.wy_v_beta.zero_()
            self.wy_k_decay.zero_()
            self.wy_q_decay.zero_()
            self.wy_g_cum.zero_()
            self.wy_beta.zero_()
            self.wy_g_last_exp.fill_(1.0)
            if self.wy_chunk_keep_mask is not None:
                self.wy_chunk_keep_mask.fill_(1.0)
            if self.wy_g_diag16 is not None:
                self.wy_g_diag16.copy_(
                    torch.eye(16, dtype=torch.bfloat16, device=self.device)
                    .unsqueeze(0)
                    .expand_as(self.wy_g_diag16)
                )
        else:
            self.q_buf.zero_()
            self.k_buf.zero_()
            self.v_buf.zero_()
            self.beta_buf.zero_()
            self.g_buf.zero_()

        for kseg in self.seg_counts:
            if self.use_wy_graphs:
                assert wy_ops is not None

                def _make_wy_body(
                    _k: int = kseg,
                    _scan_lim: int = kseg,
                    _ops: Qwen4AscendOps = wy_ops,
                ) -> Callable[[], None]:
                    def _wy_body() -> None:
                        nc = _k
                        scan_lim = min(nc, _scan_lim)
                        bnk = nc * self.n_k
                        bnv = nc * self.n_v
                        q_nk = self.wy_q_nk[:bnk]
                        k_nk = self.wy_k_nk[:bnk]
                        kk = self.wy_kk[:bnk]
                        qk = self.wy_qk[:bnk]
                        if self.wy_kq_nk is not None and self.wy_kkqk is not None:
                            torch.bmm(
                                self.wy_kq_nk[:bnk],
                                k_nk.transpose(1, 2),
                                out=self.wy_kkqk[:bnk],
                            )
                        else:
                            torch.bmm(k_nk, k_nk.transpose(1, 2), out=kk)
                            torch.bmm(q_nk, k_nk.transpose(1, 2), out=qk)
                        _ops.gdn_wy128_prep_schur(
                            kk,
                            qk,
                            self.wy_g_cum[:nc],
                            self.wy_beta[:nc],
                            self.wy_qkc[:bnv],
                            self.wy_t16_even[: bnv * 4],
                            self.wy_t16_odd[: bnv * 4],
                            self.wy_nb16[: bnv * 4],
                            self.wy_nb32[: bnv * 2],
                            self.wy_nb64[:bnv],
                            n_chunks=nc,
                            n_k=self.n_k,
                            n_v=self.n_v,
                            scale=scale,
                        )
                        if self.use_wy_cube_schur_wu:
                            # Single pure-AIC Cube kernel fuses Schur 16->32->64->128 + W & U
                            # in L1 FRACTAL_NZ (11 launches -> 1 launch, zero GM intermediates).
                            _ops.gdn_wy128_schur_wu_cube(
                                self.wy_zero128,
                                self.wy_t16_even[: bnv * 4],
                                self.wy_t16_odd[: bnv * 4],
                                self.wy_nb16[: bnv * 4],
                                self.wy_nb32[: bnv * 2],
                                self.wy_nb64[:bnv],
                                self.wy_k_beta[:bnv],
                                self.wy_v_beta[:bnv],
                                self.wy_w[:bnv],
                                self.wy_u[:bnv],
                                num_mats=bnv,
                            )
                        else:
                            # Schur merge 16 -> 32 -> 64 -> 128
                            m16 = bnv * 4
                            torch.bmm(
                                self.wy_nb16[:m16], self.wy_t16_even[:m16], out=self.wy_tmp16[:m16]
                            )
                            torch.bmm(
                                self.wy_t16_odd[:m16], self.wy_tmp16[:m16], out=self.wy_off16[:m16]
                            )
                            m32 = bnv * 2
                            _ops.gdn_wy_pack_2x2_tril(
                                self.wy_t16_even[:m16],
                                self.wy_t16_odd[:m16],
                                self.wy_off16[:m16],
                                self.wy_t32_even[:m32],
                                dst_odd=self.wy_t32_odd[:m32],
                                num_mats=m16,
                                s=16,
                            )
                            torch.bmm(
                                self.wy_nb32[:m32], self.wy_t32_even[:m32], out=self.wy_tmp32[:m32]
                            )
                            torch.bmm(
                                self.wy_t32_odd[:m32], self.wy_tmp32[:m32], out=self.wy_off32[:m32]
                            )
                            _ops.gdn_wy_pack_2x2_tril(
                                self.wy_t32_even[:m32],
                                self.wy_t32_odd[:m32],
                                self.wy_off32[:m32],
                                self.wy_t64_even[:bnv],
                                dst_odd=self.wy_t64_odd[:bnv],
                                num_mats=m32,
                                s=32,
                            )
                            torch.bmm(
                                self.wy_nb64[:bnv], self.wy_t64_even[:bnv], out=self.wy_tmp64[:bnv]
                            )
                            torch.bmm(
                                self.wy_t64_odd[:bnv], self.wy_tmp64[:bnv], out=self.wy_off64[:bnv]
                            )
                            _ops.gdn_wy_pack_2x2_tril(
                                self.wy_t64_even[:bnv],
                                self.wy_t64_odd[:bnv],
                                self.wy_off64[:bnv],
                                self.wy_t128[:bnv],
                                num_mats=bnv,
                                s=64,
                            )
                            torch.bmm(self.wy_t128[:bnv], self.wy_k_beta[:bnv], out=self.wy_w[:bnv])
                            torch.bmm(self.wy_t128[:bnv], self.wy_v_beta[:bnv], out=self.wy_u[:bnv])
                        if self.use_wy_cube_scan:
                            assert self.wy_eye64 is not None and self.wy_g_diag16 is not None
                            blk_sz = select_qwen4_wy_cube_scan_blk_sz(nc)
                            _ops.gdn_wy128_mb_blk_reduce_cube(
                                self.wy_zero128,
                                self.wy_eye64,
                                self.wy_g_diag16[:bnv],
                                self.wy_w[:bnv],
                                self.wy_u[:bnv],
                                self.wy_k_decay[:nc].view(bnv, 128, 128),
                                self.s_in_buf[0],
                                self.wy_s_all[: nc + 1].view((nc + 1) * self.n_v, 128, 128),
                                self.wy_t128[:bnv],
                                n_chunks=nc,
                                n_v=self.n_v,
                                blk_sz=blk_sz,
                            )
                            if nc // blk_sz > 1:
                                _ops.gdn_wy128_blk_scan_cube(
                                    self.wy_eye64,
                                    self.wy_t128[:bnv],
                                    self.wy_s_all[: nc + 1].view((nc + 1) * self.n_v, 128, 128),
                                    self.s_in_buf[0],
                                    n_chunks=nc,
                                    n_v=self.n_v,
                                    blk_sz=blk_sz,
                                )
                            _ops.gdn_wy128_prop_vny_cube(
                                self.wy_eye64,
                                self.wy_w[:bnv],
                                self.wy_u[:bnv],
                                self.wy_q_decay[:bnv],
                                self.wy_qkc[:bnv],
                                self.wy_t128[:bnv],
                                self.wy_s_all[: nc + 1].view((nc + 1) * self.n_v, 128, 128),
                                self.wy_y1[:bnv],
                                n_chunks=nc,
                                n_v=self.n_v,
                                blk_sz=blk_sz,
                            )
                            return
                        if nc == 1:
                            s_cur = self.s_in_buf[0]
                            self.wy_s_chunks[0].copy_(s_cur)
                            torch.bmm(self.wy_w[:bnv], s_cur.transpose(1, 2), out=self.wy_tmp_vn)
                            torch.sub(self.wy_u[:bnv], self.wy_tmp_vn, out=self.wy_vn[0])
                            torch.bmm(
                                self.wy_vn[0].transpose(1, 2),
                                self.wy_k_decay[0],
                                out=self.wy_tmp_ds,
                            )
                            s_cur.mul_(self.wy_g_last_exp[0]).add_(self.wy_tmp_ds)
                            self.wy_s_out_bf16[0].copy_(s_cur)
                            s_in_flat = self.wy_s_chunks[:nc].view(bnv, 128, 128)
                        else:
                            # Absorbed-S0 + Pruned-M In-Place Zero-Copy Hillis-Steele Parallel Prefix
                            # Scan: writes B directly into wy_s_out_bf16[:nc] and updates [step:nc]
                            # in-place after each BMM, eliminating all O(log nc) prefix copy_ calls.
                            m_a = self.wy_t128[:bnv].view(nc, self.n_v, 128, 128)
                            m_b = self.wy_v_beta[:bnv].view(nc, self.n_v, 128, 128)
                            tmp_b = self.wy_y2[:bnv].view(nc, self.n_v, 128, 128)
                            s_scan = self.wy_s_out_bf16[:nc]
                            kd_flat = self.wy_k_decay[:nc].view(bnv, 128, 128)
                            torch.bmm(
                                self.wy_w[:bnv].transpose(1, 2), kd_flat, out=m_a.view(bnv, 128, 128)
                            )
                            fuse_keep_mask_in_nad = bool(
                                self.use_wy_fused_io
                                and self.wy_chunk_keep_mask is not None
                                and _ops.has_gdn_wy_neg_add_diag_masked
                            )
                            if self.use_wy_fused_io:
                                _ops.gdn_wy_neg_add_diag(
                                    m_a.view(bnv, 128, 128),
                                    self.wy_g_last_exp[:nc],
                                    num_mats=bnv,
                                    keep_mask=(
                                        self.wy_chunk_keep_mask[:nc]
                                        if fuse_keep_mask_in_nad
                                        else None
                                    ),
                                    n_v=self.n_v,
                                )
                            else:
                                assert self.wy_eye is not None
                                m_a.neg_().add_(self.wy_eye[:nc] * self.wy_g_last_exp[:nc])
                            torch.bmm(
                                self.wy_u[:bnv].transpose(1, 2),
                                kd_flat,
                                out=s_scan.view(bnv, 128, 128),
                            )
                            self.wy_s_all[0].copy_(self.s_in_buf[0])
                            # Absorb S_0 into chunk 0 (s_scan[0] <- S_0 @ M_0 + B_0 = S_1).
                            # Chunk 0 always has keep_mask[0] == 1.0 in batched WY prefill.
                            torch.bmm(self.s_in_buf[0], m_a[0], out=self.wy_tmp_ds)
                            s_scan[0].add_(self.wy_tmp_ds)
                            if self.wy_chunk_keep_mask is not None and not fuse_keep_mask_in_nad:
                                m_a.mul_(self.wy_chunk_keep_mask[:nc])
                            cur_m, nxt_m = m_a, m_b
                            step = 1
                            while step < scan_lim:
                                n_rem = nc - step
                                rem_bnv = n_rem * self.n_v
                                torch.bmm(
                                    s_scan[:n_rem].view(rem_bnv, 128, 128),
                                    cur_m[step:].view(rem_bnv, 128, 128),
                                    out=tmp_b[:n_rem].view(rem_bnv, 128, 128),
                                )
                                s_scan[step:].add_(tmp_b[:n_rem])
                                if step * 2 < scan_lim:
                                    m_start = step * 2
                                    m_rem = nc - m_start
                                    m_bnv = m_rem * self.n_v
                                    torch.bmm(
                                        cur_m[step : nc - step].view(m_bnv, 128, 128),
                                        cur_m[m_start:].view(m_bnv, 128, 128),
                                        out=nxt_m[m_start:].view(m_bnv, 128, 128),
                                    )
                                    cur_m, nxt_m = nxt_m, cur_m
                                step *= 2
                            self.s_in_buf[0].copy_(s_scan[nc - 1])
                            if self.wy_chunk_keep_mask is not None:
                                s_in_work = self.wy_v_beta[:bnv].view(nc, self.n_v, 128, 128)
                                torch.mul(
                                    self.wy_s_chunks[:nc],
                                    self.wy_chunk_keep_mask[:nc],
                                    out=s_in_work,
                                )
                                s_in_flat = s_in_work.view(bnv, 128, 128)
                            else:
                                s_in_flat = self.wy_s_chunks[:nc].view(bnv, 128, 128)
                            torch.bmm(
                                self.wy_w[:bnv],
                                s_in_flat.transpose(1, 2),
                                out=self.wy_t128[:bnv],
                            )
                            torch.sub(
                                self.wy_u[:bnv],
                                self.wy_t128[:bnv],
                                out=self.wy_vn[:nc].view(bnv, 128, 128),
                            )
                        torch.bmm(
                            self.wy_q_decay[:bnv],
                            s_in_flat.transpose(1, 2),
                            out=self.wy_y1[:bnv],
                        )
                        torch.bmm(
                            self.wy_qkc[:bnv],
                            self.wy_vn[:nc].view(bnv, 128, 128),
                            out=self.wy_y2[:bnv],
                        )

                    return _wy_body

                def _capture_one(body_fn: Callable[[], None]) -> Any:
                    body_fn()
                    torch.npu.synchronize(self.device)
                    gr = torch.npu.NPUGraph()
                    ctx = (
                        torch.npu.graph(gr, pool=graph_pool)
                        if graph_pool is not None
                        else torch.npu.graph(gr)
                    )
                    with ctx:
                        body_fn()
                    gr.replay()
                    torch.npu.synchronize(self.device)
                    return gr

                self.graphs[kseg] = _capture_one(_make_wy_body(kseg, kseg, wy_ops))
                self.wy_k_set.add(kseg)
                if (
                    self.enable_batched_multi_seq
                    and self.short_scan_limit > 1
                    and kseg > self.short_scan_limit
                ):
                    self.short_scan_graphs[(kseg, self.short_scan_limit)] = _capture_one(
                        _make_wy_body(kseg, self.short_scan_limit, wy_ops)
                    )
                continue

            def _body(_k: int = kseg) -> None:
                cur = self.s_in_buf
                ys_list: list[torch.Tensor] = []
                cs_list: list[torch.Tensor] = []
                for idx in range(_k):
                    b0 = idx * nt
                    b1 = b0 + nt
                    ys, cur = torch_npu.npu_chunk_gated_delta_rule(
                        self.q_buf[b0:b1],
                        self.k_buf[b0:b1],
                        self.v_buf[b0:b1],
                        beta=self.beta_buf[b0:b1],
                        initial_state=cur,
                        actual_seq_lengths=self.len_seg_t,
                        scale=scale,
                        g=self.g_buf[b0:b1],
                    )
                    ys_list.append(ys)
                    cs_list.append(cur)
                if _k == 1:
                    self.y_out_buf[:nt].copy_(ys_list[0])
                    self.s_out_buf[0].copy_(cs_list[0][0])
                else:
                    torch.cat(ys_list, dim=0, out=self.y_out_buf[: _k * nt])
                    self.s_out_buf[:_k].copy_(torch.cat(cs_list, dim=0))
                self.s_in_buf[0].copy_(cur[0])

            _body()
            torch.npu.synchronize(self.device)
            gr = torch.npu.NPUGraph()
            ctx = (
                torch.npu.graph(gr, pool=graph_pool)
                if graph_pool is not None
                else torch.npu.graph(gr)
            )
            with ctx:
                _body()
            gr.replay()
            torch.npu.synchronize(self.device)
            self.graphs[kseg] = gr


def qwen4_gdn_chunk_prefill_npu(
    ops: Qwen4AscendOps,
    qkv_conv: torch.Tensor,
    qkvzba: torch.Tensor,
    ssm_states: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    req_slots_list: list[int],
    q_lens_list: list[int],
    start_pos_list: list[int],
    *,
    n_k: int,
    n_v: int,
    conv_dim: int,
    eps: float = 1.0e-6,
    gate_is_sigmoid: bool = True,
    actual_seq_lengths_npu: torch.Tensor | None = None,
    q_l2_buf: torch.Tensor | None = None,
    k_l2_buf: torch.Tensor | None = None,
    v_in_buf: torch.Tensor | None = None,
    beta_buf: torch.Tensor | None = None,
    g_buf: torch.Tensor | None = None,
    init_states_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    y_chunk_buf: torch.Tensor | None = None,
    apc_gdn_segments: list[tuple[int, int, list[tuple[int, int, int, torch.Tensor]]]] | None = None,
    apc_save_ssm_states: torch.Tensor | None = None,
    apc_gdn_graph_cache: Qwen4ApcGdnGraphCache | None = None,
    apc_gdn_chunk_plans: list[list[tuple[str, int, int, int, int, int, torch.Tensor | None]]] | None = None,
    apc_gdn_all_wy: bool = False,
) -> torch.Tensor:
    """Prefill GDN via CANN `npu_chunk_gated_delta_rule` (Cube+Vector) or Fused Parallel-Scan WY."""
    import torch_npu

    total_tokens = int(qkv_conv.shape[0])
    device = qkv_conv.device
    scale = 128.0**-0.5

    # Fast path: single-pass Fused Conv-to-WY Parallel-Scan + WY-to-GatedRMSNorm
    # Completely skips gdn_prefill_prep, intermediate q/k/v/beta/g/y_chunk GM traffic,
    # and standalone gdn_rmsnorm_gated.
    if (
        apc_gdn_segments is not None
        and apc_save_ssm_states is not None
        and apc_gdn_graph_cache is not None
        and apc_gdn_graph_cache.use_wy_fused_io
        and bool(apc_gdn_graph_cache.graphs)
        and apc_gdn_chunk_plans is not None
        and len(apc_gdn_chunk_plans) == len(apc_gdn_segments)
        and apc_gdn_all_wy
    ):
        cache = apc_gdn_graph_cache
        if cache.wy_chunk_keep_mask is not None:
            cache.wy_chunk_keep_mask.fill_(1.0)
        out = (
            out_buf[:total_tokens]
            if out_buf is not None
            else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=device)
        )
        for (slot, spos, segments), chunk_plan in zip(
            apc_gdn_segments, apc_gdn_chunk_plans, strict=True
        ):
            if spos == 0:
                cache.s_in_buf.zero_()
            else:
                cache.s_in_buf[0].copy_(ssm_states[slot])
            last_valid_seg_idx = 0
            for _mode, seg_idx, seg_count, graph_k, n_ckpts, contig_cid0, ckpt_idx_t in chunk_plan:
                b0 = segments[seg_idx][0]
                b1 = segments[seg_idx + seg_count - 1][1]
                n_tok = b1 - b0
                ops.gdn_wy_pack_from_conv(
                    qkv_conv[b0:b1],
                    qkvzba[b0:b1],
                    a_log,
                    dt_bias,
                    cache.wy_q_nk,
                    cache.wy_k_nk,
                    cache.wy_k_beta,
                    cache.wy_v_beta,
                    cache.wy_k_decay,
                    cache.wy_q_decay,
                    cache.wy_g_cum,
                    cache.wy_beta,
                    cache.wy_g_last_exp,
                    g_diag16_out=cache.wy_g_diag16 if cache.use_wy_cube_scan else None,
                    valid_tokens=n_tok,
                    n_chunks=graph_k,
                    n_k=n_k,
                    n_v=n_v,
                    conv_dim=conv_dim,
                    scale=scale,
                )
                cache.graphs[graph_k].replay()
                ops.gdn_wy_unpack_add_rmsnorm_gated(
                    cache.wy_y1,
                    None if cache.use_wy_cube_scan else cache.wy_y2,
                    qkvzba[b0:b1],
                    norm_w,
                    out[b0:b1],
                    valid_tokens=n_tok,
                    n_chunks=graph_k,
                    n_v=n_v,
                    conv_dim=conv_dim,
                    eps=eps,
                    gate_is_sigmoid=gate_is_sigmoid,
                )
                if n_ckpts == 1 and contig_cid0 >= 0:
                    apc_save_ssm_states[contig_cid0].copy_(cache.s_out_buf[0])
                elif n_ckpts > 1 and contig_cid0 >= 0:
                    apc_save_ssm_states[contig_cid0 : contig_cid0 + n_ckpts].copy_(
                        cache.s_out_buf[:n_ckpts]
                    )
                elif n_ckpts > 0 and ckpt_idx_t is not None:
                    apc_save_ssm_states.index_copy_(
                        0, ckpt_idx_t, cache.s_out_buf[:n_ckpts].to(apc_save_ssm_states.dtype)
                    )
                last_valid_seg_idx = seg_count - 1
            ssm_states[slot].copy_(cache.s_out_buf[last_valid_seg_idx])
        return out.view(total_tokens, n_v * 128)

    q_l2 = (
        q_l2_buf[:total_tokens]
        if q_l2_buf is not None
        else torch.empty((total_tokens, n_k, 128), dtype=torch.bfloat16, device=device)
    )
    k_l2 = (
        k_l2_buf[:total_tokens]
        if k_l2_buf is not None
        else torch.empty((total_tokens, n_k, 128), dtype=torch.bfloat16, device=device)
    )
    v_in = (
        v_in_buf[:total_tokens]
        if v_in_buf is not None
        else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=device)
    )
    beta = (
        beta_buf[:total_tokens]
        if beta_buf is not None
        else torch.empty((total_tokens, n_v), dtype=torch.bfloat16, device=device)
    )
    g = (
        g_buf[:total_tokens]
        if g_buf is not None
        else torch.empty((total_tokens, n_v), dtype=torch.float32, device=device)
    )
    ops.gdn_prefill_prep(
        qkv_conv,
        qkvzba,
        a_log,
        dt_bias,
        q_l2,
        k_l2,
        v_in,
        beta,
        g,
        n_k=n_k,
        n_v=n_v,
        conv_dim=conv_dim,
    )
    # `ssm_states` is stored native V-major `[S, n_v, Dv=128, Dk=128]`, matching CANN chunk GDN.
    if apc_gdn_segments is not None and apc_save_ssm_states is not None:
        y_chunk = (
            y_chunk_buf[:total_tokens]
            if y_chunk_buf is not None and y_chunk_buf.shape[0] >= total_tokens
            else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=device)
        )
        use_graph_cache = (
            apc_gdn_graph_cache is not None
            and bool(apc_gdn_graph_cache.graphs)
            and apc_gdn_chunk_plans is not None
            and len(apc_gdn_chunk_plans) == len(apc_gdn_segments)
        )
        if use_graph_cache:
            assert apc_gdn_graph_cache is not None and apc_gdn_chunk_plans is not None
            cache = apc_gdn_graph_cache
            if cache.wy_chunk_keep_mask is not None:
                cache.wy_chunk_keep_mask.fill_(1.0)
            wy_k_set = getattr(cache, "wy_k_set", ())
            for (slot, spos, segments), chunk_plan in zip(
                apc_gdn_segments, apc_gdn_chunk_plans, strict=True
            ):
                if spos == 0:
                    cache.s_in_buf.zero_()
                else:
                    cache.s_in_buf[0].copy_(ssm_states[slot])
                cur_s = cache.s_in_buf
                for mode, seg_idx, seg_count, graph_k, n_ckpts, contig_cid0, ckpt_idx_t in chunk_plan:
                    if mode in ("wy", "graph"):
                        b0 = segments[seg_idx][0]
                        b1 = segments[seg_idx + seg_count - 1][1]
                        n_tok = b1 - b0
                        if cur_s.data_ptr() != cache.s_in_buf.data_ptr():
                            cache.s_in_buf[0].copy_(cur_s[0])
                        if graph_k in wy_k_set:
                            if cache.use_wy_fused_io:
                                ops.gdn_wy_pack_from_conv(
                                    qkv_conv[b0:b1],
                                    qkvzba[b0:b1],
                                    a_log,
                                    dt_bias,
                                    cache.wy_q_nk,
                                    cache.wy_k_nk,
                                    cache.wy_k_beta,
                                    cache.wy_v_beta,
                                    cache.wy_k_decay,
                                    cache.wy_q_decay,
                                    cache.wy_g_cum,
                                    cache.wy_beta,
                                    cache.wy_g_last_exp,
                                    g_diag16_out=(
                                        cache.wy_g_diag16 if cache.use_wy_cube_scan else None
                                    ),
                                    valid_tokens=n_tok,
                                    n_chunks=graph_k,
                                    n_k=n_k,
                                    n_v=n_v,
                                    conv_dim=conv_dim,
                                    scale=scale,
                                )
                            else:
                                ops.gdn_wy_pack(
                                    q_l2[b0:b1],
                                    k_l2[b0:b1],
                                    v_in[b0:b1],
                                    beta[b0:b1],
                                    g[b0:b1],
                                    cache.wy_q_nk,
                                    cache.wy_k_nk,
                                    cache.wy_k_beta,
                                    cache.wy_v_beta,
                                    cache.wy_k_decay,
                                    cache.wy_q_decay,
                                    cache.wy_g_cum,
                                    cache.wy_beta,
                                    cache.wy_g_last_exp,
                                    n_chunks=graph_k,
                                    n_k=n_k,
                                    n_v=n_v,
                                    scale=scale,
                                )
                            cache.graphs[graph_k].replay()
                            if cache.use_wy_cube_scan:
                                bnv_k = graph_k * n_v
                                y_fused = (
                                    cache.wy_y1[:bnv_k]
                                    .view(graph_k, n_v, 128, 128)
                                    .permute(0, 2, 1, 3)
                                    .reshape(graph_k * 128, n_v, 128)
                                )
                                y_chunk[b0:b1].copy_(y_fused[:n_tok])
                            elif n_tok == graph_k * cache.node_tokens:
                                assert cache.wy_y2 is not None
                                ops.gdn_wy_unpack_add(
                                    cache.wy_y1,
                                    cache.wy_y2,
                                    y_chunk[b0:b1],
                                    n_chunks=graph_k,
                                    n_v=n_v,
                                )
                            else:
                                assert cache.wy_y2 is not None
                                y_tmp = torch.empty(
                                    (graph_k * cache.node_tokens, n_v, 128),
                                    dtype=torch.bfloat16,
                                    device=device,
                                )
                                ops.gdn_wy_unpack_add(
                                    cache.wy_y1,
                                    cache.wy_y2,
                                    y_tmp,
                                    n_chunks=graph_k,
                                    n_v=n_v,
                                )
                                y_chunk[b0:b1].copy_(y_tmp[:n_tok])
                        else:
                            cache.q_buf[:n_tok].copy_(q_l2[b0:b1])
                            cache.k_buf[:n_tok].copy_(k_l2[b0:b1])
                            cache.v_buf[:n_tok].copy_(v_in[b0:b1])
                            cache.beta_buf[:n_tok].copy_(beta[b0:b1])
                            cache.g_buf[:n_tok].copy_(g[b0:b1])
                            cache.graphs[graph_k].replay()
                            y_chunk[b0:b1].copy_(cache.y_out_buf[:n_tok])
                        if n_ckpts == 1 and contig_cid0 >= 0:
                            apc_save_ssm_states[contig_cid0].copy_(cache.s_out_buf[0])
                        elif n_ckpts > 1 and contig_cid0 >= 0:
                            apc_save_ssm_states[contig_cid0 : contig_cid0 + n_ckpts].copy_(
                                cache.s_out_buf[:n_ckpts]
                            )
                        elif n_ckpts > 0 and ckpt_idx_t is not None:
                            apc_save_ssm_states.index_copy_(
                                0,
                                ckpt_idx_t,
                                cache.s_out_buf[:n_ckpts].to(apc_save_ssm_states.dtype),
                            )
                        if seg_count < graph_k:
                            cache.s_in_buf[0].copy_(cache.s_out_buf[seg_count - 1])
                        cur_s = cache.s_in_buf
                    else:
                        seg_beg, seg_end, ckpt_id, seg_len_t = segments[seg_idx]
                        y_seg, cur_s = torch_npu.npu_chunk_gated_delta_rule(
                            q_l2[seg_beg:seg_end],
                            k_l2[seg_beg:seg_end],
                            v_in[seg_beg:seg_end],
                            beta=beta[seg_beg:seg_end],
                            initial_state=cur_s,
                            actual_seq_lengths=seg_len_t,
                            scale=scale,
                            g=g[seg_beg:seg_end],
                        )
                        y_chunk[seg_beg:seg_end].copy_(y_seg)
                        if ckpt_id >= 0:
                            apc_save_ssm_states[ckpt_id].copy_(cur_s[0])
                ssm_states[slot].copy_(cur_s[0])
        else:
            init_1 = (
                init_states_buf[:1]
                if init_states_buf is not None and init_states_buf.shape[0] >= 1
                else torch.empty((1, n_v, 128, 128), dtype=torch.bfloat16, device=device)
            )
            y_parts: list[torch.Tensor] = []
            ckpt_states: list[torch.Tensor] = []
            ckpt_ids_flat: list[int] = []
            for slot, spos, segments in apc_gdn_segments:
                if spos == 0:
                    init_1.zero_()
                else:
                    init_1[0].copy_(ssm_states[slot])
                cur_s = init_1
                for seg_beg, seg_end, ckpt_id, seg_len_t in segments:
                    y_seg, cur_s = torch_npu.npu_chunk_gated_delta_rule(
                        q_l2[seg_beg:seg_end],
                        k_l2[seg_beg:seg_end],
                        v_in[seg_beg:seg_end],
                        beta=beta[seg_beg:seg_end],
                        initial_state=cur_s,
                        actual_seq_lengths=seg_len_t,
                        scale=128.0**-0.5,
                        g=g[seg_beg:seg_end],
                    )
                    y_parts.append(y_seg)
                    if ckpt_id >= 0:
                        ckpt_states.append(cur_s)
                        ckpt_ids_flat.append(ckpt_id)
                ssm_states[slot].copy_(cur_s[0])
            if len(y_parts) == 1:
                y_chunk = y_parts[0]
            else:
                torch.cat(y_parts, dim=0, out=y_chunk)
            if ckpt_states:
                if len(ckpt_states) == 1:
                    apc_save_ssm_states[ckpt_ids_flat[0]].copy_(ckpt_states[0][0])
                else:
                    stacked = torch.cat(ckpt_states, dim=0).to(apc_save_ssm_states.dtype)
                    if all(
                        ckpt_ids_flat[j] == ckpt_ids_flat[0] + j
                        for j in range(1, len(ckpt_ids_flat))
                    ):
                        apc_save_ssm_states[
                            ckpt_ids_flat[0] : ckpt_ids_flat[0] + len(ckpt_ids_flat)
                        ].copy_(stacked)
                    else:
                        idx_t = torch.tensor(ckpt_ids_flat, dtype=torch.int64, device=device)
                        apc_save_ssm_states.index_copy_(0, idx_t, stacked)
    else:
        num_seqs = len(req_slots_list)
        init_states = (
            init_states_buf[:num_seqs]
            if init_states_buf is not None and init_states_buf.shape[0] >= num_seqs
            else torch.empty((num_seqs, n_v, 128, 128), dtype=torch.bfloat16, device=device)
        )
        slots_i64 = (
            torch.tensor([int(s) for s in req_slots_list], dtype=torch.int64, device=device)
            if num_seqs > 1
            else None
        )
        if all(int(spos) == 0 for spos in start_pos_list):
            init_states.zero_()
        elif num_seqs == 1:
            init_states[0].copy_(ssm_states[int(req_slots_list[0])])
        else:
            assert slots_i64 is not None
            gathered = torch.index_select(ssm_states, 0, slots_i64).to(init_states.dtype)
            if any(int(spos) == 0 for spos in start_pos_list):
                nz_mask = torch.tensor(
                    [1 if int(spos) > 0 else 0 for spos in start_pos_list],
                    dtype=init_states.dtype,
                    device=device,
                ).view(num_seqs, 1, 1, 1)
                gathered = gathered * nz_mask
            init_states.copy_(gathered)
        # CANN `npu_chunk_gated_delta_rule` takes per-sequence lengths (not cumulative offsets).
        actual_seq_lengths = (
            actual_seq_lengths_npu
            if actual_seq_lengths_npu is not None
            else torch.tensor([int(ql) for ql in q_lens_list], dtype=torch.int32, device=device)
        )
        y_chunk, final_s = torch_npu.npu_chunk_gated_delta_rule(
            q_l2,
            k_l2,
            v_in,
            beta=beta,
            initial_state=init_states,
            actual_seq_lengths=actual_seq_lengths,
            scale=128.0**-0.5,
            g=g,
        )
        if num_seqs == 1:
            ssm_states[int(req_slots_list[0])].copy_(final_s[0])
        elif num_seqs > 1:
            assert slots_i64 is not None
            ssm_states.index_copy_(0, slots_i64, final_s.to(ssm_states.dtype))
    out = out_buf[:total_tokens] if out_buf is not None else torch.empty_like(y_chunk)
    ops.gdn_rmsnorm_gated(
        y_chunk,
        qkvzba,
        norm_w,
        out,
        n_v=n_v,
        conv_dim=conv_dim,
        eps=eps,
        gate_is_sigmoid=gate_is_sigmoid,
    )
    return out.view(total_tokens, n_v * 128)


@dataclass(frozen=True)
class Qwen4WyPrefillGroup:
    """Device-staged execution plan for one batched multi-sequence WY-128 prefill group."""

    graph_k: int
    used_chunks: int
    max_seq_chunks: int
    init_slot: int
    init_from_state: bool
    group_valid_tokens: int
    chunk_meta_npu: torch.Tensor
    keep_mask_npu: torch.Tensor | None
    save_pairs: tuple[tuple[int, int], ...]
    contig_save_slot0: int
    save_all_chunks_i64: torch.Tensor | None


def build_qwen4_wy_prefill_plan(
    req_slots_list: Sequence[int],
    q_lens_list: Sequence[int],
    start_pos_list: Sequence[int],
    cache: Qwen4ApcGdnGraphCache,
) -> list[Qwen4WyPrefillGroup]:
    """Build reusable device-staged WY-128 prefill groups once per forward step."""
    from xengine_worker.models._qwen4_common import plan_qwen4_wy_prefill_groups

    raw_groups = plan_qwen4_wy_prefill_groups(
        req_slots_list,
        q_lens_list,
        start_pos_list,
        graph_ks=tuple(cache.graphs.keys()),
        chunk_tokens=cache.node_tokens,
    )
    dev = cache.device
    staged: list[Qwen4WyPrefillGroup] = []
    for (
        graph_k,
        used_chunks,
        max_seq_chunks,
        init_slot,
        init_from_state,
        chunk_meta_flat,
        keep_mask_list,
        save_slots,
        save_chunks,
        group_valid_tokens,
    ) in raw_groups:
        chunk_meta_npu = torch.tensor(chunk_meta_flat, dtype=torch.int32, device=dev)
        keep_mask_npu = (
            torch.tensor(keep_mask_list, dtype=torch.bfloat16, device=dev).view(graph_k, 1, 1, 1)
            if cache.wy_chunk_keep_mask is not None
            else None
        )
        save_pairs = tuple(zip(save_slots, save_chunks, strict=True))
        if len(save_slots) > 1 and all(
            save_slots[j] == save_slots[0] + j for j in range(1, len(save_slots))
        ):
            contig_save_slot0 = save_slots[0]
            # Index into wy_s_all (storage_offset=0, s_out_buf[c] == wy_s_all[c + 1]).
            save_all_chunks_i64 = torch.tensor(
                [c + 1 for c in save_chunks], dtype=torch.int64, device=dev
            )
        else:
            contig_save_slot0 = -1
            save_all_chunks_i64 = None
        staged.append(
            Qwen4WyPrefillGroup(
                graph_k=graph_k,
                used_chunks=used_chunks,
                max_seq_chunks=max_seq_chunks,
                init_slot=init_slot,
                init_from_state=init_from_state,
                group_valid_tokens=group_valid_tokens,
                chunk_meta_npu=chunk_meta_npu,
                keep_mask_npu=keep_mask_npu,
                save_pairs=save_pairs,
                contig_save_slot0=contig_save_slot0,
                save_all_chunks_i64=save_all_chunks_i64,
            )
        )
    return staged


def qwen4_gdn_wy_prefill_npu(
    ops: Qwen4AscendOps,
    cache: Qwen4ApcGdnGraphCache,
    wy_plan: Sequence[Qwen4WyPrefillGroup],
    qkv_conv: torch.Tensor,
    qkvzba: torch.Tensor,
    ssm_states: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    n_k: int,
    n_v: int,
    conv_dim: int,
    eps: float = 1.0e-6,
    gate_is_sigmoid: bool = True,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute batched multi-sequence Pure-BMM WY-128 GDN prefill across all groups."""
    total_tokens = int(qkv_conv.shape[0])
    scale = 128.0**-0.5
    out = (
        out_buf[:total_tokens]
        if out_buf is not None
        else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=qkv_conv.device)
    )
    for grp in wy_plan:
        if grp.init_from_state:
            cache.s_in_buf[0].copy_(ssm_states[grp.init_slot])
        else:
            cache.s_in_buf.zero_()
        if cache.wy_chunk_keep_mask is not None and grp.keep_mask_npu is not None:
            cache.wy_chunk_keep_mask[: grp.graph_k].copy_(grp.keep_mask_npu)
        ops.gdn_wy_pack_from_conv(
            qkv_conv,
            qkvzba,
            a_log,
            dt_bias,
            cache.wy_q_nk,
            cache.wy_k_nk,
            cache.wy_k_beta,
            cache.wy_v_beta,
            cache.wy_k_decay,
            cache.wy_q_decay,
            cache.wy_g_cum,
            cache.wy_beta,
            cache.wy_g_last_exp,
            g_diag16_out=cache.wy_g_diag16 if cache.use_wy_cube_scan else None,
            chunk_meta=grp.chunk_meta_npu,
            valid_tokens=grp.group_valid_tokens,
            n_chunks=grp.graph_k,
            n_k=n_k,
            n_v=n_v,
            conv_dim=conv_dim,
            scale=scale,
        )
        cache.get_wy_graph(grp.graph_k, grp.max_seq_chunks).replay()
        ops.gdn_wy_unpack_add_rmsnorm_gated(
            cache.wy_y1,
            None if cache.use_wy_cube_scan else cache.wy_y2,
            qkvzba,
            norm_w,
            out,
            chunk_meta=grp.chunk_meta_npu,
            valid_tokens=grp.group_valid_tokens,
            n_chunks=grp.used_chunks,
            n_v=n_v,
            conv_dim=conv_dim,
            eps=eps,
            gate_is_sigmoid=gate_is_sigmoid,
        )
        if grp.contig_save_slot0 >= 0 and grp.save_all_chunks_i64 is not None:
            n_save = len(grp.save_pairs)
            ssm_states[grp.contig_save_slot0 : grp.contig_save_slot0 + n_save].copy_(
                cache.wy_s_all.index_select(0, grp.save_all_chunks_i64)
            )
        else:
            for sl, ch in grp.save_pairs:
                ssm_states[sl].copy_(cache.s_out_buf[ch])
    return out.view(total_tokens, n_v * 128)


def build_qwen4_contig_kv_slots_i64(
    block_table_npu: torch.Tensor,
    kv_lens: Sequence[int],
    *,
    block_size: int = 16,
    dummy_page: int | None = None,
) -> torch.Tensor:
    """Build flat int64 KV slot indices for contiguous-KV TND FIA without paged block_table."""
    dev = block_table_npu.device
    offsets = torch.arange(block_size, dtype=torch.int64, device=dev)
    parts: list[torch.Tensor] = []
    for seq_idx, kv_len_raw in enumerate(kv_lens):
        kv_len = int(kv_len_raw)
        if kv_len <= 0:
            continue
        n_pages = (kv_len + block_size - 1) // block_size
        pages = block_table_npu[seq_idx, :n_pages]
        if dummy_page is not None:
            pages = pages.clamp(0, dummy_page)
        pages_i64 = pages.to(torch.int64)
        slots = (pages_i64.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)[:kv_len]
        parts.append(slots)
    if not parts:
        return torch.empty((0,), dtype=torch.int64, device=dev)
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)


def qwen4_qsa_prefill_dense_fia(
    ops: Qwen4AscendOps,
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_q_lens: list[int],
    kv_lens: list[int],
    atten_mask: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int = 1,
    block_size: int = 16,
    sm_scale: float = 0.0625,
    use_contig_kv: bool = False,
    kv_slots_i64: torch.Tensor | None = None,
    cu_kv_lens: list[int] | None = None,
) -> torch.Tensor:
    """Dense QSA prefill (`max_kv <= 2051`) via CANN FIA TND on Cube cores + Ascend C gate."""
    import torch_npu

    if k_cache.ndim == 4:
        n_kv = int(k_cache.shape[0])
        g_q = int(num_heads) // n_kv
        out = torch.empty_like(q)
        for kh in range(n_kv):
            q_sub = q[:, kh * g_q : (kh + 1) * g_q].contiguous()
            g_sub = gate[:, kh * g_q : (kh + 1) * g_q].contiguous()
            out[:, kh * g_q : (kh + 1) * g_q].copy_(
                qwen4_qsa_prefill_dense_fia(
                    ops,
                    q_sub,
                    g_sub,
                    k_cache[kh],
                    v_cache[kh],
                    block_table,
                    cu_q_lens,
                    kv_lens,
                    atten_mask,
                    num_heads=g_q,
                    num_kv_heads=1,
                    block_size=block_size,
                    sm_scale=sm_scale,
                    use_contig_kv=use_contig_kv,
                    kv_slots_i64=kv_slots_i64,
                    cu_kv_lens=cu_kv_lens,
                )
            )
        return out

    if use_contig_kv:
        if cu_kv_lens is None:
            acc_kv = 0
            cu_kv_lens = []
            for kv_len in kv_lens:
                acc_kv += int(kv_len)
                cu_kv_lens.append(acc_kv)
        total_kv = cu_kv_lens[-1] if cu_kv_lens else 0
        if kv_slots_i64 is None:
            kv_slots_i64 = build_qwen4_contig_kv_slots_i64(
                block_table,
                kv_lens,
                block_size=block_size,
                dummy_page=int(k_cache.shape[0]) - 1,
            )
        k_flat = k_cache.view(-1, 256).index_select(0, kv_slots_i64).view(total_kv, 1, 256)
        v_flat = v_cache.view(-1, 256).index_select(0, kv_slots_i64).view(total_kv, 1, 256)
        attn_out, _ = torch_npu.npu_fused_infer_attention_score(
            q,
            k_flat,
            v_flat,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            input_layout="TND",
            scale=sm_scale,
            actual_seq_lengths=cu_q_lens,
            actual_seq_lengths_kv=cu_kv_lens,
            atten_mask=atten_mask,
            sparse_mode=3,
        )
    else:
        k_3d = k_cache.view(k_cache.shape[0], block_size, num_kv_heads * 256)
        v_3d = v_cache.view(v_cache.shape[0], block_size, num_kv_heads * 256)
        attn_out, _ = torch_npu.npu_fused_infer_attention_score(
            q,
            k_3d,
            v_3d,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            input_layout="TND",
            scale=sm_scale,
            block_table=block_table,
            block_size=block_size,
            actual_seq_lengths=cu_q_lens,
            actual_seq_lengths_kv=kv_lens,
            atten_mask=atten_mask,
            sparse_mode=3,
        )
    out = torch.empty_like(attn_out)
    ops.qsa_sigmoid_gate_mul(attn_out, gate, out)
    return out


@dataclass(slots=True)
class QsaSparsePrefillPlan:
    """Step-hoisted metadata for hybrid dense-prefix + sparse-tail QSA prefill.

    Built once before the 48-layer loop so all 12 QSA layers share device metadata
    tensors with zero per-layer `torch.tensor(..., device=device)` host transfers.
    """

    dense_spans: list[tuple[int, int, int, int]]
    dense_cu_q: list[int]
    dense_kv_lens: list[int]
    dense_seq_idx_npu: torch.Tensor | None
    dense_is_single_prefix: bool
    sparse_spans: list[tuple[int, int]]
    sparse_kv_lens: list[int]
    sparse_max_blks: int
    tile_begs_npu: torch.Tensor | None
    tile_lens_npu: torch.Tensor | None
    tile_min_pos_npu: torch.Tensor | None
    tile_max_pos_npu: torch.Tensor | None
    tile_seq_npu: torch.Tensor | None
    tile_m: int
    topk_blocks: int
    st_q_buf: torch.Tensor | None = None
    sc_buf: torch.Tensor | None = None
    q_pad_buf: torch.Tensor | None = None
    cube_bt_flat: torch.Tensor | None = None
    cube_future_mask: torch.Tensor | None = None
    cube_local_mask: torch.Tensor | None = None
    cube_k_flat_buf: torch.Tensor | None = None
    cube_dots_buf: torch.Tensor | None = None


def build_qwen4_qsa_sparse_prefill_plan(
    q_lens_list: list[int],
    start_pos_list: list[int],
    *,
    max_pages_bt: int,
    device: torch.device,
    topk_blocks: int = 512,
    tile_m: int = QWEN4_LONGCTX_PREFILL_TILE_M,
    block_table: torch.Tensor | None = None,
    use_fused_cube_epilogue: bool = False,
) -> QsaSparsePrefillPlan:
    """Precompute dense/sparse QSA split and device metadata once per prefill step."""
    dense_spans, sparse_tiles = plan_qwen4_qsa_prefill_sparse_split(
        q_lens_list,
        start_pos_list,
        topk_blocks=topk_blocks,
        tile_m=tile_m,
    )
    dense_cu_q: list[int] = []
    dense_kv_lens: list[int] = []
    cu = 0
    for _seq_i, _tb, cnt, kv_len in dense_spans:
        cu += cnt
        dense_cu_q.append(cu)
        dense_kv_lens.append(kv_len)
    dense_is_single_prefix = (
        len(dense_spans) == 1 and dense_spans[0][0] == 0 and dense_spans[0][1] == 0
    )
    dense_seq_idx_npu = (
        torch.tensor([s[0] for s in dense_spans], dtype=torch.int64, device=device)
        if dense_spans and not dense_is_single_prefix
        else None
    )

    if sparse_tiles:
        tile_seq_list = [t[0] for t in sparse_tiles]
        tile_begs_list = [t[1] for t in sparse_tiles]
        tile_lens_list = [t[2] for t in sparse_tiles]
        tile_min_pos_list = [t[3] for t in sparse_tiles]
        tile_max_pos_list = [t[4] for t in sparse_tiles]
        sparse_kv_lens = [t[5] for t in sparse_tiles]
        sparse_spans = [(t[1], t[2]) for t in sparse_tiles]
        max_vis = max(tile_max_pos_list) + 1
        max_pages = max(1, min(int(max_pages_bt), (max_vis + 15) // 16))
        sparse_max_blks = max(int(topk_blocks), max_pages * 4)
        meta_npu = torch.tensor(
            [
                tile_begs_list,
                tile_lens_list,
                tile_min_pos_list,
                tile_max_pos_list,
                tile_seq_list,
            ],
            dtype=torch.int32,
            device=device,
        )
        tile_begs_npu = meta_npu[0]
        tile_lens_npu = meta_npu[1]
        tile_min_pos_npu = meta_npu[2]
        tile_max_pos_npu = meta_npu[3]
        tile_seq_npu = meta_npu[4]
        st_q_buf = torch.empty((len(sparse_tiles), 4, 128), dtype=torch.bfloat16, device=device)
        sc_buf = torch.empty(
            (len(sparse_tiles), sparse_max_blks), dtype=torch.float32, device=device
        )
        cube_bt_flat: torch.Tensor | None = None
        cube_future_mask: torch.Tensor | None = None
        cube_local_mask: torch.Tensor | None = None
        cube_k_flat_buf: torch.Tensor | None = None
        cube_dots_buf: torch.Tensor | None = None
        unique_sparse_seqs = sorted(set(tile_seq_list))
        cube_pages = sparse_max_blks // 4
        if (
            block_table is not None
            and sparse_max_blks == cube_pages * 4
            and cube_pages <= int(max_pages_bt)
            and should_use_qwen4_qsa_cube_idx_score(
                num_sparse_seqs=len(unique_sparse_seqs),
                sparse_max_blks=sparse_max_blks,
            )
        ):
            seq_i = unique_sparse_seqs[0]
            cube_bt_flat = block_table[seq_i, :cube_pages].to(torch.int64).contiguous()
            cube_k_flat_buf = torch.empty(
                (cube_pages, 4, 128), dtype=torch.bfloat16, device=device
            )
            cube_dots_buf = torch.empty(
                (len(sparse_tiles) * 4, sparse_max_blks), dtype=torch.bfloat16, device=device
            )
            if not use_fused_cube_epilogue:
                blk_ids = torch.arange(
                    sparse_max_blks, dtype=torch.int32, device=device
                ).unsqueeze(0)
                vis_blks = ((tile_max_pos_npu + 1) // 4).unsqueeze(1)
                local_start = (tile_min_pos_npu.clamp_min(0) // 4).unsqueeze(1)
                cube_future_mask = blk_ids >= vis_blks
                cube_local_mask = (blk_ids >= local_start) & (blk_ids < vis_blks)
    else:
        sparse_spans = []
        sparse_kv_lens = []
        sparse_max_blks = 0
        tile_begs_npu = None
        tile_lens_npu = None
        tile_min_pos_npu = None
        tile_max_pos_npu = None
        tile_seq_npu = None
        st_q_buf = None
        sc_buf = None
        cube_bt_flat = None
        cube_future_mask = None
        cube_local_mask = None
        cube_k_flat_buf = None
        cube_dots_buf = None

    return QsaSparsePrefillPlan(
        dense_spans=dense_spans,
        dense_cu_q=dense_cu_q,
        dense_kv_lens=dense_kv_lens,
        dense_seq_idx_npu=dense_seq_idx_npu,
        dense_is_single_prefix=dense_is_single_prefix,
        sparse_spans=sparse_spans,
        sparse_kv_lens=sparse_kv_lens,
        sparse_max_blks=sparse_max_blks,
        tile_begs_npu=tile_begs_npu,
        tile_lens_npu=tile_lens_npu,
        tile_min_pos_npu=tile_min_pos_npu,
        tile_max_pos_npu=tile_max_pos_npu,
        tile_seq_npu=tile_seq_npu,
        tile_m=int(tile_m),
        topk_blocks=int(topk_blocks),
        st_q_buf=st_q_buf,
        sc_buf=sc_buf,
        cube_bt_flat=cube_bt_flat,
        cube_future_mask=cube_future_mask,
        cube_local_mask=cube_local_mask,
        cube_k_flat_buf=cube_k_flat_buf,
        cube_dots_buf=cube_dots_buf,
    )


def qwen4_qsa_prefill_sparse_fia(
    ops: Qwen4AscendOps,
    q: torch.Tensor,
    gate: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    block_table: torch.Tensor,
    q_lens_list: list[int],
    start_pos_list: list[int],
    atten_mask: torch.Tensor,
    sparse_k_buf: torch.Tensor,
    sparse_v_buf: torch.Tensor,
    *,
    num_heads: int,
    sm_scale: float = 0.0625,
    topk_blocks: int = 512,
    tile_m: int = 128,
    sparse_plan: QsaSparsePrefillPlan | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Long-context QSA sparse prefill (`max_kv > 2051`) via dense prefix + fused sparse tail.

    Prefix tokens with `pos < topk_blocks * 4` (`2048`) execute exact causal paged TND FIA
    directly on `k_cache`/`v_cache` (zero indexer/sort/gather). Tail tokens with `pos >= 2048`
    use hoisted step metadata + pure-AIV `qsa_tile_mean_idx_q`, `qsa_idx_score(..., min_pos=)`,
    `qsa_sort_int32_rows`, `qsa_gather_sparse_kv`, and batched Cube BSND FIA (`sparse_mode=3`).
    """
    import torch_npu

    if k_cache.ndim == 4:
        n_kv = int(k_cache.shape[0])
        g_q = int(num_heads) // n_kv
        out = out_buf if out_buf is not None else torch.empty_like(q)
        for kh in range(n_kv):
            q_sub = q[:, kh * g_q : (kh + 1) * g_q].contiguous()
            g_sub = gate[:, kh * g_q : (kh + 1) * g_q].contiguous()
            out[:, kh * g_q : (kh + 1) * g_q].copy_(
                qwen4_qsa_prefill_sparse_fia(
                    ops,
                    q_sub,
                    g_sub,
                    idx_q,
                    k_cache[kh],
                    v_cache[kh],
                    idx_k_comp_cache,
                    block_table,
                    q_lens_list,
                    start_pos_list,
                    atten_mask,
                    sparse_k_buf,
                    sparse_v_buf,
                    num_heads=g_q,
                    sm_scale=sm_scale,
                    topk_blocks=topk_blocks,
                    tile_m=tile_m,
                    sparse_plan=sparse_plan,
                )
            )
        return out

    device = q.device
    max_pages_bt = int(block_table.shape[1])
    plan = (
        sparse_plan
        if sparse_plan is not None
        else build_qwen4_qsa_sparse_prefill_plan(
            q_lens_list,
            start_pos_list,
            max_pages_bt=max_pages_bt,
            device=device,
            topk_blocks=topk_blocks,
            tile_m=tile_m,
            block_table=block_table,
            use_fused_cube_epilogue=ops.has_qsa_cube_idx_score_epilogue,
        )
    )
    out = out_buf if out_buf is not None else torch.empty_like(q)

    # 1. Exact dense causal FIA TND for all prefix tokens with pos < topk_blocks * 4
    if plan.dense_spans:
        block_size = int(k_cache.shape[1])
        k_3d = k_cache.view(k_cache.shape[0], block_size, 256)
        v_3d = v_cache.view(v_cache.shape[0], block_size, 256)
        if plan.dense_is_single_prefix:
            dense_cnt = plan.dense_spans[0][2]
            attn_d, _ = torch_npu.npu_fused_infer_attention_score(
                q[:dense_cnt],
                k_3d,
                v_3d,
                num_heads=num_heads,
                num_key_value_heads=1,
                input_layout="TND",
                scale=sm_scale,
                block_table=block_table[:1],
                block_size=block_size,
                actual_seq_lengths=plan.dense_cu_q,
                actual_seq_lengths_kv=plan.dense_kv_lens,
                atten_mask=atten_mask,
                sparse_mode=3,
            )
            ops.qsa_sigmoid_gate_mul(attn_d, gate[:dense_cnt], out[:dense_cnt])
        else:
            assert plan.dense_seq_idx_npu is not None
            q_dense = torch.cat(
                [q[tb : tb + cnt] for _si, tb, cnt, _kv in plan.dense_spans], dim=0
            )
            bt_dense = torch.index_select(block_table, 0, plan.dense_seq_idx_npu)
            attn_d, _ = torch_npu.npu_fused_infer_attention_score(
                q_dense,
                k_3d,
                v_3d,
                num_heads=num_heads,
                num_key_value_heads=1,
                input_layout="TND",
                scale=sm_scale,
                block_table=bt_dense,
                block_size=block_size,
                actual_seq_lengths=plan.dense_cu_q,
                actual_seq_lengths_kv=plan.dense_kv_lens,
                atten_mask=atten_mask,
                sparse_mode=3,
            )
            d_off = 0
            for _si, tb, cnt, _kv in plan.dense_spans:
                ops.qsa_sigmoid_gate_mul(
                    attn_d[d_off : d_off + cnt], gate[tb : tb + cnt], out[tb : tb + cnt]
                )
                d_off += cnt

    # 2. Fused Ascend C sparse tail for tokens with pos >= topk_blocks * 4
    num_tiles = len(plan.sparse_spans)
    if num_tiles > 0:
        assert (
            plan.tile_begs_npu is not None
            and plan.tile_lens_npu is not None
            and plan.tile_min_pos_npu is not None
            and plan.tile_max_pos_npu is not None
            and plan.tile_seq_npu is not None
            and plan.st_q_buf is not None
            and plan.sc_buf is not None
        )
        if ops.has_qsa_tile_mean_and_sort:
            st_q = ops.qsa_tile_mean_idx_q(
                idx_q, plan.tile_begs_npu, plan.tile_lens_npu, plan.st_q_buf
            )
        else:
            st_q = torch.cat(
                [
                    idx_q[tb : tb + cnt].float().mean(dim=0, keepdim=True).to(torch.bfloat16)
                    for tb, cnt in plan.sparse_spans
                ],
                dim=0,
            )
        if plan.cube_bt_flat is not None and (
            ops.has_qsa_cube_idx_score_epilogue
            or (plan.cube_future_mask is not None and plan.cube_local_mask is not None)
        ):
            k_flat = (
                torch.index_select(
                    idx_k_comp_cache, 0, plan.cube_bt_flat, out=plan.cube_k_flat_buf
                )
                if plan.cube_k_flat_buf is not None
                else torch.index_select(idx_k_comp_cache, 0, plan.cube_bt_flat)
            ).view(plan.sparse_max_blks, 128)
            if plan.cube_dots_buf is not None:
                dots = torch.mm(
                    st_q.reshape(num_tiles * 4, 128),
                    k_flat.transpose(0, 1),
                    out=plan.cube_dots_buf,
                )
            else:
                dots = torch.mm(st_q.reshape(num_tiles * 4, 128), k_flat.transpose(0, 1))
            if ops.has_qsa_cube_idx_score_epilogue:
                sc = ops.qsa_cube_idx_score_epilogue(
                    dots,
                    plan.tile_max_pos_npu,
                    plan.sc_buf,
                    min_pos=plan.tile_min_pos_npu,
                )
            else:
                assert plan.cube_future_mask is not None and plan.cube_local_mask is not None
                sc = torch.relu(dots.float()).view(num_tiles, 4, plan.sparse_max_blks).sum(dim=1)
                sc.masked_fill_(plan.cube_future_mask, -1.0e30)
                sc.masked_fill_(plan.cube_local_mask, 1.0e20)
        else:
            sc = ops.qsa_idx_score(
                st_q,
                idx_k_comp_cache,
                block_table,
                plan.tile_max_pos_npu,
                plan.tile_seq_npu,
                plan.sc_buf,
                min_pos=plan.tile_min_pos_npu,
            )
        k_sel = min(plan.topk_blocks, plan.sparse_max_blks)
        _, topk_s = torch.topk(sc, k=k_sel, dim=-1, largest=True, sorted=False)
        tile_topk = topk_s.to(torch.int32)
        if ops.has_qsa_tile_mean_and_sort and k_sel <= 1024:
            ops.qsa_sort_int32_rows(tile_topk, tile_topk)
        else:
            tile_topk, _ = torch.sort(tile_topk, dim=-1)
        if k_sel < plan.topk_blocks:
            pad = torch.zeros(
                (num_tiles, plan.topk_blocks - k_sel), dtype=torch.int32, device=device
            )
            tile_topk = torch.cat([tile_topk, pad], dim=1)

        tm = plan.tile_m
        max_batch = int(sparse_k_buf.shape[0])
        for t0 in range(0, num_tiles, max_batch):
            t1 = min(num_tiles, t0 + max_batch)
            b_c = t1 - t0
            k_sp = sparse_k_buf[:b_c]
            v_sp = sparse_v_buf[:b_c]
            ops.qsa_gather_sparse_kv(
                k_cache,
                v_cache,
                block_table,
                plan.tile_max_pos_npu[t0:t1],
                plan.tile_seq_npu[t0:t1],
                tile_topk[t0:t1],
                k_sp,
                v_sp,
            )
            spans_c = plan.sparse_spans[t0:t1]
            q_lens_c = [cnt for _, cnt in spans_c]
            kv_lens_c = plan.sparse_kv_lens[t0:t1]
            r_beg = spans_c[0][0]
            all_contiguous_full_prefix = all(
                spans_c[j][0] == r_beg + j * tm and (j == b_c - 1 or spans_c[j][1] == tm)
                for j in range(b_c)
            )
            if all_contiguous_full_prefix and q_lens_c[-1] == tm:
                r_end = r_beg + b_c * tm
                q_4d = q[r_beg:r_end].view(b_c, tm, num_heads, 256)
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                ops.qsa_sigmoid_gate_mul(
                    attn_c.view(-1, num_heads, 256), gate[r_beg:r_end], out[r_beg:r_end]
                )
            elif all_contiguous_full_prefix and b_c > 1:
                total_c = (b_c - 1) * tm + q_lens_c[-1]
                r_end = r_beg + total_c
                if (
                    plan.q_pad_buf is None
                    or plan.q_pad_buf.shape[0] < b_c
                    or plan.q_pad_buf.shape[2] != num_heads
                ):
                    plan.q_pad_buf = torch.zeros(
                        (b_c, tm, num_heads, 256), dtype=q.dtype, device=device
                    )
                q_4d = plan.q_pad_buf[:b_c]
                q_4d.view(-1, num_heads, 256)[:total_c].copy_(q[r_beg:r_end])
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                ops.qsa_sigmoid_gate_mul(
                    attn_c.view(-1, num_heads, 256)[:total_c], gate[r_beg:r_end], out[r_beg:r_end]
                )
            elif b_c == 1:
                tb, cnt = spans_c[0]
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q[tb : tb + cnt].unsqueeze(0),
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                ops.qsa_sigmoid_gate_mul(attn_c[0], gate[tb : tb + cnt], out[tb : tb + cnt])
            else:
                max_cnt = max(q_lens_c)
                q_4d = torch.zeros((b_c, max_cnt, num_heads, 256), dtype=q.dtype, device=device)
                for j, (tb, cnt) in enumerate(spans_c):
                    q_4d[j, :cnt].copy_(q[tb : tb + cnt])
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                for j, (tb, cnt) in enumerate(spans_c):
                    ops.qsa_sigmoid_gate_mul(
                        attn_c[j, :cnt], gate[tb : tb + cnt], out[tb : tb + cnt]
                    )

    return out


def choose_qsa_splitk(num_rows: int, max_kv_len: int, aiv_cores: int) -> int:
    """Choose Split-K factor for `qsa_paged_gqa_gated` to saturate AIV cores on low batch."""
    if num_rows <= 0 or num_rows > 16 or max_kv_len <= 128:
        return 1
    max_by_cores = max(1, aiv_cores // num_rows)
    max_by_pages = max(1, ((max_kv_len + 15) // 16) // 2)
    return min(max_by_cores, max_by_pages, 16)


__all__ = [
    "QsaSparsePrefillPlan",
    "Qwen4AscendOps",
    "Qwen4MixMoeWorkspace",
    "Qwen4WyPrefillGroup",
    "build_qwen4_contig_kv_slots_i64",
    "build_qwen4_neox_cos_sin_table",
    "build_qwen4_qsa_sparse_prefill_plan",
    "build_qwen4_wy_prefill_plan",
    "cast_weight_nz",
    "choose_qsa_splitk",
    "get_qwen4_ascend_ops",
    "pack_qwen4_prequant_w8a8_nz",
    "quant_pack_qwen4_w8a8_nz",
    "qwen4_gdn_chunk_prefill_npu",
    "qwen4_gdn_wy_prefill_npu",
    "qwen4_moe_bf16_grouped_matmul",
    "qwen4_moe_w8a8_grouped_matmul",
    "qwen4_qsa_prefill_dense_fia",
    "qwen4_qsa_prefill_sparse_fia",
]
