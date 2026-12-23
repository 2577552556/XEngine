# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Zero-vLLM native SM120 compute operators for DeepSeek-V4.1-Flash (`deepseek_v41`).

Replaces every `vllm` runtime/kernel dependency on NVIDIA SM120 (RTX 6000D, CC 12.0)
with direct calls to standalone `flashinfer` / `b12x` primitives and custom Triton
kernels:
1. `Sm120WorkspaceArena` — explicit caller-owned GPU scratch buffer (eliminates
   `vllm.v1.worker.workspace.WorkspaceManager` and `lock_workspace()` crashes).
2. `Mxfp8LinearWeight` / `mxfp8_linear` — direct `flashinfer.gemm.mm_mxfp8` +
   `mxfp8_quantize` over native checkpoint `F8_E4M3` + `F8_E8M0` block-32 weights.
3. `B12xMxfp4MoeLayer` — direct `flashinfer.experimental.b12x.moe.fused_moe`
   (`fp4_e8m0_k32`, `W13Layout("w31")`, `ActivationMode.A8`, `swiglu_limit=10.0`).
4. Native SM120 Triton kernels for RMSNorm, interleaved YaRN/SWA RoPE (forward &
   inverse), 4-stream MHC + 20-iter Sinkhorn-Knopp (`mhc_mixes_sinkhorn`,
   `mhc_pre_rmsnorm`, `mhc_post`), `sqrtsoftplus` MoE router Top-K, zero-copy
   UVA pinned-host Engram V2 lookup/dequant & gated residual, paged Lightning
   Indexer scoring / candidate-block masking / Top-512 slot selection, and
   Split-K unified SWA-128 + Sparse MLA TopK-512 attention with fused `attn_sink`.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Explicit Caller-Owned GPU Scratch Arena (Replaces vLLM WorkspaceManager)
# ---------------------------------------------------------------------------


class Sm120WorkspaceArena:
    """Explicit pre-allocated GPU byte arena with 256-byte aligned sub-slicing.

    Unlike `vllm.v1.worker.workspace.WorkspaceManager`, capacity is sized up
    front from `(max_seqs, max_model_len, max_step_tokens)` and sliced without
    global locks or graph-capture mutation traps.
    """

    def __init__(self, nbytes: int, device: torch.device) -> None:
        aligned = ((max(int(nbytes), 256) + 255) // 256) * 256
        self.device = device
        self.nbytes = aligned
        self._buf = torch.empty((aligned,), dtype=torch.uint8, device=device)

    def view(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        offset_bytes: int = 0,
    ) -> torch.Tensor:
        elem_size = torch.tensor([], dtype=dtype).element_size()
        numel = 1
        for d in shape:
            numel *= int(d)
        need = numel * elem_size
        off = ((int(offset_bytes) + 255) // 256) * 256
        if off + need > self.nbytes:
            raise RuntimeError(
                f"Sm120WorkspaceArena overflow: need {off + need} bytes "
                f"(offset={off}, shape={shape}, dtype={dtype}), capacity={self.nbytes}"
            )
        return self._buf[off : off + need].view(dtype).view(shape)


# ---------------------------------------------------------------------------
# 2. Native MXFP8 Block-32 UE8M0 Linear (`flashinfer.gemm.mm_mxfp8`)
# ---------------------------------------------------------------------------


@dataclass
class Mxfp8LinearWeight:
    """Block-32 (`[N//32, K//32]` UE8M0) FP8 linear weight prepared for `mm_mxfp8`."""

    weight_fp8: torch.Tensor  # [N, K] float8_e4m3fn (contiguous)
    weight_sf_swizzled: torch.Tensor  # swizzled UE8M0 scale buffer for mm_mxfp8
    out_features: int
    in_features: int


def prepare_mxfp8_linear_weight(
    weight_fp8_cpu: torch.Tensor,
    scale_ue8m0_cpu: torch.Tensor,
    *,
    device: torch.device,
    pad_k: int = 0,
) -> Mxfp8LinearWeight:
    """Upload checkpoint `[N, K]` E4M3 weight + `[N//32, K//32]` UE8M0 scale to SM120."""
    from flashinfer.quantization import block_scale_interleave

    out_f, in_f = int(weight_fp8_cpu.shape[0]), int(weight_fp8_cpu.shape[1])
    w_gpu = (
        weight_fp8_cpu.contiguous()
        .view(torch.float8_e4m3fn)
        .to(device=device, non_blocking=False)
    )
    sc_u8 = scale_ue8m0_cpu.contiguous().view(torch.uint8).to(device=device, non_blocking=False)
    if sc_u8.shape[0] * 32 == out_f:
        sc_row = sc_u8.repeat_interleave(32, dim=0).contiguous()
    elif sc_u8.shape[0] == out_f:
        sc_row = sc_u8.contiguous()
    else:
        raise ValueError(
            f"Unexpected FP8 scale shape {tuple(sc_u8.shape)} for weight {(out_f, in_f)}"
        )
    if sc_row.shape[1] * 32 != in_f:
        raise ValueError(
            f"Expected K/32={in_f // 32} scale cols for weight {(out_f, in_f)}, got {sc_row.shape[1]}"
        )
    if pad_k:
        if pad_k < 0 or pad_k % 32:
            raise ValueError("MXFP8 padding must consist of complete 32-element blocks")
        # UE8M0 encodes unity as 127. Pad before swizzling the scale tiles.
        w_gpu = F.pad(w_gpu.view(torch.uint8), (0, pad_k)).view(torch.float8_e4m3fn)
        sc_row = F.pad(sc_row, (0, pad_k // 32), value=127)
        in_f += pad_k
    sf_swz = block_scale_interleave(sc_row)
    return Mxfp8LinearWeight(
        weight_fp8=w_gpu,
        weight_sf_swizzled=sf_swz,
        out_features=out_f,
        in_features=in_f,
    )


def dequant_fp8_block32_to_bf16(
    weight_cpu: torch.Tensor,
    scale_cpu: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Dequantize small FP8 block-32 UE8M0 weights (or plain BF16) onto GPU BF16."""
    if scale_cpu is None:
        return weight_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=False).contiguous()
    w_f32 = (
        weight_cpu.contiguous()
        .view(torch.float8_e4m3fn)
        .to(device=device, non_blocking=False)
        .float()
    )
    sc_u8 = scale_cpu.contiguous().view(torch.uint8).to(device=device, non_blocking=False)
    sc_f32 = torch.exp2(sc_u8.float() - 127.0)
    if sc_f32.shape[0] < w_f32.shape[0]:
        sc_f32 = sc_f32.repeat_interleave(w_f32.shape[0] // sc_f32.shape[0], dim=0)
    if sc_f32.shape[1] < w_f32.shape[1]:
        sc_f32 = sc_f32.repeat_interleave(w_f32.shape[1] // sc_f32.shape[1], dim=1)
    return (w_f32 * sc_f32).to(torch.bfloat16).contiguous()


def quantize_mxfp8_activations(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` BF16 activations into MXFP8 + swizzled UE8M0 scales."""
    from flashinfer.quantization import mxfp8_quantize

    x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    return mxfp8_quantize(x_2d, is_sf_swizzled_layout=True)


def mxfp8_linear_from_quant(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w: Mxfp8LinearWeight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM120 MXFP8 Tensor Core GEMM from pre-quantized `(x_fp8, x_sf)`."""
    import flashinfer.gemm as fi_gemm

    res = fi_gemm.mm_mxfp8(
        x_fp8,
        w.weight_fp8.T,
        x_sf,
        w.weight_sf_swizzled,
        out_dtype=torch.bfloat16,
        out=out,
    )
    return res


def mxfp8_linear(
    x_bf16: torch.Tensor,
    w: Mxfp8LinearWeight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize `[M, K]` BF16 input to MXFP8 and execute SM120 `mm_mxfp8`."""
    x_fp8, x_sf = quantize_mxfp8_activations(x_bf16)
    return mxfp8_linear_from_quant(x_fp8, x_sf, w, out=out)


# ---------------------------------------------------------------------------
# 3. Native SM120 MXFP4 Fused MoE (`flashinfer.experimental.b12x.moe.fused_moe`)
# ---------------------------------------------------------------------------


def mxfp4_effective_intermediate(inter_per_rank: int) -> int:
    """Pad intermediate dimension when `inter % 128` falls in `(0, 64)` (e.g. 288 -> 320)."""
    i0 = int(inter_per_rank)
    return (i0 & ~127) + 64 if 0 < (i0 & 127) < 64 else i0


@dataclass
class B12xMxfp4MoeWeights:
    """Prepared `b12x` MXFP4 (`fp4_e8m0_k32`, `W13Layout('w31')`) experts for one layer."""

    prepared_experts: Any
    num_experts: int
    hidden_size: int
    eff_inter_size: int
    top_k: int


def prepare_b12x_mxfp4_moe_weights(
    w13_packed_u8: torch.Tensor,
    w13_scale_u8: torch.Tensor,
    w2_packed_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    *,
    num_experts: int,
    hidden_size: int,
    inter_per_rank: int,
    top_k: int,
    swiglu_limit: float = 10.0,
) -> B12xMxfp4MoeWeights:
    """Prepare `[gate, up]` MXFP4 experts for direct `b12x.moe.fused_moe` execution.

    Expects `w13_packed_u8` shaped `(E, 2 * inter_per_rank, hidden // 2)` with
    `w1` (gate) in `[:inter_per_rank]` and `w3` (up) in `[inter_per_rank:]`,
    which maps to `b12x` `W13Layout('w31')`.
    """
    device = w13_packed_u8.device
    i0 = int(inter_per_rank)
    eff_i = mxfp4_effective_intermediate(i0)
    if eff_i != i0:
        os.environ.setdefault("B12X_W4A8_TINY_DECODE", "0")
    from xengine_worker.kernels_sm120.b12x_w4a8_compact import (
        install_b12x_w4a8_compact_kernels,
    )

    install_b12x_w4a8_compact_kernels()
    import flashinfer.experimental.b12x.moe.fused_moe as b_moe

    if eff_i != i0:
        w13 = torch.zeros((num_experts, 2 * eff_i, hidden_size // 2), dtype=torch.uint8, device=device)
        w13[:, :i0, :] = w13_packed_u8[:, :i0, :]
        w13[:, eff_i : eff_i + i0, :] = w13_packed_u8[:, i0:, :]
        s13 = torch.zeros((num_experts, 2 * eff_i, hidden_size // 32), dtype=torch.uint8, device=device)
        s13[:, :i0, :] = w13_scale_u8[:, :i0, :]
        s13[:, eff_i : eff_i + i0, :] = w13_scale_u8[:, i0:, :]
        w2 = torch.zeros((num_experts, hidden_size, eff_i // 2), dtype=torch.uint8, device=device)
        w2[:, :, : i0 // 2] = w2_packed_u8
        s2 = torch.zeros((num_experts, hidden_size, eff_i // 32), dtype=torch.uint8, device=device)
        s2[:, :, : i0 // 32] = w2_scale_u8
    else:
        w13 = w13_packed_u8.contiguous()
        s13 = w13_scale_u8.contiguous()
        w2 = w2_packed_u8.contiguous()
        s2 = w2_scale_u8.contiguous()

    wplan = b_moe.plan_weights(
        source=b_moe.PackedSource(
            format=b_moe.PackedSourceFormat("fp4_e8m0_k32"),
            w13_layout=b_moe.W13Layout("w31"),
        ),
        activation=b_moe.ActivationSpec(
            mode=b_moe.ActivationMode.A8,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=float(swiglu_limit) if swiglu_limit > 0.0 else None,
        ),
        geometry=b_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=eff_i,
        ),
    )
    unit = torch.ones((num_experts,), dtype=torch.float32, device=device)
    prepared = b_moe.prepare_weights(
        plan=wplan,
        weights=b_moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=unit,
            w2_global_scales=unit,
            input_scale=unit,
            intermediate_scale=unit,
            immutable_input_scales=True,
        ),
    )
    return B12xMxfp4MoeWeights(
        prepared_experts=prepared,
        num_experts=num_experts,
        hidden_size=hidden_size,
        eff_inter_size=eff_i,
        top_k=top_k,
    )


@triton.jit
def _mark_local_experts(ids, active, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(ids + offsets, mask=offsets < n, other=-1)
    tl.atomic_xchg(active + tl.maximum(slot, 0), 1, mask=slot >= 0, sem="relaxed")


@triton.jit
def _copy_active_experts(src, dst, active, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    slot = tl.program_id(1)
    if tl.load(active + slot) != 0:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        off = slot * WORDS + i
        tl.store(dst + off, tl.load(src + off, mask=i < WORDS, other=0), mask=i < WORDS)


def stage_local_experts(
    ids: torch.Tensor,
    active: torch.Tensor,
    sources: tuple[torch.Tensor, torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Copy only EP-local slots on the consumer stream. Non-local IDs are -1."""
    active.zero_()
    _mark_local_experts[(triton.cdiv(ids.numel(), 256),)](ids, active, ids.numel(), BLOCK=256)
    for src, dst in zip(sources, targets, strict=True):
        words = src[0].numel() // 4
        _copy_active_experts[(triton.cdiv(words, 1024), active.numel())](
            src.view(torch.int32), dst.view(torch.int32), active, words, BLOCK=1024
        )


class B12xMxfp4MoeExecutor:
    """Per-layer `b12x` MoE execution plans sharing one pre-allocated GPU scratch pool."""

    def __init__(
        self,
        layer_weights: list[B12xMxfp4MoeWeights] | B12xMxfp4MoeWeights,
        *,
        max_tokens: int,
        warmup_token_counts: tuple[int, ...],
        device: torch.device,
    ) -> None:
        weights_list = (
            layer_weights if isinstance(layer_weights, list) else [layer_weights]
        )
        if any(w.eff_inter_size < 1024 for w in weights_list):
            os.environ.setdefault("B12X_W4A8_TINY_DECODE", "0")
        from xengine_worker.kernels_sm120.b12x_w4a8_compact import (
            install_b12x_w4a8_compact_kernels,
        )

        install_b12x_w4a8_compact_kernels()
        import flashinfer.experimental.b12x.moe.fused_moe as b_moe

        self._b_moe = b_moe
        self.max_tokens = int(max_tokens)
        self._eplans: dict[int, Any] = {}
        first_eplan: Any = None
        for w in weights_list:
            ep = b_moe.plan_execution(
                experts=w.prepared_experts,
                capacity=b_moe.ExecutionCapacity(
                    max_tokens=self.max_tokens,
                    top_k=w.top_k,
                    warmup_token_counts=warmup_token_counts,
                    route_num_experts=0,
                ),
                routing=b_moe.RoutingSpec(apply_router_weight_on_input=False),
            )
            self._eplans[id(w)] = ep
            if first_eplan is None:
                first_eplan = ep
        assert first_eplan is not None
        self.scratch = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in first_eplan.scratch_specs()
        )
        # Pre-warm every declared token count on layer 0 so serving never incurs
        # runtime `_CompositePlan` preparation pauses.
        if weights_list:
            w0 = weights_list[0]
            max_w = max(
                (int(c) for c in warmup_token_counts if 0 < int(c) <= self.max_tokens),
                default=1,
            )
            dummy_x = torch.zeros((max_w, w0.hidden_size), dtype=torch.bfloat16, device=device)
            dummy_out = torch.empty_like(dummy_x)
            dummy_wts = torch.full(
                (max_w, w0.top_k), 1.0 / w0.top_k, dtype=torch.float32, device=device
            )
            dummy_ids = (
                torch.arange(w0.top_k, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .expand(max_w, w0.top_k)
                .contiguous()
            )
            for cnt in warmup_token_counts:
                c_i = int(cnt)
                if 0 < c_i <= self.max_tokens:
                    self.run(dummy_x[:c_i], w0, dummy_wts[:c_i], dummy_ids[:c_i], dummy_out[:c_i])
            del dummy_x, dummy_out, dummy_wts, dummy_ids

    def run(
        self,
        x_bf16: torch.Tensor,
        weights: B12xMxfp4MoeWeights,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        eplan = self._eplans[id(weights)]
        binding = self._b_moe.bind(
            eplan,
            scratch=self.scratch,
            a=x_bf16,
            experts=weights.prepared_experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out,
            input_scales_static=True,
        )
        binding.run()
        return out


# ---------------------------------------------------------------------------
# 4. Native SM120 Triton Kernels: RMSNorm, Interleaved RoPE, MHC + Sinkhorn
# ---------------------------------------------------------------------------


@triton.jit
def _rmsnorm_bf16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x,
    stride_o,
    dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < dim
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / float(dim)
    inv = tl.rsqrt(ms + eps)
    tl.store(out_ptr + row * stride_o + offs, (x * inv * w).to(tl.bfloat16), mask=mask)


def rmsnorm_bf16_sm120(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-20,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    x_2d = x.reshape(-1, dim)
    rows = int(x_2d.shape[0])
    dst = x_2d if out is None else out.reshape(rows, dim)
    if rows == 0:
        return dst.view(orig_shape)
    block_d = triton.next_power_of_2(dim)
    _rmsnorm_bf16_kernel[(rows,)](
        x_2d,
        weight,
        dst,
        x_2d.stride(0),
        dst.stride(0),
        dim=dim,
        BLOCK_D=block_d,
        eps=float(eps),
        num_warps=8 if block_d >= 4096 else 4,
    )
    return dst.view(orig_shape)


@triton.jit
def _apply_rope_interleaved_kernel(
    x_ptr,
    cos_sin_ptr,
    pos_ptr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    HALF_R: tl.constexpr,
    INVERSE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    pos = tl.maximum(pos, 0)
    k = tl.arange(0, HALF_R)
    cs_base = cos_sin_ptr + pos * rope_dim
    c = tl.load(cs_base + 2 * k).to(tl.float32)
    s = tl.load(cs_base + 2 * k + 1).to(tl.float32)
    if INVERSE:
        s = -s

    # DeepSeek-V4.1 applies interleaved RoPE to the trailing `rope_dim=64` dims of `head_dim`.
    x_base = x_ptr + (row * num_heads + head) * head_dim + (head_dim - rope_dim)
    x0 = tl.load(x_base + 2 * k).to(tl.float32)
    x1 = tl.load(x_base + 2 * k + 1).to(tl.float32)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    tl.store(x_base + 2 * k, y0.to(tl.bfloat16))
    tl.store(x_base + 2 * k + 1, y1.to(tl.bfloat16))


def apply_rope_inplace_sm120(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    rope_dim: int = 64,
    inverse: bool = False,
) -> None:
    """Apply interleaved RoPE in-place on the trailing `rope_dim` of `[rows, heads, head_dim]`."""
    rows, num_heads, head_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if rows == 0:
        return
    _apply_rope_interleaved_kernel[(rows, num_heads)](
        x,
        cos_sin,
        positions_i32,
        num_heads=num_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        HALF_R=rope_dim // 2,
        INVERSE=bool(inverse),
        num_warps=2,
    )


@triton.jit
def _mhc_sinkhorn_from_proj_kernel(
    raw_proj_ptr,
    inv_rms_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    pre_out_ptr,
    post_out_ptr,
    comb_out_ptr,
    hc_eps: tl.constexpr,
    sinkhorn_iters: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
    sc0 = tl.load(hc_scale_ptr + 0).to(tl.float32)
    sc1 = tl.load(hc_scale_ptr + 1).to(tl.float32)
    sc2 = tl.load(hc_scale_ptr + 2).to(tl.float32)

    p_base = raw_proj_ptr + row * 24
    j4 = tl.arange(0, 4)
    r_pre = tl.load(p_base + j4).to(tl.float32) * inv_rms
    b_pre = tl.load(hc_base_ptr + j4).to(tl.float32)
    pre_v = tl.sigmoid(r_pre * sc0 + b_pre) + hc_eps
    tl.store(pre_out_ptr + row * 4 + j4, pre_v)

    r_post = tl.load(p_base + 4 + j4).to(tl.float32) * inv_rms
    b_post = tl.load(hc_base_ptr + 4 + j4).to(tl.float32)
    post_v = 2.0 * tl.sigmoid(r_post * sc1 + b_post)
    tl.store(post_out_ptr + row * 4 + j4, post_v)

    # 4x4 doubly-stochastic Sinkhorn-Knopp matrix
    j_idx = tl.arange(0, 4)[:, None]
    k_idx = tl.arange(0, 4)[None, :]
    flat = 8 + j_idx * 4 + k_idx
    raw_c = tl.load(p_base + flat).to(tl.float32) * inv_rms
    base_c = tl.load(hc_base_ptr + flat).to(tl.float32)
    logits = raw_c * sc2 + base_c
    rmax = tl.max(logits, axis=1)[:, None]
    mat = tl.exp(logits - rmax)
    mat = mat / tl.sum(mat, axis=1)[:, None] + hc_eps
    # Initial column norm + (sinkhorn_iters - 1) row+col steps (exact match to 20_norm_mhc_rope.cu)
    mat = mat / (tl.sum(mat, axis=0)[None, :] + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        mat = mat / (tl.sum(mat, axis=1)[:, None] + hc_eps)
        mat = mat / (tl.sum(mat, axis=0)[None, :] + hc_eps)
    tl.store(comb_out_ptr + row * 16 + j_idx * 4 + k_idx, mat)


@triton.jit
def _mhc_pre_rmsnorm_kernel(
    h_ptr,
    pre_mix_ptr,
    norm_w_ptr,
    out_ptr,
    hidden_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    norm_eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    p0 = tl.load(pre_mix_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(pre_mix_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(pre_mix_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(pre_mix_ptr + row * 4 + 3).to(tl.float32)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < hidden_dim
    hb = h_ptr + row * 4 * hidden_dim
    v = (
        p0 * tl.load(hb + 0 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
        + p1 * tl.load(hb + 1 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
        + p2 * tl.load(hb + 2 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
        + p3 * tl.load(hb + 3 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
    )
    ms = tl.sum(v * v, axis=0) / float(hidden_dim)
    inv = tl.rsqrt(ms + norm_eps)
    w = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * hidden_dim + offs, (v * inv * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_post_kernel(
    sub_ptr,
    h_ptr,
    post_mix_ptr,
    comb_ptr,
    out_ptr,
    hidden_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d_tile = tl.program_id(1).to(tl.int64)
    offs = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < hidden_dim

    sub = tl.load(sub_ptr + row * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
    hb = h_ptr + row * 4 * hidden_dim
    h0 = tl.load(hb + 0 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
    h1 = tl.load(hb + 1 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
    h2 = tl.load(hb + 2 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)
    h3 = tl.load(hb + 3 * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)

    ob = out_ptr + row * 4 * hidden_dim
    cb = comb_ptr + row * 16
    pb = post_mix_ptr + row * 4
    # Official DeepSeek-V4.1 `Block.hc_post`: `sum_i comb[i, s] * h[i] + post[s] * sub`
    # (column `s` of `comb`, matching `torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)`).
    for s in tl.static_range(4):
        c0 = tl.load(cb + 0 * 4 + s).to(tl.float32)
        c1 = tl.load(cb + 1 * 4 + s).to(tl.float32)
        c2 = tl.load(cb + 2 * 4 + s).to(tl.float32)
        c3 = tl.load(cb + 3 * 4 + s).to(tl.float32)
        ps = tl.load(pb + s).to(tl.float32)
        val = c0 * h0 + c1 * h1 + c2 * h2 + c3 * h3 + ps * sub
        tl.store(ob + s * hidden_dim + offs, val.to(tl.bfloat16), mask=mask)


@triton.jit
def _row_inv_rms_bf16_kernel(
    x_ptr,
    inv_rms_out_ptr,
    dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sq = 0.0
    for off in range(0, dim, BLOCK_D):
        offs = off + tl.arange(0, BLOCK_D)
        mask = offs < dim
        v = tl.load(x_ptr + row * dim + offs, mask=mask, other=0.0).to(tl.float32)
        sq += tl.sum(v * v, axis=0)
    tl.store(inv_rms_out_ptr + row, tl.rsqrt(sq / float(dim) + eps))


_MHC_PROJ_SPLITS = 32


@triton.jit(do_not_specialize=["m"])
def _mhc_proj_sq_tc_kernel(
    x_ptr,
    w_ptr,
    mul_out_ptr,
    sqr_out_ptr,
    m,
    k: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    """Single-pass batch-invariant BF16 Tensor-Core mHC projection + sum-of-squares."""
    i = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    j = tl.arange(0, 32).to(tl.int64)
    j_mask = j < 24
    i_mask = i < m
    acc = tl.zeros((BM, 32), dtype=tl.float32)
    sq = tl.zeros((BM,), dtype=tl.float32)
    k_slice = k // S
    base_k = split * k_slice
    for off in range(0, k_slice, BK):
        r = base_k + off + tl.arange(0, BK).to(tl.int64)
        a = tl.load(x_ptr + i[:, None] * k + r[None, :], mask=i_mask[:, None], other=0.0).to(
            tl.bfloat16
        )
        af = a.to(tl.float32)
        sq += tl.sum(af * af, axis=1)
        b = tl.load(w_ptr + j[:, None] * k + r[None, :], mask=j_mask[:, None], other=0.0).to(
            tl.bfloat16
        )
        acc = tl.dot(a, tl.trans(b), acc)
    m64 = m.to(tl.int64)
    tl.store(
        mul_out_ptr + (split * m64 + i[:, None]) * 24 + j[None, :],
        acc,
        mask=i_mask[:, None] & j_mask[None, :],
    )
    tl.store(sqr_out_ptr + split * m64 + i, sq, mask=i_mask)


def mhc_mixes_sinkhorn_sm120(
    h_stream: torch.Tensor,
    hc_fn_bf16: torch.Tensor,
    hc_scale_f32: torch.Tensor,
    hc_base_f32: torch.Tensor,
    *,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    raw_proj_buf: torch.Tensor,
    inv_rms_buf: torch.Tensor,
    mul_buf: torch.Tensor | None = None,
    sqr_buf: torch.Tensor | None = None,
    norm_eps: float = 1.0e-20,
    hc_eps: float = 1.0e-6,
    sinkhorn_iters: int = 20,
) -> None:
    """Compute 4-stream MHC `(pre, post, comb)` using batch-invariant SM120 TC + Sinkhorn."""
    rows = int(h_stream.shape[0])
    if rows == 0:
        return
    h_flat = h_stream.view(rows, -1)
    dim = int(h_flat.shape[1])
    if (
        dim == 20480
        and hc_fn_bf16.shape == (24, 20480)
        and h_flat.dtype == torch.bfloat16
        and hc_fn_bf16.dtype == torch.bfloat16
        and h_flat.is_contiguous()
        and hc_fn_bf16.is_contiguous()
    ):
        from xengine_worker.kernels_sm120.shm_allreduce import get_host_mapped_allreduce_extension

        splits = _MHC_PROJ_SPLITS
        bm = 16 if rows < 512 else 32
        need_mul = splits * rows * 24
        need_sqr = splits * rows
        if mul_buf is not None and mul_buf.numel() >= need_mul:
            mul_v = mul_buf.view(-1)[:need_mul].view(splits, rows, 24)
        else:
            mul_v = torch.empty((splits, rows, 24), dtype=torch.float32, device=h_flat.device)
        if sqr_buf is not None and sqr_buf.numel() >= need_sqr:
            sqr_v = sqr_buf.view(-1)[:need_sqr].view(splits, rows)
        else:
            sqr_v = torch.empty((splits, rows), dtype=torch.float32, device=h_flat.device)
        _mhc_proj_sq_tc_kernel[(triton.cdiv(rows, bm), splits)](
            h_flat,
            hc_fn_bf16,
            mul_v,
            sqr_v,
            rows,
            k=dim,
            BM=bm,
            BK=64,
            S=splits,
            num_warps=2,
            num_stages=3,
        )
        ext = get_host_mapped_allreduce_extension()
        ext.launch_mhc_sinkhorn_stats(
            mul_v,
            sqr_v,
            hc_scale_f32,
            hc_base_f32,
            post_out[:rows],
            comb_out[:rows],
            pre_out[:rows],
            dim,
            float(norm_eps),
            float(hc_eps),
            float(hc_eps),
            2.0,
            int(sinkhorn_iters),
            1,
            torch.cuda.current_stream(h_flat.device).cuda_stream,
        )
        return
    _row_inv_rms_bf16_kernel[(rows,)](
        h_flat, inv_rms_buf[:rows], dim=dim, BLOCK_D=4096, eps=float(norm_eps), num_warps=8
    )
    stable_mm(h_flat, hc_fn_bf16, raw_proj_buf[:rows], 64)
    _mhc_sinkhorn_from_proj_kernel[(rows,)](
        raw_proj_buf[:rows],
        inv_rms_buf[:rows],
        hc_scale_f32,
        hc_base_f32,
        pre_out[:rows],
        post_out[:rows],
        comb_out[:rows],
        hc_eps=float(hc_eps),
        sinkhorn_iters=int(sinkhorn_iters),
        num_warps=1,
    )


def mhc_pre_rmsnorm_sm120(
    h_stream: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    out: torch.Tensor,
    norm_eps: float = 1.0e-20,
) -> torch.Tensor:
    rows = int(h_stream.shape[0])
    hidden_dim = int(h_stream.shape[2])
    if rows == 0:
        return out[:0]
    block_d = triton.next_power_of_2(hidden_dim)
    _mhc_pre_rmsnorm_kernel[(rows,)](
        h_stream,
        pre_mix,
        norm_weight,
        out,
        hidden_dim=hidden_dim,
        BLOCK_D=block_d,
        norm_eps=float(norm_eps),
        num_warps=8,
    )
    return out


@triton.jit
def _fused_qkv_norm_rope_kvstore_swa_kernel(
    wqa_kv_ptr,
    stride_wqa,
    q_norm_w_ptr,
    kv_norm_w_ptr,
    cos_sin_ptr,
    pos_ptr,
    qr_out_ptr,
    stride_qr,
    kv_arena_ptr,
    swa_write_slots_ptr,
    layer_swa_base,
    valid_swa_ptr,
    base_swa_win_slots_ptr,
    topk_dst_ptr,
    stride_topk,
    q_dim: tl.constexpr,
    kv_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)

    if task == 0:
        offs_q = tl.arange(0, BLOCK_Q)
        mask_q = offs_q < q_dim
        xq = tl.load(wqa_kv_ptr + row * stride_wqa + offs_q, mask=mask_q, other=0.0).to(tl.float32)
        wq = tl.load(q_norm_w_ptr + offs_q, mask=mask_q, other=0.0).to(tl.float32)
        ms_q = tl.sum(xq * xq, axis=0) / float(q_dim)
        inv_q = tl.rsqrt(ms_q + eps)
        tl.store(qr_out_ptr + row * stride_qr + offs_q, (xq * inv_q * wq).to(tl.bfloat16), mask=mask_q)
    elif task == 1:
        offs_kv = tl.arange(0, BLOCK_KV)
        mask_kv = offs_kv < kv_dim
        xkv = tl.load(
            wqa_kv_ptr + row * stride_wqa + q_dim + offs_kv, mask=mask_kv, other=0.0
        ).to(tl.float32)
        wkv = tl.load(kv_norm_w_ptr + offs_kv, mask=mask_kv, other=0.0).to(tl.float32)
        ms_kv = tl.sum(xkv * xkv, axis=0) / float(kv_dim)
        inv_kv = tl.rsqrt(ms_kv + eps)
        normed_bf16 = (xkv * inv_kv * wkv).to(tl.bfloat16)

        dst_slot = layer_swa_base.to(tl.int64) + tl.load(swa_write_slots_ptr + row).to(tl.int64)
        dst_base = kv_arena_ptr + dst_slot * kv_dim
        non_rope_dim: tl.constexpr = kv_dim - rope_dim
        tl.store(dst_base + offs_kv, normed_bf16, mask=offs_kv < non_rope_dim)

        pos = tl.maximum(tl.load(pos_ptr + row).to(tl.int64), 0)
        pair_k = tl.arange(0, BLOCK_KV // 2)
        pair_mask = pair_k < (rope_dim // 2)
        cs_base = cos_sin_ptr + pos * rope_dim
        c = tl.load(cs_base + 2 * pair_k, mask=pair_mask, other=1.0).to(tl.float32)
        s = tl.load(cs_base + 2 * pair_k + 1, mask=pair_mask, other=0.0).to(tl.float32)

        r_idx0 = non_rope_dim + 2 * pair_k
        r_idx1 = r_idx0 + 1
        x0_raw = tl.load(
            wqa_kv_ptr + row * stride_wqa + q_dim + r_idx0, mask=pair_mask, other=0.0
        ).to(tl.float32)
        x1_raw = tl.load(
            wqa_kv_ptr + row * stride_wqa + q_dim + r_idx1, mask=pair_mask, other=0.0
        ).to(tl.float32)
        w0 = tl.load(kv_norm_w_ptr + r_idx0, mask=pair_mask, other=0.0).to(tl.float32)
        w1 = tl.load(kv_norm_w_ptr + r_idx1, mask=pair_mask, other=0.0).to(tl.float32)
        x0 = (x0_raw * inv_kv * w0).to(tl.bfloat16).to(tl.float32)
        x1 = (x1_raw * inv_kv * w1).to(tl.bfloat16).to(tl.float32)
        tl.store(dst_base + r_idx0, (x0 * c - x1 * s).to(tl.bfloat16), mask=pair_mask)
        tl.store(dst_base + r_idx1, (x0 * s + x1 * c).to(tl.bfloat16), mask=pair_mask)
    else:
        offs_w = tl.arange(0, 128)
        v_flag = tl.load(valid_swa_ptr + row * 128 + offs_w).to(tl.int1)
        b_slot = tl.load(base_swa_win_slots_ptr + row * 128 + offs_w).to(tl.int64)
        out_slot = tl.where(v_flag, (layer_swa_base.to(tl.int64) + b_slot).to(tl.int32), -1)
        tl.store(topk_dst_ptr + row * stride_topk + offs_w, out_slot)


def fused_qkv_norm_rope_kvstore_swa_sm120(
    wqa_kv_out: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    pos_i32: torch.Tensor,
    *,
    qr_out: torch.Tensor,
    kv_arena: torch.Tensor,
    swa_write_base: torch.Tensor,
    layer_swa_base: int,
    valid_swa: torch.Tensor,
    base_swa_win_slots: torch.Tensor,
    topk_dst: torch.Tensor,
    q_lora_rank: int = 1280,
    head_dim: int = 512,
    rope_dim: int = 64,
    eps: float = 1.0e-20,
) -> None:
    rows = int(wqa_kv_out.shape[0])
    if rows == 0:
        return
    _fused_qkv_norm_rope_kvstore_swa_kernel[(rows, 3)](
        wqa_kv_out,
        wqa_kv_out.stride(0),
        q_norm_weight,
        kv_norm_weight,
        cos_sin,
        pos_i32,
        qr_out,
        qr_out.stride(0),
        kv_arena,
        swa_write_base,
        int(layer_swa_base),
        valid_swa,
        base_swa_win_slots,
        topk_dst,
        topk_dst.stride(0),
        q_dim=q_lora_rank,
        kv_dim=head_dim,
        rope_dim=rope_dim,
        BLOCK_Q=triton.next_power_of_2(q_lora_rank),
        BLOCK_KV=triton.next_power_of_2(head_dim),
        eps=float(eps),
        num_warps=4,
    )


def mhc_post_sm120(
    sub_out: torch.Tensor,
    h_stream: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    rows = int(h_stream.shape[0])
    hidden_dim = int(h_stream.shape[2])
    if rows == 0:
        return out[:0]
    block_d = 1024
    grid = (rows, triton.cdiv(hidden_dim, block_d))
    _mhc_post_kernel[grid](
        sub_out,
        h_stream,
        post_mix,
        comb_mix,
        out,
        hidden_dim=hidden_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def mhc_post_collapse_rmsnorm_sm120(
    sub_out: torch.Tensor,
    h_stream: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    post_only: bool = False,
    norm_eps: float = 1.0e-20,
) -> torch.Tensor | None:
    """In-place fused 4-stream mHC post update + stream collapse + RMSNorm on SM120."""
    rows = int(h_stream.shape[0])
    if rows == 0:
        return None if out is None else out[:0]
    hc_mult = int(h_stream.shape[1])
    hidden_dim = int(h_stream.shape[2])
    if (
        hc_mult == 4
        and hidden_dim == 5120
        and sub_out.dtype == torch.bfloat16
        and h_stream.dtype == torch.bfloat16
        and sub_out.is_contiguous()
        and h_stream.is_contiguous()
    ):
        from xengine_worker.kernels_sm120.shm_allreduce import get_host_mapped_allreduce_extension

        ext = get_host_mapped_allreduce_extension()
        stream_handle = torch.cuda.current_stream(h_stream.device).cuda_stream
        if post_only:
            ext.launch_mhc_post_collapse_rmsnorm(
                sub_out,
                h_stream,
                post_mix,
                comb_mix,
                post_mix,
                sub_out,
                sub_out,
                sub_out,
                float(norm_eps),
                0,
                1,
                0,
                0,
                0,
                stream_handle,
            )
            return None
        assert pre_mix is not None and norm_weight is not None and out is not None
        ext.launch_mhc_post_collapse_rmsnorm(
            sub_out,
            h_stream,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            out,
            out,
            float(norm_eps),
            0,
            0,
            0,
            0,
            0,
            stream_handle,
        )
        return out

    h_tmp = torch.empty_like(h_stream)
    mhc_post_sm120(sub_out, h_stream, post_mix, comb_mix, out=h_tmp)
    h_stream.copy_(h_tmp)
    if post_only:
        return None
    assert pre_mix is not None and norm_weight is not None and out is not None
    return mhc_pre_rmsnorm_sm120(h_stream, pre_mix, norm_weight, out=out, norm_eps=norm_eps)


# ---------------------------------------------------------------------------
# 5. DeepSeek-V4.1 Router Top-K (`sqrtsoftplus` + `bias` + optional `bias_vl`)
#    & Fused Shared-Expert Clamped SwiGLU
# ---------------------------------------------------------------------------


@triton.jit
def _ep_remap_topk_kernel(
    global_ids_ptr,
    global_wts_ptr,
    replica_counts_ptr,
    owner_ranks_ptr,
    local_slots_ptr,
    out_ids_ptr,
    out_wts_ptr,
    local_rank: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MAX_REPLICAS: tl.constexpr,
):
    """Map global routed expert IDs to local Node-Scoped EP slots with deterministic replica split."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    k_mask = k < TOP_K
    base = row * TOP_K + k
    eid = tl.load(global_ids_ptr + base, mask=k_mask, other=-1).to(tl.int32)
    wt = tl.load(global_wts_ptr + base, mask=k_mask, other=0.0).to(tl.float32)

    valid = k_mask & (eid >= 0)
    safe_eid = tl.where(valid, eid, 0)
    n_rep = tl.maximum(tl.load(replica_counts_ptr + safe_eid, mask=k_mask, other=1).to(tl.int32), 1)
    rep_idx = (row.to(tl.int32) + k.to(tl.int32)) % n_rep
    lut_off = safe_eid * MAX_REPLICAS + rep_idx
    owner = tl.load(owner_ranks_ptr + lut_off, mask=k_mask, other=-1).to(tl.int32)
    slot = tl.load(local_slots_ptr + lut_off, mask=k_mask, other=-1).to(tl.int32)

    is_local = valid & (owner == local_rank)
    tl.store(out_ids_ptr + base, tl.where(is_local, slot, -1), mask=k_mask)
    tl.store(out_wts_ptr + base, tl.where(is_local, wt, 0.0), mask=k_mask)


def ep_remap_topk_sm120(
    global_topk_ids: torch.Tensor,
    global_topk_weights: torch.Tensor,
    replica_counts: torch.Tensor,
    owner_ranks: torch.Tensor,
    local_slots: torch.Tensor,
    *,
    local_rank: int,
    out_ids: torch.Tensor,
    out_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remap `[rows, top_k]` global expert IDs to resident local EP slots (CUDA-Graph safe).

    For every `(row, k)` entry, deterministic round-robin `(row + k) % n_rep` selects
    exactly one active owner rank across the EP group, masking non-local entries to
    `(-1, 0.0)` so the existing AllReduce produces the exact global MoE sum with zero
    double-counting and zero extra `all_to_all` traffic.
    """
    rows = int(global_topk_ids.shape[0])
    top_k = int(global_topk_ids.shape[1])
    max_replicas = int(owner_ranks.shape[1])
    if rows == 0:
        return out_ids[:0], out_weights[:0]
    block_k = triton.next_power_of_2(max(1, top_k))
    _ep_remap_topk_kernel[(rows,)](
        global_topk_ids,
        global_topk_weights,
        replica_counts,
        owner_ranks,
        local_slots,
        out_ids,
        out_weights,
        local_rank=int(local_rank),
        TOP_K=top_k,
        BLOCK_K=block_k,
        MAX_REPLICAS=max_replicas,
        num_warps=1,
    )
    return out_ids[:rows], out_weights[:rows]


@triton.jit
def _dsv41_router_sqrtsoftplus_topk_kernel(
    logits_ptr,
    bias_ptr,
    bias_vl_ptr,
    img_mask_ptr,
    out_weights_ptr,
    out_indices_ptr,
    route_scale,
    HAS_VL: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """Fused `sqrt(softplus(logits)) + bias -> Top-K + renormalize` in registers."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    valid = offs < NUM_EXPERTS

    x = tl.load(logits_ptr + row * NUM_EXPERTS + offs, mask=valid, other=-1.0e30).to(tl.float32)
    # Numerically exact softplus(x, beta=1, threshold=20): x if x > 20 else log(1 + exp(x))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
    scores = tl.sqrt(tl.maximum(sp, 0.0))

    b = tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    if HAS_VL:
        is_img = tl.load(img_mask_ptr + row).to(tl.int32) != 0
        b_vl = tl.load(bias_vl_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        b = tl.where(is_img, b_vl, b)

    biased = tl.where(valid, scores + b, -1.0e30)

    w_sum = 0.0
    for k in tl.static_range(TOP_K):
        idx_k = tl.argmax(biased, axis=0)
        is_k = offs == idx_k
        sc_k = tl.sum(tl.where(is_k, scores, 0.0), axis=0)
        w_sum += sc_k
        tl.store(out_indices_ptr + row * TOP_K + k, idx_k.to(tl.int32))
        tl.store(out_weights_ptr + row * TOP_K + k, sc_k)
        biased = tl.where(is_k, -1.0e30, biased)

    inv_denom = (route_scale / tl.maximum(w_sum, 1.0e-20)) if TOP_K > 1 else route_scale
    for k in tl.static_range(TOP_K):
        sc_k = tl.load(out_weights_ptr + row * TOP_K + k)
        tl.store(out_weights_ptr + row * TOP_K + k, sc_k * inv_denom)


def dsv41_router_topk_sm120(
    x_norm: torch.Tensor,
    gate_weight_bf16: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    out_weights: torch.Tensor,
    out_indices: torch.Tensor,
    logits_buf: torch.Tensor | None = None,
    gate_bias_vl_f32: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact DeepSeek-V4.1 `sqrt(softplus(logits))` + `noaux_tc` Top-K router."""
    rows = int(x_norm.shape[0])
    if rows == 0:
        return out_weights[:0], out_indices[:0]
    num_experts = int(gate_weight_bf16.shape[0])
    if logits_buf is not None:
        logits = logits_buf[:rows]
        router_splits = 8 if int(x_norm.shape[1]) % 512 == 0 else 16
        stable_mm(x_norm, gate_weight_bf16, logits, router_splits)
    else:
        logits = F.linear(x_norm, gate_weight_bf16)

    block_e = triton.next_power_of_2(num_experts)
    has_vl = gate_bias_vl_f32 is not None and is_image_mask is not None
    _dsv41_router_sqrtsoftplus_topk_kernel[(rows,)](
        logits,
        gate_bias_f32,
        gate_bias_vl_f32 if has_vl else gate_bias_f32,
        is_image_mask if has_vl else out_indices,
        out_weights[:rows],
        out_indices[:rows],
        route_scale=float(route_scale),
        HAS_VL=has_vl,
        NUM_EXPERTS=num_experts,
        BLOCK_E=block_e,
        TOP_K=int(top_k),
        num_warps=4,
    )
    return out_weights[:rows], out_indices[:rows]


@triton.jit
def _swiglu_limit_fused_w13_kernel(
    gu_ptr,
    out_ptr,
    inter_dim: tl.constexpr,
    out_dim: tl.constexpr,
    BLOCK_I: tl.constexpr,
    swiglu_limit: tl.constexpr,
):
    """Fused clamped SwiGLU over concatenated `[gate, up]` (`[rows, 2 * inter_dim]`)."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_I)
    mask = offs < inter_dim
    base = gu_ptr + row * (2 * inter_dim)
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
    if swiglu_limit > 0.0:
        g = tl.minimum(g, swiglu_limit)
        u = tl.minimum(tl.maximum(u, -swiglu_limit), swiglu_limit)
    y = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + row * out_dim + offs, y.to(tl.bfloat16), mask=offs < out_dim)


def swiglu_limit_from_fused_w13_sm120(
    gate_up: torch.Tensor,
    *,
    out: torch.Tensor,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Compute clamped SwiGLU from fused `[rows, 2 * inter]` `[w1; w3]` projection."""
    rows = int(gate_up.shape[0])
    inter_dim = int(gate_up.shape[1]) // 2
    out_dim = int(out.shape[1])
    if gate_up.shape[1] % 2 or out_dim < inter_dim:
        raise ValueError("Expected paired gate/up projections and sufficient output width")
    if rows == 0:
        return out[:0]
    block_i = triton.next_power_of_2(out_dim)
    _swiglu_limit_fused_w13_kernel[(rows,)](
        gate_up,
        out,
        inter_dim=inter_dim,
        out_dim=out_dim,
        BLOCK_I=block_i,
        swiglu_limit=float(swiglu_limit),
        num_warps=4,
    )
    return out[:rows]


# ---------------------------------------------------------------------------
# 6. Stateless Engram V2 Zero-Copy UVA Pinned-Host Lookup + Gated Residual
# ---------------------------------------------------------------------------


@triton.jit
def _engram_lookup_dequant_uva_kernel(
    token_ids_ptr,
    lookback_ptr,
    qsl_ptr,
    row_seq_ids_ptr,
    token_map_ptr,
    mult_ptr,
    primes_ptr,
    offsets_ptr,
    embed_w_u8_ptr,
    embed_s_u8_ptr,
    out_bf16_ptr,
    vocab_start: tl.int64,
    vocab_end: tl.int64,
    pad_comp_id: tl.int64,
    vocab_size: tl.constexpr,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Zero-copy UVA pinned-host FP8xUE8M0 Engram V2 4-gram lookup (`24` heads × `256` dims).

    Grid: `(rows, 24)` where program `pid1` handles one `(ngram_idx in 0..2, head_idx in 0..7)`.
    Reads only the active local-rank shard rows over PCIe UVA (CUDA-Graph safe!).
    """
    row = tl.program_id(0).to(tl.int64)
    gh = tl.program_id(1).to(tl.int64)
    ng_idx = gh // N_HEADS  # 0 -> bigram (n=2), 1 -> trigram (n=3), 2 -> 4-gram (n=4)
    ngram_n = ng_idx + 2

    seq_id = tl.load(row_seq_ids_ptr + row).to(tl.int64)
    seq_beg = tl.load(qsl_ptr + seq_id).to(tl.int64)
    rel = row - seq_beg

    m0 = tl.load(mult_ptr + 0).to(tl.int64)
    m1 = tl.load(mult_ptr + 1).to(tl.int64)
    m2 = tl.load(mult_ptr + 2).to(tl.int64)
    m3 = tl.load(mult_ptr + 3).to(tl.int64)

    # Gather up to 4 tokens `[t_0, t_{-1}, t_{-2}, t_{-3}]` from current step or lookback[seq_id, 0..2]
    t0_raw = tl.load(token_ids_ptr + row).to(tl.int64)
    c0 = tl.load(token_map_ptr + tl.minimum(tl.maximum(t0_raw, 0), vocab_size - 1)).to(tl.int64)

    if rel >= 1:
        t1_raw = tl.load(token_ids_ptr + row - 1).to(tl.int64)
        c1 = tl.load(token_map_ptr + tl.minimum(tl.maximum(t1_raw, 0), vocab_size - 1)).to(tl.int64)
    else:
        t1_raw = tl.load(lookback_ptr + seq_id * 3 + 2).to(tl.int64)
        c1 = tl.where(
            t1_raw >= 0,
            tl.load(token_map_ptr + tl.minimum(tl.maximum(t1_raw, 0), vocab_size - 1)).to(tl.int64),
            pad_comp_id,
        )

    if rel >= 2:
        t2_raw = tl.load(token_ids_ptr + row - 2).to(tl.int64)
        c2 = tl.load(token_map_ptr + tl.minimum(tl.maximum(t2_raw, 0), vocab_size - 1)).to(tl.int64)
    elif rel == 1:
        t2_raw = tl.load(lookback_ptr + seq_id * 3 + 2).to(tl.int64)
        c2 = tl.where(
            t2_raw >= 0,
            tl.load(token_map_ptr + tl.minimum(tl.maximum(t2_raw, 0), vocab_size - 1)).to(tl.int64),
            pad_comp_id,
        )
    else:
        t2_raw = tl.load(lookback_ptr + seq_id * 3 + 1).to(tl.int64)
        c2 = tl.where(
            t2_raw >= 0,
            tl.load(token_map_ptr + tl.minimum(tl.maximum(t2_raw, 0), vocab_size - 1)).to(tl.int64),
            pad_comp_id,
        )

    if rel >= 3:
        t3_raw = tl.load(token_ids_ptr + row - 3).to(tl.int64)
        c3 = tl.load(token_map_ptr + tl.minimum(tl.maximum(t3_raw, 0), vocab_size - 1)).to(tl.int64)
    elif rel == 2:
        t3_raw = tl.load(lookback_ptr + seq_id * 3 + 2).to(tl.int64)
        c3 = tl.where(
            t3_raw >= 0,
            tl.load(token_map_ptr + tl.minimum(tl.maximum(t3_raw, 0), vocab_size - 1)).to(tl.int64),
            pad_comp_id,
        )
    elif rel == 1:
        t3_raw = tl.load(lookback_ptr + seq_id * 3 + 1).to(tl.int64)
        c3 = tl.where(
            t3_raw >= 0,
            tl.load(token_map_ptr + tl.minimum(tl.maximum(t3_raw, 0), vocab_size - 1)).to(tl.int64),
            pad_comp_id,
        )
    else:
        t3_raw = tl.load(lookback_ptr + seq_id * 3 + 0).to(tl.int64)
        c3 = tl.where(
            t3_raw >= 0,
            tl.load(token_map_ptr + tl.minimum(tl.maximum(t3_raw, 0), vocab_size - 1)).to(tl.int64),
            pad_comp_id,
        )

    # Dead sentinel (`-1`, e.g. image token) breaks the n-gram cleanly.
    dead = (c0 < 0) | (c1 < 0) | ((ngram_n >= 3) & (c2 < 0)) | ((ngram_n >= 4) & (c3 < 0))
    h = (c0 * m0) ^ (c1 * m1)
    if ngram_n >= 3:
        h = h ^ (c2 * m2)
    if ngram_n >= 4:
        h = h ^ (c3 * m3)

    prime = tl.load(primes_ptr + gh).to(tl.int64)
    offset = tl.load(offsets_ptr + gh).to(tl.int64)
    rem = h % prime
    rem = tl.where(rem < 0, rem + prime, rem)
    gid = offset + rem

    in_shard = (~dead) & (gid >= vocab_start) & (gid < vocab_end)
    offs = tl.arange(0, HEAD_DIM)
    out_ptrs = out_bf16_ptr + (row * 24 + gh) * HEAD_DIM + offs
    if in_shard:
        local_idx = gid - vocab_start
        w_fp8 = tl.load(embed_w_u8_ptr + local_idx * HEAD_DIM + offs).to(tl.float8e4nv, bitcast=True)
        sc_u8 = tl.load(embed_s_u8_ptr + local_idx * 8 + (offs // 32)).to(tl.int32)
        sc = tl.where(sc_u8 == 0, 0.0, tl.exp2((sc_u8 - 127).to(tl.float32)))
        val = (w_fp8.to(tl.float32) * sc).to(tl.bfloat16)
        tl.store(out_ptrs, val)
    else:
        tl.store(out_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))


def engram_lookup_dequant_sm120(
    token_ids_gpu: torch.Tensor,
    lookback_gpu: torch.Tensor,
    qsl_gpu: torch.Tensor,
    row_seq_ids_gpu: torch.Tensor,
    token_map_gpu: torch.Tensor,
    mult_row_gpu: torch.Tensor,
    primes_row_gpu: torch.Tensor,
    offsets_row_gpu: torch.Tensor,
    embed_weight_u8: torch.Tensor,
    embed_scale_u8: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    vocab_start: int,
    vocab_end: int,
    pad_comp_id: int,
) -> torch.Tensor:
    """Zero-copy UVA pinned-host (or GPU) Engram V2 lookup & FP8×UE8M0 dequant."""
    rows = int(token_ids_gpu.shape[0])
    if rows == 0:
        return out_bf16[:0]
    _engram_lookup_dequant_uva_kernel[(rows, 24)](
        token_ids_gpu,
        lookback_gpu,
        qsl_gpu,
        row_seq_ids_gpu,
        token_map_gpu,
        mult_row_gpu,
        primes_row_gpu,
        offsets_row_gpu,
        embed_weight_u8,
        embed_scale_u8,
        out_bf16,
        vocab_start=int(vocab_start),
        vocab_end=int(vocab_end),
        pad_comp_id=int(pad_comp_id),
        vocab_size=int(token_map_gpu.shape[0]),
        N_HEADS=8,
        HEAD_DIM=256,
        num_warps=4,
    )
    return out_bf16[:rows]


@triton.jit
def _engram_gated_residual_kernel(
    h_ptr,
    kv_proj_ptr,
    qk_prod_ptr,
    hidden_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    norm_eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < hidden_dim

    h_ptrs = h_ptr + (row * 4 + stream) * hidden_dim + offs
    h_v = tl.load(h_ptrs, mask=mask, other=0.0).to(tl.float32)
    k_v = tl.load(
        kv_proj_ptr + row * (5 * hidden_dim) + stream * hidden_dim + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    val_v = tl.load(
        kv_proj_ptr + row * (5 * hidden_dim) + 4 * hidden_dim + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    qkp = tl.load(qk_prod_ptr + stream * hidden_dim + offs, mask=mask, other=0.0).to(tl.float32)

    h_rstd = tl.rsqrt(tl.sum(h_v * h_v, axis=0) / float(hidden_dim) + norm_eps)
    k_rstd = tl.rsqrt(tl.sum(k_v * k_v, axis=0) / float(hidden_dim) + norm_eps)
    dot = tl.sum(h_v * qkp * k_v, axis=0) * h_rstd * k_rstd * (float(hidden_dim) ** -0.5)
    mag = tl.sqrt(tl.maximum(tl.abs(dot), 1.0e-6))
    signed = tl.where(dot >= 0.0, mag, -mag)
    gate = tl.sigmoid(signed)
    tl.store(h_ptrs, (h_v + gate * val_v).to(tl.bfloat16), mask=mask)


def engram_gated_residual_sm120(
    h_stream: torch.Tensor,
    kv_proj: torch.Tensor,
    qk_prod_f32: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
) -> None:
    rows = int(h_stream.shape[0])
    hidden_dim = int(h_stream.shape[2])
    if rows == 0:
        return
    block_d = triton.next_power_of_2(hidden_dim)
    _engram_gated_residual_kernel[(rows, 4)](
        h_stream,
        kv_proj,
        qk_prod_f32,
        hidden_dim=hidden_dim,
        BLOCK_D=block_d,
        norm_eps=float(norm_eps),
        num_warps=8,
    )


# ---------------------------------------------------------------------------
# 7. Lightning Indexer Paged Scoring, Candidate Block Masking & Top-512 Slots
# ---------------------------------------------------------------------------


@triton.jit
def _all_causal_slots_kernel(
    pages, row_seq, positions, slots,
    width: tl.constexpr, stride: tl.constexpr, ratio: tl.constexpr,
    per_page: tl.constexpr, base: tl.constexpr, count: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    seq = tl.load(row_seq + row).to(tl.int64)
    end = (tl.load(positions + row) + 1) // ratio
    c = tl.arange(0, BLOCK)
    col = c // per_page
    valid = (c < end) & (c < count) & (col < width)
    page = tl.load(pages + seq * width + col, mask=valid, other=0)
    values = tl.where(page > 0, base + page * per_page + c % per_page, -1)
    tl.store(slots + row * stride + 128 + c, values, mask=c < count)


def all_causal_slots_sm120(
    pages: torch.Tensor,
    row_seq: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    *,
    compress_ratio: int,
    lat_pp: int,
    mla_arena_base: int,
) -> None:
    """Map all causal compressed keys to pages in logical order after the SWA prefix."""
    count = slots.shape[1] - 128
    if count <= 0 or compress_ratio <= 0 or lat_pp <= 0:
        raise ValueError("Invalid compressed slot geometry")
    if not pages.is_contiguous() or slots.stride(1) != 1:
        raise ValueError("Expected contiguous page table and dense slot columns")
    if positions.numel() == 0:
        return
    _all_causal_slots_kernel[(positions.numel(),)](
        pages, row_seq, positions, slots, pages.shape[1], slots.stride(0),
        compress_ratio, lat_pp, mla_arena_base, count, triton.next_power_of_2(count),
        num_warps=4,
    )


@triton.jit
def _fused_indexer_k_norm_rope_fp8_store_kernel(
    k_in_ptr,
    k_norm_w_ptr,
    cos_sin_ptr,
    pos_ptr,
    dst_slots_ptr,
    k_fp8_ptr,
    k_scale_ptr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_R: tl.constexpr,
    eps: tl.constexpr,
):
    """Fused RMSNorm + interleaved RoPE-64 + per-vector E4M3 quant + paged K-cache scatter."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(dst_slots_ptr + row).to(tl.int64)
    if slot <= 0:
        return

    offs_n = tl.arange(0, NOPE_DIM)
    pair_k = tl.arange(0, HALF_R)
    in_base = k_in_ptr + row * HEAD_DIM
    r_idx0 = NOPE_DIM + 2 * pair_k
    r_idx1 = r_idx0 + 1

    x_n = tl.load(in_base + offs_n).to(tl.float32)
    x0 = tl.load(in_base + r_idx0).to(tl.float32)
    x1 = tl.load(in_base + r_idx1).to(tl.float32)

    sq = tl.sum(x_n * x_n, axis=0) + tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
    inv = tl.rsqrt(sq / float(HEAD_DIM) + eps)

    w_n = tl.load(k_norm_w_ptr + offs_n).to(tl.float32)
    w0 = tl.load(k_norm_w_ptr + r_idx0).to(tl.float32)
    w1 = tl.load(k_norm_w_ptr + r_idx1).to(tl.float32)

    y_n = (x_n * inv * w_n).to(tl.bfloat16).to(tl.float32)
    n0 = (x0 * inv * w0).to(tl.bfloat16).to(tl.float32)
    n1 = (x1 * inv * w1).to(tl.bfloat16).to(tl.float32)

    pos = tl.maximum(tl.load(pos_ptr + row).to(tl.int64), 0)
    cs_base = cos_sin_ptr + pos * ROPE_DIM
    c = tl.load(cs_base + 2 * pair_k).to(tl.float32)
    s = tl.load(cs_base + 2 * pair_k + 1).to(tl.float32)
    r0 = (n0 * c - n1 * s).to(tl.bfloat16).to(tl.float32)
    r1 = (n0 * s + n1 * c).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(
        tl.max(tl.abs(y_n), axis=0),
        tl.maximum(tl.max(tl.abs(r0), axis=0), tl.max(tl.abs(r1), axis=0)),
    )
    scale = tl.maximum(amax, 1.0e-12) / 448.0
    inv_scale = 1.0 / scale

    dst_base = k_fp8_ptr + slot * HEAD_DIM
    tl.store(dst_base + offs_n, (y_n * inv_scale).to(tl.float8e4nv))
    tl.store(dst_base + r_idx0, (r0 * inv_scale).to(tl.float8e4nv))
    tl.store(dst_base + r_idx1, (r1 * inv_scale).to(tl.float8e4nv))
    tl.store(k_scale_ptr + slot, scale)


def fused_indexer_k_norm_rope_fp8_store_sm120(
    k_lat: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    dst_slots_i64: torch.Tensor,
    *,
    k_cache_fp8: torch.Tensor,
    k_cache_scale: torch.Tensor,
    rope_dim: int = 64,
    eps: float = 1.0e-20,
) -> None:
    """Apply RMSNorm, interleaved RoPE, and E4M3 quantization and scatter into paged K-cache."""
    rows, head_dim = int(k_lat.shape[0]), int(k_lat.shape[1])
    if rows == 0:
        return
    nope_dim = head_dim - int(rope_dim)
    if nope_dim <= 0 or (nope_dim & (nope_dim - 1)) != 0 or (rope_dim & (rope_dim - 1)) != 0:
        raise ValueError(f"Unsupported indexer K geometry: head_dim={head_dim}, rope_dim={rope_dim}")
    _fused_indexer_k_norm_rope_fp8_store_kernel[(rows,)](
        k_lat,
        k_norm_weight,
        cos_sin,
        positions_i32,
        dst_slots_i64,
        k_cache_fp8,
        k_cache_scale,
        HEAD_DIM=head_dim,
        ROPE_DIM=int(rope_dim),
        NOPE_DIM=nope_dim,
        HALF_R=int(rope_dim) // 2,
        eps=float(eps),
        num_warps=4,
    )


@triton.jit
def _fused_indexer_q_rope_fp8_scale_kernel(
    q_in_ptr,
    w_in_ptr,
    cos_sin_ptr,
    pos_ptr,
    q_fp8_out_ptr,
    w_scaled_out_ptr,
    weight_scale,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_R: tl.constexpr,
):
    """Fused interleaved RoPE-64 + per-head E4M3 quant + weight scaling for Lightning Indexer Q."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)

    offs_n = tl.arange(0, NOPE_DIM)
    pair_k = tl.arange(0, HALF_R)
    r_idx0 = NOPE_DIM + 2 * pair_k
    r_idx1 = r_idx0 + 1

    base = (row * N_HEADS + head) * HEAD_DIM
    x_n = tl.load(q_in_ptr + base + offs_n).to(tl.float32)
    x0 = tl.load(q_in_ptr + base + r_idx0).to(tl.float32)
    x1 = tl.load(q_in_ptr + base + r_idx1).to(tl.float32)

    pos = tl.maximum(tl.load(pos_ptr + row).to(tl.int64), 0)
    cs_base = cos_sin_ptr + pos * ROPE_DIM
    c = tl.load(cs_base + 2 * pair_k).to(tl.float32)
    s = tl.load(cs_base + 2 * pair_k + 1).to(tl.float32)
    r0 = (x0 * c - x1 * s).to(tl.bfloat16).to(tl.float32)
    r1 = (x0 * s + x1 * c).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(
        tl.max(tl.abs(x_n), axis=0),
        tl.maximum(tl.max(tl.abs(r0), axis=0), tl.max(tl.abs(r1), axis=0)),
    )
    scale = tl.maximum(amax, 1.0e-12) / 448.0
    inv_scale = 1.0 / scale

    tl.store(q_fp8_out_ptr + base + offs_n, (x_n * inv_scale).to(tl.float8e4nv))
    tl.store(q_fp8_out_ptr + base + r_idx0, (r0 * inv_scale).to(tl.float8e4nv))
    tl.store(q_fp8_out_ptr + base + r_idx1, (r1 * inv_scale).to(tl.float8e4nv))

    w = tl.load(w_in_ptr + row * N_HEADS + head).to(tl.float32)
    tl.store(w_scaled_out_ptr + row * N_HEADS + head, w * weight_scale * scale)


def fused_indexer_q_rope_fp8_scale_sm120(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    q_fp8_out: torch.Tensor,
    w_scaled_out: torch.Tensor,
    weight_scale: float,
    rope_dim: int = 64,
) -> None:
    """Apply interleaved RoPE, E4M3 quantization, and scale folding to indexer queries."""
    rows, n_heads, head_dim = int(q_idx.shape[0]), int(q_idx.shape[1]), int(q_idx.shape[2])
    if rows == 0:
        return
    nope_dim = head_dim - int(rope_dim)
    if nope_dim <= 0 or (nope_dim & (nope_dim - 1)) != 0 or (rope_dim & (rope_dim - 1)) != 0:
        raise ValueError(f"Unsupported indexer Q geometry: head_dim={head_dim}, rope_dim={rope_dim}")
    _fused_indexer_q_rope_fp8_scale_kernel[(rows, n_heads)](
        q_idx,
        w_idx,
        cos_sin,
        positions_i32,
        q_fp8_out,
        w_scaled_out,
        weight_scale=float(weight_scale),
        N_HEADS=n_heads,
        HEAD_DIM=head_dim,
        ROPE_DIM=int(rope_dim),
        NOPE_DIM=nope_dim,
        HALF_R=int(rope_dim) // 2,
        num_warps=2,
    )


@triton.jit(do_not_specialize=["eff_max_c", "num_blk"])
def _indexer_paged_score_fp8_sm120_kernel(
    q_fp8_ptr,
    w_scaled_ptr,
    k_fp8_ptr,
    k_scale_ptr,
    bt_ptr,
    row_seq_ids_ptr,
    pos_ptr,
    scores_out_ptr,
    blk_max_out_ptr,
    eff_max_c,
    num_blk,
    compress_ratio: tl.constexpr,
    lat_pp: tl.constexpr,
    bt_width: tl.constexpr,
    N_LOCAL_HEADS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_ITERS: tl.constexpr,
    EMIT_BLK_MAX: tl.constexpr,
    CAND_BLK_SIZE: tl.constexpr,
):
    """Batch-invariant FP8 E4M3 paged Lightning Indexer score kernel with optional fused block-max."""
    row = tl.program_id(0).to(tl.int64)
    c_group = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int32)
    max_valid_c = (pos + 1) // compress_ratio
    BLKS_PER_TILE: tl.constexpr = BLOCK_C // CAND_BLK_SIZE

    c_start = c_group * (BLOCK_C * C_ITERS)
    if c_start >= max_valid_c:
        for it in range(C_ITERS):
            c_base = c_start + it * BLOCK_C
            offs_c = c_base + tl.arange(0, BLOCK_C)
            tl.store(
                scores_out_ptr + row * eff_max_c + offs_c,
                tl.full((BLOCK_C,), -1.0e30, dtype=tl.float32),
                mask=offs_c < eff_max_c,
            )
            if EMIT_BLK_MAX:
                offs_b = (c_base // CAND_BLK_SIZE) + tl.arange(0, BLKS_PER_TILE)
                tl.store(
                    blk_max_out_ptr + row * num_blk + offs_b,
                    tl.full((BLKS_PER_TILE,), -1.0e30, dtype=tl.float32),
                    mask=offs_b < num_blk,
                )
        return

    seq_id = tl.load(row_seq_ids_ptr + row).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_h = tl.arange(0, HEAD_BLOCK)
    valid_h = offs_h < N_LOCAL_HEADS
    safe_h = tl.where(valid_h, offs_h, 0)
    q_tile = tl.load(
        q_fp8_ptr + (row * N_LOCAL_HEADS + safe_h[:, None]) * HEAD_DIM + offs_d[None, :],
        mask=valid_h[:, None],
        other=0.0,
    )
    w_vec = tl.where(
        valid_h,
        tl.load(w_scaled_ptr + row * N_LOCAL_HEADS + safe_h, mask=valid_h, other=0.0).to(tl.float32),
        0.0,
    )

    for it in range(C_ITERS):
        c_base = c_start + it * BLOCK_C
        offs_c = c_base + tl.arange(0, BLOCK_C)
        valid_c_bound = offs_c < eff_max_c
        if c_base >= max_valid_c:
            tl.store(
                scores_out_ptr + row * eff_max_c + offs_c,
                tl.full((BLOCK_C,), -1.0e30, dtype=tl.float32),
                mask=valid_c_bound,
            )
            if EMIT_BLK_MAX:
                offs_b = (c_base // CAND_BLK_SIZE) + tl.arange(0, BLKS_PER_TILE)
                tl.store(
                    blk_max_out_ptr + row * num_blk + offs_b,
                    tl.full((BLKS_PER_TILE,), -1.0e30, dtype=tl.float32),
                    mask=offs_b < num_blk,
                )
        else:
            valid_c = valid_c_bound & (offs_c < max_valid_c)
            safe_c = tl.where(valid_c, offs_c, 0)
            pg_col = safe_c // lat_pp
            in_pg = safe_c % lat_pp
            phys_pg = tl.load(
                bt_ptr + seq_id * bt_width + pg_col,
                mask=valid_c & (pg_col < bt_width),
                other=0,
            ).to(tl.int64)
            valid_slot = valid_c & (phys_pg > 0)
            k_slots = tl.where(valid_slot, phys_pg * lat_pp + in_pg, 0)
            k_tile = tl.load(
                k_fp8_ptr + k_slots[:, None] * HEAD_DIM + offs_d[None, :],
                mask=valid_slot[:, None],
                other=0.0,
            )
            ks = tl.load(k_scale_ptr + k_slots, mask=valid_slot, other=0.0).to(tl.float32)
            dots = tl.dot(q_tile, tl.trans(k_tile))
            score_sum = tl.sum(tl.maximum(dots, 0.0) * w_vec[:, None], axis=0) * ks
            out_sc = tl.where(valid_slot, score_sum, -1.0e30)
            tl.store(scores_out_ptr + row * eff_max_c + offs_c, out_sc, mask=valid_c_bound)
            if EMIT_BLK_MAX:
                bmax = tl.max(tl.reshape(out_sc, (BLKS_PER_TILE, CAND_BLK_SIZE)), axis=1)
                offs_b = (c_base // CAND_BLK_SIZE) + tl.arange(0, BLKS_PER_TILE)
                tl.store(blk_max_out_ptr + row * num_blk + offs_b, bmax, mask=offs_b < num_blk)


@triton.jit(do_not_specialize=["eff_max_c", "stride_cb"])
def _indexer_paged_score_fp8_cand_sm120_kernel(
    q_fp8_ptr,
    w_scaled_ptr,
    k_fp8_ptr,
    k_scale_ptr,
    bt_ptr,
    row_seq_ids_ptr,
    pos_ptr,
    cand_blks_ptr,
    scores_cand_ptr,
    blk_max_out_ptr,
    eff_max_c,
    stride_cb,
    num_cand_blks: tl.constexpr,
    cand_blk_size: tl.constexpr,
    compress_ratio: tl.constexpr,
    lat_pp: tl.constexpr,
    bt_width: tl.constexpr,
    N_LOCAL_HEADS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_CB: tl.constexpr,
    CB_ITERS: tl.constexpr,
    EMIT_BLK_MAX: tl.constexpr,
):
    """Candidate-block-indexed FP8 E4M3 Lightning Indexer score kernel on SM120."""
    row = tl.program_id(0).to(tl.int64)
    cb_group = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int32)
    max_valid_c = (pos + 1) // compress_ratio
    seq_id = tl.load(row_seq_ids_ptr + row).to(tl.int64)
    cand_max_c = num_cand_blks * cand_blk_size

    offs_d = tl.arange(0, HEAD_DIM)
    offs_h = tl.arange(0, HEAD_BLOCK)
    valid_h = offs_h < N_LOCAL_HEADS
    safe_h = tl.where(valid_h, offs_h, 0)
    q_tile = tl.load(
        q_fp8_ptr + (row * N_LOCAL_HEADS + safe_h[:, None]) * HEAD_DIM + offs_d[None, :],
        mask=valid_h[:, None],
        other=0.0,
    )
    w_vec = tl.where(
        valid_h,
        tl.load(w_scaled_ptr + row * N_LOCAL_HEADS + safe_h, mask=valid_h, other=0.0).to(tl.float32),
        0.0,
    )

    BLOCK_C: tl.constexpr = BLOCK_CB * cand_blk_size
    offs_local = tl.arange(0, BLOCK_C)
    cb_sub = offs_local // cand_blk_size
    in_cb = offs_local % cand_blk_size

    for it in range(CB_ITERS):
        cb_base = (cb_group * CB_ITERS + it) * BLOCK_CB
        out_offs = cb_base * cand_blk_size + offs_local
        cb_idx = cb_base + cb_sub
        cb_in_range = cb_idx < num_cand_blks
        blk_id = tl.load(
            cand_blks_ptr + row * stride_cb + cb_idx,
            mask=cb_in_range,
            other=0,
        ).to(tl.int64)
        c_pos = blk_id * cand_blk_size + in_cb
        valid_c = cb_in_range & (c_pos < eff_max_c) & (c_pos < max_valid_c)
        safe_c = tl.where(valid_c, c_pos, 0)
        pg_col = safe_c // lat_pp
        in_pg = safe_c % lat_pp
        phys_pg = tl.load(
            bt_ptr + seq_id * bt_width + pg_col,
            mask=valid_c & (pg_col < bt_width),
            other=0,
        ).to(tl.int64)
        valid_slot = valid_c & (phys_pg > 0)
        k_slots = tl.where(valid_slot, phys_pg * lat_pp + in_pg, 0)
        k_tile = tl.load(
            k_fp8_ptr + k_slots[:, None] * HEAD_DIM + offs_d[None, :],
            mask=valid_slot[:, None],
            other=0.0,
        )
        ks = tl.load(k_scale_ptr + k_slots, mask=valid_slot, other=0.0).to(tl.float32)
        dots = tl.dot(q_tile, tl.trans(k_tile))
        score_sum = tl.sum(tl.maximum(dots, 0.0) * w_vec[:, None], axis=0) * ks
        out_sc = tl.where(valid_slot, score_sum, -1.0e30)
        tl.store(
            scores_cand_ptr + row * cand_max_c + out_offs,
            out_sc,
            mask=out_offs < cand_max_c,
        )
        if EMIT_BLK_MAX:
            bmax = tl.max(tl.reshape(out_sc, (BLOCK_CB, cand_blk_size)), axis=1)
            offs_b = cb_base + tl.arange(0, BLOCK_CB)
            tl.store(
                blk_max_out_ptr + row * num_cand_blks + offs_b,
                bmax,
                mask=offs_b < num_cand_blks,
            )


def indexer_paged_score_fp8_sm120(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    k_cache_scale: torch.Tensor,
    mla_bt_gpu: torch.Tensor,
    row_seq_ids_gpu: torch.Tensor,
    pos_i32: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
    blk_max_out: torch.Tensor | None = None,
    cand_blk_ids: torch.Tensor | None = None,
    candidate_block_size: int = 8,
) -> torch.Tensor:
    """Compute batch-invariant FP8 E4M3 paged Lightning Indexer scores (full or candidate-indexed)."""
    rows = int(q_fp8.shape[0])
    n_local_heads = int(q_fp8.shape[1])
    head_dim = int(q_fp8.shape[2])
    if rows == 0 or eff_max_c <= 0:
        return scores_out[:rows]
    head_block = max(16, triton.next_power_of_2(n_local_heads))
    emit_bm = blk_max_out is not None
    bm_ptr = blk_max_out if blk_max_out is not None else scores_out

    if cand_blk_ids is not None:
        num_cand_blks = int(cand_blk_ids.shape[1])
        if rows <= 16:
            block_cb, cb_iters = 8, 1
        elif rows <= 64:
            block_cb, cb_iters = 8, 4
        else:
            block_cb, cb_iters = 16, 4
        grid = (rows, triton.cdiv(num_cand_blks, block_cb * cb_iters))
        _indexer_paged_score_fp8_cand_sm120_kernel[grid](
            q_fp8,
            w_scaled,
            k_cache_fp8,
            k_cache_scale,
            mla_bt_gpu,
            row_seq_ids_gpu,
            pos_i32,
            cand_blk_ids,
            scores_out,
            bm_ptr,
            eff_max_c=int(eff_max_c),
            stride_cb=int(cand_blk_ids.stride(0)),
            num_cand_blks=num_cand_blks,
            cand_blk_size=int(candidate_block_size),
            compress_ratio=int(compress_ratio),
            lat_pp=int(lat_pp),
            bt_width=int(bt_width),
            N_LOCAL_HEADS=n_local_heads,
            HEAD_BLOCK=head_block,
            HEAD_DIM=head_dim,
            BLOCK_CB=block_cb,
            CB_ITERS=cb_iters,
            EMIT_BLK_MAX=emit_bm,
            num_warps=4,
            num_stages=3 if cb_iters > 1 else 2,
        )
        return scores_out

    block_c = 128
    n_tiles = triton.cdiv(eff_max_c, block_c)
    if (eff_max_c <= 4096 and rows < 128) or rows * n_tiles <= 512:
        c_iters = 1
    elif rows * n_tiles <= 4096:
        c_iters = 4
    else:
        c_iters = 8
    num_blk = triton.cdiv(eff_max_c, int(candidate_block_size))
    grid = (rows, triton.cdiv(eff_max_c, block_c * c_iters))
    _indexer_paged_score_fp8_sm120_kernel[grid](
        q_fp8,
        w_scaled,
        k_cache_fp8,
        k_cache_scale,
        mla_bt_gpu,
        row_seq_ids_gpu,
        pos_i32,
        scores_out,
        bm_ptr,
        eff_max_c=int(eff_max_c),
        num_blk=int(num_blk),
        compress_ratio=int(compress_ratio),
        lat_pp=int(lat_pp),
        bt_width=int(bt_width),
        N_LOCAL_HEADS=n_local_heads,
        HEAD_BLOCK=head_block,
        HEAD_DIM=head_dim,
        BLOCK_C=block_c,
        C_ITERS=c_iters,
        EMIT_BLK_MAX=emit_bm,
        CAND_BLK_SIZE=int(candidate_block_size),
        num_warps=4,
        num_stages=3 if c_iters > 1 else 2,
    )
    return scores_out


@triton.jit(do_not_specialize=["eff_max_c"])
def _indexer_paged_score_sm120_kernel(
    q_ptr,
    w_ptr,
    k_cache_ptr,
    bt_ptr,
    row_seq_ids_ptr,
    pos_ptr,
    scores_out_ptr,
    weight_scale,
    eff_max_c,
    compress_ratio: tl.constexpr,
    lat_pp: tl.constexpr,
    bt_width: tl.constexpr,
    N_LOCAL_HEADS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact ReLU-MQA paged Lightning Indexer score kernel on SM120.

    Grid: `(rows, cdiv(eff_max_c, BLOCK_C))`.
    Computes `sum_{h in local_heads} relu(dot(q[row, h], k[c])) * w[row, h] * weight_scale`
    with strict causal bound `c < (pos + 1) // compress_ratio` (matching official `model.py`).
    Early-exits tiles strictly past `max_valid_c` without reading K-cache DRAM.
    """
    row = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int32)
    max_valid_c = (pos + 1) // compress_ratio

    offs_c = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    if c_tile * BLOCK_C >= max_valid_c:
        tl.store(
            scores_out_ptr + row * eff_max_c + offs_c,
            tl.full((BLOCK_C,), -1.0e30, dtype=tl.float32),
            mask=offs_c < eff_max_c,
        )
        return

    seq_id = tl.load(row_seq_ids_ptr + row).to(tl.int64)
    valid_c = (offs_c < eff_max_c) & (offs_c < max_valid_c)
    safe_c = tl.where(valid_c, offs_c, 0)

    pg_col = safe_c // lat_pp
    in_pg = safe_c % lat_pp
    phys_pg = tl.load(
        bt_ptr + seq_id * bt_width + pg_col,
        mask=valid_c & (pg_col < bt_width),
        other=0,
    ).to(tl.int64)
    valid_slot = valid_c & (phys_pg > 0)
    k_slots = tl.where(valid_slot, phys_pg * lat_pp + in_pg, 0)

    offs_d = tl.arange(0, HEAD_DIM)
    k_tile = tl.load(
        k_cache_ptr + k_slots[:, None] * HEAD_DIM + offs_d[None, :],
        mask=valid_slot[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    offs_h = tl.arange(0, HEAD_BLOCK)
    valid_h = offs_h < N_LOCAL_HEADS
    safe_h = tl.where(valid_h, offs_h, 0)
    q_tile = tl.load(
        q_ptr + (row * N_LOCAL_HEADS + safe_h[:, None]) * HEAD_DIM + offs_d[None, :],
        mask=valid_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    w_vec = (
        tl.load(
            w_ptr + row * N_LOCAL_HEADS + safe_h,
            mask=valid_h,
            other=0.0,
        ).to(tl.float32)
        * weight_scale
    )

    dots = tl.dot(q_tile, tl.trans(k_tile))  # [HEAD_BLOCK, BLOCK_C] FP32
    relu_dots = tl.maximum(dots, 0.0)
    weighted = relu_dots * tl.where(valid_h, w_vec, 0.0)[:, None]
    score_sum = tl.sum(weighted, axis=0)
    score_out = tl.where(valid_slot, score_sum, -1.0e30)
    tl.store(
        scores_out_ptr + row * eff_max_c + offs_c,
        score_out,
        mask=offs_c < eff_max_c,
    )


def indexer_paged_score_sm120(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_cache: torch.Tensor,
    mla_bt_gpu: torch.Tensor,
    row_seq_ids_gpu: torch.Tensor,
    pos_i32: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    weight_scale: float,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
) -> torch.Tensor:
    rows = int(q_idx.shape[0])
    n_local_heads = int(q_idx.shape[1])
    head_dim = int(q_idx.shape[2])
    if rows == 0 or eff_max_c <= 0:
        return scores_out[:rows, :eff_max_c]
    block_c = 64
    head_block = max(16, triton.next_power_of_2(n_local_heads))
    grid = (rows, triton.cdiv(eff_max_c, block_c))
    _indexer_paged_score_sm120_kernel[grid](
        q_idx,
        w_idx,
        k_cache,
        mla_bt_gpu,
        row_seq_ids_gpu,
        pos_i32,
        scores_out,
        weight_scale=float(weight_scale),
        eff_max_c=int(eff_max_c),
        compress_ratio=int(compress_ratio),
        lat_pp=int(lat_pp),
        bt_width=int(bt_width),
        N_LOCAL_HEADS=n_local_heads,
        HEAD_BLOCK=head_block,
        HEAD_DIM=head_dim,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return scores_out


@triton.jit(do_not_specialize=["stride_top", "k_sel", "stride_cb", "bt_width", "mla_arena_base"])
def _indexer_map_topk_slots_kernel(
    top_vals_ptr,
    top_c_ptr,
    stride_top,
    cand_blks_ptr,
    stride_cb,
    mla_bt_ptr,
    bt_width,
    row_seq_ids_ptr,
    shared_topk_ptr,
    stride_shared,
    mla_arena_base,
    k_sel,
    lat_pp: tl.constexpr,
    index_topk: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_CAND_BLKS: tl.constexpr,
    CAND_BLK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    in_ksel = offs < k_sel
    t_val = tl.load(top_vals_ptr + row * stride_top + offs, mask=in_ksel, other=-1.0e30).to(
        tl.float32
    )
    t_idx = tl.load(top_c_ptr + row * stride_top + offs, mask=in_ksel, other=0).to(tl.int64)
    valid_top = in_ksel & (t_val > -1.0e29)

    if HAS_CAND_BLKS:
        cb_idx = t_idx // CAND_BLK_SIZE
        cb_lane = t_idx % CAND_BLK_SIZE
        blk_id = tl.load(
            cand_blks_ptr + row * stride_cb + cb_idx,
            mask=valid_top,
            other=0,
        ).to(tl.int64)
        t_c = blk_id * CAND_BLK_SIZE + cb_lane
    else:
        t_c = t_idx

    pg_col = tl.minimum(tl.maximum(t_c // lat_pp, 0), bt_width - 1)
    in_pg = (t_c % lat_pp).to(tl.int32)
    seq_id = tl.load(row_seq_ids_ptr + row).to(tl.int64)
    phys_pg = tl.load(mla_bt_ptr + seq_id * bt_width + pg_col, mask=valid_top, other=0).to(
        tl.int32
    )
    slot = tl.where(
        valid_top & (phys_pg > 0),
        mla_arena_base.to(tl.int32) + phys_pg * lat_pp + in_pg,
        -1,
    )
    tl.store(
        shared_topk_ptr + row * stride_shared + 128 + offs,
        slot,
        mask=offs < index_topk,
    )


def indexer_select_topk_and_candidates_sm120(
    scores_red: torch.Tensor,
    mla_bt_gpu: torch.Tensor,
    row_seq_ids_gpu: torch.Tensor,
    pos_i32: torch.Tensor,
    *,
    shared_full_topk_buf: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    mla_arena_base: int,
    index_topk: int = 512,
    is_candidate_source: bool = False,
    candidates_mask: torch.Tensor | None = None,
    candidate_block_size: int = 8,
    candidate_topk_blocks: int = 2048,
    scores_already_masked: bool = False,
    blk_max: torch.Tensor | None = None,
    cand_blk_ids: torch.Tensor | None = None,
    return_cand_blk_ids: bool = False,
    cand_blk_ids_out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Select canonical Top-512 compressed MLA arena slots (and optional candidate blocks/mask).

    Writes directly into `shared_full_topk_buf[:rows, 128 : 128 + index_topk]`.
    100% CUDA-Graph safe (pure device ops, zero host sync).
    """
    rows, eff_max_c = int(scores_red.shape[0]), int(scores_red.shape[1])
    if rows == 0 or eff_max_c <= 0:
        shared_full_topk_buf[:rows, 128 : 128 + index_topk].fill_(-1)
        return None if is_candidate_source else candidates_mask

    if scores_already_masked:
        work_scores = scores_red
    else:
        c_idx = torch.arange(eff_max_c, dtype=torch.int32, device=scores_red.device).unsqueeze(0)
        max_valid_c = ((pos_i32 + 1) // compress_ratio).unsqueeze(1)
        work_scores = torch.where(c_idx < max_valid_c, scores_red, -1.0e30)

    out_cand_mask = candidates_mask
    if is_candidate_source:
        num_blk = (eff_max_c + candidate_block_size - 1) // candidate_block_size
        if num_blk > candidate_topk_blocks:
            if blk_max is not None and int(blk_max.shape[1]) >= num_blk:
                blk_max_pin = blk_max[:rows, :num_blk].clone()
            else:
                pad_c = num_blk * candidate_block_size
                if pad_c > eff_max_c:
                    padded = F.pad(work_scores, (0, pad_c - eff_max_c), value=-1.0e30)
                else:
                    padded = work_scores
                blk_max_pin = padded.view(rows, num_blk, candidate_block_size).amax(dim=-1)
            # Pin the query's newest partially-filled candidate block (matches `model.py` select_candidate_blocks).
            last_blk = (
                (((pos_i32 + 1) // compress_ratio) - 1).clamp(min=0) // candidate_block_size
            ).clamp(max=num_blk - 1).to(torch.int64)
            blk_max_pin.scatter_(1, last_blk.unsqueeze(1), float("inf"))
            _, top_blks = torch.topk(
                blk_max_pin, k=candidate_topk_blocks, dim=-1, largest=True, sorted=False
            )
            if return_cand_blk_ids:
                top_blks_i32 = top_blks.to(torch.int32)
                if cand_blk_ids_out is not None:
                    cand_blk_ids_out[:rows, :candidate_topk_blocks].copy_(top_blks_i32)
                    out_cand_mask = cand_blk_ids_out[:rows, :candidate_topk_blocks]
                else:
                    out_cand_mask = top_blks_i32
            else:
                mask_blk = torch.zeros((rows, num_blk), dtype=torch.bool, device=scores_red.device)
                mask_blk.scatter_(1, top_blks, True)
                out_cand_mask = mask_blk
        else:
            out_cand_mask = None
    elif cand_blk_ids is None and candidates_mask is not None:
        # Apply boolean `[rows, num_blk]` candidate block mask from layer 20
        cand_tok_mask = candidates_mask.repeat_interleave(candidate_block_size, dim=1)[:, :eff_max_c]
        work_scores = torch.where(cand_tok_mask, work_scores, -1.0e30)

    k_sel = min(index_topk, eff_max_c)
    use_two_stage = (
        blk_max is not None
        and rows >= 64
        and (cand_blk_ids is not None or candidates_mask is None)
        and eff_max_c % candidate_block_size == 0
        and int(blk_max.shape[1]) > index_topk
        and eff_max_c >= 16384
    )
    if use_two_stage:
        assert blk_max is not None
        _, top_b = torch.topk(blk_max[:rows], k=index_topk, dim=-1, largest=True, sorted=False)
        offs_bs = torch.arange(candidate_block_size, dtype=torch.int64, device=work_scores.device)
        sub_idx = (top_b.unsqueeze(-1) * candidate_block_size + offs_bs).view(
            rows, index_topk * candidate_block_size
        )
        sub_scores = torch.gather(work_scores, 1, sub_idx)
        top_vals, sub_pos = torch.topk(sub_scores, k=k_sel, dim=-1, largest=True, sorted=False)
        top_c = torch.gather(sub_idx, 1, sub_pos)
    else:
        top_vals, top_c = torch.topk(work_scores, k=k_sel, dim=-1, largest=True, sorted=False)

    has_cand = cand_blk_ids is not None
    cb_ptr = cand_blk_ids if cand_blk_ids is not None else top_c
    cb_stride = int(cand_blk_ids.stride(0)) if cand_blk_ids is not None else 1
    _indexer_map_topk_slots_kernel[(rows,)](
        top_vals,
        top_c,
        top_vals.stride(0),
        cb_ptr,
        cb_stride,
        mla_bt_gpu,
        int(mla_bt_gpu.shape[1]),
        row_seq_ids_gpu,
        shared_full_topk_buf,
        shared_full_topk_buf.stride(0),
        int(mla_arena_base),
        int(k_sel),
        lat_pp=int(lat_pp),
        index_topk=int(index_topk),
        BLOCK_K=triton.next_power_of_2(max(16, index_topk)),
        HAS_CAND_BLKS=has_cand,
        CAND_BLK_SIZE=int(candidate_block_size),
        num_warps=4,
    )
    return out_cand_mask


# ---------------------------------------------------------------------------
# 8. Unified SM120 Sparse MLA + SWA-128 Attention with Fused `attn_sink`
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["max_topk"])
def _sm120_sparse_attn_splitk_stage1(
    q_ptr,
    kv_arena_ptr,
    topk_idxs_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    max_topk,
    sm_scale,
    N_LOCAL_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Split-K Stage 1: processes one `[split]` slice of `max_topk` (`128` or `640`) slots."""
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    offs_h = tl.arange(0, 16)
    valid_h = offs_h < N_LOCAL_HEADS
    safe_h = tl.where(valid_h, offs_h, 0)
    offs_d = tl.arange(0, HEAD_DIM)

    q_tile = tl.load(
        q_ptr + (row * N_LOCAL_HEADS + safe_h[:, None]) * HEAD_DIM + offs_d[None, :],
        mask=valid_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, HEAD_DIM), dtype=tl.float32)

    chunk = tl.cdiv(max_topk, NUM_SPLITS)
    t_lo = split_id * chunk
    t_hi = tl.minimum(max_topk, t_lo + chunk)

    offs_t = tl.arange(0, BLOCK_K)
    for t_base in range(t_lo, t_hi, BLOCK_K):
        t_idx = t_base + offs_t
        in_range = t_idx < t_hi
        slots = tl.load(
            topk_idxs_ptr + row * max_topk + t_idx,
            mask=in_range,
            other=-1,
        )
        valid_t = in_range & (slots >= 0)
        if tl.max(valid_t.to(tl.int32), axis=0) != 0:
            safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)

            kv_tile = tl.load(
                kv_arena_ptr + safe_slots[:, None] * HEAD_DIM + offs_d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
            scores = tl.where(valid_t[None, :], scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid_t[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
            m_i = m_new

    p_idx = row * NUM_SPLITS + split_id
    tl.store(
        partial_m_ptr + p_idx * N_LOCAL_HEADS + safe_h,
        m_i,
        mask=valid_h,
    )
    tl.store(
        partial_l_ptr + p_idx * N_LOCAL_HEADS + safe_h,
        l_i,
        mask=valid_h,
    )
    tl.store(
        partial_acc_ptr + (p_idx * N_LOCAL_HEADS + safe_h[:, None]) * HEAD_DIM + offs_d[None, :],
        acc_o,
        mask=valid_h[:, None],
    )


@triton.jit
def _sm120_sparse_attn_splitk_reduce(
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    attn_sink_ptr,
    out_ptr,
    N_LOCAL_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-K Stage 2: log-sum-exp combine across splits + analytical `attn_sink` denominator."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM)

    sink = tl.load(attn_sink_ptr + head).to(tl.float32)
    m_global = sink
    for s in tl.static_range(NUM_SPLITS):
        p_idx = (row * NUM_SPLITS + s) * N_LOCAL_HEADS + head
        ms = tl.load(partial_m_ptr + p_idx).to(tl.float32)
        m_global = tl.maximum(m_global, ms)

    l_total = tl.exp(sink - m_global)
    acc_total = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        p_idx = (row * NUM_SPLITS + s) * N_LOCAL_HEADS + head
        ms = tl.load(partial_m_ptr + p_idx).to(tl.float32)
        ls = tl.load(partial_l_ptr + p_idx).to(tl.float32)
        scale = tl.exp(ms - m_global)
        l_total += ls * scale
        acc_s = tl.load(partial_acc_ptr + p_idx * HEAD_DIM + offs_d).to(tl.float32)
        acc_total += acc_s * scale

    out_v = acc_total / tl.maximum(l_total, 1.0e-30)
    tl.store(
        out_ptr + (row * N_LOCAL_HEADS + head) * HEAD_DIM + offs_d,
        out_v.to(tl.bfloat16),
    )


@triton.jit
def _sm120_sparse_attn_single_stage(
    q_ptr,
    kv_arena_ptr,
    attn_sink_ptr,
    topk_idxs_ptr,
    out_ptr,
    max_topk,
    sm_scale,
    N_LOCAL_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-stage split-D FlashMLA kernel for large prefill/decode batches (`rows > 64`)."""
    row = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, 16)
    valid_h = offs_h < N_LOCAL_HEADS
    safe_h = tl.where(valid_h, offs_h, 0)
    D_HALF: tl.constexpr = HEAD_DIM // 2
    offs_d0 = tl.arange(0, D_HALF)
    offs_d1 = D_HALF + tl.arange(0, D_HALF)

    q_base = q_ptr + (row * N_LOCAL_HEADS + safe_h[:, None]) * HEAD_DIM
    q0 = tl.load(q_base + offs_d0[None, :], mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + offs_d1[None, :], mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
    sink = tl.load(attn_sink_ptr + safe_h, mask=valid_h, other=-1.0e30).to(tl.float32)

    m_i = sink
    l_i = tl.full((16,), 1.0, dtype=tl.float32)
    acc0 = tl.zeros((16, D_HALF), dtype=tl.float32)
    acc1 = tl.zeros((16, D_HALF), dtype=tl.float32)

    offs_t = tl.arange(0, BLOCK_K)
    for t_base in range(0, max_topk, BLOCK_K):
        t_idx = t_base + offs_t
        in_range = t_idx < max_topk
        slots = tl.load(topk_idxs_ptr + row * max_topk + t_idx, mask=in_range, other=-1)
        valid_t = in_range & (slots >= 0)
        if tl.max(valid_t.to(tl.int32), axis=0) != 0:
            safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)
            kv_base = kv_arena_ptr + safe_slots[:, None] * HEAD_DIM
            k0 = tl.load(kv_base + offs_d0[None, :], mask=valid_t[:, None], other=0.0).to(tl.bfloat16)
            scores = tl.dot(q0, tl.trans(k0))
            k1 = tl.load(kv_base + offs_d1[None, :], mask=valid_t[:, None], other=0.0).to(tl.bfloat16)
            scores = tl.dot(q1, tl.trans(k1), scores) * sm_scale
            scores = tl.where(valid_t[None, :], scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid_t[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf16 = p.to(tl.bfloat16)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_bf16, k0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_bf16, k1)
            m_i = m_new

    inv_l = (1.0 / tl.maximum(l_i, 1.0e-30))[:, None]
    out_base = out_ptr + (row * N_LOCAL_HEADS + safe_h[:, None]) * HEAD_DIM
    tl.store(out_base + offs_d0[None, :], (acc0 * inv_l).to(tl.bfloat16), mask=valid_h[:, None])
    tl.store(out_base + offs_d1[None, :], (acc1 * inv_l).to(tl.bfloat16), mask=valid_h[:, None])


def sparse_attn_sm120_forward(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink_f32: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    out: torch.Tensor,
    partial_acc: torch.Tensor,
    partial_m: torch.Tensor,
    partial_l: torch.Tensor,
    sm_scale: float,
    use_splitk: bool = False,
) -> torch.Tensor:
    """SM120 unified SWA-128 + Sparse MLA TopK-512 attention with fused `attn_sink`."""
    rows, n_local_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    max_topk = int(topk_idxs.shape[1])
    if rows == 0:
        return out[:0]

    # Use fixed Split-K (`num_splits=8` for >=512 slots, `4` for >=128 slots) for low-batch
    # decode/verify (`rows <= 64`) when enabled, preserving exact batch invariance across `1..64`.
    if use_splitk and rows <= 64 and max_topk >= 128:
        num_splits = 8 if max_topk >= 512 else 4
        if (
            rows * num_splits <= int(partial_acc.shape[0])
            and rows * num_splits * n_local_heads <= int(partial_m.numel())
            and rows * num_splits * n_local_heads <= int(partial_l.numel())
        ):
            _sm120_sparse_attn_splitk_stage1[(rows, num_splits)](
                q,
                kv_arena,
                topk_idxs,
                partial_acc,
                partial_m,
                partial_l,
                max_topk=max_topk,
                sm_scale=float(sm_scale),
                N_LOCAL_HEADS=n_local_heads,
                HEAD_DIM=head_dim,
                NUM_SPLITS=num_splits,
                BLOCK_K=32,
                num_warps=4,
            )
            _sm120_sparse_attn_splitk_reduce[(rows, n_local_heads)](
                partial_acc,
                partial_m,
                partial_l,
                attn_sink_f32,
                out,
                N_LOCAL_HEADS=n_local_heads,
                HEAD_DIM=head_dim,
                NUM_SPLITS=num_splits,
                num_warps=4,
            )
            return out

    block_k = 64 if head_dim == 512 else 32
    _sm120_sparse_attn_single_stage[(rows,)](
        q,
        kv_arena,
        attn_sink_f32,
        topk_idxs,
        out,
        max_topk=max_topk,
        sm_scale=float(sm_scale),
        N_LOCAL_HEADS=n_local_heads,
        HEAD_DIM=head_dim,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# 9. Native SM120 DSpark K=5 Verify-Prep & Context-KV Epilogue Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _dspark_verify_prep_sm120_kernel(
    out_top2_tokens_ptr,
    verify_token_ids_ptr,
    verify_positions_ptr,
    verify_swa_slots_ptr,
    seq_meta_ptr,
    out_acc_lens_ptr,
    ctx_swa_slots_ptr,
    draft_tokens_ptr,
    draft_positions_ptr,
    draft_last_ctx_pos_ptr,
    noise_token_id: tl.constexpr,
    WIDTH: tl.constexpr,
    K_DRAFT: tl.constexpr,
):
    """GPU-resident DSpark target verification + draft input staging (zero host sync)."""
    s = tl.program_id(0).to(tl.int64)
    ql64 = tl.load(seq_meta_ptr + s * 2 + 0).to(tl.int64)
    max_ctx = tl.load(seq_meta_ptr + s * 2 + 1).to(tl.int64)
    v_base = s * WIDTH
    d_base = s * K_DRAFT

    if ql64 <= 0:
        tl.store(out_acc_lens_ptr + s, tl.full((), 0, dtype=tl.int32))
        for j in tl.static_range(WIDTH):
            tl.store(ctx_swa_slots_ptr + v_base + j, tl.full((), 0, dtype=tl.int64))
        tl.store(draft_tokens_ptr + d_base, tl.full((), 0, dtype=tl.int32))
        for j in tl.static_range(1, K_DRAFT):
            tl.store(draft_tokens_ptr + d_base + j, tl.full((), noise_token_id, dtype=tl.int32))
        for j in tl.static_range(K_DRAFT):
            tl.store(draft_positions_ptr + d_base + j, tl.full((), j + 1, dtype=tl.int32))
        tl.store(draft_last_ctx_pos_ptr + s, tl.full((), -1, dtype=tl.int32))
        return

    ql = tl.minimum(ql64, WIDTH).to(tl.int32)
    acc = tl.full((), 1, dtype=tl.int32)
    alive = tl.full((), 1, dtype=tl.int32)
    for j in tl.static_range(1, WIDTH):
        prev_pred = tl.load(out_top2_tokens_ptr + (v_base + j - 1) * 2).to(tl.int32)
        cur_inp = tl.load(verify_token_ids_ptr + v_base + j).to(tl.int32)
        matched = (j < ql) & (prev_pred == cur_inp)
        alive = tl.where(matched, alive, 0)
        acc = tl.where(alive != 0, j + 1, acc)
    tl.store(out_acc_lens_ptr + s, acc)

    for j in tl.static_range(WIDTH):
        p_val = tl.load(verify_positions_ptr + v_base + j).to(tl.int64)
        valid_j = (j < acc) & (p_val >= 0) & (p_val < max_ctx)
        sw_val = tl.load(verify_swa_slots_ptr + v_base + j).to(tl.int64)
        tl.store(ctx_swa_slots_ptr + v_base + j, tl.where(valid_j, sw_val, 0))

    last_row = v_base + (acc - 1).to(tl.int64)
    last_p = tl.load(verify_positions_ptr + last_row).to(tl.int32)
    anchor = tl.load(out_top2_tokens_ptr + last_row * 2).to(tl.int32)
    pos_next = last_p.to(tl.int64) + 1

    tl.store(draft_last_ctx_pos_ptr + s, last_p)
    tl.store(draft_tokens_ptr + d_base, anchor)
    for j in tl.static_range(1, K_DRAFT):
        tl.store(draft_tokens_ptr + d_base + j, tl.full((), noise_token_id, dtype=tl.int32))

    over_ctx = pos_next >= max_ctx
    for j in tl.static_range(K_DRAFT):
        q_pos = pos_next + j
        clamped = tl.minimum(q_pos, max_ctx - 1)
        valid_pos = tl.where(clamped >= 0, clamped, j + 1)
        out_p = tl.where(over_ctx, j + 1, valid_pos).to(tl.int32)
        tl.store(draft_positions_ptr + d_base + j, out_p)


def dspark_verify_prep_sm120(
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
    """Compute accepted lengths, mask rejected context KV slots, and stage next DSpark draft."""
    if b <= 0:
        return
    _dspark_verify_prep_sm120_kernel[(int(b),)](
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
        noise_token_id=int(noise_token_id),
        WIDTH=int(width),
        K_DRAFT=int(k),
        num_warps=1,
    )


@triton.jit
def _fused_mtp_ctx_kv_epilogue_sm120_kernel(
    kv_in_ptr,
    kv_norm_w_ptr,
    cos_sin_ptr,
    pos_ptr,
    ctx_swa_slots_ptr,
    kv_arena_ptr,
    layer_swa_base: tl.int64,
    dim: tl.constexpr,
    rope_dim: tl.constexpr,
    HALF_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps: tl.constexpr,
):
    """Fused RMSNorm + interleaved RoPE-64 + masked store into `kv_arena` for MTP context KV."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(ctx_swa_slots_ptr + row).to(tl.int64)
    if slot <= 0:
        return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < dim
    x = tl.load(kv_in_ptr + row * dim + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(kv_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / float(dim)
    inv = tl.rsqrt(ms + eps)
    y_bf16 = (x * inv * w).to(tl.bfloat16)

    dst_base = kv_arena_ptr + (layer_swa_base + slot) * dim
    nope_mask = offs < (dim - rope_dim)
    tl.store(dst_base + offs, y_bf16, mask=nope_mask)

    pos = tl.maximum(tl.load(pos_ptr + row).to(tl.int64), 0)
    k = tl.arange(0, HALF_R)
    cs_base = cos_sin_ptr + pos * rope_dim
    c = tl.load(cs_base + 2 * k).to(tl.float32)
    s = tl.load(cs_base + 2 * k + 1).to(tl.float32)

    r_off = dim - rope_dim
    x0_r = tl.load(kv_in_ptr + row * dim + r_off + 2 * k).to(tl.float32)
    x1_r = tl.load(kv_in_ptr + row * dim + r_off + 2 * k + 1).to(tl.float32)
    w0_r = tl.load(kv_norm_w_ptr + r_off + 2 * k).to(tl.float32)
    w1_r = tl.load(kv_norm_w_ptr + r_off + 2 * k + 1).to(tl.float32)
    n0 = (x0_r * inv * w0_r).to(tl.bfloat16).to(tl.float32)
    n1 = (x1_r * inv * w1_r).to(tl.bfloat16).to(tl.float32)
    y0 = n0 * c - n1 * s
    y1 = n0 * s + n1 * c
    tl.store(dst_base + r_off + 2 * k, y0.to(tl.bfloat16))
    tl.store(dst_base + r_off + 2 * k + 1, y1.to(tl.bfloat16))


def fused_mtp_ctx_kv_epilogue_sm120(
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
    """Apply RMSNorm + RoPE and store valid (`slot > 0`) MTP context KV rows into `kv_arena`."""
    rows, dim = int(kv_in.shape[0]), int(kv_in.shape[1])
    if rows == 0:
        return
    block_d = triton.next_power_of_2(dim)
    _fused_mtp_ctx_kv_epilogue_sm120_kernel[(rows,)](
        kv_in,
        kv_norm_w,
        cos_sin,
        positions_i32,
        ctx_swa_slots,
        kv_arena,
        layer_swa_base=int(layer_swa_base),
        dim=dim,
        rope_dim=int(rope_dim),
        HALF_R=int(rope_dim) // 2,
        BLOCK_D=block_d,
        eps=float(eps),
        num_warps=4,
    )


@triton.jit
def _update_prefill_compressor_ring_gpu_kernel(
    state_ptr,
    proj_ptr,
    slots_ptr,
    pos_ptr,
    ring_idx_ptr,
    valid_ptr,
    qsl_ptr,
    prev_kv_ptr,
    prev_sc_ptr,
    stride_prev_kv,
    stride_prev_sc,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """GPU-resident per-sequence cr=2 compressor ring restore + tail update (CUDA-Graph safe)."""
    seq_id = tl.program_id(0).to(tl.int64)
    s_beg = tl.load(qsl_ptr + seq_id).to(tl.int64)
    s_end = tl.load(qsl_ptr + seq_id + 1).to(tl.int64)
    if s_end <= s_beg:
        return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM

    # Restore the preceding even pair for the first row of this sequence before overwriting its ring.
    slot0 = tl.load(slots_ptr + s_beg).to(tl.int64)
    ridx0 = tl.load(ring_idx_ptr + s_beg).to(tl.int64)
    st0_base = state_ptr + ((slot0 * 8 + ridx0) * 2) * HEAD_DIM
    h_kv = tl.load(st0_base + offs, mask=mask, other=0.0)
    h_sc = tl.load(st0_base + HEAD_DIM + offs, mask=mask, other=-1.0e30)
    tl.store(prev_kv_ptr + s_beg * stride_prev_kv + offs, h_kv, mask=mask)
    tl.store(prev_sc_ptr + s_beg * stride_prev_sc + offs, h_sc, mask=mask)

    # At most eight even positions survive in the 8-slot ring; each targets a distinct ring cell.
    start = tl.maximum(s_beg, s_end - 16)
    pos_start = tl.load(pos_ptr + start).to(tl.int32)
    start = start + (pos_start & 1)
    for k in tl.static_range(8):
        r = start + 2 * k
        if r < s_end:
            is_v = tl.load(valid_ptr + r).to(tl.int1)
            if is_v:
                sl = tl.load(slots_ptr + r).to(tl.int64)
                ri = tl.load(ring_idx_ptr + r).to(tl.int64)
                st_base = state_ptr + ((sl * 8 + ri) * 2) * HEAD_DIM
                p_base = proj_ptr + r * (2 * HEAD_DIM)
                kv_v = tl.load(p_base + offs, mask=mask, other=0.0)
                sc_v = tl.load(p_base + HEAD_DIM + offs, mask=mask, other=0.0)
                tl.store(st_base + offs, kv_v, mask=mask)
                tl.store(st_base + HEAD_DIM + offs, sc_v, mask=mask)


def update_prefill_compressor_ring_gpu_sm120(
    state: torch.Tensor,
    projections: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    ring_index: torch.Tensor,
    valid: torch.Tensor,
    qsl: torch.Tensor,
    previous_kv: torch.Tensor,
    previous_score: torch.Tensor,
    num_seqs: int,
) -> None:
    """Restore per-sequence ring history and write surviving even pairs without host sync."""
    if num_seqs <= 0:
        return
    head_dim = int(state.shape[-1])
    if (
        not state.is_contiguous()
        or not projections.is_contiguous()
        or int(projections.shape[1]) != 2 * head_dim
        or int(qsl.numel()) < num_seqs + 1
    ):
        raise ValueError("Invalid prefill compressor ring tensor layout")
    block_d = triton.next_power_of_2(head_dim)
    _update_prefill_compressor_ring_gpu_kernel[(int(num_seqs),)](
        state,
        projections,
        slots,
        positions,
        ring_index,
        valid,
        qsl,
        previous_kv,
        previous_score,
        previous_kv.stride(0),
        previous_score.stride(0),
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )


def update_prefill_compressor_ring(
    state: torch.Tensor,
    projections: torch.Tensor,
    slots: torch.Tensor,
    ring_index: torch.Tensor,
    valid: torch.Tensor,
    previous_kv: torch.Tensor,
    previous_score: torch.Tensor,
    begin: int,
    end: int,
    first_position: int,
) -> None:
    """Restore the preceding pair before a contiguous sequence overwrites its ring."""
    first = slice(begin, begin + 1)
    history = state[slots[first], ring_index[first]]
    previous_kv[first] = history[:, 0]
    previous_score[first] = history[:, 1]

    # At most eight even positions survive. Each targets a distinct ring cell.
    # Keep indices one-dimensional so CUDA never materializes a host scalar.
    start = max(begin, end - 16)
    start += (first_position + start - begin) & 1
    if start >= end:
        return
    tail = slice(start, end, 2)
    dest = torch.where(valid[tail], slots[tail], 0)
    state[dest, ring_index[tail]] = projections[tail].unflatten(1, (2, state.shape[-1]))

@triton.jit(do_not_specialize=["m"])
def _stable_tile_dot(
    x,
    w,
    z,
    m,
    n: tl.constexpr,
    k: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
    j = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
    split = tl.program_id(2).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_slice = k // S
    base_k = split * k_slice
    for off in range(0, k_slice, BK):
        r = base_k + off + tl.arange(0, BK).to(tl.int64)
        a = tl.load(x + i[:, None] * k + r[None, :], mask=i[:, None] < m, other=0)
        b = tl.load(w + j[:, None] * k + r[None, :], mask=j[:, None] < n, other=0)
        acc = tl.dot(a, tl.trans(b), acc)
    m64 = m.to(tl.int64)
    tl.store(
        z + split * m64 * n + i[:, None] * n + j[None, :],
        acc,
        mask=(i[:, None] < m) & (j[None, :] < n),
    )


@triton.jit(do_not_specialize=["N"])
def _stable_tile_reduce(
    x,
    y,
    N,
    S: tl.constexpr,
    ALIGN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tot = N.to(tl.int64) * ALIGN
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    r = tl.arange(0, S).to(tl.int64)
    vals = tl.load(x + r[:, None] * tot + offs[None, :], mask=offs[None, :] < tot, other=0.0)
    tl.store(y + offs, tl.sum(vals, axis=0), mask=offs < tot)


def stable_mm(x, w, y, S, B=32):
    m, k = x.shape
    n = w.shape[0]
    assert k % (64 * S) == 0 and x.is_contiguous() and w.is_contiguous() and y.is_contiguous()
    use_large_tile = m >= 512 and n >= 64
    bm = 64 if use_large_tile else 16
    bn = 64 if use_large_tile else B
    warps = 4 if use_large_tile else 2
    scratch = torch.empty(S, m, n, dtype=torch.float32, device=x.device)
    _stable_tile_dot[(triton.cdiv(m, bm), triton.cdiv(n, bn), S)](
        x, w, scratch, m, n, k, bm, bn, 64, S, num_warps=warps, num_stages=3
    )
    _stable_tile_reduce[(triton.cdiv(m * n, 256),)](
        scratch, y, m, S, n, 256, num_warps=4
    )
    return y
