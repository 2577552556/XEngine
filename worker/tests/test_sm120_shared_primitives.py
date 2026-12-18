# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU & SM120 GPU verification suite for shared operator primitives (`kernels_sm120/primitives`)."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

WORKER_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKER_ROOT / "xengine_worker" / "kernels_sm120" / "primitives" / "manifest.py"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def test_primitive_manifest_is_ast_parseable_without_gpu() -> None:
    assert MANIFEST_PATH.is_file()
    tree = ast.parse(MANIFEST_PATH.read_text(encoding="utf-8"), filename=str(MANIFEST_PATH))
    parsed: dict[str, dict[str, str]] | None = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "REGISTERED_PRIMITIVES" and node.value is not None:
                parsed = ast.literal_eval(node.value)
    assert parsed is not None
    expected_shared = {
        "gemm.fp8_e4m3_block128.bf16_out",
        "gemm.grouped_moe_fp8_e4m3_block128.bf16_out",
        "norm.rmsnorm_gemma_unit_offset",
        "norm.rmsnorm_t5_bf16_mul",
        "norm.rmsnorm_mxfp8_group32",
        "rope.interleaved_fp32_pairs",
        "rope.neox_half_rotary_fp32",
        "attn.mla_absorbed_latent",
        "attn.mla_absorbed_gated_sink",
        "hc4.widen_streams_4x",
    }
    assert expected_shared.issubset(parsed.keys())
    for pid, meta in parsed.items():
        assert SHA256_RE.match(meta["ring0_math_sha256"]), f"Invalid hash on {pid}"
        assert ":" in meta["entrypoint"], f"Invalid entrypoint on {pid}"


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _compiled_cache_count(jit_fn: object) -> int:
    cache = getattr(jit_fn, "device_caches", None)
    if isinstance(cache, dict):
        return sum(len(v[0]) if isinstance(v, tuple) and v else len(v) for v in cache.values())
    inner = getattr(jit_fn, "cache", None)
    if isinstance(inner, dict):
        return sum(len(v) if isinstance(v, dict) else 1 for v in inner.values())
    return 0


@pytest.mark.skipif(not _cuda_available(), reason="Requires SM120 CUDA GPU")
def test_rmsnorm_and_stream_widen_bit_exact_parity_across_qwen_and_hy4() -> None:
    import torch

    from evokernels.sm120 import qwen35_ops, qwen4_ops
    from evokernels.sm120.primitives import rmsnorm, stream_widen

    torch.manual_seed(20261206)
    device = torch.device("cuda:0")

    # 1. Qwen3.5 `D=2048` zero-centered Gemma RMSNorm + fused add RMSNorm bit-exactness
    x_2048 = torch.randn((19, 2048), device=device, dtype=torch.bfloat16)
    w_2048 = (torch.randn((2048,), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
    out_q35 = torch.empty_like(x_2048)
    qwen35_ops.zero_centered_rmsnorm(x_2048, w_2048, out=out_q35, eps=1e-6)
    ref_gemma = (
        (x_2048.float() * torch.rsqrt(x_2048.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6))
        * (1.0 + w_2048.float())
    ).to(torch.bfloat16)
    assert torch.allclose(out_q35, ref_gemma, atol=1e-2, rtol=1e-2)

    res_a = x_2048.clone()
    res_b = x_2048.clone()
    delta = torch.randn_like(x_2048)
    norm_a = torch.empty_like(x_2048)
    norm_b = torch.empty_like(x_2048)
    qwen35_ops.fused_add_zero_centered_rmsnorm(
        delta, res_a, w_2048, normed_out=norm_a, eps=1e-6
    )
    rmsnorm.fused_add_rmsnorm_gemma_unit_offset(
        delta, res_b, w_2048, normed_out=norm_b, eps=1e-6
    )
    assert torch.equal(res_a, res_b)
    assert torch.equal(norm_a, norm_b)

    # 2. Qwen4 grouped `[rows, 8192]` & ungrouped `8192` + `widen_streams_4x`
    x_8192 = torch.randn((13, 8192), device=device, dtype=torch.bfloat16)
    w_8192 = (torch.randn((8192,), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
    out_grp = torch.empty_like(x_8192)
    qwen4_ops.grouped_zero_centered_rmsnorm(x_8192, w_8192, out=out_grp, eps=1e-6)
    xg = x_8192.view(13, 4, 2048).float()
    wg = w_8192.view(1, 4, 2048).float()
    ref_grp = ((xg * torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * (1.0 + wg)).to(
        torch.bfloat16
    ).view(13, 8192)
    assert torch.allclose(out_grp, ref_grp, atol=1e-2, rtol=1e-2)

    out_ungrp = torch.empty_like(x_8192)
    qwen4_ops.ungrouped_zero_centered_rmsnorm_8192(x_8192, w_8192, out=out_ungrp, eps=1e-6)
    ref_ungrp = (
        (x_8192.float() * torch.rsqrt(x_8192.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6))
        * (1.0 + w_8192.float())
    ).to(torch.bfloat16)
    assert torch.allclose(out_ungrp, ref_ungrp, atol=1e-2, rtol=1e-2)

    widened_q4 = torch.empty((13, 8192), device=device, dtype=torch.bfloat16)
    qwen4_ops.widen_streams_4x(x_2048[:13], out=widened_q4)
    assert torch.equal(widened_q4, x_2048[:13].repeat(1, 4))

    # Hy4 `H=3072` 4-stream widening + T5 pre-cast BF16 RMSNorm exactness:
    x_3072 = torch.randn((11, 3072), device=device, dtype=torch.bfloat16)
    w_3072 = torch.randn((3072,), device=device, dtype=torch.bfloat16)
    widened_hy4 = stream_widen.widen_streams_4x(x_3072)
    assert torch.equal(widened_hy4, x_3072.repeat(1, 4))

    out_t5 = rmsnorm.rmsnorm_t5_bf16_mul(x_3072, w_3072, eps=1e-5)
    ref_t5 = (
        x_3072.float() * torch.rsqrt(x_3072.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    ).to(torch.bfloat16) * w_3072
    assert torch.allclose(out_t5, ref_t5, atol=1e-2, rtol=1e-2)
    # Confirm Gemma unit-offset and T5 BF16-mul produce distinct results on identical inputs:
    out_gemma_3072 = rmsnorm.rmsnorm_gemma_unit_offset(x_3072, w_3072, eps=1e-5)
    assert not torch.allclose(out_t5, out_gemma_3072, atol=5e-2)


@pytest.mark.skipif(not _cuda_available(), reason="Requires SM120 CUDA GPU")
def test_fp8_block128_gemm_moe_cudagraph_and_zero_recompilations() -> None:
    import torch
    import torch.nn.functional as F

    from evokernels.sm120.primitives import fp8_block128_gemm

    torch.manual_seed(42)
    device = torch.device("cuda:0")

    # Test narrow padded N=320 (b12x N64 sweet spot) and Hy4 K=3072 across rag-tile M buckets
    n_cols, k_cols = 320, 3072
    w_f32 = torch.randn((n_cols, k_cols), device=device, dtype=torch.float32) * 0.05
    n_blks = (n_cols + 127) // 128
    k_blks = k_cols // 128
    w_fp8 = torch.empty((n_cols, k_cols), device=device, dtype=torch.float8_e4m3fn)
    w_scale = torch.empty((n_blks, k_blks), device=device, dtype=torch.float32)
    for nb in range(n_blks):
        n0, n1 = nb * 128, min(n_cols, (nb + 1) * 128)
        for kb in range(k_blks):
            k0, k1 = kb * 128, (kb + 1) * 128
            tile = w_f32[n0:n1, k0:k1]
            s = torch.clamp(tile.abs().amax() / 448.0, min=1e-12)
            w_scale[nb, kb] = s
            w_fp8[n0:n1, k0:k1] = (tile / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    # Warm up all 3 M-bucket tiers (<=16, <=64, >64), then verify ZERO Triton recompilations
    for warm_m in (4, 32, 96):
        xw = torch.randn((warm_m, k_cols), device=device, dtype=torch.bfloat16)
        _ = fp8_block128_linear_out = fp8_block128_gemm.fp8_block128_linear(xw, w_fp8, w_scale)
        assert fp8_block128_linear_out.shape == (warm_m, n_cols)

    c0 = _compiled_cache_count(fp8_block128_gemm._fp8_block128_matmul_kernel)
    for rag_m in (1, 7, 16, 24, 63, 64, 129):
        x = torch.randn((rag_m, k_cols), device=device, dtype=torch.bfloat16)
        out = fp8_block128_gemm.fp8_block128_linear(x, w_fp8, w_scale)
        # Dequantize w_fp8 + x_fp8 for exact reference
        xq, xs = fp8_block128_gemm.quantize_activation_fp8_per_token_128(x)
        x_deq = (xq.float().view(rag_m, k_blks, 128) * xs.unsqueeze(-1)).view(rag_m, k_cols)
        w_deq = torch.empty_like(w_f32)
        for nb in range(n_blks):
            n0, n1 = nb * 128, min(n_cols, (nb + 1) * 128)
            for kb in range(k_blks):
                k0, k1 = kb * 128, (kb + 1) * 128
                w_deq[n0:n1, k0:k1] = w_fp8[n0:n1, k0:k1].float() * w_scale[nb, kb]
        ref = (x_deq @ w_deq.T).to(torch.bfloat16)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
        assert float(cos) > 0.9999
    c1 = _compiled_cache_count(fp8_block128_gemm._fp8_block128_matmul_kernel)
    assert c1 == c0, f"Unexpected Triton recompilation across rag-tile M values ({c0} -> {c1})"

    # CUDA Graph capture & replay bit-exactness on grouped MoE FP8 Block-128 GEMV
    e_cnt, moe_n, moe_k, topk = 4, 256, 512, 2
    mw_fp8 = torch.randn((e_cnt, moe_n, moe_k), device=device, dtype=torch.float32).clamp(
        -1.0, 1.0
    ).to(torch.float8_e4m3fn)
    mw_scale = torch.full((e_cnt, moe_n // 128, moe_k // 128), 0.02, device=device)
    mx = torch.randn((8, moe_k), device=device, dtype=torch.bfloat16)
    t_ids = torch.tensor(
        [[0, 2], [1, 3], [2, 0], [3, 1], [0, 1], [2, 3], [1, 2], [3, 0]],
        device=device,
        dtype=torch.int32,
    )
    t_w = torch.full((8, topk), 0.5, device=device, dtype=torch.bfloat16)
    eager_moe = fp8_block128_gemm.grouped_moe_fp8_block128_gemv(
        mx, mw_fp8, mw_scale, t_ids, t_w
    )
    graph_out = torch.empty_like(eager_moe)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fp8_block128_gemm.grouped_moe_fp8_block128_gemv(
            mx, mw_fp8, mw_scale, t_ids, t_w, out=graph_out
        )
    g.replay()
    assert torch.equal(eager_moe, graph_out)


@pytest.mark.skipif(not _cuda_available(), reason="Requires SM120 CUDA GPU")
def test_rope_canary_slices_and_symbolic_absorbed_mla_dsv41_and_hy4() -> None:
    import math
    import torch

    from evokernels.sm120.primitives import mla_absorbed, rope

    torch.manual_seed(99)
    device = torch.device("cuda:0")

    # 1. Partial NeoX RoPE (`rotary_dim=64` inside `head_dim=256`): `[..., 64:256]` MUST stay bit-exact!
    qk = torch.randn((7, 8, 256), device=device, dtype=torch.bfloat16)
    canary_tail = qk[:, :, 64:].clone()
    cos = torch.randn((7, 32), device=device, dtype=torch.bfloat16)
    sin = torch.randn((7, 32), device=device, dtype=torch.bfloat16)
    rope.apply_neox_rope_inplace(qk, cos, sin, rotary_dim=64)
    assert torch.equal(qk[:, :, 64:], canary_tail), "Partial NeoX RoPE corrupted unrotated tail!"

    # 2. Interleaved FP32 RoPE (`D_rot=64`) parity
    qr = torch.randn((7, 8, 64), device=device, dtype=torch.bfloat16)
    qr_orig = qr.clone().float()
    rope.apply_interleaved_rope_inplace(qr, cos, sin)
    xe = qr_orig[..., 0::2]
    xo = qr_orig[..., 1::2]
    cf = cos.float().unsqueeze(1)
    sf = sin.float().unsqueeze(1)
    ref_qr = torch.stack((xe * cf - xo * sf, xo * cf + xe * sf), dim=-1).flatten(-2).to(
        torch.bfloat16
    )
    assert torch.allclose(qr, ref_qr, atol=1e-2, rtol=1e-2)

    # 3. Symbolic Absorbed MLA on BOTH DeepSeek-V4.1 (512+64) and Hy4-flash (256+64 + sinks + gate),
    #    including negative padding slot (`slot = -1`) canary safety and `seq_len = 0` NaN-freedom!
    for kv_lora, use_sink_gate in ((512, False), (256, True)):
        d_rope = 64
        page_size = 16
        kv_cache = torch.full(
            (6, page_size, kv_lora + d_rope), -7.25, device=device, dtype=torch.bfloat16
        )
        # Page 0 is reserved canary page -> `slot_mapping = -1` must NEVER touch Page 0!
        page0_canary = kv_cache[0].clone()
        seq_len = 21
        k_lat = torch.randn((seq_len + 2, kv_lora), device=device, dtype=torch.bfloat16)
        k_rot = torch.randn((seq_len + 2, d_rope), device=device, dtype=torch.bfloat16)
        slots = torch.tensor(
            [16 + i for i in range(seq_len)] + [-1, -1], device=device, dtype=torch.int32
        )
        mla_absorbed.write_mla_kv_cache(k_lat, k_rot, kv_cache, slots)
        assert torch.equal(kv_cache[0], page0_canary), "Negative slot overwrote canary KV page!"

        # Batch=2: seq 0 has length 21 (pages 1, 2), seq 1 has `seq_len=0` (all-`-inf` pathology guard!)
        b_sz, n_heads = 2, 8
        qn = torch.randn((b_sz, n_heads, kv_lora), device=device, dtype=torch.bfloat16)
        qrot = torch.randn((b_sz, n_heads, d_rope), device=device, dtype=torch.bfloat16)
        pt = torch.tensor([[1, 2, 0], [0, 0, 0]], device=device, dtype=torch.int32)
        sl = torch.tensor([seq_len, 0], device=device, dtype=torch.int32)
        sm_scale = 1.0 / math.sqrt(kv_lora + d_rope)
        sinks = torch.randn((n_heads,), device=device, dtype=torch.float32) if use_sink_gate else None
        gate = (
            torch.randn((b_sz, n_heads, kv_lora), device=device, dtype=torch.bfloat16)
            if use_sink_gate
            else None
        )
        out_mla = mla_absorbed.paged_mla_absorbed_decode(
            qn, qrot, kv_cache, pt, sl, sm_scale=sm_scale, sinks=sinks, gate=gate
        )
        assert torch.isfinite(out_mla).all(), "NaN/Inf detected on zero-length / absorbed MLA!"
        assert torch.all(out_mla[1] == 0), "Zero-length sequence must produce exact zero vector!"

        # Exact reference check for Batch 0 (`seq_len = 21`)
        kl_valid = k_lat[:seq_len].float()
        kr_valid = k_rot[:seq_len].float()
        scores = (
            torch.matmul(qn[0].float(), kl_valid.T) + torch.matmul(qrot[0].float(), kr_valid.T)
        ) * sm_scale
        if sinks is not None:
            scores_cat = torch.cat([scores, sinks.unsqueeze(-1)], dim=-1)
            probs = torch.softmax(scores_cat, dim=-1)[:, :seq_len]
        else:
            probs = torch.softmax(scores, dim=-1)
        ref_out = torch.matmul(probs, kl_valid)
        if gate is not None:
            ref_out = ref_out * torch.sigmoid(gate[0].float())
        assert torch.allclose(out_mla[0], ref_out.to(torch.bfloat16), atol=1.5e-2, rtol=1.5e-2)
