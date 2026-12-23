# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic AST zero-vLLM guard and GPU numerical equivalence tests for SM120 native ops."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


_ZERO_VLLM_FILES = (
    Path(__file__).resolve().parents[1]
    / "xengine_worker"
    / "kernels_sm120"
    / "b12x_w4a8_compact.py",
    Path(__file__).resolve().parents[1]
    / "xengine_worker"
    / "kernels_sm120"
    / "dsv41_native_ops.py",
    Path(__file__).resolve().parents[1]
    / "xengine_worker"
    / "models"
    / "deepseek_v41_sm120.py",
    Path(__file__).resolve().parents[1]
    / "xengine_worker"
    / "models"
    / "deepseek_v41_sm120_dspark.py",
)


def test_dsv41_native_ops_has_zero_vllm_imports() -> None:
    """Ratchet guard: SM120 native DeepSeek-V4.1 modules must never import any `vllm` module."""
    offenders: list[str] = []
    for path in _ZERO_VLLM_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "vllm" or alias.name.startswith("vllm."):
                        offenders.append(f"{path.name}:L{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "vllm" or mod.startswith("vllm."):
                    offenders.append(f"{path.name}:L{node.lineno}: from {mod} import ...")
    assert not offenders, (
        "[SM120-NO-VLLM] SM120 native DeepSeek-V4.1 modules must have zero vllm imports | "
        "why: vLLM internal APIs drift across versions and break SM120 workers | "
        f"Fix: remove {offenders}"
    )


def test_sm120_no_hardcoded_shape_tactic_tables() -> None:
    """Ratchet guard: SM120 kernels must derive staging from structural occupancy/tiles, not shape tables."""
    forbidden_names = {"_MEASURED_TACTICS", "_b12x_gemm_mxfp8_runner"}
    offenders: list[str] = []
    for path in _ZERO_VLLM_FILES[:2]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                offenders.append(f"{path.name}:L{node.lineno}:{node.id}")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in forbidden_names:
                        offenders.append(f"{path.name}:L{node.lineno}:{alias.name}")
    assert not offenders, (
        "[SM120-NO-SHAPE-TABLE] SM120 operators must not hardcode per-shape GEMM/MoE tactic tables | "
        "why: hardcoded frequent-shape tables overfit one model size and call unstable private runners | "
        f"Fix: derive kernel staging from structural SM occupancy / tile count and remove {offenders}"
    )


def test_select_compact_w4a8_stages_regimes_and_bounds() -> None:
    from evokernels.sm120.b12x_w4a8_compact import select_compact_w4a8_stages

    # n=320 -> n_tiles=3 (<4 => phase2_stages=2); proj_ctas = max_tokens * 6 * 2 * 3 = 36 * max_tokens
    assert select_compact_w4a8_stages(max_tokens=1, num_topk=6, n=320, sm_count=156) == (8, 2)
    assert select_compact_w4a8_stages(max_tokens=4, num_topk=6, n=320, sm_count=156) == (8, 2)
    assert select_compact_w4a8_stages(max_tokens=8, num_topk=6, n=320, sm_count=156) == (4, 2)
    # n=512 -> n_tiles=4 (>=4 => phase2_stages=4); proj_ctas = max_tokens * 6 * 2 * 4 = 48 * max_tokens
    assert select_compact_w4a8_stages(max_tokens=2, num_topk=6, n=512, sm_count=156) == (8, 4)
    assert select_compact_w4a8_stages(max_tokens=4, num_topk=6, n=512, sm_count=156) == (4, 4)

    for bad in (
        dict(max_tokens=0, num_topk=6, n=320, sm_count=156),
        dict(max_tokens=1, num_topk=0, n=320, sm_count=156),
        dict(max_tokens=1, num_topk=6, n=96, sm_count=156),
        dict(max_tokens=1, num_topk=6, n=320, sm_count=0),
    ):
        with pytest.raises(ValueError, match="Invalid compact W4A8 geometry"):
            select_compact_w4a8_stages(**bad)


def test_mxfp4_effective_intermediate_padding() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from evokernels.sm120.dsv41_native_ops import mxfp4_effective_intermediate
    from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner
    from xengine_worker.models.deepseek_v41_sm120_dspark import DeepSeekV41Sm120DSparkDrafter

    assert DeepSeekV41Sm120StepRunner.backend_name == "sm120"
    assert DeepSeekV41Sm120DSparkDrafter is not None
    assert mxfp4_effective_intermediate(288) == 320
    assert mxfp4_effective_intermediate(576) == 576
    assert mxfp4_effective_intermediate(256) == 256
    assert mxfp4_effective_intermediate(320) == 320


def test_sm120_native_ops_gpu_numerical_equivalence() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    import torch.nn.functional as F

    from evokernels.sm120.dsv41_native_ops import (
        B12xMxfp4MoeExecutor,
        Sm120WorkspaceArena,
        apply_rope_inplace_sm120,
        dspark_verify_prep_sm120,
        dsv41_router_topk_sm120,
        engram_gated_residual_sm120,
        engram_lookup_dequant_sm120,
        ep_remap_topk_sm120,
        fused_mtp_ctx_kv_epilogue_sm120,
        indexer_paged_score_sm120,
        indexer_select_topk_and_candidates_sm120,
        mhc_mixes_sinkhorn_sm120,
        mhc_post_sm120,
        mhc_pre_rmsnorm_sm120,
        mxfp8_linear,
        prepare_b12x_mxfp4_moe_weights,
        prepare_mxfp8_linear_weight,
        rmsnorm_bf16_sm120,
        sparse_attn_sm120_forward,
        swiglu_limit_from_fused_w13_sm120,
    )

    device = torch.device("cuda", 0)
    torch.manual_seed(42)

    # 1. Sm120WorkspaceArena
    arena = Sm120WorkspaceArena(1024 * 1024, device)
    v = arena.view((64, 128), torch.float32, offset_bytes=0)
    assert v.shape == (64, 128) and v.dtype == torch.float32
    with pytest.raises(RuntimeError, match="Sm120WorkspaceArena overflow"):
        arena.view((1024, 1024), torch.float32)

    # 2. RMSNorm
    x = torch.randn((16, 5120), dtype=torch.bfloat16, device=device)
    w = torch.randn((5120,), dtype=torch.bfloat16, device=device)
    out = rmsnorm_bf16_sm120(x, w, eps=1.0e-20, out=torch.empty_like(x))
    ref = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1.0e-20) * w.float()).to(torch.bfloat16)
    assert (out.float() - ref.float()).abs().max().item() < 2e-2

    # 3. Interleaved RoPE forward + inverse roundtrip
    q = torch.randn((8, 8, 512), dtype=torch.bfloat16, device=device)
    q_orig = q.clone()
    angles = torch.randn((64, 32), dtype=torch.float32, device=device)
    cs = torch.empty((64, 64), dtype=torch.float32, device=device)
    cs[:, 0::2] = torch.cos(angles)
    cs[:, 1::2] = torch.sin(angles)
    pos = torch.tensor([0, 1, 5, 12, 31, 40, 55, 63], dtype=torch.int32, device=device)
    apply_rope_inplace_sm120(q, cs, pos, rope_dim=64, inverse=False)
    apply_rope_inplace_sm120(q, cs, pos, rope_dim=64, inverse=True)
    assert (q.float() - q_orig.float()).abs().max().item() < 3e-2

    # 4. MHC mixes + Sinkhorn + pre_rmsnorm + post
    rows, H = 6, 5120
    h = torch.randn((rows, 4, H), dtype=torch.bfloat16, device=device) * 0.2
    hc_fn = torch.randn((24, 4 * H), dtype=torch.bfloat16, device=device) * 0.02
    hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    hc_bs = torch.randn((24,), dtype=torch.float32, device=device) * 0.1
    pre = torch.empty((rows, 4), dtype=torch.float32, device=device)
    post = torch.empty((rows, 4), dtype=torch.float32, device=device)
    comb = torch.empty((rows, 4, 4), dtype=torch.float32, device=device)
    mhc_mixes_sinkhorn_sm120(
        h,
        hc_fn,
        hc_sc,
        hc_bs,
        pre_out=pre,
        post_out=post,
        comb_out=comb.view(rows, 16),
        raw_proj_buf=torch.empty((rows, 24), dtype=torch.bfloat16, device=device),
        inv_rms_buf=torch.empty((rows,), dtype=torch.float32, device=device),
    )
    # Doubly stochastic check on Sinkhorn output
    assert (comb.sum(dim=-1) - 1.0).abs().max().item() < 1e-3
    assert (comb.sum(dim=-2) - 1.0).abs().max().item() < 1e-3

    norm_out = torch.empty((rows, H), dtype=torch.bfloat16, device=device)
    mhc_pre_rmsnorm_sm120(h, pre, w, out=norm_out)
    mixed_ref = (h.float() * pre.unsqueeze(-1)).sum(dim=1)
    norm_ref = (mixed_ref * torch.rsqrt(mixed_ref.square().mean(-1, keepdim=True) + 1.0e-20) * w.float()).to(torch.bfloat16)
    assert (norm_out.float() - norm_ref.float()).abs().max().item() < 3e-2

    sub = torch.randn((rows, H), dtype=torch.bfloat16, device=device) * 0.2
    h_next = torch.empty_like(h)
    mhc_post_sm120(sub, h, post, comb.view(rows, 16), out=h_next)
    # Official DeepSeek-V4.1 `comb[i, s]` maps source stream `i` -> target stream `s`:
    # `out[:, s, d] = sum_i comb[:, i, s] * h[:, i, d] + post[:, s] * sub[:, d]`.
    h_next_ref = torch.einsum("bis,bid->bsd", comb, h.float()) + post.unsqueeze(-1) * sub.float().unsqueeze(1)
    assert (h_next.float() - h_next_ref).abs().max().item() < 3e-2

    # Ratchet guard against transposed `comb[s, i]` bug: use an asymmetric cyclic permutation matrix.
    perm_comb = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0).expand(rows, 4, 4).contiguous()
    h_perm_out = torch.empty_like(h)
    mhc_post_sm120(torch.zeros_like(sub), h, torch.zeros_like(post), perm_comb.view(rows, 16), out=h_perm_out)
    # Stream i=0 maps to s=1, i=1 -> s=2, i=2 -> s=3, i=3 -> s=0.
    assert torch.equal(h_perm_out[:, 1], h[:, 0])
    assert torch.equal(h_perm_out[:, 2], h[:, 1])
    assert torch.equal(h_perm_out[:, 3], h[:, 2])
    assert torch.equal(h_perm_out[:, 0], h[:, 3])

    # 5. Router Top-K (exact match to FP32 reference)
    gw = torch.randn((384, H), dtype=torch.bfloat16, device=device) * 0.05
    gb = torch.randn((384,), dtype=torch.float32, device=device) * 0.05
    ow = torch.empty((rows, 6), dtype=torch.float32, device=device)
    oi = torch.empty((rows, 6), dtype=torch.int32, device=device)
    dsv41_router_topk_sm120(norm_out, gw, gb, top_k=6, route_scale=1.5, out_weights=ow, out_indices=oi)
    logits_ref = F.linear(norm_out, gw).float()
    scores_ref = torch.sqrt(F.softplus(logits_ref, beta=1.0, threshold=20.0).clamp_min(0.0))
    _, idx_ref = torch.topk(scores_ref + gb.unsqueeze(0), k=6, dim=-1, largest=True, sorted=True)
    sel_ref = torch.gather(scores_ref, dim=-1, index=idx_ref)
    w_ref = sel_ref * (1.5 / sel_ref.sum(dim=-1, keepdim=True).clamp_min(1.0e-20))
    assert torch.equal(oi, idx_ref.to(torch.int32))
    assert (ow - w_ref).abs().max().item() < 1e-4

    # 5b. Fused clamped SwiGLU from [w1; w3]
    gu = torch.randn((rows, 2 * 288), dtype=torch.bfloat16, device=device) * 6.0
    sh_out = torch.empty((rows, 288), dtype=torch.bfloat16, device=device)
    swiglu_limit_from_fused_w13_sm120(gu, out=sh_out, swiglu_limit=10.0)
    sh_ref = (F.silu(gu[:, :288].float().clamp(max=10.0)) * gu[:, 288:].float().clamp(-10.0, 10.0)).to(torch.bfloat16)
    assert (sh_out.float() - sh_ref.float()).abs().max().item() < 5e-2

    # 6. UVA Pinned-Host Engram Lookup + Gated Residual
    tok_map = torch.arange(128, dtype=torch.int64, device=device)
    mult = torch.tensor([3, 5, 7, 11], dtype=torch.int64, device=device)
    primes = torch.full((24,), 17, dtype=torch.int64, device=device)
    offsets = torch.arange(24, dtype=torch.int64, device=device) * 17
    host_w = torch.randint(0, 120, (512, 256), dtype=torch.uint8, pin_memory=True)
    host_s = torch.full((512, 8), 127, dtype=torch.uint8, pin_memory=True)
    toks = torch.tensor([10, 20, 30, 40], dtype=torch.int32, device=device)
    lb = torch.tensor([[1, 2, 3]], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 4], dtype=torch.int32, device=device)
    rseq = torch.zeros((4,), dtype=torch.int32, device=device)
    eng_out = torch.empty((4, 24 * 256), dtype=torch.bfloat16, device=device)
    engram_lookup_dequant_sm120(
        toks, lb, qsl, rseq, tok_map, mult, primes, offsets, host_w, host_s, eng_out,
        vocab_start=0, vocab_end=512, pad_comp_id=2,
    )
    assert torch.isfinite(eng_out).all() and eng_out.abs().sum().item() > 0.0

    h_eng = h[:4].clone()
    kv_proj = torch.randn((4, 5 * H), dtype=torch.bfloat16, device=device) * 0.1
    qkp = torch.randn((4, H), dtype=torch.float32, device=device) * 0.1
    h_eng_ref = h_eng.float().clone()
    key_ref = kv_proj[:, : 4 * H].float().view(4, 4, H)
    val_ref = kv_proj[:, 4 * H :].float().unsqueeze(1)
    rstd_ref = torch.rsqrt(h_eng_ref.square().mean(-1) + 1e-20) * torch.rsqrt(key_ref.square().mean(-1) + 1e-20)
    dot_ref = (h_eng_ref * qkp.unsqueeze(0) * key_ref).sum(-1) * rstd_ref * (H**-0.5)
    gate_ref = torch.sigmoid(torch.copysign(dot_ref.abs().clamp_min(1e-6).sqrt(), dot_ref))
    h_eng_ref = (h_eng_ref + gate_ref.unsqueeze(-1) * val_ref).to(torch.bfloat16)
    engram_gated_residual_sm120(h_eng, kv_proj, qkp)
    assert (h_eng.float() - h_eng_ref.float()).abs().max().item() < 2e-2

    # 7. Indexer paged score + Top-K selection (including odd-pos `(pos + 1) // cr` & `last_blk` pinning)
    q_idx = torch.randn((4, 4, 128), dtype=torch.bfloat16, device=device) * 0.2
    w_idx = torch.randn((4, 4), dtype=torch.bfloat16, device=device) * 0.2
    k_cache = torch.randn((8, 64, 128), dtype=torch.bfloat16, device=device) * 0.2
    mla_bt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=device)
    pos_idx = torch.tensor([100, 101, 200, 250], dtype=torch.int32, device=device)
    scores = torch.empty((4, 160), dtype=torch.float32, device=device)
    indexer_paged_score_sm120(
        q_idx, w_idx, k_cache, mla_bt, rseq, pos_idx,
        scores_out=scores, weight_scale=1.0 / 64.0, compress_ratio=2,
        lat_pp=64, bt_width=4, eff_max_c=160,
    )
    # Odd position `pos=101` must see `(101 + 1) // 2 = 51` latents (index 50 valid, 51 masked),
    # while even `pos=100` sees `(100 + 1) // 2 = 50` latents (index 49 valid, 50 masked).
    assert scores[0, 49].item() > -1.0e20 and scores[0, 50].item() < -1.0e20
    assert scores[1, 50].item() > -1.0e20 and scores[1, 51].item() < -1.0e20
    topk_buf = torch.full((4, 640), -1, dtype=torch.int32, device=device)
    indexer_select_topk_and_candidates_sm120(
        scores, mla_bt, rseq, pos_idx,
        shared_full_topk_buf=topk_buf, compress_ratio=2, lat_pp=64, mla_arena_base=1000,
    )
    assert (topk_buf[3, 128 : 128 + 125] >= 1000).all()

    # Candidate-block pinning guard: even when `last_blk` has the worst score, it MUST remain selected.
    pin_scores = torch.full((1, 1024), 10.0, dtype=torch.float32, device=device)
    pin_scores[0, 640:] = -1.0e30
    pin_scores[0, 608:640] = -100.0  # last valid block (block 19 for 640 latents / block_size=32)
    pin_bt = torch.arange(1, 17, dtype=torch.int32, device=device).unsqueeze(0)
    pin_topk = torch.full((1, 640), -1, dtype=torch.int32, device=device)
    cand_mask = indexer_select_topk_and_candidates_sm120(
        pin_scores,
        pin_bt,
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.tensor([1279], dtype=torch.int32, device=device),  # (1279+1)//2 = 640 latents -> last_blk=19
        shared_full_topk_buf=pin_topk,
        compress_ratio=2,
        lat_pp=64,
        mla_arena_base=1000,
        is_candidate_source=True,
        candidate_block_size=32,
        candidate_topk_blocks=4,
    )
    assert cand_mask is not None
    assert bool(cand_mask[0, 19].item()) is True

    # 7b. DSpark fused verify-prep and MTP context-KV epilogue kernels
    v_pred = torch.tensor(
        [
            [11, 0], [12, 0], [99, 0], [14, 0], [15, 0], [16, 0],  # seq0: match tok[1]=11, tok[2]=12, mismatch tok[3]=13!=99 -> acc=3
            [21, 0], [22, 0], [23, 0], [24, 0], [25, 0], [26, 0],  # seq1: ql=3, match tok[1]=21, tok[2]=22 -> acc=3 (clamped to ql=3)
        ],
        dtype=torch.int32,
        device=device,
    )
    v_tok = torch.tensor([10, 11, 12, 13, 14, 15, 20, 21, 22, 0, 0, 0], dtype=torch.int32, device=device)
    v_pos = torch.tensor([50, 51, 52, 53, 54, 55, 100, 101, 102, 103, 104, 105], dtype=torch.int32, device=device)
    v_swa = torch.tensor([200, 201, 202, 203, 204, 205, 300, 301, 302, 0, 0, 0], dtype=torch.int64, device=device)
    v_meta = torch.tensor([[6, 4096], [3, 4096]], dtype=torch.int64, device=device)
    out_acc = torch.empty((2,), dtype=torch.int32, device=device)
    out_ctx_swa = torch.empty((12,), dtype=torch.int64, device=device)
    out_d_tok = torch.empty((10,), dtype=torch.int32, device=device)
    out_d_pos = torch.empty((10,), dtype=torch.int32, device=device)
    out_d_lcp = torch.empty((2,), dtype=torch.int32, device=device)
    dspark_verify_prep_sm120(
        v_pred, v_tok, v_pos, v_swa, v_meta,
        out_acc_lens=out_acc, ctx_swa_slots=out_ctx_swa,
        draft_tokens=out_d_tok, draft_positions=out_d_pos, draft_last_ctx_pos=out_d_lcp,
        b=2, width=6, k=5, noise_token_id=128799,
    )
    assert out_acc.tolist() == [3, 3]
    assert out_ctx_swa.tolist() == [200, 201, 202, 0, 0, 0, 300, 301, 302, 0, 0, 0]
    assert out_d_tok.tolist() == [99, 128799, 128799, 128799, 128799, 23, 128799, 128799, 128799, 128799]
    assert out_d_pos.tolist() == [53, 54, 55, 56, 57, 103, 104, 105, 106, 107]
    assert out_d_lcp.tolist() == [52, 102]

    mtp_kv_in = torch.randn((4, 512), dtype=torch.bfloat16, device=device) * 0.2
    mtp_norm_w = torch.randn((512,), dtype=torch.bfloat16, device=device)
    mtp_slots = torch.tensor([5, 0, 12, 19], dtype=torch.int64, device=device)
    mtp_pos = torch.tensor([3, 4, 7, 11], dtype=torch.int32, device=device)
    mtp_arena = torch.zeros((64, 512), dtype=torch.bfloat16, device=device)
    fused_mtp_ctx_kv_epilogue_sm120(
        mtp_kv_in, mtp_norm_w, cs, mtp_pos, mtp_slots,
        kv_arena=mtp_arena, layer_swa_base=16, rope_dim=64, eps=1.0e-20,
    )
    ref_mtp = rmsnorm_bf16_sm120(mtp_kv_in, mtp_norm_w, eps=1.0e-20, out=torch.empty_like(mtp_kv_in))
    apply_rope_inplace_sm120(ref_mtp.unsqueeze(1), cs, mtp_pos, rope_dim=64, inverse=False)
    assert (mtp_arena[16 + 5].float() - ref_mtp[0].float()).abs().max().item() < 2e-2
    assert (mtp_arena[16 + 12].float() - ref_mtp[2].float()).abs().max().item() < 2e-2
    assert (mtp_arena[16 + 19].float() - ref_mtp[3].float()).abs().max().item() < 2e-2
    assert mtp_arena[16 + 0].abs().sum().item() == 0.0

    # 8. Sparse MLA + SWA Attention (Split-K AND Single-Stage) with fused attn_sink
    kv_arena = torch.randn((1024, 512), dtype=torch.bfloat16, device=device) * 0.1
    attn_sink = torch.randn((8,), dtype=torch.float32, device=device) * 0.5
    for test_rows in (4, 80):
        q_a = torch.randn((test_rows, 8, 512), dtype=torch.bfloat16, device=device) * 0.2
        idxs = torch.randint(0, 1024, (test_rows, 160), dtype=torch.int32, device=device)
        idxs[:, 140:] = -1
        out_a = torch.empty_like(q_a)
        p_acc = torch.empty((test_rows * 8, 8, 512), dtype=torch.float32, device=device)
        p_m = torch.empty((test_rows * 8, 8), dtype=torch.float32, device=device)
        p_l = torch.empty((test_rows * 8, 8), dtype=torch.float32, device=device)
        sparse_attn_sm120_forward(
            q_a, kv_arena, attn_sink, idxs,
            out=out_a, partial_acc=p_acc, partial_m=p_m, partial_l=p_l,
            sm_scale=512.0**-0.5,
        )
        # Exact FP32 reference for row 0
        valid = idxs[0] >= 0
        k0 = kv_arena[idxs[0, valid]].float()
        s0 = (q_a[0].float() @ k0.T) * (512.0**-0.5)
        s0_with_sink = torch.cat([s0, attn_sink.unsqueeze(1)], dim=1)
        p0 = torch.softmax(s0_with_sink, dim=-1)[:, :-1]
        ref0 = (p0 @ k0).to(torch.bfloat16)
        assert (out_a[0].float() - ref0.float()).abs().max().item() < 2e-2

    # 9. SM120-only MXFP8 Linear + b12x MXFP4 MoE
    cc = torch.cuda.get_device_capability(0)
    if cc >= (12, 0):
        w_fp8 = (torch.randn((128, 256), device=device) * 0.5).to(torch.float8_e4m3fn).cpu()
        w_sc = torch.full((4, 8), 127, dtype=torch.uint8)
        lin_w = prepare_mxfp8_linear_weight(w_fp8, w_sc, device=device)
        x_lin = torch.randn((8, 256), dtype=torch.bfloat16, device=device) * 0.2
        y_lin = mxfp8_linear(x_lin, lin_w)
        y_ref = x_lin.float() @ w_fp8.to(device).float().T
        assert (y_lin.float() - y_ref).abs().mean() / y_ref.abs().mean() < 0.08

        w13 = torch.randint(0, 256, (16, 2 * 288, 2560), dtype=torch.uint8, device=device)
        s13 = torch.full((16, 2 * 288, 160), 125, dtype=torch.uint8, device=device)
        w2 = torch.randint(0, 256, (16, 5120, 144), dtype=torch.uint8, device=device)
        s2 = torch.full((16, 5120, 9), 125, dtype=torch.uint8, device=device)
        moe_w = prepare_b12x_mxfp4_moe_weights(
            w13, s13, w2, s2, num_experts=16, hidden_size=5120, inter_per_rank=288, top_k=6
        )
        from evokernels.sm120.b12x_w4a8_compact import (
            AdaptiveW4A8MaterializedPhase2Kernel,
            install_b12x_w4a8_compact_kernels,
        )
        from evokernels.sm120.dsv41_native_ops import stable_mm
        import b12x.moe._shared.kernels.w4a8_phase2 as phase2_mod

        assert install_b12x_w4a8_compact_kernels() is True
        assert phase2_mod.W4A8MaterializedPhase2Kernel is AdaptiveW4A8MaterializedPhase2Kernel
        k_p2 = AdaptiveW4A8MaterializedPhase2Kernel(
            source_tile_m=1,
            deterministic_output=True,
            direct_routes=True,
            n64_repacked=True,
            n64_tail=True,
            stages=2,
        )
        assert k_p2.stages == 2 and k_p2.shared_bytes == 18432

        # Batch-invariance check for `stable_mm`: row 0 must match bit-for-bit across M=1 and M=8.
        x_mm = torch.randn((8, 5120), dtype=torch.bfloat16, device=device)
        w_mm = torch.randn((384, 5120), dtype=torch.bfloat16, device=device)
        out_m1 = torch.empty((1, 384), dtype=torch.bfloat16, device=device)
        out_m8 = torch.empty((8, 384), dtype=torch.bfloat16, device=device)
        stable_mm(x_mm[:1], w_mm, out_m1, 16)
        stable_mm(x_mm, w_mm, out_m8, 16)
        assert torch.equal(out_m1[0].view(torch.uint16), out_m8[0].view(torch.uint16))

        moe_exec = B12xMxfp4MoeExecutor(
            moe_w, max_tokens=32, warmup_token_counts=(1, 4, 8, 32), device=device
        )
        xm = torch.randn((8, 5120), dtype=torch.bfloat16, device=device) * 0.2
        ti = torch.randint(0, 16, (8, 6), dtype=torch.int32, device=device)
        tw = torch.full((8, 6), 1.5 / 6, dtype=torch.float32, device=device)
        mo = torch.empty_like(xm)
        moe_exec.run(xm, moe_w, tw, ti, mo)
        assert torch.isfinite(mo).all() and mo.abs().sum().item() > 0.0
        mo_single = torch.empty((1, 5120), dtype=torch.bfloat16, device=device)
        moe_exec.run(xm[:1], moe_w, tw[:1], ti[:1], mo_single)
        assert torch.equal(mo_single[0].view(torch.uint16), mo[0].view(torch.uint16))

        # 10. Node-Scoped EP `ep_remap_topk_sm120` Triton kernel single-owner & replica-split check
        from xengine_worker.ep_placement import (
            build_ep_dispatch_lut,
            compute_node_scoped_ep_plan,
            remap_dispatch_slots_zero_migration,
        )

        ep_plan = compute_node_scoped_ep_plan(num_experts=16, gpus_per_node=4, extra_slots_per_gpu=1)
        ep_remap = remap_dispatch_slots_zero_migration(
            ep_plan, participating_nodes=1, active_extra_replicas=1
        )
        ep_lut = build_ep_dispatch_lut(ep_remap, num_experts=16, max_replicas_cap=2)
        rc_g = torch.tensor(ep_lut.replica_counts, dtype=torch.int32, device=device)
        or_g = torch.tensor(ep_lut.owner_ranks, dtype=torch.int32, device=device)
        ls_g = torch.tensor(ep_lut.local_slots, dtype=torch.int32, device=device)
        out_id_buf = torch.empty_like(ti)
        out_wt_buf = torch.empty_like(tw)
        owned_count = torch.zeros_like(ti)
        wt_sum = torch.zeros_like(tw)
        for r_sim in range(4):
            loc_i, loc_w = ep_remap_topk_sm120(
                ti, tw, rc_g, or_g, ls_g, local_rank=r_sim, out_ids=out_id_buf, out_weights=out_wt_buf
            )
            owned_count += (loc_i >= 0).to(torch.int32)
            wt_sum += loc_w
        assert (owned_count == 1).all(), "Every (row, k) must be owned by exactly one EP rank"
        assert (wt_sum - tw).abs().max().item() < 1e-6


def test_mapped_expert_storage_survives_graph_replay() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.shm_allreduce import get_host_mapped_allreduce_extension

    mapped = get_host_mapped_allreduce_extension().mapped_expert_view
    with pytest.raises(RuntimeError, match="pinned CPU"):
        mapped(torch.zeros(32, dtype=torch.uint8))
    ref = torch.arange(256, dtype=torch.uint8)
    pinned = ref.pin_memory()
    view = mapped(pinned).view(16, 16)
    assert view.is_cuda
    dst = torch.empty_like(view)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.bitwise_xor(view, 1, out=dst)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            torch.bitwise_xor(view, 1, out=dst)
    stream.synchronize()
    pinned.fill_(42)
    del pinned
    graph.replay()
    assert torch.equal(dst.cpu(), torch.full((16, 16), 43, dtype=torch.uint8))


def test_mapped_input_embedding_gather_replay() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.shm_allreduce import map_host_embedding

    with pytest.raises(ValueError, match="matrix"):
        map_host_embedding(torch.zeros(3))
    cpu = torch.randn(5120, 129).t()
    ref = cpu.to(device="cuda", dtype=torch.bfloat16).contiguous()
    view = map_host_embedding(cpu)
    del cpu
    assert view.shape == ref.shape and view.dtype == ref.dtype and view.is_cuda
    tokens = torch.tensor([128, 0, 17, 17], device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.nn.functional.embedding(tokens, view)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = torch.nn.functional.embedding(tokens, view)
    torch.cuda.current_stream().wait_stream(stream)
    for step in range(4):
        graph.replay()
        assert torch.equal(result, torch.nn.functional.embedding(tokens, ref))
        tokens.add_(step + 1).remainder_(129)


def test_prefill_compressor_ring_matches_scalar_reference() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.dsv41_native_ops import update_prefill_compressor_ring

    for pos in (0, 1, 14, 15, 126, 127, 128, 8191):
        for width in (1, 2, 3, 15, 16, 17, 31, 128, 2048):
            begin = 3
            end = begin + width
            state = torch.randn(4, 8, 2, 32)
            gate = torch.randn(end, 64)
            slots = torch.full((end,), 2, dtype=torch.int64)
            positions = torch.arange(end) + pos - begin
            rings = (positions // 2) & 7
            valid = positions % 7 != 0
            kv, score = torch.randn(end, 32), torch.randn(end, 32)
            actual, k, s = state.cuda(), kv.cuda(), score.cuda()
            update_prefill_compressor_ring(
                actual, gate.cuda(), slots.cuda(), rings.cuda(), valid.cuda(), k, s, begin, end, pos,
            )
            kv[begin] = state[2, rings[begin], 0]
            score[begin] = state[2, rings[begin], 1]
            for row in range(max(begin, end - 16), end):
                if valid[row] and positions[row] % 2 == 0:
                    state[2, rings[row]] = gate[row].view(2, 32)
            assert torch.equal(state[1:], actual[1:].cpu())
            assert torch.equal(kv, k.cpu())
            assert torch.equal(score, s.cpu())


def test_prefill_compressor_ring_gpu_kernel_matches_reference_and_graphs() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.dsv41_native_ops import (
        update_prefill_compressor_ring,
        update_prefill_compressor_ring_gpu_sm120,
    )

    device = torch.device("cuda", 0)
    torch.manual_seed(123)
    head_dim = 64
    max_seqs = 8
    bucket_rows = 64

    # Pack 4 sequences with varied odd/even starts and lengths + trailing padded rows
    seq_specs = [(1, 0, 1), (2, 1, 1), (3, 15, 19), (4, 126, 25)]
    qsl_list = [0]
    pos_list: list[int] = []
    slot_list: list[int] = []
    valid_list: list[bool] = []
    for slot_id, start_pos, length in seq_specs:
        qsl_list.append(qsl_list[-1] + length)
        for off in range(length):
            p = start_pos + off
            pos_list.append(p)
            slot_list.append(slot_id)
            valid_list.append((p % 7) != 0)
    total_rows = qsl_list[-1]
    while len(qsl_list) < max_seqs + 1:
        qsl_list.append(total_rows)
    while len(pos_list) < bucket_rows:
        pos_list.append(0)
        slot_list.append(0)
        valid_list.append(False)

    state_init = torch.randn(max_seqs + 1, 8, 2, head_dim, device=device)
    state_init[0].zero_()
    gate = torch.randn(bucket_rows, 2 * head_dim, device=device)
    slots = torch.tensor(slot_list, dtype=torch.int64, device=device)
    positions = torch.tensor(pos_list, dtype=torch.int32, device=device)
    rings = ((positions // 2) & 7).to(torch.int64)
    valid = torch.tensor(valid_list, dtype=torch.bool, device=device)
    qsl = torch.tensor(qsl_list, dtype=torch.int32, device=device)
    prev_rows = (torch.arange(bucket_rows, dtype=torch.int64, device=device) - 1).clamp(min=0)
    base_kv = gate[:, :head_dim].index_select(0, prev_rows).contiguous()
    base_sc = gate[:, head_dim:].index_select(0, prev_rows).contiguous()

    ref_state = state_init.clone()
    ref_kv = base_kv.clone()
    ref_sc = base_sc.clone()
    for s_i in range(len(seq_specs)):
        s_beg, s_end = qsl_list[s_i], qsl_list[s_i + 1]
        update_prefill_compressor_ring(
            ref_state, gate, slots, rings, valid, ref_kv, ref_sc, s_beg, s_end, pos_list[s_beg],
        )

    # Eager GPU kernel parity
    gpu_state = state_init.clone()
    gpu_kv = base_kv.clone()
    gpu_sc = base_sc.clone()
    update_prefill_compressor_ring_gpu_sm120(
        gpu_state, gate, slots, positions, rings, valid, qsl, gpu_kv, gpu_sc, max_seqs,
    )
    assert torch.equal(ref_state[1:], gpu_state[1:])
    assert torch.equal(gpu_state[0], torch.zeros_like(gpu_state[0]))
    assert torch.equal(ref_kv[:total_rows], gpu_kv[:total_rows])
    assert torch.equal(ref_sc[:total_rows], gpu_sc[:total_rows])

    # CUDA Graph capture + replay parity
    g_state = state_init.clone()
    g_kv = base_kv.clone()
    g_sc = base_sc.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            update_prefill_compressor_ring_gpu_sm120(
                g_state, gate, slots, positions, rings, valid, qsl, g_kv, g_sc, max_seqs,
            )
    torch.cuda.current_stream().wait_stream(stream)
    g_state.copy_(state_init)
    g_kv.copy_(base_kv)
    g_sc.copy_(base_sc)
    graph.replay()
    assert torch.equal(ref_state[1:], g_state[1:])
    assert torch.equal(g_state[0], torch.zeros_like(g_state[0]))
    assert torch.equal(ref_kv[:total_rows], g_kv[:total_rows])
    assert torch.equal(ref_sc[:total_rows], g_sc[:total_rows])


def test_shared_expert_down_projection_uses_one_padded_loader() -> None:
    models_dir = next(p for p in _ZERO_VLLM_FILES if p.name == "deepseek_v41_sm120.py").parent
    loaders: list[ast.expr] = []
    for fname in ("deepseek_v41_sm120.py", "_deepseek_v41_sm120_weights.py"):
        tree = ast.parse((models_dir / fname).read_text(encoding="utf-8"))
        loaders.extend(
            n.value for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "shared_w2"
        )
    assert len(loaders) >= 2 and all(
        isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        and call.func.id == "load_shared_w2" for call in loaders
    ), (
        "[SM120-SHARED-W2] Main and DSpark must share the W2 loader | "
        "why: an unpadded W2 cannot consume the padded SwiGLU buffer | "
        "Fix: pass the layer prefix to load_shared_w2 for both paths"
    )


def test_stage_mapped_experts_reuses_only_selected_slots() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from xengine_worker.kernels_sm120.dsv41_native_ops import stage_local_experts
    from xengine_worker.kernels_sm120.shm_allreduce import get_host_mapped_allreduce_extension

    mapped = get_host_mapped_allreduce_extension().mapped_expert_view
    active = torch.empty(4, device="cuda", dtype=torch.int32)
    targets = tuple(torch.full((4, n), 255, device="cuda", dtype=torch.uint8) for n in (8208, 4104))
    expected = [t.cpu() for t in targets]
    for slots in ([0, -1, 3, 0], [-1] * 4, [1, 2, 1, -1], [3, 2, 1, 0]):
        cpu = tuple(torch.randint(0, 255, t.shape, dtype=torch.uint8, pin_memory=True) for t in targets)
        ids = torch.tensor([slots] * 137, dtype=torch.int32, device="cuda")
        stage_local_experts(ids, active, tuple(mapped(t) for t in cpu), targets)
        assert active.tolist() == [int(i in slots) for i in range(4)]
        for src, dst, ref in zip(cpu, targets, expected, strict=True):
            for i in set(slots) - {-1}:
                ref[i].copy_(src[i])
            assert torch.equal(dst.cpu(), ref)


def test_tail_graph_replay_masks_extra_columns_and_refreshes_page_table() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.dsv41_native_ops import indexer_paged_score_sm120

    device = torch.device("cuda")
    q = torch.ones((4, 4, 128), dtype=torch.bfloat16, device=device)
    w = torch.ones((4, 4), dtype=torch.bfloat16, device=device)
    keys = torch.arange(1, 130, device=device).to(torch.bfloat16)[:, None, None].expand(-1, 64, 128).contiguous()
    pages = torch.arange(1, 129, dtype=torch.int32, device=device)[None, :]
    seq = torch.zeros(4, dtype=torch.int32, device=device)
    positions = torch.arange(4, dtype=torch.int32, device=device) + 11904
    scores = torch.empty((4, 8192), device=device)

    def score(out):
        indexer_paged_score_sm120(
            q, w, keys, pages, seq, positions, scores_out=out, weight_scale=1.0,
            compress_ratio=2, lat_pp=64, bt_width=128, eff_max_c=out.shape[1],
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        score(scores)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            score(scores)
    torch.cuda.current_stream().wait_stream(stream)
    for start in (11904, 12416, 8192):
        positions.copy_(torch.arange(4, device=device, dtype=torch.int32) + start)
        pages.copy_(pages.flip(1))
        exact = torch.empty((4, (start + 4) // 2), device=device)
        score(exact)
        scores.fill_(float("nan"))
        graph.replay()
        assert torch.equal(scores[:, :exact.shape[1]], exact)
        for row in range(4):
            assert (scores[row, (start + row + 1) // 2:] < -1.0e20).all()


def test_sparse_attn_splitk_parity_and_batch_invariance() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.dsv41_native_ops import sparse_attn_sm120_forward

    device = torch.device("cuda", 0)
    torch.manual_seed(4104)
    kv_arena = torch.randn((2048, 512), dtype=torch.bfloat16, device=device) * 0.15
    attn_sink = torch.randn((8,), dtype=torch.float32, device=device) * 0.5
    p_acc = torch.empty((64 * 8, 8, 512), dtype=torch.float32, device=device)
    p_m = torch.empty((64 * 8, 8), dtype=torch.float32, device=device)
    p_l = torch.empty((64 * 8, 8), dtype=torch.float32, device=device)
    sm_scale = 512.0**-0.5

    for max_topk, valid_cnt in ((128, 45), (136, 133), (640, 210), (640, 640)):
        q_full = torch.randn((64, 8, 512), dtype=torch.bfloat16, device=device) * 0.15
        idxs_full = torch.randint(0, 2048, (64, max_topk), dtype=torch.int32, device=device)
        if valid_cnt < max_topk:
            idxs_full[:, valid_cnt:] = -1

        out_single = torch.empty_like(q_full[:1])
        sparse_attn_sm120_forward(
            q_full[:1],
            kv_arena,
            attn_sink,
            idxs_full[:1],
            out=out_single,
            partial_acc=p_acc,
            partial_m=p_m,
            partial_l=p_l,
            sm_scale=sm_scale,
            use_splitk=False,
        )

        # Bit-for-bit batch invariance of row 0 across M in {1, 8, 64} with Split-K enabled.
        outs: list[torch.Tensor] = []
        for rows in (1, 8, 64):
            out_k = torch.empty_like(q_full[:rows])
            sparse_attn_sm120_forward(
                q_full[:rows],
                kv_arena,
                attn_sink,
                idxs_full[:rows],
                out=out_k,
                partial_acc=p_acc,
                partial_m=p_m,
                partial_l=p_l,
                sm_scale=sm_scale,
                use_splitk=True,
            )
            outs.append(out_k)
        assert torch.equal(outs[0][0].view(torch.uint16), outs[1][0].view(torch.uint16))
        assert torch.equal(outs[0][0].view(torch.uint16), outs[2][0].view(torch.uint16))
        assert (outs[0][0].float() - out_single[0].float()).abs().max().item() < 5e-3

        # Exact FP32 reference check for row 0.
        valid = idxs_full[0] >= 0
        k0 = kv_arena[idxs_full[0, valid]].float()
        s0 = (q_full[0].float() @ k0.T) * sm_scale
        p0 = torch.softmax(torch.cat([s0, attn_sink.unsqueeze(1)], dim=1), dim=-1)[:, :-1]
        ref0 = (p0 @ k0).to(torch.bfloat16)
        assert (outs[0][0].float() - ref0.float()).abs().max().item() < 2e-2

    # Verify CUDA Graph capture + replay safety with Split-K enabled.
    q_g = torch.randn((8, 8, 512), dtype=torch.bfloat16, device=device) * 0.15
    idxs_g = torch.randint(0, 2048, (8, 640), dtype=torch.int32, device=device)
    idxs_g[:, 192:] = -1
    out_eager = torch.empty_like(q_g)
    out_graph = torch.empty_like(q_g)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sparse_attn_sm120_forward(
            q_g, kv_arena, attn_sink, idxs_g,
            out=out_eager, partial_acc=p_acc, partial_m=p_m, partial_l=p_l,
            sm_scale=sm_scale, use_splitk=True,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            sparse_attn_sm120_forward(
                q_g, kv_arena, attn_sink, idxs_g,
                out=out_graph, partial_acc=p_acc, partial_m=p_m, partial_l=p_l,
                sm_scale=sm_scale, use_splitk=True,
            )
    torch.cuda.current_stream().wait_stream(stream)
    out_graph.zero_()
    graph.replay()
    assert torch.equal(out_graph.view(torch.uint16), out_eager.view(torch.uint16))


def test_fused_mhc_and_tc_stable_mm_batch_invariance() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.dsv41_native_ops import (
        dsv41_router_topk_sm120,
        mhc_mixes_sinkhorn_sm120,
        mhc_post_collapse_rmsnorm_sm120,
        mhc_post_sm120,
        mhc_pre_rmsnorm_sm120,
        stable_mm,
    )

    device = torch.device("cuda", 0)
    torch.manual_seed(4105)
    max_m, hidden = 2048, 5120
    h_full = torch.randn((max_m, 4, hidden), dtype=torch.bfloat16, device=device) * 0.15
    sub_full = torch.randn((max_m, hidden), dtype=torch.bfloat16, device=device) * 0.15
    hc_fn = torch.randn((24, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.02
    hc_sc = torch.tensor([0.1, 0.15, 0.12], dtype=torch.float32, device=device)
    hc_bs = torch.randn((24,), dtype=torch.float32, device=device) * 0.1
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    gate_w = torch.randn((384, hidden), dtype=torch.bfloat16, device=device) * 0.03
    gate_b = torch.randn((384,), dtype=torch.float32, device=device) * 0.05

    mul_buf = torch.empty((32 * max_m * 24,), dtype=torch.float32, device=device)
    sqr_buf = torch.empty((32 * max_m,), dtype=torch.float32, device=device)
    raw_buf = torch.empty((max_m, 24), dtype=torch.bfloat16, device=device)
    inv_buf = torch.empty((max_m,), dtype=torch.float32, device=device)
    rlog_buf = torch.empty((max_m, 384), dtype=torch.bfloat16, device=device)

    ref_pre = ref_post = ref_comb = ref_h = ref_xn = ref_mm = ref_ri = ref_rw = None
    for rows in (1, 8, 64, 512, 2048):
        pre = torch.empty((rows, 4), dtype=torch.float32, device=device)
        post = torch.empty((rows, 4), dtype=torch.float32, device=device)
        comb = torch.empty((rows, 16), dtype=torch.float32, device=device)
        mhc_mixes_sinkhorn_sm120(
            h_full[:rows],
            hc_fn,
            hc_sc,
            hc_bs,
            pre_out=pre,
            post_out=post,
            comb_out=comb,
            raw_proj_buf=raw_buf[:rows],
            inv_rms_buf=inv_buf[:rows],
            mul_buf=mul_buf,
            sqr_buf=sqr_buf,
        )
        h_in = h_full[:rows].clone()
        xn = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        mhc_post_collapse_rmsnorm_sm120(
            sub_full[:rows], h_in, post, comb, pre, norm_w, out=xn, norm_eps=1.0e-20
        )
        mm_out = torch.empty((rows, 384), dtype=torch.bfloat16, device=device)
        stable_mm(xn, gate_w, mm_out, 8)
        tw = torch.empty((rows, 6), dtype=torch.float32, device=device)
        ti = torch.empty((rows, 6), dtype=torch.int32, device=device)
        dsv41_router_topk_sm120(
            xn, gate_w, gate_b, top_k=6, route_scale=1.5, out_weights=tw, out_indices=ti, logits_buf=rlog_buf
        )

        if ref_pre is None:
            ref_pre, ref_post, ref_comb = pre[0].clone(), post[0].clone(), comb[0].clone()
            ref_h, ref_xn, ref_mm = h_in[0].clone(), xn[0].clone(), mm_out[0].clone()
            ref_ri, ref_rw = ti[0].clone(), tw[0].clone()
            # Parity check against separate Triton mhc_post + mhc_pre_rmsnorm.
            h_sep = torch.empty_like(h_in)
            xn_sep = torch.empty_like(xn)
            mhc_post_sm120(sub_full[:1], h_full[:1], post, comb, out=h_sep)
            mhc_pre_rmsnorm_sm120(h_sep, pre, norm_w, out=xn_sep, norm_eps=1.0e-20)
            assert torch.equal(h_in[0].view(torch.uint16), h_sep[0].view(torch.uint16))
            assert (xn[0].float() - xn_sep[0].float()).abs().max().item() < 2e-2
        else:
            assert torch.equal(pre[0], ref_pre)
            assert torch.equal(post[0], ref_post)
            assert torch.equal(comb[0], ref_comb)
            assert torch.equal(h_in[0].view(torch.uint16), ref_h.view(torch.uint16))
            assert torch.equal(xn[0].view(torch.uint16), ref_xn.view(torch.uint16))
            assert torch.equal(mm_out[0].view(torch.uint16), ref_mm.view(torch.uint16))
            assert torch.equal(ti[0], ref_ri)
            assert torch.equal(tw[0], ref_rw)

    # Verify post_only=True path matches mhc_post_sm120 bit-for-bit.
    h_po = h_full[:8].clone()
    h_ref_po = torch.empty_like(h_po)
    post8 = torch.full((8, 4), 1.25, dtype=torch.float32, device=device)
    comb8 = torch.full((8, 16), 0.25, dtype=torch.float32, device=device)
    mhc_post_collapse_rmsnorm_sm120(sub_full[:8], h_po, post8, comb8, post_only=True)
    mhc_post_sm120(sub_full[:8], h_full[:8], post8, comb8, out=h_ref_po)
    assert torch.equal(h_po.view(torch.uint16), h_ref_po.view(torch.uint16))


def test_fp8_candidate_indexed_lightning_indexer_parity_and_invariance() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires SM120 GPU")
    from evokernels.sm120.dsv41_native_ops import (
        apply_rope_inplace_sm120,
        fused_indexer_k_norm_rope_fp8_store_sm120,
        fused_indexer_q_rope_fp8_scale_sm120,
        indexer_paged_score_fp8_sm120,
        indexer_paged_score_sm120,
        indexer_select_topk_and_candidates_sm120,
        rmsnorm_bf16_sm120,
    )

    device = torch.device("cuda", 0)
    torch.manual_seed(4107)

    # 1. Fused K norm + RoPE-64 + FP8 store vs separate BF16 ops + quant.
    num_pages, lat_pp, head_dim = 260, 128, 128
    eff_c = 32768
    k_lat = torch.randn((eff_c, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    k_nw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    angles = torch.randn((eff_c + 64, 32), dtype=torch.float32, device=device)
    cs = torch.empty((eff_c + 64, 64), dtype=torch.float32, device=device)
    cs[:, 0::2] = torch.cos(angles)
    cs[:, 1::2] = torch.sin(angles)
    k_pos = torch.arange(eff_c, dtype=torch.int32, device=device)
    dst_slots = torch.arange(lat_pp, lat_pp + eff_c, dtype=torch.int64, device=device)

    k_fp8 = torch.zeros((num_pages, lat_pp, head_dim), dtype=torch.float8_e4m3fn, device=device)
    k_sc = torch.zeros((num_pages, lat_pp), dtype=torch.float32, device=device)
    fused_indexer_k_norm_rope_fp8_store_sm120(
        k_lat, k_nw, cs, k_pos, dst_slots, k_cache_fp8=k_fp8, k_cache_scale=k_sc, rope_dim=64
    )

    k_ref_bf16 = rmsnorm_bf16_sm120(k_lat, k_nw, eps=1.0e-20, out=torch.empty_like(k_lat))
    apply_rope_inplace_sm120(k_ref_bf16.unsqueeze(1), cs, k_pos, rope_dim=64, inverse=False)
    k_cache_bf16 = torch.zeros((num_pages, lat_pp, head_dim), dtype=torch.bfloat16, device=device)
    k_cache_bf16.view(-1, head_dim).index_copy_(0, dst_slots, k_ref_bf16)

    k_deq = k_fp8.view(-1, head_dim)[dst_slots[:256]].float() * k_sc.view(-1)[dst_slots[:256], None]
    assert (k_deq - k_ref_bf16[:256].float()).abs().mean() / k_ref_bf16[:256].float().abs().mean() < 0.04

    # 2. Fused Q RoPE + FP8 quant + scale folding + full score + fused blk_max + 2-stage topk.
    rows, n_heads = 128, 32
    q_bf16 = torch.randn((rows, n_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    w_bf16 = torch.randn((rows, n_heads), dtype=torch.bfloat16, device=device).abs() * 0.2
    q_pos = torch.arange(eff_c - rows, eff_c, dtype=torch.int32, device=device)
    rseq = torch.zeros((rows,), dtype=torch.int32, device=device)
    mla_bt = torch.arange(1, 257, dtype=torch.int32, device=device).unsqueeze(0)
    ws = float((head_dim**-0.5) * (n_heads**-0.5))

    q_fp8 = torch.empty((rows, n_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    w_scaled = torch.empty((rows, n_heads), dtype=torch.float32, device=device)
    fused_indexer_q_rope_fp8_scale_sm120(
        q_bf16, w_bf16, cs, q_pos, q_fp8_out=q_fp8, w_scaled_out=w_scaled, weight_scale=ws
    )

    q_ref = q_bf16.clone()
    apply_rope_inplace_sm120(q_ref, cs, q_pos, rope_dim=64, inverse=False)
    sc_bf16 = torch.empty((rows, eff_c), dtype=torch.float32, device=device)
    indexer_paged_score_sm120(
        q_ref, w_bf16, k_cache_bf16, mla_bt, rseq, q_pos,
        scores_out=sc_bf16, weight_scale=ws, compress_ratio=1,
        lat_pp=lat_pp, bt_width=256, eff_max_c=eff_c,
    )

    sc_fp8 = torch.empty((rows, eff_c), dtype=torch.float32, device=device)
    bm_fp8 = torch.empty((rows, eff_c // 8), dtype=torch.float32, device=device)
    indexer_paged_score_fp8_sm120(
        q_fp8, w_scaled, k_fp8, k_sc, mla_bt, rseq, q_pos,
        scores_out=sc_fp8, compress_ratio=1, lat_pp=lat_pp, bt_width=256,
        eff_max_c=eff_c, blk_max_out=bm_fp8, candidate_block_size=8,
    )
    valid = sc_bf16 > -1.0e20
    assert (sc_fp8[valid] - sc_bf16[valid]).abs().mean() / sc_bf16[valid].abs().mean() < 0.03
    assert torch.equal(bm_fp8, sc_fp8.view(rows, eff_c // 8, 8).amax(dim=-1))

    # Exact batch-invariance between rows=1 (C_ITERS=1) and rows=128 (C_ITERS=8).
    sc_fp8_r1 = torch.empty((1, eff_c), dtype=torch.float32, device=device)
    bm_fp8_r1 = torch.empty((1, eff_c // 8), dtype=torch.float32, device=device)
    indexer_paged_score_fp8_sm120(
        q_fp8[:1], w_scaled[:1], k_fp8, k_sc, mla_bt, rseq[:1], q_pos[:1],
        scores_out=sc_fp8_r1, compress_ratio=1, lat_pp=lat_pp, bt_width=256,
        eff_max_c=eff_c, blk_max_out=bm_fp8_r1, candidate_block_size=8,
    )
    assert torch.equal(sc_fp8_r1[0], sc_fp8[0])
    assert torch.equal(bm_fp8_r1[0], bm_fp8[0])

    # 3. Candidate-block-indexed scoring matches dense boolean mask + full score bit-for-bit.
    topk_l20 = torch.full((rows, 640), -1, dtype=torch.int32, device=device)
    cand_out = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    cand_blks = indexer_select_topk_and_candidates_sm120(
        sc_fp8, mla_bt, rseq, q_pos,
        shared_full_topk_buf=topk_l20, compress_ratio=1, lat_pp=lat_pp,
        mla_arena_base=1000, index_topk=512, is_candidate_source=True,
        candidate_block_size=8, candidate_topk_blocks=2048,
        scores_already_masked=True, blk_max=bm_fp8,
        return_cand_blk_ids=True, cand_blk_ids_out=cand_out,
    )
    assert cand_blks is not None and cand_blks.shape == (rows, 2048)

    # Check exact Top-512 equivalence between 2-stage blk_max and direct topk on layer 20.
    topk_direct = torch.full((rows, 640), -1, dtype=torch.int32, device=device)
    indexer_select_topk_and_candidates_sm120(
        sc_fp8, mla_bt, rseq, q_pos,
        shared_full_topk_buf=topk_direct, compress_ratio=1, lat_pp=lat_pp,
        mla_arena_base=1000, index_topk=512, is_candidate_source=False,
        scores_already_masked=True, blk_max=None,
    )
    assert torch.equal(topk_l20[:, 128:].sort(dim=-1).values, topk_direct[:, 128:].sort(dim=-1).values)

    # Score using compact candidate block IDs and compare exact Top-512 slots vs dense masked score.
    sc_cand = torch.empty((rows, 2048 * 8), dtype=torch.float32, device=device)
    bm_cand = torch.empty((rows, 2048), dtype=torch.float32, device=device)
    indexer_paged_score_fp8_sm120(
        q_fp8, w_scaled, k_fp8, k_sc, mla_bt, rseq, q_pos,
        scores_out=sc_cand, compress_ratio=1, lat_pp=lat_pp, bt_width=256,
        eff_max_c=eff_c, blk_max_out=bm_cand, cand_blk_ids=cand_blks, candidate_block_size=8,
    )
    # Batch-invariance check for candidate-indexed kernel across rows=1 (CB=8,CI=1) vs rows=128 (CB=16,CI=4).
    sc_cand_r1 = torch.empty((1, 2048 * 8), dtype=torch.float32, device=device)
    indexer_paged_score_fp8_sm120(
        q_fp8[:1], w_scaled[:1], k_fp8, k_sc, mla_bt, rseq[:1], q_pos[:1],
        scores_out=sc_cand_r1, compress_ratio=1, lat_pp=lat_pp, bt_width=256,
        eff_max_c=eff_c, cand_blk_ids=cand_blks[:1], candidate_block_size=8,
    )
    assert torch.equal(sc_cand_r1[0], sc_cand[0])

    topk_cand = torch.full((rows, 640), -1, dtype=torch.int32, device=device)
    indexer_select_topk_and_candidates_sm120(
        sc_cand, mla_bt, rseq, q_pos,
        shared_full_topk_buf=topk_cand, compress_ratio=1, lat_pp=lat_pp,
        mla_arena_base=1000, index_topk=512, scores_already_masked=True,
        blk_max=bm_cand, cand_blk_ids=cand_blks, candidate_block_size=8,
    )
    dense_mask = torch.zeros((rows, eff_c // 8), dtype=torch.bool, device=device)
    dense_mask.scatter_(1, cand_blks.to(torch.int64), True)
    topk_dense = torch.full((rows, 640), -1, dtype=torch.int32, device=device)
    indexer_select_topk_and_candidates_sm120(
        sc_fp8, mla_bt, rseq, q_pos,
        shared_full_topk_buf=topk_dense, compress_ratio=1, lat_pp=lat_pp,
        mla_arena_base=1000, index_topk=512, candidates_mask=dense_mask,
        candidate_block_size=8, scores_already_masked=True,
    )
    assert torch.equal(topk_cand[:, 128:].sort(dim=-1).values, topk_dense[:, 128:].sort(dim=-1).values)
