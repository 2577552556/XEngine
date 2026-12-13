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
    / "dsv41_native_ops.py",
    Path(__file__).resolve().parents[1]
    / "xengine_worker"
    / "models"
    / "deepseek_v41_sm120.py",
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


def test_mxfp4_effective_intermediate_padding() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from xengine_worker.kernels_sm120.dsv41_native_ops import mxfp4_effective_intermediate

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

    from xengine_worker.kernels_sm120.dsv41_native_ops import (
        B12xMxfp4MoeExecutor,
        Sm120WorkspaceArena,
        apply_rope_inplace_sm120,
        dsv41_router_topk_sm120,
        engram_gated_residual_sm120,
        engram_lookup_dequant_sm120,
        ep_remap_topk_sm120,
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
    h_next_ref = torch.einsum("bij,bjd->bid", comb, h.float()) + post.unsqueeze(-1) * sub.float().unsqueeze(1)
    assert (h_next.float() - h_next_ref).abs().max().item() < 3e-2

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

    # 7. Indexer paged score + Top-K selection
    q_idx = torch.randn((4, 4, 128), dtype=torch.bfloat16, device=device) * 0.2
    w_idx = torch.randn((4, 4), dtype=torch.bfloat16, device=device) * 0.2
    k_cache = torch.randn((8, 64, 128), dtype=torch.bfloat16, device=device) * 0.2
    mla_bt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=device)
    pos_idx = torch.tensor([100, 150, 200, 250], dtype=torch.int32, device=device)
    scores = torch.empty((4, 160), dtype=torch.float32, device=device)
    indexer_paged_score_sm120(
        q_idx, w_idx, k_cache, mla_bt, rseq, pos_idx,
        scores_out=scores, weight_scale=1.0 / 64.0, compress_ratio=2,
        lat_pp=64, bt_width=4, eff_max_c=160,
    )
    topk_buf = torch.full((4, 640), -1, dtype=torch.int32, device=device)
    indexer_select_topk_and_candidates_sm120(
        scores, mla_bt, rseq, pos_idx,
        shared_full_topk_buf=topk_buf, compress_ratio=2, lat_pp=64, mla_arena_base=1000,
    )
    assert (topk_buf[3, 128 : 128 + 125] >= 1000).all()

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
        moe_exec = B12xMxfp4MoeExecutor(
            moe_w, max_tokens=32, warmup_token_counts=(8, 32), device=device
        )
        xm = torch.randn((8, 5120), dtype=torch.bfloat16, device=device) * 0.2
        ti = torch.randint(0, 16, (8, 6), dtype=torch.int32, device=device)
        tw = torch.full((8, 6), 1.5 / 6, dtype=torch.float32, device=device)
        mo = torch.empty_like(xm)
        moe_exec.run(xm, moe_w, tw, ti, mo)
        assert torch.isfinite(mo).all() and mo.abs().sum().item() > 0.0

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
