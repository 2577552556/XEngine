# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests and 910C NPU exact parity tests for Qwen4-35B-A3B Ascend ops."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from xengine_worker.models._qwen4_common import (
    DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
    compute_qwen4_active_pages,
    compute_qwen4_sample_capacity,
    is_qwen4_verify_graph_eligible,
    update_qwen4_mtp_bypass_state,
)


def _has_npu() -> bool:
    try:
        import torch
        import torch_npu

        return bool(torch.npu.is_available() and hasattr(torch_npu, "npu_gemma_rms_norm"))
    except Exception:
        return False


def test_qwen4_common_policy_helpers() -> None:
    assert compute_qwen4_sample_capacity(64, 4096, 3) == 256
    assert compute_qwen4_sample_capacity(16, 4096, 3) == 128
    assert compute_qwen4_sample_capacity(64, 100, 3) == 100
    assert compute_qwen4_active_pages(0, 1, 1024) == 2
    assert compute_qwen4_active_pages(1600, 4, 1024) == 102
    assert compute_qwen4_active_pages(50000, 4, 1024) == 1024
    import numpy as np

    assert is_qwen4_verify_graph_eligible([4, 3, 1, 4], 4) is True
    assert is_qwen4_verify_graph_eligible(np.array([4, 3, 1, 4], dtype=np.int32), 4) is True
    assert is_qwen4_verify_graph_eligible([4, 5], 4) is False
    assert is_qwen4_verify_graph_eligible([], 4) is False
    assert is_qwen4_verify_graph_eligible(np.array([], dtype=np.int32), 4) is False
    assert update_qwen4_mtp_bypass_state(DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE, False) is False
    assert update_qwen4_mtp_bypass_state(DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE + 1, False) is True
    assert update_qwen4_mtp_bypass_state(DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE, True) is True
    assert (
        update_qwen4_mtp_bypass_state((DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE * 3) // 4, True)
        is False
    )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_qwen4_hc_ops_parity() -> None:
    import torch
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.qwen4_ascend_ops import get_qwen4_ascend_ops

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    ops = get_qwen4_ascend_ops()
    torch.manual_seed(42)

    T = 7
    eps = 1e-6
    hyper = torch.randn(T, 4, 2048, dtype=torch.bfloat16, device=dev) * 0.5
    w_norm = torch.randn(8192, dtype=torch.bfloat16, device=dev) * 0.1
    out = torch.empty_like(hyper)
    ops.grouped_gemma_rmsnorm(hyper, w_norm, out, eps=eps)

    hf = hyper.float()
    wf = 1.0 + w_norm.view(4, 2048).float()
    ref_norm = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps) * wf).to(torch.bfloat16)
    torch.npu.synchronize()
    assert (out.float() - ref_norm.float()).abs().max().item() <= 1e-2

    # Ungrouped 8192 norm (MTP pre_fc_norm_hidden)
    u_in = hyper.view(T, 8192).contiguous()
    u_out = torch.empty_like(u_in)
    ops.ungrouped_gemma_rmsnorm(u_in, w_norm, u_out, eps=eps)
    uf = u_in.float()
    ref_u = (uf * torch.rsqrt(uf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w_norm.float())).to(
        torch.bfloat16
    )
    torch.npu.synchronize()
    assert (u_out.float() - ref_u.float()).abs().max().item() <= 1e-2

    # HC down_act (with 32-aligned padded stride 288!) + up_mix_mean + combine_and_rmsnorm
    down_inj = torch.randn(T, 288, dtype=torch.bfloat16, device=dev)
    low = torch.empty(T, 256, dtype=torch.bfloat16, device=dev)
    inj = torch.empty(T, 4, dtype=torch.bfloat16, device=dev)
    ops.hc_down_act(down_inj, low, inj)
    ref_low = F.silu((down_inj[:, :256].float() * 0.25).to(torch.bfloat16).float()).to(
        torch.bfloat16
    )
    ref_inj = (2.0 * torch.sigmoid(down_inj[:, 256:260].float() * 0.25)).to(torch.bfloat16)
    torch.npu.synchronize()
    assert (low.float() - ref_low.float()).abs().max().item() <= 1e-2
    assert (inj.float() - ref_inj.float()).abs().max().item() <= 1e-2

    up = torch.randn(T, 4, 2048, dtype=torch.bfloat16, device=dev)
    mixed = torch.empty(T, 2048, dtype=torch.bfloat16, device=dev)
    ops.hc_up_mix_mean(up, out, mixed)
    sig_b = torch.sigmoid(up.float()).to(torch.bfloat16)
    prod_b = (sig_b.float() * out.float()).to(torch.bfloat16)
    ref_mixed = (0.25 * prod_b.float().sum(dim=1)).to(torch.bfloat16)
    torch.npu.synchronize()
    assert (mixed.float() - ref_mixed.float()).abs().max().item() <= 1.5e-2

    sub_out = torch.randn(T, 2048, dtype=torch.bfloat16, device=dev) * 0.3
    w_next = torch.randn(8192, dtype=torch.bfloat16, device=dev) * 0.1
    hyper_c = hyper.clone()
    next_hn = torch.empty_like(hyper)
    ops.hc_combine_and_rmsnorm(hyper_c, sub_out, inj, next_w=w_next, next_h_norm=next_hn, eps=eps)
    ref_h = (hyper.float() + sub_out.float().unsqueeze(1) * inj.float().unsqueeze(-1)).to(
        torch.bfloat16
    )
    rhf = ref_h.float()
    ref_nhn = (
        rhf * torch.rsqrt(rhf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w_next.view(4, 2048).float())
    ).to(torch.bfloat16)
    torch.npu.synchronize()
    assert (hyper_c.float() - ref_h.float()).abs().max().item() <= 1e-2
    assert (next_hn.float() - ref_nhn.float()).abs().max().item() <= 1e-2


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_qwen4_ple_ops_parity() -> None:
    import torch
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.qwen4_ascend_ops import get_qwen4_ascend_ops

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    ops = get_qwen4_ascend_ops()
    torch.manual_seed(123)

    eos_id = 248044
    # Two sequences: seq0 len=4 starting at pos=0 (with eos at idx 1 to test EOS clamp!), seq1 len=2 starting at pos=5
    tokens = torch.tensor([10, eos_id, 30, 40, 50, 60], dtype=torch.int64, device=dev)
    positions = torch.tensor([0, 1, 2, 3, 5, 6], dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, 4, 6], dtype=torch.int32, device=dev)
    req_slots = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    tok_hist = torch.full((4, 2), eos_id, dtype=torch.int64, device=dev)
    tok_hist[2, 0] = 77
    tok_hist[2, 1] = 88
    save_hist = torch.zeros((4 * 8, 2), dtype=torch.int64, device=dev)
    tok_triples = torch.empty((6, 3), dtype=torch.int64, device=dev)

    layer_mult = torch.tensor([1315423911, 2654435761, 2246822519], dtype=torch.int64, device=dev)
    vocab_sizes = torch.full((16,), 64, dtype=torch.int64, device=dev)
    offsets = torch.arange(16, dtype=torch.int64, device=dev) * 64
    shard = torch.randn(512, 128, dtype=torch.bfloat16, device=dev)
    out_emb = torch.empty((6, 2048), dtype=torch.bfloat16, device=dev)

    ops.ple_ngram_lookup(
        tokens,
        positions,
        qsl,
        req_slots,
        tok_hist,
        tok_triples,
        layer_mult,
        vocab_sizes,
        offsets,
        shard,
        out_emb,
        num_seqs=2,
        num_rows=6,
        row_start=256,
        row_end=768,
        eos_id=eos_id,
        is_decode=False,
        save_tok_hist=save_hist,
    )
    torch.npu.synchronize()

    # Exact reference triples:
    # seq0: t=0 (10, eos, eos), t=1 (eos, 10, eos), t=2 (30, eos, eos [clamped!]), t=3 (40, 30, eos)
    # seq1: t=4 (50, 88, 77), t=5 (60, 50, 88)
    expected_triples = torch.tensor(
        [
            [10, eos_id, eos_id],
            [eos_id, 10, eos_id],
            [30, eos_id, eos_id],
            [40, 30, eos_id],
            [50, 88, 77],
            [60, 50, 88],
        ],
        dtype=torch.int64,
    )
    assert torch.equal(tok_triples.cpu(), expected_triples)
    assert torch.equal(tok_hist[1].cpu(), torch.tensor([30, 40], dtype=torch.int64))
    assert torch.equal(tok_hist[2].cpu(), torch.tensor([50, 60], dtype=torch.int64))
    # Verify save_hist[0*8 + 1] = post-t1 = [10, eos_id]
    assert torch.equal(save_hist[1].cpu(), torch.tensor([10, eos_id], dtype=torch.int64))

    # Signed-sqrt sigmoid gate + dilated conv1d (k=4, d=3)
    T = 6
    key_raw = torch.randn(T, 4, 2048, dtype=torch.bfloat16, device=dev) * 0.5
    val = torch.randn(T, 2048, dtype=torch.bfloat16, device=dev) * 0.5
    hyper = torch.randn(T, 4, 2048, dtype=torch.bfloat16, device=dev) * 0.5
    nk = torch.randn(8192, dtype=torch.bfloat16, device=dev) * 0.1
    nq = torch.randn(8192, dtype=torch.bfloat16, device=dev) * 0.1
    nc = torch.randn(8192, dtype=torch.bfloat16, device=dev) * 0.1
    gv = torch.empty(T, 8192, dtype=torch.bfloat16, device=dev)
    gvn = torch.empty(T, 8192, dtype=torch.bfloat16, device=dev)
    ops.ple_signed_sqrt_gate_norm(key_raw, val, hyper, nk, nq, nc, gv, gvn, eps=1e-6)

    def _gn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.view(4, 2048).float())).to(
            torch.bfloat16
        )

    kn = _gn(key_raw, nk).float()
    qn = _gn(hyper, nq).float()
    dot = (kn * qn).sum(-1) * (2048.0**-0.5)
    gate = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp(min=1e-6)))
    ref_gv = (gate.unsqueeze(-1) * val.float().unsqueeze(1)).to(torch.bfloat16).view(T, 8192)
    ref_gvn = _gn(ref_gv.view(T, 4, 2048), nc).view(T, 8192)
    torch.npu.synchronize()
    assert (gv.float() - ref_gv.float()).abs().max().item() <= 2e-2
    assert (gvn.float() - ref_gvn.float()).abs().max().item() <= 3.5e-2

    conv_w = torch.randn(4, 8192, dtype=torch.bfloat16, device=dev) * 0.2
    conv_st = torch.randn(4, 9, 8192, dtype=torch.bfloat16, device=dev) * 0.2
    conv_st_ref = conv_st.clone()
    save_st = torch.zeros(4 * 8, 9, 8192, dtype=torch.bfloat16, device=dev)
    hyper_in = hyper.view(T, 8192).clone()
    hyper_ref = hyper_in.clone()
    ops.ple_dilated_conv1d_add(
        gv, gvn, conv_w, conv_st, hyper_in, qsl, req_slots, positions,
        num_seqs=2, is_decode=False, save_state=save_st,
    )
    for q0, q1, sl in [(0, 4, 1), (4, 6, 2)]:
        st = conv_st_ref[sl].clone()
        for t in range(q0, q1):
            if int(positions[t].item()) == 0:
                st.zero_()
            acc = (
                st[0].float() * conv_w[0].float()
                + st[3].float() * conv_w[1].float()
                + st[6].float() * conv_w[2].float()
                + gvn[t].float() * conv_w[3].float()
            ).to(torch.bfloat16)
            out_t = (gv[t].float() + F.silu(acc.float()).to(torch.bfloat16).float()).to(
                torch.bfloat16
            )
            hyper_ref[t] = (hyper_ref[t].float() + out_t.float()).to(torch.bfloat16)
            st = torch.cat([st[1:], gvn[t : t + 1]], dim=0)
        conv_st_ref[sl] = st
    torch.npu.synchronize()
    assert (hyper_in.float() - hyper_ref.float()).abs().max().item() <= 2e-2
    assert (conv_st.float() - conv_st_ref.float()).abs().max().item() <= 1e-4


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_qwen4_gdn_and_qsa_and_router_parity() -> None:
    import torch
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        build_qwen4_neox_cos_sin_table,
        get_qwen4_ascend_ops,
    )

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    ops = get_qwen4_ascend_ops()
    torch.manual_seed(7)

    # 1. GDN conv1d + UB-resident FP32 delta recurrence + RMSNorm*sigmoid(z) (32-aligned padded proj_dim)
    n_k, n_v = 2, 4
    conv_dim = (2 * n_k + n_v) * 128  # 1024
    raw_proj_dim = conv_dim + n_v * 128 + 2 * n_v  # 1544
    proj_dim = ((raw_proj_dim + 31) // 32) * 32  # 1568
    T = 5
    qsl = torch.tensor([0, 3, 5], dtype=torch.int32, device=dev)
    req_slots = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    positions = torch.tensor([0, 1, 2, 10, 11], dtype=torch.int32, device=dev)
    qkvzba = torch.randn(T, proj_dim, dtype=torch.bfloat16, device=dev) * 0.3
    conv_w = torch.randn(4, conv_dim, dtype=torch.bfloat16, device=dev) * 0.2
    conv_st = torch.randn(4, 3, conv_dim, dtype=torch.bfloat16, device=dev) * 0.2
    conv_st_ref = conv_st.clone()
    qkv_conv = torch.empty(T, conv_dim, dtype=torch.bfloat16, device=dev)
    ops.gdn_conv1d(
        qkvzba, conv_w, conv_st, qkv_conv, qsl, req_slots, positions,
        num_seqs=2, conv_dim=conv_dim, is_decode=False,
    )

    ssm_st = torch.randn(4, n_v, 128, 128, dtype=torch.float32, device=dev) * 0.05
    ssm_st_ref = ssm_st.clone()
    save_ssm = torch.zeros(4 * 8, n_v, 128, 128, dtype=torch.float32, device=dev)
    a_log = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.2 - 1.0
    dt_bias = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.2
    norm_w = torch.randn(128, dtype=torch.float32, device=dev) * 0.1 + 1.0
    gdn_out = torch.empty(T, n_v, 128, dtype=torch.bfloat16, device=dev)
    ops.gdn_delta_recurrence_gated_norm(
        qkv_conv, qkvzba, ssm_st, a_log, dt_bias, norm_w, gdn_out, qsl, req_slots, positions,
        num_seqs=2, n_k=n_k, n_v=n_v, conv_dim=conv_dim, eps=1e-6,
        gate_is_sigmoid=True, is_decode=False, save_ssm_states=save_ssm,
    )
    torch.npu.synchronize()

    # Exact FP32 reference for GDN
    ref_out = torch.empty_like(gdn_out)
    for q0, q1, sl in [(0, 3, 0), (3, 5, 2)]:
        cst = conv_st_ref[sl].clone()
        S = ssm_st_ref[sl].clone()
        for t in range(q0, q1):
            if int(positions[t].item()) == 0:
                cst.zero_()
                S.zero_()
            x_c = qkvzba[t, :conv_dim]
            acc = (
                cst[0].float() * conv_w[0].float()
                + cst[1].float() * conv_w[1].float()
                + cst[2].float() * conv_w[2].float()
                + x_c.float() * conv_w[3].float()
            )
            qc_t = F.silu(acc).to(torch.bfloat16)
            cst = torch.cat([cst[1:], x_c.unsqueeze(0)], dim=0)
            q_t = qc_t[: n_k * 128].view(n_k, 128).float()
            k_t = qc_t[n_k * 128 : 2 * n_k * 128].view(n_k, 128).float()
            v_t = qc_t[2 * n_k * 128 :].view(n_v, 128).float()
            q_t = q_t * torch.rsqrt(q_t.pow(2).sum(-1, keepdim=True) + 1e-6) * (128.0**-0.5)
            k_t = k_t * torch.rsqrt(k_t.pow(2).sum(-1, keepdim=True) + 1e-6)
            q_exp = q_t.repeat_interleave(n_v // n_k, dim=0)
            k_exp = k_t.repeat_interleave(n_v // n_k, dim=0)
            z_t = qkvzba[t, conv_dim : conv_dim + n_v * 128].view(n_v, 128).float()
            b_t = qkvzba[t, conv_dim + n_v * 128 : conv_dim + n_v * 128 + n_v].float()
            a_t = qkvzba[t, conv_dim + n_v * 128 + n_v : conv_dim + n_v * 128 + 2 * n_v].float()
            beta = torch.sigmoid(b_t)
            decay = torch.exp(-torch.exp(a_log) * F.softplus(a_t + dt_bias))
            S = S * decay[:, None, None]
            # Native V-major state S[n_v, Dv=128, Dk=128]
            kv_mem = torch.einsum("hvk,hk->hv", S, k_exp)
            S = S + torch.einsum("hv,hk->hvk", (v_t - kv_mem) * beta[:, None], k_exp)
            y = torch.einsum("hvk,hk->hv", S, q_exp).to(torch.bfloat16).float()
            inv_rms = torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
            normed = (y * inv_rms).to(torch.bfloat16).float() * norm_w[None, :]
            ref_out[t] = (normed * torch.sigmoid(z_t)).to(torch.bfloat16)
        ssm_st_ref[sl] = S
    assert (gdn_out.float() - ref_out.float()).abs().max().item() <= 1.5e-2
    assert (ssm_st - ssm_st_ref).abs().max().item() <= 2e-3

    # 2. QSA prologue + paged GQA (dense & Split-K)
    n_q = 2
    qkv_idx_dim = n_q * 512 + 256 + 256 + 512 + 128
    L = 37  # includes open trailing group (37 % 4 == 1)
    cos_sin = build_qwen4_neox_cos_sin_table(256, device=dev)
    qkv_idx = torch.randn(L, qkv_idx_dim, dtype=torch.bfloat16, device=dev) * 0.3
    qw = torch.randn(256, dtype=torch.bfloat16, device=dev) * 0.1
    kw = torch.randn(256, dtype=torch.bfloat16, device=dev) * 0.1
    iqw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
    ikw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
    pos_l = torch.arange(L, dtype=torch.int32, device=dev)
    slot_l = torch.arange(L, dtype=torch.int64, device=dev)
    qsl_l = torch.tensor([0, L], dtype=torch.int32, device=dev)
    req_l = torch.tensor([0], dtype=torch.int32, device=dev)
    q_o = torch.empty(L, n_q, 256, dtype=torch.bfloat16, device=dev)
    g_o = torch.empty(L, n_q, 256, dtype=torch.bfloat16, device=dev)
    iq_o = torch.empty(L, 4, 128, dtype=torch.bfloat16, device=dev)
    kc = torch.zeros(8, 16, 256, dtype=torch.bfloat16, device=dev)
    vc = torch.zeros(8, 16, 256, dtype=torch.bfloat16, device=dev)
    tails = torch.zeros(2, 3, 128, dtype=torch.bfloat16, device=dev)
    ik_comp = torch.zeros(8, 4, 128, dtype=torch.bfloat16, device=dev)
    ops.qsa_prologue(
        qkv_idx, qw, kw, iqw, ikw, cos_sin, pos_l, slot_l, qsl_l, req_l,
        q_o, g_o, iq_o, kc, vc, tails, ik_comp,
        num_seqs=1, n_q=n_q, eps=1e-6, is_decode=False,
    )
    # Run dense paged GQA on last token (pos=36, vis_len=37) via BOTH fwd and splitk=4
    bt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
    t_pos = torch.tensor([L - 1], dtype=torch.int32, device=dev)
    t_seq = torch.tensor([0], dtype=torch.int32, device=dev)
    o_fwd = torch.empty(1, n_q, 256, dtype=torch.bfloat16, device=dev)
    o_spk = torch.empty(1, n_q, 256, dtype=torch.bfloat16, device=dev)
    part_o = torch.empty(1, 4, n_q, 256, dtype=torch.float32, device=dev)
    part_m = torch.empty(1, 4, n_q, dtype=torch.float32, device=dev)
    part_l = torch.empty(1, 4, n_q, dtype=torch.float32, device=dev)
    ops.qsa_paged_gqa_gated(q_o[L - 1 : L], g_o[L - 1 : L], kc, vc, bt, t_pos, t_seq, o_fwd)
    ops.qsa_paged_gqa_gated(
        q_o[L - 1 : L], g_o[L - 1 : L], kc, vc, bt, t_pos, t_seq, o_spk,
        part_o=part_o, part_m=part_m, part_l=part_l, num_splits=4,
    )
    torch.npu.synchronize()
    k_flat = kc.view(-1, 256)[:L].float()
    v_flat = vc.view(-1, 256)[:L].float()
    sc = torch.einsum("hd,sd->hs", q_o[L - 1].float(), k_flat) * (256.0**-0.5)
    att_ref = torch.einsum("hs,sd->hd", torch.softmax(sc, dim=-1), v_flat).to(torch.bfloat16)
    ref_gated = (att_ref.float() * torch.sigmoid(g_o[L - 1].float())).to(torch.bfloat16)
    assert (o_fwd[0].float() - ref_gated.float()).abs().max().item() <= 1e-2
    assert (o_spk[0].float() - ref_gated.float()).abs().max().item() <= 1e-2

    # 3. Router Softmax Top-8 + Shared Expert Gate/SwiGLU (32-aligned padded stride)
    sh_inter = 64
    rs_raw = 257 + 2 * sh_inter
    rs_pad = ((rs_raw + 31) // 32) * 32
    rs = torch.randn(4, rs_pad, dtype=torch.bfloat16, device=dev)
    tw = torch.empty(4, 8, dtype=torch.float32, device=dev)
    tid = torch.empty(4, 8, dtype=torch.int32, device=dev)
    sg = torch.empty(4, 1, dtype=torch.bfloat16, device=dev)
    sa = torch.empty(4, sh_inter, dtype=torch.bfloat16, device=dev)
    ops.router_softmax_topk8_shared(rs, tw, tid, sg, sa)
    torch.npu.synchronize()
    probs = torch.softmax(rs[:, :256].float(), dim=-1)
    ref_w, ref_id = torch.topk(probs, 8, dim=-1)
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
    ref_sg = torch.sigmoid(rs[:, 256:257].float()).to(torch.bfloat16)
    ref_sa = (
        F.silu(rs[:, 257 : 257 + sh_inter].float())
        * rs[:, 257 + sh_inter : 257 + 2 * sh_inter].float()
    ).to(torch.bfloat16)
    assert torch.equal(tid.cpu(), ref_id.to(torch.int32).cpu())
    assert (tw - ref_w).abs().max().item() <= 1e-4
    assert (sg.float() - ref_sg.float()).abs().max().item() <= 1e-2
    assert (sa.float() - ref_sa.float()).abs().max().item() <= 1.5e-2
    assert math.isfinite(float(tw.sum().item()))

    # 4. QSA Block-4 ReLU indexer score + Block-4 sparse GQA (all 9 full blocks + 1 open tail tok = exact dense!)
    num_full_blks = L // 4  # 9
    idx_scores = torch.empty(1, num_full_blks, dtype=torch.float32, device=dev)
    ops.qsa_idx_score(iq_o[L - 1 : L], ik_comp, bt, t_pos, t_seq, idx_scores)
    sparse_all = torch.arange(num_full_blks, dtype=torch.int32, device=dev).unsqueeze(0)
    o_sp = torch.empty(1, n_q, 256, dtype=torch.bfloat16, device=dev)
    o_sp_k = torch.empty(1, n_q, 256, dtype=torch.bfloat16, device=dev)
    ops.qsa_paged_gqa_gated(
        q_o[L - 1 : L], g_o[L - 1 : L], kc, vc, bt, t_pos, t_seq, o_sp, sparse_blks=sparse_all
    )
    ops.qsa_paged_gqa_gated(
        q_o[L - 1 : L], g_o[L - 1 : L], kc, vc, bt, t_pos, t_seq, o_sp_k,
        sparse_blks=sparse_all, part_o=part_o, part_m=part_m, part_l=part_l, num_splits=4,
    )
    torch.npu.synchronize()
    # Exact indexer score check vs PyTorch
    ik_flat = ik_comp.view(-1, 128)[:num_full_blks].float()
    iq_last = iq_o[L - 1].float()  # [4, 128]
    ref_isc = torch.relu(torch.einsum("hd,bd->hb", iq_last, ik_flat)).sum(dim=0)
    assert (idx_scores[0] - ref_isc).abs().max().item() <= 2e-2
    # All blocks selected + automatic open-tail token 36 => must match exact dense attention!
    assert (o_sp[0].float() - ref_gated.float()).abs().max().item() <= 1e-2
    assert (o_sp_k[0].float() - ref_gated.float()).abs().max().item() <= 1e-2

    # 4b. Sparse KV + open-tail gather kernel parity (both exact full_blks>=max_sb and mixed short seq)
    k_sp_out = torch.zeros(1, L, 1, 256, dtype=torch.bfloat16, device=dev)
    v_sp_out = torch.zeros(1, L, 1, 256, dtype=torch.bfloat16, device=dev)
    ops.qsa_gather_sparse_kv(kc, vc, bt, t_pos, t_seq, sparse_all, k_sp_out, v_sp_out)
    torch.npu.synchronize()
    assert torch.equal(k_sp_out[0, :, 0].cpu(), kc.view(-1, 256)[:L].cpu())
    assert torch.equal(v_sp_out[0, :, 0].cpu(), vc.view(-1, 256)[:L].cpu())

    # 4c. Tile-shared sparse prefill Cube FIA parity vs dense reference (mixed aligned + unaligned)
    from xengine_worker.kernels_ascend.qwen4_ascend_ops import qwen4_qsa_prefill_sparse_fia

    mask_fia = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1)
    sp_k_tmp = torch.empty((4, 37, 1, 256), dtype=torch.bfloat16, device=dev)
    sp_v_tmp = torch.empty((4, 37, 1, 256), dtype=torch.bfloat16, device=dev)
    o_spfia = qwen4_qsa_prefill_sparse_fia(
        ops,
        q_o,
        g_o,
        iq_o,
        kc,
        vc,
        ik_comp,
        bt,
        [L],
        [0],
        mask_fia,
        sp_k_tmp,
        sp_v_tmp,
        num_heads=n_q,
        topk_blocks=9,
    )
    torch.npu.synchronize()
    assert (o_spfia[L - 1].float() - ref_gated.float()).abs().max().item() <= 1.5e-2

    # 5. MTP fuse streams + idx_k_tail save/restore + batch rollback
    fe = torch.randn(3, 2048, dtype=torch.bfloat16, device=dev)
    fh = torch.randn(3, 4, 2048, dtype=torch.bfloat16, device=dev)
    f_out = torch.empty_like(fh)
    ops.mtp_fuse_streams(fe, fh, f_out)
    saved_t = torch.zeros(2, 3, 128, dtype=torch.bfloat16, device=dev)
    rslots = torch.tensor([1, 0], dtype=torch.int32, device=dev)
    orig_t = tails.clone()
    ops.mtp_idx_k_tail_copy(tails, saved_t, rslots, num_seqs=2, restore=False)
    tails.zero_()
    ops.mtp_idx_k_tail_copy(tails, saved_t, rslots, num_seqs=2, restore=True)
    torch.npu.synchronize()
    assert (f_out.float() - (fe.unsqueeze(1).float() + fh.float()).to(torch.bfloat16).float()).abs().max().item() <= 1e-3
    assert torch.equal(tails.cpu(), orig_t.cpu())

    # Batch rollback across all 4 recurrent state tensors
    rb_ssm = torch.zeros(2, 3, 4, 128, 128, dtype=torch.float32, device=dev)
    rb_sv_ssm = torch.randn(2, 16, 4, 128, 128, dtype=torch.float32, device=dev)
    rb_conv = torch.zeros(2, 3, 3, 1024, dtype=torch.bfloat16, device=dev)
    rb_sv_conv = torch.randn(2, 16, 3, 1024, dtype=torch.bfloat16, device=dev)
    rb_ik = torch.zeros(2, 3, 3, 128, dtype=torch.bfloat16, device=dev)
    rb_sv_ik = torch.randn(2, 16, 3, 128, dtype=torch.bfloat16, device=dev)
    rb_pc = torch.zeros(3, 9, 8192, dtype=torch.bfloat16, device=dev)
    rb_sv_pc = torch.randn(16, 9, 8192, dtype=torch.bfloat16, device=dev)
    rb_ph = torch.zeros(3, 2, dtype=torch.int64, device=dev)
    rb_sv_ph = torch.randint(0, 1000, (16, 2), dtype=torch.int64, device=dev)
    dst_s = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    src_s = torch.tensor([5, 11], dtype=torch.int32, device=dev)
    ops.batch_rollback_states(
        rb_ssm, rb_sv_ssm, rb_conv, rb_sv_conv, rb_ik, rb_sv_ik,
        rb_pc, rb_sv_pc, rb_ph, rb_sv_ph, dst_s, src_s, num_rb=2,
    )
    torch.npu.synchronize()
    assert torch.equal(rb_ssm[:, 1].cpu(), rb_sv_ssm[:, 5].cpu())
    assert torch.equal(rb_ssm[:, 2].cpu(), rb_sv_ssm[:, 11].cpu())
    assert torch.equal(rb_conv[:, 1].cpu(), rb_sv_conv[:, 5].cpu())
    assert torch.equal(rb_ik[:, 2].cpu(), rb_sv_ik[:, 11].cpu())
    assert torch.equal(rb_pc[1].cpu(), rb_sv_pc[5].cpu())
    assert torch.equal(rb_ph[2].cpu(), rb_sv_ph[11].cpu())


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_qwen4_chunk_gdn_and_fia_multiseq_parity() -> None:
    """Multi-seq [140, 20] parity for CANN chunk GDN (per-seq lens) and FIA TND prefill."""
    import torch
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        get_qwen4_ascend_ops,
        qwen4_gdn_chunk_prefill_npu,
        qwen4_qsa_prefill_dense_fia,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(17)
    ops = get_qwen4_ascend_ops()
    assert ops is not None

    # 1. Multi-seq chunk GDN [140, 20] vs UB-resident FP32 recurrence kernel
    n_k, n_v = 4, 8
    conv_dim = (2 * n_k + n_v) * 128
    proj_dim = conv_dim + n_v * 128 + 2 * n_v
    q_lens = [140, 20]
    total_t = sum(q_lens)
    qkv_conv = torch.randn(total_t, conv_dim, dtype=torch.bfloat16, device=dev) * 0.2
    qkvzba = torch.randn(total_t, proj_dim, dtype=torch.bfloat16, device=dev) * 0.2
    a_log = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.2
    dt_bias = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.2
    norm_w = torch.randn(128, dtype=torch.float32, device=dev) * 0.2 + 1.0

    ssm_chunk = torch.randn(4, n_v, 128, 128, dtype=torch.float32, device=dev) * 0.05
    ssm_rec = ssm_chunk.clone()
    out_chunk = qwen4_gdn_chunk_prefill_npu(
        ops,
        qkv_conv,
        qkvzba,
        ssm_chunk,
        a_log,
        dt_bias,
        norm_w,
        req_slots_list=[0, 2],
        q_lens_list=q_lens,
        start_pos_list=[0, 5],
        n_k=n_k,
        n_v=n_v,
        conv_dim=conv_dim,
    )
    qsl = torch.tensor([0, 140, 160], dtype=torch.int32, device=dev)
    rslots = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    pos = torch.cat(
        [torch.arange(140, dtype=torch.int32), torch.arange(5, 25, dtype=torch.int32)]
    ).to(dev)
    out_rec = torch.empty(total_t, n_v, 128, dtype=torch.bfloat16, device=dev)
    ops.gdn_delta_recurrence_gated_norm(
        qkv_conv,
        qkvzba,
        ssm_rec,
        a_log,
        dt_bias,
        norm_w,
        out_rec,
        qsl,
        rslots,
        pos,
        num_seqs=2,
        n_k=n_k,
        n_v=n_v,
        conv_dim=conv_dim,
        is_decode=False,
    )
    torch.npu.synchronize()
    assert (out_chunk.float() - out_rec.view(total_t, -1).float()).abs().max().item() <= 5e-2
    assert (ssm_chunk[0] - ssm_rec[0]).abs().max().item() <= 1e-2
    assert (ssm_chunk[2] - ssm_rec[2]).abs().max().item() <= 1e-2

    # 2. Multi-seq dense FIA TND [140, 20] vs exact PyTorch causal attention + sigmoid gate
    n_q = 4
    q = torch.randn(total_t, n_q, 256, dtype=torch.bfloat16, device=dev) * 0.2
    gate = torch.randn(total_t, n_q, 256, dtype=torch.bfloat16, device=dev) * 0.5
    k_cache = torch.randn(32, 16, 256, dtype=torch.bfloat16, device=dev) * 0.2
    v_cache = torch.randn(32, 16, 256, dtype=torch.bfloat16, device=dev) * 0.2
    bt = torch.tensor(
        [list(range(0, 16)), list(range(16, 32))], dtype=torch.int32, device=dev
    )
    mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1)
    out_fia = qwen4_qsa_prefill_dense_fia(
        ops,
        q,
        gate,
        k_cache,
        v_cache,
        bt,
        cu_q_lens=[140, 160],
        kv_lens=[140, 20],
        atten_mask=mask,
        num_heads=n_q,
        num_kv_heads=1,
        block_size=16,
        sm_scale=256.0**-0.5,
    )
    torch.npu.synchronize()
    for _si, (beg, ql, p0) in enumerate([(0, 140, 0), (140, 20, 16)]):
        ks = k_cache[p0 : p0 + 16].reshape(-1, 256)[:ql].float()
        vs = v_cache[p0 : p0 + 16].reshape(-1, 256)[:ql].float()
        qs = q[beg : beg + ql].float()
        sc = torch.einsum("thd,sd->ths", qs, ks) * (256.0**-0.5)
        cm = torch.triu(torch.ones((ql, ql), dtype=torch.bool, device=dev), diagonal=1)
        sc = sc.masked_fill(cm[:, None, :], float("-inf"))
        att = torch.einsum("ths,sd->thd", F.softmax(sc, dim=-1), vs)
        ref = (att * torch.sigmoid(gate[beg : beg + ql].float())).to(torch.bfloat16)
        assert (out_fia[beg : beg + ql].float() - ref.float()).abs().max().item() <= 2e-2


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_qwen4_mix_w8a8_moe_parity() -> None:
    """Single-kernel MIX (20 AIC + 40 AIV) W8A8 MoE parity for E_loc=32 (TP=8) and E_loc=64 (TP=4)."""
    import torch
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        Qwen4MixMoeWorkspace,
        get_qwen4_ascend_ops,
        quant_pack_qwen4_w8a8_nz,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(42)
    ops = get_qwen4_ascend_ops()
    assert ops.has_mix_w8a8_moe()

    hidden, inter = 2048, 512
    ws = Qwen4MixMoeWorkspace(
        max_tokens=256, hidden_size=hidden, inter_size=inter, max_slots=256, device=dev
    )

    for e_loc, e_lo, num_t in [(32, 32, 8), (64, 64, 32), (32, 0, 1)]:
        w_gu = torch.randn((e_loc, 2 * inter, hidden), dtype=torch.bfloat16, device=dev) * 0.04
        w_dn = torch.randn((e_loc, hidden, inter), dtype=torch.bfloat16, device=dev) * 0.04
        w13_nz, w13_sc = quant_pack_qwen4_w8a8_nz(w_gu)
        w2_nz, w2_sc = quant_pack_qwen4_w8a8_nz(w_dn)

        x = torch.randn((num_t, hidden), dtype=torch.bfloat16, device=dev) * 0.5
        # Mix hits inside [e_lo, e_lo + e_loc) and outside (like real EP routing!)
        topk_ids = torch.randint(0, 256, (num_t, 8), dtype=torch.int32, device=dev)
        topk_ids[0, 0] = e_lo  # guarantee at least one local hit even at T=1
        topk_w = F.softmax(torch.randn((num_t, 8), dtype=torch.float32, device=dev), dim=-1)
        sh_part = torch.randn((num_t, hidden), dtype=torch.bfloat16, device=dev) * 0.2
        sh_gate = torch.sigmoid(torch.randn((num_t, 1), dtype=torch.bfloat16, device=dev))

        out = torch.empty((num_t, hidden), dtype=torch.bfloat16, device=dev)
        ops.mix_w8a8_moe(
            x,
            topk_ids,
            topk_w,
            w13_nz,
            w13_sc,
            w2_nz,
            w2_sc,
            ws,
            out,
            rank=0,
            world_size=1,
            e_lo=e_lo,
            e_loc=e_loc,
            top_k=8,
            shared_partial=sh_part,
            shared_gate=sh_gate,
        )
        torch.npu.synchronize()

        # Exact FP32 reference for local experts [e_lo, e_lo + e_loc) + shared_partial * shared_gate
        ref = sh_part.float() * sh_gate.float()
        xf = x.float()
        for t in range(num_t):
            for k in range(8):
                ge = int(topk_ids[t, k].item())
                if e_lo <= ge < e_lo + e_loc:
                    le = ge - e_lo
                    gu = xf[t] @ w_gu[le].float().t()
                    act = F.silu(gu[:inter]) * gu[inter:]
                    dn = act @ w_dn[le].float().t()
                    ref[t] = ref[t] + dn * float(topk_w[t, k].item())
        cos = F.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
        rel = (out.float() - ref).norm().item() / (ref.norm().item() + 1e-8)
        assert cos >= 0.998, f"MIX W8A8 MoE cosine too low: {cos:.5f} (e_loc={e_loc}, T={num_t})"
        assert rel <= 0.05, f"MIX W8A8 MoE rel err too high: {rel:.5f} (e_loc={e_loc}, T={num_t})"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_qwen4_wave7_parallel_prefill_parity() -> None:
    """Exact parity for 40-core tiled prefill GDN conv1d, QSA idx_k compress, PLE hist & conv1d."""
    import torch
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        build_qwen4_neox_cos_sin_table,
        get_qwen4_ascend_ops,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(2026)
    ops = get_qwen4_ascend_ops()

    # Multi-sequence ragged prefill (> 32 tokens triggers parallel prefill path!):
    # seq0: 71 tokens starting at pos=0 (includes EOS in PLE!)
    # seq1: 54 tokens continuing at pos=10 (non-zero initial state & mid-block pos%4=2!)
    # seq2: 2 tokens continuing at pos=100 (short sequence < 3 & < 9!)
    l0, l1, l2 = 71, 54, 2
    T = l0 + l1 + l2
    qsl = torch.tensor([0, l0, l0 + l1, T], dtype=torch.int32, device=dev)
    req_slots = torch.tensor([1, 3, 2], dtype=torch.int32, device=dev)
    pos = torch.cat(
        [
            torch.arange(0, l0, dtype=torch.int32),
            torch.arange(10, 10 + l1, dtype=torch.int32),
            torch.arange(100, 100 + l2, dtype=torch.int32),
        ]
    ).to(dev)

    # 1. Parallel GDN conv1d parity vs exact FP32 reference (both outputs & final conv_states!)
    conv_dim, proj_dim = 1024, 1568
    qkvzba = torch.randn(T, proj_dim, dtype=torch.bfloat16, device=dev) * 0.3
    conv_w = torch.randn(4, conv_dim, dtype=torch.bfloat16, device=dev) * 0.2
    conv_st = torch.randn(5, 3, conv_dim, dtype=torch.bfloat16, device=dev) * 0.2
    conv_st_ref = conv_st.clone()
    out_conv = torch.empty(T, conv_dim, dtype=torch.bfloat16, device=dev)
    ops.gdn_conv1d(
        qkvzba, conv_w, conv_st, out_conv, qsl, req_slots, pos,
        num_seqs=3, conv_dim=conv_dim, is_decode=False,
    )
    ref_conv = torch.empty_like(out_conv)
    for (q0, q1), sl in zip([(0, l0), (l0, l0 + l1), (l0 + l1, T)], [1, 3, 2], strict=True):
        st = conv_st_ref[sl].clone()
        for t in range(q0, q1):
            if int(pos[t].item()) == 0:
                st.zero_()
            xc = qkvzba[t, :conv_dim]
            acc = (
                st[0].float() * conv_w[0].float()
                + st[1].float() * conv_w[1].float()
                + st[2].float() * conv_w[2].float()
                + xc.float() * conv_w[3].float()
            )
            ref_conv[t] = F.silu(acc).to(torch.bfloat16)
            st = torch.cat([st[1:], xc.unsqueeze(0)], dim=0)
        conv_st_ref[sl] = st
    torch.npu.synchronize()
    assert (out_conv.float() - ref_conv.float()).abs().max().item() <= 1.5e-2
    assert torch.equal(conv_st.cpu(), conv_st_ref.cpu())

    # 2. Parallel PLE hist_advance + dilated_conv1d_add parity
    eos_id = 248044
    tokens = torch.randint(10, 5000, (T,), dtype=torch.int64, device=dev)
    tokens[17] = eos_id
    tokens[l0 + 5] = eos_id
    tok_hist = torch.tensor(
        [[eos_id, eos_id], [11, 22], [33, 44], [55, 66], [eos_id, eos_id]],
        dtype=torch.int64,
        device=dev,
    )
    tok_hist_ref = tok_hist.clone()
    tok_triples = torch.empty((T, 3), dtype=torch.int64, device=dev)
    layer_mult = torch.tensor([1315423911, 2654435761, 2246822519], dtype=torch.int64, device=dev)
    vocab_sizes = torch.full((16,), 64, dtype=torch.int64, device=dev)
    offsets = torch.arange(16, dtype=torch.int64, device=dev) * 64
    shard = torch.randn(512, 128, dtype=torch.bfloat16, device=dev)
    out_emb = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
    ops.ple_ngram_lookup(
        tokens, pos, qsl, req_slots, tok_hist, tok_triples,
        layer_mult, vocab_sizes, offsets, shard, out_emb,
        num_seqs=3, num_rows=T, row_start=0, row_end=512, eos_id=eos_id, is_decode=False,
    )
    ref_triples = torch.empty((T, 3), dtype=torch.int64)
    tok_cpu = tokens.cpu().tolist()
    pos_cpu = pos.cpu().tolist()
    for (q0, q1), sl in zip([(0, l0), (l0, l0 + l1), (l0 + l1, T)], [1, 3, 2], strict=True):
        p2, p1 = int(tok_hist_ref[sl, 0].item()), int(tok_hist_ref[sl, 1].item())
        for t in range(q0, q1):
            if pos_cpu[t] == 0:
                p2, p1 = eos_id, eos_id
            cur = tok_cpu[t]
            ref_triples[t, 0] = cur
            ref_triples[t, 1] = p1
            ref_triples[t, 2] = eos_id if p1 == eos_id else p2
            p2, p1 = p1, cur
        tok_hist_ref[sl, 0] = p2
        tok_hist_ref[sl, 1] = p1
    torch.npu.synchronize()
    assert torch.equal(tok_triples.cpu(), ref_triples)
    assert torch.equal(tok_hist.cpu(), tok_hist_ref.cpu())

    gv = torch.randn(T, 8192, dtype=torch.bfloat16, device=dev) * 0.2
    gvn = torch.randn(T, 8192, dtype=torch.bfloat16, device=dev) * 0.2
    ple_w = torch.randn(4, 8192, dtype=torch.bfloat16, device=dev) * 0.2
    ple_st = torch.randn(5, 9, 8192, dtype=torch.bfloat16, device=dev) * 0.2
    ple_st_ref = ple_st.clone()
    hyper = torch.randn(T, 8192, dtype=torch.bfloat16, device=dev) * 0.3
    hyper_ref = hyper.clone()
    ops.ple_dilated_conv1d_add(
        gv, gvn, ple_w, ple_st, hyper, qsl, req_slots, pos,
        num_seqs=3, is_decode=False,
    )
    for (q0, q1), sl in zip([(0, l0), (l0, l0 + l1), (l0 + l1, T)], [1, 3, 2], strict=True):
        st = ple_st_ref[sl].clone()
        for t in range(q0, q1):
            if pos_cpu[t] == 0:
                st.zero_()
            acc = (
                st[0].float() * ple_w[0].float()
                + st[3].float() * ple_w[1].float()
                + st[6].float() * ple_w[2].float()
                + gvn[t].float() * ple_w[3].float()
            ).to(torch.bfloat16)
            out_t = (gv[t].float() + F.silu(acc.float()).to(torch.bfloat16).float()).to(
                torch.bfloat16
            )
            hyper_ref[t] = (hyper_ref[t].float() + out_t.float()).to(torch.bfloat16)
            st = torch.cat([st[1:], gvn[t : t + 1]], dim=0)
        ple_st_ref[sl] = st
    torch.npu.synchronize()
    assert (hyper.float() - hyper_ref.float()).abs().max().item() <= 2e-2
    assert torch.equal(ple_st.cpu(), ple_st_ref.cpu())

    # 3. Parallel QSA idx_k_compress prefill vs serial (save_idx_k_tails forces serial path!)
    n_q = 2
    qkv_idx_dim = n_q * 512 + 256 + 256 + 512 + 128
    cos_sin = build_qwen4_neox_cos_sin_table(256, device=dev)
    qkv_idx = torch.randn(T, qkv_idx_dim, dtype=torch.bfloat16, device=dev) * 0.3
    qw = torch.randn(256, dtype=torch.bfloat16, device=dev) * 0.1
    kw = torch.randn(256, dtype=torch.bfloat16, device=dev) * 0.1
    iqw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
    ikw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
    # Map each sequence to distinct physical pages (pages 0..19)
    slot_map = torch.cat(
        [
            torch.arange(0, l0, dtype=torch.int64),
            torch.arange(160 + 10, 160 + 10 + l1, dtype=torch.int64),
            torch.arange(320 + 100, 320 + 100 + l2, dtype=torch.int64),
        ]
    ).to(dev)
    num_pages = 32
    tails_init = torch.randn(5, 3, 128, dtype=torch.bfloat16, device=dev) * 0.2

    q_par = torch.empty(T, n_q, 256, dtype=torch.bfloat16, device=dev)
    g_par = torch.empty(T, n_q, 256, dtype=torch.bfloat16, device=dev)
    iq_par = torch.empty(T, 4, 128, dtype=torch.bfloat16, device=dev)
    kc_par = torch.zeros(num_pages, 16, 256, dtype=torch.bfloat16, device=dev)
    vc_par = torch.zeros(num_pages, 16, 256, dtype=torch.bfloat16, device=dev)
    tails_par = tails_init.clone()
    comp_par = torch.zeros(num_pages, 4, 128, dtype=torch.bfloat16, device=dev)
    ops.qsa_prologue(
        qkv_idx, qw, kw, iqw, ikw, cos_sin, pos, slot_map, qsl, req_slots,
        q_par, g_par, iq_par, kc_par, vc_par, tails_par, comp_par,
        num_seqs=3, n_q=n_q, eps=1e-6, is_decode=False,
    )

    q_ser = torch.empty_like(q_par)
    g_ser = torch.empty_like(g_par)
    iq_ser = torch.empty_like(iq_par)
    kc_ser = torch.zeros_like(kc_par)
    vc_ser = torch.zeros_like(vc_par)
    tails_ser = tails_init.clone()
    comp_ser = torch.zeros_like(comp_par)
    save_dummy = torch.zeros(3 * 8, 3, 128, dtype=torch.bfloat16, device=dev)
    ops.qsa_prologue(
        qkv_idx, qw, kw, iqw, ikw, cos_sin, pos, slot_map, qsl, req_slots,
        q_ser, g_ser, iq_ser, kc_ser, vc_ser, tails_ser, comp_ser,
        num_seqs=3, n_q=n_q, eps=1e-6, is_decode=False, save_idx_k_tails=save_dummy,
    )
    torch.npu.synchronize()
    assert (comp_par.float() - comp_ser.float()).abs().max().item() <= 1e-2
    assert torch.equal(tails_par.cpu(), tails_ser.cpu())


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_qwen4_w8a8_gmm_and_no_aclnn_gemm_parity() -> None:
    """Verify hybrid prefill W8A8 grouped_matmul and no_aclnn Ascend C Cube BF16 GEMM."""
    import torch
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.dsv41_ascend_ops import (
        dense_bf16_gemm,
        set_ascend_no_aclnn_mode,
    )
    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        cast_weight_nz,
        quant_pack_qwen4_w8a8_nz,
        qwen4_moe_bf16_grouped_matmul,
        qwen4_moe_w8a8_grouped_matmul,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(99)

    # 1. W8A8 grouped_matmul prefill parity vs BF16 grouped_matmul
    e_loc, h, inter, m = 32, 2048, 512, 320
    w_gu = torch.randn((e_loc, 2 * inter, h), dtype=torch.bfloat16, device=dev) * 0.03
    w_dn = torch.randn((e_loc, h, inter), dtype=torch.bfloat16, device=dev) * 0.03
    _, w13_sc_f32, w13_i8, w13_sc_bf16 = quant_pack_qwen4_w8a8_nz(
        w_gu, return_gmm=True, use_nz=True
    )
    _, _, w2_i8, w2_sc_bf16 = quant_pack_qwen4_w8a8_nz(w_dn, return_gmm=True, use_nz=True)
    w_gu_bf16 = cast_weight_nz(w_gu.transpose(1, 2).contiguous(), enable=True)
    w_dn_bf16 = cast_weight_nz(w_dn.transpose(1, 2).contiguous(), enable=True)
    zero_row = torch.zeros((1, h), dtype=torch.bfloat16, device=dev)
    x = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.2
    topk_ids = torch.randint(0, 256, (m, 8), dtype=torch.int32, device=dev)
    topk_w = F.softmax(torch.randn((m, 8), dtype=torch.float32, device=dev), dim=-1)

    y_bf16 = qwen4_moe_bf16_grouped_matmul(
        x, topk_ids, topk_w, w_gu_bf16, w_dn_bf16, zero_row, num_experts=256, e_lo=0, e_hi=e_loc
    )
    y_w8 = qwen4_moe_w8a8_grouped_matmul(
        x,
        topk_ids,
        topk_w,
        w13_i8,
        w13_sc_bf16,
        w13_sc_f32,
        w2_i8,
        w2_sc_bf16,
        zero_row,
        num_experts=256,
        e_lo=0,
        e_hi=e_loc,
    )
    torch.npu.synchronize()
    cos = F.cosine_similarity(y_bf16.float().flatten(), y_w8.float().flatten(), dim=0).item()
    assert cos >= 0.999, f"W8A8 GMM cosine too low: {cos:.5f}"

    # 2. XENGINE_ASCEND_NO_ACLNN=1 dense_bf16_gemm parity on Qwen4 decode/prefill shapes
    try:
        for rows_t, k_dim, n_dim in [(1, 8192, 288), (64, 64, 2048), (4, 2048, 4096)]:
            a = torch.randn((rows_t, k_dim), dtype=torch.bfloat16, device=dev) * 0.2
            b = torch.randn((k_dim, n_dim), dtype=torch.bfloat16, device=dev) * 0.1
            set_ascend_no_aclnn_mode(False)
            ref = dense_bf16_gemm(a, b)
            set_ascend_no_aclnn_mode(True)
            out_na = dense_bf16_gemm(a, b)
            torch.npu.synchronize()
            c_na = F.cosine_similarity(ref.float().flatten(), out_na.float().flatten(), dim=0).item()
            assert c_na >= 0.9995, f"no_aclnn GEMM mismatch ({rows_t},{k_dim},{n_dim}): cos={c_na}"
    finally:
        set_ascend_no_aclnn_mode(False)


def test_qwen38_flash_next_pack_and_chunk256_contract() -> None:
    """Ratchet: verify KT=128 packing for I=640 and CHUNK=256 in GDN conv1d for conv_dim=1280."""
    from pathlib import Path

    csrc_dir = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "csrc"
    )
    bridge_src = (csrc_dir / "torch_bridge.cpp").read_text(encoding="utf-8")
    assert "conv_dim / 512" not in bridge_src, (
        "GDN conv1d launcher must divide by 256 (not 512) so conv_dim=1280 does not drop tail channels"
    )

    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import pack_cube_w8a8_nz

    w13 = torch.randint(-127, 127, (4, 1280, 2560), dtype=torch.int8)
    w2 = torch.randint(-127, 127, (4, 2560, 640), dtype=torch.int8)
    p13 = pack_cube_w8a8_nz(w13)
    p2 = pack_cube_w8a8_nz(w2)
    assert p13.shape == (4, 5, 10, 4, 4, 8, 16, 32)
    assert p2.shape == (4, 10, 5, 4, 4, 4, 16, 32)
    assert p2.shape[2] * p2.shape[5] * 32 == 640


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_qwen38_flash_next_gdn_conv1d_and_mix_moe_npu() -> None:
    """Differential NPU parity for Qwen3.8-Flash-Next GDN conv1d (C=1280) and MIX W8A8 MoE (H=2560, I=640, K=10)."""
    import torch
    import torch.nn.functional as F
    import torch_npu

    _ = torch_npu
    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        Qwen4MixMoeWorkspace,
        get_qwen4_ascend_ops,
        quant_pack_qwen4_w8a8_nz,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ops = get_qwen4_ascend_ops()
    torch.manual_seed(38)

    # 1. GDN conv1d at conv_dim=1280 (tail channels 1024..1279 must be computed)
    t_rows, conv_dim, proj_dim = 6, 1280, 2080
    qkvzba = torch.randn((t_rows, proj_dim), dtype=torch.bfloat16, device=dev) * 0.2
    conv_w = torch.randn((4, conv_dim), dtype=torch.bfloat16, device=dev) * 0.2
    st = torch.zeros((2, 3, conv_dim), dtype=torch.bfloat16, device=dev)
    out = torch.full((t_rows, conv_dim), 99.0, dtype=torch.bfloat16, device=dev)
    qsl = torch.tensor([0, t_rows], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    pos = torch.arange(t_rows, dtype=torch.int32, device=dev)
    ops.gdn_conv1d(
        qkvzba, conv_w, st, out, qsl, slots, pos, num_seqs=1, conv_dim=conv_dim, is_decode=False
    )
    torch.npu.synchronize()
    assert out[:, 1024:].abs().max().item() < 10.0, "Tail channels 1024..1279 were not written!"

    # 2. MIX W8A8 MoE at H=2560, I=640, E=512, E_loc=64, top_k=10 (T=4 and T=512)
    h, inter, num_exp, e_loc, top_k = 2560, 640, 512, 64, 10
    ws = Qwen4MixMoeWorkspace(
        max_tokens=1024, hidden_size=h, inter_size=inter, max_slots=256, device=dev
    )
    w_gu = torch.randn((e_loc, 2 * inter, h), dtype=torch.bfloat16, device=dev) * 0.04
    w_dn = torch.randn((e_loc, h, inter), dtype=torch.bfloat16, device=dev) * 0.04
    w13_nz, w13_sc = quant_pack_qwen4_w8a8_nz(w_gu)
    w2_nz, w2_sc = quant_pack_qwen4_w8a8_nz(w_dn)

    mx = torch.randn((4, h), dtype=torch.bfloat16, device=dev) * 0.2
    tid = torch.randint(0, num_exp, (4, top_k), dtype=torch.int32, device=dev)
    tw = F.softmax(torch.randn((4, top_k), dtype=torch.float32, device=dev), dim=-1)
    y_mix = torch.empty((4, h), dtype=torch.bfloat16, device=dev)
    ops.mix_w8a8_moe(
        mx, tid, tw, w13_nz, w13_sc, w2_nz, w2_sc, ws, y_mix,
        rank=0, world_size=8, e_lo=0, e_loc=e_loc, top_k=top_k,
    )
    torch.npu.synchronize()
    ref = torch.zeros((4, h), dtype=torch.float32, device=dev)
    for ti in range(4):
        for ki in range(top_k):
            eid = int(tid[ti, ki].item())
            if eid < e_loc:
                gu = mx[ti].float() @ w_gu[eid].float().T
                act = F.silu(gu[:inter]) * gu[inter:]
                ref[ti] += float(tw[ti, ki].item()) * (act @ w_dn[eid].float().T)
    cos = F.cosine_similarity(y_mix.float().flatten(), ref.flatten(), dim=0).item()
    assert cos >= 0.998, f"Qwen3.8-Flash-Next MIX W8A8 MoE cosine too low: {cos:.5f}"


def test_qwen4_ascend_hybrid_apc_and_longctx_contract() -> None:
    """Ratchet: Hybrid APC MTP bypass clearing + Ascend long-context verify/decode graph contracts."""
    from pathlib import Path

    from xengine_worker.models._qwen4_common import update_qwen4_mtp_bypass_slots

    # 1. APC-restored slots (start_pos > 0) must clear stale bypass marks so MTP stays active
    bypassed: set[int] = {1, 2}
    step_bypassed = update_qwen4_mtp_bypass_slots(
        step_slots=[1, 2],
        start_positions=[8192, 4096],
        verified_slots=[1, 2],
        bypassed_slots=bypassed,
        max_batch_size=64,
        restored_slots=[1],
    )
    assert 1 not in bypassed and 1 not in step_bypassed
    assert 2 in bypassed and 2 in step_bypassed

    # 2. Qwen4AscendStepRunner supports num_recurrent_checkpoints > 0 and c=16 longctx verify graphs
    models_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    runner_src = (models_dir / "qwen4_ascend.py").read_text(encoding="utf-8")
    mtp_src = (models_dir / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")
    assert "does not yet support --enable-prefix-caching" not in runner_src
    assert "_build_apc_step_plan" in runner_src
    assert "if b in (1, 2, 3, 4, 6, 8, 16, 32)" in runner_src
    assert "for b in (1, 2, 4, 8, 16, 32, 64, 128)" in runner_src
    assert "apc_restored_seq_indices" in mtp_src
    assert "if b <= 32:" in mtp_src

    # 3. Single-launch T=4096 MIX W8A8 MoE prefill capacity contract
    csrc_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_ascend" / "csrc"
    mix_src = (csrc_dir / "qwen4_mix_kernels.cpp").read_text(encoding="utf-8")
    assert "Q4_MIX_MAX_SLOTS           = 768;" in mix_src
    assert "Q4_MIX_MAX_PER_EXP         = 1024;" in mix_src
    assert "XSC_CACHE_CAP = 4096;" in mix_src
    assert "max_tokens=4096" in runner_src

    # 4. Single-card (world_size=1, n_kv_local>=1, Q4_MAX_NQ>=16) contract
    from xengine_worker.capabilities import lookup_capability

    cap = lookup_capability("ascend", "qwen4_exp")
    assert cap is not None
    assert 1 in cap.supported_world_sizes
    assert cap.supports_apc is True
    assert "world_size not in (1, 2, 4, 8, 16)" in runner_src
    assert "self.n_kv_local = max(1, self.cfg.num_key_value_heads // self.world_size)" in runner_src
    ascend_k_src = (csrc_dir / "qwen4_ascend_kernels.cpp").read_text(encoding="utf-8")
    assert "constexpr int32_t Q4_MAX_NQ = 16;" in ascend_k_src
    assert "float neg_exp_a[64], dt_b[64];" in ascend_k_src
    assert "Q4UbAlloc<bfloat16_t>(ub, 64 * Q4_GDN_D, off)" in ascend_k_src
    assert "self.n_q_per_kv = self.n_q_local // self.n_kv_local" in runner_src
    assert "self.q_kv_sub_buf" in runner_src
    assert "and self.n_kv_local == 1" not in runner_src


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_qwen38_tp1_gdn_nv48_and_qsa_nkv2_npu() -> None:
    """NPU regression test for TP=1 Qwen3.8 geometry: GDN n_v=48 (prefill+decode) and QSA n_kv=2."""
    import torch
    import torch.nn.functional as F
    import torch_npu

    _ = torch_npu
    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        get_qwen4_ascend_ops,
        qwen4_qsa_prefill_dense_fia,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ops = get_qwen4_ascend_ops()
    torch.manual_seed(381)

    # 1. GDN decode recurrence + prefill_prep at n_k=16, n_v=48 (Qwen3.8 TP=1)
    n_k, n_v = 16, 48
    conv_dim = (2 * n_k + n_v) * 128
    proj_dim = conv_dim + n_v * 128 + 2 * n_v
    qkvzba = torch.randn((2, proj_dim), dtype=torch.bfloat16, device=dev) * 0.1
    qkv_conv = torch.randn((2, conv_dim), dtype=torch.bfloat16, device=dev) * 0.1
    ssm = torch.randn((2, n_v, 128, 128), dtype=torch.float32, device=dev) * 0.01
    a_log = torch.zeros((n_v,), dtype=torch.float32, device=dev)
    dt_bias = torch.zeros((n_v,), dtype=torch.bfloat16, device=dev)
    norm_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    out_g = torch.empty((1, n_v, 128), dtype=torch.bfloat16, device=dev)
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    pos = torch.tensor([5], dtype=torch.int32, device=dev)
    ops.gdn_delta_recurrence_gated_norm(
        qkv_conv[:1], qkvzba[:1], ssm, a_log, dt_bias, norm_w, out_g,
        qsl, slots, pos, num_seqs=1, n_k=n_k, n_v=n_v, conv_dim=conv_dim, is_decode=True,
    )
    q_l2 = torch.empty((2, n_k, 128), dtype=torch.bfloat16, device=dev)
    k_l2 = torch.empty((2, n_k, 128), dtype=torch.bfloat16, device=dev)
    v_in = torch.empty((2, n_v, 128), dtype=torch.bfloat16, device=dev)
    beta = torch.empty((2, n_v), dtype=torch.bfloat16, device=dev)
    g_out = torch.empty((2, n_v), dtype=torch.float32, device=dev)
    ops.gdn_prefill_prep(
        qkv_conv, qkvzba, a_log, dt_bias, q_l2, k_l2, v_in, beta, g_out,
        n_k=n_k, n_v=n_v, conv_dim=conv_dim,
    )
    torch.npu.synchronize()
    assert torch.isfinite(out_g).all().item(), "GDN decode n_v=48 produced non-finite values"
    assert torch.isfinite(v_in).all().item() and torch.isfinite(g_out).all().item()

    # 2. QSA prologue + dense FIA vs paged GQA at n_q=24, n_kv=2 (Qwen3.8 TP=1)
    t_rows, n_q, n_kv, hd, blk, n_pages = 32, 24, 2, 256, 16, 4
    qkv_idx = torch.randn((t_rows, n_q * 512 + n_kv * 512 + 5 * 128), dtype=torch.bfloat16, device=dev) * 0.2
    qw = torch.zeros((hd,), dtype=torch.bfloat16, device=dev)
    kw = torch.zeros((hd,), dtype=torch.bfloat16, device=dev)
    iqw = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    ikw = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    cos_sin = torch.randn((64, 64), dtype=torch.float32, device=dev)
    pos_t = torch.arange(t_rows, dtype=torch.int32, device=dev)
    sm_t = torch.arange(t_rows, dtype=torch.int64, device=dev)
    qsl_t = torch.tensor([0, t_rows], dtype=torch.int32, device=dev)
    q_o = torch.empty((t_rows, n_q, hd), dtype=torch.bfloat16, device=dev)
    g_o = torch.empty((t_rows, n_q, hd), dtype=torch.bfloat16, device=dev)
    iq_o = torch.empty((t_rows, 4, 128), dtype=torch.bfloat16, device=dev)
    kc = torch.zeros((n_kv, n_pages, blk, hd), dtype=torch.bfloat16, device=dev)
    vc = torch.zeros((n_kv, n_pages, blk, hd), dtype=torch.bfloat16, device=dev)
    tails = torch.zeros((2, 3, 128), dtype=torch.bfloat16, device=dev)
    ikc = torch.zeros((n_pages, 4, 128), dtype=torch.bfloat16, device=dev)
    ops.qsa_prologue(
        qkv_idx, qw, kw, iqw, ikw, cos_sin, pos_t, sm_t, qsl_t, slots,
        q_o, g_o, iq_o, kc, vc, tails, ikc,
        num_seqs=1, n_q=n_q, n_kv=n_kv, eps=1e-6, is_decode=False,
    )
    bt = torch.arange(n_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    tts = torch.zeros((t_rows,), dtype=torch.int32, device=dev)
    mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1)
    y_fia = qwen4_qsa_prefill_dense_fia(ops, q_o, g_o, kc, vc, bt, [t_rows], [t_rows], mask, num_heads=n_q, sm_scale=0.0625)
    y_gqa = torch.empty_like(q_o)
    ops.qsa_paged_gqa_gated(q_o, g_o, kc, vc, bt, pos_t, tts, y_gqa, sm_scale=0.0625)
    torch.npu.synchronize()
    cos = F.cosine_similarity(y_fia.float().flatten(), y_gqa.float().flatten(), dim=0).item()
    assert cos >= 0.999, f"TP=1 n_kv=2 QSA FIA vs GQA mismatch: cos={cos:.6f}"


def _has_torch_and_safetensors() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("safetensors") is not None
    )


def test_qwen4_ascend_modelslim_and_910b4_contracts(tmp_path: Path) -> None:
    """Ratchet: ModelSlim W8A8_DYNAMIC loader, 910B4-1 SoC resolution, and MTP D=10240 UB cap."""
    from xengine_worker.kernels_ascend.aclrt_runtime import (
        resolve_aot_ops_library,
        resolve_cmake_soc_version,
    )

    # 1. CMake SoC normalization: preserve Ascend910B4-1 when CANN host_config lists it, else strip -1
    cann_new = tmp_path / "cann_new"
    hc_new = cann_new / "aarch64-linux/tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake"
    hc_new.parent.mkdir(parents=True)
    hc_new.write_text("set(ascend910b_list ascend910b4 ascend910b4-1)\n", encoding="utf-8")
    assert resolve_cmake_soc_version("Ascend910B4-1", cann_new) == "Ascend910B4-1"

    cann_old = tmp_path / "cann_old"
    hc_old = cann_old / "aarch64-linux/tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake"
    hc_old.parent.mkdir(parents=True)
    hc_old.write_text("set(ascend910b_list ascend910b4)\n", encoding="utf-8")
    assert resolve_cmake_soc_version("Ascend910B4-1", cann_old) == "Ascend910B4"
    assert resolve_cmake_soc_version("Ascend910B4-1", None) == "Ascend910B4"
    assert resolve_cmake_soc_version("Ascend910_9362", cann_old) == "Ascend910_9362"

    # Prebuilt AOT lookup falls back from Ascend910B4-1 to Ascend910B4
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    base_so = prebuilt / "libxengine_ascend_ops_Ascend910B4_cann9.so"
    base_so.write_bytes(b"stub")
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910B4-1",
            cann_version="9.2.1",
            prebuilt_dir=prebuilt,
        )
        == base_so
    )

    # 2. MTP D=10240 UB budget safety: qwen4_ungrouped_gemma_rmsnorm must stay <= 152 KB UB
    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    ascend_k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    assert "pipe.InitBuffer(ub, 184 * 1024);" not in ascend_k_src
    assert "pipe.InitBuffer(ub, 148 * 1024);" in ascend_k_src

    # 3. ModelSlim index + W8A8_DYNAMIC wiring present in runner, weights module, & vision
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    weights_src = (worker_root / "models" / "_qwen4_ascend_weights.py").read_text(encoding="utf-8")
    vision_src = (worker_root / "multimodal" / "qwen4_vision.py").read_text(encoding="utf-8")
    assert "quant_model_weights.safetensors.index.json" in weights_src
    assert "quant_model_weights.safetensors.index.json" in vision_src
    assert "pack_qwen4_prequant_w8a8_nz" in weights_src
    assert "_load_linear_bf16" in runner_src


@pytest.mark.skipif(not _has_torch_and_safetensors(), reason="PyTorch + safetensors required")
def test_qwen4_ascend_modelslim_w8a8_dynamic_loader_cpu(tmp_path: Path) -> None:
    """Verify ModelSlim W8A8_DYNAMIC backbone loading vs FLOAT MTP loading on CPU."""
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file
    import torch

    from xengine_worker.models.qwen4_ascend import Qwen4AscendStepRunner, _SafetensorReader

    torch.manual_seed(42)
    h, inter, e_loc = 256, 128, 2
    n_q_local, n_kv_local, hd = 1, 1, 16
    q_dim, kv_dim, idx_dim = n_q_local * 2 * hd, n_kv_local * hd, 32

    # Build a synthetic ModelSlim checkpoint: backbone = W8A8_DYNAMIC (int8 + scale), MTP = FLOAT
    tensors: dict[str, torch.Tensor] = {}
    ref_gu: list[torch.Tensor] = []
    ref_dn: list[torch.Tensor] = []

    def _add_w8a8(key_prefix: str, w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
        q_i8 = torch.round(w_f32 / sc).clamp(-127.0, 127.0).to(torch.int8)
        tensors[f"{key_prefix}.weight"] = q_i8
        tensors[f"{key_prefix}.weight_scale"] = sc.to(torch.float32)
        tensors[f"{key_prefix}.weight_offset"] = torch.zeros_like(sc, dtype=torch.float32)
        return q_i8, sc.squeeze(-1)

    for pfx, is_w8a8 in (("model.language_model.layers.3.", True), ("mtp.layers.0.", False)):
        tensors[f"{pfx}mlp.gate.weight"] = torch.randn((4, h), dtype=torch.float32)
        tensors[f"{pfx}mlp.shared_expert_gate.weight"] = torch.randn((1, h), dtype=torch.float32)
        tensors[f"{pfx}mlp.shared_expert.gate_proj.weight"] = torch.randn((32, h), dtype=torch.float32)
        tensors[f"{pfx}mlp.shared_expert.up_proj.weight"] = torch.randn((32, h), dtype=torch.float32)
        tensors[f"{pfx}mlp.shared_expert.down_proj.weight"] = torch.randn((h, 32), dtype=torch.float32)
        for e in range(e_loc):
            wg = torch.randn((inter, h), dtype=torch.float32) * 0.05
            wu = torch.randn((inter, h), dtype=torch.float32) * 0.05
            wd = torch.randn((h, inter), dtype=torch.float32) * 0.05
            if is_w8a8:
                qg, sg = _add_w8a8(f"{pfx}mlp.experts.{e}.gate_proj", wg)
                qu, su = _add_w8a8(f"{pfx}mlp.experts.{e}.up_proj", wu)
                qd, sd = _add_w8a8(f"{pfx}mlp.experts.{e}.down_proj", wd)
                ref_gu.append(torch.cat([qg.float() * sg[:, None], qu.float() * su[:, None]], dim=0))
                ref_dn.append(qd.float() * sd[:, None])
            else:
                tensors[f"{pfx}mlp.experts.{e}.gate_proj.weight"] = wg
                tensors[f"{pfx}mlp.experts.{e}.up_proj.weight"] = wu
                tensors[f"{pfx}mlp.experts.{e}.down_proj.weight"] = wd

        wq_f = torch.randn((q_dim, h), dtype=torch.float32) * 0.05
        wk_f = torch.randn((kv_dim, h), dtype=torch.float32) * 0.05
        wv_f = torch.randn((kv_dim, h), dtype=torch.float32) * 0.05
        wi_f = torch.randn((idx_dim, h), dtype=torch.float32) * 0.05
        wo_f = torch.randn((h, n_q_local * hd), dtype=torch.float32) * 0.05
        if is_w8a8:
            _add_w8a8(f"{pfx}self_attn.q_proj", wq_f)
            _add_w8a8(f"{pfx}self_attn.k_proj", wk_f)
            _add_w8a8(f"{pfx}self_attn.v_proj", wv_f)
            _add_w8a8(f"{pfx}self_attn.indexer.index_qk_proj", wi_f)
            _add_w8a8(f"{pfx}self_attn.o_proj", wo_f)
        else:
            tensors[f"{pfx}self_attn.q_proj.weight"] = wq_f
            tensors[f"{pfx}self_attn.k_proj.weight"] = wk_f
            tensors[f"{pfx}self_attn.v_proj.weight"] = wv_f
            tensors[f"{pfx}self_attn.indexer.index_qk_proj.weight"] = wi_f
            tensors[f"{pfx}self_attn.o_proj.weight"] = wo_f
        tensors[f"{pfx}self_attn.q_norm.weight"] = torch.zeros((hd,), dtype=torch.float32)
        tensors[f"{pfx}self_attn.k_norm.weight"] = torch.zeros((hd,), dtype=torch.float32)
        tensors[f"{pfx}self_attn.indexer.q_layernorm.weight"] = torch.zeros((16,), dtype=torch.float32)
        tensors[f"{pfx}self_attn.indexer.k_layernorm.weight"] = torch.zeros((16,), dtype=torch.float32)

    shard_name = "quant_model_weights-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in tensors}}),
        encoding="utf-8",
    )

    rd = _SafetensorReader(tmp_path)
    dummy = SimpleNamespace(
        _reader=rd,
        device=torch.device("cpu"),
        use_nz_weights=False,
        rank=0,
        sh_inter_local=32,
        e_lo=0,
        e_hi=e_loc,
        use_mix_w8a8_moe=True,
        use_hybrid_w8a8_gmm_prefill=False,
        use_w8a8_gmm_moe=False,
        n_q_local=n_q_local,
        n_kv_local=n_kv_local,
        kv_head_idx=0,
        q_out_local_dim=n_q_local * hd,
        cfg=SimpleNamespace(head_dim=hd),
    )
    dummy._load_linear_bf16 = Qwen4AscendStepRunner._load_linear_bf16.__get__(dummy)

    # Backbone W8A8_DYNAMIC MoE: preserves exact checkpoint scales without re-quantizing raw int8
    moe_bb = Qwen4AscendStepRunner._load_moe_weights(dummy, "model.language_model.layers.3.mlp.")
    assert moe_bb.w13_sc is not None and moe_bb.w2_sc is not None
    expected_w13_sc = torch.stack(
        [
            torch.cat(
                [
                    tensors[f"model.language_model.layers.3.mlp.experts.{e}.gate_proj.weight_scale"].reshape(-1),
                    tensors[f"model.language_model.layers.3.mlp.experts.{e}.up_proj.weight_scale"].reshape(-1),
                ],
                dim=0,
            )
            for e in range(e_loc)
        ],
        dim=0,
    )
    assert torch.allclose(moe_bb.w13_sc, expected_w13_sc, atol=0.0, rtol=0.0)

    # Backbone W8A8_DYNAMIC MoE in BF16 fallback: dequantizes accurately (NOT raw int8!)
    dummy.use_mix_w8a8_moe = False
    moe_bf16 = Qwen4AscendStepRunner._load_moe_weights(dummy, "model.language_model.layers.3.mlp.")
    assert moe_bf16.w_experts_gu_t is not None
    assert torch.allclose(
        moe_bf16.w_experts_gu_t.transpose(1, 2).float(),
        torch.stack(ref_gu, dim=0).to(torch.bfloat16).float(),
        atol=1e-4,
    )

    # MTP FLOAT MoE: quantizes from float32 cleanly under use_mix_w8a8_moe
    dummy.use_mix_w8a8_moe = True
    moe_mtp = Qwen4AscendStepRunner._load_moe_weights(dummy, "mtp.layers.0.mlp.")
    assert moe_mtp.w13_nz is not None and moe_mtp.w13_sc is not None
    assert float(moe_mtp.w13_sc.max()) < 0.01

    # QSA W8A8_DYNAMIC vs MTP FLOAT
    qsa_bb = Qwen4AscendStepRunner._load_qsa_weights(
        dummy, "model.language_model.layers.3.self_attn.", qsa_idx=0
    )
    qsa_mtp = Qwen4AscendStepRunner._load_qsa_weights(
        dummy, "mtp.layers.0.self_attn.", qsa_idx=0
    )
    # Backbone q_proj max abs must reflect real float scale (~0.15), NOT raw int8 (~127)
    assert float(qsa_bb.w_qkv_idx_t.float().abs().max()) < 1.0
    assert float(qsa_bb.w_o_t.float().abs().max()) < 1.0
    assert float(qsa_mtp.w_qkv_idx_t.float().abs().max()) < 1.0
    rd.close()


def test_qwen4_ascend_mtp_tail_graph_policy() -> None:
    """Verify post-prefill MTP tail-graph regime classification and bucket selection."""
    from xengine_worker.models._qwen4_common import (
        classify_qwen4_mtp_tail_regime,
        select_qwen4_mtp_tail_bucket,
    )

    assert (
        classify_qwen4_mtp_tail_regime(
            max_last_pos=64, num_draft_tokens=3, max_ctx=32768, indexer_budget=2048
        )
        is False
    )
    assert (
        classify_qwen4_mtp_tail_regime(
            max_last_pos=2809, num_draft_tokens=3, max_ctx=32768, indexer_budget=2048
        )
        is True
    )
    # Crosses indexer_budget + 3 = 2051 mid-tail (pos+2=2051 <= 2051, pos+3=2052 > 2051) -> eager
    assert (
        classify_qwen4_mtp_tail_regime(
            max_last_pos=2049, num_draft_tokens=3, max_ctx=32768, indexer_budget=2048
        )
        is None
    )
    # Exceeds max_ctx or K <= 1 -> eager
    assert (
        classify_qwen4_mtp_tail_regime(
            max_last_pos=32765, num_draft_tokens=3, max_ctx=32768, indexer_budget=2048
        )
        is None
    )
    assert (
        classify_qwen4_mtp_tail_regime(
            max_last_pos=64, num_draft_tokens=1, max_ctx=32768, indexer_budget=2048
        )
        is None
    )
    assert (
        classify_qwen4_mtp_tail_regime(
            max_last_pos=2049,
            num_draft_tokens=3,
            max_ctx=32768,
            indexer_budget=2048,
            disable_sparse_indexer=True,
        )
        is False
    )

    captured = {1: object(), 2: object(), 4: object(), 8: object()}
    assert (
        select_qwen4_mtp_tail_bucket(
            num_active=1,
            max_last_pos=64,
            num_draft_tokens=3,
            max_ctx=32768,
            captured_buckets=captured,
        )
        == 1
    )
    assert (
        select_qwen4_mtp_tail_bucket(
            num_active=3,
            max_last_pos=64,
            num_draft_tokens=3,
            max_ctx=32768,
            captured_buckets=captured,
        )
        == 4
    )
    assert (
        select_qwen4_mtp_tail_bucket(
            num_active=8,
            max_last_pos=2809,
            num_draft_tokens=3,
            max_ctx=32768,
            captured_buckets=captured,
        )
        == 8
    )
    assert (
        select_qwen4_mtp_tail_bucket(
            num_active=9,
            max_last_pos=64,
            num_draft_tokens=3,
            max_ctx=32768,
            captured_buckets=captured,
        )
        == 0
    )

    mtp_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "models"
        / "qwen4_mtp_ascend.py"
    ).read_text(encoding="utf-8")
    assert "self.mtp_tail_graphs" in mtp_src
    assert "self.longctx_mtp_tail_graphs" in mtp_src
    assert "classify_qwen4_mtp_tail_regime(" in mtp_src
    assert "select_qwen4_mtp_tail_bucket(" in mtp_src


def test_qwen4_ascend_fused_verify_mtp_policy_and_contracts() -> None:
    """Verify zero-sync device-side verify+rollback+MTP regime policy and kernel contracts."""
    from xengine_worker.models._qwen4_common import (
        QWEN4_FUSED_VERIFY_MAX_MTP_K,
        classify_qwen4_fused_verify_mtp_regime,
    )

    assert QWEN4_FUSED_VERIFY_MAX_MTP_K == 4

    tiers = (8192, 32768)
    # Short context (entire acceptance range below indexer_budget + 3 = 2051)
    assert classify_qwen4_fused_verify_mtp_regime(
        min_pos=0,
        min_last_pos=64,
        max_last_pos_ub=67,
        num_draft_tokens=3,
        max_ctx=32768,
        indexer_budget=2048,
        longctx_tiers=tiers,
    ) == (False, 0)

    # Long context within same tier
    assert classify_qwen4_fused_verify_mtp_regime(
        min_pos=2800,
        min_last_pos=2809,
        max_last_pos_ub=2812,
        num_draft_tokens=3,
        max_ctx=32768,
        indexer_budget=2048,
        longctx_tiers=tiers,
    ) == (True, 8192)

    # Straddles sparse-indexer threshold (2048+3=2051): min=2047+3=2050<=2051, max=2050+3=2053>2051
    assert (
        classify_qwen4_fused_verify_mtp_regime(
            min_pos=2047,
            min_last_pos=2047,
            max_last_pos_ub=2050,
            num_draft_tokens=3,
            max_ctx=32768,
            indexer_budget=2048,
            longctx_tiers=tiers,
        )
        is None
    )

    # Straddles longctx tier boundary 8192: min+4=8191<=8192, max+4=8194>8192
    assert (
        classify_qwen4_fused_verify_mtp_regime(
            min_pos=8187,
            min_last_pos=8187,
            max_last_pos_ub=8190,
            num_draft_tokens=3,
            max_ctx=32768,
            indexer_budget=2048,
            longctx_tiers=tiers,
        )
        is None
    )

    # Exceeds max_ctx or negative pos or K <= 0 -> CPU fallback
    assert (
        classify_qwen4_fused_verify_mtp_regime(
            min_pos=32762,
            min_last_pos=32762,
            max_last_pos_ub=32765,
            num_draft_tokens=3,
            max_ctx=32768,
            indexer_budget=2048,
            longctx_tiers=tiers,
        )
        is None
    )
    assert (
        classify_qwen4_fused_verify_mtp_regime(
            min_pos=-1,
            min_last_pos=10,
            max_last_pos_ub=13,
            num_draft_tokens=3,
            max_ctx=32768,
            indexer_budget=2048,
            longctx_tiers=tiers,
        )
        is None
    )
    assert classify_qwen4_fused_verify_mtp_regime(
        min_pos=2047,
        min_last_pos=2047,
        max_last_pos_ub=2050,
        num_draft_tokens=3,
        max_ctx=32768,
        indexer_budget=2048,
        disable_sparse_indexer=True,
        longctx_tiers=tiers,
    ) == (False, 0)

    root = Path(__file__).resolve().parents[1] / "xengine_worker"
    kernel_src = (
        root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    ops_src = (root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    # K=4 aligns with the 4-slot rollback buffer; K>4 must fall back to CPU path
    assert classify_qwen4_fused_verify_mtp_regime(
        min_pos=0,
        min_last_pos=64,
        max_last_pos_ub=68,
        num_draft_tokens=4,
        max_ctx=32768,
        indexer_budget=2048,
        longctx_tiers=tiers,
    ) == (False, 0)
    assert (
        classify_qwen4_fused_verify_mtp_regime(
            min_pos=0,
            min_last_pos=64,
            max_last_pos_ub=69,
            num_draft_tokens=5,
            max_ctx=32768,
            indexer_budget=2048,
            longctx_tiers=tiers,
        )
        is None
    )

    assert "qwen4_stage_verify_rollback_mtp" in kernel_src
    assert "if (dst_slot < 0 || src_slot < 0)" in kernel_src
    assert "xengine_launch_qwen4_stage_verify_rollback_mtp" in bridge_src
    assert "def stage_verify_rollback_mtp(" in ops_src
    assert "classify_qwen4_fused_verify_mtp_regime(" in runner_src
    assert "mtp_k <= QWEN4_FUSED_VERIFY_MAX_MTP_K" in runner_src
    assert "mtp_k <= 7" not in runner_src
    assert "self.ops.stage_verify_rollback_mtp(" in runner_src
    assert "step.fused_verify_mtp_num_seqs > 0" in runner_src


def test_qwen4_ascend_prefill_graph_policy_and_contracts() -> None:
    """Verify Qwen4 Ascend short/long-context prefill NPUGraph bucket selection and contracts."""
    from xengine_worker.models._qwen4_common import (
        QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS,
        QWEN4_PREFILL_GRAPH_BUCKETS,
        select_qwen4_longctx_prefill_bucket,
        select_qwen4_prefill_bucket,
    )

    short_caps = {k: object() for k in QWEN4_PREFILL_GRAPH_BUCKETS}
    assert select_qwen4_prefill_bucket(46, 1, short_caps) == (64, 1)
    assert select_qwen4_prefill_bucket(64, 1, short_caps) == (64, 1)
    assert select_qwen4_prefill_bucket(100, 1, short_caps) == (128, 2)
    assert select_qwen4_prefill_bucket(127, 1, short_caps) == (128, 2)
    # 128 tokens across 1 seq cannot fit (128, 2) because padded seq needs +1 row -> promotes to (208, 4)
    assert select_qwen4_prefill_bucket(128, 1, short_caps) == (208, 4)
    assert select_qwen4_prefill_bucket(198, 4, short_caps) == (208, 4)
    assert select_qwen4_prefill_bucket(216, 4, short_caps) == (256, 4)
    assert select_qwen4_prefill_bucket(256, 4, short_caps) == (256, 4)
    assert select_qwen4_prefill_bucket(396, 8, short_caps) == (416, 8)
    assert select_qwen4_prefill_bucket(432, 8, short_caps) == (512, 8)
    assert select_qwen4_prefill_bucket(512, 8, short_caps) == (512, 8)
    assert select_qwen4_prefill_bucket(513, 8, short_caps) is None
    assert select_qwen4_prefill_bucket(100, 9, short_caps) is None
    assert select_qwen4_prefill_bucket(0, 1, short_caps) is None
    assert select_qwen4_prefill_bucket(46, 0, short_caps) is None

    lc_caps = {
        (tier, rows_b, seq_b): object()
        for tier in (8192, 32768)
        for rows_b, seq_b in QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS
    }
    assert select_qwen4_longctx_prefill_bucket(122, 1, 8192, lc_caps) == (8192, 128, 1)
    assert select_qwen4_longctx_prefill_bucket(128, 1, 8192, lc_caps) == (8192, 128, 1)
    assert select_qwen4_longctx_prefill_bucket(150, 1, 8192, lc_caps) == (8192, 256, 1)
    assert select_qwen4_longctx_prefill_bucket(257, 1, 8192, lc_caps) is None
    assert select_qwen4_longctx_prefill_bucket(64, 2, 8192, lc_caps) is None
    assert select_qwen4_longctx_prefill_bucket(64, 1, 0, lc_caps) is None

    from xengine_worker.models._qwen4_common import classify_qwen4_fused_prefill_mtp_regime

    assert classify_qwen4_fused_prefill_mtp_regime(
        min_pos=0, max_last_pos=57, num_draft_tokens=3, max_ctx=32768, is_longctx=False
    ) == (False, 0)
    # Crosses sparse-indexer threshold during tail steps -> fallback to CPU draft()
    assert (
        classify_qwen4_fused_prefill_mtp_regime(
            min_pos=0, max_last_pos=2049, num_draft_tokens=3, max_ctx=32768, is_longctx=False
        )
        is None
    )
    # Warm long-ctx suffix cleanly inside tier=8192
    assert classify_qwen4_fused_prefill_mtp_regime(
        min_pos=2688,
        max_last_pos=2809,
        num_draft_tokens=3,
        max_ctx=32768,
        is_longctx=True,
        lc_tier=8192,
    ) == (True, 8192)
    # Long-ctx suffix straddling sparse threshold (min_pos < 2052) or exceeding tier -> fallback
    assert (
        classify_qwen4_fused_prefill_mtp_regime(
            min_pos=2000,
            max_last_pos=2100,
            num_draft_tokens=3,
            max_ctx=32768,
            is_longctx=True,
            lc_tier=8192,
        )
        is None
    )
    assert (
        classify_qwen4_fused_prefill_mtp_regime(
            min_pos=8000,
            max_last_pos=8190,
            num_draft_tokens=3,
            max_ctx=32768,
            is_longctx=True,
            lc_tier=8192,
        )
        is None
    )
    assert (
        classify_qwen4_fused_prefill_mtp_regime(
            min_pos=32700,
            max_last_pos=32765,
            num_draft_tokens=3,
            max_ctx=32768,
            is_longctx=True,
            lc_tier=32768,
        )
        is None
    )

    runner_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "models"
        / "qwen4_ascend.py"
    ).read_text(encoding="utf-8")
    mtp_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "models"
        / "qwen4_mtp_ascend.py"
    ).read_text(encoding="utf-8")
    assert "def _capture_prefill_graphs(" in runner_src
    assert "select_qwen4_prefill_bucket(" in runner_src
    assert "select_qwen4_longctx_prefill_bucket(" in runner_src
    assert "classify_qwen4_fused_prefill_mtp_regime(" in runner_src
    assert 'reg.register_stage("prefill", [self.prefill_graphs])' in runner_src
    assert 'reg.register_stage("longctx_prefill", [self.longctx_prefill_graphs])' in runner_src
    assert "mtp_prefill_full_graphs" in mtp_src
    assert "longctx_mtp_prefill_full_graphs" in mtp_src
    assert "mtp_prefill_full_graphs" in runner_src
    assert "longctx_mtp_prefill_full_graphs" in runner_src


def test_qwen4_mtp_contig_kv_cap_blocks_short_graph_truncation() -> None:
    """When sparse indexer is disabled and contiguous-KV FIA caps short graphs (~2080 tokens),
    4K/8K/32K requests must fall back to eager instead of replaying a truncated short MTP graph.
    """
    from xengine_worker.models._qwen4_common import (
        classify_qwen4_fused_prefill_mtp_regime,
        classify_qwen4_fused_verify_mtp_regime,
        classify_qwen4_mtp_tail_regime,
        select_qwen4_mtp_full_bucket,
    )

    cap = 2080
    buckets = {1: object(), 8: object(), 32: object()}

    # Boundary: max_last_pos + k == cap (2077 + 3 == 2080) fits cleanly without truncation
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=1,
            max_m=4,
            max_last_pos=2077,
            num_draft_tokens=3,
            max_ctx=32768,
            captured_buckets=buckets,
            short_kv_cap=cap,
        )
        == 1
    )
    assert (
        classify_qwen4_mtp_tail_regime(
            max_last_pos=2077,
            num_draft_tokens=3,
            max_ctx=32768,
            disable_sparse_indexer=True,
            short_kv_cap=cap,
        )
        is False
    )
    assert classify_qwen4_fused_verify_mtp_regime(
        min_pos=2074,
        min_last_pos=2074,
        max_last_pos_ub=2077,
        num_draft_tokens=3,
        max_ctx=32768,
        disable_sparse_indexer=True,
        short_kv_cap=cap,
    ) == (False, 0)
    assert classify_qwen4_fused_prefill_mtp_regime(
        min_pos=0,
        max_last_pos=2077,
        num_draft_tokens=3,
        max_ctx=32768,
        is_longctx=False,
        disable_sparse_indexer=True,
        short_kv_cap=cap,
    ) == (False, 0)

    # Exceeding cap (2078+3=2081, plus 4K / 8K / 32K contexts) MUST fall back to eager/CPU
    for pos, ctx in ((2078, 4096), (3900, 4096), (7800, 8192), (31000, 32768)):
        assert (
            select_qwen4_mtp_full_bucket(
                num_active=1,
                max_m=4,
                max_last_pos=pos,
                num_draft_tokens=3,
                max_ctx=ctx,
                captured_buckets=buckets,
                short_kv_cap=cap,
            )
            == 0
        )
        assert (
            classify_qwen4_mtp_tail_regime(
                max_last_pos=pos,
                num_draft_tokens=3,
                max_ctx=ctx,
                disable_sparse_indexer=True,
                short_kv_cap=cap,
            )
            is None
        )
        assert (
            classify_qwen4_fused_verify_mtp_regime(
                min_pos=pos - 3,
                min_last_pos=pos - 3,
                max_last_pos_ub=pos,
                num_draft_tokens=3,
                max_ctx=ctx,
                disable_sparse_indexer=True,
                short_kv_cap=cap,
            )
            is None
        )
        assert (
            classify_qwen4_fused_prefill_mtp_regime(
                min_pos=0,
                max_last_pos=pos,
                num_draft_tokens=3,
                max_ctx=ctx,
                is_longctx=False,
                disable_sparse_indexer=True,
                short_kv_cap=cap,
            )
            is None
        )

    runner_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "models"
        / "qwen4_ascend.py"
    ).read_text(encoding="utf-8")
    mtp_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "models"
        / "qwen4_mtp_ascend.py"
    ).read_text(encoding="utf-8")
    assert "short_kv_cap=self._fia_contig_kv_cap if self.use_fia_contig_kv else 0" in runner_src
    assert "short_kv_cap=r._fia_contig_kv_cap if (not full_is_lc and r.use_fia_contig_kv) else 0" in mtp_src
    assert "short_kv_cap=r._fia_contig_kv_cap if r.use_fia_contig_kv else 0" in mtp_src


def test_qwen4_ascend_gdn_splitv_policy_and_contracts() -> None:
    """Verify Dv-split GDN selection policy and Ascend C/Python wiring contracts."""
    from xengine_worker.models._qwen4_common import choose_qwen4_gdn_v_splits

    # TP8 Qwen3.8-Flash-Next (n_v=6, aiv_cores=40): single-wave split only
    assert choose_qwen4_gdn_v_splits(1, 6, 40) == 4
    assert choose_qwen4_gdn_v_splits(2, 6, 40) == 2
    assert choose_qwen4_gdn_v_splits(3, 6, 40) == 2
    assert choose_qwen4_gdn_v_splits(4, 6, 40) == 1
    assert choose_qwen4_gdn_v_splits(6, 6, 40) == 1
    assert choose_qwen4_gdn_v_splits(8, 6, 40) == 1
    assert choose_qwen4_gdn_v_splits(8, 6, 40, rows=32) == 1
    assert choose_qwen4_gdn_v_splits(8, 6, 40, rows=512) == 2
    assert choose_qwen4_gdn_v_splits(4, 6, 40, rows=256) == 1
    assert choose_qwen4_gdn_v_splits(16, 6, 40) == 1
    assert choose_qwen4_gdn_v_splits(32, 6, 40) == 1
    # Small n_v=4, B=1 -> 4 * 8 = 32 <= 40 -> vs=8
    assert choose_qwen4_gdn_v_splits(1, 4, 40) == 8
    # Guardrails: invalid args or n_v > 32 fall back to 1
    assert choose_qwen4_gdn_v_splits(0, 6, 40) == 1
    assert choose_qwen4_gdn_v_splits(1, 0, 40) == 1
    assert choose_qwen4_gdn_v_splits(1, 48, 40) == 1
    assert choose_qwen4_gdn_v_splits(1, 6, 1) == 1

    root = Path(__file__).resolve().parents[1] / "xengine_worker"
    mix_kernel_src = (
        root / "kernels_ascend" / "csrc" / "qwen4_mix_kernels.cpp"
    ).read_text(encoding="utf-8")
    aiv_kernel_src = (
        root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (
        root / "kernels_ascend" / "csrc" / "torch_bridge.cpp"
    ).read_text(encoding="utf-8")
    ops_src = (root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    # Ratchet: splitv kernel uses SyncAll<true>() so it must stay in the MIX TU, not AIV-only TU
    assert "qwen4_gdn_delta_recurrence_splitv_gated_norm" in mix_kernel_src
    assert "qwen4_gdn_delta_recurrence_splitv_gated_norm" not in aiv_kernel_src
    assert "xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm" in bridge_src
    assert "has_gdn_delta_recurrence_splitv" in ops_src
    assert "choose_qwen4_gdn_v_splits(" in runner_src


def test_qwen4_adaptive_mtp_dual_width_and_warm_replay_contract() -> None:
    from xengine_worker.models._qwen4_common import (
        QWEN4_VERIFY_GRAPH_BUCKETS,
        resolve_qwen4_effective_mtp_k,
        select_qwen4_verify_graph_plan,
    )

    assert 3 in QWEN4_VERIFY_GRAPH_BUCKETS
    assert 6 in QWEN4_VERIFY_GRAPH_BUCKETS

    # Adaptive K=4 (B<4) / K=3 (B>=4) matches Rust SpeculativeConfig::effective_num_tokens
    assert resolve_qwen4_effective_mtp_k(1, 4, 4, 3) == 4
    assert resolve_qwen4_effective_mtp_k(2, 4, 4, 3) == 4
    assert resolve_qwen4_effective_mtp_k(3, 4, 4, 3) == 4
    assert resolve_qwen4_effective_mtp_k(4, 4, 4, 3) == 3
    assert resolve_qwen4_effective_mtp_k(8, 4, 4, 3) == 3
    # Disabled or invalid high-batch overrides preserve base K
    assert resolve_qwen4_effective_mtp_k(8, 4, 0, 0) == 4
    assert resolve_qwen4_effective_mtp_k(8, 3, 4, 3) == 3
    assert resolve_qwen4_effective_mtp_k(1, 0, 4, 3) == 0

    low_graphs = {b: object() for b in (1, 2, 3)}
    high_graphs = {b: object() for b in (1, 2, 3, 4, 6, 8, 12, 16)}
    # Low-batch K=4 verify uses width=5
    assert (
        select_qwen4_verify_graph_plan(
            [5], 1, low_width=5, low_graphs=low_graphs, high_width=4, high_graphs=high_graphs
        )
        == (5, 1)
    )
    assert (
        select_qwen4_verify_graph_plan(
            [5, 5, 5],
            3,
            low_width=5,
            low_graphs=low_graphs,
            high_width=4,
            high_graphs=high_graphs,
        )
        == (5, 3)
    )
    # High-batch K=3 verify uses tighter width=4 and fine-grained B=6 bucket
    assert (
        select_qwen4_verify_graph_plan(
            [4, 4, 4, 4],
            4,
            low_width=5,
            low_graphs=low_graphs,
            high_width=4,
            high_graphs=high_graphs,
        )
        == (4, 4)
    )
    assert (
        select_qwen4_verify_graph_plan(
            [4] * 6,
            6,
            low_width=5,
            low_graphs=low_graphs,
            high_width=4,
            high_graphs=high_graphs,
        )
        == (4, 6)
    )
    # Batch-dropoff transition (B=4 -> B=2 carrying 3 drafts -> q_len=4) stays on width=4 graph
    assert (
        select_qwen4_verify_graph_plan(
            [4, 4],
            2,
            low_width=5,
            low_graphs=low_graphs,
            high_width=4,
            high_graphs=high_graphs,
        )
        == (4, 2)
    )
    # Exceeding low_graphs buckets at width=5 falls back cleanly to eager (0, 0)
    assert (
        select_qwen4_verify_graph_plan(
            [5, 5, 5, 5],
            4,
            low_width=5,
            low_graphs=low_graphs,
            high_width=4,
            high_graphs=high_graphs,
        )
        == (0, 0)
    )

    root = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    runner_src = (root / "qwen4_ascend.py").read_text(encoding="utf-8")
    mtp_src = (root / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")

    assert "self.verify_graphs_high_batch" in runner_src
    assert "self.longctx_verify_graphs_high_batch" in runner_src
    assert "fused_verify_mtp_k" in runner_src
    assert "select_qwen4_verify_graph_plan(" in runner_src
    assert "resolve_qwen4_effective_mtp_k(" in runner_src
    assert "self.mtp_full_graphs_high_batch" in mtp_src
    assert "self.mtp_tail_graphs_high_batch" in mtp_src
    assert "resolve_qwen4_effective_mtp_k(" in mtp_src
    assert "g_pf.replay()" in runner_src
    assert "g_lcp.replay()" in runner_src
    assert "g_short.replay()" in mtp_src


def test_qwen4_p2p_ar_hc_fusion_policy_and_contracts() -> None:
    from xengine_worker.models._qwen4_common import select_qwen4_p2p_ar_mode

    # Atlas A2 (910B): P2P wins on small decode/verify payloads, HCCL ring wins on larger ones
    for rows in (1, 4, 8):
        assert (
            select_qwen4_p2p_ar_mode(rows, 2560, 8, p2p_enabled=True, is_atlas_a2=True, is_moe=False)
            == "p2p"
        )
    for rows in (16, 32, 64, 128, 208, 416):
        assert (
            select_qwen4_p2p_ar_mode(rows, 2560, 8, p2p_enabled=True, is_atlas_a2=True, is_moe=False)
            == "hccl"
        )
    # Atlas A2 fused MoE Stage 5b wins up through T=32 (1280 KiB), HCCL wins at T>=64
    for rows in (1, 4, 16, 32):
        assert (
            select_qwen4_p2p_ar_mode(rows, 2560, 8, p2p_enabled=True, is_atlas_a2=True, is_moe=True)
            == "p2p"
        )
    for rows in (64, 128, 208, 416):
        assert (
            select_qwen4_p2p_ar_mode(rows, 2560, 8, p2p_enabled=True, is_atlas_a2=True, is_moe=True)
            == "hccl"
        )
    # Atlas A3 (910C) keeps full 8 MiB P2P slot
    assert (
        select_qwen4_p2p_ar_mode(128, 2560, 8, p2p_enabled=True, is_atlas_a2=False, is_moe=False)
        == "p2p"
    )
    assert (
        select_qwen4_p2p_ar_mode(208, 2560, 8, p2p_enabled=True, is_atlas_a2=False, is_moe=False)
        == "hccl"
    )
    # Ascend 950 (CCU_SCHED) uses P2P up through 192 KiB total (T<=12 @ TP4/H=2048), HCCL above
    for rows in (1, 4, 8, 12):
        assert (
            select_qwen4_p2p_ar_mode(
                rows, 2048, 4, p2p_enabled=True, is_ascend_950=True, is_moe=False
            )
            == "p2p"
        )
        assert (
            select_qwen4_p2p_ar_mode(
                rows, 2048, 4, p2p_enabled=True, is_ascend_950=True, is_moe=True
            )
            == "p2p"
        )
    for rows in (16, 24, 32, 48, 64, 128, 256):
        assert (
            select_qwen4_p2p_ar_mode(
                rows, 2048, 4, p2p_enabled=True, is_ascend_950=True, is_moe=False
            )
            == "hccl"
        )
        assert (
            select_qwen4_p2p_ar_mode(
                rows, 2048, 4, p2p_enabled=True, is_ascend_950=True, is_moe=True
            )
            == "hccl"
        )
    # Disabled P2P, world_size=1, or unaligned H falls back to HCCL
    assert (
        select_qwen4_p2p_ar_mode(4, 2560, 8, p2p_enabled=False, is_atlas_a2=True, is_moe=False)
        == "hccl"
    )
    assert (
        select_qwen4_p2p_ar_mode(4, 2560, 1, p2p_enabled=True, is_atlas_a2=True, is_moe=False)
        == "hccl"
    )
    assert (
        select_qwen4_p2p_ar_mode(4, 2500, 8, p2p_enabled=True, is_atlas_a2=True, is_moe=False)
        == "hccl"
    )

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    mtp_src = (worker_root / "models" / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")

    assert "ops.p2p_ar_hc_combine_rmsnorm(" in runner_src
    assert "fuse_hyper=hyper_cur if can_fuse_moe_hc else None" in runner_src
    assert "ops.p2p_ar_hc_combine_rmsnorm(" in mtp_src
    assert "fuse_hyper=hyper," in mtp_src
    assert "xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm" in ops_src


def test_qwen4_packed_step_io_layout_and_contracts() -> None:
    from xengine_worker.models._qwen4_common import (
        QWEN4_PACKED_D2H_MAX_K,
        QWEN4_PACKED_D2H_MAX_ROWS,
        QWEN4_PACKED_D2H_MAX_SEQS,
        QWEN4_PACKED_H2D_MAX_PAGES,
        QWEN4_PACKED_H2D_MAX_ROWS,
        QWEN4_PACKED_H2D_MAX_SEQS,
        compute_qwen4_d2h_pack_len,
        compute_qwen4_h2d_pack_layout,
    )

    # Verify B=1, T=4, ap=12 layout (32-byte aligned off_bt and bt_pack_stride)
    lay = compute_qwen4_h2d_pack_layout(
        total_tokens=4, copy_rows=4, num_seqs=1, copy_seqs=1, active_pages=12
    )
    assert lay is not None
    off_tok, off_pos, off_rs, off_qsl, off_sr, off_bt, bt_stride, total_i32 = lay
    assert (off_tok, off_pos, off_rs, off_qsl, off_sr) == (0, 4, 8, 9, 11)
    assert off_bt == 16 and (off_bt & 7) == 0
    assert bt_stride == 16 and (bt_stride & 7) == 0
    assert total_i32 == 32

    # Prefill with sample_rows + padding
    lay_pf = compute_qwen4_h2d_pack_layout(
        total_tokens=396,
        copy_rows=416,
        num_seqs=8,
        copy_seqs=8,
        active_pages=6,
        num_sample_pack=8,
    )
    assert lay_pf is not None
    assert lay_pf[4] == 396 * 2 + 8 + 9
    assert (lay_pf[5] & 7) == 0 and (lay_pf[6] & 7) == 0 and lay_pf[6] == 8

    # Decode with device tokens skips token section and qsl
    lay_dec = compute_qwen4_h2d_pack_layout(
        total_tokens=4,
        copy_rows=4,
        num_seqs=4,
        copy_seqs=4,
        active_pages=10,
        use_dev_tok=True,
        has_qsl=False,
    )
    assert lay_dec is not None
    assert lay_dec[1] == 0 and lay_dec[2] == 4 and lay_dec[3] == 8 and lay_dec[5] == 8

    # Exceeding kernel UB caps falls back cleanly to None
    assert (
        compute_qwen4_h2d_pack_layout(
            total_tokens=QWEN4_PACKED_H2D_MAX_ROWS + 1,
            copy_rows=QWEN4_PACKED_H2D_MAX_ROWS + 1,
            num_seqs=1,
            copy_seqs=1,
            active_pages=8,
        )
        is None
    )
    assert (
        compute_qwen4_h2d_pack_layout(
            total_tokens=16,
            copy_rows=16,
            num_seqs=1,
            copy_seqs=QWEN4_PACKED_H2D_MAX_SEQS + 1,
            active_pages=8,
        )
        is None
    )
    assert (
        compute_qwen4_h2d_pack_layout(
            total_tokens=16,
            copy_rows=16,
            num_seqs=1,
            copy_seqs=1,
            active_pages=QWEN4_PACKED_H2D_MAX_PAGES + 1,
        )
        is None
    )

    assert compute_qwen4_d2h_pack_len(num_out=32, num_seqs=8, k_draft=3) == 88
    assert (
        compute_qwen4_d2h_pack_len(num_out=QWEN4_PACKED_D2H_MAX_ROWS + 1, num_seqs=1, k_draft=3)
        is None
    )
    assert (
        compute_qwen4_d2h_pack_len(num_out=4, num_seqs=QWEN4_PACKED_D2H_MAX_SEQS + 1, k_draft=3)
        is None
    )
    assert (
        compute_qwen4_d2h_pack_len(num_out=4, num_seqs=1, k_draft=QWEN4_PACKED_D2H_MAX_K + 1)
        is None
    )

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    assert "self.ops.unpack_step_inputs(" in runner_src
    assert "self.ops.stage_prefill_mtp(" in runner_src
    assert "self.ops.pack_step_outputs(" in runner_src
    assert "self._use_event_timing = bool(self.runtime_config.step_trace_path)" in runner_src
    assert "xengine_launch_qwen4_unpack_step_inputs" in ops_src
    assert "xengine_launch_qwen4_stage_prefill_mtp" in ops_src
    assert "xengine_launch_qwen4_pack_step_outputs" in ops_src


def test_qwen4_ascend_prefill_hc_and_apc_gdn_graph_contract() -> None:
    """Ratchet: prefill-only HC T>=64 dispatch guard and multi-segment APC GDN graph planner."""
    from pathlib import Path

    from xengine_worker.models._qwen4_common import (
        QWEN4_APC_GDN_GRAPH_SEG_COUNTS,
        QWEN4_APC_GDN_NODE_TOKENS,
        QWEN4_HC_PREFILL_MIN_ROWS,
        plan_qwen4_apc_gdn_segment_chunks,
        select_qwen4_hc_prefill_fastpath,
    )

    # Decode/verify shapes (T<=32) must stay on untouched incumbent HC kernels
    assert QWEN4_HC_PREFILL_MIN_ROWS == 64
    for t_dec in (0, 1, 4, 8, 16, 24, 32, 63):
        assert select_qwen4_hc_prefill_fastpath(t_dec) is False
    for t_pf in (64, 128, 208, 256, 352, 416, 512, 2810):
        assert select_qwen4_hc_prefill_fastpath(t_pf) is True

    # 2810-tok cold APC prompt: 21x128 checkpoint segments + 122-tok tail -> 16 + 4 + 1 + eager
    seg_lens = [QWEN4_APC_GDN_NODE_TOKENS] * 21 + [122]
    seg_cids = list(range(21)) + [-1]
    assert plan_qwen4_apc_gdn_segment_chunks(seg_lens, seg_cids) == [
        ("graph", 0, 16),
        ("graph", 16, 4),
        ("graph", 20, 1),
        ("eager", 21, 1),
    ]

    # Single-checkpoint warm suffix (128 + 9) -> 1 graph + 1 eager
    assert plan_qwen4_apc_gdn_segment_chunks([128, 9], [42, -1]) == [
        ("graph", 0, 1),
        ("eager", 1, 1),
    ]

    # Non-checkpoint 128-tok segment or non-128 segment stays eager; subsequent run uses graph
    assert plan_qwen4_apc_gdn_segment_chunks(
        [128, 64, 128, 128, 128, 128, 128], [-1, 1, 2, 3, 4, 5, 6]
    ) == [
        ("eager", 0, 1),
        ("eager", 1, 1),
        ("graph", 2, 4),
        ("graph", 6, 1),
    ]

    # Empty graph_ks falls back cleanly to eager
    assert plan_qwen4_apc_gdn_segment_chunks([128, 128], [0, 1], graph_ks=()) == [
        ("eager", 0, 1),
        ("eager", 1, 1),
    ]
    assert plan_qwen4_apc_gdn_segment_chunks([], []) == []
    with pytest.raises(ValueError):
        plan_qwen4_apc_gdn_segment_chunks([128], [0, 1])

    assert QWEN4_APC_GDN_GRAPH_SEG_COUNTS == (32, 24, 16, 8, 4, 2, 1)

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    bridge_src = (worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    assert "qwen4_grouped_gemma_rmsnorm_prefill" in bridge_src
    assert "qwen4_hc_down_act_prefill" in bridge_src
    assert "qwen4_hc_up_mix_mean_prefill" in bridge_src
    assert "qwen4_hc_combine_and_rmsnorm_prefill" in bridge_src
    assert "if (num_rows >= 64" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy_pack" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy128_prep_schur" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy_pack_2x2_tril" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy_unpack_add" in bridge_src
    assert "class Qwen4ApcGdnGraphCache:" in ops_src
    assert "gdn_wy128_prep_schur" in ops_src
    assert "gdn_wy_unpack_add" in ops_src
    assert "self._apc_gdn_graph_cache" in runner_src
    assert "self._apc_gdn_graph_cache.clear()" in runner_src
    assert "self._apc_gdn_graph_cache.capture(graph_pool=self.graph_pool)" in runner_src

    # Verify Block-16 Schur complement inversion stability on adversarial 128-identical-token A
    import numpy as np

    k_const = np.full((128, 128), 1.0 / np.sqrt(128.0), dtype=np.float32)
    kk = k_const @ k_const.T
    g_cum = np.arange(1, 129, dtype=np.float32) * (-0.001)
    g_diff = np.minimum(g_cum[:, None] - g_cum[None, :], 0.0)
    a_mat = np.tril(kk * np.exp(g_diff) * 0.8, k=-1)
    eye128 = np.eye(128, dtype=np.float32)

    def _inv16(sub: np.ndarray) -> np.ndarray:
        t = np.eye(16, dtype=np.float32)
        for m in range(15):
            for r in range(m + 1, 16):
                t[r] -= sub[r, m] * t[m]
        return t

    t16 = [_inv16(a_mat[b * 16 : (b + 1) * 16, b * 16 : (b + 1) * 16]) for b in range(8)]
    t32 = []
    for i in range(4):
        l0, l1 = t16[2 * i], t16[2 * i + 1]
        b_off = a_mat[(2 * i + 1) * 16 : (2 * i + 2) * 16, 2 * i * 16 : (2 * i + 1) * 16]
        m32 = np.zeros((32, 32), dtype=np.float32)
        m32[:16, :16] = l0
        m32[16:, 16:] = l1
        m32[16:, :16] = -l1 @ (b_off @ l0)
        t32.append(m32)
    t64 = []
    for i in range(2):
        l0, l1 = t32[2 * i], t32[2 * i + 1]
        b_off = a_mat[(2 * i + 1) * 32 : (2 * i + 2) * 32, 2 * i * 32 : (2 * i + 1) * 32]
        m64 = np.zeros((64, 64), dtype=np.float32)
        m64[:32, :32] = l0
        m64[32:, 32:] = l1
        m64[32:, :32] = -l1 @ (b_off @ l0)
        t64.append(m64)
    b64 = a_mat[64:128, 0:64]
    t128 = np.zeros((128, 128), dtype=np.float32)
    t128[:64, :64] = t64[0]
    t128[64:, 64:] = t64[1]
    t128[64:, :64] = -t64[1] @ (b64 @ t64[0])
    residual = float(np.max(np.abs((eye128 + a_mat) @ t128 - eye128)))
    assert residual < 1.0e-5, f"Schur complement residual too high: {residual}"


def test_qwen4_ascend_short_kv_gqa_and_fused_spec_results_contract() -> None:
    """Ratchet: B=1 short-KV zero-FIA split-K guard, MTP W8A8 lm_head, and fused finish parity."""
    from pathlib import Path
    import numpy as np

    from xengine_worker.models._qwen4_common import (
        QWEN4_SHORT_KV_GQA_MAX_LEN,
        build_qwen4_fused_spec_results,
        select_qwen4_verify_short_kv_gqa_splits,
    )
    from xengine_worker.shm_bridge import SeqResult
    from xengine_worker.spec_decode import seq_results, verify_batch

    assert QWEN4_SHORT_KV_GQA_MAX_LEN == 512
    assert select_qwen4_verify_short_kv_gqa_splits(4, 128, 40) == 8
    assert select_qwen4_verify_short_kv_gqa_splits(5, 512, 40) == 8
    assert select_qwen4_verify_short_kv_gqa_splits(4, 513, 40) == 0
    assert select_qwen4_verify_short_kv_gqa_splits(8, 128, 40) == 0
    assert select_qwen4_verify_short_kv_gqa_splits(4, 128, 16) == 0

    # Parity check against verify_batch + seq_results for multi-seq ragged verify
    tok_np = np.array([10, 11, 12, 13, 20, 21, 22, 23], dtype=np.int32)
    preds_np = np.array([11, 12, 99, 100, 21, 22, 23, 24], dtype=np.int32)
    lps_np = np.array([101, 102, 103, 104, 201, 202, 203, 204], dtype=np.int32)
    q_start_np = np.array([0, 4, 8], dtype=np.int32)
    slot_np = np.array([3, 3, 3, 3, 7, 7, 7, 7], dtype=np.int32)
    seq_slots_np = np.array([3, 7], dtype=np.int32)
    sample_rows_np = np.arange(8, dtype=np.int32)
    drafts_2d = np.array([[50, 60], [51, 61], [52, 62]], dtype=np.int32)

    verified = verify_batch(
        predictions=preds_np,
        logprob_bits=lps_np,
        token_ids=tok_np,
        sample_rows=sample_rows_np,
        query_start_loc=q_start_np,
        req_slot_ids=slot_np,
    )
    expected = seq_results(
        verified,
        {3: [50, 51, 52], 7: [60, 61, 62]},
    )
    records, ver_seqs, ver_acc = build_qwen4_fused_spec_results(
        preds_list=preds_np.tolist(),
        lps_list=lps_np.tolist(),
        toks_list=tok_np.tolist(),
        q_start_list=q_start_np.tolist(),
        seq_slots_list=seq_slots_np.tolist(),
        drafts_flat=drafts_2d.reshape(-1).tolist(),
        num_seqs=2,
        k_draft=3,
        is_prefill_last_only=False,
    )
    got = [
        SeqResult(
            req_slot=rs,
            accepted_token=acc[0],
            accepted_logprob_bits=lps[0],
            accepted_tokens=acc,
            accepted_logprobs_bits=lps,
            next_draft_tokens=dr,
        )
        for rs, acc, lps, dr in records
    ]
    assert got == expected
    assert ver_seqs == 2
    assert ver_acc == 3 + 4

    # Parity check for fused prefill (1 sampled row per seq)
    pf_preds = np.array([301, 401], dtype=np.int32)
    pf_lps = np.array([11, 22], dtype=np.int32)
    pf_records, pf_ver_seqs, pf_ver_acc = build_qwen4_fused_spec_results(
        preds_list=pf_preds.tolist(),
        lps_list=pf_lps.tolist(),
        toks_list=tok_np.tolist(),
        q_start_list=q_start_np.tolist(),
        seq_slots_list=seq_slots_np.tolist(),
        drafts_flat=drafts_2d.reshape(-1).tolist(),
        num_seqs=2,
        k_draft=3,
        is_prefill_last_only=True,
    )
    assert pf_ver_seqs == 0
    assert pf_ver_acc == 0
    assert pf_records == [(3, [301], [11], [50, 51, 52]), (7, [401], [22], [60, 61, 62])]

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    mtp_src = (worker_root / "models" / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")
    assert "self.verify_graphs_short_kv" in runner_src
    assert "self._fia_has_prev = False" in runner_src
    assert "def _init_w8a8_lm_head" in mtp_src
    assert "def _project_mtp_logits" in mtp_src


def test_qwen4_ascend_mtp_step0_pruning_and_fast_splitk_contract() -> None:
    """Ratchet: MTP Step-0 post-prologue last-row pruning and double-buffered/batched split-K QSA."""
    from pathlib import Path

    from xengine_worker.models._qwen4_common import should_prune_qwen4_mtp_step0_rows

    assert should_prune_qwen4_mtp_step0_rows(4, 1) is True
    assert should_prune_qwen4_mtp_step0_rows(16, 4) is True
    assert should_prune_qwen4_mtp_step0_rows(416, 8) is True
    assert should_prune_qwen4_mtp_step0_rows(1, 1) is False
    assert should_prune_qwen4_mtp_step0_rows(4, 4) is False
    assert should_prune_qwen4_mtp_step0_rows(4, 0) is False

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    mtp_src = (worker_root / "models" / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")
    k_src = (worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp").read_text(
        encoding="utf-8"
    )
    assert "output_row_indices: torch.Tensor | None = None" in mtp_src
    assert "should_prune_qwen4_mtp_step0_rows" in mtp_src
    assert "self.step0_q_buf" in mtp_src
    assert "out_hyper_buf=self.step_multi_h_buf[:_b]" in mtp_src
    assert "AscendC::BinaryRepeatParams repRowBcast{1, 1, 1, 32, 32, 0};" in k_src
    assert "auto kBf16_1 = Q4UbAlloc<bfloat16_t>" in k_src
    assert "auto pmAll = Q4UbAlloc<float>(ub, ML_CAP, off);" in k_src


def test_qwen4_ascend_longctx_prefill_tiled_sparse_contract() -> None:
    """Ratchet: Tiled-128 BSND sparse QSA in long-context prefill NPUGraphs."""
    from pathlib import Path

    import pytest

    from xengine_worker.models._qwen4_common import (
        QWEN4_LONGCTX_PREFILL_TILE_M,
        plan_qwen4_longctx_prefill_tiles,
    )

    assert QWEN4_LONGCTX_PREFILL_TILE_M == 128

    # Single tile: 122 warm suffix tokens at positions 2688..2809 (vis_max=2810 -> 2048 + 2)
    q_lens, kv_lens = plan_qwen4_longctx_prefill_tiles(122, 128, list(range(2688, 2810)))
    assert q_lens == [122]
    assert kv_lens == [2050]

    # Single tile: exact 128 tokens at positions 2688..2815 (vis_max=2816 -> 2048 + 0)
    q_lens, kv_lens = plan_qwen4_longctx_prefill_tiles(128, 128, list(range(2688, 2816)))
    assert q_lens == [128]
    assert kv_lens == [2048]

    # Two tiles: 137 tokens at positions 2688..2824 -> tile 0 = 128 (2048), tile 1 = 9 (2049)
    q_lens, kv_lens = plan_qwen4_longctx_prefill_tiles(137, 256, list(range(2688, 2825)))
    assert q_lens == [128, 9]
    assert kv_lens == [2048, 2049]

    # Defensive check when total_tokens <= 128 in a 256-row bucket
    q_lens, kv_lens = plan_qwen4_longctx_prefill_tiles(64, 256, list(range(2688, 2752)))
    assert q_lens == [64, 1]
    assert kv_lens == [2048, 2048]

    with pytest.raises(ValueError, match="multiple of tile_m"):
        plan_qwen4_longctx_prefill_tiles(64, 100, list(range(2688, 2752)))
    with pytest.raises(ValueError, match="out of range"):
        plan_qwen4_longctx_prefill_tiles(129, 128, list(range(2688, 2817)))

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    assert "self.longctx_prefill_fia_ws" in runner_src
    assert "def _update_tiled_sparse_fia_tasks" in runner_src
    assert "plan_qwen4_longctx_prefill_tiles" in runner_src
    assert "fia_sparse_tiled_ws" in runner_src


def test_qwen4_ascend_hybrid_dense_sparse_qsa_prefill_and_sync_runahead_contract() -> None:
    """Ratchet: dense-prefix + fused Ascend C sparse-tail QSA prefill & sync runahead bypass."""
    from pathlib import Path

    import pytest

    from xengine_worker.models._qwen4_common import plan_qwen4_qsa_prefill_sparse_split

    # 1. Cold T=2810 prefill from pos=0: prefix [0..2047] dense, tail [2048..2809] = 6 sparse tiles
    dense_spans, sparse_tiles = plan_qwen4_qsa_prefill_sparse_split([2810], [0])
    assert dense_spans == [(0, 0, 2048, 2048)]
    assert len(sparse_tiles) == 6
    assert sparse_tiles[0] == (0, 2048, 128, 2048, 2175, 2048)
    assert sparse_tiles[-1] == (0, 2688, 122, 2688, 2809, 2050)

    # 2. Warm APC suffix starting past budget (spos=2688, ql=137): zero dense, 2 sparse tiles
    dense_w, sparse_w = plan_qwen4_qsa_prefill_sparse_split([137], [2688])
    assert dense_w == []
    assert sparse_w == [
        (0, 0, 128, 2688, 2815, 2048),
        (0, 128, 9, 2816, 2824, 2049),
    ]

    # 3. Cached prefix crossing budget (spos=1024, ql=1786): 1024 dense + 6 sparse tiles
    dense_c, sparse_c = plan_qwen4_qsa_prefill_sparse_split([1786], [1024])
    assert dense_c == [(0, 0, 1024, 2048)]
    assert len(sparse_c) == 6
    assert sparse_c[0] == (0, 1024, 128, 2048, 2175, 2048)
    assert sparse_c[-1] == (0, 1664, 122, 2688, 2809, 2050)

    # 4. Multi-sequence mixed batch (seq 0 long, seq 1 short dense-only)
    dense_m, sparse_m = plan_qwen4_qsa_prefill_sparse_split([2200, 300], [0, 0])
    assert dense_m == [(0, 0, 2048, 2048), (1, 2200, 300, 300)]
    assert sparse_m == [
        (0, 2048, 128, 2048, 2175, 2048),
        (0, 2176, 24, 2176, 2199, 2048),
    ]

    with pytest.raises(ValueError, match="same length"):
        plan_qwen4_qsa_prefill_sparse_split([2810], [0, 0])

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    loop_src = (worker_root / "runtime_loop.py").read_text(encoding="utf-8")

    assert "qwen4_qsa_tile_mean_idx_q" in k_src
    assert "qwen4_qsa_sort_int32_rows" in k_src
    assert "int32_t has_min_pos" in k_src
    assert "class QsaSparsePrefillPlan" in ops_src
    assert "def build_qwen4_qsa_sparse_prefill_plan" in ops_src
    assert "build_qwen4_qsa_sparse_prefill_plan" in runner_src
    assert "ops.qsa_sort_int32_rows(sparse_blks, sparse_blks)" in runner_src
    assert "need_runahead_guard" in loop_src


def test_qwen4_ascend_fused_parallel_scan_wy_apc_gdn_contract() -> None:
    """Ratchet: single-pass padded Parallel-Scan WY-128 APC GDN planner and fused kernels."""
    from pathlib import Path

    import numpy as np

    from xengine_worker.models._qwen4_common import (
        QWEN4_APC_GDN_GRAPH_SEG_COUNTS,
        QWEN4_APC_GDN_NODE_TOKENS,
        plan_qwen4_apc_gdn_wy_padded_chunks,
    )

    # 1. Cold T=2810 prompt (21x128 ckpts + 122-tok tail) -> single K=24 WY replay
    seg_lens = [QWEN4_APC_GDN_NODE_TOKENS] * 21 + [122]
    seg_cids = list(range(21)) + [-1]
    assert plan_qwen4_apc_gdn_wy_padded_chunks(seg_lens, seg_cids) == [("wy", 0, 22, 24)]

    # 2. Warm-suffix crossing 1 APC boundary (128 + 9) -> single K=2 WY replay
    assert plan_qwen4_apc_gdn_wy_padded_chunks([128, 9], [42, -1]) == [("wy", 0, 2, 2)]

    # 3. Exact 256-tok multiple -> single K=2 WY replay
    assert plan_qwen4_apc_gdn_wy_padded_chunks([128, 128], [0, 1]) == [("wy", 0, 2, 2)]

    # 4. Full 4096-tok chunk (31x128 + 32 tail = 32 chunks) -> single K=32 WY replay;
    #    >4096 tokens (36 chunks) -> 32 + 4
    assert plan_qwen4_apc_gdn_wy_padded_chunks([128] * 31 + [32], list(range(31)) + [-1]) == [
        ("wy", 0, 32, 32),
    ]
    assert plan_qwen4_apc_gdn_wy_padded_chunks([128] * 35 + [32], list(range(35)) + [-1]) == [
        ("wy", 0, 32, 32),
        ("wy", 32, 4, 4),
    ]

    # 5. Short non-checkpoint segment in mixed batch -> single K=1 WY replay
    assert plan_qwen4_apc_gdn_wy_padded_chunks([64], [-1]) == [("wy", 0, 1, 1)]

    # 6. Non-128-aligned checkpoint falls back to eager; trailing run still uses WY
    assert plan_qwen4_apc_gdn_wy_padded_chunks([64, 128, 128, 17], [0, 1, 2, -1]) == [
        ("eager", 0, 1, 0),
        ("wy", 1, 3, 4),
    ]

    # 7. Empty graph_ks falls back cleanly to eager
    assert plan_qwen4_apc_gdn_wy_padded_chunks([128, 9], [0, -1], graph_ks=()) == [
        ("eager", 0, 1, 0),
        ("eager", 1, 1, 0),
    ]
    assert plan_qwen4_apc_gdn_wy_padded_chunks([], []) == []
    with pytest.raises(ValueError, match="same length"):
        plan_qwen4_apc_gdn_wy_padded_chunks([128], [0, 1])

    # 8. Mathematical invariance: Hillis-Steele parallel prefix scan with trailing zero-padded
    # identity chunks matches sequential affine state recurrence bit-closely (non-zero S0).
    rng = np.random.default_rng(28)
    d = 16
    n_valid = 5
    n_pad = 3
    nc = n_valid + n_pad
    s0 = rng.standard_normal((d, d), dtype=np.float32) * 0.2
    m_list = []
    b_list = []
    for c in range(nc):
        if c < n_valid:
            a = rng.standard_normal((d, d), dtype=np.float32) * 0.1
            m_list.append(0.9 * np.eye(d, dtype=np.float32) - a @ a.T)
            b_list.append(rng.standard_normal((d, d), dtype=np.float32) * 0.1)
        else:
            m_list.append(np.eye(d, dtype=np.float32))
            b_list.append(np.zeros((d, d), dtype=np.float32))
    # Sequential recurrence
    seq_states = []
    s_cur = s0.copy()
    for c in range(nc):
        s_cur = s_cur @ m_list[c] + b_list[c]
        seq_states.append(s_cur.copy())
    # Absorbed-S0 + Pruned-M Hillis-Steele parallel prefix scan
    cur_m = np.stack(m_list, axis=0)
    cur_b = np.stack(b_list, axis=0)
    cur_b[0] = s0 @ cur_m[0] + cur_b[0]
    step = 1
    while step < nc:
        is_last = step * 2 >= nc
        nxt_b = cur_b.copy()
        nxt_b[step:] = np.matmul(cur_b[:-step], cur_m[step:]) + cur_b[step:]
        if not is_last:
            m_start = step * 2
            nxt_m = cur_m.copy()
            nxt_m[m_start:] = np.matmul(cur_m[step:-step], cur_m[m_start:])
            cur_m = nxt_m
        cur_b = nxt_b
        step *= 2
    par_states = cur_b
    assert np.max(np.abs(par_states - np.stack(seq_states, axis=0))) < 1.0e-5
    # Trailing zero-padded identity chunks preserve final state exactly
    assert np.max(np.abs(par_states[nc - 1] - par_states[n_valid - 1])) < 1.0e-6

    assert QWEN4_APC_GDN_GRAPH_SEG_COUNTS == (32, 24, 16, 8, 4, 2, 1)
    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp").read_text(
        encoding="utf-8"
    )
    bridge_src = (worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    assert "qwen4_gdn_wy_pack_from_conv" in k_src
    assert "qwen4_gdn_wy_neg_add_diag" in k_src
    assert "qwen4_gdn_wy_unpack_add_rmsnorm_gated" in k_src
    assert "xengine_launch_qwen4_gdn_wy_pack_from_conv" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy_neg_add_diag" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy_neg_add_diag_masked" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated" in bridge_src
    assert "has_gdn_wy_fused_kernels" in ops_src
    assert "has_gdn_wy_neg_add_diag_masked" in ops_src
    assert "lColIdx" in k_src
    assert "repUnpackT16" in k_src
    assert "gdn_wy_pack_from_conv" in ops_src
    assert "gdn_wy_unpack_add_rmsnorm_gated" in ops_src
    assert "plan_qwen4_apc_gdn_wy_padded_chunks" in runner_src
    assert "apc_gdn_all_wy" in runner_src
    assert "s_scan[step:].add_(tmp_b[:n_rem])" in ops_src

    # 9. Mathematical invariance: In-place zero-copy wy_s_out_bf16 Hillis-Steele scan
    # matches sequential affine recurrence across every non-trivial nc in (2, 4, 8, 16, 24, 32).
    for nc_t in (2, 4, 8, 16, 24, 32):
        d_t = 8
        s0_t = rng.standard_normal((d_t, d_t), dtype=np.float32) * 0.2
        ms = [
            0.9 * np.eye(d_t, dtype=np.float32)
            - (rng.standard_normal((d_t, d_t), dtype=np.float32) * 0.08) ** 2
            for _ in range(nc_t)
        ]
        bs = [rng.standard_normal((d_t, d_t), dtype=np.float32) * 0.1 for _ in range(nc_t)]
        seq_t = []
        sc_t = s0_t.copy()
        for c in range(nc_t):
            sc_t = sc_t @ ms[c] + bs[c]
            seq_t.append(sc_t.copy())
        m_cur = np.stack(ms, axis=0)
        s_scan = np.stack(bs, axis=0)
        s_scan[0] = s_scan[0] + s0_t @ m_cur[0]
        step_t = 1
        while step_t < nc_t:
            n_rem_t = nc_t - step_t
            tmp_t = np.matmul(s_scan[:n_rem_t], m_cur[step_t:])
            s_scan[step_t:] = s_scan[step_t:] + tmp_t
            if step_t * 2 < nc_t:
                m_start_t = step_t * 2
                m_nxt = m_cur.copy()
                m_nxt[m_start_t:] = np.matmul(m_cur[step_t : nc_t - step_t], m_cur[m_start_t:])
                m_cur = m_nxt
            step_t *= 2
        assert np.max(np.abs(s_scan - np.stack(seq_t, axis=0))) < 1.0e-5, f"nc={nc_t} mismatch"


def test_qwen4_async_taskq_dispatch_policy_and_contracts() -> None:
    import re

    from xengine_worker.models._qwen4_common import should_use_ascend_async_taskq

    assert should_use_ascend_async_taskq(has_symbol=True, native_ready=True, no_aclnn=False) is True
    assert should_use_ascend_async_taskq(has_symbol=False, native_ready=True, no_aclnn=False) is False
    assert should_use_ascend_async_taskq(has_symbol=True, native_ready=False, no_aclnn=False) is False
    assert should_use_ascend_async_taskq(has_symbol=True, native_ready=True, no_aclnn=True) is False

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    bridge_src = (worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    q4_ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(
        encoding="utf-8"
    )
    dsv_ops_src = (worker_root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(
        encoding="utf-8"
    )

    assert "xengine_has_torch_npu_async_taskq" in bridge_src
    assert "XENGINE_DISPATCH_STREAM" in bridge_src
    assert "xengine_has_torch_npu_async_taskq" in q4_ops_src
    assert "should_use_ascend_async_taskq(" in q4_ops_src
    assert "def async_taskq_context(" in q4_ops_src
    assert "xengine_has_torch_npu_async_taskq" in dsv_ops_src
    assert "def _async_stream_ptr(" in dsv_ops_src
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    assert "with self.ops.async_taskq_context(self.comm._p2p_ext):" in runner_src

    # Ratchet: every Qwen4 and HCCS P2P/top-k C-ABI launcher that can receive stream=0 must
    # route through XENGINE_DISPATCH_STREAM with strict by-value lambda capture ([=]).
    required_fns = [
        "xengine_launch_hccs_p2p_allgather",
        "xengine_launch_hccs_p2p_reducescatter_bf16",
        "xengine_launch_hccs_p2p_allreduce_bf16",
        "xengine_launch_hccs_p2p_allgather_mc",
        "xengine_launch_hccs_p2p_reducescatter_bf16_mc",
        "xengine_launch_hccs_p2p_allgather_qx_sx",
        "xengine_launch_bf16_top2_pack",
        "xengine_launch_bf16_add_top1_pack",
        "xengine_launch_tp_top1_reduce",
        "xengine_launch_tp_top2_reduce",
    ]
    q4_fns = re.findall(r"^void (xengine_launch_qwen4_[a-zA-Z0-9_]+)\(", bridge_src, re.M)
    assert len(q4_fns) >= 35
    all_fn_matches = list(re.finditer(r"^void (xengine_launch_[a-zA-Z0-9_]+)\(", bridge_src, re.M))
    fn_bodies: dict[str, str] = {}
    for idx, m in enumerate(all_fn_matches):
        end = all_fn_matches[idx + 1].start() if idx + 1 < len(all_fn_matches) else len(bridge_src)
        fn_bodies[m.group(1)] = bridge_src[m.start() : end]

    for fn_name in required_fns + q4_fns:
        body = fn_bodies[fn_name]
        assert "XENGINE_DISPATCH_STREAM(" in body, f"{fn_name} missing XENGINE_DISPATCH_STREAM"
        assert "[=](aclrtStream" in body, f"{fn_name} must capture by value ([=]) for async TaskQueue"
        assert "[&](" not in body, f"{fn_name} must not capture stack arguments by reference"


def test_qwen4_sort32_prefill_router_and_cube_idx_score_contracts() -> None:
    import struct

    from xengine_worker.models._qwen4_common import (
        QWEN4_QSA_CUBE_IDX_SCORE_MIN_BLKS,
        should_use_qwen4_qsa_cube_idx_score,
    )

    assert QWEN4_QSA_CUBE_IDX_SCORE_MIN_BLKS == 2048
    assert should_use_qwen4_qsa_cube_idx_score(num_sparse_seqs=1, sparse_max_blks=1024) is False
    assert should_use_qwen4_qsa_cube_idx_score(num_sparse_seqs=1, sparse_max_blks=2047) is False
    assert should_use_qwen4_qsa_cube_idx_score(num_sparse_seqs=1, sparse_max_blks=2048) is True
    assert should_use_qwen4_qsa_cube_idx_score(num_sparse_seqs=1, sparse_max_blks=4096) is True
    assert should_use_qwen4_qsa_cube_idx_score(num_sparse_seqs=1, sparse_max_blks=7168) is True
    assert should_use_qwen4_qsa_cube_idx_score(num_sparse_seqs=2, sparse_max_blks=7168) is False
    assert should_use_qwen4_qsa_cube_idx_score(num_sparse_seqs=0, sparse_max_blks=7168) is False

    # Mathematical verification of the tie-free monotonic 31-bit FP32 key encoding used in
    # qwen4_router_softmax_topk8_shared_prefill across all finite BF16 regimes + +-0.0 + +-inf.
    def encode_tie_free_key(bf16_u16: int, idx: int) -> float:
        f32 = struct.unpack("<f", struct.pack("<I", bf16_u16 << 16))[0]
        mag16 = bf16_u16 & 0x7FFF
        base = 0x41000000 + (511 - idx)
        key_u32 = (base - mag16 * 512) if (f32 < 0.0) else (base + mag16 * 512)
        key_f32 = struct.unpack("<f", struct.pack("<I", key_u32))[0]
        assert key_f32 > 0.0 and key_f32 < 32.0
        return key_f32

    # +0.0 and -0.0 must encode identically and break ties strictly by smallest expert index.
    assert encode_tie_free_key(0x0000, 7) == encode_tie_free_key(0x8000, 7)
    assert encode_tie_free_key(0x8000, 3) > encode_tie_free_key(0x0000, 4)

    # Strict monotonicity across boundary BF16 encodings from -inf through +inf even at worst indices.
    ordered_bf16 = [
        0xFF80,  # -inf
        0xFF7F,  # -max_finite
        0xC000,  # -2.0
        0xBF80,  # -1.0
        0x8002,  # -2 * min_subnormal
        0x8001,  # -min_subnormal
        0x0000,  # +0.0 (equivalent to 0x8000)
        0x0001,  # +min_subnormal
        0x0002,  # +2 * min_subnormal
        0x3F80,  # +1.0
        0x4000,  # +2.0
        0x7F7F,  # +max_finite
        0x7F80,  # +inf
    ]
    for lo, hi in zip(ordered_bf16, ordered_bf16[1:], strict=False):
        assert encode_tie_free_key(hi, 511) > encode_tie_free_key(lo, 0)
        assert encode_tie_free_key(hi, 0) > encode_tie_free_key(hi, 511)

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    # Verify FP32 bit-mask+shift (logI32 & 0x7FFF0000) >> 7 == mag16 * 512 across all 65,536 BF16 bits.
    for bf16_u16 in range(0x10000):
        f32_u32 = bf16_u16 << 16
        assert ((f32_u32 & 0x7FFF0000) >> 7) == ((bf16_u16 & 0x7FFF) * 512)

    assert "qwen4_router_softmax_topk8_shared_prefill" in k_src
    assert "Q4RouterPrefillRun<256, 8, true>(" in k_src
    assert "Q4RouterPrefillRun<256, 4, false>(" in k_src
    assert "Q4RouterPrefillRun<512, 8, true>(" in k_src
    assert "Q4RouterPrefillRun<512, 4, false>(" in k_src
    assert "q4_ple_signed_sqrt_gate_norm_row_owned(" in k_src
    assert "AscendC::Sort32(" in k_src
    assert "AscendC::MrgSort<float>(" in k_src
    assert "AscendC::Extract(" in k_src
    assert "AscendC::Gather(topMaxBcast, topLogit, maxBcastOff" in k_src
    assert "AscendC::WholeReduceSum(" in k_src
    assert "AscendC::Gather(invWBcast, invW, invWBcastOff" in k_src
    assert "aclrtlaunch_qwen4_router_softmax_topk8_shared_prefill.h" in bridge_src
    assert "(num_experts == 256 && num_rows >= 768)" in bridge_src
    assert "(num_experts == 512 && num_rows > 512)" in bridge_src
    assert "should_use_qwen4_qsa_cube_idx_score(" in ops_src
    assert "plan.cube_bt_flat" in ops_src
    assert "qwen4_qsa_cube_idx_score_epilogue" in k_src
    assert "aclrtlaunch_qwen4_qsa_cube_idx_score_epilogue.h" in bridge_src
    assert "xengine_launch_qwen4_qsa_cube_idx_score_epilogue" in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_idx_epi", [=](aclrtStream _xe_s)' in bridge_src
    assert "qsa_cube_idx_score_epilogue(" in ops_src
    assert "cube_k_flat_buf" in ops_src
    assert "cube_dots_buf" in ops_src
    assert "ops.qsa_cube_idx_score_epilogue(" in runner_src
    mtp_src = (worker_root / "models" / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")
    assert "ops.qsa_cube_idx_score_epilogue(" in mtp_src
    assert "lc_tile_n >= 2" not in runner_src
    assert "num_tiles >= 2" not in ops_src


def test_qwen4_atlas_a2_sp_hc_collective_contracts() -> None:
    from xengine_worker.models._qwen4_common import (
        QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES,
        select_qwen4_p2p_ag_mode,
    )

    assert QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES == 1536 * 1024
    # TP8, H=2560 BF16: T=2048 (1280 KiB/r) uses MC-P2P AG; T=2816 (1760 KiB/r) and T=4096
    # (2560 KiB/r) use pre-warmed 0-ULP HCCL AG. ReduceScatter stays on FP32 MC-P2P.
    assert (
        select_qwen4_p2p_ag_mode(1280 * 1024, 8, p2p_mc_enabled=True, is_atlas_a2=True) == "p2p_mc"
    )
    assert select_qwen4_p2p_ag_mode(1760 * 1024, 8, p2p_mc_enabled=True, is_atlas_a2=True) == "hccl"
    assert select_qwen4_p2p_ag_mode(2560 * 1024, 8, p2p_mc_enabled=True, is_atlas_a2=True) == "hccl"
    # Atlas A3 (910C) preserves MC-P2P up to 32 MiB total; file-P2P-only mode never drops to HCCL.
    assert (
        select_qwen4_p2p_ag_mode(2560 * 1024, 8, p2p_mc_enabled=True, is_atlas_a2=False) == "p2p_mc"
    )
    # Ascend 950 (CCU_SCHED) routes SP-HC AllGather >128 KiB/rank to hardware CCU.
    assert (
        select_qwen4_p2p_ag_mode(128 * 1024, 4, p2p_mc_enabled=True, is_ascend_950=True) == "p2p_mc"
    )
    assert (
        select_qwen4_p2p_ag_mode(256 * 1024, 4, p2p_mc_enabled=True, is_ascend_950=True) == "hccl"
    )
    assert (
        select_qwen4_p2p_ag_mode(
            2560 * 1024, 8, p2p_mc_enabled=True, is_atlas_a2=True, has_hccl_group=False
        )
        == "p2p_mc"
    )

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    dsv_src = (worker_root / "kernels_ascend" / "csrc" / "dsv41_ascend_kernels.cpp").read_text(
        encoding="utf-8"
    )
    comm_src = (worker_root / "kernels_ascend" / "hccl_collectives.py").read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    # Ratchet: Atlas A2/A3 ReduceScatter stays on FP32-accumulated MC-P2P (`None` cap outside
    # Ascend 950 CCU_SCHED), while Ascend 950 routes >128 KiB/rank SP-HC AG/RS to CCU.
    assert "max_mc_ag_chunk_bytes" in comm_src
    assert "max_p2p_ar_total_bytes" in comm_src
    assert "QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES" in runner_src
    assert "QWEN4_ASCEND_950_MC_P2P_RS_MAX_CHUNK_BYTES if self._is_ascend_950 else None" in runner_src
    assert "pipe.InitBuffer(ub, 136 * 1024);" in dsv_src
    assert "auto inAll1 = ub.Get<bfloat16_t>()[20480];" in dsv_src


def test_qwen4_dense_gemm_transb_nz_and_static_out_contracts() -> None:
    from xengine_worker.models._qwen4_common import align_qwen4_hc_down_rows

    # M<=16 (decode/verify B=1..4) and already-16-aligned M (32, 48, 64, 128, 256, 352, 512)
    # stay untouched; non-16-aligned 16<M<64 (e.g. B=6 verify M=24) rounds up to avoid the
    # Atlas A2 transB-NZ tiling cliff while respecting workspace capacity.
    for m in (1, 4, 8, 12, 16, 32, 48, 64, 128, 256, 352, 512):
        assert align_qwen4_hc_down_rows(m, has_inject=True, capacity=4096) == m
    assert align_qwen4_hc_down_rows(24, has_inject=True, capacity=4096) == 32
    assert align_qwen4_hc_down_rows(20, has_inject=True, capacity=4096) == 32
    assert align_qwen4_hc_down_rows(36, has_inject=True, capacity=4096) == 48
    assert align_qwen4_hc_down_rows(24, has_inject=False, capacity=4096) == 24
    assert align_qwen4_hc_down_rows(24, has_inject=True, capacity=24) == 24

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    dsv_ops_src = (worker_root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(
        encoding="utf-8"
    )
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    weights_src = (worker_root / "models" / "_qwen4_ascend_weights.py").read_text(encoding="utf-8")
    mtp_src = (worker_root / "models" / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")

    # Ratchet: 2D dense_bf16_gemm dispatches directly via torch.mm (including transB views),
    # thin-N/large-K weights use native [N, K] FRACTAL_NZ .t(), and hot dense GEMMs write into
    # pre-allocated static out= workspaces.
    assert "elif a.dim() == 2 and b.dim() == 2:" in dsv_ops_src
    assert "cast_weight_nz(w_down.contiguous(), enable=nz).t()" in runner_src
    assert "cast_weight_nz(w_rs, enable=nz).t()" in weights_src
    assert "align_qwen4_hc_down_rows(" in runner_src
    assert "self.hc_down_buf =" in runner_src
    assert "self.hc_up_buf =" in runner_src
    assert "qkv_proj_max_dim =" in runner_src
    assert "self.qkv_proj_buf =" in runner_src
    assert "int(gdn.w_qkvzba_t.shape[1])" in runner_src
    assert "self.attn_partial_buf =" in runner_src
    assert "self.moe_rs_buf =" in runner_src
    assert 'rd.get("mtp.fc_hidden.weight", dev).contiguous(), enable=nz' in mtp_src
    assert "out=qkv_idx_out" in mtp_src
    assert "out=attn_partial_out" in mtp_src


def test_qwen4_p2p_rs_hc_mc_fusion_policy_and_contracts() -> None:
    from xengine_worker.models._qwen4_common import (
        QWEN4_P2P_RS_HC_MC_MAX_HIDDEN,
        QWEN4_P2P_RS_HC_MC_MIN_SLICE_ELEMS,
        should_use_qwen4_p2p_rs_hc_mc,
    )

    assert QWEN4_P2P_RS_HC_MC_MAX_HIDDEN == 2560
    assert QWEN4_P2P_RS_HC_MC_MIN_SLICE_ELEMS == 32768

    # TP8, H=2560: SP-HC chunks local_rows=16..512 (T=128..4096) all qualify.
    for local_rows in (16, 18, 23, 32, 128, 352, 512):
        assert should_use_qwen4_p2p_rs_hc_mc(local_rows, 2560, 8, p2p_mc_enabled=True) is True
    # TP4, H=2048 also qualifies for large SP-HC chunks.
    assert should_use_qwen4_p2p_rs_hc_mc(64, 2048, 4, p2p_mc_enabled=True) is True
    # Boundary rejections: too small slice_elems, >32MiB total, H>2560, non-64-aligned, TP2/1, disabled.
    assert should_use_qwen4_p2p_rs_hc_mc(12, 2560, 8, p2p_mc_enabled=True) is False
    assert should_use_qwen4_p2p_rs_hc_mc(820, 2560, 8, p2p_mc_enabled=True) is False
    assert should_use_qwen4_p2p_rs_hc_mc(64, 3072, 8, p2p_mc_enabled=True) is False
    assert should_use_qwen4_p2p_rs_hc_mc(64, 2500, 8, p2p_mc_enabled=True) is False
    assert should_use_qwen4_p2p_rs_hc_mc(64, 2560, 2, p2p_mc_enabled=True) is False
    assert should_use_qwen4_p2p_rs_hc_mc(64, 2560, 8, p2p_mc_enabled=False) is False
    assert (
        should_use_qwen4_p2p_rs_hc_mc(
            512, 2560, 8, p2p_mc_enabled=True, rs_chunk_cap_bytes=1024 * 1024
        )
        is False
    )
    assert (
        should_use_qwen4_p2p_rs_hc_mc(
            512,
            2560,
            8,
            p2p_mc_enabled=True,
            rs_chunk_cap_bytes=1024 * 1024,
            has_hccl_group=False,
        )
        is True
    )

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    q4_k_src = (worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp").read_text(
        encoding="utf-8"
    )
    bridge_src = (worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    assert "void qwen4_p2p_rs_hc_combine_rmsnorm_mc(" in q4_k_src
    assert "pipe.InitBuffer(ub, 168 * 1024);" in q4_k_src
    assert "aclrtlaunch_qwen4_p2p_rs_hc_combine_rmsnorm_mc.h" in bridge_src
    assert "xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc" in bridge_src
    assert "def p2p_rs_hc_combine_rmsnorm_mc(" in ops_src
    assert "ops.p2p_rs_hc_combine_rmsnorm_mc(" in runner_src
    assert "can_fuse_moe_hc = not has_deepstack_add" in runner_src


def test_qwen4_mix_moe_prefill_policy_and_contracts() -> None:
    """Ratchet prefill-only MIX W8A8 MoE isolation, dispatch gate, and C-ABI contracts."""
    from xengine_worker.models._qwen4_common import (
        QWEN4_MIX_MOE_PREFILL_MIN_TOKENS,
        should_use_qwen4_mix_moe_prefill,
    )

    assert QWEN4_MIX_MOE_PREFILL_MIN_TOKENS == 513
    # Decode/verify and captured short/warm prefill graphs (T <= 512) must NEVER hit prefill kernel
    for rows in (1, 4, 16, 32, 64, 128, 256, 512):
        assert not should_use_qwen4_mix_moe_prefill(
            rows=rows, hidden_size=2560, inter_size=640, do_p2p_ar=False, has_prefill_kernel=True
        )
    # Long prefill chunks without in-kernel P2P AR hit prefill kernel
    for rows in (513, 1024, 2810, 4096):
        assert should_use_qwen4_mix_moe_prefill(
            rows=rows, hidden_size=2560, inter_size=640, do_p2p_ar=False, has_prefill_kernel=True
        )
        assert should_use_qwen4_mix_moe_prefill(
            rows=rows, hidden_size=2048, inter_size=512, do_p2p_ar=False, has_prefill_kernel=True
        )
    # P2P AR path or missing symbol falls back cleanly
    assert not should_use_qwen4_mix_moe_prefill(
        rows=4096, hidden_size=2560, inter_size=640, do_p2p_ar=True, has_prefill_kernel=True
    )
    assert not should_use_qwen4_mix_moe_prefill(
        rows=4096, hidden_size=2560, inter_size=640, do_p2p_ar=False, has_prefill_kernel=False
    )

    csrc_dir = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "csrc"
    )
    pf_src = (csrc_dir / "qwen4_mix_prefill_kernels.cpp").read_text(encoding="utf-8")
    cmake_src = (csrc_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    bridge_src = (csrc_dir / "torch_bridge.cpp").read_text(encoding="utf-8")
    ops_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "qwen4_ascend_ops.py"
    ).read_text(encoding="utf-8")

    assert "qwen4_mix_prefill_kernels.cpp" in cmake_src
    assert "void qwen4_mix_w8a8_moe_prefill(" in pf_src
    assert "constexpr int32_t Q4_PF_MAX_SUB     = 8;" in pf_src
    assert "constexpr int32_t NT = 128;" in pf_src
    assert "pipe.InitBuffer(outQCO1, 2, Q4_PF_MAX_SUB * C_TILE * sizeof(int32_t));" in pf_src
    assert "aclrtlaunch_qwen4_mix_w8a8_moe_prefill.h" in bridge_src
    assert "xengine_launch_qwen4_mix_w8a8_moe_prefill" in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_moe_pf", [=](aclrtStream _xe_s)' in bridge_src
    assert "should_use_qwen4_mix_moe_prefill(" in ops_src
    assert "xengine_launch_qwen4_mix_w8a8_moe_prefill" in ops_src


def test_qwen4_prefill_gdn_conv_apc_and_qsa_prologue_contracts() -> None:
    from xengine_worker.models._qwen4_common import should_use_qwen4_fused_apc_gdn_conv_save

    assert (
        should_use_qwen4_fused_apc_gdn_conv_save(
            gdn_conv_fast=True,
            has_kernel=True,
            is_decode=False,
            is_verify=False,
            rows=128,
            num_seqs=1,
            num_ckpts=1,
        )
        is True
    )
    assert (
        should_use_qwen4_fused_apc_gdn_conv_save(
            gdn_conv_fast=False,
            has_kernel=True,
            is_decode=False,
            is_verify=False,
            rows=128,
            num_seqs=1,
            num_ckpts=1,
        )
        is False
    )
    assert (
        should_use_qwen4_fused_apc_gdn_conv_save(
            gdn_conv_fast=True,
            has_kernel=True,
            is_decode=False,
            is_verify=False,
            rows=31,
            num_seqs=1,
            num_ckpts=1,
        )
        is False
    )
    assert (
        should_use_qwen4_fused_apc_gdn_conv_save(
            gdn_conv_fast=True,
            has_kernel=True,
            is_decode=False,
            is_verify=True,
            rows=128,
            num_seqs=1,
            num_ckpts=1,
        )
        is False
    )
    assert (
        should_use_qwen4_fused_apc_gdn_conv_save(
            gdn_conv_fast=True,
            has_kernel=True,
            is_decode=False,
            is_verify=False,
            rows=4096,
            num_seqs=1,
            num_ckpts=0,
        )
        is False
    )

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    assert "qwen4_qsa_qkv_norm_rope_scatter_prefill" in k_src
    assert "aclrtlaunch_qwen4_qsa_qkv_norm_rope_scatter_prefill.h" in bridge_src
    assert "xengine_launch_qwen4_gdn_conv1d_prefill_apc" in bridge_src
    assert "has_gdn_conv1d_prefill_apc" in ops_src
    assert "should_use_qwen4_fused_apc_gdn_conv_save(" in runner_src


def test_qwen4_lcp_single_apc_save_policy_and_contracts() -> None:
    from xengine_worker.models._qwen4_common import select_qwen4_lcp_single_apc_save

    # Agentic-8k turn-2 shape: 182 suffix tokens starting at pos=8320, 1 ckpt at rel=127 (pos=8447)
    save_ids = [-1] * 182
    save_ids[127] = 66
    pos_8k = list(range(8320, 8320 + 182))
    assert (
        select_qwen4_lcp_single_apc_save(
            save_ids,
            num_seqs=1,
            total_tokens=182,
            num_recurrent_checkpoints=255,
            positions=pos_8k,
        )
        == (127, 66)
    )
    # Boundary case: exact 128-token suffix with checkpoint on the final token (rel=127)
    save_128 = [-1] * 127 + [21]
    assert (
        select_qwen4_lcp_single_apc_save(
            save_128,
            num_seqs=1,
            total_tokens=128,
            num_recurrent_checkpoints=255,
            positions=list(range(2688, 2688 + 128)),
        )
        == (127, 21)
    )
    # Rejects 0 checkpoints, >=2 checkpoints, multi-seq, rel < 8, out-of-range cid, misaligned pos
    assert (
        select_qwen4_lcp_single_apc_save(
            [-1] * 182, num_seqs=1, total_tokens=182, num_recurrent_checkpoints=255
        )
        is None
    )
    save_two = [-1] * 256
    save_two[127] = 10
    save_two[255] = 11
    assert (
        select_qwen4_lcp_single_apc_save(
            save_two, num_seqs=1, total_tokens=256, num_recurrent_checkpoints=255
        )
        is None
    )
    assert (
        select_qwen4_lcp_single_apc_save(
            save_ids, num_seqs=2, total_tokens=182, num_recurrent_checkpoints=255
        )
        is None
    )
    save_early = [-1] * 32
    save_early[7] = 3
    assert (
        select_qwen4_lcp_single_apc_save(
            save_early, num_seqs=1, total_tokens=32, num_recurrent_checkpoints=255
        )
        is None
    )
    save_oob = [-1] * 182
    save_oob[127] = 255
    assert (
        select_qwen4_lcp_single_apc_save(
            save_oob, num_seqs=1, total_tokens=182, num_recurrent_checkpoints=255
        )
        is None
    )
    assert (
        select_qwen4_lcp_single_apc_save(
            save_ids,
            num_seqs=1,
            total_tokens=182,
            num_recurrent_checkpoints=255,
            positions=list(range(8321, 8321 + 182)),
        )
        is None
    )

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    mix_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_mix_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "qwen4_ascend_ops.py").read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    assert "if (abs_row < 2 || cid < 0)" in k_src
    assert "qwen4_gdn_delta_recurrence_splitv_apc_gated_norm" in mix_src
    assert "template <bool HAS_APC_SAVE>" in mix_src
    assert "aclrtlaunch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm.h" in bridge_src
    assert "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm" in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_sva", [=](aclrtStream _xe_s)' in bridge_src
    assert "has_gdn_delta_recurrence_splitv_apc" in ops_src
    assert "select_qwen4_lcp_single_apc_save(" in runner_src
    assert "_lcp_apc_enabled_keys" in runner_src


def test_qwen4_gdn_wy128_cube_schur_wu_and_contig_kq_contracts() -> None:
    """Ratchet pure-AIC WY-128 Schur+W/U Cube kernel, contiguous kk+qk layout, and math."""
    import numpy as np

    rng = np.random.default_rng(44)
    # Verify exact 4-level block Schur complement (16->32->64->128) + top-64 K=64 / bot-64 K=128
    # W/U formulation matches full inverse (I + strict_tril(A))^{-1} @ {K_beta, V_beta}.
    raw = rng.standard_normal((128, 128), dtype=np.float32) * 0.05
    a_low = np.tril(raw, k=-1)
    m_full = np.eye(128, dtype=np.float32) + a_low
    t_ref = np.linalg.inv(m_full)
    kb = rng.standard_normal((128, 128), dtype=np.float32) * 0.2
    vb = rng.standard_normal((128, 128), dtype=np.float32) * 0.2

    t_l1 = np.zeros((128, 128), dtype=np.float32)
    for b in range(8):
        r0 = b * 16
        t_l1[r0 : r0 + 16, r0 : r0 + 16] = np.linalg.inv(m_full[r0 : r0 + 16, r0 : r0 + 16])
    # Level 1 (16 -> 32)
    for p in range(4):
        e0, o0 = (2 * p) * 16, (2 * p + 1) * 16
        neg_b16 = -a_low[o0 : o0 + 16, e0 : e0 + 16]
        t_l1[o0 : o0 + 16, e0 : e0 + 16] = (
            t_l1[o0 : o0 + 16, o0 : o0 + 16] @ (neg_b16 @ t_l1[e0 : e0 + 16, e0 : e0 + 16])
        )
    # Level 2 (32 -> 64)
    for q in range(2):
        e0, o0 = (4 * q) * 16, (4 * q + 2) * 16
        neg_b32 = -a_low[o0 : o0 + 32, e0 : e0 + 32]
        t_l1[o0 : o0 + 32, e0 : e0 + 32] = (
            t_l1[o0 : o0 + 32, o0 : o0 + 32] @ (neg_b32 @ t_l1[e0 : e0 + 32, e0 : e0 + 32])
        )
    # Level 3 (64 -> 128)
    neg_b64 = -a_low[64:128, 0:64]
    t_l1[64:128, 0:64] = t_l1[64:128, 64:128] @ (neg_b64 @ t_l1[0:64, 0:64])
    assert np.max(np.abs(t_l1 - t_ref)) < 1.0e-5

    # Level 4: top half skips upper-right zero quadrant (K=64), bottom half uses full K=128
    w_out = np.concatenate([t_l1[:64, :64] @ kb[:64, :], t_l1[64:, :] @ kb], axis=0)
    u_out = np.concatenate([t_l1[:64, :64] @ vb[:64, :], t_l1[64:, :] @ vb], axis=0)
    assert np.max(np.abs(w_out - t_ref @ kb)) < 1.0e-5
    assert np.max(np.abs(u_out - t_ref @ vb)) < 1.0e-5

    csrc_dir = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_ascend" / "csrc"
    )
    cube_src = (csrc_dir / "qwen4_cube_wy_kernels.cpp").read_text(encoding="utf-8")
    cmake_src = (csrc_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    k_src = (csrc_dir / "qwen4_ascend_kernels.cpp").read_text(encoding="utf-8")
    bridge_src = (csrc_dir / "torch_bridge.cpp").read_text(encoding="utf-8")
    ops_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "qwen4_ascend_ops.py"
    ).read_text(encoding="utf-8")

    assert "#define ASCENDC_CUBE_ONLY" in cube_src
    assert "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);" in cube_src
    assert "void qwen4_gdn_wy128_schur_wu_cube(" in cube_src
    assert "AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(" in cube_src
    assert "QuantMode_t::F322BF16" in cube_src
    assert "qwen4_cube_wy_kernels.cpp" in cmake_src
    assert "aclrtlaunch_qwen4_gdn_wy128_schur_wu_cube.h" in bridge_src
    assert "xengine_launch_qwen4_gdn_wy128_schur_wu_cube" in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_cwu", [=](aclrtStream _xe_s)' in bridge_src
    assert "const bool write_kq_stack = (nk_mat_stride >= 2 * C * Q4_GDN_D);" in k_src
    assert "self.has_gdn_wy_cube_schur_wu" in ops_src
    assert "self.use_wy_cube_schur_wu" in ops_src
    assert "self.wy_zero128" in ops_src
    assert "self.wy_kq_nk = torch.empty((bnk_max, 256, 128)" in ops_src
    assert "self.wy_kq_nk.zero_()" in ops_src
    assert "if not self.use_wy_cube_schur_wu:" in ops_src
    assert "_ops.gdn_wy128_schur_wu_cube(" in ops_src


def test_qwen4_gdn_wy128_cube_block_scan_vny_and_prep_schur_contracts() -> None:
    """Ratchet Pure-AIC 2-level Cube WY-128 block scan, fused VNY, and 8-block prep_schur."""
    import numpy as np

    ops_path = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "qwen4_ascend_ops.py"
    )
    cube_path = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "csrc"
        / "qwen4_cube_wy_kernels.cpp"
    )
    k_path = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "csrc"
        / "qwen4_ascend_kernels.cpp"
    )
    bridge_path = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "csrc"
        / "torch_bridge.cpp"
    )

    ops_src = ops_path.read_text(encoding="utf-8")
    cube_src = cube_path.read_text(encoding="utf-8")
    k_src = k_path.read_text(encoding="utf-8")
    bridge_src = bridge_path.read_text(encoding="utf-8")

    # Pure-math invariance of 2-level Block-4 affine scan + fused VNY across K in (1,2,4,8,16,24,32)
    rng = np.random.default_rng(20261223)
    d = 8
    for nc in (1, 2, 4, 8, 16, 24, 32):
        blk_sz = 4 if (nc >= 4 and nc % 4 == 0) else (2 if (nc >= 2 and nc % 2 == 0) else 1)
        n_blks = nc // blk_sz
        s0 = rng.standard_normal((d, d), dtype=np.float32) * 0.2
        w_pos = rng.standard_normal((nc, d, d), dtype=np.float32) * 0.1
        w_neg = -w_pos
        u = rng.standard_normal((nc, d, d), dtype=np.float32) * 0.2
        k_dec = rng.standard_normal((nc, d, d), dtype=np.float32) * 0.2
        q_dec = rng.standard_normal((nc, d, d), dtype=np.float32) * 0.2
        qkc = rng.standard_normal((nc, d, d), dtype=np.float32) * 0.2
        g_exp = rng.uniform(0.3, 0.9, size=(nc,)).astype(np.float32)

        # Sequential ground truth
        s_ref = np.zeros((nc + 1, d, d), dtype=np.float32)
        s_ref[0] = s0
        y_ref = np.zeros((nc, d, d), dtype=np.float32)
        for c in range(nc):
            m_c = g_exp[c] * np.eye(d, dtype=np.float32) - w_pos[c].T @ k_dec[c]
            b_c = u[c].T @ k_dec[c]
            vn_c = u[c] - w_pos[c] @ s_ref[c].T
            y_ref[c] = q_dec[c] @ s_ref[c].T + qkc[c] @ vn_c
            s_ref[c + 1] = s_ref[c] @ m_c + b_c

        # 3-phase Block-4 scan + fused VNY with negated W_neg
        s_all = np.zeros((nc + 1, d, d), dtype=np.float32)
        p_loc = np.zeros((nc, d, d), dtype=np.float32)
        s_in = s0.copy()
        # Phase 1: super-block local reduce
        for b in range(n_blks):
            c0 = b * blk_sz
            if b == 0:
                s_all[0] = s_in
                s_run = s_in.copy()
            for i in range(blk_sz):
                c = c0 + i
                m_c = w_neg[c].T @ k_dec[c] + g_exp[c] * np.eye(d, dtype=np.float32)
                b_c = u[c].T @ k_dec[c]
                if b > 0 and i == 0:
                    p_run = m_c
                    s_run = b_c
                else:
                    s_run = s_run @ m_c + b_c
                    if b > 0:
                        p_run = p_run @ m_c
                s_all[c + 1] = s_run
                if b > 0:
                    p_loc[c] = p_run
                if n_blks == 1 and i == blk_sz - 1:
                    s_in = s_run.copy()
        # Phase 2: super-block scan
        if n_blks > 1:
            s_blk = s_all[blk_sz].copy()
            for b in range(1, n_blks):
                c_end = (b + 1) * blk_sz - 1
                s_blk = s_blk @ p_loc[c_end] + s_all[c_end + 1]
                s_all[c_end + 1] = s_blk
                if b == n_blks - 1:
                    s_in = s_blk.copy()
        # Phase 3: propagate + in-L1 vn + fused y
        y_blk = np.zeros((nc, d, d), dtype=np.float32)
        for b in range(n_blks):
            c0 = b * blk_sz
            s_blk_prev = s_all[c0].copy()
            s_cur = s_blk_prev.copy()
            for i in range(blk_sz):
                c = c0 + i
                vn = u[c] + w_neg[c] @ s_cur.T
                y_blk[c] = q_dec[c] @ s_cur.T + qkc[c] @ vn
                if i + 1 < blk_sz:
                    if b == 0:
                        s_cur = s_all[c + 1].copy()
                    else:
                        s_cur = s_blk_prev @ p_loc[c] + s_all[c + 1]
                        s_all[c + 1] = s_cur

        assert np.allclose(s_all, s_ref, atol=1e-4, rtol=1e-4)
        assert np.allclose(s_in, s_ref[nc], atol=1e-4, rtol=1e-4)
        assert np.allclose(y_blk, y_ref, atol=1e-4, rtol=1e-4)

    # C++/Python/XENGINE_DISPATCH_STREAM contracts
    assert "void qwen4_gdn_wy128_mb_blk_reduce_cube(" in cube_src
    assert "void qwen4_gdn_wy128_blk_scan_cube(" in cube_src
    assert "void qwen4_gdn_wy128_prop_vny_cube(" in cube_src
    assert "Q4WyLoadATrans(" in cube_src
    assert "Q4WyLoadBTrans(" in cube_src
    assert "Q4WyMmadFusedY128(" in cube_src
    assert "aclrtlaunch_qwen4_gdn_wy128_mb_blk_reduce_cube.h" in bridge_src
    assert "aclrtlaunch_qwen4_gdn_wy128_blk_scan_cube.h" in bridge_src
    assert "aclrtlaunch_qwen4_gdn_wy128_prop_vny_cube.h" in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_mbr", [=](aclrtStream _xe_s)' in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_bsc", [=](aclrtStream _xe_s)' in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_vny", [=](aclrtStream _xe_s)' in bridge_src
    assert "const bool emit_cube_scan_io = (g_diag16_out_gm != nullptr);" in k_src
    assert "const bool has_y2 = (y2_gm != nullptr);" in k_src
    assert "Causal half-width (16x64)" in k_src
    assert "self.has_gdn_wy_cube_scan" in ops_src
    assert "self.use_wy_cube_scan" in ops_src
    assert "def select_qwen4_wy_cube_scan_blk_sz(" in ops_src
    assert "_ops.gdn_wy128_mb_blk_reduce_cube(" in ops_src
    assert "_ops.gdn_wy128_blk_scan_cube(" in ops_src
    assert "_ops.gdn_wy128_prop_vny_cube(" in ops_src


def test_qwen4_ascend_pipelined_fia_sync_and_queue_drained_ratchet() -> None:
    """Regression ratchet for #136: depth-1 pipelining must preserve FIA ordering and queue state."""
    from pathlib import Path

    from xengine_worker.models._qwen4_common import Qwen4AscendPipelineSyncState

    class _FakeEvent:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.records = 0

        def record(self) -> None:
            self.records += 1

    class _FakeStream:
        def __init__(self) -> None:
            self.waited: list[int] = []

        def wait_event(self, ev: _FakeEvent) -> None:
            self.waited.append(ev.idx)

    ev0, ev1 = _FakeEvent(0), _FakeEvent(1)
    sync = Qwen4AscendPipelineSyncState((ev0, ev1))
    sync.mark_device_drained()
    us = _FakeStream()

    # Step 1 (prepublished, pending=None): drained on entry, no prior FIA wait, records slot 1
    assert sync.begin_launch() is True
    assert sync.queue_drained is False
    sync.wait_fia_prev_done(us)
    assert us.waited == []
    sync.record_fia_prev_done()
    sync.complete_launch()
    assert sync.fia_has_prev is True
    assert sync.in_flight_steps == 1
    assert ev1.records == 1 and ev0.records == 0

    # Step 2 (prepublished, pending=step 1): waits on slot 1, records slot 0 (no event reuse hazard)
    assert sync.begin_launch() is False
    sync.wait_fia_prev_done(us)
    assert us.waited == [1]
    sync.record_fia_prev_done()
    sync.complete_launch()
    assert sync.in_flight_steps == 2
    assert ev0.records == 1 and ev1.records == 1

    # finish(step 1) while step 2 is still in flight: MUST keep fia_has_prev=True & queue_drained=False
    assert sync.on_step_finished() is False
    assert sync.in_flight_steps == 1
    assert sync.queue_drained is False
    assert sync.fia_has_prev is True

    # Step 3 (terminal step, pending=step 2): MUST NOT bypass TaskQueue and MUST wait on slot 0
    assert sync.begin_launch() is False
    sync.wait_fia_prev_done(us)
    assert us.waited == [1, 0]
    sync.record_fia_prev_done()
    sync.complete_launch()
    assert sync.in_flight_steps == 2
    assert ev1.records == 2

    # finish(step 2): step 3 still in flight
    assert sync.on_step_finished() is False
    assert sync.in_flight_steps == 1
    assert sync.queue_drained is False
    assert sync.fia_has_prev is True

    # finish(step 3): all in-flight steps drained -> safe to reset both flags
    assert sync.on_step_finished() is True
    assert sync.in_flight_steps == 0
    assert sync.queue_drained is True
    assert sync.fia_has_prev is False

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    assert "Qwen4AscendPipelineSyncState" in runner_src
    assert "self._pipeline_sync.wait_fia_prev_done(" in runner_src
    assert "self._pipeline_sync.record_fia_prev_done()" in runner_src
    assert "self._pipeline_sync.on_step_finished()" in runner_src
    assert "self._fia_prev_done = " not in runner_src


def test_qwen4_moe_unpermute_add_shared_wiring_and_ratchet() -> None:
    """Verify fused Ascend C MoE unpermute+shared kernel, bridge, ops wrapper, and runner wiring."""
    from pathlib import Path

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (
        worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp"
    ).read_text(encoding="utf-8")
    ops_src = (
        worker_root / "kernels_ascend" / "qwen4_ascend_ops.py"
    ).read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    assert 'extern "C" __global__ __aicore__ void qwen4_moe_unpermute_add_shared(' in k_src
    assert '#include "aclrtlaunch_qwen4_moe_unpermute_add_shared.h"' in bridge_src
    assert "void xengine_launch_qwen4_moe_unpermute_add_shared(" in bridge_src
    assert 'XENGINE_DISPATCH_STREAM(stream, "xe_q4_moe_unp", [=](aclrtStream _xe_s)' in bridge_src
    assert "self.has_moe_unpermute_add_shared = hasattr(" in ops_src
    assert "def moe_unpermute_add_shared(" in ops_src
    assert "ops.moe_unpermute_add_shared(" in ops_src
    assert "shared_partial=shared_partial," in runner_src
    assert "shared_gate=sg," in runner_src
    assert "out=out_buf," in runner_src


def test_qwen4_batched_wy_prefill_planner_and_wiring() -> None:
    """Verify multi-sequence Pure-BMM WY-128 prefill group planner and Ascend wiring."""
    from pathlib import Path

    from xengine_worker.models._qwen4_common import (
        QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS,
        plan_qwen4_wy_prefill_groups,
    )

    # Single 616-token prompt -> 1 group with K=5, 5 used chunks, tail=104
    g1 = plan_qwen4_wy_prefill_groups(
        [7], [616], [0], graph_ks=QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS
    )
    assert len(g1) == 1
    k, used, max_c, init_s, init_st, meta, keep, slots, s_chunks, vtok = g1[0]
    assert (k, used, max_c, init_s, init_st, vtok) == (5, 5, 5, 7, False, 616)
    assert meta == [0, 128, 128, 128, 256, 128, 384, 128, 512, 104]
    assert keep == [1.0, 1.0, 1.0, 1.0, 1.0]
    assert slots == [7] and s_chunks == [4]

    # 6 x 616 batched fresh prefill -> 1 single K=32 group (30 used chunks + 2 zero-pad)
    g6 = plan_qwen4_wy_prefill_groups(
        [0, 1, 2, 3, 4, 5], [616] * 6, [0] * 6, graph_ks=QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS
    )
    assert len(g6) == 1
    k, used, max_c, init_s, init_st, meta, keep, slots, s_chunks, vtok = g6[0]
    assert (k, used, max_c, init_s, init_st, vtok) == (32, 30, 5, 0, False, 3696)
    assert len(meta) == 64 and meta[-4:] == [0, 0, 0, 0]
    assert [i for i, v in enumerate(keep) if v == 0.0] == [5, 10, 15, 20, 25]
    assert slots == [0, 1, 2, 3, 4, 5] and s_chunks == [4, 9, 14, 19, 24, 29]

    # Continuation sequence (spos > 0) flushes prior group and starts a new group with init_from_state=True
    gm = plan_qwen4_wy_prefill_groups(
        [1, 2, 3], [200, 300, 150], [0, 512, 0], graph_ks=QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS
    )
    assert len(gm) == 2
    assert gm[0][3] == 1 and gm[0][4] is False and gm[0][7] == [1]
    assert gm[1][3] == 2 and gm[1][4] is True and gm[1][7] == [2, 3]
    assert gm[1][6][3] == 0.0  # seq 3 (spos=0) isolated at chunk 3

    # 6 x 616 + 400 (4096-token chunk, 34 chunks) packs into 1 single K=36 group
    g7 = plan_qwen4_wy_prefill_groups(
        [0, 1, 2, 3, 4, 5, 6], [616] * 6 + [400], [0] * 7, graph_ks=QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS
    )
    assert len(g7) == 1
    assert g7[0][0] == 36 and g7[0][1] == 34 and g7[0][9] == 4096

    # Long sequence > max_k*128 splits into chained segments
    gl = plan_qwen4_wy_prefill_groups([9], [5500], [0], graph_ks=QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS)
    assert len(gl) == 2
    assert gl[0][0] == 40 and gl[0][4] is False and gl[0][8] == [39]
    assert gl[1][0] == 4 and gl[1][4] is True and gl[1][8] == [2]

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    ops_src = (
        worker_root / "kernels_ascend" / "qwen4_ascend_ops.py"
    ).read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    assert "GM_ADDR chunk_meta_gm," in k_src
    assert "def qwen4_gdn_wy_prefill_npu(" in ops_src
    assert "wy_prefill_plan" in runner_src
    assert "qwen4_wy_cube_supported(self._soc_version)" in runner_src


def test_qwen4_ascend_950_explicit_nz_int8_weights_contract() -> None:
    """Ratchet: Ascend 950 separates allow_internal_format from explicit FRACTAL_NZ INT8 weights."""
    from pathlib import Path

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    weights_src = (worker_root / "models" / "_qwen4_ascend_weights.py").read_text(encoding="utf-8")
    mtp_src = (worker_root / "models" / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")
    dsv_src = (worker_root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(encoding="utf-8")

    assert "self.use_nz_int8_weights =" in runner_src
    assert 'getattr(self, "use_nz_int8_weights", nz)' in weights_src
    assert "use_nz=nz_i8" in weights_src
    assert 'getattr(r, "use_nz_int8_weights", r.use_nz_weights)' in mtp_src
    assert 'if not _detect_soc_version().startswith("Ascend950"):' in dsv_src


def test_qwen4_qsa_gather_contig_kv_and_mtp_masked_fia_contract() -> None:
    """Ratchet: exact-length contig-KV gather + 32B-aligned masked FIA for MTP-3 graphs."""
    from pathlib import Path

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (
        worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp"
    ).read_text(encoding="utf-8")
    ops_src = (
        worker_root / "kernels_ascend" / "qwen4_ascend_ops.py"
    ).read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")
    mtp_src = (worker_root / "models" / "qwen4_mtp_ascend.py").read_text(encoding="utf-8")

    assert "void qwen4_qsa_gather_contig_kv(" in k_src
    assert "(max_contig_kv & 31) == 0" in k_src
    assert "xengine_launch_qwen4_qsa_gather_contig_kv(" in bridge_src
    assert "def qsa_gather_contig_kv(" in ops_src
    assert "(_raw_contig_pages * self.page_block_tokens) % 32 != 0" in runner_src
    assert "self._fia_contig_mask_buf" in runner_src
    assert "ops.qsa_gather_contig_kv(" in runner_src
    assert "mtp.update_contig_fia_tasks(" in runner_src
    assert "def update_contig_fia_tasks(" in mtp_src
    assert "ops.qsa_gather_contig_kv(" in mtp_src
    assert '"mtp_full_fia_tasks"' in runner_src
    assert '"mtp_tail_fia_tasks"' in runner_src


def test_qwen4_gdn_muladddst_and_delta_rollback_contract() -> None:
    """Ratchet: MulAddDst GDN verify + async single-save S_0 + parallel delta-replay rollback."""
    from pathlib import Path

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    k_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_ascend_kernels.cpp"
    ).read_text(encoding="utf-8")
    mix_src = (
        worker_root / "kernels_ascend" / "csrc" / "qwen4_mix_kernels.cpp"
    ).read_text(encoding="utf-8")
    bridge_src = (
        worker_root / "kernels_ascend" / "csrc" / "torch_bridge.cpp"
    ).read_text(encoding="utf-8")
    ops_src = (
        worker_root / "kernels_ascend" / "qwen4_ascend_ops.py"
    ).read_text(encoding="utf-8")
    runner_src = (worker_root / "models" / "qwen4_ascend.py").read_text(encoding="utf-8")

    assert "AscendC::MulAddDst(" in k_src
    assert "AscendC::MulAddDst(" in mix_src
    assert "GM_ADDR save_ssm_deltas_gm," in k_src
    assert "GM_ADDR save_ssm_deltas_gm," in mix_src
    assert "xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm(" in bridge_src
    assert "xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm(" in bridge_src
    assert "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm(" in bridge_src
    assert "xengine_launch_qwen4_batch_rollback_states_delta(" in bridge_src
    assert "has_gdn_delta_rollback" in ops_src
    assert "self._use_gdn_delta_rollback" in runner_src
    assert "self.save_gdn_ssm_deltas" in runner_src
    assert "gdn_drb=" in runner_src
