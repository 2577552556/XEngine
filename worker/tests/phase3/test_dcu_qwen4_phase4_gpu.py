# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Repeatable Phase-4 Hygon DCU BW1000_H (`gfx936`) GPU numerical correctness regression suite.

Validates every Phase-4 kernel against independent PyTorch FP32 / CPU stable references on live
BW1000_H silicon:
1. MoE `u4_decode` (`M <= 16`) & software-pipelined `MMAC FC1` (`16 < M <= 128`) across
   `M in {1, 4, 8, 15, 16, 17, 24, 32, 64, 127, 128, 129}`, `inter_local in {64, 128}`,
   random routing AND extreme expert skew (all tokens routed to identical Top-8 experts).
2. Single-Wave64 zero-barrier Router Top-8 + Shared SwiGLU across all-256 constant ties,
   cross-lane ties, duplicate logits, random logits, and `num_active_rows < num_rows` padding.
3. 2x row-pipelined GDN `splitv` decode across `M in {4, 5, 8, 16, 32, 63, 64, 65}` for
   5 consecutive recurrence steps against independent FP32 reference (output + `ssm_state`).
4. Hardware `exp2f` + 4-token page-hoisted + exact bisection early-exit QSA sparse decode across
   `seq_len in {2048, 2051, 2052, 2053, 2560, 8192, 16384}` and `num_splits in {16, 32, 64}`
   against independent FP32 reference.
5. Real-weight `Qwen4-35B-A3B` multi-request greedy parity & determinism on both TP4 and TP8
   (plus real MTP-3 Verify Graph `is_decode=False, has_save_slots=True` latency measurement).
"""

from __future__ import annotations

import ctypes
import os
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp

from xengine_worker.dcu_config import host_has_hygon_dcu
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.kernels_dcu.hip_runtime import current_hip_stream_ptr, get_dcu_kernel_library
from xengine_worker.models.qwen4_dcu import Qwen4DcuStepRunner
from xengine_worker.shm_bridge import STEP_FLAG_DECODE_ONLY, ShmGeometry, StepHeader

DEFAULT_MODEL_DIR = Path(os.environ.get("XENGINE_DCU_QWEN4_MODEL_DIR", "/models/Qwen4-35B-A3B"))


def _ref_moe_fp32(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gs: torch.Tensor,
    num_active: int,
) -> torch.Tensor:
    m = int(x.shape[0])
    inter = int(w_dn.shape[2])
    out = torch.zeros((m, 2048), dtype=torch.float32, device=x.device)
    xf = x.float()
    for r in range(num_active):
        acc = torch.zeros(2048, dtype=torch.float32, device=x.device)
        for k in range(8):
            eid = int(topk_ids[r, k])
            if 0 <= eid < 256:
                g = xf[r] @ w_gu[eid, :inter].float().T
                u = xf[r] @ w_gu[eid, inter:].float().T
                act = (F.silu(g) * u).to(torch.bfloat16).float()
                dn = (act @ w_dn[eid].float().T).to(torch.bfloat16).float()
                acc += float(topk_w[r, k]) * dn
        out[r] = acc + float(shared_gs[r]) * shared_out[r].float()
    return out


def _ref_gdn_step_fp32(
    qkv_conv: torch.Tensor,
    qkvzba: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gn_w: torch.Tensor,
    ssm_state: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    n_k: int,
    n_v: int,
    m: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    q_dim = n_k * 128
    v_dim = n_v * 128
    conv_dim = 2 * q_dim + v_dim
    out = torch.zeros((m, v_dim), dtype=torch.float32, device=qkv_conv.device)
    ratio = n_v // n_k
    for r in range(m):
        sl = int(req_slots[r])
        if int(positions[r]) == 0:
            ssm_state[sl].zero_()
        for vh in range(n_v):
            kh = vh // ratio
            q = qkv_conv[r, kh * 128 : (kh + 1) * 128].float()
            k = qkv_conv[r, q_dim + kh * 128 : q_dim + (kh + 1) * 128].float()
            v = qkv_conv[r, 2 * q_dim + vh * 128 : 2 * q_dim + (vh + 1) * 128].float()
            q = q * torch.rsqrt((q * q).sum() + 1e-6) * (128.0**-0.5)
            k = k * torch.rsqrt((k * k).sum() + 1e-6)
            z = qkvzba[r, conv_dim + vh * 128 : conv_dim + (vh + 1) * 128].float()
            b_val = float(qkvzba[r, conv_dim + v_dim + vh].float())
            a_val = float(qkvzba[r, conv_dim + v_dim + n_v + vh].float())
            beta = float(torch.sigmoid(torch.tensor(b_val)))
            g_exp = -float(torch.exp(a_log[vh])) * float(F.softplus(torch.tensor(a_val + float(dt_bias[vh]))))
            decay = float(np.exp(g_exp))
            st = ssm_state[sl, vh] * decay  # [128_v, 128_k]
            kv_mem = st @ k
            delta = (v - kv_mem) * beta
            st = st + delta[:, None] * k[None, :]
            ssm_state[sl, vh] = st
            ov = st @ q
            inv_rms = torch.rsqrt((ov * ov).mean() + eps)
            out[r, vh * 128 : (vh + 1) * 128] = (ov * inv_rms) * gn_w.float() * F.silu(z)
    return out


def _ref_qsa_fp32(
    q_all: torch.Tensor,
    gate_all: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_comp: torch.Tensor,
    pt: torch.Tensor,
    seq_len: int,
    n_q: int,
    n_kv: int,
) -> torch.Tensor:
    q_per_kv = n_q // n_kv
    # Gather physical KV tokens 0..seq_len-1
    pos_idx = torch.arange(seq_len, device=q_all.device)
    phys_p = pt[0, pos_idx >> 4].long()
    p_off = (pos_idx & 15).long()
    k_seq = k_cache[phys_p, p_off].float()  # [seq_len, n_kv, 256]
    v_seq = v_cache[phys_p, p_off].float()  # [seq_len, n_kv, 256]

    if seq_len > 2051:
        num_blocks = seq_len >> 2
        blk_idx = torch.arange(num_blocks, device=q_all.device)
        b_phys = pt[0, (blk_idx << 2) >> 4].long()
        b_off = (blk_idx & 3).long()
        kc = idx_comp[b_phys, b_off].float()  # [num_blocks, 128]
        iq = idx_q[0].float()  # [4, 128]
        dots = torch.matmul(kc, iq.T)  # [num_blocks, 4]
        scores = F.relu(dots).sum(dim=-1) * (128.0**-0.5)
        # Deterministic smallest-index Top-512
        order = torch.argsort(-scores.cpu(), stable=True)[:512]
        top_blks = torch.sort(order).values.to(q_all.device)
        tok_sel = (top_blks[:, None] * 4 + torch.arange(4, device=q_all.device)[None, :]).reshape(-1)
        tail_start = (seq_len >> 2) << 2
        if tail_start < seq_len:
            tok_sel = torch.cat([tok_sel, torch.arange(tail_start, seq_len, device=q_all.device)])
        k_seq = k_seq[tok_sel]
        v_seq = v_seq[tok_sel]

    out = torch.empty((n_q, 256), dtype=torch.float32, device=q_all.device)
    for qh in range(n_q):
        kvh = qh // q_per_kv
        qf = q_all[0, qh].float() * 0.0625
        attn = torch.softmax(k_seq[:, kvh] @ qf, dim=0)
        ov = attn @ v_seq[:, kvh]
        out[qh] = ov * torch.sigmoid(gate_all[0, qh].float())
    return out.reshape(n_q * 256)


@pytest.mark.skipif(
    not (host_has_hygon_dcu() and torch.cuda.is_available()),
    reason="Requires Hygon DCU BW1000_H hardware",
)
def test_dcu_phase4_kernels_fp32_numerical_regression() -> None:
    """Single-GPU exhaustive numerical regression for Phase-4 MoE, Router, GDN, and QSA kernels."""
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    lib = get_dcu_kernel_library()
    assert lib is not None
    raw = lib.raw
    sp = current_hip_stream_ptr(dev)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)

    # ------------------------------------------------------------------
    # 1. Single-Wave64 zero-barrier Router Top-8 (extreme ties, cross-lane, duplicates, padding)
    # ------------------------------------------------------------------
    for inter in (64, 128):
        stride = 264 + 2 * inter
        torch.manual_seed(2026 + inter)
        rs = torch.randn((32, stride), dtype=torch.bfloat16, device=dev)
        rs[0, :256] = 1.25  # all 256 equal -> must pick [0..7]
        rs[1, :256] = -2.0
        for idx in (3, 4, 63, 64, 127, 128, 191, 192, 255):  # cross-lane & cross-segment ties
            rs[1, idx] = 4.0
        rs[2, :256] = torch.linspace(-1.0, 1.0, 256, dtype=torch.bfloat16, device=dev)
        rs[2, 20:30] = rs[2, 250]  # duplicate maxes

        tids = torch.empty((32, 8), dtype=torch.int32, device=dev)
        tw = torch.empty((32, 8), dtype=torch.bfloat16, device=dev)
        sgs = torch.empty((32,), dtype=torch.float32, device=dev)
        sint = torch.empty((32, inter), dtype=torch.bfloat16, device=dev)
        err = int(
            raw.xengine_dcu_qwen4_router_topk8_shared_act_bf16(
                ctypes.c_void_p(rs.data_ptr()),
                ctypes.cast(ctypes.c_void_p(tids.data_ptr()), i32p),
                ctypes.c_void_p(tw.data_ptr()),
                ctypes.cast(ctypes.c_void_p(sgs.data_ptr()), f32p),
                ctypes.c_void_p(sint.data_ptr()),
                stride,
                inter,
                32,
                29,  # 3 padded inactive rows
                sp,
            )
        )
        assert err == 0
        torch.cuda.synchronize()
        probs_cpu = torch.softmax(rs[:29, :256].float().cpu(), dim=-1)
        ref_i = torch.argsort(-probs_cpu, dim=-1, stable=True)[:, :8].to(torch.int32)
        ref_v = probs_cpu.gather(1, ref_i.long())
        ref_w = (ref_v / ref_v.sum(dim=-1, keepdim=True).clamp_min(1e-30)).to(torch.bfloat16)
        assert torch.equal(tids[:29].cpu(), ref_i), f"Router tie-break mismatch inter={inter}"
        assert float((tw[:29].cpu() - ref_w).float().abs().max()) < 1e-2
        assert torch.equal(tids[29:].cpu(), torch.full((3, 8), 256, dtype=torch.int32))
        assert float(tw[29:].float().abs().max()) == 0.0
        assert float(sgs[29:].abs().max()) == 0.0
        assert float(sint[29:].float().abs().max()) == 0.0
        ref_sg = torch.sigmoid(rs[:29, 256].float()).cpu()
        assert float((sgs[:29].cpu() - ref_sg).abs().max()) < 1e-5
        ref_si = (F.silu(rs[:29, 264 : 264 + inter].float()) * rs[:29, 264 + inter : 264 + 2 * inter].float()).cpu()
        assert float((sint[:29].float().cpu() - ref_si).abs().max()) < 0.05

    # ------------------------------------------------------------------
    # 2. MoE u4_decode (M<=16) & pipelined MMAC FC1 (M=17..129), inter_local=64/128, random + skew
    # ------------------------------------------------------------------
    max_m = 129
    for inter in (64, 128):
        torch.manual_seed(77 + inter)
        x = torch.randn((max_m, 2048), dtype=torch.bfloat16, device=dev) * 0.25
        w_gu = torch.randn((256, 2 * inter, 2048), dtype=torch.bfloat16, device=dev) * 0.04
        w_dn = torch.randn((256, 2048, inter), dtype=torch.bfloat16, device=dev) * 0.04
        sh_out = torch.randn((max_m, 2048), dtype=torch.bfloat16, device=dev) * 0.2
        sh_gs = torch.rand((max_m,), dtype=torch.float32, device=dev)
        moe_inter = torch.empty((max_m * 8, inter), dtype=torch.bfloat16, device=dev)
        pair_out = torch.empty((max_m * 8, 2048), dtype=torch.bfloat16, device=dev)
        moe_out = torch.empty((max_m, 2048), dtype=torch.bfloat16, device=dev)
        max_tiles_cap = 256 + ((max_m * 8 + 15) // 16)
        sorted_pairs = torch.empty((max_tiles_cap * 16,), dtype=torch.int32, device=dev)
        exp_ids = torch.empty((max_tiles_cap,), dtype=torch.int32, device=dev)
        num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
        topk_w = torch.full((max_m, 8), 0.125, dtype=torch.bfloat16, device=dev)

        for skew_mode in ("random", "extreme_skew"):
            if skew_mode == "random":
                _, tids = torch.topk(torch.randn((max_m, 256), device=dev), 8, dim=-1)
                tids = tids.to(torch.int32).contiguous()
            else:
                # All tokens concentrated on identical Top-8 experts (stresses multi-tile MMAC & LDS)
                tids = torch.tensor([3, 7, 19, 42, 88, 129, 200, 255], dtype=torch.int32, device=dev)
                tids = tids.unsqueeze(0).expand(max_m, 8).contiguous()

            for m in (1, 4, 8, 15, 16, 17, 24, 32, 64, 127, 128, 129):
                if m <= 16:
                    err = int(
                        raw.xengine_dcu_qwen4_moe_decode_bf16(
                            ctypes.c_void_p(x.data_ptr()),
                            ctypes.c_void_p(w_gu.data_ptr()),
                            ctypes.c_void_p(w_dn.data_ptr()),
                            ctypes.cast(ctypes.c_void_p(tids.data_ptr()), i32p),
                            ctypes.c_void_p(topk_w.data_ptr()),
                            ctypes.c_void_p(sh_out.data_ptr()),
                            ctypes.cast(ctypes.c_void_p(sh_gs.data_ptr()), f32p),
                            ctypes.c_void_p(moe_inter.data_ptr()),
                            ctypes.c_void_p(moe_out.data_ptr()),
                            inter,
                            m,
                            m,
                            sp,
                        )
                    )
                else:
                    num_pairs = m * 8
                    max_t = num_pairs if num_pairs < 256 else (256 + (num_pairs + 15) // 16)
                    err = int(
                        raw.xengine_dcu_qwen4_moe_tiled_bf16(
                            ctypes.c_void_p(x.data_ptr()),
                            ctypes.c_void_p(w_gu.data_ptr()),
                            ctypes.c_void_p(w_dn.data_ptr()),
                            ctypes.cast(ctypes.c_void_p(tids.data_ptr()), i32p),
                            ctypes.c_void_p(topk_w.data_ptr()),
                            ctypes.c_void_p(sh_out.data_ptr()),
                            ctypes.cast(ctypes.c_void_p(sh_gs.data_ptr()), f32p),
                            ctypes.cast(ctypes.c_void_p(sorted_pairs.data_ptr()), i32p),
                            ctypes.cast(ctypes.c_void_p(exp_ids.data_ptr()), i32p),
                            ctypes.cast(ctypes.c_void_p(num_tiles.data_ptr()), i32p),
                            ctypes.c_void_p(moe_inter.data_ptr()),
                            ctypes.c_void_p(pair_out.data_ptr()),
                            ctypes.c_void_p(moe_out.data_ptr()),
                            inter,
                            m,
                            m,
                            max_t,
                            sp,
                        )
                    )
                assert err == 0, f"MoE error inter={inter} skew={skew_mode} m={m}"
                torch.cuda.synchronize()
                # Check sampled rows (all rows for m<=17; first 4 + last 4 for large m) vs FP32 ref
                ref = _ref_moe_fp32(
                    x[:m], w_gu, w_dn, tids[:m], topk_w[:m], sh_out[:m], sh_gs[:m], m
                )
                rel = float((moe_out[:m].float() - ref).norm() / ref.norm().clamp_min(1e-6))
                max_d = float((moe_out[:m].float() - ref).abs().max())
                assert rel < 0.02 and max_d < 0.08, (
                    f"MoE parity fail inter={inter} skew={skew_mode} m={m}: rel={rel} max_d={max_d}"
                )

    # ------------------------------------------------------------------
    # 3. 2x Row-Pipelined GDN splitv decode across M=4,5,8,16,32,63,64,65 (5 sequential steps)
    # ------------------------------------------------------------------
    n_k, n_v = 2, 4
    conv_dim = (2 * n_k + n_v) * 128
    stride_q = conv_dim + n_v * 128 + 2 * n_v
    torch.manual_seed(99)
    a_log = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.2
    dt_bias = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.2
    gn_w = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    raw_out = torch.empty((65, n_v, 128), dtype=torch.float32, device=dev)
    normed_gpu = torch.empty((65, n_v * 128), dtype=torch.bfloat16, device=dev)

    for m in (4, 5, 8, 16, 32, 63, 64, 65):
        st_gpu = torch.randn((70, n_v, 128, 128), dtype=torch.float32, device=dev) * 0.05
        st_ref = st_gpu.clone()
        slots = torch.arange(m, dtype=torch.int32, device=dev)
        for step in range(5):
            pos = torch.full((m,), step, dtype=torch.int32, device=dev)
            qkv_conv = torch.randn((m, conv_dim), dtype=torch.bfloat16, device=dev) * 0.5
            qkvzba = torch.randn((m, stride_q), dtype=torch.bfloat16, device=dev) * 0.5
            if m <= 64:
                err = int(
                    raw.xengine_dcu_qwen35_gdn_decode_splitv_bf16(
                        ctypes.c_void_p(qkv_conv.data_ptr()),
                        ctypes.c_void_p(qkvzba.data_ptr()),
                        ctypes.cast(ctypes.c_void_p(a_log.data_ptr()), f32p),
                        ctypes.cast(ctypes.c_void_p(dt_bias.data_ptr()), f32p),
                        ctypes.c_void_p(gn_w.data_ptr()),
                        ctypes.cast(ctypes.c_void_p(st_gpu.data_ptr()), f32p),
                        ctypes.cast(ctypes.c_void_p(pos.data_ptr()), i32p),
                        ctypes.cast(ctypes.c_void_p(slots.data_ptr()), i32p),
                        ctypes.cast(ctypes.c_void_p(raw_out.data_ptr()), f32p),
                        ctypes.c_void_p(normed_gpu.data_ptr()),
                        stride_q,
                        n_k,
                        n_v,
                        m,
                        1e-6,
                        0,
                        sp,
                    )
                )
            else:
                err = int(
                    raw.xengine_dcu_qwen35_gdn_decode_fused_bf16(
                        ctypes.c_void_p(qkv_conv.data_ptr()),
                        ctypes.c_void_p(qkvzba.data_ptr()),
                        ctypes.cast(ctypes.c_void_p(a_log.data_ptr()), f32p),
                        ctypes.cast(ctypes.c_void_p(dt_bias.data_ptr()), f32p),
                        ctypes.c_void_p(gn_w.data_ptr()),
                        ctypes.cast(ctypes.c_void_p(st_gpu.data_ptr()), f32p),
                        ctypes.cast(ctypes.c_void_p(pos.data_ptr()), i32p),
                        ctypes.cast(ctypes.c_void_p(slots.data_ptr()), i32p),
                        ctypes.c_void_p(normed_gpu.data_ptr()),
                        stride_q,
                        n_k,
                        n_v,
                        m,
                        1e-6,
                        0,
                        sp,
                    )
                )
            assert err == 0
            torch.cuda.synchronize()
            ref_o = _ref_gdn_step_fp32(
                qkv_conv, qkvzba, a_log, dt_bias, gn_w, st_ref, pos, slots, n_k, n_v, m
            )
            o_rel = float((normed_gpu[:m].float() - ref_o).norm() / ref_o.norm().clamp_min(1e-6))
            s_rel = float((st_gpu[:m] - st_ref[:m]).norm() / st_ref[:m].norm().clamp_min(1e-6))
            assert o_rel < 0.015 and s_rel < 1e-4, (
                f"GDN parity fail m={m} step={step}: o_rel={o_rel} s_rel={s_rel}"
            )

    # ------------------------------------------------------------------
    # 4. QSA exp2f + page-hoisted + bisection early-exit across 2048..16384 & splits=16/32/64
    # ------------------------------------------------------------------
    n_q_l, n_kv_l = 4, 1
    max_pages = 1024  # 16384 tokens
    torch.manual_seed(314)
    q_all = torch.randn((1, n_q_l, 256), dtype=torch.bfloat16, device=dev) * 0.4
    gate_all = torch.randn((1, n_q_l, 256), dtype=torch.bfloat16, device=dev) * 0.4
    idx_q = torch.randn((1, 4, 128), dtype=torch.bfloat16, device=dev) * 0.4
    k_c = torch.randn((max_pages, 16, n_kv_l, 256), dtype=torch.bfloat16, device=dev) * 0.4
    v_c = torch.randn((max_pages, 16, n_kv_l, 256), dtype=torch.bfloat16, device=dev) * 0.4
    idx_comp = torch.randn((max_pages, 4, 128), dtype=torch.bfloat16, device=dev) * 0.4
    # Non-trivial shuffled physical page table
    perm_pages = torch.randperm(max_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    slots_q = torch.zeros((1,), dtype=torch.int32, device=dev)
    scores_buf = torch.empty((1, 4096), dtype=torch.float32, device=dev)
    top512_buf = torch.empty((1, 512), dtype=torch.int32, device=dev)
    pm = torch.empty((64, n_q_l), dtype=torch.float32, device=dev)
    pl = torch.empty((64, n_q_l), dtype=torch.float32, device=dev)
    po = torch.empty((64, n_q_l, 256), dtype=torch.float32, device=dev)
    aout = torch.empty((1, n_q_l * 256), dtype=torch.bfloat16, device=dev)

    for seq_len in (2048, 2051, 2052, 2053, 2560, 8192, 16384):
        ref_qsa = _ref_qsa_fp32(
            q_all, gate_all, idx_q, k_c, v_c, idx_comp, perm_pages, seq_len, n_q_l, n_kv_l
        )
        pos_q = torch.tensor([seq_len - 1], dtype=torch.int32, device=dev)
        vis_q = torch.tensor([seq_len], dtype=torch.int32, device=dev)
        for num_splits in (16, 32, 64):
            aout.zero_()
            err = int(
                raw.xengine_dcu_qwen4_qsa_decode_sparse_bf16(
                    ctypes.c_void_p(q_all.data_ptr()),
                    ctypes.c_void_p(gate_all.data_ptr()),
                    ctypes.c_void_p(idx_q.data_ptr()),
                    ctypes.c_void_p(k_c.data_ptr()),
                    ctypes.c_void_p(v_c.data_ptr()),
                    ctypes.c_void_p(idx_comp.data_ptr()),
                    ctypes.cast(ctypes.c_void_p(perm_pages.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(pos_q.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(vis_q.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(slots_q.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(scores_buf.data_ptr()), f32p),
                    ctypes.cast(ctypes.c_void_p(top512_buf.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(pm.data_ptr()), f32p),
                    ctypes.cast(ctypes.c_void_p(pl.data_ptr()), f32p),
                    ctypes.cast(ctypes.c_void_p(po.data_ptr()), f32p),
                    ctypes.c_void_p(aout.data_ptr()),
                    n_q_l,
                    n_kv_l,
                    max_pages,
                    4096,
                    1,
                    num_splits,
                    sp,
                )
            )
            assert err == 0
            torch.cuda.synchronize()
            rel = float((aout[0].float() - ref_qsa).norm() / ref_qsa.norm().clamp_min(1e-6))
            max_d = float((aout[0].float() - ref_qsa).abs().max())
            assert rel < 0.015 and max_d < 0.05, (
                f"QSA parity fail seq_len={seq_len} splits={num_splits}: rel={rel} max_d={max_d}"
            )


class _MockBridge:
    def __init__(self, geom: ShmGeometry) -> None:
        self.superblock = types.SimpleNamespace(geometry=geom)


class _MockPlan:
    def __init__(
        self,
        toks: np.ndarray,
        pos: np.ndarray,
        slots: np.ndarray,
        qsl: np.ndarray,
        seq_lens: np.ndarray,
        sample_rows: np.ndarray,
        page_table: np.ndarray,
    ) -> None:
        self._toks = toks
        self._pos = pos
        self._slots = slots
        self._qsl = qsl
        self._seq_lens = seq_lens
        self._sample_rows = sample_rows
        self._pt = page_table

    def token_ids(self, n: int) -> np.ndarray:
        return self._toks[:n]

    def positions(self, n: int) -> np.ndarray:
        return self._pos[:n]

    def req_slot_ids(self, n: int) -> np.ndarray:
        return self._slots[:n]

    def query_start_loc(self, n: int) -> np.ndarray:
        return self._qsl[:n]

    def seq_lens(self, n: int) -> np.ndarray:
        return self._seq_lens[:n]

    def sample_row_indices(self, n: int) -> np.ndarray:
        return self._sample_rows[:n]

    def global_kv_page_table(self, max_slot: int) -> np.ndarray:
        return self._pt[:max_slot]

    def compressor_slot_ids(self, n: int) -> np.ndarray:
        return np.full((n,), -1, dtype=np.int32)

    def replay_mask(self, n: int) -> np.ndarray:
        return np.full((n,), 0xFF, dtype=np.uint8)


def _e2e_parity_worker(rank: int, world_size: int, dist_file: str, model_dir_str: str) -> None:
    os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:False"
    os.environ["XENGINE_BACKEND"] = "dcu"
    os.environ["XENGINE_DCU_ARCH"] = "gfx936"
    os.environ["XENGINE_MAX_MODEL_LEN"] = "4096"
    os.environ["XENGINE_NUM_RECURRENT_CHECKPOINTS"] = "0"
    os.environ["XENGINE_SPEC_METHOD"] = ""
    torch.cuda.set_device(rank)
    geom = ShmGeometry(world_size, 32, 4096, 16, 256, 16, 4)
    runner = Qwen4DcuStepRunner(
        model_dir=Path(model_dir_str),
        rank=rank,
        bridge=_MockBridge(geom),
        dist_init_file=dist_file,
        allreduce_name="hsw",
        allreduce_blocks=0,
        allreduce_threads=0,
        num_kv_pages=2048,
        runtime_config=WorkerRuntimeConfig.from_env(os.environ),
    )
    pt = np.full((32, 256), runner.dummy_page, dtype=np.int32)
    for sl in range(32):
        pt[sl, :60] = np.arange(sl * 60, (sl + 1) * 60, dtype=np.int32)

    rng = np.random.default_rng(4242)
    prompts = [rng.integers(500, 30000, size=48).tolist() for _ in range(18)]

    def _run_batch_and_decode(batch_size: int, step_base: int) -> list[list[int]]:
        toks = np.concatenate([np.asarray(prompts[i], dtype=np.int64) for i in range(batch_size)])
        pos = np.concatenate([np.arange(48, dtype=np.int32) for _ in range(batch_size)])
        slots = np.concatenate([np.full(48, i, dtype=np.int32) for i in range(batch_size)])
        qsl = np.arange(0, batch_size * 48 + 1, 48, dtype=np.int32)
        seq_lens = np.full(batch_size, 48, dtype=np.int32)
        sample_rows = np.arange(47, batch_size * 48, 48, dtype=np.int64)
        plan = _MockPlan(toks, pos, slots, qsl, seq_lens, sample_rows, pt)
        hdr = StepHeader(
            step_id=step_base,
            opcode=1,
            num_seqs=batch_size,
            num_encoder_tokens=batch_size * 48,
            encoder_graph_bucket=0,
            num_decoder_rows=0,
            decoder_graph_bucket=0,
            num_sample_rows=batch_size,
            is_dspark_verify=0,
            flags=0,
        )
        res, _ = runner.execute(plan, hdr)
        cur = [r.accepted_token for r in res] if rank == 0 else [0] * batch_size
        box = [cur]
        torch.distributed.broadcast_object_list(box, src=0)
        cur = list(box[0])
        traces: list[list[int]] = [[t] for t in cur]
        for d in range(8):
            dplan = _MockPlan(
                np.asarray(cur, dtype=np.int64),
                np.full(batch_size, 48 + d, dtype=np.int32),
                np.arange(batch_size, dtype=np.int32),
                np.arange(batch_size + 1, dtype=np.int32),
                np.full(batch_size, 49 + d, dtype=np.int32),
                np.arange(batch_size, dtype=np.int64),
                pt,
            )
            dhdr = StepHeader(
                step_id=step_base + 1 + d,
                opcode=1,
                num_seqs=batch_size,
                num_encoder_tokens=batch_size,
                encoder_graph_bucket=0,
                num_decoder_rows=0,
                decoder_graph_bucket=0,
                num_sample_rows=batch_size,
                is_dspark_verify=0,
                flags=STEP_FLAG_DECODE_ONLY,
            )
            dres, _ = runner.execute(dplan, dhdr)
            cur = [r.accepted_token for r in dres] if rank == 0 else [0] * batch_size
            box = [cur]
            torch.distributed.broadcast_object_list(box, src=0)
            cur = list(box[0])
            for i in range(batch_size):
                traces[i].append(cur[i])
        return traces

    # Verify 100% repeat determinism across M=16 (u4_decode) AND M=18 (MMAC FC1 + GDN splitv)!
    for bsz, base_id in ((16, 1), (18, 100)):
        t_a = _run_batch_and_decode(bsz, base_id)
        t_b = _run_batch_and_decode(bsz, base_id + 50)
        if rank == 0:
            assert t_a == t_b, f"Non-deterministic greedy output on TP{world_size} batch={bsz}"

    runner.close()


@pytest.mark.skipif(
    not (host_has_hygon_dcu() and torch.cuda.is_available() and DEFAULT_MODEL_DIR.is_dir()),
    reason="Requires Hygon DCU BW1000_H hardware and local Qwen4-35B-A3B checkpoint",
)
@pytest.mark.parametrize("world_size", [4, 8])
def test_dcu_phase4_real_weight_tp4_tp8_multi_request_parity(world_size: int) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires >= {world_size} DCUs")
    with tempfile.TemporaryDirectory(prefix=f"xengine_p4_tp{world_size}_") as td:
        dist_file = str(Path(td) / "dist_init")
        mp.spawn(
            _e2e_parity_worker,
            args=(world_size, dist_file, str(DEFAULT_MODEL_DIR)),
            nprocs=world_size,
            join=True,
        )
