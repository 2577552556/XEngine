# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Repeatable Phase-5 Hygon DCU BW1000_H (`gfx936`) GPU numerical & multi-GPU correctness suite.

Validates every Phase-5 kernel on live BW1000_H silicon:
1. HBM-channel-swizzled MMAC MoE (`fc1` K/N swizzle + 256-col pipelined H-swizzled `fc2`) &
   Wave64 warp-scan `align_tiles` across `M in {16, 17, 24, 32, 64, 127, 128}` and
   `inter_local in {64, 128}` (both random routing and extreme single-expert-set skew) plus
   production `M=129` `torch._grouped_mm` dispatch parity against an independent FP32 reference.
2. High-occupancy 16-block-per-head `dcu_qwen35_gdn_prefill_reg_splitv_kernel` (`num_seqs <= 16`)
   and 4-block fallback (`num_seqs = 17`) across `pos == 0` and `pos > 0`, with and without
   `save_slot_ids` checkpoints, checking output, final `ssm_state`, and every saved
   `cached_ssm_state` against an independent FP32 recurrence reference.
3. 8-GPU 2-barrier double-buffered `hsw_allreduce_2shot_db_vec8_bf16_kernel` across 100
   interleaved calls varying between 1-shot (`M=1..16`) and 2-shot DB (`M=24, 32, 48, 64`)
   checking bit-exact `0.0` diff against `torch.distributed.all_reduce`.
"""

from __future__ import annotations

import ctypes
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp

from xengine_worker.dcu_config import DcuRuntimeConfig, host_has_hygon_dcu
from xengine_worker.kernels_dcu.hip_runtime import current_hip_stream_ptr, get_dcu_kernel_library
from xengine_worker.kernels_dcu.hsw_collectives import HswP2pAllReduce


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


def _ref_gdn_prefill_fp32(
    qkv_conv: torch.Tensor,
    qkvzba: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gn_w: torch.Tensor,
    ssm_state: torch.Tensor,
    qsl: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    save_slot_ids: torch.Tensor | None,
    cached_ssm: torch.Tensor | None,
    n_k: int,
    n_v: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    num_seqs = int(qsl.numel()) - 1
    total_rows = int(qsl[-1].item())
    q_dim = n_k * 128
    v_dim = n_v * 128
    conv_dim = 2 * q_dim + v_dim
    ratio = n_v // n_k
    out = torch.zeros((total_rows, v_dim), dtype=torch.float32, device=qkv_conv.device)

    for seq in range(num_seqs):
        qs = int(qsl[seq].item())
        qe = int(qsl[seq + 1].item())
        if qs >= qe:
            continue
        sl = int(req_slots[qs].item())
        if int(positions[qs].item()) == 0:
            ssm_state[sl].zero_()
        for r in range(qs, qe):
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
                g_exp = -float(torch.exp(a_log[vh])) * float(
                    F.softplus(torch.tensor(a_val + float(dt_bias[vh])))
                )
                decay = float(np.exp(g_exp))
                st = ssm_state[sl, vh] * decay
                kv_mem = st @ k
                delta = (v - kv_mem) * beta
                st = st + delta[:, None] * k[None, :]
                ssm_state[sl, vh] = st
                ov = st @ q
                inv_rms = torch.rsqrt((ov * ov).mean() + eps)
                out[r, vh * 128 : (vh + 1) * 128] = (ov * inv_rms) * gn_w.float() * F.silu(z)
            if save_slot_ids is not None and cached_ssm is not None:
                s_slot = int(save_slot_ids[r].item())
                if s_slot >= 0:
                    cached_ssm[s_slot].copy_(ssm_state[sl])
    return out


@pytest.mark.skipif(
    not (host_has_hygon_dcu() and torch.cuda.is_available()),
    reason="Requires Hygon DCU BW1000_H hardware",
)
def test_dcu_phase5_swizzled_mmac_and_m129_grouped_mm_parity() -> None:
    """Verify swizzled MMAC FC1/FC2 + Wave64 align_tiles + M=129 torch._grouped_mm against FP32."""
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    raw = get_dcu_kernel_library("gfx936").raw
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)

    for inter_local in (64, 128):
        torch.manual_seed(500 + inter_local)
        w_gu = (torch.randn(256, 2 * inter_local, 2048, device=dev) * 0.04).to(torch.bfloat16)
        w_dn = (torch.randn(256, 2048, inter_local, device=dev) * 0.04).to(torch.bfloat16)

        for mode in ("random", "extreme_skew"):
            for m in (16, 17, 24, 32, 64, 127, 128):
                x = (torch.randn(m, 2048, device=dev) * 0.1).to(torch.bfloat16)
                if mode == "random":
                    topk_ids = (
                        torch.topk(torch.randn(m, 256, device=dev), 8, dim=-1)
                        .indices.to(torch.int32)
                        .contiguous()
                    )
                else:
                    topk_ids = (
                        torch.tensor([0, 1, 2, 3, 252, 253, 254, 255], dtype=torch.int32, device=dev)
                        .unsqueeze(0)
                        .expand(m, 8)
                        .contiguous()
                    )
                topk_w = torch.softmax(torch.randn(m, 8, device=dev), dim=-1).to(torch.bfloat16)
                sh_out = (torch.randn(m, 2048, device=dev) * 0.1).to(torch.bfloat16)
                sh_s = torch.full((m,), 0.5, dtype=torch.float32, device=dev)
                num_active = m - 1 if m in (17, 32) else m

                num_pairs = m * 8
                max_tiles = num_pairs if num_pairs < 256 else (256 + (num_pairs + 15) // 16)
                sp_buf = torch.full((max_tiles * 16,), -99, dtype=torch.int32, device=dev)
                eid_buf = torch.full((max_tiles,), -99, dtype=torch.int32, device=dev)
                nt_buf = torch.zeros(1, dtype=torch.int32, device=dev)
                mi = torch.full((num_pairs, inter_local), float("nan"), dtype=torch.bfloat16, device=dev)
                po = torch.full((num_pairs, 2048), float("nan"), dtype=torch.bfloat16, device=dev)
                mo = torch.full((m, 2048), float("nan"), dtype=torch.bfloat16, device=dev)

                sp = current_hip_stream_ptr(dev)
                err = int(
                    raw.xengine_dcu_qwen4_moe_tiled_bf16(
                        ctypes.c_void_p(x.data_ptr()),
                        ctypes.c_void_p(w_gu.data_ptr()),
                        ctypes.c_void_p(w_dn.data_ptr()),
                        ctypes.cast(ctypes.c_void_p(topk_ids.data_ptr()), i32p),
                        ctypes.c_void_p(topk_w.data_ptr()),
                        ctypes.c_void_p(sh_out.data_ptr()),
                        ctypes.cast(ctypes.c_void_p(sh_s.data_ptr()), f32p),
                        ctypes.cast(ctypes.c_void_p(sp_buf.data_ptr()), i32p),
                        ctypes.cast(ctypes.c_void_p(eid_buf.data_ptr()), i32p),
                        ctypes.cast(ctypes.c_void_p(nt_buf.data_ptr()), i32p),
                        ctypes.c_void_p(mi.data_ptr()),
                        ctypes.c_void_p(po.data_ptr()),
                        ctypes.c_void_p(mo.data_ptr()),
                        inter_local,
                        m,
                        num_active,
                        max_tiles,
                        sp,
                    )
                )
                assert err == 0
                torch.cuda.synchronize(dev)
                assert not torch.isnan(mo).any(), f"NaN at inter={inter_local} mode={mode} m={m}"
                ref = _ref_moe_fp32(x, w_gu, w_dn, topk_ids, topk_w, sh_out, sh_s, num_active)
                cos = F.cosine_similarity(mo.float().flatten(), ref.flatten(), dim=0).item()
                max_abs = (mo.float() - ref).abs().max().item()
                assert cos > 0.9999 and max_abs < 0.02, (
                    f"MMAC mismatch inter={inter_local} mode={mode} m={m}: cos={cos}, max_abs={max_abs}"
                )

        # Production M=129 torch._grouped_mm path parity against FP32 reference
        if hasattr(torch, "_grouped_mm"):
            m = 129
            num_pairs = m * 8
            x = (torch.randn(m, 2048, device=dev) * 0.1).to(torch.bfloat16)
            topk_ids = (
                torch.topk(torch.randn(m, 256, device=dev), 8, dim=-1)
                .indices.to(torch.int32)
                .contiguous()
            )
            topk_w = torch.softmax(torch.randn(m, 8, device=dev), dim=-1).to(torch.bfloat16)
            sh_out = (torch.randn(m, 2048, device=dev) * 0.1).to(torch.bfloat16)
            sh_s = torch.full((m,), 0.5, dtype=torch.float32, device=dev)
            pair_slot = torch.empty(num_pairs, dtype=torch.int32, device=dev)
            exp_offs = torch.empty(256, dtype=torch.int32, device=dev)
            x_sorted = torch.empty(num_pairs, 2048, dtype=torch.bfloat16, device=dev)
            inter_sorted = torch.empty(num_pairs, inter_local, dtype=torch.bfloat16, device=dev)
            mo = torch.empty(m, 2048, dtype=torch.bfloat16, device=dev)
            sp = current_hip_stream_ptr(dev)
            assert int(
                raw.xengine_dcu_qwen4_moe_grouped_scatter_bf16(
                    ctypes.c_void_p(x.data_ptr()),
                    ctypes.cast(ctypes.c_void_p(topk_ids.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(pair_slot.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(exp_offs.data_ptr()), i32p),
                    ctypes.c_void_p(x_sorted.data_ptr()),
                    m,
                    sp,
                )
            ) == 0
            gu_s = torch._grouped_mm(x_sorted, w_gu.transpose(1, 2), offs=exp_offs)
            assert int(
                raw.xengine_dcu_qwen4_moe_bmm_swiglu_bf16(
                    ctypes.c_void_p(gu_s.data_ptr()),
                    ctypes.c_void_p(inter_sorted.data_ptr()),
                    num_pairs,
                    inter_local,
                    sp,
                )
            ) == 0
            dn_s = torch._grouped_mm(inter_sorted, w_dn.transpose(1, 2), offs=exp_offs)
            assert int(
                raw.xengine_dcu_qwen4_moe_grouped_combine_bf16(
                    ctypes.c_void_p(dn_s.data_ptr()),
                    ctypes.cast(ctypes.c_void_p(pair_slot.data_ptr()), i32p),
                    ctypes.c_void_p(topk_w.data_ptr()),
                    ctypes.c_void_p(sh_out.data_ptr()),
                    ctypes.cast(ctypes.c_void_p(sh_s.data_ptr()), f32p),
                    ctypes.c_void_p(mo.data_ptr()),
                    m,
                    m,
                    sp,
                )
            ) == 0
            torch.cuda.synchronize(dev)
            ref = _ref_moe_fp32(x, w_gu, w_dn, topk_ids, topk_w, sh_out, sh_s, m)
            cos = F.cosine_similarity(mo.float().flatten(), ref.flatten(), dim=0).item()
            assert cos > 0.9999, f"M=129 grouped_mm mismatch inter={inter_local}: cos={cos}"


@pytest.mark.skipif(
    not (host_has_hygon_dcu() and torch.cuda.is_available()),
    reason="Requires Hygon DCU BW1000_H hardware",
)
def test_dcu_phase5_gdn_prefill_reg_splitv_parity() -> None:
    """Verify 16-block GDN verify/prefill (num_seqs<=16) and 4-block fallback (17) vs FP32."""
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    raw = get_dcu_kernel_library("gfx936").raw
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)

    n_k, n_v = 2, 4
    conv_dim = 2 * n_k * 128 + n_v * 128
    stride_qkvzba = conv_dim + n_v * 128 + n_v * 2

    torch.manual_seed(601)
    a_log = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.2
    dt_bias = torch.randn(n_v, dtype=torch.float32, device=dev) * 0.1
    gn_w = (torch.randn(128, device=dev) * 0.2 + 1.0).to(torch.bfloat16)

    for num_seqs in (1, 2, 4, 8, 16, 17):
        for reset_zero in (True, False):
            lens = [4 if (s % 2 == 0) else 3 for s in range(num_seqs)]
            total_rows = sum(lens)
            qsl_list = [0]
            pos_list: list[int] = []
            slot_list: list[int] = []
            save_list: list[int] = []
            nxt_save = 0
            for s, ln in enumerate(lens):
                qsl_list.append(qsl_list[-1] + ln)
                base_p = 0 if reset_zero else 100 + s * 7
                for t in range(ln):
                    pos_list.append(base_p + t)
                    slot_list.append(s)
                    if t < ln - 1 and nxt_save < 64:
                        save_list.append(nxt_save)
                        nxt_save += 1
                    else:
                        save_list.append(-1)

            qsl = torch.tensor(qsl_list, dtype=torch.int32, device=dev)
            pos = torch.tensor(pos_list, dtype=torch.int32, device=dev)
            slots = torch.tensor(slot_list, dtype=torch.int32, device=dev)
            save_ids = torch.tensor(save_list, dtype=torch.int32, device=dev)

            qkv_conv = (torch.randn(total_rows, conv_dim, device=dev) * 0.2).to(torch.bfloat16)
            qkvzba = (torch.randn(total_rows, stride_qkvzba, device=dev) * 0.2).to(torch.bfloat16)
            ssm_init = torch.randn(num_seqs + 2, n_v, 128, 128, dtype=torch.float32, device=dev) * 0.1
            ssm_gpu = ssm_init.clone()
            ssm_ref = ssm_init.clone()
            cached_gpu = torch.full((64, n_v, 128, 128), -999.0, dtype=torch.float32, device=dev)
            cached_ref = cached_gpu.clone()
            gdn_raw = torch.empty(total_rows, n_v, 128, dtype=torch.float32, device=dev)
            out_gpu = torch.empty(total_rows, n_v * 128, dtype=torch.bfloat16, device=dev)

            sp = current_hip_stream_ptr(dev)
            err = int(
                raw.xengine_dcu_qwen35_gdn_prefill_reg_bf16(
                    ctypes.c_void_p(qkv_conv.data_ptr()),
                    ctypes.c_void_p(qkvzba.data_ptr()),
                    ctypes.cast(ctypes.c_void_p(a_log.data_ptr()), f32p),
                    ctypes.cast(ctypes.c_void_p(dt_bias.data_ptr()), f32p),
                    ctypes.c_void_p(gn_w.data_ptr()),
                    ctypes.cast(ctypes.c_void_p(ssm_gpu.data_ptr()), f32p),
                    ctypes.cast(ctypes.c_void_p(qsl.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(pos.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(slots.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(gdn_raw.data_ptr()), f32p),
                    ctypes.c_void_p(out_gpu.data_ptr()),
                    ctypes.cast(ctypes.c_void_p(save_ids.data_ptr()), i32p),
                    ctypes.cast(ctypes.c_void_p(cached_gpu.data_ptr()), f32p),
                    stride_qkvzba,
                    n_k,
                    n_v,
                    num_seqs,
                    total_rows,
                    1e-6,
                    0,
                    sp,
                )
            )
            assert err == 0
            torch.cuda.synchronize(dev)

            out_ref = _ref_gdn_prefill_fp32(
                qkv_conv, qkvzba, a_log, dt_bias, gn_w, ssm_ref,
                qsl, pos, slots, save_ids, cached_ref, n_k, n_v, 1e-6,
            )
            out_err = (out_gpu.float() - out_ref).abs().max().item()
            st_err = (ssm_gpu[:num_seqs] - ssm_ref[:num_seqs]).abs().max().item()
            chk_err = (cached_gpu[:nxt_save] - cached_ref[:nxt_save]).abs().max().item()
            assert out_err < 1.5e-2 and st_err < 1e-4 and chk_err < 1e-4, (
                f"GDN prefill mismatch num_seqs={num_seqs} reset={reset_zero}: "
                f"out={out_err}, st={st_err}, chk={chk_err}"
            )


def _hsw_2shot_db_stress_worker(rank: int, world_size: int, dist_file: str) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    torch.distributed.init_process_group(
        backend="nccl", init_method=f"file://{dist_file}", world_size=world_size, rank=rank
    )
    try:
        cfg = DcuRuntimeConfig.from_env({"XENGINE_DCU_GFX_ARCH": "gfx936"})
        coll = HswP2pAllReduce(
            rank=rank, world_size=world_size, dcu_config=cfg, tp_group=torch.distributed.group.WORLD
        )
        assert coll.p2p_available
        torch.manual_seed(900 + rank)
        base = (torch.randn(96, 2048, device=dev) * 0.1).to(torch.bfloat16)
        # 1. Interleave 1-shot (M<=16) and 2-shot DB (M=24..96 <=384 KiB) with sync
        ms = [32, 64, 1, 48, 16, 64, 32, 96, 8, 32, 64, 24, 1, 64, 32, 4, 96, 64, 32, 16] * 5
        for idx, m in enumerate(ms):
            scale = float((idx % 7) + 1) * 0.125
            x = (base[:m] * scale).to(torch.bfloat16).contiguous()
            out = torch.empty_like(x)
            coll.all_reduce(x, out=out)
            torch.cuda.synchronize(dev)

            ref = x.float()
            torch.distributed.all_reduce(ref, op=torch.distributed.ReduceOp.SUM)
            ref_bf = ref.to(torch.bfloat16)
            diff = (out.float() - ref_bf.float()).abs().max().item()
            assert diff == 0.0, f"HSW 2shot_db race/mismatch rank={rank} step={idx} m={m} diff={diff}"

        # 2. 80 back-to-back async (unsynchronized) 2-shot DB calls alternating M=24 and M=64
        xs_async = [
            (base[: (64 if i % 2 else 24)] * (float((i % 7) + 1) * 0.125))
            .to(torch.bfloat16)
            .contiguous()
            for i in range(80)
        ]
        outs_async = [torch.empty_like(t) for t in xs_async]
        for i in range(80):
            coll.all_reduce(xs_async[i], out=outs_async[i])
        torch.cuda.synchronize(dev)
        for i in range(80):
            ref = xs_async[i].float()
            torch.distributed.all_reduce(ref, op=torch.distributed.ReduceOp.SUM)
            diff = (outs_async[i].float() - ref.to(torch.bfloat16).float()).abs().max().item()
            assert diff == 0.0, f"HSW 2shot_db async mismatch rank={rank} call={i} diff={diff}"

        # 3. UINT32_MAX -> 0 barrier wraparound stress (interleaved M + HIPGraph + 80x async)
        seed_near_wrap = 0xFFFFFFFA  # 6 ticks before UINT32_MAX -> 0 rollover (even for DB slot parity)
        torch.cuda.synchronize(dev)
        torch.distributed.barrier()
        coll.seed_barrier_seq(seed_near_wrap, dev)
        torch.cuda.synchronize(dev)
        torch.distributed.barrier()

        big_base = (torch.randn(512, 2048, device=dev) * 0.1).to(torch.bfloat16)
        wrap_ms = [1, 32, 64, 16, 512, 64, 32, 1, 512, 24, 64, 32, 4, 64, 32, 512]
        for idx, m in enumerate(wrap_ms):
            x = (big_base[:m] * (float((idx % 5) + 1) * 0.25)).to(torch.bfloat16).contiguous()
            out = torch.empty_like(x)
            coll.all_reduce(x, out=out)
            torch.cuda.synchronize(dev)
            ref = x.float()
            torch.distributed.all_reduce(ref, op=torch.distributed.ReduceOp.SUM)
            diff = (out.float() - ref.to(torch.bfloat16).float()).abs().max().item()
            assert diff == 0.0, f"HSW wraparound interleaved mismatch rank={rank} step={idx} m={m} diff={diff}"

        # 3b. HIPGraph replay crossing UINT32_MAX -> 0 across 1-shot + 2-shot DB
        torch.cuda.synchronize(dev)
        torch.distributed.barrier()
        coll.seed_barrier_seq(seed_near_wrap, dev)
        torch.cuda.synchronize(dev)
        torch.distributed.barrier()

        g_in1 = base[:1].contiguous().clone()
        g_out1 = torch.empty_like(g_in1)
        g_in64 = base[:64].contiguous().clone()
        g_out64 = torch.empty_like(g_in64)
        g_in32 = base[:32].contiguous().clone()
        g_out32 = torch.empty_like(g_in32)
        cap_stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(cap_stream):
            coll.all_reduce(g_in1, out=g_out1)
            coll.all_reduce(g_in64, out=g_out64)
            coll.all_reduce(g_in32, out=g_out32)
        cap_stream.synchronize()
        torch.distributed.barrier()
        coll.seed_barrier_seq(seed_near_wrap, dev)
        torch.cuda.synchronize(dev)
        torch.distributed.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            coll.all_reduce(g_in1, out=g_out1)
            coll.all_reduce(g_in64, out=g_out64)
            coll.all_reduce(g_in32, out=g_out32)
        cap_stream.synchronize()
        for rep in range(16):
            scale = float((rep % 5) + 1) * 0.25
            g_in1.copy_((base[:1] * scale).to(torch.bfloat16))
            g_in64.copy_((base[:64] * scale).to(torch.bfloat16))
            g_in32.copy_((base[:32] * scale).to(torch.bfloat16))
            graph.replay()
            torch.cuda.synchronize(dev)
            for lbl, inp, got in (("M1", g_in1, g_out1), ("M64", g_in64, g_out64), ("M32", g_in32, g_out32)):
                ref = inp.float()
                torch.distributed.all_reduce(ref, op=torch.distributed.ReduceOp.SUM)
                diff = (got.float() - ref.to(torch.bfloat16).float()).abs().max().item()
                assert diff == 0.0, f"HSW wraparound HIPGraph mismatch rank={rank} rep={rep} {lbl} diff={diff}"

        # 3c. 80 unsynchronized async 2-shot DB calls crossing UINT32_MAX -> 0
        torch.cuda.synchronize(dev)
        torch.distributed.barrier()
        coll.seed_barrier_seq(seed_near_wrap, dev)
        torch.cuda.synchronize(dev)
        torch.distributed.barrier()
        for i in range(80):
            coll.all_reduce(xs_async[i], out=outs_async[i])
        torch.cuda.synchronize(dev)
        for i in range(80):
            ref = xs_async[i].float()
            torch.distributed.all_reduce(ref, op=torch.distributed.ReduceOp.SUM)
            diff = (outs_async[i].float() - ref.to(torch.bfloat16).float()).abs().max().item()
            assert diff == 0.0, f"HSW wraparound async mismatch rank={rank} call={i} diff={diff}"
        coll.close()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not (host_has_hygon_dcu() and torch.cuda.is_available()),
    reason="Requires Hygon DCU BW1000_H hardware",
)
@pytest.mark.parametrize("world_size", [4, 8])
def test_dcu_phase5_hsw_2shot_db_interleaved_stress(world_size: int) -> None:
    """Stress-test 2-barrier double-buffered 2-shot HSW AllReduce across 100 interleaved calls."""
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires >= {world_size} DCUs")
    with tempfile.TemporaryDirectory(prefix=f"xengine_p5_hsw_tp{world_size}_") as td:
        dist_file = str(Path(td) / "dist_init")
        mp.spawn(_hsw_2shot_db_stress_worker, args=(world_size, dist_file), nprocs=world_size, join=True)
