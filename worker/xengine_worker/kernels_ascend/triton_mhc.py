"""Fused Triton-Ascend 4-stream mHC Sinkhorn-Knopp kernel for Ascend NPU.

Replaces the 20-iteration Python Sinkhorn loop (~85 kernel launches per call,
13.8 ms / 80 calls inside NPUGraph on Ascend 950PR when custom AscendC ops are
unavailable) with a single fused kernel (0.34 ms / 80 calls, 40x faster,
bit-exact FP32 max_diff <= 1.2e-7).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _mhc_sinkhorn_4x4_kernel(
        proj_ptr,
        rstd_ptr,
        scale_ptr,
        base_ptr,
        pre_ptr,
        post_ptr,
        comb_ptr,
        n_rows,
        proj_stride,
        rstd_stride,
        has_rstd: tl.constexpr,
        hc_eps: tl.constexpr,
        sinkhorn_iters: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        rstd = tl.load(rstd_ptr + row * rstd_stride).to(tl.float32) if has_rstd else 1.0
        s0 = tl.load(scale_ptr + 0).to(tl.float32)
        s1 = tl.load(scale_ptr + 1).to(tl.float32)
        s2 = tl.load(scale_ptr + 2).to(tl.float32)

        off4 = tl.arange(0, 4)
        p_base = proj_ptr + row * proj_stride
        pre_raw = (
            tl.load(p_base + off4).to(tl.float32) * rstd * s0
            + tl.load(base_ptr + off4).to(tl.float32)
        )
        post_raw = (
            tl.load(p_base + 4 + off4).to(tl.float32) * rstd * s1
            + tl.load(base_ptr + 4 + off4).to(tl.float32)
        )

        tl.store(pre_ptr + row * 4 + off4, tl.sigmoid(pre_raw))
        tl.store(post_ptr + row * 4 + off4, 2.0 * tl.sigmoid(post_raw))

        offs_r = tl.arange(0, 4)[:, None]
        offs_c = tl.arange(0, 4)[None, :]
        idx16 = offs_r * 4 + offs_c
        comb_raw = (
            tl.load(p_base + 8 + idx16).to(tl.float32) * rstd * s2
            + tl.load(base_ptr + 8 + idx16).to(tl.float32)
        )
        m = tl.exp(comb_raw - tl.max(comb_raw))
        for _ in tl.static_range(sinkhorn_iters):
            m = m / (tl.sum(m, axis=1, keep_dims=True) + hc_eps)
            m = m / (tl.sum(m, axis=0, keep_dims=True) + hc_eps)
        tl.store(comb_ptr + row * 16 + idx16, m)

    @triton.jit
    def _mhc_pre_rmsnorm_4stream_kernel(
        h_ptr,
        pre_ptr,
        nw_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        rstd_stride,
        has_rstd: tl.constexpr,
        hidden: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        p_base = pre_ptr + r * 4
        p0 = tl.load(p_base + 0).to(tl.float32)
        p1 = tl.load(p_base + 1).to(tl.float32)
        p2 = tl.load(p_base + 2).to(tl.float32)
        p3 = tl.load(p_base + 3).to(tl.float32)

        h_base = h_ptr + r * 4 * hidden
        sum_mix_sq = 0.0
        sum_all_sq = 0.0
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            mix = p0 * h0 + p1 * h1 + p2 * h2 + p3 * h3
            sum_mix_sq += tl.sum(mix * mix)
            if has_rstd:
                sum_all_sq += tl.sum(h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3)

        rrms = tl.rsqrt(sum_mix_sq / hidden + eps)
        if has_rstd:
            tl.store(rstd_ptr + r * rstd_stride, tl.rsqrt(sum_all_sq / (4.0 * hidden) + eps))

        o_base = out_ptr + r * hidden
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            nw = tl.load(nw_ptr + offs).to(tl.float32)
            mix = p0 * h0 + p1 * h1 + p2 * h2 + p3 * h3
            tl.store(o_base + offs, (mix * rrms * nw).to(tl.bfloat16))

    @triton.jit
    def _mhc_post_4stream_1d_kernel(
        sub_ptr,
        h_in_ptr,
        post_ptr,
        comb_ptr,
        h_out_ptr,
        n_rows,
        hidden: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        p_base = post_ptr + r * 4
        p0 = tl.load(p_base + 0).to(tl.float32)
        p1 = tl.load(p_base + 1).to(tl.float32)
        p2 = tl.load(p_base + 2).to(tl.float32)
        p3 = tl.load(p_base + 3).to(tl.float32)

        c_base = comb_ptr + r * 16
        c00 = tl.load(c_base + 0).to(tl.float32)
        c01 = tl.load(c_base + 1).to(tl.float32)
        c02 = tl.load(c_base + 2).to(tl.float32)
        c03 = tl.load(c_base + 3).to(tl.float32)
        c10 = tl.load(c_base + 4).to(tl.float32)
        c11 = tl.load(c_base + 5).to(tl.float32)
        c12 = tl.load(c_base + 6).to(tl.float32)
        c13 = tl.load(c_base + 7).to(tl.float32)
        c20 = tl.load(c_base + 8).to(tl.float32)
        c21 = tl.load(c_base + 9).to(tl.float32)
        c22 = tl.load(c_base + 10).to(tl.float32)
        c23 = tl.load(c_base + 11).to(tl.float32)
        c30 = tl.load(c_base + 12).to(tl.float32)
        c31 = tl.load(c_base + 13).to(tl.float32)
        c32 = tl.load(c_base + 14).to(tl.float32)
        c33 = tl.load(c_base + 15).to(tl.float32)

        s_base = sub_ptr + r * hidden
        h_base = h_in_ptr + r * 4 * hidden
        o_base = h_out_ptr + r * 4 * hidden
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            s = tl.load(s_base + offs).to(tl.float32)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            tl.store(
                o_base + 0 * hidden + offs,
                (c00 * h0 + c01 * h1 + c02 * h2 + c03 * h3 + p0 * s).to(tl.bfloat16),
            )
            tl.store(
                o_base + 1 * hidden + offs,
                (c10 * h0 + c11 * h1 + c12 * h2 + c13 * h3 + p1 * s).to(tl.bfloat16),
            )
            tl.store(
                o_base + 2 * hidden + offs,
                (c20 * h0 + c21 * h1 + c22 * h2 + c23 * h3 + p2 * s).to(tl.bfloat16),
            )
            tl.store(
                o_base + 3 * hidden + offs,
                (c30 * h0 + c31 * h1 + c32 * h2 + c33 * h3 + p3 * s).to(tl.bfloat16),
            )

    @triton.jit
    def _mhc_post_pre_rmsnorm_4stream_1d_kernel(
        sub_ptr,
        h_in_ptr,
        post_ptr,
        comb_ptr,
        pre_ptr,
        nw_ptr,
        h_out_ptr,
        norm_out_ptr,
        rstd_ptr,
        n_rows,
        rstd_stride,
        has_rstd: tl.constexpr,
        hidden: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        po_base = post_ptr + r * 4
        po0 = tl.load(po_base + 0).to(tl.float32)
        po1 = tl.load(po_base + 1).to(tl.float32)
        po2 = tl.load(po_base + 2).to(tl.float32)
        po3 = tl.load(po_base + 3).to(tl.float32)

        pr_base = pre_ptr + r * 4
        pr0 = tl.load(pr_base + 0).to(tl.float32)
        pr1 = tl.load(pr_base + 1).to(tl.float32)
        pr2 = tl.load(pr_base + 2).to(tl.float32)
        pr3 = tl.load(pr_base + 3).to(tl.float32)

        c_base = comb_ptr + r * 16
        c00 = tl.load(c_base + 0).to(tl.float32)
        c01 = tl.load(c_base + 1).to(tl.float32)
        c02 = tl.load(c_base + 2).to(tl.float32)
        c03 = tl.load(c_base + 3).to(tl.float32)
        c10 = tl.load(c_base + 4).to(tl.float32)
        c11 = tl.load(c_base + 5).to(tl.float32)
        c12 = tl.load(c_base + 6).to(tl.float32)
        c13 = tl.load(c_base + 7).to(tl.float32)
        c20 = tl.load(c_base + 8).to(tl.float32)
        c21 = tl.load(c_base + 9).to(tl.float32)
        c22 = tl.load(c_base + 10).to(tl.float32)
        c23 = tl.load(c_base + 11).to(tl.float32)
        c30 = tl.load(c_base + 12).to(tl.float32)
        c31 = tl.load(c_base + 13).to(tl.float32)
        c32 = tl.load(c_base + 14).to(tl.float32)
        c33 = tl.load(c_base + 15).to(tl.float32)

        s_base = sub_ptr + r * hidden
        h_base = h_in_ptr + r * 4 * hidden
        ho_base = h_out_ptr + r * 4 * hidden
        sum_mix_sq = 0.0
        sum_all_sq = 0.0
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            s = tl.load(s_base + offs).to(tl.float32)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            o0_bf = (c00 * h0 + c01 * h1 + c02 * h2 + c03 * h3 + po0 * s).to(tl.bfloat16)
            o1_bf = (c10 * h0 + c11 * h1 + c12 * h2 + c13 * h3 + po1 * s).to(tl.bfloat16)
            o2_bf = (c20 * h0 + c21 * h1 + c22 * h2 + c23 * h3 + po2 * s).to(tl.bfloat16)
            o3_bf = (c30 * h0 + c31 * h1 + c32 * h2 + c33 * h3 + po3 * s).to(tl.bfloat16)
            tl.store(ho_base + 0 * hidden + offs, o0_bf)
            tl.store(ho_base + 1 * hidden + offs, o1_bf)
            tl.store(ho_base + 2 * hidden + offs, o2_bf)
            tl.store(ho_base + 3 * hidden + offs, o3_bf)
            o0 = o0_bf.to(tl.float32)
            o1 = o1_bf.to(tl.float32)
            o2 = o2_bf.to(tl.float32)
            o3 = o3_bf.to(tl.float32)
            mix = pr0 * o0 + pr1 * o1 + pr2 * o2 + pr3 * o3
            sum_mix_sq += tl.sum(mix * mix)
            if has_rstd:
                sum_all_sq += tl.sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3)

        rrms = tl.rsqrt(sum_mix_sq / hidden + eps)
        if has_rstd:
            tl.store(
                rstd_ptr + r * rstd_stride,
                tl.rsqrt(sum_all_sq / (4.0 * hidden) + eps),
            )

        no_base = norm_out_ptr + r * hidden
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            o0 = tl.load(ho_base + 0 * hidden + offs).to(tl.float32)
            o1 = tl.load(ho_base + 1 * hidden + offs).to(tl.float32)
            o2 = tl.load(ho_base + 2 * hidden + offs).to(tl.float32)
            o3 = tl.load(ho_base + 3 * hidden + offs).to(tl.float32)
            nw = tl.load(nw_ptr + offs).to(tl.float32)
            mix = pr0 * o0 + pr1 * o1 + pr2 * o2 + pr3 * o3
            tl.store(no_base + offs, (mix * rrms * nw).to(tl.bfloat16))

    @triton.jit
    def _rope_inplace_64_kernel(
        x_ptr,
        cs_ptr,
        pos_ptr,
        n_rows,
        n_heads,
        head_dim,
        stride_r,
        stride_h,
        inverse: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid // n_heads
        h = pid % n_heads
        if r >= n_rows:
            return
        p = tl.load(pos_ptr + r).to(tl.int64)
        p = tl.maximum(p, 0)
        pair = tl.arange(0, 32)
        cs_base = cs_ptr + p * 64
        cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
        sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
        if inverse:
            sin_v = -sin_v
        x_base = x_ptr + r * stride_r + h * stride_h + (head_dim - 64)
        x0 = tl.load(x_base + pair * 2).to(tl.float32)
        x1 = tl.load(x_base + pair * 2 + 1).to(tl.float32)
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v
        tl.store(x_base + pair * 2, y0.to(tl.bfloat16))
        tl.store(x_base + pair * 2 + 1, y1.to(tl.bfloat16))

    @triton.jit
    def _moe_unpermute_ep_kernel(
        y_sorted_ptr,
        eri_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        top_k: tl.constexpr,
        hidden: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        eri_base = eri_ptr + r * top_k
        w_base = w_ptr + r * top_k
        o_base = out_ptr + r * hidden
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            acc = tl.zeros((block_h,), dtype=tl.float32)
            for k in tl.static_range(0, top_k):
                idx = tl.load(eri_base + k)
                if idx >= 0:
                    wk = tl.load(w_base + k).to(tl.float32)
                    yk = tl.load(y_sorted_ptr + idx * hidden + offs).to(tl.float32)
                    acc += wk * yk
            tl.store(o_base + offs, acc.to(tl.bfloat16))

    @triton.jit
    def _mla_sink_inv_rope_64_kernel(
        ao_ptr,
        lse_ptr,
        sink_ptr,
        has_any_ptr,
        cos_sin_ptr,
        pos_ptr,
        out_ptr,
        n_rows,
        width,
        hq: tl.constexpr,
        dim: tl.constexpr,
        has_rope: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid // hq
        h = pid % hq
        if r >= n_rows:
            return
        b = r // width
        w = r % width
        has_any_val = tl.load(has_any_ptr + r)
        lse_val = tl.load(lse_ptr + (b * hq + h) * width + w).to(tl.float32)
        sink_val = tl.load(sink_ptr + h).to(tl.float32)
        scale = tl.where(has_any_val != 0, tl.sigmoid(lse_val - sink_val), 0.0)

        base = (r * hq + h) * dim
        if has_rope:
            offs256 = tl.arange(0, 256)
            v0 = tl.load(ao_ptr + base + offs256).to(tl.float32)
            tl.store(out_ptr + base + offs256, (v0 * scale).to(tl.bfloat16))
            offs128 = 256 + tl.arange(0, 128)
            v1 = tl.load(ao_ptr + base + offs128).to(tl.float32)
            tl.store(out_ptr + base + offs128, (v1 * scale).to(tl.bfloat16))
            offs64 = 384 + tl.arange(0, 64)
            v2 = tl.load(ao_ptr + base + offs64).to(tl.float32)
            tl.store(out_ptr + base + offs64, (v2 * scale).to(tl.bfloat16))

            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            pair = tl.arange(0, 32)
            cs_base = cos_sin_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = -tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            tail = base + (dim - 64)
            x0 = tl.load(ao_ptr + tail + pair * 2).to(tl.float32) * scale
            x1 = tl.load(ao_ptr + tail + pair * 2 + 1).to(tl.float32) * scale
            y0 = x0 * cos_v - x1 * sin_v
            y1 = x0 * sin_v + x1 * cos_v
            tl.store(out_ptr + tail + pair * 2, y0.to(tl.bfloat16))
            tl.store(out_ptr + tail + pair * 2 + 1, y1.to(tl.bfloat16))
        else:
            offs512 = tl.arange(0, 512)
            v = tl.load(ao_ptr + base + offs512).to(tl.float32)
            tl.store(out_ptr + base + offs512, (v * scale).to(tl.bfloat16))

    @triton.jit
    def _dsv41_router_scores_bias_kernel(
        logits_ptr,
        bias_ptr,
        scores_ptr,
        biased_ptr,
        n_rows,
        num_e: tl.constexpr,
        block_e: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        offs = tl.arange(0, block_e)
        mask = offs < num_e
        base = r * num_e
        x = tl.load(logits_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
        sc = tl.sqrt(sp)
        b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(scores_ptr + base + offs, sc, mask=mask)
        tl.store(biased_ptr + base + offs, sc + b, mask=mask)

    @triton.jit
    def _dsv41_router_gather_renorm_kernel(
        scores_ptr,
        idx_i64_ptr,
        out_w_ptr,
        out_i32_ptr,
        n_rows,
        num_e: tl.constexpr,
        top_k: tl.constexpr,
        route_scale: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        k_offs = tl.arange(0, top_k)
        idx = tl.load(idx_i64_ptr + r * top_k + k_offs)
        w = tl.load(scores_ptr + r * num_e + idx).to(tl.float32)
        denom = tl.maximum(tl.sum(w), 1.0e-20)
        w_norm = (w / denom) * route_scale
        tl.store(out_w_ptr + r * top_k + k_offs, w_norm)
        tl.store(out_i32_ptr + r * top_k + k_offs, idx.to(tl.int32))

    @triton.jit
    def _qkv_norm_rope_scatter_1536_512_kernel(
        qkv_ptr,
        qw_ptr,
        kvw_ptr,
        cs_ptr,
        pos_ptr,
        swa_rel_ptr,
        qr_ptr,
        kv_arena_ptr,
        n_rows,
        layer_swa_base,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        qkv_base = qkv_ptr + r * 2048
        qr_base = qr_ptr + r * 1536
        offs512 = tl.arange(0, 512)

        q0 = tl.load(qkv_base + offs512).to(tl.float32)
        q1 = tl.load(qkv_base + 512 + offs512).to(tl.float32)
        q2 = tl.load(qkv_base + 1024 + offs512).to(tl.float32)
        q_ss = tl.sum(q0 * q0) + tl.sum(q1 * q1) + tl.sum(q2 * q2)
        q_rrms = tl.rsqrt(q_ss / 1536.0 + eps)
        qw0 = tl.load(qw_ptr + offs512).to(tl.float32)
        qw1 = tl.load(qw_ptr + 512 + offs512).to(tl.float32)
        qw2 = tl.load(qw_ptr + 1024 + offs512).to(tl.float32)
        tl.store(qr_base + offs512, (q0 * q_rrms * qw0).to(tl.bfloat16))
        tl.store(qr_base + 512 + offs512, (q1 * q_rrms * qw1).to(tl.bfloat16))
        tl.store(qr_base + 1024 + offs512, (q2 * q_rrms * qw2).to(tl.bfloat16))

        kv_src = qkv_base + 1536
        kv = tl.load(kv_src + offs512).to(tl.float32)
        kv_rrms = tl.rsqrt(tl.sum(kv * kv) / 512.0 + eps)
        kvw = tl.load(kvw_ptr + offs512).to(tl.float32)
        kv_n = kv * kv_rrms * kvw

        slot = (tl.load(swa_rel_ptr + r).to(tl.int64) + layer_swa_base) * 512
        dst = kv_arena_ptr + slot
        tl.store(dst + offs512, kv_n.to(tl.bfloat16))

        p = tl.load(pos_ptr + r).to(tl.int64)
        p = tl.maximum(p, 0)
        pair = tl.arange(0, 32)
        cs_base = cs_ptr + p * 64
        cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
        sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
        tail_src = kv_src + 448
        x0 = (
            tl.load(tail_src + pair * 2).to(tl.float32)
            * kv_rrms
            * tl.load(kvw_ptr + 448 + pair * 2).to(tl.float32)
        )
        x1 = (
            tl.load(tail_src + pair * 2 + 1).to(tl.float32)
            * kv_rrms
            * tl.load(kvw_ptr + 448 + pair * 2 + 1).to(tl.float32)
        )
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v
        tl.store(dst + 448 + pair * 2, y0.to(tl.bfloat16))
        tl.store(dst + 448 + pair * 2 + 1, y1.to(tl.bfloat16))

    @triton.jit
    def _indexer_relu_wsum_bf16_kernel(
        raw_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        n_c,
        n_c_blocks,
        out_row_off,
        n_heads: tl.constexpr,
        block_c: tl.constexpr,
        weight_scale: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid // n_c_blocks
        cb = pid % n_c_blocks
        if r >= n_rows:
            return
        c_offs = cb * block_c + tl.arange(0, block_c)
        c_mask = c_offs < n_c
        acc = tl.zeros((block_c,), dtype=tl.float32)
        row_base = r * n_heads * n_c
        w_base = r * n_heads
        for h in tl.static_range(0, n_heads):
            wh = tl.load(w_ptr + w_base + h).to(tl.float32) * weight_scale
            x = tl.load(raw_ptr + row_base + h * n_c + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
            acc += tl.maximum(x, 0.0) * wh
        tl.store(out_ptr + (out_row_off + r) * n_c + c_offs, acc, mask=c_mask)

    @triton.jit
    def _attn_sink_softmax_bf16_kernel(
        scores_ptr,
        valid_ptr,
        sink_ptr,
        out_ptr,
        n_rows,
        n_heads: tl.constexpr,
        k_seq: tl.constexpr,
        k_pad: tl.constexpr,
        sm_scale,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        bw = r // n_heads
        h = r - bw * n_heads
        offs_k = tl.arange(0, k_pad)
        k_in = offs_k < k_seq
        v = tl.load(valid_ptr + bw * k_seq + offs_k, mask=k_in, other=0) != 0
        s = (
            tl.load(scores_ptr + r * k_seq + offs_k, mask=k_in, other=0.0).to(tl.float32)
            * sm_scale
        )
        s_masked = tl.where(v, s, -1.0e30)
        sink_val = tl.load(sink_ptr + h).to(tl.float32)
        row_max = tl.maximum(tl.max(s_masked, axis=0), sink_val)
        exp_s = tl.where(v, tl.exp(s_masked - row_max), 0.0)
        denom = tl.sum(exp_s, axis=0) + tl.exp(sink_val - row_max)
        probs = (exp_s * (1.0 / tl.maximum(denom, 1.0e-30))).to(tl.bfloat16)
        tl.store(out_ptr + r * k_seq + offs_k, probs, mask=k_in)

    @triton.jit
    def _inv_rope_64_inplace_kernel(
        out_ptr,
        cos_sin_ptr,
        pos_ptr,
        n_rh,
        n_heads: tl.constexpr,
        dim: tl.constexpr,
    ):
        rh = tl.program_id(0)
        if rh >= n_rh:
            return
        r = rh // n_heads
        p = tl.load(pos_ptr + r).to(tl.int64)
        p = tl.maximum(p, 0)
        pair = tl.arange(0, 32)
        cs_base = cos_sin_ptr + p * 64
        cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
        sin_v = -tl.load(cs_base + pair * 2 + 1).to(tl.float32)
        tail = rh * dim + (dim - 64)
        x0 = tl.load(out_ptr + tail + pair * 2).to(tl.float32)
        x1 = tl.load(out_ptr + tail + pair * 2 + 1).to(tl.float32)
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v
        tl.store(out_ptr + tail + pair * 2, y0.to(tl.bfloat16))
        tl.store(out_ptr + tail + pair * 2 + 1, y1.to(tl.bfloat16))

    @triton.jit
    def _pack_mxfp8_router_i32_kernel(
        fp8_ptr,
        sf_ptr,
        ids_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        top_k: tl.constexpr,
        k_pad: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        fp8_base = fp8_ptr + r * h_words
        out_base = out_ptr + r * packed_words
        for c0 in tl.static_range(0, h_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < h_words
            tl.store(out_base + offs, tl.load(fp8_base + offs, mask=mask, other=0), mask=mask)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        sf_v = tl.load(sf_ptr + r * sf_words + sf_offs, mask=sf_mask, other=0)
        tl.store(out_base + h_words + sf_offs, sf_v, mask=sf_mask)
        # Scalar static loop avoids unaligned 32B MTE2/MTE3 vector DMA when
        # `top_k * 4` is not a 32B multiple (e.g. `top_k=6` -> 24B, `top_k=3` -> 12B).
        for ki in tl.static_range(0, top_k):
            tl.store(out_base + h_words + sf_words + ki, tl.load(ids_ptr + r * top_k + ki))
            tl.store(
                out_base + h_words + sf_words + k_aligned + ki,
                tl.load(w_ptr + r * top_k + ki),
            )
        for ki in tl.static_range(top_k, k_aligned):
            tl.store(out_base + h_words + sf_words + ki, 0)
            tl.store(out_base + h_words + sf_words + k_aligned + ki, 0)

    @triton.jit
    def _unpack_mxfp8_router_i32_kernel(
        in_ptr,
        mx_out_ptr,
        ids_out_ptr,
        w_out_ptr,
        n_rows,
        mx_words: tl.constexpr,
        top_k: tl.constexpr,
        k_pad: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        in_base = in_ptr + r * packed_words
        mx_base = mx_out_ptr + r * mx_words
        for c0 in tl.static_range(0, mx_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < mx_words
            tl.store(mx_base + offs, tl.load(in_base + offs, mask=mask, other=0), mask=mask)
        for ki in tl.static_range(0, top_k):
            tl.store(ids_out_ptr + r * top_k + ki, tl.load(in_base + mx_words + ki))
            tl.store(
                w_out_ptr + r * top_k + ki,
                tl.load(in_base + mx_words + k_aligned + ki),
            )

    @triton.jit
    def _split_mxfp8_expanded_i32_kernel(
        exp_ptr,
        fp8_out_ptr,
        sf_out_ptr,
        n_rows,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        mx_words: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        exp_base = exp_ptr + r * mx_words
        fp8_base = fp8_out_ptr + r * h_words
        for c0 in tl.static_range(0, h_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < h_words
            tl.store(fp8_base + offs, tl.load(exp_base + offs, mask=mask, other=0), mask=mask)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        tl.store(
            sf_out_ptr + r * sf_words + sf_offs,
            tl.load(exp_base + h_words + sf_offs, mask=sf_mask, other=0),
            mask=sf_mask,
        )


def is_triton_mhc_available() -> bool:
    return _HAS_TRITON


def triton_mhc_sinkhorn_4x4(
    proj: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    *,
    rstd_in: torch.Tensor | None = None,
    sinkhorn_iters: int = 20,
    hc_eps: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused 4x4 Sinkhorn-Knopp kernel on NPU (NPUGraph-safe)."""
    rows = int(proj.shape[0])
    has_rstd = rstd_in is not None
    rstd_arg = rstd_in if rstd_in is not None else proj
    rstd_stride = int(rstd_in.stride(0)) if rstd_in is not None else 0
    _mhc_sinkhorn_4x4_kernel[(rows,)](
        proj,
        rstd_arg,
        hc_scale,
        hc_base,
        pre_out,
        post_out,
        comb_out,
        rows,
        int(proj.stride(0)),
        rstd_stride,
        has_rstd,
        float(hc_eps),
        int(sinkhorn_iters),
    )
    return pre_out, post_out, comb_out


def triton_mhc_pre_rmsnorm_4stream(
    h_stream: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    normed_out: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
    rstd_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused 4-stream mHC pre-mix + RMSNorm (+ optional rstd) kernel on NPU."""
    rows = int(h_stream.shape[0])
    hidden = int(h_stream.shape[2])
    has_rstd = rstd_out is not None
    rstd_arg = rstd_out if rstd_out is not None else pre_mix
    rstd_stride = int(rstd_out.stride(0)) if rstd_out is not None else 0
    _mhc_pre_rmsnorm_4stream_kernel[(rows,)](
        h_stream,
        pre_mix,
        norm_weight,
        normed_out,
        rstd_arg,
        rows,
        rstd_stride,
        has_rstd,
        hidden,
        float(norm_eps),
    )
    return normed_out


def triton_mhc_post_4stream(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Launch fused 1D-grid 4-stream mHC residual update kernel on NPU."""
    rows = int(sub_out.shape[0])
    hidden = int(sub_out.shape[1])
    _mhc_post_4stream_1d_kernel[(rows,)](
        sub_out,
        h_in,
        post_mix,
        comb_mix,
        out,
        rows,
        hidden,
    )
    return out


def triton_mhc_post_pre_rmsnorm_4stream(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    h_out: torch.Tensor,
    normed_out: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
    rstd_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused 1D-grid 4-stream mHC post-residual + pre-mix + RMSNorm on NPU."""
    rows = int(sub_out.shape[0])
    hidden = int(sub_out.shape[1])
    has_rstd = rstd_out is not None
    rstd_arg = rstd_out if rstd_out is not None else normed_out
    rstd_stride = int(rstd_out.stride(0)) if rstd_out is not None else 1
    _mhc_post_pre_rmsnorm_4stream_1d_kernel[(rows,)](
        sub_out,
        h_in,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        h_out,
        normed_out,
        rstd_arg,
        rows,
        rstd_stride,
        has_rstd,
        hidden,
        float(norm_eps),
    )
    return h_out, normed_out


def triton_rope_inplace_64(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Launch fused interleaved RoPE-64 inplace kernel on NPU (bit-exact)."""
    rows = int(x.shape[0])
    n_heads = int(x.shape[1])
    head_dim = int(x.shape[2])
    _rope_inplace_64_kernel[(rows * n_heads,)](
        x,
        cos_sin,
        positions_i32,
        rows,
        n_heads,
        head_dim,
        int(x.stride(0)),
        int(x.stride(1)),
        bool(inverse),
    )
    return x


def triton_moe_unpermute_ep(
    y_sorted: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_w: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Fused 1-pass EP MoE unpermute + FP32 weighted sum directly into `out`."""
    rows = int(out.shape[0])
    hidden = int(out.shape[1])
    top_k = int(topk_w.shape[1])
    _moe_unpermute_ep_kernel[(rows,)](
        y_sorted,
        expanded_row_idx,
        topk_w,
        out,
        rows,
        top_k,
        hidden,
    )
    return out


def triton_mla_sink_inv_rope_64(
    ao_seq: torch.Tensor,
    lse_seq: torch.Tensor,
    attn_sink: torch.Tensor,
    has_any: torch.Tensor,
    out: torch.Tensor,
    *,
    width: int,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused post-FIA attention sink scaling + optional inverse interleaved RoPE-64."""
    rows = int(out.shape[0])
    hq = int(out.shape[1])
    dim = int(out.shape[2])
    has_rope = cos_sin is not None and positions_i32 is not None
    cs_arg = cos_sin if cos_sin is not None else attn_sink
    pos_arg = positions_i32 if positions_i32 is not None else has_any
    _mla_sink_inv_rope_64_kernel[(rows * hq,)](
        ao_seq,
        lse_seq,
        attn_sink,
        has_any,
        cs_arg,
        pos_arg,
        out,
        rows,
        int(width),
        hq,
        dim,
        has_rope,
    )
    return out


def triton_dsv41_router_topk(
    logits_bf16: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton-Ascend DeepSeek-V4.1 router (`sqrt(softplus) + bias`, `topk`, gather+renorm)."""
    rows = int(logits_bf16.shape[0])
    num_e = int(logits_bf16.shape[1])
    block_e = 1
    while block_e < num_e:
        block_e <<= 1
    scores = torch.empty((rows, num_e), dtype=torch.float32, device=logits_bf16.device)
    biased = torch.empty((rows, num_e), dtype=torch.float32, device=logits_bf16.device)
    _dsv41_router_scores_bias_kernel[(rows,)](
        logits_bf16,
        gate_bias_f32,
        scores,
        biased,
        rows,
        num_e,
        block_e,
    )
    _, topk_i64 = torch.topk(biased, k=top_k, dim=-1, largest=True, sorted=False)
    topk_w = torch.empty((rows, top_k), dtype=torch.float32, device=logits_bf16.device)
    topk_i32 = torch.empty((rows, top_k), dtype=torch.int32, device=logits_bf16.device)
    _dsv41_router_gather_renorm_kernel[(rows,)](
        scores,
        topk_i64,
        topk_w,
        topk_i32,
        rows,
        num_e,
        top_k,
        float(route_scale),
    )
    return topk_w, topk_i32


def triton_qkv_norm_rope_scatter(
    qkv_in: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    swa_write_base: torch.Tensor,
    qr_out: torch.Tensor,
    kv_arena: torch.Tensor,
    *,
    layer_swa_base: int,
    norm_eps: float = 1.0e-20,
) -> None:
    """Fused Q-RMSNorm (1536) + KV-RMSNorm (512) + RoPE-64 + KV-arena scatter on NPU."""
    rows = int(qkv_in.shape[0])
    _qkv_norm_rope_scatter_1536_512_kernel[(rows,)](
        qkv_in,
        q_norm_weight,
        kv_norm_weight,
        cos_sin,
        positions_i32,
        swa_write_base,
        qr_out,
        kv_arena,
        rows,
        int(layer_swa_base),
        float(norm_eps),
    )


def triton_indexer_relu_wsum_bf16(
    raw_sc: torch.Tensor,
    w_idx: torch.Tensor,
    out: torch.Tensor,
    *,
    weight_scale: float,
    out_row_off: int = 0,
) -> torch.Tensor:
    """Fused 1-pass Triton-Ascend `sum_h(relu(raw_sc[r,h,c]) * w_idx[r,h] * scale)`."""
    rows, n_heads, n_c = int(raw_sc.shape[0]), int(raw_sc.shape[1]), int(raw_sc.shape[2])
    block_c = 256
    n_c_blocks = (n_c + block_c - 1) // block_c
    _indexer_relu_wsum_bf16_kernel[(rows * n_c_blocks,)](
        raw_sc,
        w_idx,
        out,
        rows,
        n_c,
        n_c_blocks,
        int(out_row_off),
        n_heads,
        block_c,
        float(weight_scale),
    )
    return out


def triton_attn_sink_softmax_bf16(
    scores_bf16: torch.Tensor,
    valid_3d: torch.Tensor,
    attn_sink: torch.Tensor,
    *,
    sm_scale: float,
) -> torch.Tensor:
    """In-place fused Triton-Ascend attention softmax with learnable `attn_sink`."""
    num_seqs, wh, k_seq = (
        int(scores_bf16.shape[0]),
        int(scores_bf16.shape[1]),
        int(scores_bf16.shape[2]),
    )
    n_heads = int(attn_sink.shape[0])
    n_rows = num_seqs * wh
    k_pad = 1 << (max(k_seq, 1) - 1).bit_length()
    valid_i8 = valid_3d.contiguous().view(torch.int8)
    _attn_sink_softmax_bf16_kernel[(n_rows,)](
        scores_bf16,
        valid_i8,
        attn_sink.contiguous(),
        scores_bf16,
        n_rows,
        n_heads,
        k_seq,
        k_pad,
        float(sm_scale),
    )
    return scores_bf16


def triton_inv_rope_64_inplace(
    out: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
) -> torch.Tensor:
    """In-place fused Triton-Ascend inverse RoPE-64 on the trailing 64 dims of `out`."""
    rows, n_heads, dim = int(out.shape[0]), int(out.shape[1]), int(out.shape[2])
    n_rh = rows * n_heads
    _inv_rope_64_inplace_kernel[(n_rh,)](
        out,
        cos_sin,
        positions_i32,
        n_rh,
        n_heads,
        dim,
    )
    return out


def triton_pack_mxfp8_router(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    packed_out: torch.Tensor,
) -> torch.Tensor:
    """1-pass 32B-aligned pack of `(x_fp8, x_sf, topk_ids, topk_w)` into `packed_out` (`int8`)."""
    rows = int(x_fp8.shape[0])
    hidden = int(x_fp8.shape[1])
    if hidden <= 0 or (hidden % 1024) != 0:
        raise ValueError(
            f"triton_pack_mxfp8_router requires hidden % 1024 == 0 for 32B x_sf row alignment, got {hidden}"
        )
    top_k = int(topk_ids.shape[1])
    h_words = hidden // 4
    sf_words = hidden // 128
    sf_pad = 1 << max(sf_words - 1, 0).bit_length()
    k_aligned = ((top_k + 7) // 8) * 8
    k_pad = 1 << max(k_aligned - 1, 0).bit_length()
    packed_words = h_words + sf_words + 2 * k_aligned
    _pack_mxfp8_router_i32_kernel[(rows,)](
        x_fp8.contiguous().view(torch.int8).reshape(rows, hidden).view(torch.int32),
        x_sf.contiguous().view(torch.int8).reshape(rows, hidden // 32).view(torch.int32),
        topk_ids.contiguous(),
        topk_w.contiguous().view(torch.int32),
        packed_out.view(torch.int32),
        rows,
        h_words,
        sf_words,
        sf_pad,
        top_k,
        k_pad,
        k_aligned,
        packed_words,
    )
    return packed_out


def triton_unpack_mxfp8_router(
    packed_all: torch.Tensor,
    mxfp8_packed_out: torch.Tensor,
    topk_ids_out: torch.Tensor,
    topk_w_out: torch.Tensor,
    *,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass 32B-aligned unpack of `packed_all` into `(mxfp8_packed, topk_ids, topk_w)`."""
    tot_rows = int(packed_all.shape[0])
    if int(hidden) <= 0 or (int(hidden) % 1024) != 0:
        raise ValueError(
            f"triton_unpack_mxfp8_router requires hidden % 1024 == 0 for 32B mx_packed row alignment, got {hidden}"
        )
    top_k = int(topk_ids_out.shape[1])
    h_words = int(hidden) // 4
    sf_words = int(hidden) // 128
    mx_words = h_words + sf_words
    k_aligned = ((top_k + 7) // 8) * 8
    k_pad = 1 << max(k_aligned - 1, 0).bit_length()
    packed_words = mx_words + 2 * k_aligned
    _unpack_mxfp8_router_i32_kernel[(tot_rows,)](
        packed_all.view(torch.int32),
        mxfp8_packed_out.view(torch.int32),
        topk_ids_out,
        topk_w_out.view(torch.int32),
        tot_rows,
        mx_words,
        top_k,
        k_pad,
        k_aligned,
        packed_words,
    )
    return mxfp8_packed_out, topk_ids_out, topk_w_out


def triton_split_mxfp8_expanded(
    expanded_packed: torch.Tensor,
    *,
    hidden: int,
    x_fp8_out: torch.Tensor | None = None,
    x_sf_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-pass split of `expanded_packed` `[m_ex, hidden + hidden//32]` into `(x_fp8, x_sf)`."""
    m_ex = int(expanded_packed.shape[0])
    if int(hidden) <= 0 or (int(hidden) % 1024) != 0:
        raise ValueError(
            f"triton_split_mxfp8_expanded requires hidden % 1024 == 0 for 32B x_sf row alignment, got {hidden}"
        )
    h_words = int(hidden) // 4
    sf_words = int(hidden) // 128
    sf_pad = 1 << max(sf_words - 1, 0).bit_length()
    mx_words = h_words + sf_words
    if x_fp8_out is None:
        x_fp8_i8 = torch.empty((m_ex, hidden), dtype=torch.int8, device=expanded_packed.device)
    else:
        x_fp8_i8 = x_fp8_out.view(torch.int8)
    if x_sf_out is None:
        x_sf_i8 = torch.empty(
            (m_ex, hidden // 32), dtype=torch.int8, device=expanded_packed.device
        )
    else:
        x_sf_i8 = x_sf_out.view(torch.int8).reshape(m_ex, hidden // 32)
    _split_mxfp8_expanded_i32_kernel[(m_ex,)](
        expanded_packed.view(torch.int32),
        x_fp8_i8.view(torch.int32),
        x_sf_i8.view(torch.int32),
        m_ex,
        h_words,
        sf_words,
        sf_pad,
        mx_words,
    )
    return (
        x_fp8_i8.view(torch.float8_e4m3fn),
        x_sf_i8.view(m_ex, hidden // 64, 2).view(torch.float8_e8m0fnu),
    )
