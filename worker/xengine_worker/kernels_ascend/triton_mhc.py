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
        pre_raw = tl.load(p_base + off4).to(tl.float32) * rstd * s0 + tl.load(base_ptr + off4).to(
            tl.float32
        )
        post_raw = tl.load(p_base + 4 + off4).to(tl.float32) * rstd * s1 + tl.load(
            base_ptr + 4 + off4
        ).to(tl.float32)

        tl.store(pre_ptr + row * 4 + off4, tl.sigmoid(pre_raw))
        tl.store(post_ptr + row * 4 + off4, 2.0 * tl.sigmoid(post_raw))

        offs_r = tl.arange(0, 4)[:, None]
        offs_c = tl.arange(0, 4)[None, :]
        idx16 = offs_r * 4 + offs_c
        comb_raw = tl.load(p_base + 8 + idx16).to(tl.float32) * rstd * s2 + tl.load(
            base_ptr + 8 + idx16
        ).to(tl.float32)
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
        sub2_ptr,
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
        has_sub2: tl.constexpr,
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
        s2_base = sub2_ptr + r * hidden
        h_base = h_in_ptr + r * 4 * hidden
        ho_base = h_out_ptr + r * 4 * hidden
        sum_mix_sq = 0.0
        sum_all_sq = 0.0
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            s = tl.load(s_base + offs).to(tl.float32)
            if has_sub2:
                s2 = tl.load(s2_base + offs).to(tl.float32)
                s = (s + s2).to(tl.bfloat16).to(tl.float32)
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
    def _rope_inplace_64_allheads_kernel(
        x_ptr,
        cs_ptr,
        pos_ptr,
        n_rows,
        stride_progs: tl.constexpr,
        n_heads: tl.constexpr,
        head_dim: tl.constexpr,
        stride_r: tl.constexpr,
        stride_h: tl.constexpr,
        inverse: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pair = tl.arange(0, 32)
        h_offs = tl.arange(0, n_heads)[:, None] * stride_h + (head_dim - 64)
        p2 = pair[None, :] * 2
        r = pid
        while r < n_rows:
            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)[None, :]
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)[None, :]
            if inverse:
                sin_v = -sin_v
            rb = x_ptr + r * stride_r + h_offs
            x0 = tl.load(rb + p2).to(tl.float32)
            x1 = tl.load(rb + p2 + 1).to(tl.float32)
            y0 = (x0 * cos_v - x1 * sin_v).to(tl.bfloat16)
            y1 = (x0 * sin_v + x1 * cos_v).to(tl.bfloat16)
            tl.store(rb + p2, y0)
            tl.store(rb + p2 + 1, y1)
            r += stride_progs

    @triton.jit
    def _moe_unpermute_ep_kernel(
        y_sorted_ptr,
        eri_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        dp_rows,
        stride_progs: tl.constexpr,
        top_k: tl.constexpr,
        hidden: tl.constexpr,
        hier_tp4_dp2: tl.constexpr,
    ):
        r = tl.program_id(0)
        block_h: tl.constexpr = 1024
        blocks_per_row: tl.constexpr = hidden // 1024
        blks_per_tp = (dp_rows * blocks_per_row) // 4
        offs_blk = tl.arange(0, block_h)
        while r < n_rows:
            eri_base = eri_ptr + r * top_k
            w_base = w_ptr + r * top_k
            d_half = r // dp_rows
            loc_r = r - d_half * dp_rows
            for d0 in tl.static_range(0, hidden, block_h):
                offs = d0 + offs_blk
                acc = tl.zeros((block_h,), dtype=tl.float32)
                for k in tl.static_range(0, top_k):
                    idx = tl.load(eri_base + k)
                    if idx >= 0:
                        wk = tl.load(w_base + k).to(tl.float32)
                        yk = tl.load(y_sorted_ptr + idx * hidden + offs).to(tl.float32)
                        acc += wk * yk
                if hier_tp4_dp2:
                    blk = loc_r * blocks_per_row + (d0 // 1024)
                    t_dst = blk // blks_per_tp
                    blk_rem = blk - t_dst * blks_per_tp
                    dst_off = ((t_dst * 2 + d_half) * blks_per_tp + blk_rem) * block_h
                    tl.store(out_ptr + dst_off + offs_blk, acc.to(tl.bfloat16))
                else:
                    tl.store(out_ptr + r * hidden + offs, acc.to(tl.bfloat16))
            r += stride_progs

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
    def _dsv41_router_fused_topk_kernel(
        logits_ptr,
        bias_ptr,
        out_w_ptr,
        out_i32_ptr,
        n_rows,
        num_e: tl.constexpr,
        block_e: tl.constexpr,
        top_k: tl.constexpr,
        rows_per_prog: tl.constexpr,
        route_scale: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r_start = pid * rows_per_prog
        offs = tl.arange(0, block_e)
        mask = offs < num_e
        b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        for ri in tl.static_range(0, rows_per_prog):
            r = r_start + ri
            if r < n_rows:
                base = r * num_e
                x = tl.load(logits_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                u = tl.exp(tl.minimum(x, 20.0))
                log1p_u = tl.where(u < 1.0e-4, u * (1.0 - 0.5 * u), tl.log(1.0 + u))
                sp = tl.where(x > 20.0, x, log1p_u)
                sc = tl.sqrt(sp)
                cur = tl.where(mask, sc + b, -1.0e30)
                w_sum = 0.0
                for ki in tl.static_range(0, top_k):
                    best_idx = tl.argmax(cur, axis=0).to(tl.int32)
                    best_w = tl.sum(tl.where(offs == best_idx, sc, 0.0), axis=0)
                    w_sum += best_w
                    tl.store(out_i32_ptr + r * top_k + ki, best_idx)
                    tl.store(out_w_ptr + r * top_k + ki, best_w)
                    cur = tl.where(offs == best_idx, -1.0e30, cur)
                inv_denom = route_scale / tl.maximum(w_sum, 1.0e-20)
                for ki in tl.static_range(0, top_k):
                    wi = tl.load(out_w_ptr + r * top_k + ki)
                    tl.store(out_w_ptr + r * top_k + ki, wi * inv_denom)

    @triton.jit
    def _dsv41_router_topk_pack_mxfp8_i32_kernel(
        logits_ptr,
        bias_ptr,
        bias_vl_ptr,
        img_mask_ptr,
        fp8_ptr,
        sf_ptr,
        out_ptr,
        n_rows,
        valid_rows,
        stride_progs,
        num_e: tl.constexpr,
        block_e: tl.constexpr,
        top_k: tl.constexpr,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
        route_scale: tl.constexpr,
        has_vl: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, block_e)
        mask = offs < num_e
        b_txt = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        while r < n_rows:
            fp8_base = fp8_ptr + r * h_words
            out_base = out_ptr + r * packed_words
            for c0 in tl.static_range(0, h_words, 256):
                offs_h = c0 + tl.arange(0, 256)
                mh = offs_h < h_words
                tl.store(
                    out_base + offs_h,
                    tl.load(fp8_base + offs_h, mask=mh, other=0),
                    mask=mh,
                )
            tl.store(
                out_base + h_words + sf_offs,
                tl.load(sf_ptr + r * sf_words + sf_offs, mask=sf_mask, other=0),
                mask=sf_mask,
            )
            if r >= valid_rows:
                for ki in tl.static_range(0, top_k):
                    tl.store(out_base + h_words + sf_words + ki, -1)
                    tl.store(out_base + h_words + sf_words + k_aligned + ki, 0)
            else:
                if has_vl:
                    is_img = tl.load(img_mask_ptr + r).to(tl.int32) != 0
                    b_vl = tl.load(bias_vl_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    b = tl.where(is_img, b_vl, b_txt)
                else:
                    b = b_txt
                x = tl.load(logits_ptr + r * num_e + offs, mask=mask, other=0.0).to(tl.float32)
                u = tl.exp(tl.minimum(x, 20.0))
                log1p_u = tl.where(u < 1.0e-4, u * (1.0 - 0.5 * u), tl.log(1.0 + u))
                sp = tl.where(x > 20.0, x, log1p_u)
                sc = tl.sqrt(sp)
                cur = tl.where(mask, sc + b, -1.0e30)
                w_sum = 0.0
                for ki in tl.static_range(0, top_k):
                    idx = tl.argmax(cur, axis=0)
                    tl.store(out_base + h_words + sf_words + ki, idx.to(tl.int32))
                    w_k = tl.sum(tl.where(offs == idx, sc, 0.0), axis=0)
                    tl.store(
                        out_base + h_words + sf_words + k_aligned + ki,
                        w_k.to(tl.int32, bitcast=True),
                    )
                    w_sum += w_k
                    cur = tl.where(offs == idx, -1.0e30, cur)
                inv_s = route_scale / tl.maximum(w_sum, 1.0e-20)
                for ki in tl.static_range(0, top_k):
                    wk_raw = tl.load(out_base + h_words + sf_words + k_aligned + ki).to(
                        tl.float32, bitcast=True
                    )
                    tl.store(
                        out_base + h_words + sf_words + k_aligned + ki,
                        (wk_raw * inv_s).to(tl.int32, bitcast=True),
                    )
            for ki in tl.static_range(top_k, k_aligned):
                tl.store(out_base + h_words + sf_words + ki, 0)
                tl.store(out_base + h_words + sf_words + k_aligned + ki, 0)
            r += stride_progs

    @triton.jit
    def _qkv_norm_rope_scatter_kernel(
        qkv_ptr,
        qw_ptr,
        kvw_ptr,
        cs_ptr,
        pos_ptr,
        swa_rel_ptr,
        qr_ptr,
        kv_arena_ptr,
        kv_scale_ptr,
        n_rows,
        layer_swa_base,
        stride_progs: tl.constexpr,
        q_dim: tl.constexpr,
        kv_dim: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        total_dim: tl.constexpr = q_dim + kv_dim
        offs256 = tl.arange(0, 256)
        offs_kv = tl.arange(0, kv_dim)
        pair = tl.arange(0, 32)
        tail_off: tl.constexpr = kv_dim - 64
        kvw = tl.load(kvw_ptr + offs_kv).to(tl.float32)
        kvw_t0 = tl.load(kvw_ptr + tail_off + pair * 2).to(tl.float32)
        kvw_t1 = tl.load(kvw_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        while r < n_rows:
            qkv_base = qkv_ptr + r * total_dim
            qr_base = qr_ptr + r * q_dim

            q_ss = 0.0
            for c0 in tl.static_range(0, q_dim, 256):
                qv = tl.load(qkv_base + c0 + offs256).to(tl.float32)
                q_ss += tl.sum(qv * qv)
            q_rrms = tl.rsqrt(q_ss / float(q_dim) + eps)
            for c0 in tl.static_range(0, q_dim, 256):
                qv = tl.load(qkv_base + c0 + offs256).to(tl.float32)
                qw = tl.load(qw_ptr + c0 + offs256).to(tl.float32)
                tl.store(qr_base + c0 + offs256, (qv * q_rrms * qw).to(tl.bfloat16))

            kv_src = qkv_base + q_dim
            kv = tl.load(kv_src + offs_kv).to(tl.float32)
            kv_rrms = tl.rsqrt(tl.sum(kv * kv) / float(kv_dim) + eps)
            kv_n_bf16 = (kv * kv_rrms * kvw).to(tl.bfloat16)

            slot_row = tl.load(swa_rel_ptr + r).to(tl.int64) + layer_swa_base
            dst = kv_arena_ptr + slot_row * kv_dim

            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            tail_src = kv_src + tail_off
            x0 = (
                (tl.load(tail_src + pair * 2).to(tl.float32) * kv_rrms * kvw_t0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x1 = (
                (tl.load(tail_src + pair * 2 + 1).to(tl.float32) * kv_rrms * kvw_t1)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            y0_bf = (x0 * cos_v - x1 * sin_v).to(tl.bfloat16)
            y1_bf = (x0 * sin_v + x1 * cos_v).to(tl.bfloat16)
            if is_fp8_kv:
                kv_f = kv_n_bf16.to(tl.float32)
                y0_f = y0_bf.to(tl.float32)
                y1_f = y1_bf.to(tl.float32)
                head_amax = tl.max(tl.where(offs_kv < tail_off, tl.abs(kv_f), 0.0), axis=0)
                tail_amax = tl.maximum(
                    tl.max(tl.abs(y0_f), axis=0),
                    tl.max(tl.abs(y1_f), axis=0),
                )
                sc = tl.maximum(tl.maximum(head_amax, tail_amax) * (1.0 / 448.0), 1.0e-12)
                inv_sc = 1.0 / sc
                tl.store(dst + offs_kv, (kv_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2, (y0_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2 + 1, (y1_f * inv_sc).to(tl.float8e4nv))
                tl.store(kv_scale_ptr + slot_row, sc)
            else:
                tl.store(dst + offs_kv, kv_n_bf16)
                tl.store(dst + tail_off + pair * 2, y0_bf)
                tl.store(dst + tail_off + pair * 2 + 1, y1_bf)
            r += stride_progs

    @triton.jit
    def _kv_norm_rope_scatter_kernel(
        kv_ptr,
        kvw_ptr,
        cs_ptr,
        pos_ptr,
        slots_ptr,
        arena_ptr,
        arena_scale_ptr,
        norm_out_ptr,
        n_rows,
        arena_base,
        stride_progs: tl.constexpr,
        kv_dim: tl.constexpr,
        has_norm_out: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, kv_dim)
        pair = tl.arange(0, 32)
        tail_off: tl.constexpr = kv_dim - 64
        kvw = tl.load(kvw_ptr + offs).to(tl.float32)
        kvw_t0 = tl.load(kvw_ptr + tail_off + pair * 2).to(tl.float32)
        kvw_t1 = tl.load(kvw_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        while r < n_rows:
            kv_src = kv_ptr + r * kv_dim
            kv = tl.load(kv_src + offs).to(tl.float32)
            kv_rrms = tl.rsqrt(tl.sum(kv * kv) / float(kv_dim) + eps)
            kv_n_bf16 = (kv * kv_rrms * kvw).to(tl.bfloat16)

            x0 = (
                (tl.load(kv_src + tail_off + pair * 2).to(tl.float32) * kv_rrms * kvw_t0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x1 = (
                (tl.load(kv_src + tail_off + pair * 2 + 1).to(tl.float32) * kv_rrms * kvw_t1)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            if has_norm_out:
                tl.store(norm_out_ptr + r * kv_dim + offs, kv_n_bf16)

            slot_row = tl.load(slots_ptr + r).to(tl.int64) + arena_base
            dst = arena_ptr + slot_row * kv_dim

            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            y0_bf = (x0 * cos_v - x1 * sin_v).to(tl.bfloat16)
            y1_bf = (x0 * sin_v + x1 * cos_v).to(tl.bfloat16)
            if is_fp8_kv:
                kv_f = kv_n_bf16.to(tl.float32)
                y0_f = y0_bf.to(tl.float32)
                y1_f = y1_bf.to(tl.float32)
                head_amax = tl.max(tl.where(offs < tail_off, tl.abs(kv_f), 0.0), axis=0)
                tail_amax = tl.maximum(
                    tl.max(tl.abs(y0_f), axis=0),
                    tl.max(tl.abs(y1_f), axis=0),
                )
                sc = tl.maximum(tl.maximum(head_amax, tail_amax) * (1.0 / 448.0), 1.0e-12)
                inv_sc = 1.0 / sc
                tl.store(dst + offs, (kv_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2, (y0_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2 + 1, (y1_f * inv_sc).to(tl.float8e4nv))
                tl.store(arena_scale_ptr + slot_row, sc)
            else:
                tl.store(dst + offs, kv_n_bf16)
                tl.store(dst + tail_off + pair * 2, y0_bf)
                tl.store(dst + tail_off + pair * 2 + 1, y1_bf)
            r += stride_progs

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
        k_seq,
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
        s = tl.load(scores_ptr + r * k_seq + offs_k, mask=k_in, other=0.0).to(tl.float32) * sm_scale
        s_masked = tl.where(v, s, -1.0e30)
        sink_val = tl.load(sink_ptr + h).to(tl.float32)
        row_max = tl.maximum(tl.max(s_masked, axis=0), sink_val)
        exp_s = tl.where(v, tl.exp(s_masked - row_max), 0.0)
        denom = tl.sum(exp_s, axis=0) + tl.exp(sink_val - row_max)
        probs = (exp_s * (1.0 / tl.maximum(denom, 1.0e-30))).to(tl.bfloat16)
        tl.store(out_ptr + r * k_seq + offs_k, probs, mask=k_in)

    @triton.jit
    def _attn_sink_softmax_8h_bf16_kernel(
        scores_ptr,
        valid_ptr,
        sink_ptr,
        out_ptr,
        n_tiles,
        stride_progs: tl.constexpr,
        tiles_per_bw: tl.constexpr,
        k_seq,
        k_pad: tl.constexpr,
        sm_scale,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, k_pad)
        k_in = offs_k < k_seq
        h_local = tl.arange(0, 8)
        t = pid
        while t < n_tiles:
            bw = t // tiles_per_bw
            hb = (t - bw * tiles_per_bw) * 8
            h_idx = hb + h_local
            v_i8 = tl.load(valid_ptr + bw * k_seq + offs_k, mask=k_in, other=0)
            is_val = (k_in & (v_i8 != 0))[None, :]
            row_ptrs = (bw * (tiles_per_bw * 8) + h_idx[:, None]) * k_seq + offs_k[None, :]
            s = (
                tl.load(scores_ptr + row_ptrs, mask=k_in[None, :], other=0.0).to(tl.float32)
                * sm_scale
            )
            s_masked = tl.where(is_val, s, -1.0e30)
            sink_v = tl.load(sink_ptr + h_idx).to(tl.float32)[:, None]
            row_max = tl.maximum(tl.max(s_masked, axis=1)[:, None], sink_v)
            exp_s = tl.where(is_val, tl.exp(s_masked - row_max), 0.0)
            denom = tl.sum(exp_s, axis=1)[:, None] + tl.exp(sink_v - row_max)
            probs = (exp_s * (1.0 / tl.maximum(denom, 1.0e-30))).to(tl.bfloat16)
            tl.store(out_ptr + row_ptrs, probs, mask=k_in[None, :])
            t += stride_progs

    @triton.jit
    def _attn_sink_softmax_8h_2seg_bf16_kernel(
        scores_ptr,
        valid_ptr,
        sink_ptr,
        out_ptr,
        n_tiles,
        stride_progs: tl.constexpr,
        tiles_per_bw: tl.constexpr,
        k_seq,
        k_seg0: tl.constexpr,
        k_seg1: tl.constexpr,
        sm_scale,
    ):
        pid = tl.program_id(0)
        offs0 = tl.arange(0, k_seg0)
        offs1 = k_seg0 + tl.arange(0, k_seg1)
        in1 = offs1 < k_seq
        h_local = tl.arange(0, 8)
        t = pid
        while t < n_tiles:
            bw = t // tiles_per_bw
            hb = (t - bw * tiles_per_bw) * 8
            h_idx = hb + h_local
            v0 = tl.load(valid_ptr + bw * k_seq + offs0) != 0
            v1 = in1 & (tl.load(valid_ptr + bw * k_seq + offs1, mask=in1, other=0) != 0)
            base_r = (bw * (tiles_per_bw * 8) + h_idx[:, None]) * k_seq
            s0 = tl.load(scores_ptr + base_r + offs0[None, :]).to(tl.float32) * sm_scale
            s1 = (
                tl.load(scores_ptr + base_r + offs1[None, :], mask=in1[None, :], other=0.0).to(
                    tl.float32
                )
                * sm_scale
            )
            m0 = tl.where(v0[None, :], s0, -1.0e30)
            m1 = tl.where(v1[None, :], s1, -1.0e30)
            sink_v = tl.load(sink_ptr + h_idx).to(tl.float32)[:, None]
            rmax = tl.maximum(
                tl.maximum(tl.max(m0, axis=1)[:, None], tl.max(m1, axis=1)[:, None]),
                sink_v,
            )
            e0 = tl.where(v0[None, :], tl.exp(m0 - rmax), 0.0)
            e1 = tl.where(v1[None, :], tl.exp(m1 - rmax), 0.0)
            inv_d = 1.0 / tl.maximum(
                tl.sum(e0, axis=1)[:, None] + tl.sum(e1, axis=1)[:, None] + tl.exp(sink_v - rmax),
                1.0e-30,
            )
            tl.store(out_ptr + base_r + offs0[None, :], (e0 * inv_d).to(tl.bfloat16))
            tl.store(
                out_ptr + base_r + offs1[None, :],
                (e1 * inv_d).to(tl.bfloat16),
                mask=in1[None, :],
            )
            t += stride_progs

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
    def _unpack_mxfp8_row_split_i32(
        in_base,
        fp8_base,
        sf_base,
        ids_base,
        w_base,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        top_k: tl.constexpr,
        k_aligned: tl.constexpr,
    ):
        for c0 in tl.static_range(0, h_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < h_words
            tl.store(fp8_base + offs, tl.load(in_base + offs, mask=mask, other=0), mask=mask)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        tl.store(
            sf_base + sf_offs,
            tl.load(in_base + h_words + sf_offs, mask=sf_mask, other=0),
            mask=sf_mask,
        )
        mx_words: tl.constexpr = h_words + sf_words
        for ki in tl.static_range(0, top_k):
            tl.store(ids_base + ki, tl.load(in_base + mx_words + ki))
            tl.store(
                w_base + ki,
                tl.load(in_base + mx_words + k_aligned + ki),
            )

    @triton.jit
    def _unpack_mxfp8_router_split_i32_kernel(
        in_ptr,
        peer_ptr,
        fp8_out_ptr,
        sf_out_ptr,
        ids_out_ptr,
        w_out_ptr,
        n_rows,
        dp_rows,
        stride_progs: tl.constexpr,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        top_k: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
        has_peer: tl.constexpr,
    ):
        r = tl.program_id(0)
        while r < n_rows:
            fp8_base = fp8_out_ptr + r * h_words
            sf_base = sf_out_ptr + r * sf_words
            ids_base = ids_out_ptr + r * top_k
            w_base = w_out_ptr + r * top_k
            if has_peer:
                if r < dp_rows:
                    _unpack_mxfp8_row_split_i32(
                        in_ptr + r * packed_words,
                        fp8_base,
                        sf_base,
                        ids_base,
                        w_base,
                        h_words,
                        sf_words,
                        sf_pad,
                        top_k,
                        k_aligned,
                    )
                else:
                    _unpack_mxfp8_row_split_i32(
                        peer_ptr + (r - dp_rows) * packed_words,
                        fp8_base,
                        sf_base,
                        ids_base,
                        w_base,
                        h_words,
                        sf_words,
                        sf_pad,
                        top_k,
                        k_aligned,
                    )
            else:
                _unpack_mxfp8_row_split_i32(
                    in_ptr + r * packed_words,
                    fp8_base,
                    sf_base,
                    ids_base,
                    w_base,
                    h_words,
                    sf_words,
                    sf_pad,
                    top_k,
                    k_aligned,
                )
            r += stride_progs

    @triton.jit
    def _swa_mla_kv_gather_i32_kernel(
        kv_i32_ptr,
        swa_rel_ptr,
        mla_slots_ptr,
        out_i32_ptr,
        n_items,
        w_ext,
        k_tot,
        layer_swa_base,
        copy_mla: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else w_ext
        offs = tl.arange(0, 256)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                s = idx // cols
                c = idx - s * cols
                if copy_mla:
                    if c < w_ext:
                        rel = tl.load(swa_rel_ptr + s * w_ext + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    else:
                        m = c - w_ext
                        slot = tl.load(mla_slots_ptr + s * (k_tot - w_ext) + m).to(tl.int64)
                        phys = tl.where(slot > 0, slot, 0)
                else:
                    rel = tl.load(swa_rel_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                dst_row = s * k_tot + c
                val = tl.load(kv_i32_ptr + phys * 256 + offs)
                tl.store(out_i32_ptr + dst_row * 256 + offs, val)

    @triton.jit
    def _swa_mla_kv_gather_fp8_kernel(
        kv_fp8_ptr,
        kv_scale_ptr,
        swa_rel_ptr,
        mla_slots_ptr,
        out_bf16_ptr,
        n_items,
        w_ext,
        k_tot,
        layer_swa_base,
        copy_mla: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else w_ext
        offs = tl.arange(0, 512)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                s = idx // cols
                c = idx - s * cols
                if copy_mla:
                    if c < w_ext:
                        rel = tl.load(swa_rel_ptr + s * w_ext + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    else:
                        m = c - w_ext
                        slot = tl.load(mla_slots_ptr + s * (k_tot - w_ext) + m).to(tl.int64)
                        phys = tl.where(slot > 0, slot, 0)
                else:
                    rel = tl.load(swa_rel_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                dst_row = s * k_tot + c
                sc = tl.load(kv_scale_ptr + phys).to(tl.float32)
                qf = tl.load(kv_fp8_ptr + phys * 512 + offs).to(tl.float32)
                tl.store(out_bf16_ptr + dst_row * 512 + offs, (qf * sc).to(tl.bfloat16))

    @triton.jit
    def _gather_dequant_fp8_kv_kernel(
        kv_fp8_ptr,
        kv_scale_ptr,
        idx_ptr,
        out_bf16_ptr,
        n_items,
        stride_progs: tl.constexpr,
        kv_dim: tl.constexpr,
    ):
        idx = tl.program_id(0)
        offs = tl.arange(0, kv_dim)
        while idx < n_items:
            phys = tl.maximum(tl.load(idx_ptr + idx).to(tl.int64), 0)
            sc = tl.load(kv_scale_ptr + phys).to(tl.float32)
            qf = tl.load(kv_fp8_ptr + phys * kv_dim + offs).to(tl.float32)
            tl.store(out_bf16_ptr + idx * kv_dim + offs, (qf * sc).to(tl.bfloat16))
            idx += stride_progs

    @triton.jit
    def _bf16_top2_pack_kernel(
        logits_ptr,
        out_pack_ptr,
        n_rows,
        v_cols,
        vocab_offset,
        stride_progs: tl.constexpr,
        block_v: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, block_v)
        r = pid
        while r < n_rows:
            row_ptr = logits_ptr + r * v_cols
            best1_v = -1.0e38
            best1_i = 0
            best2_v = -1.0e38
            best2_i = 0
            for c0 in tl.static_range(0, 65536, block_v):
                if c0 < v_cols:
                    cols = c0 + offs
                    m = cols < v_cols
                    x = tl.load(row_ptr + cols, mask=m, other=-1.0e38).to(tl.float32)
                    c_idx = tl.argmax(x, axis=0)
                    c_max = tl.max(x, axis=0)
                    x2 = tl.where(offs == c_idx, -1.0e38, x)
                    c2_idx = tl.argmax(x2, axis=0)
                    c2_max = tl.max(x2, axis=0)
                    g1 = c0 + c_idx
                    g2 = c0 + c2_idx
                    if c_max > best1_v:
                        if c2_max > best1_v:
                            best2_v = c2_max
                            best2_i = g2
                        else:
                            best2_v = best1_v
                            best2_i = best1_i
                        best1_v = c_max
                        best1_i = g1
                    elif c_max > best2_v:
                        best2_v = c_max
                        best2_i = g1
            base_o = out_pack_ptr + r * 4
            tl.store(base_o + 0, best1_v.to(tl.int32, bitcast=True))
            tl.store(base_o + 1, best2_v.to(tl.int32, bitcast=True))
            tl.store(base_o + 2, (best1_i + vocab_offset).to(tl.int32))
            tl.store(base_o + 3, (best2_i + vocab_offset).to(tl.int32))
            r += stride_progs

    @triton.jit
    def _bf16_add_top1_pack_kernel(
        a_ptr,
        b_ptr,
        out_pack_ptr,
        n_rows,
        v_cols,
        b_row_stride,
        b_col_off,
        vocab_offset,
        stride_progs: tl.constexpr,
        block_v: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, block_v)
        r = pid
        while r < n_rows:
            pa = a_ptr + r * v_cols
            pb = b_ptr + r * b_row_stride + b_col_off
            best_v = -1.0e38
            best_i = 0
            for c0 in tl.static_range(0, 65536, block_v):
                if c0 < v_cols:
                    cols = c0 + offs
                    m = cols < v_cols
                    va = tl.load(pa + cols, mask=m, other=-1.0e38).to(tl.float32)
                    vb = tl.load(pb + cols, mask=m, other=0.0).to(tl.float32)
                    s = (va + vb).to(tl.bfloat16).to(tl.float32)
                    s = tl.where(m, s, -1.0e38)
                    ci = tl.argmax(s, axis=0)
                    cv = tl.max(s, axis=0)
                    if cv > best_v:
                        best_v = cv
                        best_i = c0 + ci
            bo = out_pack_ptr + r * 2
            tl.store(bo + 0, best_v.to(tl.int32, bitcast=True))
            tl.store(bo + 1, (best_i + vocab_offset).to(tl.int32))
            r += stride_progs

    @triton.jit
    def _unpack_mxfp8_router_i32_kernel(
        in_ptr,
        peer_ptr,
        mx_out_ptr,
        ids_out_ptr,
        w_out_ptr,
        n_rows,
        dp_rows,
        mx_words: tl.constexpr,
        top_k: tl.constexpr,
        k_pad: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
        has_peer: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        if has_peer:
            in_base = (
                in_ptr + r * packed_words
                if r < dp_rows
                else peer_ptr + (r - dp_rows) * packed_words
            )
        else:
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

    @triton.jit
    def _mhc_mean4_bf16_kernel(
        h_ptr,
        out_ptr,
        n_rows,
        out_stride_r,
        col_offset,
        stride_progs: tl.constexpr,
        hidden: tl.constexpr,
    ):
        r = tl.program_id(0)
        block_h: tl.constexpr = 1024
        offs_blk = tl.arange(0, block_h)
        while r < n_rows:
            h_base = h_ptr + r * 4 * hidden
            o_base = out_ptr + r * out_stride_r + col_offset
            for d0 in tl.static_range(0, hidden, block_h):
                offs = d0 + offs_blk
                h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
                h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
                h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
                h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
                tl.store(o_base + offs, ((h0 + h1 + h2 + h3) * 0.25).to(tl.bfloat16))
            r += stride_progs

    @triton.jit
    def _mtp_stage_norm_rope_scatter(
        kv_src,
        kvw,
        kvw_t0,
        kvw_t1,
        cos_v,
        sin_v,
        slot_row,
        arena_ptr,
        arena_scale_ptr,
        offs,
        pair,
        kv_dim: tl.constexpr,
        tail_off: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
        kv = tl.load(kv_src + offs).to(tl.float32)
        kv_rrms = tl.rsqrt(tl.sum(kv * kv) / float(kv_dim) + eps)
        kv_n_bf16 = (kv * kv_rrms * kvw).to(tl.bfloat16)
        x0 = (
            (tl.load(kv_src + tail_off + pair * 2).to(tl.float32) * kv_rrms * kvw_t0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        x1 = (
            (tl.load(kv_src + tail_off + pair * 2 + 1).to(tl.float32) * kv_rrms * kvw_t1)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        dst = arena_ptr + slot_row * kv_dim
        y0_bf = (x0 * cos_v - x1 * sin_v).to(tl.bfloat16)
        y1_bf = (x0 * sin_v + x1 * cos_v).to(tl.bfloat16)
        if is_fp8_kv:
            kv_f = kv_n_bf16.to(tl.float32)
            y0_f = y0_bf.to(tl.float32)
            y1_f = y1_bf.to(tl.float32)
            head_amax = tl.max(tl.where(offs < tail_off, tl.abs(kv_f), 0.0), axis=0)
            tail_amax = tl.maximum(
                tl.max(tl.abs(y0_f), axis=0),
                tl.max(tl.abs(y1_f), axis=0),
            )
            sc = tl.maximum(tl.maximum(head_amax, tail_amax) * (1.0 / 448.0), 1.0e-12)
            inv_sc = 1.0 / sc
            tl.store(dst + offs, (kv_f * inv_sc).to(tl.float8e4nv))
            tl.store(dst + tail_off + pair * 2, (y0_f * inv_sc).to(tl.float8e4nv))
            tl.store(dst + tail_off + pair * 2 + 1, (y1_f * inv_sc).to(tl.float8e4nv))
            tl.store(arena_scale_ptr + slot_row, sc)
        else:
            tl.store(dst + offs, kv_n_bf16)
            tl.store(dst + tail_off + pair * 2, y0_bf)
            tl.store(dst + tail_off + pair * 2 + 1, y1_bf)

    @triton.jit
    def _mtp3_kv_norm_rope_scatter_kernel(
        kv3_ptr,
        kvw0_ptr,
        kvw1_ptr,
        kvw2_ptr,
        cs_ptr,
        pos_ptr,
        slots_ptr,
        arena_ptr,
        arena_scale_ptr,
        n_rows,
        base0,
        base1,
        base2,
        stride_progs: tl.constexpr,
        kv_dim: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, kv_dim)
        pair = tl.arange(0, 32)
        tail_off: tl.constexpr = kv_dim - 64
        row_stride: tl.constexpr = 3 * kv_dim
        kvw0 = tl.load(kvw0_ptr + offs).to(tl.float32)
        kvw0_t0 = tl.load(kvw0_ptr + tail_off + pair * 2).to(tl.float32)
        kvw0_t1 = tl.load(kvw0_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        kvw1 = tl.load(kvw1_ptr + offs).to(tl.float32)
        kvw1_t0 = tl.load(kvw1_ptr + tail_off + pair * 2).to(tl.float32)
        kvw1_t1 = tl.load(kvw1_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        kvw2 = tl.load(kvw2_ptr + offs).to(tl.float32)
        kvw2_t0 = tl.load(kvw2_ptr + tail_off + pair * 2).to(tl.float32)
        kvw2_t1 = tl.load(kvw2_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        while r < n_rows:
            row_base = kv3_ptr + r * row_stride
            slot_rel = tl.load(slots_ptr + r).to(tl.int64)
            p = tl.maximum(tl.load(pos_ptr + r).to(tl.int64), 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            _mtp_stage_norm_rope_scatter(
                row_base,
                kvw0,
                kvw0_t0,
                kvw0_t1,
                cos_v,
                sin_v,
                slot_rel + base0,
                arena_ptr,
                arena_scale_ptr,
                offs,
                pair,
                kv_dim,
                tail_off,
                is_fp8_kv,
                eps,
            )
            _mtp_stage_norm_rope_scatter(
                row_base + kv_dim,
                kvw1,
                kvw1_t0,
                kvw1_t1,
                cos_v,
                sin_v,
                slot_rel + base1,
                arena_ptr,
                arena_scale_ptr,
                offs,
                pair,
                kv_dim,
                tail_off,
                is_fp8_kv,
                eps,
            )
            _mtp_stage_norm_rope_scatter(
                row_base + 2 * kv_dim,
                kvw2,
                kvw2_t0,
                kvw2_t1,
                cos_v,
                sin_v,
                slot_rel + base2,
                arena_ptr,
                arena_scale_ptr,
                offs,
                pair,
                kv_dim,
                tail_off,
                is_fp8_kv,
                eps,
            )
            r += stride_progs

    @triton.jit
    def _per_row_swa_mla_kv_gather_i32_kernel(
        kv_i32_ptr,
        swa_topk_ptr,
        mla_full_ptr,
        out_i32_ptr,
        valid_i8_ptr,
        n_items,
        k_tot,
        mla_row_stride,
        mla_col_off,
        layer_swa_base,
        copy_mla: tl.constexpr,
        write_valid: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else 128
        offs = tl.arange(0, 256)
        offs32 = tl.arange(0, 32)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                r = idx // cols
                c = idx - r * cols
                if copy_mla:
                    if c < 128:
                        rel = tl.load(swa_topk_ptr + r * 128 + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                    else:
                        m = c - 128
                        slot = tl.load(mla_full_ptr + r * mla_row_stride + mla_col_off + m).to(
                            tl.int64
                        )
                        phys = tl.where(slot >= 0, slot, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(
                                    mla_full_ptr + r * mla_row_stride + mla_col_off + m + offs32
                                )
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                else:
                    rel = tl.load(swa_topk_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    if write_valid:
                        if (c & 31) == 0:
                            v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                            tl.store(
                                valid_i8_ptr + r * k_tot + c + offs32,
                                (v32 >= 0).to(tl.int8),
                            )
                dst_row = r * k_tot + c
                val = tl.load(kv_i32_ptr + phys * 256 + offs)
                tl.store(out_i32_ptr + dst_row * 256 + offs, val)

    @triton.jit
    def _per_row_swa_mla_kv_gather_fp8_kernel(
        kv_fp8_ptr,
        kv_scale_ptr,
        swa_topk_ptr,
        mla_full_ptr,
        out_bf16_ptr,
        valid_i8_ptr,
        n_items,
        k_tot,
        mla_row_stride,
        mla_col_off,
        layer_swa_base,
        copy_mla: tl.constexpr,
        write_valid: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else 128
        offs = tl.arange(0, 512)
        offs32 = tl.arange(0, 32)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                r = idx // cols
                c = idx - r * cols
                if copy_mla:
                    if c < 128:
                        rel = tl.load(swa_topk_ptr + r * 128 + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                    else:
                        m = c - 128
                        slot = tl.load(mla_full_ptr + r * mla_row_stride + mla_col_off + m).to(
                            tl.int64
                        )
                        phys = tl.where(slot >= 0, slot, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(
                                    mla_full_ptr + r * mla_row_stride + mla_col_off + m + offs32
                                )
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                else:
                    rel = tl.load(swa_topk_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    if write_valid:
                        if (c & 31) == 0:
                            v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                            tl.store(
                                valid_i8_ptr + r * k_tot + c + offs32,
                                (v32 >= 0).to(tl.int8),
                            )
                dst_row = r * k_tot + c
                sc = tl.load(kv_scale_ptr + phys).to(tl.float32)
                qf = tl.load(kv_fp8_ptr + phys * 512 + offs).to(tl.float32)
                tl.store(out_bf16_ptr + dst_row * 512 + offs, (qf * sc).to(tl.bfloat16))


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
    sub2_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused 1D-grid 4-stream mHC post-residual (+ optional `sub2_out`) + pre-mix + RMSNorm."""
    rows = int(sub_out.shape[0])
    hidden = int(sub_out.shape[1])
    has_rstd = rstd_out is not None
    rstd_arg = rstd_out if rstd_out is not None else normed_out
    rstd_stride = int(rstd_out.stride(0)) if rstd_out is not None else 1
    has_sub2 = sub2_out is not None
    sub2_arg = sub2_out if sub2_out is not None else sub_out
    _mhc_post_pre_rmsnorm_4stream_1d_kernel[(rows,)](
        sub_out,
        sub2_arg,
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
        has_sub2,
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
    stride_r = int(x.stride(0))
    stride_h = int(x.stride(1))
    if (
        rows >= 1
        and n_heads in (8, 16, 32)
        and head_dim in (128, 256, 512)
        and stride_h == head_dim
        and stride_r == n_heads * head_dim
    ):
        n_progs = min(rows, 56)
        _rope_inplace_64_allheads_kernel[(n_progs,)](
            x,
            cos_sin,
            positions_i32,
            rows,
            56,
            n_heads,
            head_dim,
            stride_r,
            stride_h,
            bool(inverse),
        )
        return x
    _rope_inplace_64_kernel[(rows * n_heads,)](
        x,
        cos_sin,
        positions_i32,
        rows,
        n_heads,
        head_dim,
        stride_r,
        stride_h,
        bool(inverse),
    )
    return x


def triton_moe_unpermute_ep(
    y_sorted: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_w: torch.Tensor,
    out: torch.Tensor,
    *,
    hier_tp4_dp2: bool = False,
) -> torch.Tensor:
    """Fused 1-pass EP MoE unpermute + FP32 weighted sum directly into `out`.

    When `hier_tp4_dp2=True`, writes the `[2 * dp_rows, hidden]` output directly in
    `[TP=4, DP=2, E_q]` 1D quarter-slice layout (`E_q = (dp_rows * hidden) // 4`) so
    `tp_comm.reduce_scatter_bf16 -> dp_comm.reduce_scatter_bf16 -> tp_comm.all_gather_bf16`
    cuts cross-SYS bytes by 4x with zero extra permute kernels.
    """
    rows = int(out.shape[0])
    hidden = int(out.shape[1])
    top_k = int(topk_w.shape[1])
    if hier_tp4_dp2:
        if (rows % 2) != 0 or ((rows // 2) * hidden) % 4096 != 0:
            raise ValueError(
                f"hier_tp4_dp2 requires even rows and (dp_rows * hidden) % 4096 == 0, got rows={rows}, hidden={hidden}"
            )
        dp_rows = rows // 2
    else:
        dp_rows = max(rows, 1)
    if rows <= 0:
        return out
    n_progs = min(rows, 56)
    _moe_unpermute_ep_kernel[(n_progs,)](
        y_sorted,
        expanded_row_idx,
        topk_w,
        out,
        rows,
        dp_rows,
        56,
        top_k,
        hidden,
        bool(hier_tp4_dp2),
    )
    return out


def triton_swa_mla_kv_gather(
    kv_arena: torch.Tensor,
    swa_rel_i32: torch.Tensor,
    mla_slots_i32: torch.Tensor | None,
    out_buf: torch.Tensor,
    *,
    layer_swa_base: int,
    copy_mla: int = 1,
    kv_arena_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 1-pass Triton SWA + cached-MLA paged KV gather into `out_buf` (`dim == 512`)."""
    if kv_arena.storage_offset() != 0 or out_buf.storage_offset() != 0:
        raise ValueError(
            "triton_swa_mla_kv_gather requires zero storage_offset on kv_arena and out_buf"
        )
    dim = int(kv_arena.shape[-1])
    is_fp8 = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if (
        dim != 512
        or out_buf.dtype != torch.bfloat16
        or (not is_fp8 and kv_arena.dtype != torch.bfloat16)
    ):
        raise ValueError(
            f"triton_swa_mla_kv_gather requires BF16/FP8 kv_arena & BF16 out_buf with dim=512, "
            f"got kv={kv_arena.dtype}, out={out_buf.dtype}, dim={dim}"
        )
    if is_fp8 and kv_arena_scale is None:
        raise ValueError("triton_swa_mla_kv_gather requires kv_arena_scale when kv_arena is FP8")
    b = int(swa_rel_i32.shape[0])
    w_ext = int(swa_rel_i32.shape[1])
    c_mla = int(mla_slots_i32.shape[1]) if mla_slots_i32 is not None else 0
    k_tot = w_ext + c_mla
    eff_copy = bool(copy_mla != 0 and c_mla > 0 and mla_slots_i32 is not None)
    cols = k_tot if eff_copy else w_ext
    n_items = b * cols
    if n_items > 0:
        rpp = 1 if n_items <= 224 else (4 if n_items <= 1024 else (16 if n_items <= 8192 else 32))
        swa_c = swa_rel_i32 if swa_rel_i32.is_contiguous() else swa_rel_i32.contiguous()
        if eff_copy and mla_slots_i32 is not None:
            mla_arg = mla_slots_i32 if mla_slots_i32.is_contiguous() else mla_slots_i32.contiguous()
        else:
            mla_arg = swa_c
        if is_fp8:
            assert kv_arena_scale is not None
            _swa_mla_kv_gather_fp8_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena,
                kv_arena_scale,
                swa_c,
                mla_arg,
                out_buf,
                n_items,
                w_ext,
                k_tot,
                int(layer_swa_base),
                eff_copy,
                rpp,
            )
        else:
            _swa_mla_kv_gather_i32_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena.view(torch.int32),
                swa_c,
                mla_arg,
                out_buf.view(torch.int32),
                n_items,
                w_ext,
                k_tot,
                int(layer_swa_base),
                eff_copy,
                rpp,
            )
    return out_buf[: b * k_tot].view(b, k_tot, 1, dim)


def triton_gather_dequant_fp8_kv(
    kv_arena_fp8: torch.Tensor,
    kv_arena_scale: torch.Tensor,
    flat_idx: torch.Tensor,
    out_bf16: torch.Tensor,
) -> torch.Tensor:
    """1-pass 56-AIV persistent gather + per-slot dequant of FP8 `kv_arena` into BF16 `out_bf16`."""
    n_items = int(flat_idx.numel())
    if n_items <= 0:
        return out_bf16[:0]
    dim = int(kv_arena_fp8.shape[-1])
    if dim not in (128, 256, 512):
        raise ValueError(f"triton_gather_dequant_fp8_kv requires dim in (128, 256, 512), got {dim}")
    idx_c = flat_idx if flat_idx.is_contiguous() else flat_idx.contiguous()
    n_progs = min(n_items, 56)
    _gather_dequant_fp8_kv_kernel[(n_progs,)](
        kv_arena_fp8,
        kv_arena_scale,
        idx_c,
        out_bf16,
        n_items,
        56,
        dim,
    )
    return out_bf16[:n_items]


def triton_bf16_top2_pack(
    local_logits: torch.Tensor,
    out_pack: torch.Tensor,
    *,
    vocab_offset: int,
) -> torch.Tensor:
    """1-pass 56-AIV persistent Top-2 `(val_f32_bits, global_id)` pack over `[rows, v_cols]` BF16."""
    rows, v_cols = int(local_logits.shape[0]), int(local_logits.shape[1])
    if rows <= 0:
        return out_pack
    if v_cols <= 0 or v_cols > 65536:
        raise ValueError(f"triton_bf16_top2_pack requires 0 < v_cols <= 65536, got {v_cols}")
    n_progs = min(rows, 56)
    _bf16_top2_pack_kernel[(n_progs,)](
        local_logits,
        out_pack,
        rows,
        v_cols,
        int(vocab_offset),
        56,
        2048,
    )
    return out_pack


def triton_bf16_add_top1_pack(
    local_a: torch.Tensor,
    local_b: torch.Tensor,
    out_pack: torch.Tensor,
    *,
    b_row_stride: int,
    b_col_off: int,
    vocab_offset: int,
) -> torch.Tensor:
    """1-pass 56-AIV persistent `argmax(bf16(a + b_slice))` pack into `[rows, 2]` `int32`."""
    rows, v_cols = int(local_a.shape[0]), int(local_a.shape[1])
    if rows <= 0:
        return out_pack
    if v_cols <= 0 or v_cols > 65536:
        raise ValueError(f"triton_bf16_add_top1_pack requires 0 < v_cols <= 65536, got {v_cols}")
    n_progs = min(rows, 56)
    _bf16_add_top1_pack_kernel[(n_progs,)](
        local_a,
        local_b,
        out_pack,
        rows,
        v_cols,
        int(b_row_stride),
        int(b_col_off),
        int(vocab_offset),
        56,
        2048,
    )
    return out_pack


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
    """1-pass fused Triton-Ascend DeepSeek-V4.1 router (`sqrt(softplus) + bias`, in-UB `topk`, renorm)."""
    rows = int(logits_bf16.shape[0])
    num_e = int(logits_bf16.shape[1])
    if rows <= 0:
        return (
            torch.empty((0, top_k), dtype=torch.float32, device=logits_bf16.device),
            torch.empty((0, top_k), dtype=torch.int32, device=logits_bf16.device),
        )
    if top_k <= 0 or top_k > 16 or top_k > num_e:
        raise ValueError(
            f"triton_dsv41_router_topk requires 0 < top_k <= min(16, num_e), got top_k={top_k}, num_e={num_e}"
        )
    block_e = 1
    while block_e < num_e:
        block_e <<= 1
    rows_per_prog = 4 if rows >= 128 else 1
    grid = ((rows + rows_per_prog - 1) // rows_per_prog,)
    topk_w = torch.empty((rows, top_k), dtype=torch.float32, device=logits_bf16.device)
    topk_i32 = torch.empty((rows, top_k), dtype=torch.int32, device=logits_bf16.device)
    _dsv41_router_fused_topk_kernel[grid](
        logits_bf16,
        gate_bias_f32,
        topk_w,
        topk_i32,
        rows,
        num_e,
        block_e,
        int(top_k),
        rows_per_prog,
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
    kv_arena_scale: torch.Tensor | None = None,
) -> None:
    """Fused Q-RMSNorm (`q_dim % 256 == 0`) + KV-RMSNorm + RoPE-64 + KV-arena scatter on NPU."""
    rows = int(qkv_in.shape[0])
    if rows <= 0:
        return
    q_dim = int(qr_out.shape[1])
    kv_dim = int(kv_norm_weight.shape[0])
    if q_dim <= 0 or (q_dim % 256) != 0 or kv_dim not in (128, 256, 512):
        raise ValueError(
            f"triton_qkv_norm_rope_scatter requires q_dim % 256 == 0 and kv_dim in (128, 256, 512), "
            f"got q_dim={q_dim}, kv_dim={kv_dim}"
        )
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if is_fp8_kv and kv_arena_scale is None:
        raise ValueError(
            "triton_qkv_norm_rope_scatter requires kv_arena_scale when kv_arena is FP8"
        )
    scale_arg = kv_arena_scale if kv_arena_scale is not None else cos_sin
    n_progs = min(rows, 56)
    _qkv_norm_rope_scatter_kernel[(n_progs,)](
        qkv_in,
        q_norm_weight,
        kv_norm_weight,
        cos_sin,
        positions_i32,
        swa_write_base,
        qr_out,
        kv_arena,
        scale_arg,
        rows,
        int(layer_swa_base),
        56,
        q_dim,
        kv_dim,
        is_fp8_kv,
        float(norm_eps),
    )


def triton_kv_norm_rope_scatter(
    kv_in: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    write_slots: torch.Tensor,
    arena: torch.Tensor,
    *,
    arena_base: int = 0,
    norm_eps: float = 1.0e-20,
    norm_out: torch.Tensor | None = None,
    arena_scale: torch.Tensor | None = None,
) -> None:
    """Fused KV-RMSNorm (`kv_dim in (128, 256, 512)`) + optional `norm_out` + RoPE-64 + arena scatter."""
    rows = int(kv_in.shape[0])
    if rows <= 0:
        return
    kv_dim = int(kv_norm_weight.shape[0])
    if kv_dim not in (128, 256, 512):
        raise ValueError(
            f"triton_kv_norm_rope_scatter requires kv_dim in (128, 256, 512), got {kv_dim}"
        )
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and arena.dtype == torch.float8_e4m3fn
    if is_fp8_kv and arena_scale is None:
        raise ValueError("triton_kv_norm_rope_scatter requires arena_scale when arena is FP8")
    has_norm_out = norm_out is not None
    norm_arg = norm_out if norm_out is not None else kv_in
    scale_arg = arena_scale if arena_scale is not None else cos_sin
    n_progs = min(rows, 56)
    _kv_norm_rope_scatter_kernel[(n_progs,)](
        kv_in,
        kv_norm_weight,
        cos_sin,
        positions_i32,
        write_slots,
        arena,
        scale_arg,
        norm_arg,
        rows,
        int(arena_base),
        56,
        kv_dim,
        has_norm_out,
        is_fp8_kv,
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
    valid_i8 = (
        valid_3d
        if (valid_3d.dtype == torch.int8 and valid_3d.is_contiguous())
        else valid_3d.contiguous().view(torch.int8)
    )
    sink_c = attn_sink.contiguous()
    if n_rows >= 8 and n_heads > 0 and (n_heads % 8) == 0 and k_pad <= 1024:
        tiles_per_bw = n_heads // 8
        n_tiles = n_rows // 8
        n_progs = min(n_tiles, 56)
        if 512 < k_seq <= 768:
            _attn_sink_softmax_8h_2seg_bf16_kernel[(n_progs,)](
                scores_bf16,
                valid_i8,
                sink_c,
                scores_bf16,
                n_tiles,
                56,
                tiles_per_bw,
                k_seq,
                512,
                256,
                float(sm_scale),
            )
            return scores_bf16
        _attn_sink_softmax_8h_bf16_kernel[(n_progs,)](
            scores_bf16,
            valid_i8,
            sink_c,
            scores_bf16,
            n_tiles,
            56,
            tiles_per_bw,
            k_seq,
            k_pad,
            float(sm_scale),
        )
        return scores_bf16
    _attn_sink_softmax_bf16_kernel[(n_rows,)](
        scores_bf16,
        valid_i8,
        sink_c,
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
    if rows >= 1 and n_heads in (8, 16, 32) and dim in (128, 256, 512) and out.is_contiguous():
        n_progs = min(rows, 56)
        _rope_inplace_64_allheads_kernel[(n_progs,)](
            out,
            cos_sin,
            positions_i32,
            rows,
            56,
            n_heads,
            dim,
            n_heads * dim,
            dim,
            True,
        )
        return out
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


def triton_dsv41_router_topk_pack_mxfp8(
    logits_bf16: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    valid_rows: int | None = None,
    gate_bias_vl_f32: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-pass fused Triton-Ascend DeepSeek-V4.1 router Top-K + 32B-aligned MXFP8 row pack."""
    rows = int(logits_bf16.shape[0])
    if rows <= 0:
        return packed_out
    num_e = int(logits_bf16.shape[1])
    hidden = int(x_fp8.shape[1])
    if hidden <= 0 or (hidden % 1024) != 0:
        raise ValueError(
            f"triton_dsv41_router_topk_pack_mxfp8 requires hidden % 1024 == 0, got {hidden}"
        )
    if top_k <= 0 or top_k > 16 or top_k > num_e:
        raise ValueError(
            "triton_dsv41_router_topk_pack_mxfp8 requires 0 < top_k <= min(16, num_e), "
            f"got top_k={top_k}, num_e={num_e}"
        )
    block_e = 1
    while block_e < num_e:
        block_e <<= 1
    eff_valid = rows if valid_rows is None else max(0, min(int(valid_rows), rows))
    h_words = hidden // 4
    sf_words = hidden // 128
    sf_pad = 1 << max(sf_words - 1, 0).bit_length()
    k_aligned = ((int(top_k) + 7) // 8) * 8
    packed_words = h_words + sf_words + 2 * k_aligned
    has_vl = gate_bias_vl_f32 is not None and is_image_mask is not None
    bias_vl_arg = (
        gate_bias_vl_f32.contiguous() if has_vl and gate_bias_vl_f32 is not None else gate_bias_f32
    )
    img_mask_arg = (
        is_image_mask.to(torch.int8).contiguous()
        if has_vl and is_image_mask is not None
        else packed_out.view(-1)
    )
    n_progs = min(rows, 56)
    _dsv41_router_topk_pack_mxfp8_i32_kernel[(n_progs,)](
        logits_bf16.contiguous(),
        gate_bias_f32.contiguous(),
        bias_vl_arg,
        img_mask_arg,
        x_fp8.contiguous().view(torch.int8).reshape(rows, hidden).view(torch.int32),
        x_sf.contiguous().view(torch.int8).reshape(rows, hidden // 32).view(torch.int32),
        packed_out.view(torch.int32),
        rows,
        eff_valid,
        56,
        num_e,
        block_e,
        int(top_k),
        h_words,
        sf_words,
        sf_pad,
        k_aligned,
        packed_words,
        float(route_scale),
        has_vl,
    )
    return packed_out


def triton_unpack_mxfp8_router(
    packed_all: torch.Tensor,
    mxfp8_packed_out: torch.Tensor,
    topk_ids_out: torch.Tensor,
    topk_w_out: torch.Tensor,
    *,
    hidden: int,
    x_sf_out: torch.Tensor | None = None,
    packed_peer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass 32B-aligned unpack of `packed_all` (+ optional `packed_peer`) into `(x_fp8, topk_ids, topk_w)`."""
    dp_rows = int(packed_all.shape[0])
    has_peer = packed_peer is not None
    tot_rows = dp_rows + int(packed_peer.shape[0]) if packed_peer is not None else dp_rows
    if int(hidden) <= 0 or (int(hidden) % 1024) != 0:
        raise ValueError(
            f"triton_unpack_mxfp8_router requires hidden % 1024 == 0 for 32B mx_packed row alignment, got {hidden}"
        )
    top_k = int(topk_ids_out.shape[1])
    h_words = int(hidden) // 4
    sf_words = int(hidden) // 128
    mx_words = h_words + sf_words
    k_aligned = ((top_k + 7) // 8) * 8
    packed_words = mx_words + 2 * k_aligned
    if x_sf_out is not None:
        if tot_rows <= 0:
            return mxfp8_packed_out, topk_ids_out, topk_w_out
        sf_pad = 1 << max(sf_words - 1, 0).bit_length()
        peer_arg = packed_peer if packed_peer is not None else packed_all
        n_progs = min(tot_rows, 56)
        _unpack_mxfp8_router_split_i32_kernel[(n_progs,)](
            packed_all.view(torch.int32),
            peer_arg.view(torch.int32),
            mxfp8_packed_out.view(torch.int8).reshape(tot_rows, int(hidden)).view(torch.int32),
            x_sf_out.view(torch.int8).reshape(tot_rows, int(hidden) // 32).view(torch.int32),
            topk_ids_out,
            topk_w_out.view(torch.int32),
            tot_rows,
            dp_rows,
            56,
            h_words,
            sf_words,
            sf_pad,
            top_k,
            k_aligned,
            packed_words,
            has_peer,
        )
        return mxfp8_packed_out, topk_ids_out, topk_w_out
    k_pad = 1 << max(k_aligned - 1, 0).bit_length()
    peer_arg = packed_peer if packed_peer is not None else packed_all
    _unpack_mxfp8_router_i32_kernel[(tot_rows,)](
        packed_all.view(torch.int32),
        peer_arg.view(torch.int32),
        mxfp8_packed_out.view(torch.int32),
        topk_ids_out,
        topk_w_out.view(torch.int32),
        tot_rows,
        dp_rows,
        mx_words,
        top_k,
        k_pad,
        k_aligned,
        packed_words,
        has_peer,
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
        x_sf_i8 = torch.empty((m_ex, hidden // 32), dtype=torch.int8, device=expanded_packed.device)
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


def triton_mhc_mean4_bf16(
    h_stream: torch.Tensor,
    out_buf: torch.Tensor,
    *,
    col_offset: int = 0,
) -> torch.Tensor:
    """1-pass 56-AIV persistent 4-stream FP32 mean -> BF16 into `out_buf[:rows, col_offset:col_offset+hidden]`."""
    rows = int(h_stream.shape[0])
    if rows <= 0:
        return out_buf
    hc = int(h_stream.shape[1])
    hidden = int(h_stream.shape[2])
    if hc != 4 or hidden <= 0 or (hidden % 1024) != 0:
        raise ValueError(
            f"triton_mhc_mean4_bf16 requires shape [rows, 4, hidden] with hidden % 1024 == 0, "
            f"got hc={hc}, hidden={hidden}"
        )
    if not h_stream.is_contiguous() or out_buf.stride(-1) != 1:
        raise ValueError(
            "triton_mhc_mean4_bf16 requires contiguous h_stream and unit-last-stride out_buf"
        )
    n_progs = min(rows, 56)
    _mhc_mean4_bf16_kernel[(n_progs,)](
        h_stream,
        out_buf,
        rows,
        int(out_buf.stride(0)),
        int(col_offset),
        56,
        hidden,
    )
    return out_buf


def triton_mtp3_kv_norm_rope_scatter(
    kv3_in: torch.Tensor,
    kvw0: torch.Tensor,
    kvw1: torch.Tensor,
    kvw2: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    write_slots: torch.Tensor,
    arena: torch.Tensor,
    *,
    base0: int,
    base1: int,
    base2: int,
    norm_eps: float = 1.0e-20,
    arena_scale: torch.Tensor | None = None,
) -> None:
    """Fused 3-stage MTP KV-RMSNorm + RoPE-64 + arena scatter from `[rows, 3 * kv_dim]` `kv3_in`."""
    rows = int(kv3_in.shape[0])
    if rows <= 0:
        return
    kv_dim = int(kvw0.shape[0])
    if (
        kv_dim not in (128, 256, 512)
        or int(kv3_in.shape[1]) != 3 * kv_dim
        or not kv3_in.is_contiguous()
    ):
        raise ValueError(
            f"triton_mtp3_kv_norm_rope_scatter requires contiguous [rows, 3*kv_dim] with kv_dim in "
            f"(128, 256, 512), got shape={tuple(kv3_in.shape)}, kv_dim={kv_dim}"
        )
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and arena.dtype == torch.float8_e4m3fn
    if is_fp8_kv and arena_scale is None:
        raise ValueError("triton_mtp3_kv_norm_rope_scatter requires arena_scale when arena is FP8")
    scale_arg = arena_scale if arena_scale is not None else cos_sin
    n_progs = min(rows, 56)
    _mtp3_kv_norm_rope_scatter_kernel[(n_progs,)](
        kv3_in,
        kvw0,
        kvw1,
        kvw2,
        cos_sin,
        positions_i32,
        write_slots,
        arena,
        scale_arg,
        rows,
        int(base0),
        int(base1),
        int(base2),
        56,
        kv_dim,
        is_fp8_kv,
        float(norm_eps),
    )


def triton_per_row_swa_mla_kv_gather(
    kv_arena: torch.Tensor,
    base_swa_topk: torch.Tensor,
    mla_topk_full: torch.Tensor | None,
    out_buf: torch.Tensor,
    valid_i8_buf: torch.Tensor,
    *,
    rows: int,
    k_tot: int,
    layer_swa_base: int,
    mla_col_off: int = 128,
    copy_mla: int = 1,
    write_valid: int = 1,
    kv_arena_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-row SWA (`128` cols) + cached-MLA (`k_tot - 128` cols) paged KV gather (`dim == 512`).

    Writes 32B-aligned `valid_i8` (`[rows, 1, k_tot]`) when `write_valid != 0` and skips re-gathering
    the `(k_tot - 128)` compressed MLA columns across the 30 non-`index_source` layers when `copy_mla == 0`.
    """
    if (
        kv_arena.storage_offset() != 0
        or out_buf.storage_offset() != 0
        or valid_i8_buf.storage_offset() != 0
    ):
        raise ValueError(
            "triton_per_row_swa_mla_kv_gather requires zero storage_offset on kv_arena, out_buf, valid_i8_buf"
        )
    dim = int(kv_arena.shape[-1])
    is_fp8 = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if (
        dim != 512
        or out_buf.dtype != torch.bfloat16
        or valid_i8_buf.dtype != torch.int8
        or (not is_fp8 and kv_arena.dtype != torch.bfloat16)
    ):
        raise ValueError(
            f"triton_per_row_swa_mla_kv_gather requires BF16/FP8 kv_arena, BF16 out_buf, int8 valid_i8_buf, "
            f"dim=512; got kv={kv_arena.dtype}, out={out_buf.dtype}, valid={valid_i8_buf.dtype}, dim={dim}"
        )
    if is_fp8 and kv_arena_scale is None:
        raise ValueError(
            "triton_per_row_swa_mla_kv_gather requires kv_arena_scale when kv_arena is FP8"
        )
    r_cnt = int(rows)
    k_all = int(k_tot)
    if k_all < 128 or (k_all % 32) != 0 or int(base_swa_topk.shape[1]) != 128:
        raise ValueError(
            f"triton_per_row_swa_mla_kv_gather requires k_tot >= 128, k_tot % 32 == 0, swa_cols == 128; "
            f"got k_tot={k_all}, swa_shape={tuple(base_swa_topk.shape)}"
        )
    c_mla = k_all - 128
    eff_copy = bool(copy_mla != 0 and c_mla > 0 and mla_topk_full is not None)
    if copy_mla != 0 and c_mla > 0 and mla_topk_full is None:
        raise ValueError(
            "triton_per_row_swa_mla_kv_gather requires mla_topk_full when copy_mla != 0 and k_tot > 128"
        )
    eff_write_valid = bool(write_valid != 0)
    cols = k_all if eff_copy else 128
    n_items = r_cnt * cols
    if n_items > 0:
        rpp = 1 if n_items <= 224 else (4 if n_items <= 1024 else (16 if n_items <= 8192 else 32))
        swa_c = base_swa_topk[:r_cnt]
        if not swa_c.is_contiguous():
            swa_c = swa_c.contiguous()
        if eff_copy and mla_topk_full is not None:
            if (
                mla_topk_full.stride(-1) != 1
                or int(mla_topk_full.shape[1]) < int(mla_col_off) + c_mla
            ):
                raise ValueError(
                    "mla_topk_full must have unit last stride and >= mla_col_off + c_mla cols"
                )
            mla_arg = mla_topk_full
            mla_stride = int(mla_topk_full.stride(0))
        else:
            mla_arg = swa_c
            mla_stride = 128
        if is_fp8:
            assert kv_arena_scale is not None
            _per_row_swa_mla_kv_gather_fp8_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena,
                kv_arena_scale,
                swa_c,
                mla_arg,
                out_buf,
                valid_i8_buf,
                n_items,
                k_all,
                mla_stride,
                int(mla_col_off),
                int(layer_swa_base),
                eff_copy,
                eff_write_valid,
                rpp,
            )
        else:
            _per_row_swa_mla_kv_gather_i32_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena.view(torch.int32),
                swa_c,
                mla_arg,
                out_buf.view(torch.int32),
                valid_i8_buf,
                n_items,
                k_all,
                mla_stride,
                int(mla_col_off),
                int(layer_swa_base),
                eff_copy,
                eff_write_valid,
                rpp,
            )
    return (
        out_buf[: r_cnt * k_all].view(r_cnt, k_all, dim),
        valid_i8_buf[: r_cnt * k_all].view(r_cnt, 1, k_all),
    )
