// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Dedicated Prefill-Only Single-Kernel Mix (20 AIC + 40 AIV, KERNEL_TYPE_MIX_AIC_1_2)
// Fused W8A8 MoE for large prefill chunks (T > 512, SP-HC / no in-kernel P2P AR).
//
// Kept in a separate translation unit from `qwen4_mix_w8a8_moe` so T <= 512 decode/verify
// and captured NPUGraph binaries remain 100% byte-identical and unperturbed.
//
// Key prefill-oriented optimizations (0-ULP bit-exact vs `qwen4_mix_w8a8_moe`):
//   - AIC Cube GMM13/GMM2: NT=128 (2x NT_SUB=64 over the identical pack_cube_w8a8_nz layout),
//     MAX_SUB=8 (128 tokens/group -> ~2x fewer HBM weight reloads on uniform and skewed routing),
//     2x more N-tiles (10 for GMM13, 20 for GMM2 -> full 20-AIC saturation even on 1-2 hot experts),
//     and 2-deep 128 KB L0C (`outQCO1`) overlapping Fixpipe with Mmad.
//   - AIV Stage 1a: 4-token batched WholeReduceMax dynamic INT8 quantization (4x fewer V_S stalls,
//     20 KB contiguous MTE2 / 10 KB MTE3 bursts).
//   - AIV Stage 1b: double-buffered topk_ids MTE2 behind vectorized CompareScalar bitmask scan.
//   - AIV Fused Stage 1d+1e: 40-core slot-parallel route_scatter + gather_a_zz eliminating
//     single-core hot-expert serialization, all slot_tok GM traffic, and 1 SyncAll<true>() barrier.
//   - AIV Stage 3 & 5a-1: 4-token batched WholeReduceMax SwiGLU+quant and c2_i32 dequant.
//   - AIV Stage 5a-2: first-source Muls replacing redundant zero-Duplicate + Axpy.

#include "kernel_operator.h"

namespace {

constexpr int32_t Q4_PF_MAX_E_LOC   = 128;
constexpr int32_t Q4_PF_MAX_SLOTS   = 768;
constexpr int32_t Q4_PF_MAX_PER_EXP = 1024;
constexpr int32_t Q4_PF_MAX_SUB     = 8;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> Q4PfUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

template <int32_t KT>
__aicore__ inline void q4_pf_cube_w8a8_gmm_pass(
    int32_t bid,
    int32_t nblocks,
    int32_t g_beg,
    int32_t g_end,
    const int32_t* grp_desc,
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR c_gm,
    int32_t N,
    int32_t K,
    AscendC::TQue<AscendC::QuePosition::B1, 1>& inQB1,
    AscendC::LocalTensor<int8_t>& wL0A,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1)
{
    int32_t n_grp = g_end - g_beg;
    if (n_grp <= 0) {
        return;
    }
    constexpr int32_t NT = 128;
    constexpr int32_t NT_SUB = 64;
    constexpr int32_t MT = 16;
    constexpr int32_t W_SUB = NT_SUB * KT;        // 16 KB (KT=256) or 8 KB (KT=128)
    constexpr int32_t W_TILE_256 = 4 * W_SUB;     // 64 KB (KT=256) or 32 KB (KT=128)
    constexpr int32_t X_TILE = KT * MT;           // 4 KB (KT=256) or 2 KB (KT=128)
    constexpr int32_t C_TILE = NT * MT;           // 2048 int32 = 8 KB

    int32_t n_tiles_256 = N / 256;
    int32_t n_tiles = N / NT;
    int32_t k_tiles = K / KT;
    int32_t total_tasks = n_grp * n_tiles;

    int32_t tasks_per_core = (total_tasks + nblocks - 1) / nblocks;
    int32_t t_beg = bid * tasks_per_core;
    int32_t t_end = t_beg + tasks_per_core;
    if (t_end > total_tasks) {
        t_end = total_tasks;
    }
    if (t_beg >= t_end) {
        return;
    }

    AscendC::GlobalTensor<int8_t> xG, wG;
    AscendC::GlobalTensor<int32_t> cG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c_gm));

    AscendC::LoadData2DParams ldpW;
    ldpW.repeatTimes = (NT_SUB / 16) * (KT / 32);
    ldpW.srcStride = 1;
    ldpW.dstGap = 0;
    ldpW.ifTranspose = false;

    AscendC::LoadData2DParams ldpX;
    ldpX.repeatTimes = KT / 32;
    ldpX.srcStride = 1;
    ldpX.dstGap = 0;
    ldpX.ifTranspose = false;

    int32_t last_g = -1;
    AscendC::LocalTensor<int8_t> x1Loc;

    for (int32_t task = t_beg; task < t_end; ++task) {
        int32_t g = g_beg + (task / n_tiles);
        int32_t nt = task % n_tiles;
        int32_t desc = grp_desc[g];
        int32_t cur_eid = desc >> 16;
        int32_t slot0 = (desc >> 4) & 0xFFF;
        int32_t n_sub = desc & 0xF;

        if (g != last_g) {
            if (last_g >= 0) {
                inQB1.FreeTensor(x1Loc);
            }
            auto x1W = inQB1.AllocTensor<int8_t>();
            AscendC::DataCopy(
                x1W,
                xG[static_cast<int64_t>(slot0) * MT * K],
                n_sub * MT * K);
            inQB1.EnQue(x1W);
            x1Loc = inQB1.DeQue<int8_t>();
            last_g = g;
        }

        int32_t nt256 = nt >> 1;
        int64_t half_off = static_cast<int64_t>(nt & 1) * (2 * W_SUB);
        int64_t w_nt_base =
            (static_cast<int64_t>(cur_eid) * n_tiles_256 + nt256) * k_tiles * W_TILE_256
            + half_off;
        auto c1Loc = outQCO1.AllocTensor<int32_t>();

        // Preload kt=0 (slots 0,1) and kt=1 (slots 2,3) into 64 KB L0A ring
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::LoadData(wL0A[0 * W_SUB], wG[w_nt_base + 0 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::LoadData(wL0A[1 * W_SUB], wG[w_nt_base + 1 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);

        if (k_tiles > 1) {
            int64_t w_off1 = w_nt_base + W_TILE_256;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
            AscendC::LoadData(wL0A[2 * W_SUB], wG[w_off1 + 0 * W_SUB], ldpW);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
            AscendC::LoadData(wL0A[3 * W_SUB], wG[w_off1 + 1 * W_SUB], ldpW);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
        }

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            auto x2Loc = inQB2.AllocTensor<int8_t>();
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::LoadData(
                    x2Loc[s * X_TILE],
                    x1Loc[s * MT * K + kt * X_TILE],
                    ldpX);
            }
            inQB2.EnQue(x2Loc);
            auto x2C = inQB2.DeQue<int8_t>();

            AscendC::MmadParams mp;
            mp.m = NT_SUB;
            mp.n = MT;
            mp.k = KT;
            mp.cmatrixInitVal = (kt == 0);
            mp.cmatrixSource = false;

            const bool is_even = ((kt & 1) == 0);
            if (is_even) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::Mmad(
                        c1Loc[s * C_TILE + 0 * NT_SUB * MT],
                        wL0A[0 * W_SUB],
                        x2C[s * X_TILE],
                        mp);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
                if (kt + 2 < k_tiles) {
                    int64_t w_nxt = w_nt_base + static_cast<int64_t>(kt + 2) * W_TILE_256;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
                    AscendC::LoadData(wL0A[0 * W_SUB], wG[w_nxt + 0 * W_SUB], ldpW);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::Mmad(
                        c1Loc[s * C_TILE + 1 * NT_SUB * MT],
                        wL0A[1 * W_SUB],
                        x2C[s * X_TILE],
                        mp);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
                if (kt + 2 < k_tiles) {
                    int64_t w_nxt = w_nt_base + static_cast<int64_t>(kt + 2) * W_TILE_256;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
                    AscendC::LoadData(wL0A[1 * W_SUB], wG[w_nxt + 1 * W_SUB], ldpW);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
                }
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::Mmad(
                        c1Loc[s * C_TILE + 0 * NT_SUB * MT],
                        wL0A[2 * W_SUB],
                        x2C[s * X_TILE],
                        mp);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
                if (kt + 2 < k_tiles) {
                    int64_t w_nxt = w_nt_base + static_cast<int64_t>(kt + 2) * W_TILE_256;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
                    AscendC::LoadData(wL0A[2 * W_SUB], wG[w_nxt + 0 * W_SUB], ldpW);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::Mmad(
                        c1Loc[s * C_TILE + 1 * NT_SUB * MT],
                        wL0A[3 * W_SUB],
                        x2C[s * X_TILE],
                        mp);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
                if (kt + 2 < k_tiles) {
                    int64_t w_nxt = w_nt_base + static_cast<int64_t>(kt + 2) * W_TILE_256;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
                    AscendC::LoadData(wL0A[3 * W_SUB], wG[w_nxt + 1 * W_SUB], ldpW);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
                }
            }

            inQB2.FreeTensor(x2C);
        }

        outQCO1.EnQue(c1Loc);
        auto c1Out = outQCO1.DeQue<int32_t>();

        AscendC::FixpipeParamsV220 fp;
        fp.nSize = MT;
        fp.mSize = NT;
        fp.srcStride = NT;
        fp.dstStride = MT;
        fp.ndNum = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        for (int32_t s = 0; s < n_sub; ++s) {
            AscendC::Fixpipe(
                cG[(static_cast<int64_t>(slot0 + s) * N + nt * NT) * MT],
                c1Out[s * C_TILE],
                fp);
        }
        outQCO1.FreeTensor(c1Out);
    }

    if (last_g >= 0) {
        inQB1.FreeTensor(x1Loc);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void qwen4_mix_w8a8_moe_prefill(
    GM_ADDR x_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR shared_partial_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR w13_nz_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR w2_nz_gm,
    GM_ADDR w2_sc_gm,
    GM_ADDR x_i8_gm,
    GM_ADDR x_sc_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR tok_map_gm,
    GM_ADDR num_act_gm,
    GM_ADDR route_ws_gm,
    GM_ADDR a13_zz_gm,
    GM_ADDR c13_i32_gm,
    GM_ADDR a2_zz_gm,
    GM_ADDR a2_sc_gm,
    GM_ADDR c2_i32_gm,
    GM_ADDR moe_out_gm,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t has_shared)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // ========================================================================
    // AIC PATH (20 Cube Cores): NT=128, MAX_SUB=8, 2-Deep L0C Fixpipe Overlap
    // ========================================================================
    if ASCEND_IS_AIC {
        int32_t bid = AscendC::GetBlockIdx();
        int32_t nblocks = AscendC::GetBlockNum();

        constexpr int32_t NT = 128;
        constexpr int32_t NT_SUB = 64;
        constexpr int32_t MT = 16;
        constexpr int32_t KT = 256;
        constexpr int32_t W_SUB = NT_SUB * KT;
        constexpr int32_t X_TILE = KT * MT;
        constexpr int32_t C_TILE = NT * MT;

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
        AscendC::TBuf<AscendC::TPosition::A2> wL0ABuf;
        AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
        AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

        pipe.InitBuffer(inQB1, 1, Q4_PF_MAX_SUB * MT * 2560);                   // 320 KB L1
        pipe.InitBuffer(wL0ABuf, 4 * W_SUB);                                    // 64 KB L0A
        pipe.InitBuffer(inQB2, 2, Q4_PF_MAX_SUB * X_TILE);                      // 64 KB L0B
        pipe.InitBuffer(outQCO1, 2, Q4_PF_MAX_SUB * C_TILE * sizeof(int32_t));  // 128 KB L0C
        auto wL0A = wL0ABuf.Get<int8_t>();

        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

        // Barrier 1: Wait for AIV Stage 1 (quant + route + fused scatter/gather_a_zz)
        AscendC::SyncAll<false>();

        AscendC::GlobalTensor<int32_t> numActG, eidG;
        numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
        eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
        AscendC::DataCacheCleanAndInvalid<
            int32_t,
            AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_OUT>(numActG);
        int32_t num_groups = numActG.GetValue(1);
        if (num_groups > Q4_PF_MAX_SLOTS) num_groups = Q4_PF_MAX_SLOTS;
        int32_t grp_desc[Q4_PF_MAX_SLOTS];
        for (int32_t g = 0; g < num_groups; g += 16) {
            AscendC::DataCacheCleanAndInvalid<
                int32_t,
                AscendC::CacheLine::SINGLE_CACHE_LINE,
                AscendC::DcciDst::CACHELINE_OUT>(eidG[Q4_PF_MAX_SLOTS + g]);
        }
        for (int32_t g = 0; g < num_groups; ++g) {
            grp_desc[g] = eidG.GetValue(Q4_PF_MAX_SLOTS + g);
        }

        int32_t g_mid = (num_groups >= 4) ? (num_groups / 2) : 0;

        // Barrier 2: AIC GMM13[0..g_mid)
        q4_pf_cube_w8a8_gmm_pass<256>(
            bid, nblocks, 0, g_mid, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Barrier 3: AIC GMM13[g_mid..num_groups) || AIV SwiGLU[0..s_mid)
        q4_pf_cube_w8a8_gmm_pass<256>(
            bid, nblocks, g_mid, num_groups, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Barrier 4: AIC GMM2[0..g_mid) || AIV SwiGLU[s_mid..num_active)
        if ((I & 255) == 0) {
            q4_pf_cube_w8a8_gmm_pass<256>(
                bid, nblocks, 0, g_mid, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        } else {
            q4_pf_cube_w8a8_gmm_pass<128>(
                bid, nblocks, 0, g_mid, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        }
        AscendC::SyncAll<false>();

        // Barrier 5: AIC GMM2[g_mid..num_groups) || AIV Dequant5a1[0..s_mid)
        if ((I & 255) == 0) {
            q4_pf_cube_w8a8_gmm_pass<256>(
                bid, nblocks, g_mid, num_groups, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        } else {
            q4_pf_cube_w8a8_gmm_pass<128>(
                bid, nblocks, g_mid, num_groups, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        }
        AscendC::SyncAll<false>();

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
        return;
    }

    // ========================================================================
    // AIV PATH (40 Vector Cores): Stages 1 -> 3 -> 5
    // ========================================================================
    if ASCEND_IS_AIV {
        int32_t v_id = AscendC::GetBlockIdx();
        int32_t v_num = AscendC::GetBlockNum() * AscendC::GetTaskRatio();

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 176 * 1024);

        // --------------------------------------------------------------------
        // Stage 1a: 4-token batched WholeReduceMax dynamic INT8 quant
        //           Double-buffered 20 KB MTE2 / 10 KB MTE3 bursts (162 KB UB).
        // --------------------------------------------------------------------
        {
            constexpr int32_t B_Q = 4;
            constexpr int32_t XSC_FLUSH = 256;
            const int32_t h_blks = H / 64;  // 40 for H=2560, 32 for H=2048
            uint32_t off = 0;
            auto xBf16_0 = Q4PfUbAlloc<bfloat16_t>(ub, B_Q * H, off);      // 20 KB
            auto xBf16_1 = Q4PfUbAlloc<bfloat16_t>(ub, B_Q * H, off);      // 20 KB
            auto xFp32 = Q4PfUbAlloc<float>(ub, B_Q * H, off);             // 40 KB
            auto absFp32 = Q4PfUbAlloc<float>(ub, B_Q * H, off);           // 40 KB
            auto qHalf = Q4PfUbAlloc<half>(ub, B_Q * H, off);              // 20 KB
            auto qI8_0 = Q4PfUbAlloc<int8_t>(ub, B_Q * H, off);            // 10 KB
            auto qI8_1 = Q4PfUbAlloc<int8_t>(ub, B_Q * H, off);            // 10 KB
            auto maxTmp = Q4PfUbAlloc<float>(ub, B_Q * 64, off);           // 1 KB
            auto maxBuf = Q4PfUbAlloc<float>(ub, 16, off);                 // 64 B
            auto scChunk = Q4PfUbAlloc<float>(ub, XSC_FLUSH, off);         // 1 KB

            AscendC::GlobalTensor<bfloat16_t> xG;
            AscendC::GlobalTensor<int8_t> xi8G;
            AscendC::GlobalTensor<float> xscG;
            xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
            xi8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8_gm));
            xscG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sc_gm));

            int32_t t_per = (T + v_num - 1) / v_num;
            int32_t tb = v_id * t_per;
            int32_t te = tb + t_per;
            if (te > T) te = T;

            if (tb < te) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

                int32_t nb0 = te - tb;
                if (nb0 > B_Q) nb0 = B_Q;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(xBf16_0, xG[static_cast<int64_t>(tb) * H], nb0 * H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                int32_t sc_base = tb;
                int32_t sc_cnt = 0;
                int32_t step = 0;

                for (int32_t t0 = tb; t0 < te; t0 += B_Q, ++step) {
                    int32_t nb = te - t0;
                    if (nb > B_Q) nb = B_Q;
                    int32_t n_elems = nb * H;
                    const bool is0 = ((step & 1) == 0);
                    auto ev_cur = is0 ? EVENT_ID0 : EVENT_ID1;
                    auto ev_nxt = is0 ? EVENT_ID1 : EVENT_ID0;
                    auto& xIn = is0 ? xBf16_0 : xBf16_1;
                    auto& xNxt = is0 ? xBf16_1 : xBf16_0;
                    auto& qOut = is0 ? qI8_0 : qI8_1;

                    if (t0 + B_Q < te) {
                        int32_t nb_n = te - (t0 + B_Q);
                        if (nb_n > B_Q) nb_n = B_Q;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_nxt);
                        AscendC::DataCopy(
                            xNxt, xG[static_cast<int64_t>(t0 + B_Q) * H], nb_n * H);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_nxt);
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_cur);
                    AscendC::Cast(xFp32, xIn, AscendC::RoundMode::CAST_NONE, n_elems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_cur);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Abs(absFp32, xFp32, n_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceMax(
                        maxTmp,
                        absFp32,
                        uint64_t{64},
                        static_cast<uint8_t>(nb * h_blks),
                        1,
                        1,
                        8,
                        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceMax(
                        maxBuf,
                        maxTmp,
                        static_cast<uint64_t>(h_blks),
                        static_cast<uint8_t>(nb),
                        1,
                        1,
                        static_cast<uint16_t>(h_blks / 8),
                        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

                    for (int32_t r = 0; r < nb; ++r) {
                        float amax = maxBuf.GetValue(r);
                        if (amax < 1.0e-8f) amax = 1.0e-8f;
                        float sc = amax / 127.0f;
                        float inv_sc = 127.0f / amax;
                        scChunk.SetValue(sc_cnt, sc);
                        sc_cnt += 1;
                        AscendC::Muls(xFp32[r * H], xFp32[r * H], inv_sc, H);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(xFp32, xFp32, 127.0f, n_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(xFp32, xFp32, -127.0f, n_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(qHalf, xFp32, AscendC::RoundMode::CAST_RINT, n_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_cur);
                    AscendC::Cast(qOut, qHalf, AscendC::RoundMode::CAST_RINT, n_elems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_cur);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_cur);
                    AscendC::DataCopy(xi8G[static_cast<int64_t>(t0) * H], qOut, n_elems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_cur);

                    if (sc_cnt + B_Q > XSC_FLUSH || t0 + B_Q >= te) {
                        AscendC::DataCopyExtParams cpSc{
                            1, static_cast<uint32_t>(sc_cnt * 4), 0, 0, 0};
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                        AscendC::DataCopyPad(xscG[sc_base], scChunk, cpSc);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                        sc_base = t0 + nb;
                        sc_cnt = 0;
                    }
                }
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1b: Double-buffered topk_ids MTE2 + Vectorized V-pipe route_scan
        //           + parallel tok_map=-1 initialization.
        // --------------------------------------------------------------------
        {
            const int32_t chunk_t = (top_k <= 10) ? 512 : 256;
            constexpr int32_t MAX_CHUNK_ELEMS = 5120;  // 512*10 = 5120, 256*16 = 4096
            constexpr int32_t MAP_STRIDE = 16;
            constexpr int32_t NEG_CHUNK_T = 256;
            constexpr int32_t EXP_BATCH = 4;
            uint32_t off = 0;
            auto idsI32_0 = Q4PfUbAlloc<int32_t>(ub, MAX_CHUNK_ELEMS, off);      // 20 KB
            auto idsI32_1 = Q4PfUbAlloc<int32_t>(ub, MAX_CHUNK_ELEMS, off);      // 20 KB
            auto idsF32 = Q4PfUbAlloc<float>(ub, MAX_CHUNK_ELEMS, off);          // 20 KB
            auto cmpMask = Q4PfUbAlloc<uint8_t>(ub, MAX_CHUNK_ELEMS / 8, off);   // 640 B
            auto negRow = Q4PfUbAlloc<int32_t>(ub, NEG_CHUNK_T * MAP_STRIDE, off);  // 16 KB
            auto tokOut = Q4PfUbAlloc<int32_t>(ub, EXP_BATCH * Q4_PF_MAX_PER_EXP, off);  // 16 KB
            auto cntBuf = Q4PfUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> idsG, tokMapG, wsG;
            idsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));

            AscendC::Duplicate(negRow, static_cast<int32_t>(-1), NEG_CHUNK_T * MAP_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            int32_t t_per = (T + v_num - 1) / v_num;
            int32_t tb = v_id * t_per;
            int32_t te = tb + t_per;
            if (te > T) te = T;
            for (int32_t t0 = tb; t0 < te; t0 += NEG_CHUNK_T) {
                int32_t nt = te - t0;
                if (nt > NEG_CHUNK_T) nt = NEG_CHUNK_T;
                AscendC::DataCopy(
                    tokMapG[static_cast<int64_t>(t0) * MAP_STRIDE], negRow, nt * MAP_STRIDE);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);

            AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
            auto maskU64 = cmpMask.ReinterpretCast<uint64_t>();
            const int32_t exp_stride = EXP_BATCH * v_num;

            for (int32_t e_base = 0; e_base < E_loc; e_base += exp_stride) {
                int32_t my_le[EXP_BATCH];
                int32_t my_cnt[EXP_BATCH];
                int32_t n_my = 0;
                for (int32_t m = 0; m < EXP_BATCH; ++m) {
                    int32_t le = e_base + m * v_num + v_id;
                    if (le < E_loc) {
                        my_le[n_my] = le;
                        my_cnt[n_my] = 0;
                        n_my += 1;
                    }
                }
                if (n_my == 0) continue;

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                {
                    int32_t nt0 = T;
                    if (nt0 > chunk_t) nt0 = chunk_t;
                    AscendC::DataCopyExtParams cpIds0{
                        1, static_cast<uint32_t>(nt0 * top_k * 4), 0, 0, 0};
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::DataCopyPad(idsI32_0, idsG[0], cpIds0, padI32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                }

                int32_t c_step = 0;
                for (int32_t t0 = 0; t0 < T; t0 += chunk_t, ++c_step) {
                    int32_t nt = T - t0;
                    if (nt > chunk_t) nt = chunk_t;
                    int32_t n_elems = nt * top_k;
                    int32_t n_pad = (n_elems + 63) & ~63;
                    int32_t n_words = n_pad >> 6;
                    const bool is0 = ((c_step & 1) == 0);
                    auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
                    auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
                    auto& idsC = is0 ? idsI32_0 : idsI32_1;
                    auto& idsN = is0 ? idsI32_1 : idsI32_0;

                    if (t0 + chunk_t < T) {
                        int32_t nt_n = T - (t0 + chunk_t);
                        if (nt_n > chunk_t) nt_n = chunk_t;
                        AscendC::DataCopyExtParams cpIdsN{
                            1, static_cast<uint32_t>(nt_n * top_k * 4), 0, 0, 0};
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                        AscendC::DataCopyPad(
                            idsN, idsG[static_cast<int64_t>(t0 + chunk_t) * top_k], cpIdsN, padI32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
                    AscendC::Cast(idsF32, idsC, AscendC::RoundMode::CAST_NONE, n_pad);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
                    AscendC::PipeBarrier<PIPE_V>();

                    for (int32_t m = 0; m < n_my; ++m) {
                        float target_f = static_cast<float>(e_lo + my_le[m]);
                        AscendC::CompareScalar(
                            cmpMask, idsF32, target_f, AscendC::CMPMODE::EQ, n_pad);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

                        int32_t cur_c = my_cnt[m];
                        int32_t out_base = m * Q4_PF_MAX_PER_EXP;
                        for (int32_t w = 0; w < n_words; ++w) {
                            uint64_t bits = maskU64.GetValue(w);
                            int32_t rem_bits = n_elems - (w << 6);
                            if (rem_bits < 64) {
                                bits &= (uint64_t{1} << rem_bits) - 1ULL;
                            }
                            while (bits != 0ULL) {
                                int32_t bit = __builtin_ctzll(bits);
                                bits &= (bits - 1ULL);
                                int32_t idx = (w << 6) + bit;
                                int32_t rel_t = (top_k == 10)
                                    ? ((idx * 26215) >> 18)
                                    : ((top_k == 8) ? (idx >> 3) : (idx / top_k));
                                int32_t k = idx - rel_t * top_k;
                                if (cur_c < Q4_PF_MAX_PER_EXP) {
                                    tokOut.SetValue(out_base + cur_c, ((t0 + rel_t) << 4) | k);
                                    cur_c += 1;
                                }
                            }
                        }
                        my_cnt[m] = cur_c;
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    }
                }
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

                for (int32_t m = 0; m < n_my; ++m) {
                    int32_t le = my_le[m];
                    int32_t cnt = my_cnt[m];
                    cntBuf.SetValue(0, cnt);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                    AscendC::DataCopyPad(wsG[le], cntBuf, cp1i32);
                    if (cnt > 0) {
                        int32_t n_al = (cnt + 7) & ~7;
                        AscendC::DataCopy(
                            wsG[256 + static_cast<int64_t>(le) * Q4_PF_MAX_PER_EXP],
                            tokOut[m * Q4_PF_MAX_PER_EXP],
                            n_al);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1c: route_assign (v_id == 0, MAX_SUB=8 groups -> 2x less weight traffic)
        // --------------------------------------------------------------------
        if (v_id == 0) {
            uint32_t off = 0;
            auto expCntBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_E_LOC, off);
            auto expBaseBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_E_LOC, off);
            auto slotEidBuf = Q4PfUbAlloc<int32_t>(ub, 2 * Q4_PF_MAX_SLOTS, off);
            auto slotCntBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_SLOTS, off);
            auto numActBuf = Q4PfUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotEidG, slotCntG, numActG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));

            AscendC::DataCopy(expCntBuf, wsG[0], Q4_PF_MAX_E_LOC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t cap_slots = (max_slots < Q4_PF_MAX_SLOTS) ? max_slots : Q4_PF_MAX_SLOTS;
            int32_t num_slots = 0;
            int32_t num_groups = 0;

            for (int32_t le = 0; le < E_loc; ++le) {
                int32_t cnt = expCntBuf.GetValue(le);
                if (cnt <= 0) {
                    expBaseBuf.SetValue(le, -1);
                    continue;
                }
                int32_t n_sl = (cnt + 15) >> 4;
                if (num_slots + n_sl > cap_slots) {
                    n_sl = cap_slots - num_slots;
                }
                if (n_sl <= 0) {
                    expBaseBuf.SetValue(le, -1);
                    continue;
                }
                expBaseBuf.SetValue(le, (num_slots << 8) | n_sl);
                for (int32_t s = 0; s < n_sl; ++s) {
                    int32_t rem_tok = cnt - s * 16;
                    if (rem_tok > 16) rem_tok = 16;
                    slotEidBuf.SetValue(num_slots + s, le);
                    slotCntBuf.SetValue(num_slots + s, rem_tok);
                }
                int32_t rem_sl = n_sl;
                int32_t sb = num_slots;
                while (rem_sl > 0 && num_groups < Q4_PF_MAX_SLOTS) {
                    int32_t take = (rem_sl > Q4_PF_MAX_SUB) ? Q4_PF_MAX_SUB : rem_sl;
                    slotEidBuf.SetValue(
                        Q4_PF_MAX_SLOTS + num_groups,
                        (le << 16) | (sb << 4) | take);
                    num_groups += 1;
                    sb += take;
                    rem_sl -= take;
                }
                num_slots += n_sl;
            }

            numActBuf.SetValue(0, num_slots);
            numActBuf.SetValue(1, num_groups);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopy(wsG[Q4_PF_MAX_E_LOC], expBaseBuf, Q4_PF_MAX_E_LOC);
            AscendC::DataCopy(numActG, numActBuf, 8);
            if (num_slots > 0) {
                int32_t n_al = (num_slots + 7) & ~7;
                int32_t g_al = (num_groups + 7) & ~7;
                AscendC::DataCopy(slotEidG, slotEidBuf, n_al);
                AscendC::DataCopy(slotEidG[Q4_PF_MAX_SLOTS], slotEidBuf[Q4_PF_MAX_SLOTS], g_al);
                AscendC::DataCopy(slotCntG, slotCntBuf, n_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Fused Stage 1d+1e: 40-core slot-parallel route_scatter + gather_a_zz
        //                    Eliminates single-core hot-expert serialization,
        //                    slot_tok GM traffic, and 1 SyncAll<true>() barrier!
        // --------------------------------------------------------------------
        int32_t num_active = 0;
        int32_t num_groups_v = 0;
        int32_t s_mid = 0;
        {
            constexpr int32_t XSC_CACHE_CAP = 4096;
            uint32_t off = 0;
            auto numActBuf = Q4PfUbAlloc<int32_t>(ub, 8, off);
            auto expBaseBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_E_LOC, off);
            auto slotCntBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_SLOTS, off);
            auto slotEidAll = Q4PfUbAlloc<int32_t>(ub, 2 * Q4_PF_MAX_SLOTS, off);
            auto xScAll = Q4PfUbAlloc<float>(ub, XSC_CACHE_CAP, off);
            auto tokKIn = Q4PfUbAlloc<int32_t>(ub, 16, off);
            auto scOut0 = Q4PfUbAlloc<float>(ub, 16, off);
            auto scOut1 = Q4PfUbAlloc<float>(ub, 16, off);
            auto mapBatch0 = Q4PfUbAlloc<int32_t>(ub, 16 * 8, off);
            auto mapBatch1 = Q4PfUbAlloc<int32_t>(ub, 16 * 8, off);
            auto scOne = Q4PfUbAlloc<float>(ub, 8, off);
            auto rawBuf = Q4PfUbAlloc<int8_t>(ub, 16 * H, off);
            auto zzSlot0 = Q4PfUbAlloc<int8_t>(ub, 16 * H, off);
            auto zzSlot1 = Q4PfUbAlloc<int8_t>(ub, 16 * H, off);

            AscendC::GlobalTensor<int8_t> xi8G, aZzG;
            AscendC::GlobalTensor<int32_t> wsG, cntG, numActG, eidG, tokMapG;
            AscendC::GlobalTensor<float> xscG, slotScG;
            xi8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8_gm));
            aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a13_zz_gm));
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            xscG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sc_gm));
            slotScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));

            AscendC::DataCopy(numActBuf, numActG, 8);
            AscendC::DataCopy(expBaseBuf, wsG[Q4_PF_MAX_E_LOC], Q4_PF_MAX_E_LOC);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_PF_MAX_SLOTS);
            AscendC::DataCopy(slotEidAll, eidG, 2 * Q4_PF_MAX_SLOTS);
            int32_t t_al = (T + 7) & ~7;
            if (t_al <= XSC_CACHE_CAP) {
                AscendC::DataCopy(xScAll, xscG[0], t_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            num_active = numActBuf.GetValue(0);
            num_groups_v = numActBuf.GetValue(1);
            if (num_groups_v > Q4_PF_MAX_SLOTS) num_groups_v = Q4_PF_MAX_SLOTS;
            int32_t g_mid_v = (num_groups_v >= 4) ? (num_groups_v / 2) : 0;
            if (g_mid_v > 0) {
                s_mid = (slotEidAll.GetValue(Q4_PF_MAX_SLOTS + g_mid_v) >> 4) & 0xFFF;
            }

            int32_t k_blocks = H / 32;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;
            AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

            auto rawU16 = rawBuf.ReinterpretCast<uint16_t>();
            auto zzU16_0 = zzSlot0.ReinterpretCast<uint16_t>();
            auto zzU16_1 = zzSlot1.ReinterpretCast<uint16_t>();
            const int32_t h_u16 = H / 2;
            const uint8_t rep_8blk = static_cast<uint8_t>(k_blocks / 8);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            int32_t par = 0;

            for (int32_t slot = v_id; slot < num_active; slot += v_num) {
                int32_t le = slotEidAll.GetValue(slot);
                int32_t cnt = slotCntBuf.GetValue(slot);
                int32_t sb = expBaseBuf.GetValue(le) >> 8;
                int32_t local_sl = slot - sb;

                AscendC::DataCopy(
                    tokKIn,
                    wsG[256 + static_cast<int64_t>(le) * Q4_PF_MAX_PER_EXP
                        + static_cast<int64_t>(local_sl) * 16],
                    16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

                auto ev_p = (par == 0) ? EVENT_ID0 : EVENT_ID1;
                auto& scOut = (par == 0) ? scOut0 : scOut1;
                auto& mapBatch = (par == 0) ? mapBatch0 : mapBatch1;
                auto& zzSlot = (par == 0) ? zzSlot0 : zzSlot1;
                auto& zzU16 = (par == 0) ? zzU16_0 : zzU16_1;

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(ev_p);
                int32_t m_half = (cnt > 8) ? 8 : cnt;
                int64_t map_dst_off[16];
                for (int32_t m = 0; m < m_half; ++m) {
                    int32_t tk = tokKIn.GetValue(m);
                    int32_t t = tk >> 4;
                    int32_t k = tk & 15;
                    AscendC::DataCopy(rawBuf[m * H], xi8G[static_cast<int64_t>(t) * H], H);
                    if (t < XSC_CACHE_CAP && t_al <= XSC_CACHE_CAP) {
                        scOut.SetValue(m, xScAll.GetValue(t));
                    } else {
                        AscendC::DataCopyPad(scOne, xscG[t], cp1i32, padF32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                        scOut.SetValue(m, scOne.GetValue(0));
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
                    }
                    mapBatch.SetValue(m * 8, (slot << 4) | m);
                    map_dst_off[m] = static_cast<int64_t>(t) * 16 + k;
                }
                if (cnt >= 4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                }
                for (int32_t m = m_half; m < cnt; ++m) {
                    int32_t tk = tokKIn.GetValue(m);
                    int32_t t = tk >> 4;
                    int32_t k = tk & 15;
                    AscendC::DataCopy(rawBuf[m * H], xi8G[static_cast<int64_t>(t) * H], H);
                    if (t < XSC_CACHE_CAP && t_al <= XSC_CACHE_CAP) {
                        scOut.SetValue(m, xScAll.GetValue(t));
                    } else {
                        AscendC::DataCopyPad(scOne, xscG[t], cp1i32, padF32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                        scOut.SetValue(m, scOne.GetValue(0));
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
                    }
                    mapBatch.SetValue(m * 8, (slot << 4) | m);
                    map_dst_off[m] = static_cast<int64_t>(t) * 16 + k;
                }
                if (cnt > 8) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);

                // Overlap slotSc + tokMap MTE3 writes with rawBuf MTE2 loads
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(ev_p);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(ev_p);
                AscendC::DataCopy(slotScG[static_cast<int64_t>(slot) * 16], scOut, 16);
                for (int32_t m = 0; m < cnt; ++m) {
                    AscendC::DataCopyPad(tokMapG[map_dst_off[m]], mapBatch[m * 8], cp1i32);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(ev_p);

                int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;
                if (cnt >= 4) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_p);
                    for (int32_t m = 0; m < m_half; ++m) {
                        AscendC::Copy(
                            zzU16[m * 16],
                            rawU16[m * h_u16],
                            uint64_t{128},
                            rep_8blk,
                            AscendC::CopyRepeatParams{16, 1, 128, 8});
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    if (cnt > 8) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                        for (int32_t m = m_half; m < cnt; ++m) {
                            AscendC::Copy(
                                zzU16[m * 16],
                                rawU16[m * h_u16],
                                uint64_t{128},
                                rep_8blk,
                                AscendC::CopyRepeatParams{16, 1, 128, 8});
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_p);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_p);
                    AscendC::DataCopy(aZzG[dst_slot_base], zzSlot, 16 * H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_p);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    if (cnt > 8) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                    }
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID3);
                    for (int32_t m = 0; m < cnt; ++m) {
                        AscendC::DataCopy(
                            aZzG[dst_slot_base + static_cast<int64_t>(m) * 32],
                            rawBuf[m * H],
                            sc_p);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
                }
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                par ^= 1;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        }
        // Barrier 1: Signal AIC GMM13[0..g_mid); Barrier 2: Wait for AIC GMM13[0..g_mid)
        AscendC::SyncAll<false>();
        AscendC::SyncAll<false>();

        // --------------------------------------------------------------------
        // Stage 3: Single-pass 16-row UB Gather + 4-token batched WholeReduceMax
        //          Unclamped SwiGLU + Dynamic INT8 Quant -> a2_zz (150 KB UB).
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_N = 128;
            constexpr int32_t B_M = 4;
            const int32_t i_blks = I / 64;  // 10 for I=640, 8 for I=512
            uint32_t off = 0;
            auto slotEidBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_SLOTS, off);
            auto slotCntBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_SLOTS, off);
            auto xScBuf = Q4PfUbAlloc<float>(ub, 16, off);
            auto gatherOff = Q4PfUbAlloc<uint32_t>(ub, TILE_N, off);
            auto w13Sc = Q4PfUbAlloc<float>(ub, 2 * I, off);
            auto actI32 = Q4PfUbAlloc<int32_t>(ub, 32 * I, off);
            auto scOutBuf0 = Q4PfUbAlloc<float>(ub, 16, off);
            auto scOutBuf1 = Q4PfUbAlloc<float>(ub, 16, off);
            auto a2ZzSlot0 = Q4PfUbAlloc<int8_t>(ub, 16 * I, off);
            auto a2ZzSlot1 = Q4PfUbAlloc<int8_t>(ub, 16 * I, off);

            // Scratch arena (~112 KB base): aliased cleanly between gather (32 KB) and SwiGLU (39 KB)
            uint32_t off_g = off;
            auto cTileG0 = Q4PfUbAlloc<int32_t>(ub, TILE_N * 16, off_g);
            auto cTileU0 = Q4PfUbAlloc<int32_t>(ub, TILE_N * 16, off_g);
            auto cTileG1 = Q4PfUbAlloc<int32_t>(ub, TILE_N * 16, off_g);
            auto cTileU1 = Q4PfUbAlloc<int32_t>(ub, TILE_N * 16, off_g);

            uint32_t off_s = off;
            auto gF = Q4PfUbAlloc<float>(ub, B_M * I, off_s);
            auto uF = Q4PfUbAlloc<float>(ub, B_M * I, off_s);
            auto tF = Q4PfUbAlloc<float>(ub, B_M * I, off_s);
            auto qHalf = Q4PfUbAlloc<half>(ub, B_M * I, off_s);
            auto qI8 = Q4PfUbAlloc<int8_t>(ub, B_M * I, off_s);
            auto maxTmp = Q4PfUbAlloc<float>(ub, B_M * 16, off_s);

            for (int32_t j = 0; j < TILE_N; ++j) {
                gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

            AscendC::GlobalTensor<int32_t> c13G, eidG, cntG;
            AscendC::GlobalTensor<float> w13ScG, xScG, a2ScG;
            AscendC::GlobalTensor<int8_t> a2ZzG;
            c13G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c13_i32_gm));
            w13ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w13_sc_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            xScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));
            a2ZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a2_zz_gm));
            a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));

            AscendC::DataCopy(slotEidBuf, eidG, Q4_PF_MAX_SLOTS);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_PF_MAX_SLOTS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t k_blocks = I / 32;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            auto qI8U16 = qI8.ReinterpretCast<uint16_t>();
            auto a2ZzU16_0 = a2ZzSlot0.ReinterpretCast<uint16_t>();
            auto a2ZzU16_1 = a2ZzSlot1.ReinterpretCast<uint16_t>();
            const int32_t i_u16 = I / 2;
            const uint8_t rep_4blk = static_cast<uint8_t>(k_blocks / 4);
            const int32_t n_tiles_i = I / TILE_N;

            for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
                int32_t s_beg = (half_idx == 0) ? 0 : s_mid;
                int32_t s_end = (half_idx == 0) ? s_mid : num_active;

                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
                int32_t out_par = 0;

                for (int32_t slot = s_beg + v_id; slot < s_end; slot += v_num) {
                    int32_t eid = slotEidBuf.GetValue(slot);
                    int32_t cnt = slotCntBuf.GetValue(slot);
                    int64_t c_slot_base = static_cast<int64_t>(slot) * (2 * I) * 16;
                    int64_t a2_slot_base = static_cast<int64_t>(slot) * 16 * I;

                    AscendC::DataCopy(xScBuf, xScG[static_cast<int64_t>(slot) * 16], 16);
                    AscendC::DataCopy(w13Sc, w13ScG[static_cast<int64_t>(eid) * 2 * I], 2 * I);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::DataCopy(cTileG0, c13G[c_slot_base], TILE_N * 16);
                    AscendC::DataCopy(
                        cTileU0, c13G[c_slot_base + static_cast<int64_t>(I) * 16], TILE_N * 16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                    for (int32_t ti = 0; ti < n_tiles_i; ++ti) {
                        int32_t i0 = ti * TILE_N;
                        const bool is0 = ((ti & 1) == 0);
                        auto ev_c = is0 ? EVENT_ID2 : EVENT_ID3;
                        auto ev_n = is0 ? EVENT_ID3 : EVENT_ID2;
                        auto& cG_cur = is0 ? cTileG0 : cTileG1;
                        auto& cU_cur = is0 ? cTileU0 : cTileU1;
                        auto& cG_nxt = is0 ? cTileG1 : cTileG0;
                        auto& cU_nxt = is0 ? cTileU1 : cTileU0;

                        if (ti + 1 < n_tiles_i) {
                            int32_t i_nxt = (ti + 1) * TILE_N;
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                            AscendC::DataCopy(
                                cG_nxt,
                                c13G[c_slot_base + static_cast<int64_t>(i_nxt) * 16],
                                TILE_N * 16);
                            AscendC::DataCopy(
                                cU_nxt,
                                c13G[c_slot_base + static_cast<int64_t>(I + i_nxt) * 16],
                                TILE_N * 16);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
                        }

                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
                        for (int32_t m = 0; m < cnt; ++m) {
                            auto gRow = actI32[(2 * m) * I];
                            auto uRow = actI32[(2 * m + 1) * I];
                            AscendC::Gather(
                                gRow[i0], cG_cur, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                            AscendC::Gather(
                                uRow[i0], cU_cur, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::PipeBarrier<PIPE_V>();

                    auto ev_out = (out_par == 0) ? EVENT_ID4 : EVENT_ID5;
                    auto& scOutBuf = (out_par == 0) ? scOutBuf0 : scOutBuf1;
                    auto& a2ZzSlot = (out_par == 0) ? a2ZzSlot0 : a2ZzSlot1;
                    auto& a2ZzU16 = (out_par == 0) ? a2ZzU16_0 : a2ZzU16_1;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(ev_out);
                    if (cnt >= 4) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_out);
                    }

                    for (int32_t m0 = 0; m0 < cnt; m0 += B_M) {
                        int32_t nb = cnt - m0;
                        if (nb > B_M) nb = B_M;
                        int32_t nb_i = nb * I;

                        for (int32_t r = 0; r < nb; ++r) {
                            int32_t m = m0 + r;
                            AscendC::Cast(
                                gF[r * I], actI32[(2 * m) * I], AscendC::RoundMode::CAST_NONE, I);
                            AscendC::Cast(
                                uF[r * I], actI32[(2 * m + 1) * I], AscendC::RoundMode::CAST_NONE, I);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        for (int32_t r = 0; r < nb; ++r) {
                            AscendC::Mul(gF[r * I], gF[r * I], w13Sc[0], I);
                            AscendC::Mul(uF[r * I], uF[r * I], w13Sc[I], I);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        for (int32_t r = 0; r < nb; ++r) {
                            float x_sc = xScBuf.GetValue(m0 + r);
                            AscendC::Muls(gF[r * I], gF[r * I], x_sc, I);
                            AscendC::Muls(uF[r * I], uF[r * I], x_sc, I);
                        }
                        AscendC::PipeBarrier<PIPE_V>();

                        // Batched unclamped SwiGLU: silu(gate) * up
                        AscendC::Muls(tF, gF, -1.0f, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mins(tF, tF, 80.0f, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Exp(tF, tF, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(tF, tF, 1.0f, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Reciprocal(tF, tF, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(gF, gF, tF, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(gF, gF, uF, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();

                        AscendC::Abs(tF, gF, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceMax(
                            maxTmp,
                            tF,
                            uint64_t{64},
                            static_cast<uint8_t>(nb * i_blks),
                            1,
                            1,
                            8,
                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                        for (int32_t r = 0; r < nb; ++r) {
                            float amax = maxTmp.GetValue(r * i_blks);
                            for (int32_t b = 1; b < i_blks; ++b) {
                                float v = maxTmp.GetValue(r * i_blks + b);
                                if (v > amax) amax = v;
                            }
                            if (amax < 1.0e-8f) amax = 1.0e-8f;
                            float sc = amax / 127.0f;
                            float inv_sc = 127.0f / amax;
                            scOutBuf.SetValue(m0 + r, sc);
                            AscendC::Muls(gF[r * I], gF[r * I], inv_sc, I);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mins(gF, gF, 127.0f, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Maxs(gF, gF, -127.0f, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(qHalf, gF, AscendC::RoundMode::CAST_RINT, nb_i);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, nb_i);
                        if (cnt >= 4) {
                            AscendC::PipeBarrier<PIPE_V>();
                            for (int32_t r = 0; r < nb; ++r) {
                                AscendC::Copy(
                                    a2ZzU16[(m0 + r) * 16],
                                    qI8U16[r * i_u16],
                                    uint64_t{64},
                                    rep_4blk,
                                    AscendC::CopyRepeatParams{16, 1, 64, 4});
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            for (int32_t r = 0; r < nb; ++r) {
                                AscendC::DataCopy(
                                    a2ZzG[a2_slot_base + static_cast<int64_t>(m0 + r) * 32],
                                    qI8[r * I],
                                    sc_p);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        }
                    }

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    if (cnt >= 4) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_out);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_out);
                        AscendC::DataCopy(a2ZzG[a2_slot_base], a2ZzSlot, 16 * I);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_out);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(ev_out);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(ev_out);
                    AscendC::DataCopy(a2ScG[static_cast<int64_t>(slot) * 16], scOutBuf, 16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(ev_out);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    out_par ^= 1;
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
                // Barrier 3 (half==0) / Barrier 4 (half==1)
                AscendC::SyncAll<false>();
            }
        } else {
            AscendC::SyncAll<false>();
            AscendC::SyncAll<false>();
        }

        // --------------------------------------------------------------------
        // Stage 5a-1: 4-token batched double-buffered (Slot x H-Tile) dequant c2_i32 -> BF16
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_H = 512;
            constexpr int32_t B_M = 4;
            uint32_t off = 0;
            auto slotEidBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_SLOTS, off);
            auto slotCntBuf = Q4PfUbAlloc<int32_t>(ub, Q4_PF_MAX_SLOTS, off);
            auto a2ScBuf0 = Q4PfUbAlloc<float>(ub, 16, off);
            auto a2ScBuf1 = Q4PfUbAlloc<float>(ub, 16, off);
            auto gatherOff = Q4PfUbAlloc<uint32_t>(ub, TILE_H, off);
            auto c2Tile0 = Q4PfUbAlloc<int32_t>(ub, TILE_H * 16, off);
            auto c2Tile1 = Q4PfUbAlloc<int32_t>(ub, TILE_H * 16, off);
            auto w2ScTile0 = Q4PfUbAlloc<float>(ub, TILE_H, off);
            auto w2ScTile1 = Q4PfUbAlloc<float>(ub, TILE_H, off);
            auto rowI32 = Q4PfUbAlloc<int32_t>(ub, B_M * TILE_H, off);
            auto rowFp32 = Q4PfUbAlloc<float>(ub, B_M * TILE_H, off);
            auto slotOutBf16_0 = Q4PfUbAlloc<bfloat16_t>(ub, 16 * TILE_H, off);
            auto slotOutBf16_1 = Q4PfUbAlloc<bfloat16_t>(ub, 16 * TILE_H, off);

            for (int32_t j = 0; j < TILE_H; ++j) {
                gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

            AscendC::GlobalTensor<int32_t> c2G, eidG, cntG;
            AscendC::GlobalTensor<float> w2ScG, a2ScG;
            AscendC::GlobalTensor<bfloat16_t> c2Bf16G;
            c2G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c2_i32_gm));
            w2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w2_sc_gm));
            a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));

            AscendC::DataCopy(slotEidBuf, eidG, Q4_PF_MAX_SLOTS);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_PF_MAX_SLOTS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

            int32_t n_tiles = H / TILE_H;
            const uint16_t out_blk_len = static_cast<uint16_t>((TILE_H * 2) / 32);
            const uint16_t out_dst_stride = static_cast<uint16_t>(((H - TILE_H) * 2) / 32);

            for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
                int32_t s_beg = (half_idx == 0) ? 0 : s_mid;
                int32_t s_end = (half_idx == 0) ? s_mid : num_active;
                int32_t total_htasks = (s_end - s_beg) * n_tiles;

                if (v_id < total_htasks) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

                    {
                        int32_t slot0 = s_beg + (v_id / n_tiles);
                        int32_t h0_0 = (v_id % n_tiles) * TILE_H;
                        int32_t eid0 = slotEidBuf.GetValue(slot0);
                        int64_t c2_base0 = static_cast<int64_t>(slot0) * H * 16;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                        AscendC::DataCopy(a2ScBuf0, a2ScG[static_cast<int64_t>(slot0) * 16], 16);
                        AscendC::DataCopy(
                            w2ScTile0, w2ScG[static_cast<int64_t>(eid0) * H + h0_0], TILE_H);
                        AscendC::DataCopy(
                            c2Tile0,
                            c2G[c2_base0 + static_cast<int64_t>(h0_0) * 16],
                            TILE_H * 16);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    }

                    int32_t step = 0;
                    for (int32_t htask = v_id; htask < total_htasks; htask += v_num, ++step) {
                        const bool is0 = ((step & 1) == 0);
                        auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
                        auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
                        auto& a2Sc_c = is0 ? a2ScBuf0 : a2ScBuf1;
                        auto& w2Sc_c = is0 ? w2ScTile0 : w2ScTile1;
                        auto& c2T_c = is0 ? c2Tile0 : c2Tile1;
                        auto& out_c = is0 ? slotOutBf16_0 : slotOutBf16_1;
                        auto& a2Sc_n = is0 ? a2ScBuf1 : a2ScBuf0;
                        auto& w2Sc_n = is0 ? w2ScTile1 : w2ScTile0;
                        auto& c2T_n = is0 ? c2Tile1 : c2Tile0;

                        int32_t htask_nxt = htask + v_num;
                        if (htask_nxt < total_htasks) {
                            int32_t slot_n = s_beg + (htask_nxt / n_tiles);
                            int32_t h0_n = (htask_nxt % n_tiles) * TILE_H;
                            int32_t eid_n = slotEidBuf.GetValue(slot_n);
                            int64_t c2_base_n = static_cast<int64_t>(slot_n) * H * 16;
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(ev_n);
                            AscendC::DataCopy(
                                a2Sc_n, a2ScG[static_cast<int64_t>(slot_n) * 16], 16);
                            AscendC::DataCopy(
                                w2Sc_n, w2ScG[static_cast<int64_t>(eid_n) * H + h0_n], TILE_H);
                            AscendC::DataCopy(
                                c2T_n,
                                c2G[c2_base_n + static_cast<int64_t>(h0_n) * 16],
                                TILE_H * 16);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ev_n);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
                        }

                        int32_t slot = s_beg + (htask / n_tiles);
                        int32_t h0 = (htask % n_tiles) * TILE_H;
                        int32_t cnt = slotCntBuf.GetValue(slot);
                        int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;

                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(ev_c);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_c);

                        for (int32_t m0 = 0; m0 < cnt; m0 += B_M) {
                            int32_t nb = cnt - m0;
                            if (nb > B_M) nb = B_M;
                            int32_t nb_h = nb * TILE_H;

                            for (int32_t r = 0; r < nb; ++r) {
                                AscendC::Gather(
                                    rowI32[r * TILE_H],
                                    c2T_c,
                                    gatherOff,
                                    static_cast<uint32_t>((m0 + r) * 4),
                                    TILE_H);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(rowFp32, rowI32, AscendC::RoundMode::CAST_NONE, nb_h);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (int32_t r = 0; r < nb; ++r) {
                                AscendC::Mul(rowFp32[r * TILE_H], rowFp32[r * TILE_H], w2Sc_c, TILE_H);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                            for (int32_t r = 0; r < nb; ++r) {
                                float a2sc = a2Sc_c.GetValue(m0 + r);
                                AscendC::Muls(rowFp32[r * TILE_H], rowFp32[r * TILE_H], a2sc, TILE_H);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(
                                out_c[m0 * TILE_H],
                                rowFp32,
                                AscendC::RoundMode::CAST_RINT,
                                nb_h);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(ev_c);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_c);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_c);
                        AscendC::DataCopyParams cpOut{
                            static_cast<uint16_t>(cnt),
                            out_blk_len,
                            0u,
                            out_dst_stride};
                        AscendC::DataCopy(c2Bf16G[dst_slot_base + h0], out_c, cpOut);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_c);
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
                if (half_idx == 0) {
                    // Barrier 5: overlaps AIV Dequant5a1[0..s_mid) with AIC GMM2[g_mid..num_groups)
                    AscendC::SyncAll<false>();
                }
            }
        } else {
            AscendC::SyncAll<false>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 5a-2: Contiguous-chunk token-parallel weighted sum + shared_partial * shared_gate
        //             First-source Muls eliminates zero-Duplicate + Axpy on every active token.
        // --------------------------------------------------------------------
        {
            constexpr int32_t TB = 16;
            uint32_t off = 0;
            auto tokMapChunk = Q4PfUbAlloc<int32_t>(ub, TB * 16, off);
            auto wChunk = Q4PfUbAlloc<float>(ub, TB * 16, off);
            auto sgBf16 = Q4PfUbAlloc<bfloat16_t>(ub, TB, off);
            auto sgFp32 = Q4PfUbAlloc<float>(ub, TB, off);
            auto inBf16_0 = Q4PfUbAlloc<bfloat16_t>(ub, H, off);
            auto inBf16_1 = Q4PfUbAlloc<bfloat16_t>(ub, H, off);
            auto inFp32 = Q4PfUbAlloc<float>(ub, H, off);
            auto accFp32 = Q4PfUbAlloc<float>(ub, H, off);
            auto outBf16_0 = Q4PfUbAlloc<bfloat16_t>(ub, H, off);
            auto outBf16_1 = Q4PfUbAlloc<bfloat16_t>(ub, H, off);

            AscendC::GlobalTensor<int32_t> tokMapG;
            AscendC::GlobalTensor<float> topkWG;
            AscendC::GlobalTensor<bfloat16_t> c2Bf16G, outG, shG, sgG;
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            topkWG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(moe_out_gm));
            const bool use_sh =
                (has_shared != 0 && shared_partial_gm != nullptr && shared_gate_gm != nullptr);
            if (use_sh) {
                shG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_partial_gm));
                sgG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_gm));
            }

            AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

            int32_t t_per = (T + v_num - 1) / v_num;
            int32_t tb = v_id * t_per;
            int32_t te = tb + t_per;
            if (te > T) te = T;

            if (tb < te) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                int32_t out_par = 0;

                for (int32_t t0 = tb; t0 < te; t0 += TB) {
                    int32_t nb = te - t0;
                    if (nb > TB) nb = TB;
                    AscendC::DataCopy(
                        tokMapChunk, tokMapG[static_cast<int64_t>(t0) * 16], nb * 16);
                    AscendC::DataCopyExtParams cpW{
                        1, static_cast<uint32_t>(nb * top_k * 4), 0, 0, 0};
                    AscendC::DataCopyPad(
                        wChunk, topkWG[static_cast<int64_t>(t0) * top_k], cpW, padF32);
                    if (use_sh) {
                        AscendC::DataCopyExtParams cpSg{
                            1, static_cast<uint32_t>(nb * 2), 0, 0, 0};
                        AscendC::DataCopyPad(sgBf16, sgG[t0], cpSg, padBf16);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                    if (use_sh) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                        AscendC::Cast(sgFp32, sgBf16, AscendC::RoundMode::CAST_NONE, TB);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);

                    for (int32_t dt = 0; dt < nb; ++dt) {
                        int32_t t = t0 + dt;
                        int64_t src_off[17];
                        float src_w[17];
                        uint8_t src_is_sh[17];
                        int32_t n_src = 0;

                        int32_t tm_base = dt * 16;
                        int32_t w_base = dt * top_k;
                        for (int32_t k = 0; k < top_k; ++k) {
                            int32_t packed = tokMapChunk.GetValue(tm_base + k);
                            if (packed < 0) continue;
                            int32_t slot = packed >> 4;
                            int32_t m = packed & 15;
                            src_off[n_src] = (static_cast<int64_t>(slot) * 16 + m) * H;
                            src_w[n_src] = wChunk.GetValue(w_base + k);
                            src_is_sh[n_src] = 0;
                            n_src += 1;
                        }
                        if (use_sh) {
                            src_off[n_src] = static_cast<int64_t>(t) * H;
                            src_w[n_src] = sgFp32.GetValue(dt);
                            src_is_sh[n_src] = 1;
                            n_src += 1;
                        }

                        if (n_src > 0) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            if (src_is_sh[0] != 0) {
                                AscendC::DataCopy(inBf16_0, shG[src_off[0]], H);
                            } else {
                                AscendC::DataCopy(inBf16_0, c2Bf16G[src_off[0]], H);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                            for (int32_t j = 0; j < n_src; ++j) {
                                const bool is0 = ((j & 1) == 0);
                                auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
                                auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
                                auto& in_c = is0 ? inBf16_0 : inBf16_1;
                                auto& in_n = is0 ? inBf16_1 : inBf16_0;

                                if (j + 1 < n_src) {
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                                    if (src_is_sh[j + 1] != 0) {
                                        AscendC::DataCopy(in_n, shG[src_off[j + 1]], H);
                                    } else {
                                        AscendC::DataCopy(in_n, c2Bf16G[src_off[j + 1]], H);
                                    }
                                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
                                }

                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
                                AscendC::Cast(inFp32, in_c, AscendC::RoundMode::CAST_NONE, H);
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
                                AscendC::PipeBarrier<PIPE_V>();
                                if (j == 0) {
                                    AscendC::Muls(accFp32, inFp32, src_w[0], H);
                                } else {
                                    AscendC::Axpy(accFp32, inFp32, src_w[j], H);
                                }
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        } else {
                            AscendC::Duplicate(accFp32, 0.0f, H);
                            AscendC::PipeBarrier<PIPE_V>();
                        }

                        auto ev_o = (out_par == 0) ? EVENT_ID2 : EVENT_ID3;
                        auto& out_b = (out_par == 0) ? outBf16_0 : outBf16_1;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_o);
                        AscendC::Cast(out_b, accFp32, AscendC::RoundMode::CAST_RINT, H);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_o);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_o);
                        AscendC::DataCopy(outG[static_cast<int64_t>(t) * H], out_b, H);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_o);
                        out_par ^= 1;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                    if (use_sh) {
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
                    }
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            }
        }
    }
}
