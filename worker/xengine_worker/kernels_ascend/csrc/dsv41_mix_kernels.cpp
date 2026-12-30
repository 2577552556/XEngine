// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Single-Kernel Mix (20 AIC + 40 AIV, KERNEL_TYPE_MIX_AIC_1_2) Fused W8A8 MoE
// for 16-Die Huawei Ascend 910C (Atlas A3).
//
// Fuses all 11 MoE operations per layer into ONE kernel launch:
//   AIV Stage 1: quant_pack_meta -> HCCS P2P all_gather -> route_scan/assign/scatter -> gather_a_zz
//   AIC Stage 2: 4-deep direct GM->L0A Cube W8A8 GMM13 (N=2*I, K=H)
//   AIV Stage 3: fused dequant + SwiGLU + dynamic INT8 quant + zZ pack (fast path cnt<=4)
//   AIC Stage 4: 4-deep direct GM->L0A Cube W8A8 GMM2  (N=H, K=I)
//   AIV Stage 5: dequant_reduce (zero-hit fast copy) -> HCCS P2P reduce_scatter BF16
//
// Eliminates 400 inter-kernel launch/sync bubbles per 40-layer step (~8.2 ms)
// and reuses Cube L1/L0A/L0B/L0C allocations across GMM13 and GMM2.

#include "kernel_operator.h"

namespace {

constexpr int64_t XENGINE_MIX_P2P_FLAG_SLOT_BYTES = 2048;
constexpr int64_t XENGINE_MIX_P2P_DATA_BASE_OFF   = 8192;
constexpr int64_t XENGINE_MIX_P2P_DATA_SLOT_BYTES = 8 * 1024 * 1024;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> MixUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

__aicore__ inline int64_t xengine_mix_p2p_load_i64_mte2(
    GM_ADDR addr,
    AscendC::LocalTensor<int64_t>& tmpUb)
{
    AscendC::GlobalTensor<int64_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(addr));
    AscendC::DataCopy(tmpUb, g, 4);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
    int64_t val = tmpUb.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
    return val;
}

__aicore__ inline void xengine_mix_cube_gmm_pass(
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
    AscendC::TQue<AscendC::QuePosition::CO1, 1>& outQCO1)
{
    int32_t n_grp = g_end - g_beg;
    if (n_grp <= 0) {
        return;
    }
    constexpr int32_t NT = 256;
    constexpr int32_t NT_SUB = 64;
    constexpr int32_t MT = 16;
    constexpr int32_t KT = 256;
    constexpr int32_t W_SUB = NT_SUB * KT;     // 16 KB
    constexpr int32_t W_TILE = NT * KT;        // 64 KB
    constexpr int32_t X_TILE = KT * MT;        // 4 KB
    constexpr int32_t C_TILE = NT * MT;        // 4096 int32 = 16 KB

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

        int64_t w_nt_base =
            (static_cast<int64_t>(cur_eid) * n_tiles + nt) * k_tiles * W_TILE;
        auto c1Loc = outQCO1.AllocTensor<int32_t>();

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::LoadData(wL0A[0 * W_SUB], wG[w_nt_base + 0 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::LoadData(wL0A[1 * W_SUB], wG[w_nt_base + 1 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::LoadData(wL0A[2 * W_SUB], wG[w_nt_base + 2 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            int64_t w_off = w_nt_base + static_cast<int64_t>(kt) * W_TILE;

            auto x2Loc = inQB2.AllocTensor<int8_t>();
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::LoadData(
                    x2Loc[s * X_TILE],
                    x1Loc[s * MT * K + kt * X_TILE],
                    ldpX);
            }
            inQB2.EnQue(x2Loc);

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
            AscendC::LoadData(wL0A[3 * W_SUB], wG[w_off + 3 * W_SUB], ldpW);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);

            auto x2C = inQB2.DeQue<int8_t>();
            AscendC::MmadParams mp;
            mp.m = NT_SUB;
            mp.n = MT;
            mp.k = KT;
            mp.cmatrixInitVal = (kt == 0);
            mp.cmatrixSource = false;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 0 * NT_SUB * MT], wL0A[0 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
                AscendC::LoadData(wL0A[0 * W_SUB], wG[w_off + W_TILE + 0 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 1 * NT_SUB * MT], wL0A[1 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
                AscendC::LoadData(wL0A[1 * W_SUB], wG[w_off + W_TILE + 1 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 2 * NT_SUB * MT], wL0A[2 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
                AscendC::LoadData(wL0A[2 * W_SUB], wG[w_off + W_TILE + 2 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 3 * NT_SUB * MT], wL0A[3 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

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

// Ascend 950 (dav_3510 / __DAV_C310__) uses native MXFP4 MegaMoE/GMM and does not
// instantiate 910C int4b_t LoadData<int4b_t> cube bit-split instructions.
#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)
__aicore__ inline void xengine_mix_cube_w4a8_gmm_pass(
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
    AscendC::TQue<AscendC::QuePosition::A1, 2>& inQA1,
    AscendC::TQue<AscendC::QuePosition::B1, 1>& inQB1,
    AscendC::TQue<AscendC::QuePosition::A2, 2>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 1>& outQCO1)
{
    int32_t n_grp = g_end - g_beg;
    if (n_grp <= 0) {
        return;
    }
    constexpr int32_t NT = 256;
    constexpr int32_t MT = 16;
    constexpr int32_t KT = 256;
    constexpr int32_t W_TILE_BYTES = (NT * KT) / 2;   // 32 KB (one 4-bit L0A tile)
    constexpr int32_t X_TILE_BYTES = (KT * MT) / 2;   // 2 KB  (one 4-bit L0B tile)
    constexpr int32_t C_TILE       = NT * MT;         // 4096 int32 = 16 KB
    constexpr int32_t K_PER_L1     = 5;               // 5 * 32 KB = 160 KB GM->L1 burst

    int32_t n_tiles = N / NT;
    int32_t k_tiles = K / KT;
    int32_t n_chunks = (k_tiles + K_PER_L1 - 1) / K_PER_L1;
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

    // 4-bit fractal: M0=16, K0=64 (512 B per fractal)
    AscendC::LoadData2DParams ldpW;
    ldpW.repeatTimes = (NT / 16) * (KT / 64);  // 64
    ldpW.srcStride = 1;
    ldpW.dstGap = 0;
    ldpW.ifTranspose = false;

    AscendC::LoadData2DParams ldpX;
    ldpX.repeatTimes = KT / 64;                // 4
    ldpX.srcStride = 1;
    ldpX.dstGap = 0;
    ldpX.ifTranspose = false;

    // Prefetch first W chunk of t_beg
    {
        int32_t g0 = g_beg + (t_beg / n_tiles);
        int32_t nt0 = t_beg % n_tiles;
        int32_t eid0 = grp_desc[g0] >> 16;
        int64_t w_base0 = (static_cast<int64_t>(eid0) * n_tiles + nt0) * k_tiles * W_TILE_BYTES;
        int32_t cnt0 = (k_tiles < K_PER_L1) ? k_tiles : K_PER_L1;
        auto w1W = inQA1.AllocTensor<int8_t>();
        AscendC::DataCopy(w1W, wG[w_base0], cnt0 * W_TILE_BYTES);
        inQA1.EnQue(w1W);
    }

    int32_t last_g = -1;
    int32_t x_slot_bytes = (MT * K) / 2;
    AscendC::LocalTensor<int8_t> x1LocBytes;

    for (int32_t task = t_beg; task < t_end; ++task) {
        int32_t g = g_beg + (task / n_tiles);
        int32_t nt = task % n_tiles;
        int32_t desc = grp_desc[g];
        int32_t cur_eid = desc >> 16;
        int32_t slot0 = (desc >> 4) & 0xFFF;
        int32_t n_sub = desc & 0xF;

        if (g != last_g) {
            if (last_g >= 0) {
                inQB1.FreeTensor(x1LocBytes);
            }
            auto x1W = inQB1.AllocTensor<int8_t>();
            AscendC::DataCopy(
                x1W,
                xG[static_cast<int64_t>(slot0) * x_slot_bytes],
                n_sub * x_slot_bytes);
            inQB1.EnQue(x1W);
            x1LocBytes = inQB1.DeQue<int8_t>();
            last_g = g;
        }

        int64_t w_nt_base =
            (static_cast<int64_t>(cur_eid) * n_tiles + nt) * k_tiles * W_TILE_BYTES;
        auto c1Loc = outQCO1.AllocTensor<int32_t>();

        for (int32_t ch = 0; ch < n_chunks; ++ch) {
            int32_t kt0 = ch * K_PER_L1;
            int32_t cnt = k_tiles - kt0;
            if (cnt > K_PER_L1) cnt = K_PER_L1;

            // Continuous cross-chunk and cross-task GM->L1 prefetch
            if (ch + 1 < n_chunks) {
                int32_t kt_next = (ch + 1) * K_PER_L1;
                int32_t cnt_next = k_tiles - kt_next;
                if (cnt_next > K_PER_L1) cnt_next = K_PER_L1;
                auto w1Next = inQA1.AllocTensor<int8_t>();
                AscendC::DataCopy(
                    w1Next,
                    wG[w_nt_base + static_cast<int64_t>(kt_next) * W_TILE_BYTES],
                    cnt_next * W_TILE_BYTES);
                inQA1.EnQue(w1Next);
            } else if (task + 1 < t_end) {
                int32_t g_n = g_beg + ((task + 1) / n_tiles);
                int32_t nt_n = (task + 1) % n_tiles;
                int32_t eid_n = grp_desc[g_n] >> 16;
                int64_t w_base_n =
                    (static_cast<int64_t>(eid_n) * n_tiles + nt_n) * k_tiles * W_TILE_BYTES;
                int32_t cnt_n = (k_tiles < K_PER_L1) ? k_tiles : K_PER_L1;
                auto w1Next = inQA1.AllocTensor<int8_t>();
                AscendC::DataCopy(w1Next, wG[w_base_n], cnt_n * W_TILE_BYTES);
                inQA1.EnQue(w1Next);
            }

            auto w1Bytes = inQA1.DeQue<int8_t>();
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t kt = kt0 + j;
                auto w2Bytes = inQA2.AllocTensor<int8_t>();
                AscendC::LoadData(
                    w2Bytes.ReinterpretCast<AscendC::int4b_t>(),
                    w1Bytes[j * W_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                    ldpW);
                inQA2.EnQue(w2Bytes);

                auto x2Bytes = inQB2.AllocTensor<int8_t>();
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::LoadData(
                        x2Bytes[s * X_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                        x1LocBytes[s * x_slot_bytes + kt * X_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                        ldpX);
                }
                inQB2.EnQue(x2Bytes);

                auto w2C = inQA2.DeQue<int8_t>();
                auto x2C = inQB2.DeQue<int8_t>();

                AscendC::MmadParams mp;
                mp.m = NT;
                mp.n = MT;
                mp.k = KT;
                mp.cmatrixInitVal = (kt == 0);
                mp.cmatrixSource = false;

                auto w2S4 = w2C.ReinterpretCast<AscendC::int4b_t>();
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::Mmad(
                        c1Loc[s * C_TILE],
                        w2S4,
                        x2C[s * X_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                        mp);
                }

                inQA2.FreeTensor(w2C);
                inQB2.FreeTensor(x2C);
            }
            inQA1.FreeTensor(w1Bytes);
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
        inQB1.FreeTensor(x1LocBytes);
    }
}
#endif

}  // namespace

extern "C" __global__ __aicore__ void dsv41_mix_w8a8_moe(
    GM_ADDR x_slice_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR w13_nz_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR w2_nz_gm,
    GM_ADDR w2_sc_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR x_pack_gm,
    GM_ADDR x_ag_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_tok_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR tok_map_gm,
    GM_ADDR num_act_gm,
    GM_ADDR route_ws_gm,
    GM_ADDR a13_zz_gm,
    GM_ADDR c13_i32_gm,
    GM_ADDR a2_zz_gm,
    GM_ADDR a2_sc_gm,
    GM_ADDR c2_i32_gm,
    GM_ADDR y_all_gm,
    GM_ADDR moe_out_gm,
    int32_t M,
    int32_t H,
    int32_t I,
    int32_t rank,
    int32_t world_size,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    float swiglu_limit)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // ========================================================================
    // AIC PATH (20 Cube Cores): GMM13 -> signal -> wait -> GMM2 -> signal
    // ========================================================================
    if ASCEND_IS_AIC {
        int32_t bid = AscendC::GetBlockIdx();
        int32_t nblocks = AscendC::GetBlockNum();

        constexpr int32_t NT = 256;
        constexpr int32_t NT_SUB = 64;
        constexpr int32_t MT = 16;
        constexpr int32_t KT = 256;
        constexpr int32_t MAX_SUB = 4;
        constexpr int32_t W_SUB = NT_SUB * KT;
        constexpr int32_t X_TILE = KT * MT;
        constexpr int32_t C_TILE = NT * MT;

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
        AscendC::TBuf<AscendC::TPosition::A2> wL0ABuf;
        AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
        AscendC::TQue<AscendC::QuePosition::CO1, 1> outQCO1;

        pipe.InitBuffer(inQB1, 1, MAX_SUB * MT * 5120);
        pipe.InitBuffer(wL0ABuf, 4 * W_SUB);
        pipe.InitBuffer(inQB2, 2, MAX_SUB * X_TILE);
        pipe.InitBuffer(outQCO1, 1, MAX_SUB * C_TILE * sizeof(int32_t));
        auto wL0A = wL0ABuf.Get<int8_t>();

        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

        // Wait for AIV Stage 1 (quant_pack + AG + route + gather_a_zz)
        AscendC::SyncAll<false>();

        AscendC::GlobalTensor<int32_t> numActG, eidG;
        numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
        eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
        AscendC::DataCacheCleanAndInvalid<
            int32_t,
            AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_OUT>(numActG);
        int32_t num_groups = numActG.GetValue(1);
        int32_t grp_desc[128];
        if (num_groups > 128) num_groups = 128;
        for (int32_t g = 0; g < num_groups; g += 16) {
            AscendC::DataCacheCleanAndInvalid<
                int32_t,
                AscendC::CacheLine::SINGLE_CACHE_LINE,
                AscendC::DcciDst::CACHELINE_OUT>(eidG[128 + g]);
        }
        for (int32_t g = 0; g < num_groups; ++g) {
            grp_desc[g] = eidG.GetValue(128 + g);
        }

        int32_t g_mid = num_groups / 2;

        // 2-Half Overlapped AIC<->AIV Pipeline (5 hardware SyncAll<false> barriers):
        // Step A: AIC GMM13[0..g_mid)
        xengine_mix_cube_gmm_pass(
            bid, nblocks, 0, g_mid, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Step B: AIC GMM13[g_mid..num_groups) || AIV SwiGLU[0..s_mid)
        xengine_mix_cube_gmm_pass(
            bid, nblocks, g_mid, num_groups, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Step C: AIC GMM2[0..g_mid) || AIV SwiGLU[s_mid..num_active)
        xengine_mix_cube_gmm_pass(
            bid, nblocks, 0, g_mid, grp_desc,
            a2_zz_gm, w2_nz_gm, c2_i32_gm,
            H, I,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Step D: AIC GMM2[g_mid..num_groups) || AIV Dequant5a1[0..s_mid)
        xengine_mix_cube_gmm_pass(
            bid, nblocks, g_mid, num_groups, grp_desc,
            a2_zz_gm, w2_nz_gm, c2_i32_gm,
            H, I,
            inQB1, wL0A, inQB2, outQCO1);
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
        int32_t T_all = M * world_size;
        int32_t row_stride = H + 64;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 176 * 1024);

        // --------------------------------------------------------------------
        // Stage 1a: quant_pack_meta (x_slice BF16 -> x_pack INT8 + 64B meta)
        // --------------------------------------------------------------------
        {
            uint32_t off = 0;
            auto xBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);
            auto xFp32 = MixUbAlloc<float>(ub, H, off);
            auto absFp32 = MixUbAlloc<float>(ub, H, off);
            auto workFp32 = MixUbAlloc<float>(ub, H, off);
            auto qHalf = MixUbAlloc<half>(ub, H, off);
            auto qI8 = MixUbAlloc<int8_t>(ub, H + 64, off);
            auto maxBuf = MixUbAlloc<float>(ub, 8, off);
            auto idsBuf = MixUbAlloc<int32_t>(ub, 16, off);
            auto wBuf = MixUbAlloc<float>(ub, 16, off);
            auto metaI32 = qI8[H].ReinterpretCast<int32_t>();
            auto metaF32 = qI8[H].ReinterpretCast<float>();

            AscendC::GlobalTensor<bfloat16_t> xG;
            AscendC::GlobalTensor<int32_t> idsG;
            AscendC::GlobalTensor<float> wG;
            AscendC::GlobalTensor<int8_t> outG;
            xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_slice_gm));
            idsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
            wG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_pack_gm));

            AscendC::DataCopyPadExtParams<int32_t> i32_pad{false, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> f32_pad{false, 0, 0, 0};
            AscendC::DataCopyExtParams tk_params{
                1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};

            for (int32_t m = v_id; m < M; m += v_num) {
                AscendC::DataCopy(xBf16, xG[static_cast<int64_t>(m) * H], H);
                AscendC::DataCopyPad(idsBuf, idsG[static_cast<int64_t>(m) * top_k], tk_params, i32_pad);
                AscendC::DataCopyPad(wBuf, wG[static_cast<int64_t>(m) * top_k], tk_params, f32_pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(absFp32, xFp32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, H, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float amax = maxBuf.GetValue(0);
                if (amax < 1.0e-8f) amax = 1.0e-8f;
                float sc = amax / 127.0f;
                float inv_sc = 127.0f / amax;

                AscendC::Muls(xFp32, xFp32, inv_sc, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(xFp32, xFp32, 127.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(xFp32, xFp32, -127.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalf, xFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, H);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                metaF32.SetValue(0, sc);
                for (int32_t k = 0; k < top_k; ++k) {
                    metaI32.SetValue(1 + k, idsBuf.GetValue(k));
                    metaF32.SetValue(1 + top_k + k, wBuf.GetValue(k));
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

                AscendC::DataCopy(outG[static_cast<int64_t>(m) * row_stride], qI8, row_stride);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1b: HCCS P2P AllGather (x_pack -> x_ag) on v_id < world_size
        // --------------------------------------------------------------------
        if (v_id < world_size) {
            int32_t p = v_id;
            int32_t chunk_bytes = M * row_stride;
            auto buf = ub.Get<int8_t>();
            auto flagUb = ub.Get<int64_t>()[8192];  // 64 KB offset

            __gm__ int64_t* my_ep_ptr =
                reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(p) * 16;
            int64_t next_ep = xengine_mix_p2p_load_i64_mte2(
                reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
            int32_t slot = static_cast<int32_t>(next_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_MIX_P2P_FLAG_SLOT_BYTES;

            uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

            AscendC::GlobalTensor<int8_t> inG, dstG, localDataG, outG;
            inG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_pack_gm));
            dstG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                peer_base + data_base + static_cast<int64_t>(rank) * chunk_bytes));
            localDataG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(self_base + data_base));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));

            constexpr int32_t CHUNK = 65536;
            for (int32_t c_off = 0; c_off < chunk_bytes; c_off += CHUNK) {
                int32_t n = chunk_bytes - c_off;
                if (n > CHUNK) n = CHUNK;
                AscendC::DataCopy(buf, inG[c_off], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(dstG[c_off], buf, n);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::GlobalTensor<int64_t> peerFlagG;
            peerFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
                peer_base + flag_base + static_cast<int64_t>(rank) * 128));
            AscendC::DataCopy(peerFlagG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

            // Each core v_id < world_size polls ONLY its own peer flag (16x fewer flag polls!),
            // then SyncAll<true>() makes all 16 peers visible to all 40 AIV cores.
            {
                GM_ADDR fq = reinterpret_cast<GM_ADDR>(
                    self_base + flag_base + static_cast<int64_t>(p) * 128);
                while (true) {
                    int64_t v = xengine_mix_p2p_load_i64_mte2(fq, flagUb);
                    if (v >= next_ep) {
                        break;
                    }
                }
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::GlobalTensor<int64_t> epG;
            epG.SetGlobalBuffer(my_ep_ptr);
            AscendC::DataCopy(epG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        if (v_id < world_size) {
            int32_t p = v_id;
            int32_t chunk_bytes = M * row_stride;
            auto buf = ub.Get<int8_t>();
            auto flagUb = ub.Get<int64_t>()[8192];
            __gm__ int64_t* my_ep_ptr =
                reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(p) * 16;
            int64_t cur_ep = xengine_mix_p2p_load_i64_mte2(
                reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb);
            int32_t slot = static_cast<int32_t>(cur_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];
            AscendC::GlobalTensor<int8_t> localDataG, outG;
            localDataG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(self_base + data_base));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));

            constexpr int32_t CHUNK = 65536;
            for (int32_t c_off = 0; c_off < chunk_bytes; c_off += CHUNK) {
                int32_t n = chunk_bytes - c_off;
                if (n > CHUNK) n = CHUNK;
                AscendC::DataCopy(buf, localDataG[static_cast<int64_t>(p) * chunk_bytes + c_off], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                AscendC::DataCopy(outG[static_cast<int64_t>(p) * chunk_bytes + c_off], buf, n);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1c: route_scan
        // --------------------------------------------------------------------
        {
            constexpr int32_t CHUNK_T = 256;
            constexpr int32_t MAX_PER_EXP = 2048;
            uint32_t off = 0;
            auto metaChunkI8 = MixUbAlloc<int8_t>(ub, CHUNK_T * 64, off);
            auto negRow = MixUbAlloc<int32_t>(ub, 256 * 8, off);
            auto tokOut = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto scOut = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto cntBuf = MixUbAlloc<int32_t>(ub, 8, off);
            auto metaChunk = metaChunkI8.ReinterpretCast<int32_t>();

            AscendC::GlobalTensor<int8_t> xAgG;
            AscendC::GlobalTensor<int32_t> tokMapG, wsG;
            xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));

            AscendC::Duplicate(negRow, static_cast<int32_t>(-1), 256 * 8);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            int32_t t_per = (T_all + v_num - 1) / v_num;
            int32_t tb = v_id * t_per;
            int32_t te = tb + t_per;
            if (te > T_all) te = T_all;
            for (int32_t t0 = tb; t0 < te; t0 += 256) {
                int32_t nt = te - t0;
                if (nt > 256) nt = 256;
                AscendC::DataCopy(tokMapG[static_cast<int64_t>(t0) * 8], negRow, nt * 8);
            }

            if (v_id < E_loc) {
                int32_t target_ge = e_lo + v_id;
                int32_t cnt = 0;
                for (int32_t t0 = 0; t0 < T_all; t0 += CHUNK_T) {
                    int32_t nt = T_all - t0;
                    if (nt > CHUNK_T) nt = CHUNK_T;
                    AscendC::DataCopyParams mp;
                    mp.blockCount = static_cast<uint16_t>(nt);
                    mp.blockLen = 2;
                    mp.srcStride = static_cast<uint16_t>(H / 32);
                    mp.dstStride = 0;
                    AscendC::DataCopy(metaChunkI8, xAgG[static_cast<int64_t>(t0) * row_stride + H], mp);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

                    for (int32_t i = 0; i < nt; ++i) {
                        int32_t m_off = i * 16;
                        for (int32_t k = 0; k < top_k; ++k) {
                            if (metaChunk.GetValue(m_off + 1 + k) == target_ge) {
                                if (cnt < MAX_PER_EXP) {
                                    tokOut.SetValue(cnt, ((t0 + i) << 4) | k);
                                    scOut.SetValue(cnt, metaChunk.GetValue(m_off));
                                    cnt += 1;
                                }
                            }
                        }
                    }
                }
                cntBuf.SetValue(0, cnt);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopyParams cp4;
                cp4.blockCount = 1;
                cp4.blockLen = sizeof(int32_t);
                cp4.srcStride = 0;
                cp4.dstStride = 0;
                AscendC::DataCopyPad(wsG[v_id], cntBuf, cp4);
                if (cnt > 0) {
                    int32_t n_al = (cnt + 7) & ~7;
                    AscendC::DataCopy(wsG[64 + static_cast<int64_t>(v_id) * MAX_PER_EXP], tokOut, n_al);
                    AscendC::DataCopy(wsG[64 + (32 + static_cast<int64_t>(v_id)) * MAX_PER_EXP], scOut, n_al);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1d: route_assign (v_id == 0)
        // --------------------------------------------------------------------
        if (v_id == 0) {
            uint32_t off = 0;
            auto expCntBuf = MixUbAlloc<int32_t>(ub, 32, off);
            auto expBaseBuf = MixUbAlloc<int32_t>(ub, 32, off);
            auto slotEidBuf = MixUbAlloc<int32_t>(ub, 256, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto numActBuf = MixUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotEidG, slotCntG, numActG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));

            AscendC::DataCopy(expCntBuf, wsG[0], 32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t cap_slots = (max_slots < 128) ? max_slots : 128;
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
                while (rem_sl > 0 && num_groups < 128) {
                    int32_t take = (rem_sl > 4) ? 4 : rem_sl;
                    slotEidBuf.SetValue(128 + num_groups, (le << 16) | (sb << 4) | take);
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
            AscendC::DataCopy(wsG[32], expBaseBuf, 32);
            AscendC::DataCopy(numActG, numActBuf, 8);
            if (num_slots > 0) {
                int32_t n_al = (num_slots + 7) & ~7;
                AscendC::DataCopy(slotEidG, slotEidBuf, n_al);
                AscendC::DataCopy(slotEidG[128], slotEidBuf[128], (num_groups + 7) & ~7);
                AscendC::DataCopy(slotCntG, slotCntBuf, n_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1e: route_scatter (v_id < E_loc)
        // --------------------------------------------------------------------
        if (v_id < E_loc) {
            constexpr int32_t MAX_PER_EXP = 2048;
            uint32_t off = 0;
            auto metaBuf = MixUbAlloc<int32_t>(ub, 64, off);
            auto tokKIn = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto scIn = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto tokOut = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto mapOne = MixUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotTokG, slotScG, tokMapG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            slotScG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_xsc_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));

            AscendC::DataCopy(metaBuf, wsG[0], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t cnt = metaBuf.GetValue(v_id);
            int32_t packed_base = metaBuf.GetValue(32 + v_id);
            if (cnt > 0 && packed_base >= 0) {
                int32_t sb = packed_base >> 8;
                int32_t n_sl = packed_base & 0xFF;
                int32_t cap = n_sl * 16;
                if (cnt > cap) cnt = cap;

                int32_t n_al = (cnt + 7) & ~7;
                AscendC::DataCopy(tokKIn, wsG[64 + static_cast<int64_t>(v_id) * MAX_PER_EXP], n_al);
                AscendC::DataCopy(scIn, wsG[64 + (32 + static_cast<int64_t>(v_id)) * MAX_PER_EXP], n_al);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                AscendC::DataCopyParams cp4;
                cp4.blockCount = 1;
                cp4.blockLen = sizeof(int32_t);
                cp4.srcStride = 0;
                cp4.dstStride = 0;

                for (int32_t i = 0; i < cnt; ++i) {
                    int32_t tk = tokKIn.GetValue(i);
                    int32_t t = tk >> 4;
                    int32_t k = tk & 15;
                    int32_t sl = sb + (i >> 4);
                    int32_t m = i & 15;
                    tokOut.SetValue(i, t);
                    mapOne.SetValue(0, (sl << 4) | m);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::DataCopyPad(tokMapG[static_cast<int64_t>(t) * 8 + k], mapOne, cp4);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                }

                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopy(slotTokG[static_cast<int64_t>(sb) * 16], tokOut, n_sl * 16);
                AscendC::DataCopy(slotScG[static_cast<int64_t>(sb) * 16], scIn, n_sl * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1f: gather_a_zz (x_ag -> a13_zz)
        // --------------------------------------------------------------------
        int32_t num_active = 0;
        int32_t num_groups_v = 0;
        int32_t s_mid = 0;
        {
            uint32_t off = 0;
            auto numActBuf = MixUbAlloc<int32_t>(ub, 8, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto slotEidAll = MixUbAlloc<int32_t>(ub, 256, off);
            auto tokIdxBuf = MixUbAlloc<int32_t>(ub, 16, off);
            auto rowBuf = MixUbAlloc<int8_t>(ub, H, off);

            AscendC::GlobalTensor<int8_t> xAgG, aZzG;
            AscendC::GlobalTensor<int32_t> cntG, tokG, numActG, eidG;
            xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a13_zz_gm));

            AscendC::DataCopy(numActBuf, numActG, 8);
            AscendC::DataCopy(slotCntBuf, cntG, 128);
            AscendC::DataCopy(slotEidAll, eidG, 256);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            num_active = numActBuf.GetValue(0);
            num_groups_v = numActBuf.GetValue(1);
            if (num_groups_v > 128) num_groups_v = 128;
            int32_t g_mid_v = num_groups_v / 2;
            if (g_mid_v > 0) {
                s_mid = (slotEidAll.GetValue(128 + g_mid_v) >> 4) & 0xFFF;
            }

            int32_t k_blocks = H / 32;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            for (int32_t slot = v_id; slot < num_active; slot += v_num) {
                int32_t cnt = slotCntBuf.GetValue(slot);
                AscendC::DataCopy(tokIdxBuf, tokG[static_cast<int64_t>(slot) * 16], 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;
                for (int32_t m = 0; m < cnt; ++m) {
                    int32_t t = tokIdxBuf.GetValue(m);
                    AscendC::DataCopy(rowBuf, xAgG[static_cast<int64_t>(t) * row_stride], H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::DataCopy(aZzG[dst_slot_base + static_cast<int64_t>(m) * 32], rowBuf, sc_p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                }
            }
        }
        // Signal AIC Stage 2 (GMM13) and wait for AIC Stage 2 completion
        AscendC::SyncAll<false>();
        AscendC::SyncAll<false>();

        // --------------------------------------------------------------------
        // Stage 3: swiglu_quant_a2_zz (fast path extended to cnt <= 4!)
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_N = 256;
            uint32_t off = 0;
            auto slotEidBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto xScBuf = MixUbAlloc<float>(ub, 16, off);
            auto gatherOff = MixUbAlloc<uint32_t>(ub, TILE_N, off);
            auto cTileG = MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto cTileU = MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto gColI32 = MixUbAlloc<int32_t>(ub, TILE_N, off);
            auto uColI32 = MixUbAlloc<int32_t>(ub, TILE_N, off);
            auto w13Sc = MixUbAlloc<float>(ub, 2 * I, off);
            auto gateF = MixUbAlloc<float>(ub, TILE_N, off);
            auto upF = MixUbAlloc<float>(ub, TILE_N, off);
            auto tmpF = MixUbAlloc<float>(ub, TILE_N, off);
            auto actHalf = MixUbAlloc<half>(ub, 16 * I, off);      // 72 KB (8 full int32[I]!)
            auto rowF = MixUbAlloc<float>(ub, I, off);             // 9 KB
            auto qHalf = MixUbAlloc<half>(ub, I, off);             // 4.5 KB
            auto qI8 = MixUbAlloc<int8_t>(ub, I, off);             // 2.25 KB
            auto maxBuf = MixUbAlloc<float>(ub, 8, off);
            auto scOutBuf = MixUbAlloc<float>(ub, 16, off);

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

            AscendC::DataCopy(slotEidBuf, eidG, 128);
            AscendC::DataCopy(slotCntBuf, cntG, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t k_blocks = I / 32;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            for (int32_t half = 0; half < 2; ++half) {
                int32_t s_beg = (half == 0) ? 0 : s_mid;
                int32_t s_end = (half == 0) ? s_mid : num_active;
                for (int32_t slot = s_beg + v_id; slot < s_end; slot += v_num) {
                int32_t eid = slotEidBuf.GetValue(slot);
                int32_t cnt = slotCntBuf.GetValue(slot);
                AscendC::DataCopy(xScBuf, xScG[static_cast<int64_t>(slot) * 16], 16);
                AscendC::DataCopy(w13Sc, w13ScG[static_cast<int64_t>(eid) * 2 * I], 2 * I);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                int64_t c_slot_base = static_cast<int64_t>(slot) * (2 * I) * 16;
                int64_t a2_slot_base = static_cast<int64_t>(slot) * 16 * I;

                // Batched full-width (I=2304) SwiGLU + dynamic INT8 quant for ALL cnt=1..16
                // (4 tokens per batch fits in 72 KB actHalf -> 18x fewer PIPE_V barriers vs TILE_N=256!)
                auto gF = cTileG.ReinterpretCast<float>();
                auto uF = cTileU.ReinterpretCast<float>();
                auto tF = rowF;
                for (int32_t m0 = 0; m0 < cnt; m0 += 4) {
                    int32_t mb = cnt - m0;
                    if (mb > 4) mb = 4;
                    for (int32_t i0 = 0; i0 < I; i0 += TILE_N) {
                        AscendC::DataCopy(cTileG, c13G[c_slot_base + static_cast<int64_t>(i0) * 16], TILE_N * 16);
                        AscendC::DataCopy(cTileU, c13G[c_slot_base + static_cast<int64_t>(I + i0) * 16], TILE_N * 16);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        for (int32_t dm = 0; dm < mb; ++dm) {
                            int32_t m = m0 + dm;
                            auto gRow = actHalf[(2 * dm) * 2 * I].ReinterpretCast<int32_t>();
                            auto uRow = actHalf[(2 * dm + 1) * 2 * I].ReinterpretCast<int32_t>();
                            AscendC::Gather(gRow[i0], cTileG, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                            AscendC::Gather(uRow[i0], cTileU, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    for (int32_t dm = 0; dm < mb; ++dm) {
                        int32_t m = m0 + dm;
                        float x_sc = xScBuf.GetValue(m);
                        auto gRow = actHalf[(2 * dm) * 2 * I].ReinterpretCast<int32_t>();
                        auto uRow = actHalf[(2 * dm + 1) * 2 * I].ReinterpretCast<int32_t>();
                        AscendC::Cast(gF, gRow, AscendC::RoundMode::CAST_NONE, I);
                        AscendC::Cast(uF, uRow, AscendC::RoundMode::CAST_NONE, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(gF, gF, w13Sc[0], I);
                        AscendC::Mul(uF, uF, w13Sc[I], I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(gF, gF, x_sc, I);
                        AscendC::Muls(uF, uF, x_sc, I);
                        AscendC::PipeBarrier<PIPE_V>();

                        AscendC::Mins(gF, gF, swiglu_limit, I);
                        AscendC::Mins(uF, uF, swiglu_limit, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Maxs(uF, uF, -swiglu_limit, I);
                        AscendC::Muls(tF, gF, -1.0f, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mins(tF, tF, 80.0f, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Exp(tF, tF, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(tF, tF, 1.0f, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Reciprocal(tF, tF, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(gF, gF, tF, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(gF, gF, uF, I);
                        AscendC::PipeBarrier<PIPE_V>();

                        AscendC::Abs(tF, gF, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::ReduceMax<float>(maxBuf, tF, uF, I, false);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                        float amax = maxBuf.GetValue(0);
                        if (amax < 1.0e-8f) amax = 1.0e-8f;
                        float sc = amax / 127.0f;
                        float inv_sc = 127.0f / amax;
                        scOutBuf.SetValue(m, sc);

                        AscendC::Muls(gF, gF, inv_sc, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mins(gF, gF, 127.0f, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Maxs(gF, gF, -127.0f, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(qHalf, gF, AscendC::RoundMode::CAST_RINT, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, I);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::DataCopy(a2ZzG[a2_slot_base + static_cast<int64_t>(m) * 32], qI8, sc_p);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopy(a2ScG[static_cast<int64_t>(slot) * 16], scOutBuf, 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                // Barrier 3 (after half==0, overlaps AIC GMM13_hi) / Barrier 4 (after half==1, overlaps AIC GMM2_lo)
                AscendC::SyncAll<false>();
            }
        } else {
            AscendC::SyncAll<false>();
            AscendC::SyncAll<false>();
        }

        // --------------------------------------------------------------------
        // Stage 5a-1: Slot-parallel dequant c2_i32[slot, H, 16] -> c13_i32_gm
        //             as contiguous BF16 [slot, 16, H] (reads each 262 KB c2 slot ONCE!)
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_H = 512;
            uint32_t off = 0;
            auto slotEidBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto a2ScBuf = MixUbAlloc<float>(ub, 16, off);
            auto gatherOff = MixUbAlloc<uint32_t>(ub, TILE_H, off);
            auto c2Tile0 = MixUbAlloc<int32_t>(ub, TILE_H * 16, off);  // 32 KB
            auto c2Tile1 = MixUbAlloc<int32_t>(ub, TILE_H * 16, off);  // 32 KB
            auto w2ScFp32 = MixUbAlloc<float>(ub, H, off);             // 16 KB
            auto rowI32 = MixUbAlloc<int32_t>(ub, TILE_H, off);        // 2 KB
            auto rowFp32 = MixUbAlloc<float>(ub, TILE_H, off);         // 2 KB
            auto slotOutBf16 = MixUbAlloc<bfloat16_t>(ub, 16 * TILE_H, off); // 16 KB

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
            // Reuse c13_i32_gm (free after Stage 3, 288 KB/slot >= 128 KB/slot!)
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));

            AscendC::DataCopy(slotEidBuf, eidG, 128);
            AscendC::DataCopy(slotCntBuf, cntG, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

            int32_t n_tiles = H / TILE_H;
            for (int32_t half = 0; half < 2; ++half) {
                int32_t s_beg = (half == 0) ? 0 : s_mid;
                int32_t s_end = (half == 0) ? s_mid : num_active;
                for (int32_t slot = s_beg + v_id; slot < s_end; slot += v_num) {
                int32_t eid = slotEidBuf.GetValue(slot);
                int32_t cnt = slotCntBuf.GetValue(slot);
                AscendC::DataCopy(a2ScBuf, a2ScG[static_cast<int64_t>(slot) * 16], 16);
                AscendC::DataCopy(w2ScFp32, w2ScG[static_cast<int64_t>(eid) * H], H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                int64_t c2_slot_base = static_cast<int64_t>(slot) * H * 16;
                int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::DataCopy(c2Tile0, c2G[c2_slot_base], TILE_H * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                for (int32_t ti = 0; ti < n_tiles; ++ti) {
                    int32_t h0 = ti * TILE_H;
                    if (ti + 1 < n_tiles) {
                        int32_t h1 = (ti + 1) * TILE_H;
                        if ((ti & 1) == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                            AscendC::DataCopy(c2Tile1, c2G[c2_slot_base + static_cast<int64_t>(h1) * 16], TILE_H * 16);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                        } else {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                            AscendC::DataCopy(c2Tile0, c2G[c2_slot_base + static_cast<int64_t>(h1) * 16], TILE_H * 16);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        }
                    }
                    auto curTile = ((ti & 1) == 0) ? c2Tile0 : c2Tile1;
                    if ((ti & 1) == 0) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                    }
                    for (int32_t m = 0; m < cnt; ++m) {
                        float a2sc = a2ScBuf.GetValue(m);
                        AscendC::Gather(rowI32, curTile, gatherOff, static_cast<uint32_t>(m * 4), TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(rowFp32, rowI32, AscendC::RoundMode::CAST_NONE, TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(rowFp32, rowFp32, w2ScFp32[h0], TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(rowFp32, rowFp32, a2sc, TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(slotOutBf16[m * TILE_H], rowFp32, AscendC::RoundMode::CAST_RINT, TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if ((ti & 1) == 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    } else {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    for (int32_t m = 0; m < cnt; ++m) {
                        AscendC::DataCopy(
                            c2Bf16G[dst_slot_base + static_cast<int64_t>(m) * H + h0],
                            slotOutBf16[m * TILE_H],
                            TILE_H);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                if (half == 0) {
                    // Barrier 5: overlaps AIV Dequant5a1[0..s_mid) with AIC GMM2[g_mid..num_groups)!
                    AscendC::SyncAll<false>();
                }
            }
        } else {
            AscendC::SyncAll<false>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 5a-2: Token-parallel weighted sum from compact 8 KB BF16 rows!
        // --------------------------------------------------------------------
        {
            uint32_t off = 0;
            auto tokMapBuf = MixUbAlloc<int32_t>(ub, 8, off);
            auto metaBuf = MixUbAlloc<int32_t>(ub, 16, off);
            auto inBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);
            auto inFp32 = MixUbAlloc<float>(ub, H, off);
            auto accFp32 = MixUbAlloc<float>(ub, H, off);
            auto outBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);
            auto zeroBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);

            AscendC::Duplicate(accFp32, 0.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(zeroBf16, accFp32, AscendC::RoundMode::CAST_RINT, H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);

            AscendC::GlobalTensor<int32_t> tokMapG;
            AscendC::GlobalTensor<int8_t> xAgG;
            AscendC::GlobalTensor<bfloat16_t> c2Bf16G, yAllG;
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));
            yAllG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_all_gm));
            auto metaI8 = metaBuf.ReinterpretCast<int8_t>();

            for (int32_t t = v_id; t < T_all; t += v_num) {
                AscendC::DataCopy(tokMapBuf, tokMapG[static_cast<int64_t>(t) * 8], 8);
                AscendC::DataCopy(metaI8, xAgG[static_cast<int64_t>(t) * row_stride + H], 64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

                int32_t hits = 0;
                for (int32_t k = 0; k < top_k; ++k) {
                    if (tokMapBuf.GetValue(k) >= 0) {
                        hits += 1;
                    }
                }
                if (hits == 0) {
                    AscendC::DataCopy(yAllG[static_cast<int64_t>(t) * H], zeroBf16, H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    continue;
                }

                AscendC::Duplicate(accFp32, 0.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < top_k; ++k) {
                    int32_t packed = tokMapBuf.GetValue(k);
                    if (packed < 0) {
                        continue;
                    }
                    int32_t slot = packed >> 4;
                    int32_t m = packed & 15;
                    int32_t w_bits = metaBuf.GetValue(1 + top_k + k);
                    float tok_w = *reinterpret_cast<float*>(&w_bits);
                    AscendC::DataCopy(
                        inBf16,
                        c2Bf16G[(static_cast<int64_t>(slot) * 16 + m) * H],
                        H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Cast(inFp32, inBf16, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Axpy(accFp32, inFp32, tok_w, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(yAllG[static_cast<int64_t>(t) * H], outBf16, H);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 5b: HCCS P2P ReduceScatter BF16 (y_all -> moe_out) on v_id < world_size
        // --------------------------------------------------------------------
        if (v_id < world_size) {
            int32_t bid = v_id;
            int32_t slice_elems = M * H;
            int64_t slice_bytes = static_cast<int64_t>(slice_elems) * 2;
            auto flagUb = ub.Get<int64_t>()[12288];  // 96 KB offset

            __gm__ int64_t* my_ep_ptr =
                reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
            int64_t next_ep = xengine_mix_p2p_load_i64_mte2(
                reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
            int32_t slot = static_cast<int32_t>(next_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_MIX_P2P_FLAG_SLOT_BYTES;

            uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[bid];
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

            {
                auto copyBuf = ub.Get<bfloat16_t>();
                AscendC::GlobalTensor<bfloat16_t> inG, dstG;
                inG.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(y_all_gm)
                    + static_cast<int64_t>(bid) * slice_elems);
                dstG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                    peer_base + data_base + static_cast<int64_t>(rank) * slice_bytes));

                constexpr int32_t ELEM_CHUNK = 32768;
                for (int32_t e_off = 0; e_off < slice_elems; e_off += ELEM_CHUNK) {
                    int32_t n = slice_elems - e_off;
                    if (n > ELEM_CHUNK) n = ELEM_CHUNK;
                    AscendC::DataCopy(copyBuf, inG[e_off], n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(dstG[e_off], copyBuf, n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::GlobalTensor<int64_t> peerFlagG;
            peerFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
                peer_base + flag_base + static_cast<int64_t>(rank) * 128));
            AscendC::DataCopy(peerFlagG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

            // Each core v_id < world_size polls ONLY its own peer flag, then SyncAll<true>()
            // unlocks ALL 40 AIV cores for the 16-way BF16->FP32->BF16 reduction!
            {
                GM_ADDR fq = reinterpret_cast<GM_ADDR>(
                    self_base + flag_base + static_cast<int64_t>(bid) * 128);
                while (true) {
                    int64_t v = xengine_mix_p2p_load_i64_mte2(fq, flagUb);
                    if (v >= next_ep) {
                        break;
                    }
                }
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::GlobalTensor<int64_t> epG;
            epG.SetGlobalBuffer(my_ep_ptr);
            AscendC::DataCopy(epG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        {
            int32_t slice_elems = M * H;
            auto flagUb = ub.Get<int64_t>()[12288];
            int64_t cur_ep = xengine_mix_p2p_load_i64_mte2(epoch_gm, flagUb);
            int32_t slot = static_cast<int32_t>(cur_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

            int32_t total_blks = slice_elems / 64;
            int32_t blks_per = (total_blks + v_num - 1) / v_num;
            int32_t e_beg = v_id * blks_per * 64;
            int32_t e_end = e_beg + blks_per * 64;
            if (e_end > slice_elems) e_end = slice_elems;

            if (e_beg < e_end) {
                constexpr int32_t TILE = 4096;
                auto inBf16 = ub.Get<bfloat16_t>()[0];
                auto tmpF = ub.Get<float>()[TILE];
                auto accF = ub.Get<float>()[2 * TILE];
                auto outBf16 = ub.Get<bfloat16_t>()[6 * TILE];

                AscendC::GlobalTensor<bfloat16_t> selfDataG, outG;
                selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
                outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(moe_out_gm));

                for (int32_t e_off = e_beg; e_off < e_end; e_off += TILE) {
                    int32_t n = e_end - e_off;
                    if (n > TILE) n = TILE;

                    AscendC::DataCopy(inBf16, selfDataG[e_off], n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::Cast(accF, inBf16, AscendC::RoundMode::CAST_NONE, n);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

                    for (int32_t q = 1; q < world_size; ++q) {
                        AscendC::DataCopy(
                            inBf16, selfDataG[static_cast<int64_t>(q) * slice_elems + e_off], n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::Cast(tmpF, inBf16, AscendC::RoundMode::CAST_NONE, n);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(accF, accF, tmpF, n);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outBf16, accF, AscendC::RoundMode::CAST_RINT, n);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    AscendC::DataCopy(outG[e_off], outBf16, n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                }
            }
        }
    }
}

extern "C" __global__ __aicore__ void dsv41_mix_w4a8_moe(
    GM_ADDR x_slice_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR w13_nz_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR w2_nz_gm,
    GM_ADDR w2_sc_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR x_pack_gm,
    GM_ADDR x_ag_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_tok_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR tok_map_gm,
    GM_ADDR num_act_gm,
    GM_ADDR route_ws_gm,
    GM_ADDR a13_zz_gm,
    GM_ADDR c13_i32_gm,
    GM_ADDR a2_zz_gm,
    GM_ADDR a2_sc_gm,
    GM_ADDR c2_i32_gm,
    GM_ADDR y_all_gm,
    GM_ADDR moe_out_gm,
    int32_t M,
    int32_t H,
    int32_t I,
    int32_t rank,
    int32_t world_size,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t scale_planes,
    float swiglu_limit)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)
    // ========================================================================
    // AIC PATH (20 Cube Cores): Native 4-bit mad_s4 W4A8 GMM13 + GMM2
    //   Exact signed 4-bit activation bit-split: x - shift = 16 * x_hi + x_lo
    //   Cols 0..7 = x_hi, Cols 8..15 = x_lo inside the same MT=16 Cube tile!
    // ========================================================================
    if ASCEND_IS_AIC {
        int32_t bid = AscendC::GetBlockIdx();
        int32_t nblocks = AscendC::GetBlockNum();

        constexpr int32_t NT = 256;
        constexpr int32_t MT = 16;
        constexpr int32_t KT = 256;
        constexpr int32_t MAX_SUB = 4;
        constexpr int32_t K_PER_L1 = 5;
        constexpr int32_t W_TILE_BYTES = (NT * KT) / 2;
        constexpr int32_t W_L1_BYTES = K_PER_L1 * W_TILE_BYTES;
        constexpr int32_t X_TILE_BYTES = (KT * MT) / 2;
        constexpr int32_t C_TILE = NT * MT;

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
        AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
        AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
        AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
        AscendC::TQue<AscendC::QuePosition::CO1, 1> outQCO1;

        pipe.InitBuffer(inQA1, 2, W_L1_BYTES);                  // 320 KB L1
        pipe.InitBuffer(inQB1, 1, MAX_SUB * (MT * 5120) / 2);   // 160 KB L1 (total 480 KB <= 512 KB)
        pipe.InitBuffer(inQA2, 2, W_TILE_BYTES);                // 64 KB L0A
        pipe.InitBuffer(inQB2, 2, MAX_SUB * X_TILE_BYTES);      // 16 KB L0B
        pipe.InitBuffer(outQCO1, 1, MAX_SUB * C_TILE * sizeof(int32_t)); // 64 KB L0C

        // Wait for AIV Stage 1
        AscendC::SyncAll<false>();

        AscendC::GlobalTensor<int32_t> numActG, eidG;
        numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
        eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
        AscendC::DataCacheCleanAndInvalid<
            int32_t,
            AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_OUT>(numActG);
        int32_t num_groups = numActG.GetValue(1);
        int32_t grp_desc[128];
        if (num_groups > 128) num_groups = 128;
        for (int32_t g = 0; g < num_groups; g += 16) {
            AscendC::DataCacheCleanAndInvalid<
                int32_t,
                AscendC::CacheLine::SINGLE_CACHE_LINE,
                AscendC::DcciDst::CACHELINE_OUT>(eidG[128 + g]);
        }
        for (int32_t g = 0; g < num_groups; ++g) {
            grp_desc[g] = eidG.GetValue(128 + g);
        }

        int32_t g_mid = num_groups / 2;

        // Step A: AIC GMM13[0..g_mid)
        xengine_mix_cube_w4a8_gmm_pass(
            bid, nblocks, 0, g_mid, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQA1, inQB1, inQA2, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Step B: AIC GMM13[g_mid..num_groups) || AIV SwiGLU[0..s_mid)
        xengine_mix_cube_w4a8_gmm_pass(
            bid, nblocks, g_mid, num_groups, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQA1, inQB1, inQA2, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Step C: AIC GMM2[0..g_mid) || AIV SwiGLU[s_mid..num_active)
        xengine_mix_cube_w4a8_gmm_pass(
            bid, nblocks, 0, g_mid, grp_desc,
            a2_zz_gm, w2_nz_gm, c2_i32_gm,
            H, I,
            inQA1, inQB1, inQA2, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Step D: AIC GMM2[g_mid..num_groups) || AIV Dequant5a1[0..s_mid)
        xengine_mix_cube_w4a8_gmm_pass(
            bid, nblocks, g_mid, num_groups, grp_desc,
            a2_zz_gm, w2_nz_gm, c2_i32_gm,
            H, I,
            inQA1, inQB1, inQA2, inQB2, outQCO1);
        AscendC::SyncAll<false>();
        return;
    }

    // ========================================================================
    // ModelSlim stores per-channel scale and 8 * scale * sum(weight).
    // Split q-8 into signed nibbles to cover the full [-127,127] range.
    const float qmax = scale_planes == 2 ? 127.0f : 119.0f;
    const float shift = scale_planes == 2 ? 8.0f : 0.0f;
    // AIV PATH (40 Vector Cores): Stages 1 -> 3 -> 5 (W4A8 bit-split)
    // ========================================================================
    if ASCEND_IS_AIV {
        int32_t v_id = AscendC::GetBlockIdx();
        int32_t v_num = AscendC::GetBlockNum() * AscendC::GetTaskRatio();
        int32_t T_all = M * world_size;
        int32_t row_stride = H + 64;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 176 * 1024);

        // --------------------------------------------------------------------
        // Stage 1a: quant_pack_meta (x_slice BF16 -> x_pack [hi_s4(H/2), lo_s4(H/2), 64B meta])
        // --------------------------------------------------------------------
        {
            uint32_t off = 0;
            auto xBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);
            auto xFp32 = MixUbAlloc<float>(ub, H, off);
            auto absFp32 = MixUbAlloc<float>(ub, H, off);
            auto workFp32 = MixUbAlloc<float>(ub, H, off);
            auto hiI32 = MixUbAlloc<int32_t>(ub, H, off);
            auto qHalf = MixUbAlloc<half>(ub, H, off);
            auto loHalf = MixUbAlloc<half>(ub, H, off);
            auto qI8 = MixUbAlloc<int8_t>(ub, H + 64, off);
            auto maxBuf = MixUbAlloc<float>(ub, 8, off);
            auto idsBuf = MixUbAlloc<int32_t>(ub, 16, off);
            auto wBuf = MixUbAlloc<float>(ub, 16, off);
            auto hiS4 = qI8[0].ReinterpretCast<AscendC::int4b_t>();
            auto loS4 = qI8[H / 2].ReinterpretCast<AscendC::int4b_t>();
            auto metaI32 = qI8[H].ReinterpretCast<int32_t>();
            auto metaF32 = qI8[H].ReinterpretCast<float>();

            AscendC::GlobalTensor<bfloat16_t> xG;
            AscendC::GlobalTensor<int32_t> idsG;
            AscendC::GlobalTensor<float> wG;
            AscendC::GlobalTensor<int8_t> outG;
            xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_slice_gm));
            idsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
            wG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_pack_gm));

            AscendC::DataCopyPadExtParams<int32_t> i32_pad{false, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> f32_pad{false, 0, 0, 0};
            AscendC::DataCopyExtParams tk_params{
                1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};

            for (int32_t m = v_id; m < M; m += v_num) {
                AscendC::DataCopy(xBf16, xG[static_cast<int64_t>(m) * H], H);
                AscendC::DataCopyPad(idsBuf, idsG[static_cast<int64_t>(m) * top_k], tk_params, i32_pad);
                AscendC::DataCopyPad(wBuf, wG[static_cast<int64_t>(m) * top_k], tk_params, f32_pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(absFp32, xFp32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, H, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float amax = maxBuf.GetValue(0);
                if (amax < 1.0e-8f) amax = 1.0e-8f;
                float sc = amax / qmax;
                float inv_sc = qmax / amax;

                // Quantize to integer in [-qmax, qmax] and pre-split x - shift = 16 * x_hi + x_lo ONCE per local token
                AscendC::Muls(xFp32, xFp32, inv_sc, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(xFp32, xFp32, qmax, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(xFp32, xFp32, -qmax, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(hiI32, xFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xFp32, hiI32, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(xFp32, xFp32, -shift, H);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Adds(absFp32, xFp32, 8.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(absFp32, absFp32, 0.0625f, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(hiI32, absFp32, AscendC::RoundMode::CAST_FLOOR, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(workFp32, hiI32, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalf, workFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::Muls(absFp32, workFp32, -16.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(absFp32, xFp32, absFp32, H);
                AscendC::Cast(hiS4, qHalf, AscendC::RoundMode::CAST_RINT, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(loHalf, absFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(loS4, loHalf, AscendC::RoundMode::CAST_RINT, H);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                metaF32.SetValue(0, sc);
                for (int32_t k = 0; k < top_k; ++k) {
                    metaI32.SetValue(1 + k, idsBuf.GetValue(k));
                    metaF32.SetValue(1 + top_k + k, wBuf.GetValue(k));
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

                AscendC::DataCopy(outG[static_cast<int64_t>(m) * row_stride], qI8, row_stride);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1b: HCCS P2P AllGather (x_pack -> x_ag) on v_id < world_size
        // --------------------------------------------------------------------
        if (v_id < world_size) {
            int32_t p = v_id;
            int32_t chunk_bytes = M * row_stride;
            auto buf = ub.Get<int8_t>();
            auto flagUb = ub.Get<int64_t>()[8192];  // 64 KB offset

            __gm__ int64_t* my_ep_ptr =
                reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(p) * 16;
            int64_t next_ep = xengine_mix_p2p_load_i64_mte2(
                reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
            int32_t slot = static_cast<int32_t>(next_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_MIX_P2P_FLAG_SLOT_BYTES;

            uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

            AscendC::GlobalTensor<int8_t> inG, dstG, localDataG, outG;
            inG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_pack_gm));
            dstG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                peer_base + data_base + static_cast<int64_t>(rank) * chunk_bytes));
            localDataG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(self_base + data_base));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));

            constexpr int32_t CHUNK = 65536;
            for (int32_t c_off = 0; c_off < chunk_bytes; c_off += CHUNK) {
                int32_t n = chunk_bytes - c_off;
                if (n > CHUNK) n = CHUNK;
                AscendC::DataCopy(buf, inG[c_off], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(dstG[c_off], buf, n);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::GlobalTensor<int64_t> peerFlagG;
            peerFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
                peer_base + flag_base + static_cast<int64_t>(rank) * 128));
            AscendC::DataCopy(peerFlagG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

            // Each core v_id < world_size polls ONLY its own peer flag (16x fewer flag polls!),
            // then SyncAll<true>() makes all 16 peers visible to all 40 AIV cores.
            {
                GM_ADDR fq = reinterpret_cast<GM_ADDR>(
                    self_base + flag_base + static_cast<int64_t>(p) * 128);
                while (true) {
                    int64_t v = xengine_mix_p2p_load_i64_mte2(fq, flagUb);
                    if (v >= next_ep) {
                        break;
                    }
                }
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::GlobalTensor<int64_t> epG;
            epG.SetGlobalBuffer(my_ep_ptr);
            AscendC::DataCopy(epG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        if (v_id < world_size) {
            int32_t p = v_id;
            int32_t chunk_bytes = M * row_stride;
            auto buf = ub.Get<int8_t>();
            auto flagUb = ub.Get<int64_t>()[8192];
            __gm__ int64_t* my_ep_ptr =
                reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(p) * 16;
            int64_t cur_ep = xengine_mix_p2p_load_i64_mte2(
                reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb);
            int32_t slot = static_cast<int32_t>(cur_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];
            AscendC::GlobalTensor<int8_t> localDataG, outG;
            localDataG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(self_base + data_base));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));

            constexpr int32_t CHUNK = 65536;
            for (int32_t c_off = 0; c_off < chunk_bytes; c_off += CHUNK) {
                int32_t n = chunk_bytes - c_off;
                if (n > CHUNK) n = CHUNK;
                AscendC::DataCopy(buf, localDataG[static_cast<int64_t>(p) * chunk_bytes + c_off], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                AscendC::DataCopy(outG[static_cast<int64_t>(p) * chunk_bytes + c_off], buf, n);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1c: route_scan (supports E_loc <= 64 via strided v_id loop)
        // --------------------------------------------------------------------
        constexpr int32_t MAX_E_LOC = 64;
        {
            constexpr int32_t CHUNK_T = 256;
            constexpr int32_t MAX_PER_EXP = 2048;
            uint32_t off = 0;
            auto metaChunkI8 = MixUbAlloc<int8_t>(ub, CHUNK_T * 64, off);
            auto negRow = MixUbAlloc<int32_t>(ub, 256 * 8, off);
            auto tokOut = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto scOut = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto cntBuf = MixUbAlloc<int32_t>(ub, 8, off);
            auto metaChunk = metaChunkI8.ReinterpretCast<int32_t>();

            AscendC::GlobalTensor<int8_t> xAgG;
            AscendC::GlobalTensor<int32_t> tokMapG, wsG;
            xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));

            AscendC::Duplicate(negRow, static_cast<int32_t>(-1), 256 * 8);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            int32_t t_per = (T_all + v_num - 1) / v_num;
            int32_t tb = v_id * t_per;
            int32_t te = tb + t_per;
            if (te > T_all) te = T_all;
            for (int32_t t0 = tb; t0 < te; t0 += 256) {
                int32_t nt = te - t0;
                if (nt > 256) nt = 256;
                AscendC::DataCopy(tokMapG[static_cast<int64_t>(t0) * 8], negRow, nt * 8);
            }

            for (int32_t le = v_id; le < E_loc; le += v_num) {
                int32_t target_ge = e_lo + le;
                int32_t cnt = 0;
                for (int32_t t0 = 0; t0 < T_all; t0 += CHUNK_T) {
                    int32_t nt = T_all - t0;
                    if (nt > CHUNK_T) nt = CHUNK_T;
                    AscendC::DataCopyParams mp;
                    mp.blockCount = static_cast<uint16_t>(nt);
                    mp.blockLen = 2;
                    mp.srcStride = static_cast<uint16_t>(H / 32);
                    mp.dstStride = 0;
                    AscendC::DataCopy(metaChunkI8, xAgG[static_cast<int64_t>(t0) * row_stride + H], mp);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

                    for (int32_t i = 0; i < nt; ++i) {
                        int32_t m_off = i * 16;
                        for (int32_t k = 0; k < top_k; ++k) {
                            if (metaChunk.GetValue(m_off + 1 + k) == target_ge) {
                                if (cnt < MAX_PER_EXP) {
                                    tokOut.SetValue(cnt, ((t0 + i) << 4) | k);
                                    scOut.SetValue(cnt, metaChunk.GetValue(m_off));
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                }
                cntBuf.SetValue(0, cnt);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopyParams cp4;
                cp4.blockCount = 1;
                cp4.blockLen = sizeof(int32_t);
                cp4.srcStride = 0;
                cp4.dstStride = 0;
                AscendC::DataCopyPad(wsG[le], cntBuf, cp4);
                if (cnt > 0) {
                    int32_t n_al = (cnt + 7) & ~7;
                    AscendC::DataCopy(
                        wsG[2 * MAX_E_LOC + static_cast<int64_t>(le) * MAX_PER_EXP], tokOut, n_al);
                    AscendC::DataCopy(
                        wsG[2 * MAX_E_LOC + (MAX_E_LOC + static_cast<int64_t>(le)) * MAX_PER_EXP],
                        scOut,
                        n_al);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1d: route_assign (v_id == 0, 8 tokens per W4A8 slot!)
        // --------------------------------------------------------------------
        if (v_id == 0) {
            uint32_t off = 0;
            auto expCntBuf = MixUbAlloc<int32_t>(ub, MAX_E_LOC, off);
            auto expBaseBuf = MixUbAlloc<int32_t>(ub, MAX_E_LOC, off);
            auto slotEidBuf = MixUbAlloc<int32_t>(ub, 256, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto numActBuf = MixUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotEidG, slotCntG, numActG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));

            AscendC::DataCopy(expCntBuf, wsG[0], MAX_E_LOC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t cap_slots = (max_slots < 128) ? max_slots : 128;
            int32_t num_slots = 0;
            int32_t num_groups = 0;

            for (int32_t le = 0; le < E_loc; ++le) {
                int32_t cnt = expCntBuf.GetValue(le);
                if (cnt <= 0) {
                    expBaseBuf.SetValue(le, -1);
                    continue;
                }
                int32_t n_sl = (cnt + 7) >> 3;
                if (num_slots + n_sl > cap_slots) {
                    n_sl = cap_slots - num_slots;
                }
                if (n_sl <= 0) {
                    expBaseBuf.SetValue(le, -1);
                    continue;
                }
                expBaseBuf.SetValue(le, (num_slots << 8) | n_sl);
                for (int32_t s = 0; s < n_sl; ++s) {
                    int32_t rem_tok = cnt - s * 8;
                    if (rem_tok > 8) rem_tok = 8;
                    slotEidBuf.SetValue(num_slots + s, le);
                    slotCntBuf.SetValue(num_slots + s, rem_tok);
                }
                int32_t rem_sl = n_sl;
                int32_t sb = num_slots;
                while (rem_sl > 0 && num_groups < 128) {
                    int32_t take = (rem_sl > 4) ? 4 : rem_sl;
                    slotEidBuf.SetValue(128 + num_groups, (le << 16) | (sb << 4) | take);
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
            AscendC::DataCopy(wsG[MAX_E_LOC], expBaseBuf, MAX_E_LOC);
            AscendC::DataCopy(numActG, numActBuf, 8);
            if (num_slots > 0) {
                int32_t n_al = (num_slots + 7) & ~7;
                AscendC::DataCopy(slotEidG, slotEidBuf, n_al);
                AscendC::DataCopy(slotEidG[128], slotEidBuf[128], (num_groups + 7) & ~7);
                AscendC::DataCopy(slotCntG, slotCntBuf, n_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1e: route_scatter (strided over E_loc <= 64, stride=8 tokens/slot)
        // --------------------------------------------------------------------
        if (v_id < E_loc) {
            constexpr int32_t MAX_PER_EXP = 2048;
            uint32_t off = 0;
            auto metaBuf = MixUbAlloc<int32_t>(ub, 2 * MAX_E_LOC, off);
            auto tokKIn = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto scIn = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto tokOut = MixUbAlloc<int32_t>(ub, MAX_PER_EXP, off);
            auto mapArr = MixUbAlloc<int32_t>(ub, 256 * 8, off);  // 8 KB batched 32B slots

            AscendC::GlobalTensor<int32_t> wsG, slotTokG, slotScG, tokMapG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            slotScG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_xsc_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));

            AscendC::DataCopy(metaBuf, wsG[0], 2 * MAX_E_LOC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            for (int32_t le = v_id; le < E_loc; le += v_num) {
                int32_t cnt = metaBuf.GetValue(le);
                int32_t packed_base = metaBuf.GetValue(MAX_E_LOC + le);
                if (cnt > 0 && packed_base >= 0) {
                    int32_t sb = packed_base >> 8;
                    int32_t n_sl = packed_base & 0xFF;
                    int32_t cap = n_sl * 8;
                    if (cnt > cap) cnt = cap;

                    int32_t n_al = (cnt + 7) & ~7;
                    AscendC::DataCopy(
                        tokKIn,
                        wsG[2 * MAX_E_LOC + static_cast<int64_t>(le) * MAX_PER_EXP],
                        n_al);
                    AscendC::DataCopy(
                        scIn,
                        wsG[2 * MAX_E_LOC + (MAX_E_LOC + static_cast<int64_t>(le)) * MAX_PER_EXP],
                        n_al);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                    AscendC::DataCopyParams cp4;
                    cp4.blockCount = 1;
                    cp4.blockLen = sizeof(int32_t);
                    cp4.srcStride = 0;
                    cp4.dstStride = 0;

                    // Batch tokMapG writes in chunks of 256 to eliminate per-element S<->MTE3 stalls
                    for (int32_t i0 = 0; i0 < cnt; i0 += 256) {
                        int32_t nb = cnt - i0;
                        if (nb > 256) nb = 256;
                        for (int32_t j = 0; j < nb; ++j) {
                            int32_t i = i0 + j;
                            int32_t tk = tokKIn.GetValue(i);
                            int32_t t = tk >> 4;
                            int32_t sl = sb + (i >> 3);
                            int32_t m = i & 7;
                            tokOut.SetValue(i, t);
                            mapArr.SetValue(j * 8, (sl << 4) | m);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                        for (int32_t j = 0; j < nb; ++j) {
                            int32_t tk = tokKIn.GetValue(i0 + j);
                            int32_t t = tk >> 4;
                            int32_t k = tk & 15;
                            AscendC::DataCopyPad(
                                tokMapG[static_cast<int64_t>(t) * 8 + k], mapArr[j * 8], cp4);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    }

                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(slotTokG[static_cast<int64_t>(sb) * 8], tokOut, n_sl * 8);
                    AscendC::DataCopy(slotScG[static_cast<int64_t>(sb) * 8], scIn, n_sl * 8);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1f: zero-math gather_a_zz (pure DataCopy of pre-split hi_s4 / lo_s4!)
        // --------------------------------------------------------------------
        int32_t num_active = 0;
        int32_t num_groups_v = 0;
        int32_t s_mid = 0;
        {
            uint32_t off = 0;
            auto numActBuf = MixUbAlloc<int32_t>(ub, 8, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto slotEidAll = MixUbAlloc<int32_t>(ub, 256, off);
            auto tokIdxBuf = MixUbAlloc<int32_t>(ub, 8, off);
            auto rowI8 = MixUbAlloc<int8_t>(ub, H, off);

            AscendC::GlobalTensor<int8_t> xAgG, aZzG;
            AscendC::GlobalTensor<int32_t> cntG, tokG, numActG, eidG;
            xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a13_zz_gm));

            AscendC::DataCopy(numActBuf, numActG, 8);
            AscendC::DataCopy(slotCntBuf, cntG, 128);
            AscendC::DataCopy(slotEidAll, eidG, 256);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            num_active = numActBuf.GetValue(0);
            num_groups_v = numActBuf.GetValue(1);
            if (num_groups_v > 128) num_groups_v = 128;
            int32_t g_mid_v = num_groups_v / 2;
            if (g_mid_v > 0) {
                s_mid = (slotEidAll.GetValue(128 + g_mid_v) >> 4) & 0xFFF;
            }

            int32_t k_blocks = H / 64;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            for (int32_t slot = v_id; slot < num_active; slot += v_num) {
                int32_t cnt = slotCntBuf.GetValue(slot);
                AscendC::DataCopy(tokIdxBuf, tokG[static_cast<int64_t>(slot) * 8], 8);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * (H / 2);
                for (int32_t m = 0; m < cnt; ++m) {
                    int32_t t = tokIdxBuf.GetValue(m);
                    AscendC::DataCopy(rowI8, xAgG[static_cast<int64_t>(t) * row_stride], H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::DataCopy(aZzG[dst_slot_base + static_cast<int64_t>(m) * 32], rowI8[0], sc_p);
                    AscendC::DataCopy(aZzG[dst_slot_base + static_cast<int64_t>(m + 8) * 32], rowI8[H / 2], sc_p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                }
            }
        }
        // Barrier 1 (signal AIC GMM13_lo) & Barrier 2 (wait AIC GMM13_lo)
        AscendC::SyncAll<false>();
        AscendC::SyncAll<false>();

        // --------------------------------------------------------------------
        // Stage 3: swiglu_quant_a2_zz (recombine 16*C_hi + C_lo -> SwiGLU -> W4A8 bit-split)
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_N = 256;
            uint32_t off = 0;
            auto slotEidBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto xScBuf = MixUbAlloc<float>(ub, 8, off);
            auto gatherOff = MixUbAlloc<uint32_t>(ub, TILE_N, off);
            auto cTileG = MixUbAlloc<int32_t>(ub, TILE_N * 16, off);     // 16 KB (reused as gF)
            auto cTileU = MixUbAlloc<int32_t>(ub, TILE_N * 16, off);     // 16 KB (reused as uF)
            auto tmpLoG = MixUbAlloc<int32_t>(ub, 4 * TILE_N, off);      // 4 KB
            auto tmpLoU = MixUbAlloc<int32_t>(ub, 4 * TILE_N, off);      // 4 KB
            auto w13Sc = MixUbAlloc<float>(ub, scale_planes * 2 * I, off);
            auto actBuf = MixUbAlloc<int32_t>(ub, 8 * I, off);           // 72 KB (4 tokens * 2 * I)
            auto rowF = MixUbAlloc<float>(ub, I, off);                   // 9 KB
            auto qHalf = MixUbAlloc<half>(ub, I, off);                   // 4.5 KB
            auto loHalf = MixUbAlloc<half>(ub, I, off);                  // 4.5 KB
            auto hiS4Bytes = MixUbAlloc<int8_t>(ub, I / 2, off);         // 1.15 KB
            auto loS4Bytes = MixUbAlloc<int8_t>(ub, I / 2, off);         // 1.15 KB
            auto maxBuf = MixUbAlloc<float>(ub, 8, off);
            auto scOutBuf = MixUbAlloc<float>(ub, 8, off);
            auto hiS4 = hiS4Bytes.ReinterpretCast<AscendC::int4b_t>();
            auto loS4 = loS4Bytes.ReinterpretCast<AscendC::int4b_t>();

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

            AscendC::DataCopy(slotEidBuf, eidG, 128);
            AscendC::DataCopy(slotCntBuf, cntG, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t k_blocks = I / 64;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            for (int32_t half = 0; half < 2; ++half) {
                int32_t s_beg = (half == 0) ? 0 : s_mid;
                int32_t s_end = (half == 0) ? s_mid : num_active;
                for (int32_t slot = s_beg + v_id; slot < s_end; slot += v_num) {
                    int32_t eid = slotEidBuf.GetValue(slot);
                    int32_t cnt = slotCntBuf.GetValue(slot);
                    AscendC::DataCopy(xScBuf, xScG[static_cast<int64_t>(slot) * 8], 8);
                    AscendC::DataCopy(w13Sc, w13ScG[static_cast<int64_t>(eid) * scale_planes * 2 * I], scale_planes * 2 * I);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                    int64_t c_slot_base = static_cast<int64_t>(slot) * (2 * I) * 16;
                    int64_t a2_slot_base = static_cast<int64_t>(slot) * 16 * (I / 2);

                    auto gF = cTileG.ReinterpretCast<float>();
                    auto uF = cTileU.ReinterpretCast<float>();
                    auto tF = rowF;
                    for (int32_t m0 = 0; m0 < cnt; m0 += 4) {
                        int32_t mb = cnt - m0;
                        if (mb > 4) mb = 4;
                        for (int32_t i0 = 0; i0 < I; i0 += TILE_N) {
                            AscendC::DataCopy(cTileG, c13G[c_slot_base + static_cast<int64_t>(i0) * 16], TILE_N * 16);
                            AscendC::DataCopy(cTileU, c13G[c_slot_base + static_cast<int64_t>(I + i0) * 16], TILE_N * 16);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                            for (int32_t dm = 0; dm < mb; ++dm) {
                                int32_t m = m0 + dm;
                                auto gRow = actBuf[(2 * dm + 0) * I];
                                auto uRow = actBuf[(2 * dm + 1) * I];
                                AscendC::Gather(gRow[i0], cTileG, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                                AscendC::Gather(tmpLoG[dm * TILE_N], cTileG, gatherOff, static_cast<uint32_t>((m + 8) * 4), TILE_N);
                                AscendC::Gather(uRow[i0], cTileU, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                                AscendC::Gather(tmpLoU[dm * TILE_N], cTileU, gatherOff, static_cast<uint32_t>((m + 8) * 4), TILE_N);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                            for (int32_t dm = 0; dm < mb; ++dm) {
                                auto gRow = actBuf[(2 * dm + 0) * I];
                                auto uRow = actBuf[(2 * dm + 1) * I];
                                AscendC::Muls(gRow[i0], gRow[i0], static_cast<int32_t>(16), TILE_N);
                                AscendC::Muls(uRow[i0], uRow[i0], static_cast<int32_t>(16), TILE_N);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                            for (int32_t dm = 0; dm < mb; ++dm) {
                                auto gRow = actBuf[(2 * dm + 0) * I];
                                auto uRow = actBuf[(2 * dm + 1) * I];
                                AscendC::Add(gRow[i0], gRow[i0], tmpLoG[dm * TILE_N], TILE_N);
                                AscendC::Add(uRow[i0], uRow[i0], tmpLoU[dm * TILE_N], TILE_N);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        }
                        AscendC::PipeBarrier<PIPE_V>();

                        for (int32_t dm = 0; dm < mb; ++dm) {
                            int32_t m = m0 + dm;
                            float x_sc = xScBuf.GetValue(m);
                            auto gRow = actBuf[(2 * dm + 0) * I];
                            auto uRow = actBuf[(2 * dm + 1) * I];

                            AscendC::Cast(gF, gRow, AscendC::RoundMode::CAST_NONE, I);
                            AscendC::Cast(uF, uRow, AscendC::RoundMode::CAST_NONE, I);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Mul(gF, gF, w13Sc[0], I);
                            AscendC::Mul(uF, uF, w13Sc[I], I);
                            AscendC::PipeBarrier<PIPE_V>();
                            if (scale_planes == 2) {
                                AscendC::Add(gF, gF, w13Sc[2 * I], I);
                                AscendC::Add(uF, uF, w13Sc[3 * I], I);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            AscendC::Muls(gF, gF, x_sc, I);
                            AscendC::Muls(uF, uF, x_sc, I);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Mins(gF, gF, swiglu_limit, I);
                            AscendC::Mins(uF, uF, swiglu_limit, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Maxs(uF, uF, -swiglu_limit, I);
                            AscendC::Muls(tF, gF, -1.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mins(tF, tF, 80.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(tF, tF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Adds(tF, tF, 1.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Reciprocal(tF, tF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(gF, gF, tF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(gF, gF, uF, I);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Abs(tF, gF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::ReduceMax<float>(maxBuf, tF, uF, I, false);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                            float amax = maxBuf.GetValue(0);
                            if (amax < 1.0e-8f) amax = 1.0e-8f;
                            float sc = amax / qmax;
                            float inv_sc = qmax / amax;
                            scOutBuf.SetValue(m, sc);

                            // Quantize to integer in [-qmax, qmax], then split x - shift = 16 * x_hi + x_lo
                            AscendC::Muls(gF, gF, inv_sc, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mins(gF, gF, qmax, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Maxs(gF, gF, -qmax, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            // The gate row is dead after the FP32 cast and vector barrier.
                            auto hiI32 = gRow;
                            AscendC::Cast(hiI32, gF, AscendC::RoundMode::CAST_RINT, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(gF, hiI32, AscendC::RoundMode::CAST_NONE, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Adds(gF, gF, -shift, I);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Adds(tF, gF, 8.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Muls(tF, tF, 0.0625f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(hiI32, tF, AscendC::RoundMode::CAST_FLOOR, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            // Reuse uF (no longer needed) to hold hiF!
                            AscendC::Cast(uF, hiI32, AscendC::RoundMode::CAST_NONE, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(qHalf, uF, AscendC::RoundMode::CAST_RINT, I);
                            AscendC::Muls(tF, uF, -16.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(tF, gF, tF, I);
                            AscendC::Cast(hiS4, qHalf, AscendC::RoundMode::CAST_RINT, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(loHalf, tF, AscendC::RoundMode::CAST_RINT, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(loS4, loHalf, AscendC::RoundMode::CAST_RINT, I);

                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::DataCopy(a2ZzG[a2_slot_base + static_cast<int64_t>(m) * 32], hiS4Bytes, sc_p);
                            AscendC::DataCopy(a2ZzG[a2_slot_base + static_cast<int64_t>(m + 8) * 32], loS4Bytes, sc_p);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(a2ScG[static_cast<int64_t>(slot) * 8], scOutBuf, 8);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                // Barrier 3 / Barrier 4
                AscendC::SyncAll<false>();
            }
        } else {
            AscendC::SyncAll<false>();
            AscendC::SyncAll<false>();
        }

        // --------------------------------------------------------------------
        // Stage 5a-1: Slot-parallel dequant (16*C_hi + C_lo) -> c13_i32_gm BF16
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_H = 512;
            uint32_t off = 0;
            auto slotEidBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto slotCntBuf = MixUbAlloc<int32_t>(ub, 128, off);
            auto a2ScBuf = MixUbAlloc<float>(ub, 8, off);
            auto gatherOff = MixUbAlloc<uint32_t>(ub, TILE_H, off);
            auto c2Tile0 = MixUbAlloc<int32_t>(ub, TILE_H * 16, off);
            auto c2Tile1 = MixUbAlloc<int32_t>(ub, TILE_H * 16, off);
            auto w2ScFp32 = MixUbAlloc<float>(ub, scale_planes * H, off);
            auto rowI32 = MixUbAlloc<int32_t>(ub, TILE_H, off);
            auto rowI32Lo = MixUbAlloc<int32_t>(ub, TILE_H, off);
            auto rowFp32 = MixUbAlloc<float>(ub, TILE_H, off);
            auto rowLoFp32 = MixUbAlloc<float>(ub, TILE_H, off);
            auto slotOutBf16 = MixUbAlloc<bfloat16_t>(ub, 8 * TILE_H, off);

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

            AscendC::DataCopy(slotEidBuf, eidG, 128);
            AscendC::DataCopy(slotCntBuf, cntG, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

            int32_t n_tiles = H / TILE_H;
            for (int32_t half = 0; half < 2; ++half) {
                int32_t s_beg = (half == 0) ? 0 : s_mid;
                int32_t s_end = (half == 0) ? s_mid : num_active;
                for (int32_t slot = s_beg + v_id; slot < s_end; slot += v_num) {
                    int32_t eid = slotEidBuf.GetValue(slot);
                    int32_t cnt = slotCntBuf.GetValue(slot);
                    AscendC::DataCopy(a2ScBuf, a2ScG[static_cast<int64_t>(slot) * 8], 8);
                    AscendC::DataCopy(w2ScFp32, w2ScG[static_cast<int64_t>(eid) * scale_planes * H], scale_planes * H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                    int64_t c2_slot_base = static_cast<int64_t>(slot) * H * 16;
                    int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::DataCopy(c2Tile0, c2G[c2_slot_base], TILE_H * 16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                    for (int32_t ti = 0; ti < n_tiles; ++ti) {
                        int32_t h0 = ti * TILE_H;
                        if (ti + 1 < n_tiles) {
                            int32_t h1 = (ti + 1) * TILE_H;
                            if ((ti & 1) == 0) {
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                                AscendC::DataCopy(c2Tile1, c2G[c2_slot_base + static_cast<int64_t>(h1) * 16], TILE_H * 16);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                            } else {
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                                AscendC::DataCopy(c2Tile0, c2G[c2_slot_base + static_cast<int64_t>(h1) * 16], TILE_H * 16);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                            }
                        }
                        auto curTile = ((ti & 1) == 0) ? c2Tile0 : c2Tile1;
                        if ((ti & 1) == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        } else {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                        }
                        for (int32_t m = 0; m < cnt; ++m) {
                            float a2sc = a2ScBuf.GetValue(m);
                            AscendC::Gather(rowI32, curTile, gatherOff, static_cast<uint32_t>(m * 4), TILE_H);
                            AscendC::Gather(rowI32Lo, curTile, gatherOff, static_cast<uint32_t>((m + 8) * 4), TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(rowFp32, rowI32, AscendC::RoundMode::CAST_NONE, TILE_H);
                            AscendC::Cast(rowLoFp32, rowI32Lo, AscendC::RoundMode::CAST_NONE, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Muls(rowFp32, rowFp32, 16.0f, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(rowFp32, rowFp32, rowLoFp32, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(rowFp32, rowFp32, w2ScFp32[h0], TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            if (scale_planes == 2) {
                                AscendC::Add(rowFp32, rowFp32, w2ScFp32[H + h0], TILE_H);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            AscendC::Muls(rowFp32, rowFp32, a2sc, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(slotOutBf16[m * TILE_H], rowFp32, AscendC::RoundMode::CAST_RINT, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        if ((ti & 1) == 0) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        for (int32_t m = 0; m < cnt; ++m) {
                            AscendC::DataCopy(
                                c2Bf16G[dst_slot_base + static_cast<int64_t>(m) * H + h0],
                                slotOutBf16[m * TILE_H],
                                TILE_H);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                if (half == 0) {
                    AscendC::SyncAll<false>();
                }
            }
        } else {
            AscendC::SyncAll<false>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 5a-2: Token-parallel weighted sum from compact BF16 rows
        // --------------------------------------------------------------------
        {
            uint32_t off = 0;
            auto tokMapBuf = MixUbAlloc<int32_t>(ub, 8, off);
            auto metaBuf = MixUbAlloc<int32_t>(ub, 16, off);
            auto inBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);
            auto inFp32 = MixUbAlloc<float>(ub, H, off);
            auto accFp32 = MixUbAlloc<float>(ub, H, off);
            auto outBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);
            auto zeroBf16 = MixUbAlloc<bfloat16_t>(ub, H, off);

            AscendC::Duplicate(accFp32, 0.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(zeroBf16, accFp32, AscendC::RoundMode::CAST_RINT, H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);

            AscendC::GlobalTensor<int32_t> tokMapG;
            AscendC::GlobalTensor<int8_t> xAgG;
            AscendC::GlobalTensor<bfloat16_t> c2Bf16G, yAllG;
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_gm));
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));
            yAllG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_all_gm));
            auto metaI8 = metaBuf.ReinterpretCast<int8_t>();

            for (int32_t t = v_id; t < T_all; t += v_num) {
                AscendC::DataCopy(tokMapBuf, tokMapG[static_cast<int64_t>(t) * 8], 8);
                AscendC::DataCopy(metaI8, xAgG[static_cast<int64_t>(t) * row_stride + H], 64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

                int32_t hits = 0;
                for (int32_t k = 0; k < top_k; ++k) {
                    if (tokMapBuf.GetValue(k) >= 0) {
                        hits += 1;
                    }
                }
                if (hits == 0) {
                    AscendC::DataCopy(yAllG[static_cast<int64_t>(t) * H], zeroBf16, H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    continue;
                }

                AscendC::Duplicate(accFp32, 0.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < top_k; ++k) {
                    int32_t packed = tokMapBuf.GetValue(k);
                    if (packed < 0) {
                        continue;
                    }
                    int32_t slot = packed >> 4;
                    int32_t m = packed & 15;
                    int32_t w_bits = metaBuf.GetValue(1 + top_k + k);
                    float tok_w = *reinterpret_cast<float*>(&w_bits);
                    AscendC::DataCopy(
                        inBf16,
                        c2Bf16G[(static_cast<int64_t>(slot) * 16 + m) * H],
                        H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Cast(inFp32, inBf16, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Axpy(accFp32, inFp32, tok_w, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(yAllG[static_cast<int64_t>(t) * H], outBf16, H);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 5b: HCCS P2P ReduceScatter BF16 (y_all -> moe_out) on v_id < world_size
        // --------------------------------------------------------------------
        if (v_id < world_size) {
            int32_t bid = v_id;
            int32_t slice_elems = M * H;
            int64_t slice_bytes = static_cast<int64_t>(slice_elems) * 2;
            auto flagUb = ub.Get<int64_t>()[12288];

            __gm__ int64_t* my_ep_ptr =
                reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
            int64_t next_ep = xengine_mix_p2p_load_i64_mte2(
                reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
            int32_t slot = static_cast<int32_t>(next_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_MIX_P2P_FLAG_SLOT_BYTES;

            uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[bid];
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

            {
                auto copyBuf = ub.Get<bfloat16_t>();
                AscendC::GlobalTensor<bfloat16_t> inG, dstG;
                inG.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(y_all_gm)
                    + static_cast<int64_t>(bid) * slice_elems);
                dstG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                    peer_base + data_base + static_cast<int64_t>(rank) * slice_bytes));

                constexpr int32_t ELEM_CHUNK = 32768;
                for (int32_t e_off = 0; e_off < slice_elems; e_off += ELEM_CHUNK) {
                    int32_t n = slice_elems - e_off;
                    if (n > ELEM_CHUNK) n = ELEM_CHUNK;
                    AscendC::DataCopy(copyBuf, inG[e_off], n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(dstG[e_off], copyBuf, n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::GlobalTensor<int64_t> peerFlagG;
            peerFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
                peer_base + flag_base + static_cast<int64_t>(rank) * 128));
            AscendC::DataCopy(peerFlagG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

            // Each core v_id < world_size polls ONLY its own peer flag, then SyncAll<true>()
            // unlocks ALL 40 AIV cores for the 16-way BF16->FP32->BF16 reduction!
            {
                GM_ADDR fq = reinterpret_cast<GM_ADDR>(
                    self_base + flag_base + static_cast<int64_t>(bid) * 128);
                while (true) {
                    int64_t v = xengine_mix_p2p_load_i64_mte2(fq, flagUb);
                    if (v >= next_ep) {
                        break;
                    }
                }
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::GlobalTensor<int64_t> epG;
            epG.SetGlobalBuffer(my_ep_ptr);
            AscendC::DataCopy(epG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        {
            int32_t slice_elems = M * H;
            auto flagUb = ub.Get<int64_t>()[12288];
            int64_t cur_ep = xengine_mix_p2p_load_i64_mte2(epoch_gm, flagUb);
            int32_t slot = static_cast<int32_t>(cur_ep & 3);
            int64_t data_base =
                XENGINE_MIX_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_MIX_P2P_DATA_SLOT_BYTES;
            uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

            int32_t total_blks = slice_elems / 64;
            int32_t blks_per = (total_blks + v_num - 1) / v_num;
            int32_t e_beg = v_id * blks_per * 64;
            int32_t e_end = e_beg + blks_per * 64;
            if (e_end > slice_elems) e_end = slice_elems;

            if (e_beg < e_end) {
                constexpr int32_t TILE = 4096;
                auto inBf16 = ub.Get<bfloat16_t>()[0];
                auto tmpF = ub.Get<float>()[TILE];
                auto accF = ub.Get<float>()[2 * TILE];
                auto outBf16 = ub.Get<bfloat16_t>()[6 * TILE];

                AscendC::GlobalTensor<bfloat16_t> selfDataG, outG;
                selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
                outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(moe_out_gm));

                for (int32_t e_off = e_beg; e_off < e_end; e_off += TILE) {
                    int32_t n = e_end - e_off;
                    if (n > TILE) n = TILE;

                    AscendC::DataCopy(inBf16, selfDataG[e_off], n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::Cast(accF, inBf16, AscendC::RoundMode::CAST_NONE, n);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

                    for (int32_t q = 1; q < world_size; ++q) {
                        AscendC::DataCopy(
                            inBf16, selfDataG[static_cast<int64_t>(q) * slice_elems + e_off], n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::Cast(tmpF, inBf16, AscendC::RoundMode::CAST_NONE, n);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(accF, accF, tmpF, n);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outBf16, accF, AscendC::RoundMode::CAST_RINT, n);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    AscendC::DataCopy(outG[e_off], outBf16, n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                }
            }
        }
    }
#else
    (void)x_slice_gm;
    (void)topk_ids_gm;
    (void)topk_w_gm;
    (void)w13_nz_gm;
    (void)w13_sc_gm;
    (void)w2_nz_gm;
    (void)w2_sc_gm;
    (void)peer_ptrs_gm;
    (void)epoch_gm;
    (void)x_pack_gm;
    (void)x_ag_gm;
    (void)slot_eid_gm;
    (void)slot_cnt_gm;
    (void)slot_tok_gm;
    (void)slot_xsc_gm;
    (void)tok_map_gm;
    (void)num_act_gm;
    (void)route_ws_gm;
    (void)a13_zz_gm;
    (void)c13_i32_gm;
    (void)a2_zz_gm;
    (void)a2_sc_gm;
    (void)c2_i32_gm;
    (void)y_all_gm;
    (void)moe_out_gm;
    (void)M;
    (void)H;
    (void)I;
    (void)rank;
    (void)world_size;
    (void)e_lo;
    (void)E_loc;
    (void)top_k;
    (void)max_slots;
    (void)swiglu_limit;
#endif
}
