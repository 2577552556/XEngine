// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Pure 20-AICore Cube (KERNEL_TYPE_AIC_ONLY) Fused GDN WY-128 Schur Inversion + W/U GEMM.
//
// Replaces 11 separate per-layer WY graph launches (6 small torch.bmm + 3 AIV pack_2x2_tril
// + 2 T128@{k_beta,v_beta} torch.bmm) with 1 single pure-AIC kernel:
//   - Constructs the lower block-triangular 128x128 inverse T128 directly in-place in a 32 KB
//     L1 FRACTAL_NZ buffer via hardware Fixpipe<bfloat16_t, float, CFG_NZ> (L0C -> L1), with
//     zero GM roundtrips and zero AIV pack_2x2_tril kernels.
//   - Pre-zeros T_L1 via a single L2-resident 32 KB zero burst so Level 2 (32x32), Level 3
//     (64x64), and Level 4 (two 64x128 W/U tiles with 2x L0A reuse) execute in 18 full Cube
//     Mmads per matrix, batching Level 1a/1b (4x 16x16) and Level 2a/2b (2x 32x32) into 1
//     TQue transaction per sub-level and overlapping W Fixpipe with U Mmad in Level 4.

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"

namespace {

// Load (m_blks*16) x (k_blks*16) submatrix from L1 FRACTAL_NZ (height h_blks*16) into L0A zZ.
__aicore__ inline void Q4WyLoadA(
    const AscendC::LocalTensor<bfloat16_t>& l0a,
    const AscendC::LocalTensor<bfloat16_t>& l1,
    int32_t h_blks,
    int32_t r0_blk,
    int32_t c0_blk,
    int32_t m_blks,
    int32_t k_blks)
{
    AscendC::LoadData2DParams ldp;
    ldp.repeatTimes = static_cast<uint8_t>(k_blks);
    ldp.srcStride = static_cast<uint16_t>(h_blks);
    ldp.dstGap = 0;
    ldp.ifTranspose = false;
    for (int32_t rm = 0; rm < m_blks; ++rm) {
        int32_t l1_blk = c0_blk * h_blks + (r0_blk + rm);
        AscendC::LoadData(l0a[rm * k_blks * 256], l1[l1_blk * 256], ldp);
    }
}

// Load (k_blks*16) x (n_blks*16) submatrix from L1 FRACTAL_NZ (height h_blks*16) into L0B nZ.
__aicore__ inline void Q4WyLoadB(
    const AscendC::LocalTensor<bfloat16_t>& l0b,
    const AscendC::LocalTensor<bfloat16_t>& l1,
    int32_t h_blks,
    int32_t r0_blk,
    int32_t c0_blk,
    int32_t k_blks,
    int32_t n_blks)
{
    AscendC::LoadData2DParams ldp;
    ldp.repeatTimes = static_cast<uint8_t>(n_blks);
    ldp.srcStride = static_cast<uint16_t>(h_blks);
    ldp.dstGap = 0;
    ldp.ifTranspose = true;
    for (int32_t rk = 0; rk < k_blks; ++rk) {
        int32_t l1_blk = c0_blk * h_blks + (r0_blk + rk);
        AscendC::LoadData(l0b[rk * n_blks * 256], l1[l1_blk * 256], ldp);
    }
}

__aicore__ inline void Q4WyPrefetchMat(
    int32_t mat_id,
    const AscendC::GlobalTensor<bfloat16_t>& zero128G,
    const AscendC::GlobalTensor<bfloat16_t>& t16EvenG,
    const AscendC::GlobalTensor<bfloat16_t>& t16OddG,
    const AscendC::GlobalTensor<bfloat16_t>& nb16G,
    const AscendC::GlobalTensor<bfloat16_t>& nb32G,
    const AscendC::GlobalTensor<bfloat16_t>& nb64G,
    const AscendC::GlobalTensor<bfloat16_t>& kbG,
    const AscendC::GlobalTensor<bfloat16_t>& vbG,
    const AscendC::LocalTensor<bfloat16_t>& slotL1)
{
    auto tL1 = slotL1[0];
    auto nb16L1 = slotL1[16384];
    auto nb32L1 = slotL1[17408];
    auto nb64L1 = slotL1[19456];
    auto kbL1 = slotL1[23552];
    auto vbL1 = slotL1[39936];

    // Zero entire 32 KB T_L1 from L2-resident template, then overwrite 8 diagonal 16x16 blocks.
    AscendC::DataCopy(tL1, zero128G, 16384);
    AscendC::PipeBarrier<PIPE_MTE2>();

    int64_t t16_base = static_cast<int64_t>(mat_id) * 4 * 256;
    for (int32_t p = 0; p < 4; ++p) {
        int32_t b_ev = 2 * p;
        int32_t b_od = 2 * p + 1;
        AscendC::DataCopy(tL1[(b_ev * 8 + b_ev) * 256], t16EvenG[t16_base + p * 256], 256);
        AscendC::DataCopy(tL1[(b_od * 8 + b_od) * 256], t16OddG[t16_base + p * 256], 256);
    }
    AscendC::DataCopy(nb16L1, nb16G[t16_base], 1024);

    AscendC::Nd2NzParams p32;
    p32.ndNum = 2;
    p32.nValue = 32;
    p32.dValue = 32;
    p32.srcNdMatrixStride = 1024;
    p32.srcDValue = 32;
    p32.dstNzC0Stride = 32;
    p32.dstNzNStride = 1;
    p32.dstNzMatrixStride = 1024;
    AscendC::DataCopy(nb32L1, nb32G[static_cast<int64_t>(mat_id) * 2 * 1024], p32);

    AscendC::Nd2NzParams p64;
    p64.ndNum = 1;
    p64.nValue = 64;
    p64.dValue = 64;
    p64.srcNdMatrixStride = 0;
    p64.srcDValue = 64;
    p64.dstNzC0Stride = 64;
    p64.dstNzNStride = 1;
    p64.dstNzMatrixStride = 0;
    AscendC::DataCopy(nb64L1, nb64G[static_cast<int64_t>(mat_id) * 4096], p64);

    AscendC::Nd2NzParams p128;
    p128.ndNum = 1;
    p128.nValue = 128;
    p128.dValue = 128;
    p128.srcNdMatrixStride = 0;
    p128.srcDValue = 128;
    p128.dstNzC0Stride = 128;
    p128.dstNzNStride = 1;
    p128.dstNzMatrixStride = 0;
    int64_t mat128_off = static_cast<int64_t>(mat_id) * 16384;
    AscendC::DataCopy(kbL1, kbG[mat128_off], p128);
    AscendC::DataCopy(vbL1, vbG[mat128_off], p128);
}

}  // namespace

extern "C" __global__ __aicore__ void qwen4_gdn_wy128_schur_wu_cube(
    GM_ADDR zero128_gm,
    GM_ADDR t16_even_gm,
    GM_ADDR t16_odd_gm,
    GM_ADDR neg_b16_gm,
    GM_ADDR neg_b32_gm,
    GM_ADDR neg_b64_gm,
    GM_ADDR k_beta_gm,
    GM_ADDR v_beta_gm,
    GM_ADDR w_out_gm,
    GM_ADDR u_out_gm,
    int32_t num_mats)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= num_mats || num_mats <= 0) {
        return;
    }

    // L1: 2 * 110 KB TQue<A1> + 8 KB TBuf<A1> tmp = 228 KB (out of 512 KB)
    // L0A: 2 * 16 KB = 32 KB (out of 64 KB)
    // L0B: 2 * 32 KB = 64 KB (out of 64 KB)
    // L0C: 2 * 32 KB = 64 KB (out of 128 KB; holds full 64x128 FP32 W/U tiles)
    constexpr int32_t SLOT_L1_ELEMS = 56320;   // 110 KB = 56320 bf16
    constexpr int32_t L0A_SLOT_ELEMS = 8192;   // 16 KB (64x128 bf16)
    constexpr int32_t L0B_SLOT_ELEMS = 16384;  // 32 KB (128x128 bf16)
    constexpr int32_t L0C_SLOT_ELEMS = 8192;   // 32 KB (64x128 float)

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TBuf<AscendC::TPosition::A1> tmpL1Buf;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

    pipe.InitBuffer(inQA1, 2, SLOT_L1_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(tmpL1Buf, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, L0A_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, L0B_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, 2, L0C_SLOT_ELEMS * sizeof(float));

    auto tmpL1 = tmpL1Buf.Get<bfloat16_t>();

    AscendC::GlobalTensor<bfloat16_t> zero128G, t16EvenG, t16OddG, nb16G, nb32G, nb64G;
    AscendC::GlobalTensor<bfloat16_t> kbG, vbG, wOutG, uOutG;
    zero128G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(zero128_gm));
    t16EvenG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(t16_even_gm));
    t16OddG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(t16_odd_gm));
    nb16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(neg_b16_gm));
    nb32G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(neg_b32_gm));
    nb64G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(neg_b64_gm));
    kbG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_beta_gm));
    vbG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_beta_gm));
    wOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_out_gm));
    uOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(u_out_gm));

    // Pre-init Mmad and Fixpipe descriptors once per core
    AscendC::MmadParams mp16;
    mp16.m = 16; mp16.n = 16; mp16.k = 16;
    mp16.cmatrixInitVal = true; mp16.cmatrixSource = false;

    AscendC::MmadParams mp32;
    mp32.m = 32; mp32.n = 32; mp32.k = 32;
    mp32.cmatrixInitVal = true; mp32.cmatrixSource = false;

    AscendC::MmadParams mp64;
    mp64.m = 64; mp64.n = 64; mp64.k = 64;
    mp64.cmatrixInitVal = true; mp64.cmatrixSource = false;

    AscendC::MmadParams mpTop;
    mpTop.m = 64; mpTop.n = 128; mpTop.k = 64;
    mpTop.cmatrixInitVal = true; mpTop.cmatrixSource = false;

    AscendC::MmadParams mpBot;
    mpBot.m = 64; mpBot.n = 128; mpBot.k = 128;
    mpBot.cmatrixInitVal = true; mpBot.cmatrixSource = false;

    AscendC::FixpipeParamsV220 fp16Tmp;
    fp16Tmp.nSize = 16; fp16Tmp.mSize = 16; fp16Tmp.srcStride = 16; fp16Tmp.dstStride = 16;
    fp16Tmp.quantPre = QuantMode_t::F322BF16; fp16Tmp.ndNum = 1;

    AscendC::FixpipeParamsV220 fp16T;
    fp16T.nSize = 16; fp16T.mSize = 16; fp16T.srcStride = 16; fp16T.dstStride = 128;
    fp16T.quantPre = QuantMode_t::F322BF16; fp16T.ndNum = 1;

    AscendC::FixpipeParamsV220 fp32Tmp;
    fp32Tmp.nSize = 32; fp32Tmp.mSize = 32; fp32Tmp.srcStride = 32; fp32Tmp.dstStride = 32;
    fp32Tmp.quantPre = QuantMode_t::F322BF16; fp32Tmp.ndNum = 1;

    AscendC::FixpipeParamsV220 fp32T;
    fp32T.nSize = 32; fp32T.mSize = 32; fp32T.srcStride = 32; fp32T.dstStride = 128;
    fp32T.quantPre = QuantMode_t::F322BF16; fp32T.ndNum = 1;

    AscendC::FixpipeParamsV220 fp64Tmp;
    fp64Tmp.nSize = 64; fp64Tmp.mSize = 64; fp64Tmp.srcStride = 64; fp64Tmp.dstStride = 64;
    fp64Tmp.quantPre = QuantMode_t::F322BF16; fp64Tmp.ndNum = 1;

    AscendC::FixpipeParamsV220 fp64T;
    fp64T.nSize = 64; fp64T.mSize = 64; fp64T.srcStride = 64; fp64T.dstStride = 128;
    fp64T.quantPre = QuantMode_t::F322BF16; fp64T.ndNum = 1;

    AscendC::FixpipeParamsV220 fpGm64;
    fpGm64.nSize = 128; fpGm64.mSize = 64; fpGm64.srcStride = 64; fpGm64.dstStride = 128;
    fpGm64.quantPre = QuantMode_t::F322BF16; fpGm64.ndNum = 1;

    // Prefetch first matrix into L1
    {
        auto slot0 = inQA1.AllocTensor<bfloat16_t>();
        Q4WyPrefetchMat(
            bid, zero128G, t16EvenG, t16OddG, nb16G, nb32G, nb64G, kbG, vbG, slot0);
        inQA1.EnQue(slot0);
    }

    for (int32_t mat_id = bid; mat_id < num_mats; mat_id += nblocks) {
        auto curL1 = inQA1.DeQue<bfloat16_t>();
        int32_t next_mat = mat_id + nblocks;
        if (next_mat < num_mats) {
            auto nxtL1 = inQA1.AllocTensor<bfloat16_t>();
            Q4WyPrefetchMat(
                next_mat, zero128G, t16EvenG, t16OddG, nb16G, nb32G, nb64G, kbG, vbG, nxtL1);
            inQA1.EnQue(nxtL1);
        }

        auto tC = curL1[0];
        auto nb16C = curL1[16384];
        auto nb32C = curL1[17408];
        auto nb64C = curL1[19456];
        auto kbC = curL1[23552];
        auto vbC = curL1[39936];

        // --------------------------------------------------------------------
        // Level 1 (16 -> 32): Batched 4x 16x16 in 1 TQue transaction per half
        // --------------------------------------------------------------------
        {
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            for (int32_t p = 0; p < 4; ++p) {
                int32_t b_ev = 2 * p;
                Q4WyLoadA(l0a[p * 256], nb16C[p * 256], 1, 0, 0, 1, 1);
                Q4WyLoadB(l0b[p * 256], tC, 8, b_ev, b_ev, 1, 1);
            }
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            for (int32_t p = 0; p < 4; ++p) {
                AscendC::Mmad(l0c[p * 256], l0aC[p * 256], l0bC[p * 256], mp16);
            }
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);
            auto l0cOut = outQCO1.DeQue<float>();
            for (int32_t p = 0; p < 4; ++p) {
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(
                    tmpL1[p * 256], l0cOut[p * 256], fp16Tmp);
            }
            outQCO1.FreeTensor(l0cOut);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        {
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            for (int32_t p = 0; p < 4; ++p) {
                int32_t b_od = 2 * p + 1;
                Q4WyLoadA(l0a[p * 256], tC, 8, b_od, b_od, 1, 1);
                Q4WyLoadB(l0b[p * 256], tmpL1[p * 256], 1, 0, 0, 1, 1);
            }
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            for (int32_t p = 0; p < 4; ++p) {
                AscendC::Mmad(l0c[p * 256], l0aC[p * 256], l0bC[p * 256], mp16);
            }
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);
            auto l0cOut = outQCO1.DeQue<float>();
            for (int32_t p = 0; p < 4; ++p) {
                int32_t b_ev = 2 * p;
                int32_t b_od = 2 * p + 1;
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(
                    tC[(b_ev * 8 + b_od) * 256], l0cOut[p * 256], fp16T);
            }
            outQCO1.FreeTensor(l0cOut);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // --------------------------------------------------------------------
        // Level 2 (32 -> 64): Batched 2x 32x32 in 1 TQue transaction per half
        // --------------------------------------------------------------------
        {
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            for (int32_t q = 0; q < 2; ++q) {
                int32_t b0 = 4 * q;
                Q4WyLoadA(l0a[q * 1024], nb32C[q * 1024], 2, 0, 0, 2, 2);
                Q4WyLoadB(l0b[q * 1024], tC, 8, b0, b0, 2, 2);
            }
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            for (int32_t q = 0; q < 2; ++q) {
                AscendC::Mmad(l0c[q * 1024], l0aC[q * 1024], l0bC[q * 1024], mp32);
            }
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);
            auto l0cOut = outQCO1.DeQue<float>();
            for (int32_t q = 0; q < 2; ++q) {
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(
                    tmpL1[q * 1024], l0cOut[q * 1024], fp32Tmp);
            }
            outQCO1.FreeTensor(l0cOut);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        {
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            for (int32_t q = 0; q < 2; ++q) {
                int32_t b0 = 4 * q;
                Q4WyLoadA(l0a[q * 1024], tC, 8, b0 + 2, b0 + 2, 2, 2);
                Q4WyLoadB(l0b[q * 1024], tmpL1[q * 1024], 2, 0, 0, 2, 2);
            }
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            for (int32_t q = 0; q < 2; ++q) {
                AscendC::Mmad(l0c[q * 1024], l0aC[q * 1024], l0bC[q * 1024], mp32);
            }
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);
            auto l0cOut = outQCO1.DeQue<float>();
            for (int32_t q = 0; q < 2; ++q) {
                int32_t b0 = 4 * q;
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(
                    tC[(b0 * 8 + b0 + 2) * 256], l0cOut[q * 1024], fp32T);
            }
            outQCO1.FreeTensor(l0cOut);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // --------------------------------------------------------------------
        // Level 3 (64 -> 128): 1 + 1 full 64x64 Cube Mmads
        // --------------------------------------------------------------------
        {
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            Q4WyLoadA(l0a, nb64C, 4, 0, 0, 4, 4);
            inQA2.EnQue(l0a);
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            Q4WyLoadB(l0b, tC, 8, 0, 0, 4, 4);
            inQB2.EnQue(l0b);
            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            AscendC::Mmad(l0c, l0aC, l0bC, mp64);
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);
            auto l0cOut = outQCO1.DeQue<float>();
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(tmpL1, l0cOut, fp64Tmp);
            outQCO1.FreeTensor(l0cOut);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        {
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            Q4WyLoadA(l0a, tC, 8, 4, 4, 4, 4);
            inQA2.EnQue(l0a);
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            Q4WyLoadB(l0b, tmpL1, 4, 0, 0, 4, 4);
            inQB2.EnQue(l0b);
            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            AscendC::Mmad(l0c, l0aC, l0bC, mp64);
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);
            auto l0cOut = outQCO1.DeQue<float>();
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(
                tC[(0 * 8 + 4) * 256], l0cOut, fp64T);
            outQCO1.FreeTensor(l0cOut);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // --------------------------------------------------------------------
        // Level 4: W = T128 @ k_beta, U = T128 @ v_beta
        //   Overlaps MTE1 (vb & bot half), Cube Mmad, and GM Fixpipe across 4 64x128 tiles!
        // --------------------------------------------------------------------
        int64_t mat_base = static_cast<int64_t>(mat_id) * 16384;

        // Preload top A (T128[0:64,0:64]) + bot A (T128[64:128,0:128]) into both L0A slots,
        // and top kb/vb into both L0B slots before launching Mmads.
        auto l0aTop = inQA2.AllocTensor<bfloat16_t>();
        Q4WyLoadA(l0aTop, tC, 8, 0, 0, 4, 4);
        inQA2.EnQue(l0aTop);

        auto l0aBot = inQA2.AllocTensor<bfloat16_t>();
        Q4WyLoadA(l0aBot, tC, 8, 4, 0, 4, 8);
        inQA2.EnQue(l0aBot);

        auto l0bwTop = inQB2.AllocTensor<bfloat16_t>();
        Q4WyLoadB(l0bwTop, kbC, 8, 0, 0, 4, 8);
        inQB2.EnQue(l0bwTop);

        auto l0buTop = inQB2.AllocTensor<bfloat16_t>();
        Q4WyLoadB(l0buTop, vbC, 8, 0, 0, 4, 8);
        inQB2.EnQue(l0buTop);

        // 1. W_top Mmad + Fixpipe overlapped with bot kb load and U_top Mmad
        auto l0aTopC = inQA2.DeQue<bfloat16_t>();
        auto l0bwTopC = inQB2.DeQue<bfloat16_t>();
        auto l0cwTop = outQCO1.AllocTensor<float>();
        AscendC::Mmad(l0cwTop, l0aTopC, l0bwTopC, mpTop);
        inQB2.FreeTensor(l0bwTopC);
        outQCO1.EnQue(l0cwTop);

        auto l0bwBot = inQB2.AllocTensor<bfloat16_t>();
        Q4WyLoadB(l0bwBot, kbC, 8, 0, 0, 8, 8);
        inQB2.EnQue(l0bwBot);

        auto l0cwTopOut = outQCO1.DeQue<float>();
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
            wOutG[mat_base], l0cwTopOut, fpGm64);
        outQCO1.FreeTensor(l0cwTopOut);

        // 2. U_top Mmad + Fixpipe overlapped with bot vb load and W_bot Mmad
        auto l0buTopC = inQB2.DeQue<bfloat16_t>();
        auto l0cuTop = outQCO1.AllocTensor<float>();
        AscendC::Mmad(l0cuTop, l0aTopC, l0buTopC, mpTop);
        inQA2.FreeTensor(l0aTopC);
        inQB2.FreeTensor(l0buTopC);
        outQCO1.EnQue(l0cuTop);

        auto l0buBot = inQB2.AllocTensor<bfloat16_t>();
        Q4WyLoadB(l0buBot, vbC, 8, 0, 0, 8, 8);
        inQB2.EnQue(l0buBot);

        auto l0cuTopOut = outQCO1.DeQue<float>();
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
            uOutG[mat_base], l0cuTopOut, fpGm64);
        outQCO1.FreeTensor(l0cuTopOut);

        // 3. W_bot Mmad + Fixpipe
        auto l0aBotC = inQA2.DeQue<bfloat16_t>();
        auto l0bwBotC = inQB2.DeQue<bfloat16_t>();
        auto l0cwBot = outQCO1.AllocTensor<float>();
        AscendC::Mmad(l0cwBot, l0aBotC, l0bwBotC, mpBot);
        inQB2.FreeTensor(l0bwBotC);
        outQCO1.EnQue(l0cwBot);

        auto l0cwBotOut = outQCO1.DeQue<float>();
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
            wOutG[mat_base + 8192], l0cwBotOut, fpGm64);
        outQCO1.FreeTensor(l0cwBotOut);

        // 4. U_bot Mmad + Fixpipe
        auto l0buBotC = inQB2.DeQue<bfloat16_t>();
        auto l0cuBot = outQCO1.AllocTensor<float>();
        AscendC::Mmad(l0cuBot, l0aBotC, l0buBotC, mpBot);
        inQA2.FreeTensor(l0aBotC);
        inQB2.FreeTensor(l0buBotC);
        outQCO1.EnQue(l0cuBot);

        auto l0cuBotOut = outQCO1.DeQue<float>();
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
            uOutG[mat_base + 8192], l0cuBotOut, fpGm64);
        outQCO1.FreeTensor(l0cuBotOut);

        inQA1.FreeTensor(curL1);
    }
}
