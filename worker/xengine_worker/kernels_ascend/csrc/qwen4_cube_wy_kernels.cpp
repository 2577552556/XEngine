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

// Load (m_blks*16) x (k_blks*16) submatrix of A^T from L1 FRACTAL_NZ A (height h_blks*16) into L0A zZ.
// Row block `rm` of A^T is col block `r0_blk + rm` of A; its K-blocks are contiguous along height (srcStride=1).
__aicore__ inline void Q4WyLoadATrans(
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
    ldp.srcStride = 1;
    ldp.dstGap = 0;
    ldp.ifTranspose = true;
    for (int32_t rm = 0; rm < m_blks; ++rm) {
        int32_t l1_blk = (r0_blk + rm) * h_blks + c0_blk;
        AscendC::LoadData(l0a[rm * k_blks * 256], l1[l1_blk * 256], ldp);
    }
}

// Load (k_blks*16) x (n_blks*16) submatrix of B^T from L1 FRACTAL_NZ B (height h_blks*16) into L0B nZ.
// K-block `rk` of B^T is col block `c0_blk + rk` of B; its N-blocks are contiguous along height (srcStride=1).
__aicore__ inline void Q4WyLoadBTrans(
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
    ldp.srcStride = 1;
    ldp.dstGap = 0;
    ldp.ifTranspose = false;
    for (int32_t rk = 0; rk < k_blks; ++rk) {
        int32_t l1_blk = (c0_blk + rk) * h_blks + r0_blk;
        AscendC::LoadData(l0b[rk * n_blks * 256], l1[l1_blk * 256], ldp);
    }
}

__aicore__ inline void Q4WyCopyGm128ToL1Nz(
    const AscendC::LocalTensor<bfloat16_t>& dstL1,
    const AscendC::GlobalTensor<bfloat16_t>& srcG,
    int64_t mat_elem_off)
{
    AscendC::Nd2NzParams p128;
    p128.ndNum = 1;
    p128.nValue = 128;
    p128.dValue = 128;
    p128.srcNdMatrixStride = 0;
    p128.srcDValue = 128;
    p128.dstNzC0Stride = 128;
    p128.dstNzNStride = 1;
    p128.dstNzMatrixStride = 0;
    AscendC::DataCopy(dstL1, srcG[mat_elem_off], p128);
}

// Compute 128x128 C = opA(A) @ opB(B) [+ D] in two 64x128 tiles, reusing B across both halves
// and overlapping half-0 Fixpipe with half-1 Mmad via 2-deep L0A/L0B/L0C queues.
template <bool TRANS_A, bool TRANS_B, bool HAS_ADD, bool WRITE_L1, bool WRITE_GM, bool WRITE_GM2>
__aicore__ inline void Q4WyMmad128(
    const AscendC::LocalTensor<bfloat16_t>& aL1,
    const AscendC::LocalTensor<bfloat16_t>& bL1,
    const AscendC::LocalTensor<bfloat16_t>& dL1,
    const AscendC::LocalTensor<bfloat16_t>& eye64L1,
    const AscendC::LocalTensor<bfloat16_t>& dstL1,
    const AscendC::GlobalTensor<bfloat16_t>& dstGm,
    int64_t dst_gm_off,
    const AscendC::GlobalTensor<bfloat16_t>& dstGm2,
    int64_t dst_gm2_off,
    AscendC::TQue<AscendC::QuePosition::A2, 2>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1,
    const AscendC::MmadParams& mp64x128x64,
    const AscendC::MmadParams& mp64x128x128,
    const AscendC::FixpipeParamsV220& fpL1,
    const AscendC::FixpipeParamsV220& fpGm)
{
    // Load B (128x128) ONCE into L0B slot 0 and hold across both halves (2x less L1->L0B traffic).
    auto l0b = inQB2.AllocTensor<bfloat16_t>();
    if constexpr (TRANS_B) {
        Q4WyLoadBTrans(l0b, bL1, 8, 0, 0, 8, 8);
    } else {
        Q4WyLoadB(l0b, bL1, 8, 0, 0, 8, 8);
    }
    inQB2.EnQue(l0b);
    auto l0bC = inQB2.DeQue<bfloat16_t>();

    if constexpr (HAS_ADD) {
        // Half 0: L0C0 = eye64 @ D_top + A_top @ B
        auto l0aE = inQA2.AllocTensor<bfloat16_t>();
        Q4WyLoadA(l0aE, eye64L1, 4, 0, 0, 4, 4);
        inQA2.EnQue(l0aE);
        auto l0bD0 = inQB2.AllocTensor<bfloat16_t>();
        Q4WyLoadB(l0bD0, dL1, 8, 0, 0, 4, 8);
        inQB2.EnQue(l0bD0);

        auto l0a0 = inQA2.AllocTensor<bfloat16_t>();
        if constexpr (TRANS_A) {
            Q4WyLoadATrans(l0a0, aL1, 8, 0, 0, 4, 8);
        } else {
            Q4WyLoadA(l0a0, aL1, 8, 0, 0, 4, 8);
        }
        inQA2.EnQue(l0a0);

        auto l0c0 = outQCO1.AllocTensor<float>();
        auto l0aEC = inQA2.DeQue<bfloat16_t>();
        auto l0bD0C = inQB2.DeQue<bfloat16_t>();
        AscendC::Mmad(l0c0, l0aEC, l0bD0C, mp64x128x64);
        inQB2.FreeTensor(l0bD0C);

        // Prefetch D_bot while A_top @ B executes
        auto l0bD1 = inQB2.AllocTensor<bfloat16_t>();
        Q4WyLoadB(l0bD1, dL1, 8, 4, 0, 4, 8);
        inQB2.EnQue(l0bD1);

        auto l0a0C = inQA2.DeQue<bfloat16_t>();
        AscendC::Mmad(l0c0, l0a0C, l0bC, mp64x128x128);
        inQA2.FreeTensor(l0a0C);
        outQCO1.EnQue(l0c0);

        // Prefetch A_bot and start Half 1 Mmad while Half 0 Fixpipe drains!
        auto l0a1 = inQA2.AllocTensor<bfloat16_t>();
        if constexpr (TRANS_A) {
            Q4WyLoadATrans(l0a1, aL1, 8, 4, 0, 4, 8);
        } else {
            Q4WyLoadA(l0a1, aL1, 8, 4, 0, 4, 8);
        }
        inQA2.EnQue(l0a1);

        auto l0c1 = outQCO1.AllocTensor<float>();
        auto l0bD1C = inQB2.DeQue<bfloat16_t>();
        AscendC::Mmad(l0c1, l0aEC, l0bD1C, mp64x128x64);
        inQA2.FreeTensor(l0aEC);
        inQB2.FreeTensor(l0bD1C);

        auto l0c0Out = outQCO1.DeQue<float>();
        if constexpr (WRITE_L1) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dstL1[0], l0c0Out, fpL1);
        }
        if constexpr (WRITE_GM) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm[dst_gm_off], l0c0Out, fpGm);
        }
        if constexpr (WRITE_GM2) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm2[dst_gm2_off], l0c0Out, fpGm);
        }
        outQCO1.FreeTensor(l0c0Out);

        auto l0a1C = inQA2.DeQue<bfloat16_t>();
        AscendC::Mmad(l0c1, l0a1C, l0bC, mp64x128x128);
        inQA2.FreeTensor(l0a1C);
        inQB2.FreeTensor(l0bC);
        outQCO1.EnQue(l0c1);

        auto l0c1Out = outQCO1.DeQue<float>();
        if constexpr (WRITE_L1) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dstL1[4 * 256], l0c1Out, fpL1);
        }
        if constexpr (WRITE_GM) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm[dst_gm_off + 8192], l0c1Out, fpGm);
        }
        if constexpr (WRITE_GM2) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm2[dst_gm2_off + 8192], l0c1Out, fpGm);
        }
        outQCO1.FreeTensor(l0c1Out);
    } else {
        auto l0a0 = inQA2.AllocTensor<bfloat16_t>();
        if constexpr (TRANS_A) {
            Q4WyLoadATrans(l0a0, aL1, 8, 0, 0, 4, 8);
        } else {
            Q4WyLoadA(l0a0, aL1, 8, 0, 0, 4, 8);
        }
        inQA2.EnQue(l0a0);

        auto l0a1 = inQA2.AllocTensor<bfloat16_t>();
        if constexpr (TRANS_A) {
            Q4WyLoadATrans(l0a1, aL1, 8, 4, 0, 4, 8);
        } else {
            Q4WyLoadA(l0a1, aL1, 8, 4, 0, 4, 8);
        }
        inQA2.EnQue(l0a1);

        auto l0c0 = outQCO1.AllocTensor<float>();
        auto l0a0C = inQA2.DeQue<bfloat16_t>();
        AscendC::Mmad(l0c0, l0a0C, l0bC, mp64x128x128);
        inQA2.FreeTensor(l0a0C);
        outQCO1.EnQue(l0c0);

        auto l0c1 = outQCO1.AllocTensor<float>();
        auto l0a1C = inQA2.DeQue<bfloat16_t>();
        AscendC::Mmad(l0c1, l0a1C, l0bC, mp64x128x128);
        inQA2.FreeTensor(l0a1C);
        inQB2.FreeTensor(l0bC);
        outQCO1.EnQue(l0c1);

        auto l0c0Out = outQCO1.DeQue<float>();
        if constexpr (WRITE_L1) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dstL1[0], l0c0Out, fpL1);
        }
        if constexpr (WRITE_GM) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm[dst_gm_off], l0c0Out, fpGm);
        }
        if constexpr (WRITE_GM2) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm2[dst_gm2_off], l0c0Out, fpGm);
        }
        outQCO1.FreeTensor(l0c0Out);

        auto l0c1Out = outQCO1.DeQue<float>();
        if constexpr (WRITE_L1) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dstL1[4 * 256], l0c1Out, fpL1);
        }
        if constexpr (WRITE_GM) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm[dst_gm_off + 8192], l0c1Out, fpGm);
        }
        if constexpr (WRITE_GM2) {
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                dstGm2[dst_gm2_off + 8192], l0c1Out, fpGm);
        }
        outQCO1.FreeTensor(l0c1Out);
    }
    if constexpr (WRITE_L1) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
    }
}

// Compute 128x128 M = W_neg^T @ K_decay + diag(g) loading K_decay and gDiag64 ONCE
// across both halves and overlapping half-0 Fixpipe with half-1 Mmad.
template <bool WRITE_GM>
__aicore__ inline void Q4WyMmadAddDiag128(
    const AscendC::LocalTensor<bfloat16_t>& wNegL1,
    const AscendC::LocalTensor<bfloat16_t>& kDecL1,
    const AscendC::LocalTensor<bfloat16_t>& gDiag64L1,
    const AscendC::LocalTensor<bfloat16_t>& eye64L1,
    const AscendC::LocalTensor<bfloat16_t>& dstL1,
    const AscendC::GlobalTensor<bfloat16_t>& dstGm,
    int64_t dst_gm_off,
    AscendC::TQue<AscendC::QuePosition::A2, 2>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1,
    const AscendC::MmadParams& mp64x64x64,
    const AscendC::MmadParams& mp64x64x128_init,
    const AscendC::MmadParams& mp64x64x128_acc,
    const AscendC::FixpipeParamsV220& fpL1,
    const AscendC::FixpipeParamsV220& fpGm)
{
    // Load K_left + K_right into ONE 32 KB L0B slot and gDiag64 into the OTHER slot ONCE!
    auto l0bK = inQB2.AllocTensor<bfloat16_t>();
    Q4WyLoadB(l0bK[0], kDecL1, 8, 0, 0, 8, 4);
    Q4WyLoadB(l0bK[8192], kDecL1, 8, 0, 4, 8, 4);
    inQB2.EnQue(l0bK);

    auto l0bG = inQB2.AllocTensor<bfloat16_t>();
    Q4WyLoadB(l0bG, gDiag64L1, 4, 0, 0, 4, 4);
    inQB2.EnQue(l0bG);

    auto l0aE = inQA2.AllocTensor<bfloat16_t>();
    Q4WyLoadA(l0aE, eye64L1, 4, 0, 0, 4, 4);
    inQA2.EnQue(l0aE);

    auto l0a0 = inQA2.AllocTensor<bfloat16_t>();
    Q4WyLoadATrans(l0a0, wNegL1, 8, 0, 0, 4, 8);
    inQA2.EnQue(l0a0);

    auto l0bKC = inQB2.DeQue<bfloat16_t>();
    auto l0bGC = inQB2.DeQue<bfloat16_t>();
    auto l0aEC = inQA2.DeQue<bfloat16_t>();

    // Half 0 (top 64x128): diag in left 64x64
    auto l0c0 = outQCO1.AllocTensor<float>();
    AscendC::Mmad(l0c0[0], l0aEC, l0bGC, mp64x64x64);
    auto l0a0C = inQA2.DeQue<bfloat16_t>();
    AscendC::Mmad(l0c0[0], l0a0C, l0bKC[0], mp64x64x128_acc);
    AscendC::Mmad(l0c0[4096], l0a0C, l0bKC[8192], mp64x64x128_init);
    inQA2.FreeTensor(l0a0C);
    outQCO1.EnQue(l0c0);

    // Prefetch W_neg^T bot half and start Half 1 while Half 0 Fixpipe runs
    auto l0a1 = inQA2.AllocTensor<bfloat16_t>();
    Q4WyLoadATrans(l0a1, wNegL1, 8, 4, 0, 4, 8);
    inQA2.EnQue(l0a1);

    auto l0c1 = outQCO1.AllocTensor<float>();
    AscendC::Mmad(l0c1[4096], l0aEC, l0bGC, mp64x64x64);
    inQA2.FreeTensor(l0aEC);
    inQB2.FreeTensor(l0bGC);

    auto l0c0Out = outQCO1.DeQue<float>();
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dstL1[0], l0c0Out, fpL1);
    if constexpr (WRITE_GM) {
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
            dstGm[dst_gm_off], l0c0Out, fpGm);
    }
    outQCO1.FreeTensor(l0c0Out);

    auto l0a1C = inQA2.DeQue<bfloat16_t>();
    AscendC::Mmad(l0c1[0], l0a1C, l0bKC[0], mp64x64x128_init);
    AscendC::Mmad(l0c1[4096], l0a1C, l0bKC[8192], mp64x64x128_acc);
    inQA2.FreeTensor(l0a1C);
    inQB2.FreeTensor(l0bKC);
    outQCO1.EnQue(l0c1);

    auto l0c1Out = outQCO1.DeQue<float>();
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dstL1[4 * 256], l0c1Out, fpL1);
    if constexpr (WRITE_GM) {
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
            dstGm[dst_gm_off + 8192], l0c1Out, fpGm);
    }
    outQCO1.FreeTensor(l0c1Out);

    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
}

__aicore__ inline void Q4WyPrefetchWuk(
    int32_t mat_id,
    const AscendC::GlobalTensor<bfloat16_t>& zero128G,
    const AscendC::GlobalTensor<bfloat16_t>& wNegG,
    const AscendC::GlobalTensor<bfloat16_t>& uG,
    const AscendC::GlobalTensor<bfloat16_t>& kDecG,
    const AscendC::GlobalTensor<bfloat16_t>& gDiag16G,
    const AscendC::LocalTensor<bfloat16_t>& slotL1)
{
    int64_t off128 = static_cast<int64_t>(mat_id) * 16384;
    Q4WyCopyGm128ToL1Nz(slotL1[0], wNegG, off128);
    Q4WyCopyGm128ToL1Nz(slotL1[16384], uG, off128);
    Q4WyCopyGm128ToL1Nz(slotL1[32768], kDecG, off128);
    // Build 64x64 FRACTAL_NZ diag(g) in slotL1[49152..53247] (8 KB) directly via GM->L1 DMA
    auto gDiag64 = slotL1[49152];
    AscendC::DataCopy(gDiag64, zero128G, 4096);
    AscendC::PipeBarrier<PIPE_MTE2>();
    int64_t g16_off = static_cast<int64_t>(mat_id) * 256;
    for (int32_t d = 0; d < 4; ++d) {
        AscendC::DataCopy(gDiag64[(d * 4 + d) * 256], gDiag16G[g16_off], 256);
    }
}

__aicore__ inline void Q4WyPrefetchVnyChunk(
    int32_t mat_id,
    const AscendC::GlobalTensor<bfloat16_t>& wNegG,
    const AscendC::GlobalTensor<bfloat16_t>& uG,
    const AscendC::GlobalTensor<bfloat16_t>& qDecG,
    const AscendC::GlobalTensor<bfloat16_t>& qkcG,
    const AscendC::LocalTensor<bfloat16_t>& slotL1)
{
    int64_t off128 = static_cast<int64_t>(mat_id) * 16384;
    Q4WyCopyGm128ToL1Nz(slotL1[0], wNegG, off128);
    Q4WyCopyGm128ToL1Nz(slotL1[16384], uG, off128);
    Q4WyCopyGm128ToL1Nz(slotL1[32768], qDecG, off128);
    Q4WyCopyGm128ToL1Nz(slotL1[49152], qkcG, off128);
}

__aicore__ inline void Q4WyLoadEye64L1(
    const AscendC::LocalTensor<bfloat16_t>& eye64L1,
    const AscendC::GlobalTensor<bfloat16_t>& eye64G)
{
    AscendC::Nd2NzParams p64;
    p64.ndNum = 1;
    p64.nValue = 64;
    p64.dValue = 64;
    p64.srcNdMatrixStride = 0;
    p64.srcDValue = 64;
    p64.dstNzC0Stride = 64;
    p64.dstNzNStride = 1;
    p64.dstNzMatrixStride = 0;
    AscendC::DataCopy(eye64L1, eye64G, p64);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Compute 128x128 y = Q_decay @ S_in^T + QKC @ vn directly into GM row-major (fused in L0C).
__aicore__ inline void Q4WyMmadFusedY128(
    const AscendC::LocalTensor<bfloat16_t>& qdL1,
    const AscendC::LocalTensor<bfloat16_t>& sInL1,
    const AscendC::LocalTensor<bfloat16_t>& qkcL1,
    const AscendC::LocalTensor<bfloat16_t>& vnL1,
    const AscendC::GlobalTensor<bfloat16_t>& yOutG,
    int64_t y_gm_off,
    AscendC::TQue<AscendC::QuePosition::A2, 2>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1,
    const AscendC::MmadParams& mpInit,
    const AscendC::MmadParams& mpAcc,
    const AscendC::FixpipeParamsV220& fpGm)
{
    // Load S_in^T and vn into the two 32 KB L0B slots once, reused across both halves!
    auto l0bS = inQB2.AllocTensor<bfloat16_t>();
    Q4WyLoadBTrans(l0bS, sInL1, 8, 0, 0, 8, 8);
    inQB2.EnQue(l0bS);

    auto l0bV = inQB2.AllocTensor<bfloat16_t>();
    Q4WyLoadB(l0bV, vnL1, 8, 0, 0, 8, 8);
    inQB2.EnQue(l0bV);

    auto l0bSC = inQB2.DeQue<bfloat16_t>();
    auto l0bVC = inQB2.DeQue<bfloat16_t>();

    // Half 0
    auto l0aQ0 = inQA2.AllocTensor<bfloat16_t>();
    Q4WyLoadA(l0aQ0, qdL1, 8, 0, 0, 4, 8);
    inQA2.EnQue(l0aQ0);
    auto l0aK0 = inQA2.AllocTensor<bfloat16_t>();
    Q4WyLoadA(l0aK0, qkcL1, 8, 0, 0, 4, 8);
    inQA2.EnQue(l0aK0);

    auto l0c0 = outQCO1.AllocTensor<float>();
    auto l0aQ0C = inQA2.DeQue<bfloat16_t>();
    AscendC::Mmad(l0c0, l0aQ0C, l0bSC, mpInit);
    inQA2.FreeTensor(l0aQ0C);

    auto l0aQ1 = inQA2.AllocTensor<bfloat16_t>();
    Q4WyLoadA(l0aQ1, qdL1, 8, 4, 0, 4, 8);
    inQA2.EnQue(l0aQ1);

    auto l0aK0C = inQA2.DeQue<bfloat16_t>();
    AscendC::Mmad(l0c0, l0aK0C, l0bVC, mpAcc);
    inQA2.FreeTensor(l0aK0C);
    outQCO1.EnQue(l0c0);

    // Overlap Half 0 Fixpipe with Half 1 Mmad!
    auto l0aK1 = inQA2.AllocTensor<bfloat16_t>();
    Q4WyLoadA(l0aK1, qkcL1, 8, 4, 0, 4, 8);
    inQA2.EnQue(l0aK1);

    auto l0c1 = outQCO1.AllocTensor<float>();
    auto l0aQ1C = inQA2.DeQue<bfloat16_t>();
    AscendC::Mmad(l0c1, l0aQ1C, l0bSC, mpInit);
    inQA2.FreeTensor(l0aQ1C);
    inQB2.FreeTensor(l0bSC);

    auto l0c0Out = outQCO1.DeQue<float>();
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
        yOutG[y_gm_off], l0c0Out, fpGm);
    outQCO1.FreeTensor(l0c0Out);

    auto l0aK1C = inQA2.DeQue<bfloat16_t>();
    AscendC::Mmad(l0c1, l0aK1C, l0bVC, mpAcc);
    inQA2.FreeTensor(l0aK1C);
    inQB2.FreeTensor(l0bVC);
    outQCO1.EnQue(l0c1);

    auto l0c1Out = outQCO1.DeQue<float>();
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
        yOutG[y_gm_off + 8192], l0c1Out, fpGm);
    outQCO1.FreeTensor(l0c1Out);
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

// ============================================================================
// Pure-AIC Cube Phase 1: Fused M/B Construction + Super-Block Local Prefix Scan
//   Replaces M_bmm + neg_add_diag + B_bmm + S0_copy + S0@M0 + early Hillis-Steele
//   with 1 single pure-AIC kernel keeping M_c, B_c, S_run, P_run resident in L1.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy128_mb_blk_reduce_cube(
    GM_ADDR zero128_gm,
    GM_ADDR eye64_gm,
    GM_ADDR g_diag16_gm,
    GM_ADDR w_neg_gm,
    GM_ADDR u_gm,
    GM_ADDR k_decay_gm,
    GM_ADDR s_in_gm,
    GM_ADDR s_all_gm,
    GM_ADDR p_loc_gm,
    int32_t n_chunks,
    int32_t n_v,
    int32_t blk_sz)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (n_chunks <= 0 || n_v <= 0 || blk_sz <= 0) return;
    int32_t n_blks = n_chunks / blk_sz;
    int32_t total = n_blks * n_v;
    if (bid >= total) return;

    // L1: 2 * 104 KB inQA1 + 8 KB eye64 + 32 KB M + 32 KB B + 64 KB sRun + 64 KB pRun = 408 KB (<= 512 KB)
    constexpr int32_t WUK_SLOT_ELEMS = 53248;  // 104 KB = 3*16384 + 4096 bf16
    constexpr int32_t L0A_SLOT_ELEMS = 8192;   // 16 KB
    constexpr int32_t L0B_SLOT_ELEMS = 16384;  // 32 KB
    constexpr int32_t L0C_SLOT_ELEMS = 8192;   // 32 KB

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TBuf<AscendC::TPosition::A1> eye64Buf, mBuf, bBuf, sRun0Buf, sRun1Buf, pRun0Buf, pRun1Buf;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

    pipe.InitBuffer(inQA1, 2, WUK_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(eye64Buf, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(mBuf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(bBuf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(sRun0Buf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(sRun1Buf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(pRun0Buf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(pRun1Buf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, L0A_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, L0B_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, 2, L0C_SLOT_ELEMS * sizeof(float));

    auto eye64L1 = eye64Buf.Get<bfloat16_t>();
    auto mL1 = mBuf.Get<bfloat16_t>();
    auto bL1 = bBuf.Get<bfloat16_t>();
    auto sRun0 = sRun0Buf.Get<bfloat16_t>();
    auto sRun1 = sRun1Buf.Get<bfloat16_t>();
    auto pRun0 = pRun0Buf.Get<bfloat16_t>();
    auto pRun1 = pRun1Buf.Get<bfloat16_t>();

    AscendC::GlobalTensor<bfloat16_t> zero128G, eye64G, gDiag16G, wNegG, uG, kDecG, sInG, sAllG, pLocG;
    zero128G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(zero128_gm));
    eye64G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(eye64_gm));
    gDiag16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g_diag16_gm));
    wNegG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_neg_gm));
    uG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(u_gm));
    kDecG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_decay_gm));
    sInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s_in_gm));
    sAllG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s_all_gm));
    pLocG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p_loc_gm));

    Q4WyLoadEye64L1(eye64L1, eye64G);

    AscendC::MmadParams mp64x64x64;
    mp64x64x64.m = 64; mp64x64x64.n = 64; mp64x64x64.k = 64;
    mp64x64x64.cmatrixInitVal = true; mp64x64x64.cmatrixSource = false;

    AscendC::MmadParams mp64x64x128_init;
    mp64x64x128_init.m = 64; mp64x64x128_init.n = 64; mp64x64x128_init.k = 128;
    mp64x64x128_init.cmatrixInitVal = true; mp64x64x128_init.cmatrixSource = false;

    AscendC::MmadParams mp64x64x128_acc;
    mp64x64x128_acc.m = 64; mp64x64x128_acc.n = 64; mp64x64x128_acc.k = 128;
    mp64x64x128_acc.cmatrixInitVal = false; mp64x64x128_acc.cmatrixSource = false;

    AscendC::MmadParams mp64x128x64;
    mp64x128x64.m = 64; mp64x128x64.n = 128; mp64x128x64.k = 64;
    mp64x128x64.cmatrixInitVal = true; mp64x128x64.cmatrixSource = false;

    AscendC::MmadParams mp64x128x128_init;
    mp64x128x128_init.m = 64; mp64x128x128_init.n = 128; mp64x128x128_init.k = 128;
    mp64x128x128_init.cmatrixInitVal = true; mp64x128x128_init.cmatrixSource = false;

    AscendC::MmadParams mp64x128x128_acc;
    mp64x128x128_acc.m = 64; mp64x128x128_acc.n = 128; mp64x128x128_acc.k = 128;
    mp64x128x128_acc.cmatrixInitVal = false; mp64x128x128_acc.cmatrixSource = false;

    AscendC::FixpipeParamsV220 fpL1;
    fpL1.nSize = 128; fpL1.mSize = 64; fpL1.srcStride = 64; fpL1.dstStride = 128;
    fpL1.quantPre = QuantMode_t::F322BF16; fpL1.ndNum = 1;

    AscendC::FixpipeParamsV220 fpGm;
    fpGm.nSize = 128; fpGm.mSize = 64; fpGm.srcStride = 64; fpGm.dstStride = 128;
    fpGm.quantPre = QuantMode_t::F322BF16; fpGm.ndNum = 1;

    for (int32_t tid = bid; tid < total; tid += nblocks) {
        int32_t blk = tid / n_v;
        int32_t hv = tid % n_v;
        int32_t c0 = blk * blk_sz;

        // Prefetch chunk 0 of this super-block
        {
            auto slot0 = inQA1.AllocTensor<bfloat16_t>();
            Q4WyPrefetchWuk(c0 * n_v + hv, zero128G, wNegG, uG, kDecG, gDiag16G, slot0);
            inQA1.EnQue(slot0);
        }

        int32_t s_par = 0;
        int32_t p_par = 0;
        if (blk == 0) {
            // Load S_0 from s_in_gm[hv] into sRun0 and mirror it to s_all_gm[hv]
            Q4WyCopyGm128ToL1Nz(sRun0, sInG, static_cast<int64_t>(hv) * 16384);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t half = 0; half < 2; ++half) {
                auto l0aE = inQA2.AllocTensor<bfloat16_t>();
                Q4WyLoadA(l0aE, eye64L1, 4, 0, 0, 4, 4);
                inQA2.EnQue(l0aE);
                auto l0bS = inQB2.AllocTensor<bfloat16_t>();
                Q4WyLoadB(l0bS, sRun0, 8, half * 4, 0, 4, 8);
                inQB2.EnQue(l0bS);
                auto l0aEC = inQA2.DeQue<bfloat16_t>();
                auto l0bSC = inQB2.DeQue<bfloat16_t>();
                auto l0c = outQCO1.AllocTensor<float>();
                AscendC::Mmad(l0c, l0aEC, l0bSC, mp64x128x64);
                inQA2.FreeTensor(l0aEC);
                inQB2.FreeTensor(l0bSC);
                outQCO1.EnQue(l0c);
                auto l0cOut = outQCO1.DeQue<float>();
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
                    sAllG[static_cast<int64_t>(hv) * 16384 + half * 8192], l0cOut, fpGm);
                outQCO1.FreeTensor(l0cOut);
            }
        }

        for (int32_t i = 0; i < blk_sz; ++i) {
            int32_t c = c0 + i;
            int32_t mat_id = c * n_v + hv;
            auto curL1 = inQA1.DeQue<bfloat16_t>();
            if (i + 1 < blk_sz) {
                auto nxtL1 = inQA1.AllocTensor<bfloat16_t>();
                Q4WyPrefetchWuk(
                    (c + 1) * n_v + hv, zero128G, wNegG, uG, kDecG, gDiag16G, nxtL1);
                inQA1.EnQue(nxtL1);
            }

            auto wNegC = curL1[0];
            auto uC = curL1[16384];
            auto kDecC = curL1[32768];
            auto gDiag64C = curL1[49152];
            int64_t s_out_off = static_cast<int64_t>((c + 1) * n_v + hv) * 16384;
            int64_t p_out_off = static_cast<int64_t>(mat_id) * 16384;
            const bool write_sin = (n_blks == 1 && i == blk_sz - 1);

            if (blk > 0 && i == 0) {
                // First chunk of block b>0: P_loc[0] = M_0 (write L1 pRun0 + GM pLoc), S_loc[0] = B_0 (write L1 sRun0 + GM sAll)
                Q4WyMmadAddDiag128<true>(
                    wNegC, kDecC, gDiag64C, eye64L1,
                    pRun0, pLocG, p_out_off,
                    inQA2, inQB2, outQCO1,
                    mp64x64x64, mp64x64x128_init, mp64x64x128_acc, fpL1, fpGm);
                Q4WyMmad128<true, false, false, true, true, false>(
                    uC, kDecC, bL1, eye64L1,
                    sRun0, sAllG, s_out_off, sInG, 0,
                    inQA2, inQB2, outQCO1,
                    mp64x128x64, mp64x128x128_init, fpL1, fpGm);
                s_par = 0;
                p_par = 0;
            } else {
                // Compute M_c into mL1 and B_c into bL1 (zero GM traffic!)
                Q4WyMmadAddDiag128<false>(
                    wNegC, kDecC, gDiag64C, eye64L1,
                    mL1, pLocG, 0,
                    inQA2, inQB2, outQCO1,
                    mp64x64x64, mp64x64x128_init, mp64x64x128_acc, fpL1, fpGm);
                Q4WyMmad128<true, false, false, true, false, false>(
                    uC, kDecC, bL1, eye64L1,
                    bL1, sAllG, 0, sInG, 0,
                    inQA2, inQB2, outQCO1,
                    mp64x128x64, mp64x128x128_init, fpL1, fpGm);

                auto& sCur = (s_par == 0) ? sRun0 : sRun1;
                auto& sNxt = (s_par == 0) ? sRun1 : sRun0;
                if (write_sin) {
                    Q4WyMmad128<false, false, true, false, true, true>(
                        sCur, mL1, bL1, eye64L1,
                        sNxt, sAllG, s_out_off, sInG, static_cast<int64_t>(hv) * 16384,
                        inQA2, inQB2, outQCO1,
                        mp64x128x64, mp64x128x128_acc, fpL1, fpGm);
                } else {
                    Q4WyMmad128<false, false, true, true, true, false>(
                        sCur, mL1, bL1, eye64L1,
                        sNxt, sAllG, s_out_off, sInG, 0,
                        inQA2, inQB2, outQCO1,
                        mp64x128x64, mp64x128x128_acc, fpL1, fpGm);
                }
                s_par ^= 1;

                if (blk > 0) {
                    auto& pCur = (p_par == 0) ? pRun0 : pRun1;
                    auto& pNxt = (p_par == 0) ? pRun1 : pRun0;
                    Q4WyMmad128<false, false, false, true, true, false>(
                        pCur, mL1, bL1, eye64L1,
                        pNxt, pLocG, p_out_off, sInG, 0,
                        inQA2, inQB2, outQCO1,
                        mp64x128x64, mp64x128x128_init, fpL1, fpGm);
                    p_par ^= 1;
                }
            }

            inQA1.FreeTensor(curL1);
        }
    }
}

// ============================================================================
// Pure-AIC Cube Phase 2: Super-Block Prefix Scan (n_v heads, n_blks - 1 steps)
//   Keeps running S_blk in L1 across super-blocks b=1..n_blks-1, writes final
//   super-block boundaries into s_all_gm and final state S_nc into s_in_gm.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy128_blk_scan_cube(
    GM_ADDR eye64_gm,
    GM_ADDR p_loc_gm,
    GM_ADDR s_all_gm,
    GM_ADDR s_in_gm,
    int32_t n_chunks,
    int32_t n_v,
    int32_t blk_sz)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (n_chunks <= 0 || n_v <= 0 || blk_sz <= 0) return;
    int32_t n_blks = n_chunks / blk_sz;
    if (n_blks <= 1 || bid >= n_v) return;

    // L1: 2 * 64 KB inQA1 + 8 KB eye64 + 64 KB sBlk0/1 = 200 KB (<= 512 KB)
    constexpr int32_t PS_SLOT_ELEMS = 32768;  // 64 KB = 2*16384 bf16
    constexpr int32_t L0A_SLOT_ELEMS = 8192;
    constexpr int32_t L0B_SLOT_ELEMS = 16384;
    constexpr int32_t L0C_SLOT_ELEMS = 8192;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TBuf<AscendC::TPosition::A1> eye64Buf, sBlk0Buf, sBlk1Buf;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

    pipe.InitBuffer(inQA1, 2, PS_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(eye64Buf, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(sBlk0Buf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(sBlk1Buf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, L0A_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, L0B_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, 2, L0C_SLOT_ELEMS * sizeof(float));

    auto eye64L1 = eye64Buf.Get<bfloat16_t>();
    auto sBlk0 = sBlk0Buf.Get<bfloat16_t>();
    auto sBlk1 = sBlk1Buf.Get<bfloat16_t>();

    AscendC::GlobalTensor<bfloat16_t> eye64G, pLocG, sAllG, sInG;
    eye64G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(eye64_gm));
    pLocG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p_loc_gm));
    sAllG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s_all_gm));
    sInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s_in_gm));

    Q4WyLoadEye64L1(eye64L1, eye64G);

    AscendC::MmadParams mp64x128x64;
    mp64x128x64.m = 64; mp64x128x64.n = 128; mp64x128x64.k = 64;
    mp64x128x64.cmatrixInitVal = true; mp64x128x64.cmatrixSource = false;

    AscendC::MmadParams mp64x128x128_acc;
    mp64x128x128_acc.m = 64; mp64x128x128_acc.n = 128; mp64x128x128_acc.k = 128;
    mp64x128x128_acc.cmatrixInitVal = false; mp64x128x128_acc.cmatrixSource = false;

    AscendC::FixpipeParamsV220 fpL1;
    fpL1.nSize = 128; fpL1.mSize = 64; fpL1.srcStride = 64; fpL1.dstStride = 128;
    fpL1.quantPre = QuantMode_t::F322BF16; fpL1.ndNum = 1;

    AscendC::FixpipeParamsV220 fpGm;
    fpGm.nSize = 128; fpGm.mSize = 64; fpGm.srcStride = 64; fpGm.dstStride = 128;
    fpGm.quantPre = QuantMode_t::F322BF16; fpGm.ndNum = 1;

    for (int32_t hv = bid; hv < n_v; hv += nblocks) {
        // Load S_{blk_sz} (final end state of block 0) into sBlk0
        Q4WyCopyGm128ToL1Nz(sBlk0, sAllG, static_cast<int64_t>(blk_sz * n_v + hv) * 16384);
        AscendC::PipeBarrier<PIPE_ALL>();

        // Prefetch block 1 (P_blk[1], S_loc_end[1])
        {
            int32_t c_end1 = 2 * blk_sz - 1;
            auto slot0 = inQA1.AllocTensor<bfloat16_t>();
            Q4WyCopyGm128ToL1Nz(slot0[0], pLocG, static_cast<int64_t>(c_end1 * n_v + hv) * 16384);
            Q4WyCopyGm128ToL1Nz(
                slot0[16384], sAllG, static_cast<int64_t>((c_end1 + 1) * n_v + hv) * 16384);
            inQA1.EnQue(slot0);
        }

        int32_t par = 0;
        for (int32_t b = 1; b < n_blks; ++b) {
            auto curL1 = inQA1.DeQue<bfloat16_t>();
            if (b + 1 < n_blks) {
                int32_t c_end_n = (b + 2) * blk_sz - 1;
                auto nxtL1 = inQA1.AllocTensor<bfloat16_t>();
                Q4WyCopyGm128ToL1Nz(
                    nxtL1[0], pLocG, static_cast<int64_t>(c_end_n * n_v + hv) * 16384);
                Q4WyCopyGm128ToL1Nz(
                    nxtL1[16384], sAllG, static_cast<int64_t>((c_end_n + 1) * n_v + hv) * 16384);
                inQA1.EnQue(nxtL1);
            }

            int32_t c_end = (b + 1) * blk_sz - 1;
            int64_t s_out_off = static_cast<int64_t>((c_end + 1) * n_v + hv) * 16384;
            auto& sCur = (par == 0) ? sBlk0 : sBlk1;
            auto& sNxt = (par == 0) ? sBlk1 : sBlk0;
            if (b == n_blks - 1) {
                Q4WyMmad128<false, false, true, false, true, true>(
                    sCur, curL1[0], curL1[16384], eye64L1,
                    sNxt, sAllG, s_out_off, sInG, static_cast<int64_t>(hv) * 16384,
                    inQA2, inQB2, outQCO1,
                    mp64x128x64, mp64x128x128_acc, fpL1, fpGm);
            } else {
                Q4WyMmad128<false, false, true, true, true, false>(
                    sCur, curL1[0], curL1[16384], eye64L1,
                    sNxt, sAllG, s_out_off, sInG, 0,
                    inQA2, inQB2, outQCO1,
                    mp64x128x64, mp64x128x128_acc, fpL1, fpGm);
            }
            par ^= 1;
            inQA1.FreeTensor(curL1);
        }
    }
}

// ============================================================================
// Pure-AIC Cube Phase 3: Interior State Propagation + In-L1 vn + Fused y=y1+y2
//   Replaces final scan propagation + vn_bmm + vn_sub + y1_bmm + y2_bmm with 1
//   pure-AIC kernel: vn never touches GM and y = Q_decay@S^T + QKC@vn fuses in L0C.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy128_prop_vny_cube(
    GM_ADDR eye64_gm,
    GM_ADDR w_neg_gm,
    GM_ADDR u_gm,
    GM_ADDR q_decay_gm,
    GM_ADDR qkc_gm,
    GM_ADDR p_loc_gm,
    GM_ADDR s_all_gm,
    GM_ADDR y_out_gm,
    int32_t n_chunks,
    int32_t n_v,
    int32_t blk_sz)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (n_chunks <= 0 || n_v <= 0 || blk_sz <= 0) return;
    int32_t n_blks = n_chunks / blk_sz;
    int32_t total = n_blks * n_v;
    if (bid >= total) return;

    // L1: 2 * 128 KB inQA1 + 8 KB eye64 + 32 KB sBlkPrev + 32 KB sIn + 32 KB vn + 64 KB ps = 424 KB (<= 512 KB)
    constexpr int32_t VNY_SLOT_ELEMS = 65536;  // 128 KB = 4*16384 bf16
    constexpr int32_t L0A_SLOT_ELEMS = 8192;
    constexpr int32_t L0B_SLOT_ELEMS = 16384;
    constexpr int32_t L0C_SLOT_ELEMS = 8192;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TBuf<AscendC::TPosition::A1> eye64Buf, sBlkPrevBuf, sInBuf, vnBuf, psBuf;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

    pipe.InitBuffer(inQA1, 2, VNY_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(eye64Buf, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(sBlkPrevBuf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(sInBuf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(vnBuf, 16384 * sizeof(bfloat16_t));
    pipe.InitBuffer(psBuf, 32768 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, L0A_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, L0B_SLOT_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, 2, L0C_SLOT_ELEMS * sizeof(float));

    auto eye64L1 = eye64Buf.Get<bfloat16_t>();
    auto sBlkPrevL1 = sBlkPrevBuf.Get<bfloat16_t>();
    auto sInL1 = sInBuf.Get<bfloat16_t>();
    auto vnL1 = vnBuf.Get<bfloat16_t>();
    auto pLocL1 = psBuf.Get<bfloat16_t>()[0];
    auto sLocL1 = psBuf.Get<bfloat16_t>()[16384];

    AscendC::GlobalTensor<bfloat16_t> eye64G, wNegG, uG, qDecG, qkcG, pLocG, sAllG, yOutG;
    eye64G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(eye64_gm));
    wNegG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_neg_gm));
    uG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(u_gm));
    qDecG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_decay_gm));
    qkcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkc_gm));
    pLocG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p_loc_gm));
    sAllG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s_all_gm));
    yOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_out_gm));

    Q4WyLoadEye64L1(eye64L1, eye64G);

    AscendC::MmadParams mp64x128x64;
    mp64x128x64.m = 64; mp64x128x64.n = 128; mp64x128x64.k = 64;
    mp64x128x64.cmatrixInitVal = true; mp64x128x64.cmatrixSource = false;

    AscendC::MmadParams mp64x128x128_init;
    mp64x128x128_init.m = 64; mp64x128x128_init.n = 128; mp64x128x128_init.k = 128;
    mp64x128x128_init.cmatrixInitVal = true; mp64x128x128_init.cmatrixSource = false;

    AscendC::MmadParams mp64x128x128_acc;
    mp64x128x128_acc.m = 64; mp64x128x128_acc.n = 128; mp64x128x128_acc.k = 128;
    mp64x128x128_acc.cmatrixInitVal = false; mp64x128x128_acc.cmatrixSource = false;

    AscendC::FixpipeParamsV220 fpL1;
    fpL1.nSize = 128; fpL1.mSize = 64; fpL1.srcStride = 64; fpL1.dstStride = 128;
    fpL1.quantPre = QuantMode_t::F322BF16; fpL1.ndNum = 1;

    AscendC::FixpipeParamsV220 fpGm;
    fpGm.nSize = 128; fpGm.mSize = 64; fpGm.srcStride = 64; fpGm.dstStride = 128;
    fpGm.quantPre = QuantMode_t::F322BF16; fpGm.ndNum = 1;

    for (int32_t tid = bid; tid < total; tid += nblocks) {
        int32_t blk = tid / n_v;
        int32_t hv = tid % n_v;
        int32_t c0 = blk * blk_sz;

        // Load incoming block state S_{c0} into sInL1 (and sBlkPrevL1 for blk > 0)
        int64_t s_blk0_off = static_cast<int64_t>(c0 * n_v + hv) * 16384;
        Q4WyCopyGm128ToL1Nz(sInL1, sAllG, s_blk0_off);
        if (blk > 0 && blk_sz > 1) {
            Q4WyCopyGm128ToL1Nz(sBlkPrevL1, sAllG, s_blk0_off);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        // Prefetch chunk 0 (W_neg, U, Q_decay, QKC)
        {
            auto slot0 = inQA1.AllocTensor<bfloat16_t>();
            Q4WyPrefetchVnyChunk(c0 * n_v + hv, wNegG, uG, qDecG, qkcG, slot0);
            inQA1.EnQue(slot0);
        }

        for (int32_t i = 0; i < blk_sz; ++i) {
            int32_t c = c0 + i;
            int32_t mat_id = c * n_v + hv;
            auto curL1 = inQA1.DeQue<bfloat16_t>();
            if (i + 1 < blk_sz) {
                auto nxtL1 = inQA1.AllocTensor<bfloat16_t>();
                Q4WyPrefetchVnyChunk((c + 1) * n_v + hv, wNegG, uG, qDecG, qkcG, nxtL1);
                inQA1.EnQue(nxtL1);
            }

            auto wNegC = curL1[0];
            auto uC = curL1[16384];
            auto qDecC = curL1[32768];
            auto qkcC = curL1[49152];

            // Prefetch next-state P_loc/S_loc into psBuf behind vn + y Cube compute!
            int64_t s_next_off = static_cast<int64_t>((c + 1) * n_v + hv) * 16384;
            if (i + 1 < blk_sz && blk > 0) {
                Q4WyCopyGm128ToL1Nz(pLocL1, pLocG, static_cast<int64_t>(mat_id) * 16384);
                Q4WyCopyGm128ToL1Nz(sLocL1, sAllG, s_next_off);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            // 1. vn = U + W_neg @ S_in^T -> vnL1 (in-L1, zero GM write!)
            Q4WyMmad128<false, true, true, true, false, false>(
                wNegC, sInL1, uC, eye64L1,
                vnL1, yOutG, 0, yOutG, 0,
                inQA2, inQB2, outQCO1,
                mp64x128x64, mp64x128x128_acc, fpL1, fpGm);

            // 2. y = Q_decay @ S_in^T + QKC @ vn -> yOutG (fused in L0C!)
            Q4WyMmadFusedY128(
                qDecC, sInL1, qkcC, vnL1,
                yOutG, static_cast<int64_t>(mat_id) * 16384,
                inQA2, inQB2, outQCO1,
                mp64x128x128_init, mp64x128x128_acc, fpGm);

            inQA1.FreeTensor(curL1);

            // 3. Advance S_in to final S_{c+1} for next chunk in super-block
            if (i + 1 < blk_sz) {
                if (blk == 0) {
                    // Block 0 states were already finalized in Phase 1
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
                    Q4WyCopyGm128ToL1Nz(sInL1, sAllG, s_next_off);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
                } else {
                    // Interior block b>0: S_out = S_blk_prev @ P_loc[c] + S_loc[c]
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
                    Q4WyMmad128<false, false, true, true, true, false>(
                        sBlkPrevL1, pLocL1, sLocL1, eye64L1,
                        sInL1, sAllG, s_next_off, yOutG, 0,
                        inQA2, inQB2, outQCO1,
                        mp64x128x64, mp64x128x128_acc, fpL1, fpGm);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
                }
            }
        }
    }
}
