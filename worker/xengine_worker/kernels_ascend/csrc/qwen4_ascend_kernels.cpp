// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Custom Ascend C (__aicore__) kernels for Qwen4-35B-A3B (`qwen4_moe`) on Ascend 910C:
// - 4-stream Hyper-Connections (GroupedGemmaRMSNorm, HC down/up/combine+norm, ungrouped MTP norm)
// - Per-Layer Embedding (16-head n-gram lookup, signed-sqrt sigmoid gate, dilated k=4 d=3 conv1d)
// - GatedDeltaNet (causal conv1d, UB-resident FP32 128x128 delta recurrence + RMSNorm*sigmoid(z),
//   plus prefill L2-norm/decay prep & gated output norm for CANN npu_chunk_gated_delta_rule)
// - Qwen Sparse Attention (fused Q/K/idx_q GemmaRMSNorm + partial NeoX RoPE(64) + KV scatter,
//   Block-4 idx_k compress, paged Block-4 ReLU indexer score, paged GQA + Split-K with dense &
//   Block-4 sparse + fused sigmoid(gate) epilogue)
// - MoE Router (FP32 softmax + deterministic Top-8 renorm + shared expert gate/SwiGLU)
// - Speculative MTP-3 state rollback (30 GDN + 10 QSA + PLE) & MTP stream fusion / idx_k_tail copy
//
// Design invariants:
// - 192 KB UB static arena via 32B-aligned UbAlloc (working set <= 152 KB)
// - Zero PipeBarrier<PIPE_ALL>: explicit PIPE_V and MTE2/MTE3/V/S HardEvent sync
// - Exact FP32 internal math with RoundMode::CAST_RINT at HF/SM120 BF16 rounding points

#include "kernel_operator.h"

namespace {

constexpr int32_t Q4_H = 2048;
constexpr int32_t Q4_HC_STREAMS = 4;
constexpr int32_t Q4_HC_HIDDEN = 8192;
constexpr int32_t Q4_HC_LOW = 256;
constexpr int32_t Q4_QSA_D = 256;
constexpr int32_t Q4_IDX_D = 128;
constexpr int32_t Q4_GDN_D = 128;
constexpr int32_t Q4_GDN_DELTA_STRIDE = 264;  // 32B-aligned: [0..127]=k, [128..255]=delta, [256]=decay_eff
constexpr int32_t Q4_PAGE_TOK = 16;
constexpr int32_t Q4_MAX_NQ = 16;
constexpr int32_t Q4_SCORE_STRIDE = 32;  // [0..15] scores, [16] m_old - m_new, [17..31] pad
constexpr int32_t Q4_REDUCE_STRIDE = 64; // 16 tokens * 4 partial sums (256 / 64 = 4)

template <AscendC::HardEvent E>
__aicore__ inline void Q4SetFlagSlot(int32_t slot)
{
    if (slot == 0) {
        AscendC::SetFlag<E>(EVENT_ID0);
    } else {
        AscendC::SetFlag<E>(EVENT_ID1);
    }
}

template <AscendC::HardEvent E>
__aicore__ inline void Q4WaitFlagSlot(int32_t slot)
{
    if (slot == 0) {
        AscendC::WaitFlag<E>(EVENT_ID0);
    } else {
        AscendC::WaitFlag<E>(EVENT_ID1);
    }
}

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> Q4UbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

// Full-FP32 (24-bit) vector 1/sqrt(x): Sqrt + Reciprocal + 1 Newton-Raphson step.
// Ascend 910B hardware Reciprocal is ~14-bit; 1 NR step achieves 0-ULP parity with scalar 1/sqrt.
__aicore__ inline void VecRsqrtExact(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& sBuf,
    AscendC::LocalTensor<float>& tmp,
    int32_t count)
{
    AscendC::Sqrt(sBuf, src, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Reciprocal(dst, sBuf, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmp, sBuf, dst, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmp, tmp, -1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp, tmp, 2.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(dst, dst, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Vector sigmoid: dst = 1 / (1 + exp(-src)). Clobbers tmp (may alias dst).
__aicore__ inline void VecSigmoid(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& tmp,
    int32_t count)
{
    AscendC::Muls(tmp, src, -1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp, tmp, 1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Reciprocal(dst, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Vector SiLU: dst = src * sigmoid(src). Requires tmp != src.
__aicore__ inline void VecSilu(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& tmp,
    int32_t count)
{
    VecSigmoid(tmp, src, tmp, count);
    AscendC::Mul(dst, src, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// In-place NeoX half-split partial RoPE on [0..63] of a vector x[0..D-1] (FP32 in UB).
// cs[0..31] = cos, cs[32..63] = sin (pre-rounded to BF16 values stored as FP32).
__aicore__ inline void ApplyNeoxRope64Inplace(
    AscendC::LocalTensor<float>& x,
    AscendC::LocalTensor<float>& cs,
    AscendC::LocalTensor<float>& t0,
    AscendC::LocalTensor<float>& t1,
    AscendC::LocalTensor<float>& t2,
    AscendC::LocalTensor<float>& t3)
{
    // x0 = x[0..31], x1 = x[32..63], c = cs[0..31], s = cs[32..63]
    // out0 = x0 * c - x1 * s, out1 = x1 * c + x0 * s
    AscendC::Mul(t0, x[0], cs[0], 32);
    AscendC::Mul(t1, x[32], cs[32], 32);
    AscendC::Mul(t2, x[32], cs[0], 32);
    AscendC::Mul(t3, x[0], cs[32], 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(t1, t1, -1.0f, 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(x[0], t0, t1, 32);
    AscendC::Add(x[32], t2, t3, 32);
    AscendC::PipeBarrier<PIPE_V>();
}

// GemmaRMSNorm on a single vector of length D (multiple of 64) in UB:
// y = bf16(x * rsqrt(mean(x^2) + eps) * w1p) where w1p already holds (1 + w).
__aicore__ inline void GemmaRmsNormVec(
    AscendC::LocalTensor<float>& x,
    AscendC::LocalTensor<float>& w1p,
    AscendC::LocalTensor<float>& sq,
    AscendC::LocalTensor<float>& red,
    int32_t D,
    float eps)
{
    int32_t n_rep = D / 64;
    AscendC::Mul(sq, x, x, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(red, sq, 64, n_rep, 1, 1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    float s = 0.0f;
    for (int32_t i = 0; i < n_rep; ++i) {
        s += red.GetValue(i);
    }
    float rrms = 1.0f / sqrt(s * (1.0f / static_cast<float>(D)) + eps);
    AscendC::Muls(x, x, rrms, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(x, x, w1p, D);
    AscendC::PipeBarrier<PIPE_V>();
}

// Process a tile of n_tok (<= 16) KV tokens (D = 256) for Hq <= 8 heads in online softmax.
// Assumes qFp32 is ALREADY scaled by sm_scale = 256^-0.5.
__aicore__ inline void ProcessQsaKvTile(
    int32_t n_tok,
    int32_t Hq,
    AscendC::LocalTensor<bfloat16_t>& kBf16,
    AscendC::LocalTensor<bfloat16_t>& vBf16,
    AscendC::LocalTensor<float>& kFp32,
    AscendC::LocalTensor<float>& vFp32,
    AscendC::LocalTensor<float>& qFp32,
    AscendC::LocalTensor<float>& oFp32,
    AscendC::LocalTensor<float>& prodFp32,
    AscendC::LocalTensor<float>& partFp32,
    AscendC::LocalTensor<float>& scoresFp32,
    AscendC::LocalTensor<float>& probsFp32,
    float* m_acc,
    float* l_acc)
{
    if (n_tok <= 0) {
        return;
    }
    int32_t n_elems = n_tok * Q4_QSA_D;
    AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, n_elems);
    AscendC::Cast(vFp32, vBf16, AscendC::RoundMode::CAST_NONE, n_elems);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::BinaryRepeatParams repRowBcast{1, 1, 1, 32, 32, 0};
    for (int32_t h = 0; h < Hq; ++h) {
        auto qh = qFp32[h * Q4_QSA_D];
        AscendC::Mul(prodFp32[0],   kFp32[0],   qh[0],   64, n_tok, repRowBcast);
        AscendC::Mul(prodFp32[64],  kFp32[64],  qh[64],  64, n_tok, repRowBcast);
        AscendC::Mul(prodFp32[128], kFp32[128], qh[128], 64, n_tok, repRowBcast);
        AscendC::Mul(prodFp32[192], kFp32[192], qh[192], 64, n_tok, repRowBcast);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(
            partFp32[h * Q4_REDUCE_STRIDE], prodFp32, 64, n_tok * 4, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float m_new_arr[Q4_MAX_NQ];
    float m_old_arr[Q4_MAX_NQ];
    for (int32_t h = 0; h < Hq; ++h) {
        int32_t p_base = h * Q4_REDUCE_STRIDE;
        int32_t s_base = h * Q4_SCORE_STRIDE;
        float tile_max = -1.0e30f;
        for (int32_t t = 0; t < n_tok; ++t) {
            int32_t tb = p_base + t * 4;
            float s = partFp32.GetValue(tb + 0) + partFp32.GetValue(tb + 1)
                    + partFp32.GetValue(tb + 2) + partFp32.GetValue(tb + 3);
            scoresFp32.SetValue(s_base + t, s);
            if (s > tile_max) {
                tile_max = s;
            }
        }
        float m_old = m_acc[h];
        float m_new = (tile_max > m_old) ? tile_max : m_old;
        m_old_arr[h] = m_old;
        m_new_arr[h] = m_new;
        for (int32_t t = 0; t < n_tok; ++t) {
            scoresFp32.SetValue(s_base + t, scoresFp32.GetValue(s_base + t) - m_new);
        }
        for (int32_t t = n_tok; t < Q4_PAGE_TOK; ++t) {
            scoresFp32.SetValue(s_base + t, -80.0f);
        }
        scoresFp32.SetValue(s_base + 16, (m_old > -1.0e29f) ? (m_old - m_new) : -80.0f);
        for (int32_t t = 17; t < Q4_SCORE_STRIDE; ++t) {
            scoresFp32.SetValue(s_base + t, -80.0f);
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    AscendC::Exp(probsFp32, scoresFp32, Hq * Q4_SCORE_STRIDE);

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    for (int32_t h = 0; h < Hq; ++h) {
        float alpha = (m_old_arr[h] > -1.0e29f) ? probsFp32.GetValue(h * Q4_SCORE_STRIDE + 16) : 0.0f;
        if (m_old_arr[h] > -1.0e29f && alpha != 1.0f) {
            AscendC::Muls(oFp32[h * Q4_QSA_D], oFp32[h * Q4_QSA_D], alpha, Q4_QSA_D);
        }
        l_acc[h] = l_acc[h] * alpha;
        m_acc[h] = m_new_arr[h];
    }
    AscendC::PipeBarrier<PIPE_V>();

    for (int32_t t = 0; t < n_tok; ++t) {
        auto vt = vFp32[t * Q4_QSA_D];
        for (int32_t h = 0; h < Hq; ++h) {
            float p = probsFp32.GetValue(h * Q4_SCORE_STRIDE + t);
            l_acc[h] += p;
            AscendC::Axpy(oFp32[h * Q4_QSA_D], vt, p, Q4_QSA_D);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Helper: binary search qslBuf[0..num_seqs] for sequence s with qsl[s] <= tok < qsl[s+1].
// Skips empty sequences (qsl[s] == qsl[s+1]) cleanly.
__aicore__ inline int32_t Q4FindSeqForTok(
    AscendC::LocalTensor<int32_t>& qslBuf, int32_t num_seqs, int32_t tok)
{
    int32_t lo = 0;
    int32_t hi = num_seqs - 1;
    while (lo < hi) {
        int32_t mid = (lo + hi + 1) >> 1;
        if (qslBuf.GetValue(mid) <= tok) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

} // namespace

// ============================================================================
// 1. Grouped GemmaRMSNorm: x [T, 4, H], w [4*H] -> out [T, 4, H] (H=2048 or 2560)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_grouped_gemma_rmsnorm(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * Q4_HC_STREAMS;
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);
    uint32_t off = 0;
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto wFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto xBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto xFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto sqFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto red = Q4UbAlloc<float>(ub, 64, off);

    AscendC::GlobalTensor<bfloat16_t> xG, wG, outG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    int32_t loaded_b = -1;
    for (int32_t idx = bid; idx < total; idx += nblocks) {
        int32_t b = idx & 3;
        int64_t row_off = static_cast<int64_t>(idx) * hidden_size;
        const bool load_w = (b != loaded_b);
        if (load_w) {
            AscendC::DataCopy(wBf16, wG[static_cast<int64_t>(b) * hidden_size], hidden_size);
            loaded_b = b;
        }
        AscendC::DataCopy(xBf16, xG[row_off], hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        if (load_w) {
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        }
        AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        if (load_w) {
            AscendC::Adds(wFp32, wFp32, 1.0f, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
        }
        GemmaRmsNormVec(xFp32, wFp32, sqFp32, red, hidden_size, eps);
        AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[row_off], outBf16, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 2. Ungrouped GemmaRMSNorm: x [T, D], w [D] -> out [T, D] (D = 2048, 2560, 8192, or 10240)
//    Reuses a single BF16 IO buffer (`ioBf16`) across w/x/out so D=10240 fits in 141 KB UB
//    (<= 148 KB arena, leaving 44 KB headroom on 192 KB Atlas A2/A3 UB).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_ungrouped_gemma_rmsnorm(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t D,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 148 * 1024);
    uint32_t off = 0;
    auto ioBf16 = Q4UbAlloc<bfloat16_t>(ub, D, off);
    auto wFp32 = Q4UbAlloc<float>(ub, D, off);
    auto xFp32 = Q4UbAlloc<float>(ub, D, off);
    auto sqFp32 = Q4UbAlloc<float>(ub, D, off);
    auto red = Q4UbAlloc<float>(ub, 256, off);

    AscendC::GlobalTensor<bfloat16_t> xG, wG, outG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::DataCopy(ioBf16, wG, D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(wFp32, ioBf16, AscendC::RoundMode::CAST_NONE, D);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::Adds(wFp32, wFp32, 1.0f, D);
    AscendC::PipeBarrier<PIPE_V>();

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * D;
        AscendC::DataCopy(ioBf16, xG[row_off], D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::Cast(xFp32, ioBf16, AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        GemmaRmsNormVec(xFp32, wFp32, sqFp32, red, D, eps);
        AscendC::Cast(ioBf16, xFp32, AscendC::RoundMode::CAST_RINT, D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[row_off], ioBf16, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 3. HC Down Activation: down_inj [T, stride] -> low [T, hc_low], optional inj [T, 4]
//    low = bf16(silu(float(bf16(x * 0.25))))
//    inj = bf16(2.0 * sigmoid(x * 0.25))
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_hc_down_act(
    GM_ADDR down_inj_gm,
    GM_ADDR low_out_gm,
    GM_ADDR inj_out_gm,
    int32_t num_rows,
    int32_t stride,
    int32_t hc_low)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;
    const bool has_inj = (inj_out_gm != nullptr && stride >= hc_low + Q4_HC_STREAMS);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;
    auto inBf16 = Q4UbAlloc<bfloat16_t>(ub, hc_low + 16, off);
    auto lowBf16 = Q4UbAlloc<bfloat16_t>(ub, hc_low, off);
    auto lowFp32 = Q4UbAlloc<float>(ub, hc_low, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, hc_low, off);
    auto injBf16 = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto injFp32 = Q4UbAlloc<float>(ub, 16, off);
    auto injTmp = Q4UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> inG, lowG, injG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(down_inj_gm));
    lowG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(low_out_gm));
    if (has_inj) {
        injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_out_gm));
    }

    const int32_t read_elems = has_inj ? (hc_low + Q4_HC_STREAMS) : hc_low;
    AscendC::DataCopyExtParams inCp{1, static_cast<uint32_t>(read_elems * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> bf16Pad{false, 0, 0, 0};
    AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopyPad(inBf16, inG[static_cast<int64_t>(r) * stride], inCp, bf16Pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(lowFp32, inBf16[0], AscendC::RoundMode::CAST_NONE, hc_low);
        AscendC::PipeBarrier<PIPE_V>();
        // BF16 * 0.25f is an exact exponent shift (-2) with unchanged mantissa.
        AscendC::Muls(lowFp32, lowFp32, 0.25f, hc_low);
        AscendC::PipeBarrier<PIPE_V>();
        VecSilu(lowFp32, lowFp32, tmpFp32, hc_low);
        AscendC::Cast(lowBf16, lowFp32, AscendC::RoundMode::CAST_RINT, hc_low);

        if (has_inj) {
            AscendC::Cast(injFp32, inBf16[hc_low], AscendC::RoundMode::CAST_NONE, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(injFp32, injFp32, 0.25f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            VecSigmoid(injFp32, injFp32, injTmp, 8);
            AscendC::Muls(injFp32, injFp32, 2.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(injBf16, injFp32, AscendC::RoundMode::CAST_RINT, 8);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(lowG[static_cast<int64_t>(r) * hc_low], lowBf16, hc_low);
        if (has_inj) {
            AscendC::DataCopyPad(injG[static_cast<int64_t>(r) * Q4_HC_STREAMS], injBf16, injCp);
        }
        if (r + nblocks < num_rows) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ============================================================================
// 4. HC Up Mix Mean: up [T, 4, H], h_norm [T, 4, H] -> mixed [T, H]
//    mixed = bf16(0.25 * sum_{b=0..3} sigmoid(up[b]) * h_norm[b])
//    H/256-way H-chunk split (CHUNK=256) with 2D strided DataCopy & single 1024-elem vector pass!
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_hc_up_mix_mean(
    GM_ADDR up_gm,
    GM_ADDR h_norm_gm,
    GM_ADDR mixed_out_gm,
    int32_t num_rows,
    int32_t hidden_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t CHUNK = 256;
    const int32_t n_chunks = hidden_size / CHUNK;
    const int32_t hc_hidden = hidden_size * Q4_HC_STREAMS;
    constexpr int32_t VEC_N = Q4_HC_STREAMS * CHUNK; // 1024
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * n_chunks;
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 24 * 1024);
    uint32_t off = 0;
    auto upBf16 = Q4UbAlloc<bfloat16_t>(ub, VEC_N, off);
    auto hnBf16 = Q4UbAlloc<bfloat16_t>(ub, VEC_N, off);
    auto upFp32 = Q4UbAlloc<float>(ub, VEC_N, off);
    auto hnFp32 = Q4UbAlloc<float>(ub, VEC_N, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, VEC_N, off);
    auto prodBf16 = Q4UbAlloc<bfloat16_t>(ub, VEC_N, off);

    AscendC::GlobalTensor<bfloat16_t> upG, hnG, outG;
    upG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(up_gm));
    hnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_norm_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_out_gm));

    // Single 2D strided MTE2 burst gathers all 4 streams of [CHUNK] contiguously into UB.
    AscendC::DataCopyParams cp2d{
        Q4_HC_STREAMS,
        static_cast<uint16_t>(CHUNK >> 4),
        static_cast<uint16_t>((hidden_size - CHUNK) >> 4),
        0u};

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t r = task / n_chunks;
        int32_t c_off = (task % n_chunks) * CHUNK;
        int64_t h8_off = static_cast<int64_t>(r) * hc_hidden + c_off;

        AscendC::DataCopy(upBf16, upG[h8_off], cp2d);
        AscendC::DataCopy(hnBf16, hnG[h8_off], cp2d);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(upFp32, upBf16, AscendC::RoundMode::CAST_NONE, VEC_N);
        AscendC::Cast(hnFp32, hnBf16, AscendC::RoundMode::CAST_NONE, VEC_N);
        AscendC::PipeBarrier<PIPE_V>();
        VecSigmoid(upFp32, upFp32, tmpFp32, VEC_N);
        // Preserve exact HF BF16 rounding of sigmoid and stream product (0-ULP parity).
        AscendC::Cast(prodBf16, upFp32, AscendC::RoundMode::CAST_RINT, VEC_N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(upFp32, prodBf16, AscendC::RoundMode::CAST_NONE, VEC_N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(upFp32, upFp32, hnFp32, VEC_N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(prodBf16, upFp32, AscendC::RoundMode::CAST_RINT, VEC_N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(upFp32, prodBf16, AscendC::RoundMode::CAST_NONE, VEC_N);
        AscendC::PipeBarrier<PIPE_V>();
        // Reduce 4 streams -> 1 chunk via 2-step tree Add (512 -> 256)
        AscendC::Add(upFp32[0], upFp32[0], upFp32[2 * CHUNK], 2 * CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(upFp32[0], upFp32[0], upFp32[CHUNK], CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(upFp32[0], upFp32[0], 0.25f, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(prodBf16, upFp32[0], AscendC::RoundMode::CAST_RINT, CHUNK);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[static_cast<int64_t>(r) * hidden_size + c_off], prodBf16, CHUNK);
        if (task + nblocks < total) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
}

// ============================================================================
// 5. Fused HC Combine + Optional Next GroupedGemmaRMSNorm
//    hyper[r, b] = bf16(hyper[r, b] + sub_out[r] * inj[r, b])
//    If next_w_gm != nullptr: next_h_norm[r, b] = GemmaRMSNorm(bf16(hyper[r, b]), next_w[b])
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_hc_combine_and_rmsnorm(
    GM_ADDR hyper_gm,
    GM_ADDR sub_out_gm,
    GM_ADDR inj_gm,
    GM_ADDR next_w_gm,
    GM_ADDR next_h_norm_gm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * Q4_HC_STREAMS;
    if (bid >= total) return;
    const bool do_norm = (next_w_gm != nullptr && next_h_norm_gm != nullptr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 72 * 1024);
    uint32_t off = 0;
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto wFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto hBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto sBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto hFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto sFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto injBf16 = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto injFp32 = Q4UbAlloc<float>(ub, 16, off);
    auto red = Q4UbAlloc<float>(ub, 64, off);

    AscendC::GlobalTensor<bfloat16_t> hG, sG, injG, wG, nhG;
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
    sG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sub_out_gm));
    injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_gm));
    if (do_norm) {
        wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_w_gm));
        nhG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_h_norm_gm));
    }

    AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> bf16Pad{false, 0, 0, 0};

    int32_t loaded_b = -1;
    for (int32_t idx = bid; idx < total; idx += nblocks) {
        int32_t r = idx >> 2;
        int32_t b = idx & 3;
        int64_t h_off = static_cast<int64_t>(idx) * hidden_size;
        int64_t s_off = static_cast<int64_t>(r) * hidden_size;
        const bool load_w = do_norm && (b != loaded_b);
        if (load_w) {
            AscendC::DataCopy(wBf16, wG[static_cast<int64_t>(b) * hidden_size], hidden_size);
            loaded_b = b;
        }

        AscendC::DataCopy(hBf16, hG[h_off], hidden_size);
        AscendC::DataCopy(sBf16, sG[s_off], hidden_size);
        AscendC::DataCopyPad(injBf16, injG[static_cast<int64_t>(r) * Q4_HC_STREAMS], injCp, bf16Pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::Cast(injFp32, injBf16, AscendC::RoundMode::CAST_NONE, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        if (load_w) {
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        }
        AscendC::Cast(hFp32, hBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::Cast(sFp32, sBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float inj_val = injFp32.GetValue(b);
        AscendC::PipeBarrier<PIPE_V>();
        if (load_w) {
            AscendC::Adds(wFp32, wFp32, 1.0f, hidden_size);
        }

        AscendC::Axpy(hFp32, sFp32, inj_val, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, hFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(hG[h_off], outBf16, hidden_size);

        if (do_norm) {
            // Mandatory post-combine BF16 rounding before next GroupedGemmaRMSNorm!
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Cast(hFp32, outBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            GemmaRmsNormVec(hFp32, wFp32, sFp32, red, hidden_size, eps);
            AscendC::Cast(outBf16, hFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(nhG[h_off], outBf16, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 5b. Prefill-Only 0-ULP Bit-Exact High-Bandwidth HC Vector Kernels (T >= 64)
//     Keep T < 64 decode/verify on the unchanged kernels above; for prefill,
//     use 2-slot ping-pong double buffering, full-row 20 KB DMA, 8-row batched
//     2D DataCopyPad, and split hOut/nhOut stores (zero false MTE3_V stall).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_grouped_gemma_rmsnorm_prefill(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * Q4_HC_STREAMS;
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);
    uint32_t off = 0;
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto wFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto xBf16_0 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto xBf16_1 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto outBf16_0 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto outBf16_1 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto xFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto sqFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto red = Q4UbAlloc<float>(ub, 64, off);

    AscendC::GlobalTensor<bfloat16_t> xG, wG, outG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    const int32_t n_iters = (total - 1 - bid) / nblocks + 1;
    const bool const_stream = ((nblocks & 3) == 0);
    int32_t loaded_b = -1;
    if (const_stream) {
        int32_t b0 = bid & 3;
        AscendC::DataCopy(wBf16, wG[static_cast<int64_t>(b0) * hidden_size], hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wFp32, wFp32, 1.0f, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        loaded_b = b0;
    }

    int64_t row_off0 = static_cast<int64_t>(bid) * hidden_size;
    AscendC::DataCopy(xBf16_0, xG[row_off0], hidden_size);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    for (int32_t iter = 0; iter < n_iters; ++iter) {
        int32_t idx = bid + iter * nblocks;
        int32_t b = idx & 3;
        int64_t row_off = static_cast<int64_t>(idx) * hidden_size;
        const int32_t cur = iter & 1;

        if (!const_stream && b != loaded_b) {
            AscendC::DataCopy(wBf16, wG[static_cast<int64_t>(b) * hidden_size], hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(wFp32, wFp32, 1.0f, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            loaded_b = b;
        }

        if (iter + 1 < n_iters) {
            int64_t nxt_off = static_cast<int64_t>(bid + (iter + 1) * nblocks) * hidden_size;
            if (cur == 0) {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                AscendC::DataCopy(xBf16_1, xG[nxt_off], hidden_size);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                AscendC::DataCopy(xBf16_0, xG[nxt_off], hidden_size);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        if (cur == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(xFp32, xBf16_0, AscendC::RoundMode::CAST_NONE, hidden_size);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(xFp32, xBf16_1, AscendC::RoundMode::CAST_NONE, hidden_size);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        GemmaRmsNormVec(xFp32, wFp32, sqFp32, red, hidden_size, eps);

        if (cur == 0) {
            if (iter >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
            AscendC::Cast(outBf16_0, xFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outG[row_off], outBf16_0, hidden_size);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        } else {
            if (iter >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
            AscendC::Cast(outBf16_1, xFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(outG[row_off], outBf16_1, hidden_size);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }
}

extern "C" __global__ __aicore__ void qwen4_hc_down_act_prefill(
    GM_ADDR down_inj_gm,
    GM_ADDR low_out_gm,
    GM_ADDR inj_out_gm,
    int32_t num_rows,
    int32_t stride,
    int32_t hc_low)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t BATCH = 8;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total_chunks = (num_rows + BATCH - 1) / BATCH;
    if (bid >= total_chunks) return;
    const bool has_inj = (inj_out_gm != nullptr && stride >= hc_low + Q4_HC_STREAMS);
    const int32_t read_elems = has_inj ? (hc_low + Q4_HC_STREAMS) : hc_low;
    const int32_t in_stride_al = (read_elems + 15) & ~15;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto inBf16_0 = Q4UbAlloc<bfloat16_t>(ub, BATCH * in_stride_al, off);
    auto inBf16_1 = Q4UbAlloc<bfloat16_t>(ub, BATCH * in_stride_al, off);
    auto lowBf16_0 = Q4UbAlloc<bfloat16_t>(ub, BATCH * hc_low, off);
    auto lowBf16_1 = Q4UbAlloc<bfloat16_t>(ub, BATCH * hc_low, off);
    auto injBf16_0 = Q4UbAlloc<bfloat16_t>(ub, BATCH * 16, off);
    auto injBf16_1 = Q4UbAlloc<bfloat16_t>(ub, BATCH * 16, off);
    auto lowFp32 = Q4UbAlloc<float>(ub, BATCH * hc_low, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, BATCH * hc_low, off);
    auto injFp32 = Q4UbAlloc<float>(ub, BATCH * 16, off);
    auto injTmp = Q4UbAlloc<float>(ub, BATCH * 16, off);

    AscendC::GlobalTensor<bfloat16_t> inG, lowG, injG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(down_inj_gm));
    lowG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(low_out_gm));
    if (has_inj) {
        injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_out_gm));
    }

    AscendC::DataCopyPadExtParams<bfloat16_t> bf16Pad{false, 0, 0, 0};
    const uint32_t src_gap_bytes = static_cast<uint32_t>((stride - read_elems) * 2);
    const int32_t n_iters = (total_chunks - 1 - bid) / nblocks + 1;

    {
        int32_t r0_init = bid * BATCH;
        int32_t cnt_init = num_rows - r0_init;
        if (cnt_init > BATCH) cnt_init = BATCH;
        AscendC::DataCopyExtParams inCp0{
            static_cast<uint16_t>(cnt_init),
            static_cast<uint32_t>(read_elems * 2),
            src_gap_bytes,
            0u,
            0u};
        AscendC::DataCopyPad(inBf16_0, inG[static_cast<int64_t>(r0_init) * stride], inCp0, bf16Pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    for (int32_t iter = 0; iter < n_iters; ++iter) {
        int32_t chunk = bid + iter * nblocks;
        int32_t r0 = chunk * BATCH;
        int32_t cnt = num_rows - r0;
        if (cnt > BATCH) cnt = BATCH;
        const int32_t cur = iter & 1;
        const int32_t n_low = cnt * hc_low;

        if (iter + 1 < n_iters) {
            int32_t nxt_r0 = (bid + (iter + 1) * nblocks) * BATCH;
            int32_t nxt_cnt = num_rows - nxt_r0;
            if (nxt_cnt > BATCH) nxt_cnt = BATCH;
            AscendC::DataCopyExtParams nxtCp{
                static_cast<uint16_t>(nxt_cnt),
                static_cast<uint32_t>(read_elems * 2),
                src_gap_bytes,
                0u,
                0u};
            if (cur == 0) {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                AscendC::DataCopyPad(
                    inBf16_1, inG[static_cast<int64_t>(nxt_r0) * stride], nxtCp, bf16Pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                AscendC::DataCopyPad(
                    inBf16_0, inG[static_cast<int64_t>(nxt_r0) * stride], nxtCp, bf16Pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        if (cur == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            for (int32_t j = 0; j < cnt; ++j) {
                AscendC::Cast(
                    lowFp32[j * hc_low],
                    inBf16_0[j * in_stride_al],
                    AscendC::RoundMode::CAST_NONE,
                    hc_low);
                if (has_inj) {
                    AscendC::Cast(
                        injFp32[j * 16],
                        inBf16_0[j * in_stride_al + hc_low],
                        AscendC::RoundMode::CAST_NONE,
                        8);
                }
            }
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            for (int32_t j = 0; j < cnt; ++j) {
                AscendC::Cast(
                    lowFp32[j * hc_low],
                    inBf16_1[j * in_stride_al],
                    AscendC::RoundMode::CAST_NONE,
                    hc_low);
                if (has_inj) {
                    AscendC::Cast(
                        injFp32[j * 16],
                        inBf16_1[j * in_stride_al + hc_low],
                        AscendC::RoundMode::CAST_NONE,
                        8);
                }
            }
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
        }

        AscendC::PipeBarrier<PIPE_V>();
        // BF16 * 0.25f is an exact exponent shift (-2) with unchanged mantissa.
        AscendC::Muls(lowFp32, lowFp32, 0.25f, n_low);
        AscendC::PipeBarrier<PIPE_V>();
        VecSilu(lowFp32, lowFp32, tmpFp32, n_low);
        if (iter >= 2) {
            if (cur == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        auto& lowOut = (cur == 0) ? lowBf16_0 : lowBf16_1;
        auto& injOut = (cur == 0) ? injBf16_0 : injBf16_1;
        AscendC::Cast(lowOut, lowFp32, AscendC::RoundMode::CAST_RINT, n_low);

        if (has_inj) {
            const int32_t n_inj = cnt * 16;
            AscendC::Muls(injFp32, injFp32, 0.25f, n_inj);
            AscendC::PipeBarrier<PIPE_V>();
            VecSigmoid(injFp32, injFp32, injTmp, n_inj);
            AscendC::Muls(injFp32, injFp32, 2.0f, n_inj);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(injOut, injFp32, AscendC::RoundMode::CAST_RINT, n_inj);
        }

        AscendC::DataCopyExtParams injCp{static_cast<uint16_t>(cnt), 8u, 0u, 0u, 0u};
        if (cur == 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(lowG[static_cast<int64_t>(r0) * hc_low], lowBf16_0, n_low);
            if (has_inj) {
                AscendC::DataCopyPad(injG[static_cast<int64_t>(r0) * Q4_HC_STREAMS], injBf16_0, injCp);
            }
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(lowG[static_cast<int64_t>(r0) * hc_low], lowBf16_1, n_low);
            if (has_inj) {
                AscendC::DataCopyPad(injG[static_cast<int64_t>(r0) * Q4_HC_STREAMS], injBf16_1, injCp);
            }
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }
}

extern "C" __global__ __aicore__ void qwen4_hc_up_mix_mean_prefill(
    GM_ADDR up_gm,
    GM_ADDR h_norm_gm,
    GM_ADDR mixed_out_gm,
    int32_t num_rows,
    int32_t hidden_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t total_tasks = num_rows * 2;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total_tasks) return;

    const int32_t hc_hidden = hidden_size * Q4_HC_STREAMS;
    const int32_t half_h = hidden_size >> 1;
    const int32_t vec_h = Q4_HC_STREAMS * half_h;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 108 * 1024);
    uint32_t off = 0;
    auto upBf16_0 = Q4UbAlloc<bfloat16_t>(ub, vec_h, off);
    auto upBf16_1 = Q4UbAlloc<bfloat16_t>(ub, vec_h, off);
    auto hnBf16_0 = Q4UbAlloc<bfloat16_t>(ub, vec_h, off);
    auto hnBf16_1 = Q4UbAlloc<bfloat16_t>(ub, vec_h, off);
    auto outBf16_0 = Q4UbAlloc<bfloat16_t>(ub, half_h, off);
    auto outBf16_1 = Q4UbAlloc<bfloat16_t>(ub, half_h, off);
    auto upFp32 = Q4UbAlloc<float>(ub, vec_h, off);
    auto hnFp32 = Q4UbAlloc<float>(ub, vec_h, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, vec_h, off);
    auto prodBf16 = tmpFp32.ReinterpretCast<bfloat16_t>();

    AscendC::GlobalTensor<bfloat16_t> upG, hnG, outG;
    upG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(up_gm));
    hnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_norm_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_out_gm));

    // Single 2D strided MTE2 burst gathers all 4 streams of half_h contiguously into UB.
    AscendC::DataCopyParams cp2d{
        Q4_HC_STREAMS,
        static_cast<uint16_t>(half_h >> 4),
        static_cast<uint16_t>(half_h >> 4),
        0u};

    const int32_t n_iters = (total_tasks - 1 - bid) / nblocks + 1;
    {
        int32_t r0 = bid >> 1;
        int32_t c_off0 = (bid & 1) * half_h;
        int64_t h8_off0 = static_cast<int64_t>(r0) * hc_hidden + c_off0;
        AscendC::DataCopy(upBf16_0, upG[h8_off0], cp2d);
        AscendC::DataCopy(hnBf16_0, hnG[h8_off0], cp2d);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    for (int32_t iter = 0; iter < n_iters; ++iter) {
        int32_t task = bid + iter * nblocks;
        int32_t r = task >> 1;
        int32_t c_off = (task & 1) * half_h;
        const int32_t cur = iter & 1;

        if (iter + 1 < n_iters) {
            int32_t nxt_task = bid + (iter + 1) * nblocks;
            int32_t nxt_r = nxt_task >> 1;
            int32_t nxt_c = (nxt_task & 1) * half_h;
            int64_t nxt_h8 = static_cast<int64_t>(nxt_r) * hc_hidden + nxt_c;
            if (cur == 0) {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                AscendC::DataCopy(upBf16_1, upG[nxt_h8], cp2d);
                AscendC::DataCopy(hnBf16_1, hnG[nxt_h8], cp2d);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                AscendC::DataCopy(upBf16_0, upG[nxt_h8], cp2d);
                AscendC::DataCopy(hnBf16_0, hnG[nxt_h8], cp2d);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        if (cur == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(upFp32, upBf16_0, AscendC::RoundMode::CAST_NONE, vec_h);
            AscendC::Cast(hnFp32, hnBf16_0, AscendC::RoundMode::CAST_NONE, vec_h);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(upFp32, upBf16_1, AscendC::RoundMode::CAST_NONE, vec_h);
            AscendC::Cast(hnFp32, hnBf16_1, AscendC::RoundMode::CAST_NONE, vec_h);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
        }

        AscendC::PipeBarrier<PIPE_V>();
        VecSigmoid(upFp32, upFp32, tmpFp32, vec_h);
        // Preserve exact HF BF16 rounding of sigmoid and stream product (0-ULP parity).
        AscendC::Cast(prodBf16, upFp32, AscendC::RoundMode::CAST_RINT, vec_h);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(upFp32, prodBf16, AscendC::RoundMode::CAST_NONE, vec_h);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(upFp32, upFp32, hnFp32, vec_h);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(prodBf16, upFp32, AscendC::RoundMode::CAST_RINT, vec_h);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(upFp32, prodBf16, AscendC::RoundMode::CAST_NONE, vec_h);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(upFp32[0], upFp32[0], upFp32[2 * half_h], 2 * half_h);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(upFp32[0], upFp32[0], upFp32[half_h], half_h);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(upFp32[0], upFp32[0], 0.25f, half_h);
        AscendC::PipeBarrier<PIPE_V>();

        if (iter >= 2) {
            if (cur == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        auto& outCur = (cur == 0) ? outBf16_0 : outBf16_1;
        AscendC::Cast(outCur, upFp32[0], AscendC::RoundMode::CAST_RINT, half_h);

        if (cur == 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outG[static_cast<int64_t>(r) * hidden_size + c_off], outBf16_0, half_h);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(outG[static_cast<int64_t>(r) * hidden_size + c_off], outBf16_1, half_h);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }
}

// 4-stream row-owned double-buffered HC combine + optional GroupedGemmaRMSNorm (0-ULP bit-exact).
// Loads sub_out and inj once per row (4x fewer GM reads), uses 16-20 KB contiguous 4-stream DMA
// bursts for hyper/next_h_norm, and batches all 4 streams' RMSNorm reductions into a single V_S.
extern "C" __global__ __aicore__ void qwen4_hc_combine_and_rmsnorm_prefill(
    GM_ADDR hyper_gm,
    GM_ADDR sub_out_gm,
    GM_ADDR inj_gm,
    GM_ADDR next_w_gm,
    GM_ADDR next_h_norm_gm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;
    const bool do_norm = (next_w_gm != nullptr && next_h_norm_gm != nullptr);
    const int32_t hc_hidden = hidden_size * Q4_HC_STREAMS;
    const int32_t n_rep = hidden_size / 64;
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 168 * 1024);
    uint32_t off = 0;
    auto hBuf0 = Q4UbAlloc<bfloat16_t>(ub, hc_hidden, off);
    auto hBuf1 = Q4UbAlloc<bfloat16_t>(ub, hc_hidden, off);
    auto sBuf0 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto sBuf1 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto injBuf0 = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto injBuf1 = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto nhOut0 = Q4UbAlloc<bfloat16_t>(ub, do_norm ? hc_hidden : 16, off);
    auto nhOut1 = Q4UbAlloc<bfloat16_t>(ub, do_norm ? hc_hidden : 16, off);
    auto wFp32 = Q4UbAlloc<float>(ub, do_norm ? hc_hidden : 8, off);
    auto sFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto hFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto sqFp32 = Q4UbAlloc<float>(ub, do_norm ? hidden_size : 8, off);
    auto injFp32 = Q4UbAlloc<float>(ub, 16, off);
    auto red = Q4UbAlloc<float>(ub, 256, off);

    AscendC::GlobalTensor<bfloat16_t> hG, sG, injG, wG, nhG;
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
    sG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sub_out_gm));
    injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_gm));
    if (do_norm) {
        wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_w_gm));
        nhG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_h_norm_gm));
        AscendC::DataCopy(hBuf0, wG[0], hc_hidden);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Cast(wFp32, hBuf0, AscendC::RoundMode::CAST_NONE, hc_hidden);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wFp32, wFp32, 1.0f, hc_hidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    }

    AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> bf16Pad{false, 0, 0, 0};
    const int32_t n_iters = (num_rows - 1 - bid) / nblocks + 1;

    {
        int64_t h_off0 = static_cast<int64_t>(bid) * hc_hidden;
        int64_t s_off0 = static_cast<int64_t>(bid) * hidden_size;
        AscendC::DataCopy(hBuf0, hG[h_off0], hc_hidden);
        AscendC::DataCopy(sBuf0, sG[s_off0], hidden_size);
        AscendC::DataCopyPad(
            injBuf0, injG[static_cast<int64_t>(bid) * Q4_HC_STREAMS], injCp, bf16Pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (int32_t iter = 0; iter < n_iters; ++iter) {
        int32_t r = bid + iter * nblocks;
        int64_t h_off = static_cast<int64_t>(r) * hc_hidden;
        const int32_t cur = iter & 1;

        if (iter + 1 < n_iters) {
            int32_t nxt_r = bid + (iter + 1) * nblocks;
            int64_t nxt_h = static_cast<int64_t>(nxt_r) * hc_hidden;
            int64_t nxt_s = static_cast<int64_t>(nxt_r) * hidden_size;
            if (cur == 0) {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
                AscendC::DataCopy(hBuf1, hG[nxt_h], hc_hidden);
                AscendC::DataCopy(sBuf1, sG[nxt_s], hidden_size);
                AscendC::DataCopyPad(
                    injBuf1, injG[static_cast<int64_t>(nxt_r) * Q4_HC_STREAMS], injCp, bf16Pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                if (iter >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                AscendC::DataCopy(hBuf0, hG[nxt_h], hc_hidden);
                AscendC::DataCopy(sBuf0, sG[nxt_s], hidden_size);
                AscendC::DataCopyPad(
                    injBuf0, injG[static_cast<int64_t>(nxt_r) * Q4_HC_STREAMS], injCp, bf16Pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        if (cur == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        auto& hBuf = (cur == 0) ? hBuf0 : hBuf1;
        auto& sBuf = (cur == 0) ? sBuf0 : sBuf1;
        auto& injBuf = (cur == 0) ? injBuf0 : injBuf1;
        auto& nhOut = (cur == 0) ? nhOut0 : nhOut1;

        AscendC::Cast(injFp32, injBuf, AscendC::RoundMode::CAST_NONE, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::Cast(sFp32, sBuf, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        float inj0 = injFp32.GetValue(0);
        float inj1 = injFp32.GetValue(1);
        float inj2 = injFp32.GetValue(2);
        float inj3 = injFp32.GetValue(3);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
            float inj_val = (b == 0) ? inj0 : ((b == 1) ? inj1 : ((b == 2) ? inj2 : inj3));
            AscendC::Cast(hFp32, hBuf[b * hidden_size], AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Axpy(hFp32, sFp32, inj_val, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(hBuf[b * hidden_size], hFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            if (do_norm) {
                // Mandatory post-combine BF16 rounding before RMSNorm (0-ULP parity).
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(
                    hFp32, hBuf[b * hidden_size], AscendC::RoundMode::CAST_NONE, hidden_size);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sqFp32, hFp32, hFp32, hidden_size);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(red[b * 64], sqFp32, 64, n_rep, 1, 1, 8);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (cur == 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(hG[h_off], hBuf0, hc_hidden);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(hG[h_off], hBuf1, hc_hidden);
            if (iter + 2 < n_iters) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }

        if (do_norm) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int32_t i = 0; i < n_rep; ++i) {
                s0 += red.GetValue(i);
                s1 += red.GetValue(64 + i);
                s2 += red.GetValue(128 + i);
                s3 += red.GetValue(192 + i);
            }
            float rrms0 = 1.0f / sqrt(s0 * inv_h + eps);
            float rrms1 = 1.0f / sqrt(s1 * inv_h + eps);
            float rrms2 = 1.0f / sqrt(s2 * inv_h + eps);
            float rrms3 = 1.0f / sqrt(s3 * inv_h + eps);

            if (iter >= 2) {
                if (cur == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
            }
            for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
                float rrms_val =
                    (b == 0) ? rrms0 : ((b == 1) ? rrms1 : ((b == 2) ? rrms2 : rrms3));
                AscendC::Cast(
                    hFp32, hBuf[b * hidden_size], AscendC::RoundMode::CAST_NONE, hidden_size);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(hFp32, hFp32, rrms_val, hidden_size);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(hFp32, hFp32, wFp32[b * hidden_size], hidden_size);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(
                    nhOut[b * hidden_size], hFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
                if (b + 1 < Q4_HC_STREAMS) {
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            if (iter + 2 < n_iters) {
                if (cur == 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
            }
            if (cur == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(nhG[h_off], nhOut0, hc_hidden);
                if (iter + 2 < n_iters) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::DataCopy(nhG[h_off], nhOut1, hc_hidden);
                if (iter + 2 < n_iters) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
            }
        } else if (iter + 2 < n_iters) {
            if (cur == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
        }
    }
}

// ============================================================================
// 6a. PLE Token History Advance (1 block per seq, updates tok_hist & snapshots
//     init_hist[s] + optional save_tok_hist[s*8 + rel] + per-tok (t0, t1, t2)!)
//     Outputs tok_triples [T, 3] (int64) so Phase 6b gathers across all 40 cores!
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_ple_hist_advance(
    GM_ADDR tokens_gm,
    GM_ADDR positions_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR tok_hist_gm,
    GM_ADDR save_tok_hist_gm,
    GM_ADDR tok_triples_gm,
    int32_t num_seqs,
    int64_t eos_id,
    int32_t is_decode,
    int32_t has_save)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_seqs) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);
    uint32_t off = 0;
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto i64Buf = Q4UbAlloc<int64_t>(ub, 16, off);
    auto triBuf = Q4UbAlloc<int64_t>(ub, 16, off);

    AscendC::GlobalTensor<int64_t> tokG, histG, saveG, triG;
    AscendC::GlobalTensor<int32_t> posG, qslG, slotG;
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tokens_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    histG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tok_hist_gm));
    triG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tok_triples_gm));
    if (has_save && save_tok_hist_gm != nullptr) {
        saveG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(save_tok_hist_gm));
    }

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cp1i64{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i64{1, 16u, 0, 0, 0};
    AscendC::DataCopyExtParams cp3i64{1, 24u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    for (int32_t s = bid; s < num_seqs; s += nblocks) {
        int32_t q0 = s;
        int32_t q1 = s + 1;
        if (!is_decode) {
            AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            q0 = i32Buf.GetValue(0);
            q1 = i32Buf.GetValue(1);
        }
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        AscendC::DataCopyPad(i64Buf, histG[static_cast<int64_t>(slot) * 2], cp2i64, pad64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int64_t prev2 = i64Buf.GetValue(0);
        int64_t prev1 = i64Buf.GetValue(1);

        for (int32_t rel = 0; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            AscendC::DataCopyPad(i64Buf, tokG[t], cp1i64, pad64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t pos = i32Buf.GetValue(0);
            int64_t cur_tok = i64Buf.GetValue(0);

            if (pos == 0) {
                prev2 = eos_id;
                prev1 = eos_id;
            }
            int64_t t0 = cur_tok;
            int64_t t1 = prev1;
            // Exact EOS clamping: clamp t2 iff prev1 == eos_id (matches SGLang/SM120)
            int64_t t2 = (prev1 == eos_id) ? eos_id : prev2;

            triBuf.SetValue(0, t0);
            triBuf.SetValue(1, t1);
            triBuf.SetValue(2, t2);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(triG[static_cast<int64_t>(t) * 3], triBuf, cp3i64);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);

            prev2 = prev1;
            prev1 = t0;

            if (has_save && save_tok_hist_gm != nullptr && rel < q_len - 1 && rel < 4) {
                triBuf.SetValue(0, prev2);
                triBuf.SetValue(1, prev1);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopyPad(saveG[static_cast<int64_t>(s * 4 + rel) * 2], triBuf, cp2i64);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        triBuf.SetValue(0, prev2);
        triBuf.SetValue(1, prev1);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(histG[static_cast<int64_t>(slot) * 2], triBuf, cp2i64);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 6a-prefill. Parallel PLE Token History Advance (40-core tiled prefill + tiny state update)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_ple_hist_advance_prefill_fwd(
    GM_ADDR tokens_gm,
    GM_ADDR positions_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR tok_hist_gm,
    GM_ADDR tok_triples_gm,
    int32_t num_seqs,
    int32_t num_rows,
    int64_t eos_id)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t TILE_T = 32;
    constexpr int32_t MAX_SEQS = 512;
    int32_t n_tiles = (num_rows + TILE_T - 1) / TILE_T;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= n_tiles || num_seqs <= 0 || num_seqs > MAX_SEQS) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;
    auto qslBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);
    auto slotBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);
    auto posBuf = Q4UbAlloc<int32_t>(ub, TILE_T + 4, off);
    auto tokBuf = Q4UbAlloc<int64_t>(ub, TILE_T + 4, off);
    auto histBuf = Q4UbAlloc<int64_t>(ub, 8, off);
    auto triBuf = Q4UbAlloc<int64_t>(ub, TILE_T * 3 + 4, off);

    AscendC::GlobalTensor<int64_t> tokG, histG, triG;
    AscendC::GlobalTensor<int32_t> posG, qslG, slotG;
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tokens_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    histG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tok_hist_gm));
    triG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tok_triples_gm));

    AscendC::DataCopyExtParams cpQsl{1, static_cast<uint32_t>((num_seqs + 1) * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpSlot{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cp2i64{1, 16u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    AscendC::DataCopyPad(qslBuf, qslG[0], cpQsl, pad32);
    AscendC::DataCopyPad(slotBuf, slotG[0], cpSlot, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    for (int32_t ti = bid; ti < n_tiles; ti += nblocks) {
        int32_t t_beg = ti * TILE_T;
        int32_t cnt = num_rows - t_beg;
        if (cnt > TILE_T) cnt = TILE_T;
        int32_t load_beg = (t_beg >= 2) ? (t_beg - 2) : 0;
        int32_t load_cnt = (t_beg + cnt) - load_beg;

        AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cpTok{1, static_cast<uint32_t>(load_cnt * 8), 0, 0, 0};
        AscendC::DataCopyPad(posBuf, posG[t_beg], cpPos, pad32);
        AscendC::DataCopyPad(tokBuf, tokG[load_beg], cpTok, pad64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        int32_t s = Q4FindSeqForTok(qslBuf, num_seqs, t_beg);
        int32_t loaded_hist_s = -1;
        int64_t h0 = eos_id;
        int64_t h1 = eos_id;

        for (int32_t j = 0; j < cnt; ++j) {
            int32_t t = t_beg + j;
            while (s + 1 < num_seqs && t >= qslBuf.GetValue(s + 1)) {
                ++s;
            }
            int32_t q0 = qslBuf.GetValue(s);
            int32_t rel = t - q0;
            int32_t pos = posBuf.GetValue(j);
            int64_t t0 = tokBuf.GetValue(t - load_beg);
            int64_t prev1 = eos_id;
            int64_t prev2 = eos_id;

            if (pos > 0) {
                if (rel < 2 && loaded_hist_s != s) {
                    int32_t slot = slotBuf.GetValue(s);
                    AscendC::DataCopyPad(histBuf, histG[static_cast<int64_t>(slot) * 2], cp2i64, pad64);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    h0 = histBuf.GetValue(0);
                    h1 = histBuf.GetValue(1);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                    loaded_hist_s = s;
                }
                prev1 = (rel >= 1) ? tokBuf.GetValue((t - 1) - load_beg) : h1;
                if (pos > 1) {
                    if (rel >= 2) {
                        prev2 = tokBuf.GetValue((t - 2) - load_beg);
                    } else if (rel == 1) {
                        prev2 = h1;
                    } else {
                        prev2 = h0;
                    }
                }
            }
            int64_t t2 = (prev1 == eos_id) ? eos_id : prev2;
            triBuf.SetValue(j * 3 + 0, t0);
            triBuf.SetValue(j * 3 + 1, prev1);
            triBuf.SetValue(j * 3 + 2, t2);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams cpTri{1, static_cast<uint32_t>(cnt * 3 * 8), 0, 0, 0};
        AscendC::DataCopyPad(triG[static_cast<int64_t>(t_beg) * 3], triBuf, cpTri);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
    }
}

extern "C" __global__ __aicore__ void qwen4_ple_hist_advance_prefill_state(
    GM_ADDR tokens_gm,
    GM_ADDR positions_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR tok_hist_gm,
    int32_t num_seqs,
    int64_t eos_id)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_seqs) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 4 * 1024);
    uint32_t off = 0;
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto i64Buf = Q4UbAlloc<int64_t>(ub, 16, off);
    auto outBuf = Q4UbAlloc<int64_t>(ub, 8, off);

    AscendC::GlobalTensor<int64_t> tokG, histG;
    AscendC::GlobalTensor<int32_t> posG, qslG, slotG;
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tokens_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    histG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tok_hist_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cp1i64{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i64{1, 16u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    for (int32_t s = bid; s < num_seqs; s += nblocks) {
        AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t q0 = i32Buf.GetValue(0);
        int32_t q1 = i32Buf.GetValue(1);
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        AscendC::DataCopyPad(i64Buf, histG[static_cast<int64_t>(slot) * 2], cp2i64, pad64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int64_t prev2 = i64Buf.GetValue(0);
        int64_t prev1 = i64Buf.GetValue(1);

        int32_t start_rel = (q_len > 2) ? (q_len - 2) : 0;
        for (int32_t rel = start_rel; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            AscendC::DataCopyPad(i64Buf, tokG[t], cp1i64, pad64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t pos = i32Buf.GetValue(0);
            int64_t cur_tok = i64Buf.GetValue(0);
            if (pos == 0) {
                prev2 = eos_id;
                prev1 = eos_id;
            }
            prev2 = prev1;
            prev1 = cur_tok;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }

        outBuf.SetValue(0, prev2);
        outBuf.SetValue(1, prev1);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(histG[static_cast<int64_t>(slot) * 2], outBuf, cp2i64);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 6b. PLE 16-Head Sharded N-Gram Gather (40-core parallel over all T tokens!)
//     tok_triples [T, 3] int64 -> out_emb [T, 2048] BF16 (masked by [row_start, row_end))
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_ple_ngram_gather(
    GM_ADDR tok_triples_gm,
    GM_ADDR layer_mult_gm,
    GM_ADDR vocab_sizes_gm,
    GM_ADDR offsets_gm,
    GM_ADDR ngram_shard_gm,
    GM_ADDR out_emb_gm,
    int32_t num_rows,
    int64_t row_start,
    int64_t row_end,
    int32_t hidden_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;
    const int32_t head_dim = hidden_size / 16;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;
    auto mBuf = Q4UbAlloc<int64_t>(ub, 4, off);
    auto vBuf = Q4UbAlloc<int64_t>(ub, 16, off);
    auto oBuf = Q4UbAlloc<int64_t>(ub, 16, off);
    auto triBuf = Q4UbAlloc<int64_t>(ub, 4, off);
    auto embBuf = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto zeroF32 = Q4UbAlloc<float>(ub, head_dim, off);
    auto zeroBf16 = Q4UbAlloc<bfloat16_t>(ub, head_dim, off);

    AscendC::GlobalTensor<int64_t> triG, mG, vG, oG;
    AscendC::GlobalTensor<bfloat16_t> shardG, outG;
    triG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tok_triples_gm));
    mG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(layer_mult_gm));
    vG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(vocab_sizes_gm));
    oG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets_gm));
    shardG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ngram_shard_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_emb_gm));

    AscendC::DataCopyExtParams cp3i64{1, 24u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
    AscendC::DataCopyPad(mBuf, mG[0], cp3i64, pad64);
    AscendC::DataCopy(vBuf, vG[0], 16);
    AscendC::DataCopy(oBuf, oG[0], 16);
    AscendC::Duplicate(zeroF32, 0.0f, head_dim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(zeroBf16, zeroF32, AscendC::RoundMode::CAST_RINT, head_dim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int64_t m0 = mBuf.GetValue(0);
    int64_t m1 = mBuf.GetValue(1);
    int64_t m2 = mBuf.GetValue(2);
    int64_t vs[16], offs[16];
    for (int32_t h = 0; h < 16; ++h) {
        vs[h] = vBuf.GetValue(h);
        offs[h] = oBuf.GetValue(h);
    }

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopyPad(triBuf, triG[static_cast<int64_t>(r) * 3], cp3i64, pad64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        int64_t t0 = triBuf.GetValue(0);
        int64_t t1 = triBuf.GetValue(1);
        int64_t t2 = triBuf.GetValue(2);

        // Unsigned multiply for defined wraparound matching PyTorch int64 overflow
        uint64_t p0 = static_cast<uint64_t>(t0) * static_cast<uint64_t>(m0);
        uint64_t p1 = static_cast<uint64_t>(t1) * static_cast<uint64_t>(m1);
        uint64_t p2 = static_cast<uint64_t>(t2) * static_cast<uint64_t>(m2);
        int64_t mix2 = static_cast<int64_t>(p0 ^ p1);
        int64_t mix3 = static_cast<int64_t>((p0 ^ p1) ^ p2);

        // Initialize embBuf with zeros via Vector copy of zeroBf16
        for (int32_t h = 0; h < 16; ++h) {
            int64_t mix = (h < 8) ? mix2 : mix3;
            int64_t vh = vs[h];
            int64_t rem = mix % vh;
            if (rem < 0) rem += vh;  // Python/PyTorch floored remainder
            int64_t gid = rem + offs[h];
            if (gid >= row_start && gid < row_end) {
                AscendC::DataCopy(
                    embBuf[h * head_dim], shardG[(gid - row_start) * head_dim], head_dim);
            } else {
                AscendC::DataCopy(embBuf[h * head_dim], zeroBf16, head_dim);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[static_cast<int64_t>(r) * hidden_size], embBuf, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 7. PLE Signed-Sqrt Sigmoid Gate + Norm:
//    key_raw [T, 4, H], val [T, H], hyper [T, 4, H]
//    -> gv [T, 4, H], gvn [T, 4, H]
// ============================================================================
__aicore__ inline void q4_ple_signed_sqrt_gate_norm_row_owned(
    GM_ADDR key_raw_gm,
    GM_ADDR val_gm,
    GM_ADDR hyper_gm,
    GM_ADDR norm_key_w_gm,
    GM_ADDR norm_query_w_gm,
    GM_ADDR norm_conv_w_gm,
    GM_ADDR gv_out_gm,
    GM_ADDR gvn_out_gm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps)
{
    const int32_t bid = AscendC::GetBlockIdx();
    const int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    // Preload all 3 x [4, H] GemmaRMSNorm weights as FP32 (1 + w) once per core (96 KB at H=2048).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 160 * 1024);
    uint32_t off = 0;
    const uint32_t hc_h = static_cast<uint32_t>(Q4_HC_STREAMS * hidden_size);
    auto nkW = Q4UbAlloc<float>(ub, hc_h, off);
    auto nqW = Q4UbAlloc<float>(ub, hc_h, off);
    auto ncW = Q4UbAlloc<float>(ub, hc_h, off);
    auto kBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto qBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto vBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto kFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto qFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto vFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto red = Q4UbAlloc<float>(ub, 128, off);
    auto dotRed = Q4UbAlloc<float>(ub, 256, off);
    auto gateVec = Q4UbAlloc<float>(ub, 8, off);
    auto gateTmp = Q4UbAlloc<float>(ub, 8, off);

    AscendC::GlobalTensor<bfloat16_t> krG, vG, hG, nkG, nqG, ncG, gvG, gvnG;
    krG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key_raw_gm));
    vG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(val_gm));
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
    nkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_key_w_gm));
    nqG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_query_w_gm));
    ncG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_conv_w_gm));
    gvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gv_out_gm));
    gvnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gvn_out_gm));

    for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
        int64_t w_off = static_cast<int64_t>(b) * hidden_size;
        AscendC::DataCopy(kBf16, nkG[w_off], hidden_size);
        AscendC::DataCopy(qBf16, nqG[w_off], hidden_size);
        AscendC::DataCopy(vBf16, ncG[w_off], hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(nkW[w_off], kBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::Cast(nqW[w_off], qBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::Cast(ncW[w_off], vBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(nkW[w_off], nkW[w_off], 1.0f, hidden_size);
        AscendC::Adds(nqW[w_off], nqW[w_off], 1.0f, hidden_size);
        AscendC::Adds(ncW[w_off], ncW[w_off], 1.0f, hidden_size);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }

    const int32_t n_rep = hidden_size / 64;
    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    const float inv_sqrt_h = 1.0f / sqrt(static_cast<float>(hidden_size));

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        // Load val[r] once for all 4 streams.
        AscendC::DataCopy(vBf16, vG[static_cast<int64_t>(r) * hidden_size], hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // Pass 1: Key/Query GemmaRMSNorm + dot products across all 4 streams.
        for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
            int64_t hb_off = (static_cast<int64_t>(r) * Q4_HC_STREAMS + b) * hidden_size;
            int64_t w_off = static_cast<int64_t>(b) * hidden_size;
            AscendC::DataCopy(kBf16, krG[hb_off], hidden_size);
            AscendC::DataCopy(qBf16, hG[hb_off], hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            // Batch Key + Query sum-of-squares into 1 V_S barrier per stream.
            AscendC::Mul(tmpFp32, kFp32, kFp32, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(red[0], tmpFp32, 64, n_rep, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, qFp32, qFp32, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(red[64], tmpFp32, 64, n_rep, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float sk = 0.0f;
            float sq = 0.0f;
            for (int32_t i = 0; i < n_rep; ++i) {
                sk += red.GetValue(i);
                sq += red.GetValue(64 + i);
            }
            float rrms_k = 1.0f / sqrt(sk * inv_h + eps);
            float rrms_q = 1.0f / sqrt(sq * inv_h + eps);

            AscendC::Muls(kFp32, kFp32, rrms_k, hidden_size);
            AscendC::Muls(qFp32, qFp32, rrms_q, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(kFp32, kFp32, nkW[w_off], hidden_size);
            AscendC::Mul(qFp32, qFp32, nqW[w_off], hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(kBf16, kFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::Cast(qBf16, qFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, kFp32, qFp32, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(dotRed[b * 64], tmpFp32, 64, n_rep, 1, 1, 8);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        // Single V_S -> 4-lane batched VecSigmoid -> single V_S for all 4 streams' gates.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::Duplicate(gateVec, 0.0f, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
            float dot = 0.0f;
            for (int32_t i = 0; i < n_rep; ++i) {
                dot += dotRed.GetValue(b * 64 + i);
            }
            dot *= inv_sqrt_h;
            float abs_d = (dot >= 0.0f) ? dot : -dot;
            float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
            float signed_sq = sgn * sqrt((abs_d > 1.0e-6f) ? abs_d : 1.0e-6f);
            gateVec.SetValue(b, signed_sq);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        VecSigmoid(gateVec, gateVec, gateTmp, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float gates[Q4_HC_STREAMS];
        for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
            gates[b] = gateVec.GetValue(b);
        }

        // Pass 2: Cast val[r] once, then emit gv and gvn for all 4 streams (0 weight loads).
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(vFp32, vBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
            int64_t hb_off = (static_cast<int64_t>(r) * Q4_HC_STREAMS + b) * hidden_size;
            int64_t w_off = static_cast<int64_t>(b) * hidden_size;

            AscendC::Muls(kFp32, vFp32, gates[b], hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf16, kFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gvG[hb_off], outBf16, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            AscendC::Cast(kFp32, outBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            auto ncWSlice = ncW[w_off];
            GemmaRmsNormVec(kFp32, ncWSlice, tmpFp32, red, hidden_size, eps);
            AscendC::Cast(outBf16, kFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gvnG[hb_off], outBf16, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }
}

extern "C" __global__ __aicore__ void qwen4_ple_signed_sqrt_gate_norm(
    GM_ADDR key_raw_gm,
    GM_ADDR val_gm,
    GM_ADDR hyper_gm,
    GM_ADDR norm_key_w_gm,
    GM_ADDR norm_query_w_gm,
    GM_ADDR norm_conv_w_gm,
    GM_ADDR gv_out_gm,
    GM_ADDR gvn_out_gm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (num_rows >= 32 && hidden_size <= 2048) {
        q4_ple_signed_sqrt_gate_norm_row_owned(
            key_raw_gm,
            val_gm,
            hyper_gm,
            norm_key_w_gm,
            norm_query_w_gm,
            norm_conv_w_gm,
            gv_out_gm,
            gvn_out_gm,
            num_rows,
            hidden_size,
            eps);
        return;
    }
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * Q4_HC_STREAMS;
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);
    uint32_t off = 0;
    auto kBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto qBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto vBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto kFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto qFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto vFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto wFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto red = Q4UbAlloc<float>(ub, 64, off);
    auto gateVec = Q4UbAlloc<float>(ub, 8, off);
    auto gateTmp = Q4UbAlloc<float>(ub, 8, off);

    AscendC::GlobalTensor<bfloat16_t> krG, vG, hG, nkG, nqG, ncG, gvG, gvnG;
    krG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key_raw_gm));
    vG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(val_gm));
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
    nkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_key_w_gm));
    nqG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_query_w_gm));
    ncG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_conv_w_gm));
    gvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gv_out_gm));
    gvnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gvn_out_gm));

    const float inv_sqrt_h = 1.0f / sqrt(static_cast<float>(hidden_size));

    for (int32_t idx = bid; idx < total; idx += nblocks) {
        int32_t r = idx >> 2;
        int32_t b = idx & 3;
        int64_t hb_off = static_cast<int64_t>(idx) * hidden_size;
        int64_t w_off = static_cast<int64_t>(b) * hidden_size;

        // 1. Key GemmaRMSNorm -> BF16 -> FP32
        AscendC::DataCopy(kBf16, krG[hb_off], hidden_size);
        AscendC::DataCopy(wBf16, nkG[w_off], hidden_size);
        AscendC::DataCopy(qBf16, hG[hb_off], hidden_size);
        AscendC::DataCopy(vBf16, vG[static_cast<int64_t>(r) * hidden_size], hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wFp32, wFp32, 1.0f, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        GemmaRmsNormVec(kFp32, wFp32, tmpFp32, red, hidden_size, eps);
        AscendC::Cast(kBf16, kFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, hidden_size);

        // 2. Query GemmaRMSNorm -> BF16 -> FP32
        AscendC::DataCopy(wBf16, nqG[w_off], hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wFp32, wFp32, 1.0f, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        GemmaRmsNormVec(qFp32, wFp32, tmpFp32, red, hidden_size, eps);
        AscendC::Cast(qBf16, qFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();

        // 3. dot = sum(k * q) * H^-0.5; gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
        AscendC::Mul(tmpFp32, kFp32, qFp32, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(red, tmpFp32, 64, hidden_size / 64, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float dot = 0.0f;
        for (int32_t i = 0; i < hidden_size / 64; ++i) {
            dot += red.GetValue(i);
        }
        dot *= inv_sqrt_h;
        float abs_d = (dot >= 0.0f) ? dot : -dot;
        float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        float signed_sq = sgn * sqrt((abs_d > 1.0e-6f) ? abs_d : 1.0e-6f);
        AscendC::Duplicate(gateVec, 0.0f, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        gateVec.SetValue(0, signed_sq);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        VecSigmoid(gateVec, gateVec, gateTmp, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float gate = gateVec.GetValue(0);

        // 4. gv = bf16(gate * val), write gv; gvn = GemmaRMSNorm(gv, norm_conv_w)
        AscendC::DataCopy(wBf16, ncG[w_off], hidden_size);
        AscendC::Cast(vFp32, vBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(vFp32, vFp32, gate, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, vFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gvG[hb_off], outBf16, hidden_size);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::Cast(vFp32, outBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wFp32, wFp32, 1.0f, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        GemmaRmsNormVec(vFp32, wFp32, tmpFp32, red, hidden_size, eps);
        AscendC::Cast(outBf16, vFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(gvnG[hb_off], outBf16, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 8. PLE Dilated Depthwise Causal Conv1d (k=4, d=3, state [max_seqs+1, 9, hc_hidden])
//    conv_w [4, hc_hidden] BF16 (transposed at load time for contiguous DMA!)
//    Updates hyper[t] += bf16(gv[t] + bf16(silu(bf16(w0*s0 + w1*s3 + w2*s6 + w3*gvn[t]))))
//    Supports decode & varlen + optional verify snapshot save into save_state [max_seqs*8, 9, hc_hidden]
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_ple_dilated_conv1d_add(
    GM_ADDR gv_gm,
    GM_ADDR gvn_gm,
    GM_ADDR conv_w_gm,
    GM_ADDR conv_state_gm,
    GM_ADDR save_state_gm,
    GM_ADDR hyper_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t hc_hidden,
    int32_t is_decode,
    int32_t has_save)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Split hc_hidden channels into hc_hidden/1024 chunks of 1024 contiguous channels -> N*B tasks!
    constexpr int32_t CHUNK = 1024;
    const int32_t n_chunks = hc_hidden / CHUNK;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_seqs * n_chunks;
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 112 * 1024);
    uint32_t off = 0;
    // 9 state slots of 1024 BF16 = 18 KB; 4 weights = 8 KB BF16 + 16 KB FP32
    auto stBf16 = Q4UbAlloc<bfloat16_t>(ub, 9 * CHUNK, off);
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, 4 * CHUNK, off);
    auto wFp32 = Q4UbAlloc<float>(ub, 4 * CHUNK, off);
    auto xBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto gvBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto hBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto accFp32 = Q4UbAlloc<float>(ub, CHUNK, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, CHUNK, off);
    auto tmp2Fp32 = Q4UbAlloc<float>(ub, CHUNK, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto zeroBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> gvG, gvnG, wG, stG, saveG, hG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
    gvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gv_gm));
    gvnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gvn_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w_gm));
    stG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_gm));
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    if (has_save && save_state_gm != nullptr) {
        saveG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(save_state_gm));
    }

    AscendC::Duplicate(tmpFp32, 0.0f, CHUNK);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(zeroBf16, tmpFp32, AscendC::RoundMode::CAST_RINT, CHUNK);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    int32_t loaded_ck = -1;
    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t s = task / n_chunks;
        int32_t ck = task % n_chunks;
        int32_t c_off = ck * CHUNK;

        if (ck != loaded_ck) {
            for (int32_t k = 0; k < 4; ++k) {
                AscendC::DataCopy(wBf16[k * CHUNK], wG[static_cast<int64_t>(k) * hc_hidden + c_off], CHUNK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, 4 * CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            loaded_ck = ck;
        }

        int32_t q0 = s, q1 = s + 1;
        if (!is_decode) {
            AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            q0 = i32Buf.GetValue(0);
            q1 = i32Buf.GetValue(1);
        }
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        int64_t st_base = static_cast<int64_t>(slot) * 9 * hc_hidden + c_off;
        for (int32_t j = 0; j < 9; ++j) {
            AscendC::DataCopy(stBf16[j * CHUNK], stG[st_base + static_cast<int64_t>(j) * hc_hidden], CHUNK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // Ring buffer head index `head` in [0..8]: logical state j is at physical slot (head + j) % 9
        int32_t head = 0;

        for (int32_t rel = 0; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            int64_t tok_off = static_cast<int64_t>(t) * hc_hidden + c_off;
            AscendC::DataCopy(xBf16, gvnG[tok_off], CHUNK);
            AscendC::DataCopy(gvBf16, gvG[tok_off], CHUNK);
            AscendC::DataCopy(hBf16, hG[tok_off], CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t pos = i32Buf.GetValue(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            if (pos == 0) {
                for (int32_t j = 0; j < 9; ++j) {
                    AscendC::DataCopy(stBf16[j * CHUNK], zeroBf16, CHUNK);
                }
                AscendC::PipeBarrier<PIPE_V>();
                head = 0;
            }

            int32_t i0 = head;
            int32_t i3 = (head + 3) % 9;
            int32_t i6 = (head + 6) % 9;

            // acc = w0*s0 + w1*s3 + w2*s6 + w3*gvn[t]
            AscendC::Cast(tmpFp32, stBf16[i0 * CHUNK], AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(accFp32, tmpFp32, wFp32[0 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(tmpFp32, stBf16[i3 * CHUNK], AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, tmpFp32, wFp32[1 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(tmpFp32, stBf16[i6 * CHUNK], AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, tmpFp32, wFp32[2 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(tmpFp32, xBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, tmpFp32, wFp32[3 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            // acc_bf16 -> silu(acc_bf16) -> bf16 -> + gv -> bf16 -> + hyper -> bf16
            AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            VecSilu(accFp32, accFp32, tmp2Fp32, CHUNK);
            AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::Cast(tmpFp32, gvBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::Cast(tmpFp32, hBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, CHUNK);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(hG[tok_off], outBf16, CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // Shift state: overwrite oldest slot (head) with xBf16, advance head!
            AscendC::DataCopy(stBf16[head * CHUNK], xBf16, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            head = (head + 1) % 9;

            if (has_save && save_state_gm != nullptr && rel < q_len - 1 && rel < 4) {
                int64_t sv_base = static_cast<int64_t>(s * 4 + rel) * 9 * hc_hidden + c_off;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                for (int32_t j = 0; j < 9; ++j) {
                    int32_t phys = (head + j) % 9;
                    AscendC::DataCopy(
                        saveG[sv_base + static_cast<int64_t>(j) * hc_hidden],
                        stBf16[phys * CHUNK],
                        CHUNK);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        // Write updated ring state back in logical order [0..8]
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t j = 0; j < 9; ++j) {
            int32_t phys = (head + j) % 9;
            AscendC::DataCopy(
                stG[st_base + static_cast<int64_t>(j) * hc_hidden],
                stBf16[phys * CHUNK],
                CHUNK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 8b. Parallel PLE Dilated Causal Conv1d Prefill (40-core tiled fwd + 9-step state update)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_ple_dilated_conv1d_add_prefill_fwd(
    GM_ADDR gv_gm,
    GM_ADDR gvn_gm,
    GM_ADDR conv_w_gm,
    GM_ADDR conv_state_gm,
    GM_ADDR hyper_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t hc_hidden)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t CHUNK = 1024;
    const int32_t n_chunks = hc_hidden / CHUNK;
    constexpr int32_t TILE_T = 4;
    constexpr int32_t MAX_SEQS = 512;
    int32_t n_t_tiles = (num_rows + TILE_T - 1) / TILE_T;
    int32_t total = n_chunks * n_t_tiles;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || num_seqs <= 0 || num_seqs > MAX_SEQS) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 144 * 1024);
    uint32_t off = 0;
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, 4 * CHUNK, off);             // 8 KB
    auto wFp32 = Q4UbAlloc<float>(ub, 4 * CHUNK, off);                  // 16 KB
    auto gvnBf16 = Q4UbAlloc<bfloat16_t>(ub, (TILE_T + 9) * CHUNK, off);// 26 KB
    auto gvBf16 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * CHUNK, off);       // 8 KB
    auto hBf16 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * CHUNK, off);        // 8 KB
    auto accFp32 = Q4UbAlloc<float>(ub, TILE_T * CHUNK, off);           // 16 KB
    auto tmpFp32 = Q4UbAlloc<float>(ub, TILE_T * CHUNK, off);           // 16 KB
    auto tmp2Fp32 = Q4UbAlloc<float>(ub, TILE_T * CHUNK, off);          // 16 KB
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * CHUNK, off);      // 8 KB
    auto qslBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);            // 2 KB
    auto slotBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);           // 2 KB
    auto posBuf = Q4UbAlloc<int32_t>(ub, 16, off);                      // 64 B

    AscendC::GlobalTensor<bfloat16_t> gvG, gvnG, wG, stG, hG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
    gvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gv_gm));
    gvnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gvn_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w_gm));
    stG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_gm));
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));

    AscendC::DataCopyExtParams cpQsl{1, static_cast<uint32_t>((num_seqs + 1) * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpSlot{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPad(qslBuf, qslG[0], cpQsl, pad32);
    AscendC::DataCopyPad(slotBuf, slotG[0], cpSlot, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int32_t loaded_ck = -1;
    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t ck = task / n_t_tiles;
        int32_t ti = task % n_t_tiles;
        int32_t c_off = ck * CHUNK;
        int32_t t_beg = ti * TILE_T;
        int32_t cnt = num_rows - t_beg;
        if (cnt > TILE_T) cnt = TILE_T;

        if (ck != loaded_ck) {
            for (int32_t k = 0; k < 4; ++k) {
                AscendC::DataCopy(wBf16[k * CHUNK], wG[static_cast<int64_t>(k) * hc_hidden + c_off], CHUNK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, 4 * CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            loaded_ck = ck;
        }

        AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
        AscendC::DataCopyPad(posBuf, posG[t_beg], cpPos, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        int32_t s0 = Q4FindSeqForTok(qslBuf, num_seqs, t_beg);
        int32_t q0_s0 = qslBuf.GetValue(s0);
        int32_t q1_s0 = qslBuf.GetValue(s0 + 1);
        bool fast_tile = (t_beg + cnt <= q1_s0) && (t_beg - q0_s0 >= 9);
        if (fast_tile) {
            for (int32_t j = 0; j < cnt; ++j) {
                if (posBuf.GetValue(j) < 9) {
                    fast_tile = false;
                    break;
                }
            }
        }

        int32_t n_elems = cnt * CHUNK;
        if (fast_tile) {
            for (int32_t r = 0; r < cnt + 9; ++r) {
                int64_t off_r = static_cast<int64_t>(t_beg - 9 + r) * hc_hidden + c_off;
                AscendC::DataCopy(gvnBf16[r * CHUNK], gvnG[off_r], CHUNK);
            }
            for (int32_t j = 0; j < cnt; ++j) {
                int64_t off_j = static_cast<int64_t>(t_beg + j) * hc_hidden + c_off;
                AscendC::DataCopy(gvBf16[j * CHUNK], gvG[off_j], CHUNK);
                AscendC::DataCopy(hBf16[j * CHUNK], hG[off_j], CHUNK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            AscendC::Cast(tmpFp32, gvnBf16[0], AscendC::RoundMode::CAST_NONE, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t j = 0; j < cnt; ++j) {
                AscendC::Mul(accFp32[j * CHUNK], tmpFp32[j * CHUNK], wFp32[0 * CHUNK], CHUNK);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t k = 1; k < 4; ++k) {
                AscendC::Cast(tmpFp32, gvnBf16[(k * 3) * CHUNK], AscendC::RoundMode::CAST_NONE, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < cnt; ++j) {
                    AscendC::Mul(tmpFp32[j * CHUNK], tmpFp32[j * CHUNK], wFp32[k * CHUNK], CHUNK);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accFp32, accFp32, tmpFp32, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            int32_t s = s0;
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t t = t_beg + j;
                while (s + 1 < num_seqs && t >= qslBuf.GetValue(s + 1)) {
                    ++s;
                }
                int32_t q0 = qslBuf.GetValue(s);
                int32_t rel = t - q0;
                int32_t pos = posBuf.GetValue(j);
                int32_t slot = slotBuf.GetValue(s);
                int64_t st_base = static_cast<int64_t>(slot) * 9 * hc_hidden + c_off;
                int64_t tok_off = static_cast<int64_t>(t) * hc_hidden + c_off;

                bool zero_tap[4];
                for (int32_t k = 0; k < 4; ++k) {
                    int32_t lag = (3 - k) * 3;
                    zero_tap[k] = (pos < lag);
                    if (!zero_tap[k]) {
                        if (rel >= lag) {
                            AscendC::DataCopy(
                                gvnBf16[k * CHUNK],
                                gvnG[static_cast<int64_t>(t - lag) * hc_hidden + c_off],
                                CHUNK);
                        } else {
                            int32_t st_idx = 9 + rel - lag;
                            AscendC::DataCopy(
                                gvnBf16[k * CHUNK],
                                stG[st_base + static_cast<int64_t>(st_idx) * hc_hidden],
                                CHUNK);
                        }
                    }
                }
                AscendC::DataCopy(gvBf16[j * CHUNK], gvG[tok_off], CHUNK);
                AscendC::DataCopy(hBf16[j * CHUNK], hG[tok_off], CHUNK);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                if (zero_tap[0]) {
                    AscendC::Duplicate(accFp32[j * CHUNK], 0.0f, CHUNK);
                } else {
                    AscendC::Cast(tmpFp32, gvnBf16[0], AscendC::RoundMode::CAST_NONE, CHUNK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(accFp32[j * CHUNK], tmpFp32, wFp32[0 * CHUNK], CHUNK);
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t k = 1; k < 4; ++k) {
                    if (!zero_tap[k]) {
                        AscendC::Cast(tmpFp32, gvnBf16[k * CHUNK], AscendC::RoundMode::CAST_NONE, CHUNK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(tmpFp32, tmpFp32, wFp32[k * CHUNK], CHUNK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(accFp32[j * CHUNK], accFp32[j * CHUNK], tmpFp32, CHUNK);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
        }

        // Exact BF16 rounding sequence: acc -> bf16 -> silu -> bf16 -> +gv -> bf16 -> +hyper -> bf16
        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        VecSilu(accFp32, accFp32, tmp2Fp32, n_elems);
        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, n_elems);
        AscendC::Cast(tmpFp32, gvBf16, AscendC::RoundMode::CAST_NONE, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accFp32, accFp32, tmpFp32, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, n_elems);
        AscendC::Cast(tmpFp32, hBf16, AscendC::RoundMode::CAST_NONE, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accFp32, accFp32, tmpFp32, n_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, n_elems);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t j = 0; j < cnt; ++j) {
            AscendC::DataCopy(
                hG[static_cast<int64_t>(t_beg + j) * hc_hidden + c_off],
                outBf16[j * CHUNK],
                CHUNK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
    }
}

extern "C" __global__ __aicore__ void qwen4_ple_dilated_conv1d_add_prefill_state(
    GM_ADDR gvn_gm,
    GM_ADDR conv_state_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t hc_hidden)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t CHUNK = 1024;
    const int32_t n_chunks = hc_hidden / CHUNK;
    int32_t total = num_seqs * n_chunks;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto stBf16 = Q4UbAlloc<bfloat16_t>(ub, 9 * CHUNK, off);
    auto xBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto zeroBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, CHUNK, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> gvnG, stG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
    gvnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gvn_gm));
    stG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));

    AscendC::Duplicate(tmpFp32, 0.0f, CHUNK);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(zeroBf16, tmpFp32, AscendC::RoundMode::CAST_RINT, CHUNK);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t s = task / n_chunks;
        int32_t ck = task % n_chunks;
        int32_t c_off = ck * CHUNK;

        AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t q0 = i32Buf.GetValue(0);
        int32_t q1 = i32Buf.GetValue(1);
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        int64_t st_base = static_cast<int64_t>(slot) * 9 * hc_hidden + c_off;
        for (int32_t j = 0; j < 9; ++j) {
            AscendC::DataCopy(stBf16[j * CHUNK], stG[st_base + static_cast<int64_t>(j) * hc_hidden], CHUNK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        int32_t head = 0;
        int32_t start_rel = (q_len > 9) ? (q_len - 9) : 0;
        for (int32_t rel = start_rel; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            AscendC::DataCopy(xBf16, gvnG[static_cast<int64_t>(t) * hc_hidden + c_off], CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t pos = i32Buf.GetValue(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            if (pos == 0) {
                for (int32_t j = 0; j < 9; ++j) {
                    AscendC::DataCopy(stBf16[j * CHUNK], zeroBf16, CHUNK);
                }
                AscendC::PipeBarrier<PIPE_V>();
                head = 0;
            }
            AscendC::DataCopy(stBf16[head * CHUNK], xBf16, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            head = (head + 1) % 9;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t j = 0; j < 9; ++j) {
            int32_t phys = (head + j) % 9;
            AscendC::DataCopy(
                stG[st_base + static_cast<int64_t>(j) * hc_hidden],
                stBf16[phys * CHUNK],
                CHUNK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 9. GDN Depthwise Causal Conv1d (k=4, d=1, SiLU + BF16 round)
//    Reads first `conv_dim` cols of `qkvzba [T, proj_dim]`.
//    conv_w [4, conv_dim] BF16, conv_states [max_seqs+1, 3, conv_dim] BF16.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_conv1d(
    GM_ADDR qkvzba_gm,
    GM_ADDR conv_w_gm,
    GM_ADDR conv_states_gm,
    GM_ADDR save_states_gm,
    GM_ADDR out_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t conv_dim,
    int32_t proj_dim,
    int32_t is_decode,
    int32_t has_save)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t CHUNK = 256;
    int32_t n_chunks = conv_dim / CHUNK;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_seqs * n_chunks;
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto stBf16 = Q4UbAlloc<bfloat16_t>(ub, 3 * CHUNK, off);
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, 4 * CHUNK, off);
    auto wFp32 = Q4UbAlloc<float>(ub, 4 * CHUNK, off);
    auto xBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto accFp32 = Q4UbAlloc<float>(ub, CHUNK, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, CHUNK, off);
    auto tmp2Fp32 = Q4UbAlloc<float>(ub, CHUNK, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto zeroBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> inG, wG, stG, saveG, outG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w_gm));
    stG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_states_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    if (has_save && save_states_gm != nullptr) {
        saveG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(save_states_gm));
    }

    AscendC::Duplicate(tmpFp32, 0.0f, CHUNK);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(zeroBf16, tmpFp32, AscendC::RoundMode::CAST_RINT, CHUNK);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cpChunk{1, static_cast<uint32_t>(CHUNK * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    int32_t loaded_ck = -1;
    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t s = task / n_chunks;
        int32_t ck = task % n_chunks;
        int32_t c_off = ck * CHUNK;

        if (ck != loaded_ck) {
            for (int32_t k = 0; k < 4; ++k) {
                AscendC::DataCopy(wBf16[k * CHUNK], wG[static_cast<int64_t>(k) * conv_dim + c_off], CHUNK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, 4 * CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            loaded_ck = ck;
        }

        int32_t q0 = s, q1 = s + 1;
        if (!is_decode) {
            AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            q0 = i32Buf.GetValue(0);
            q1 = i32Buf.GetValue(1);
        }
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        int64_t st_base = static_cast<int64_t>(slot) * 3 * conv_dim + c_off;
        for (int32_t j = 0; j < 3; ++j) {
            AscendC::DataCopy(stBf16[j * CHUNK], stG[st_base + static_cast<int64_t>(j) * conv_dim], CHUNK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        int32_t head = 0;
        for (int32_t rel = 0; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            AscendC::DataCopyPad(xBf16, inG[static_cast<int64_t>(t) * proj_dim + c_off], cpChunk, padBf16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t pos = i32Buf.GetValue(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            if (pos == 0) {
                for (int32_t j = 0; j < 3; ++j) {
                    AscendC::DataCopy(stBf16[j * CHUNK], zeroBf16, CHUNK);
                }
                AscendC::PipeBarrier<PIPE_V>();
                head = 0;
            }

            int32_t i0 = head;
            int32_t i1 = (head + 1) % 3;
            int32_t i2 = (head + 2) % 3;

            AscendC::Cast(tmpFp32, stBf16[i0 * CHUNK], AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(accFp32, tmpFp32, wFp32[0 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(tmpFp32, stBf16[i1 * CHUNK], AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, tmpFp32, wFp32[1 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(tmpFp32, stBf16[i2 * CHUNK], AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, tmpFp32, wFp32[2 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(tmpFp32, xBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, tmpFp32, wFp32[3 * CHUNK], CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accFp32, accFp32, tmpFp32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();

            VecSilu(accFp32, accFp32, tmp2Fp32, CHUNK);
            AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outG[static_cast<int64_t>(t) * conv_dim + c_off], outBf16, CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            AscendC::DataCopy(stBf16[head * CHUNK], xBf16, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            head = (head + 1) % 3;

            if (has_save && save_states_gm != nullptr && rel < q_len - 1 && rel < 4) {
                int64_t sv_base = static_cast<int64_t>(s * 4 + rel) * 3 * conv_dim + c_off;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                for (int32_t j = 0; j < 3; ++j) {
                    int32_t phys = (head + j) % 3;
                    AscendC::DataCopy(
                        saveG[sv_base + static_cast<int64_t>(j) * conv_dim],
                        stBf16[phys * CHUNK],
                        CHUNK);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t j = 0; j < 3; ++j) {
            int32_t phys = (head + j) % 3;
            AscendC::DataCopy(
                stG[st_base + static_cast<int64_t>(j) * conv_dim],
                stBf16[phys * CHUNK],
                CHUNK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 9b. Parallel GDN Causal Conv1d Prefill (40-core wide-chunk 2-slot ping-pong
//     fwd + fused state update & optional APC conv checkpoint save)
// ============================================================================
namespace {

__aicore__ inline bool Q4GdnConvCheckFastTile(
    AscendC::LocalTensor<int32_t>& qslBuf,
    AscendC::LocalTensor<int32_t>& posWin,
    int32_t num_seqs,
    int32_t pos_win_beg,
    int32_t t_beg,
    int32_t cnt,
    int32_t& s0_out)
{
    int32_t s0 = Q4FindSeqForTok(qslBuf, num_seqs, t_beg);
    s0_out = s0;
    int32_t q0_s0 = qslBuf.GetValue(s0);
    int32_t q1_s0 = qslBuf.GetValue(s0 + 1);
    if ((t_beg + cnt > q1_s0) || (t_beg - q0_s0 < 3)) {
        return false;
    }
    int32_t p_off = t_beg - pos_win_beg;
    for (int32_t j = 0; j < cnt; ++j) {
        if (posWin.GetValue(p_off + j) < 3) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void Q4GdnConvStoreTile(
    AscendC::GlobalTensor<bfloat16_t>& outG,
    AscendC::LocalTensor<bfloat16_t>& oBuf,
    int32_t t_beg,
    int32_t cnt,
    int32_t c_off,
    int32_t conv_dim,
    int32_t chunk,
    int32_t n_chunks,
    uint32_t out_gap_bytes)
{
    if (n_chunks == 1) {
        AscendC::DataCopy(outG[static_cast<int64_t>(t_beg) * conv_dim], oBuf, cnt * chunk);
    } else {
        AscendC::DataCopyExtParams cpOut{
            static_cast<uint16_t>(cnt),
            static_cast<uint32_t>(chunk * 2),
            0u,
            out_gap_bytes,
            0u};
        AscendC::DataCopyPad(outG[static_cast<int64_t>(t_beg) * conv_dim + c_off], oBuf, cpOut);
    }
}

__aicore__ inline void Q4GdnConvLoadFastTile(
    AscendC::GlobalTensor<bfloat16_t>& inG,
    AscendC::LocalTensor<bfloat16_t>& dstX,
    int32_t r_tbeg,
    int32_t r_cnt,
    int32_t c_off,
    int32_t proj_dim,
    int32_t chunk,
    uint32_t in_gap_bytes,
    int32_t slot)
{
    AscendC::DataCopyExtParams cpRows{
        static_cast<uint16_t>(r_cnt + 3),
        static_cast<uint32_t>(chunk * 2),
        in_gap_bytes,
        0u,
        0u};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::DataCopyPad(
        dstX,
        inG[static_cast<int64_t>(r_tbeg - 3) * proj_dim + c_off],
        cpRows,
        padBf16);
    Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(slot);
}

} // namespace

extern "C" __global__ __aicore__ void qwen4_gdn_conv1d_prefill_fwd(
    GM_ADDR qkvzba_gm,
    GM_ADDR conv_w_gm,
    GM_ADDR conv_states_gm,
    GM_ADDR out_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t conv_dim,
    int32_t proj_dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_CHUNK = 1280;
    constexpr int32_t TILE_T = 8;
    constexpr int32_t SUB_T = 4;
    constexpr int32_t MAX_SEQS = 512;
    constexpr int32_t POS_WIN = 256;

    int32_t chunk = 256;
    if ((conv_dim % 1280) == 0) {
        chunk = 1280;
    } else if ((conv_dim % 640) == 0) {
        chunk = 640;
    } else if ((conv_dim % 512) == 0) {
        chunk = 512;
    }
    int32_t n_chunks = conv_dim / chunk;
    int32_t n_t_tiles = (num_rows + TILE_T - 1) / TILE_T;
    int32_t total = n_chunks * n_t_tiles;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || num_seqs <= 0 || num_seqs > MAX_SEQS || n_chunks <= 0) return;

    int32_t per = (total + nblocks - 1) / nblocks;
    int32_t task_beg = bid * per;
    int32_t task_end = task_beg + per;
    if (task_beg >= total) return;
    if (task_end > total) task_end = total;

    // UB arena: 20 + 55 + 40 + 20 + 20 + 2 + 2 + 1 = 160 KB (< 168 KB).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 168 * 1024);
    uint32_t off = 0;
    auto wFp32 = Q4UbAlloc<float>(ub, 4 * MAX_CHUNK, off);                    // 20 KB
    auto xBf16_0 = Q4UbAlloc<bfloat16_t>(ub, (TILE_T + 3) * MAX_CHUNK, off);  // 27.5 KB
    auto xBf16_1 = Q4UbAlloc<bfloat16_t>(ub, (TILE_T + 3) * MAX_CHUNK, off);  // 27.5 KB
    auto outBf16_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_CHUNK, off);      // 20 KB
    auto outBf16_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_CHUNK, off);      // 20 KB
    auto accFp32 = Q4UbAlloc<float>(ub, SUB_T * MAX_CHUNK, off);              // 20 KB
    auto tmpFp32 = Q4UbAlloc<float>(ub, SUB_T * MAX_CHUNK, off);              // 20 KB
    auto qslBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);                  // 2 KB
    auto slotBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);                 // 2 KB
    auto posWin = Q4UbAlloc<int32_t>(ub, POS_WIN, off);                       // 1 KB

    AscendC::GlobalTensor<bfloat16_t> inG, wG, stG, outG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w_gm));
    stG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_states_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));

    AscendC::DataCopyExtParams cpQsl{1, static_cast<uint32_t>((num_seqs + 1) * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpSlot{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpChunk{1, static_cast<uint32_t>(chunk * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    uint32_t in_gap_bytes = static_cast<uint32_t>((proj_dim - chunk) * 2);
    uint32_t out_gap_bytes = static_cast<uint32_t>((conv_dim - chunk) * 2);

    AscendC::DataCopyPad(qslBuf, qslG[0], cpQsl, pad32);
    AscendC::DataCopyPad(slotBuf, slotG[0], cpSlot, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

    int32_t loaded_ck = -1;
    int32_t pos_win_beg = -1;
    int32_t pos_win_end = -1;

    int32_t task = task_beg;
    while (task < task_end) {
        int32_t ck = task / n_t_tiles;
        int32_t ti = task % n_t_tiles;
        int32_t c_off = ck * chunk;
        int32_t t_beg = ti * TILE_T;
        int32_t cnt = num_rows - t_beg;
        if (cnt > TILE_T) cnt = TILE_T;

        if (ck != loaded_ck) {
            if (n_chunks == 1) {
                AscendC::DataCopy(xBf16_0, wG[0], 4 * chunk);
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    AscendC::DataCopy(
                        xBf16_0[k * chunk], wG[static_cast<int64_t>(k) * conv_dim + c_off], chunk);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wFp32, xBf16_0, AscendC::RoundMode::CAST_NONE, 4 * chunk);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            loaded_ck = ck;
        }

        if (!(t_beg >= pos_win_beg && (t_beg + cnt) <= pos_win_end)) {
            if (pos_win_beg >= 0) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            }
            int32_t w_cnt = num_rows - t_beg;
            if (w_cnt > POS_WIN) w_cnt = POS_WIN;
            AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(w_cnt * 4), 0, 0, 0};
            AscendC::DataCopyPad(posWin, posG[t_beg], cpPos, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            pos_win_beg = t_beg;
            pos_win_end = t_beg + w_cnt;
        }

        int32_t s0 = 0;
        if (!Q4GdnConvCheckFastTile(qslBuf, posWin, num_seqs, pos_win_beg, t_beg, cnt, s0)) {
            int32_t s = s0;
            int32_t p_off = t_beg - pos_win_beg;
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t t = t_beg + j;
                while (s + 1 < num_seqs && t >= qslBuf.GetValue(s + 1)) {
                    ++s;
                }
                int32_t q0 = qslBuf.GetValue(s);
                int32_t rel = t - q0;
                int32_t pos = posWin.GetValue(p_off + j);
                int32_t slot = slotBuf.GetValue(s);
                int64_t st_base = static_cast<int64_t>(slot) * 3 * conv_dim + c_off;

                bool zero_tap[4];
                for (int32_t k = 0; k < 4; ++k) {
                    int32_t lag = 3 - k;
                    zero_tap[k] = (pos < lag);
                    if (!zero_tap[k]) {
                        if (rel >= lag) {
                            AscendC::DataCopyPad(
                                xBf16_0[k * chunk],
                                inG[static_cast<int64_t>(t - lag) * proj_dim + c_off],
                                cpChunk,
                                padBf16);
                        } else {
                            int32_t st_idx = 3 + rel - lag;
                            AscendC::DataCopy(
                                xBf16_0[k * chunk],
                                stG[st_base + static_cast<int64_t>(st_idx) * conv_dim],
                                chunk);
                        }
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                if (zero_tap[0]) {
                    AscendC::Duplicate(accFp32, 0.0f, chunk);
                } else {
                    AscendC::Cast(tmpFp32, xBf16_0[0], AscendC::RoundMode::CAST_NONE, chunk);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(accFp32, tmpFp32, wFp32[0], chunk);
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t k = 1; k < 4; ++k) {
                    if (!zero_tap[k]) {
                        AscendC::Cast(
                            tmpFp32, xBf16_0[k * chunk], AscendC::RoundMode::CAST_NONE, chunk);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(tmpFp32, tmpFp32, wFp32[k * chunk], chunk);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(accFp32, accFp32, tmpFp32, chunk);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                VecSilu(accFp32, accFp32, tmpFp32, chunk);
                AscendC::Cast(outBf16_0[j * chunk], accFp32, AscendC::RoundMode::CAST_RINT, chunk);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            Q4GdnConvStoreTile(
                outG, outBf16_0, t_beg, cnt, c_off, conv_dim, chunk, n_chunks, out_gap_bytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            ++task;
            continue;
        }

        // Find maximal contiguous run of fast tiles in the same chunk & posWin.
        int32_t run_beg = task;
        int32_t run_end = task + 1;
        while (run_end < task_end && (run_end / n_t_tiles) == ck) {
            int32_t n_ti = run_end % n_t_tiles;
            int32_t n_tbeg = n_ti * TILE_T;
            int32_t n_cnt = num_rows - n_tbeg;
            if (n_cnt > TILE_T) n_cnt = TILE_T;
            if ((n_tbeg + n_cnt) > pos_win_end) break;
            int32_t dummy_s0 = 0;
            if (!Q4GdnConvCheckFastTile(
                    qslBuf, posWin, num_seqs, pos_win_beg, n_tbeg, n_cnt, dummy_s0)) {
                break;
            }
            ++run_end;
        }

        // 2-slot ping-pong MTE2 / V / MTE3 pipeline across [run_beg, run_end).
        bool x_v_done[2] = {false, false};
        bool out_busy[2] = {false, false};
        {
            int32_t r_tbeg = (run_beg % n_t_tiles) * TILE_T;
            int32_t r_cnt = num_rows - r_tbeg;
            if (r_cnt > TILE_T) r_cnt = TILE_T;
            Q4GdnConvLoadFastTile(
                inG, xBf16_0, r_tbeg, r_cnt, c_off, proj_dim, chunk, in_gap_bytes, 0);
        }

        for (int32_t r_task = run_beg; r_task < run_end; ++r_task) {
            int32_t slot = (r_task - run_beg) & 1;
            int32_t nxt = slot ^ 1;
            if (r_task + 1 < run_end) {
                if (x_v_done[nxt]) {
                    Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                    x_v_done[nxt] = false;
                }
                int32_t n_tbeg = ((r_task + 1) % n_t_tiles) * TILE_T;
                int32_t n_cnt = num_rows - n_tbeg;
                if (n_cnt > TILE_T) n_cnt = TILE_T;
                auto& dstX = (nxt == 0) ? xBf16_0 : xBf16_1;
                Q4GdnConvLoadFastTile(
                    inG, dstX, n_tbeg, n_cnt, c_off, proj_dim, chunk, in_gap_bytes, nxt);
            }

            Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(slot);
            if (out_busy[slot]) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(slot);
                out_busy[slot] = false;
            }

            int32_t r_ti = r_task % n_t_tiles;
            int32_t r_tbeg = r_ti * TILE_T;
            int32_t r_cnt = num_rows - r_tbeg;
            if (r_cnt > TILE_T) r_cnt = TILE_T;
            auto& xBuf = (slot == 0) ? xBf16_0 : xBf16_1;
            auto& oBuf = (slot == 0) ? outBf16_0 : outBf16_1;

            for (int32_t sub = 0; sub < r_cnt; sub += SUB_T) {
                int32_t s_cnt = r_cnt - sub;
                if (s_cnt > SUB_T) s_cnt = SUB_T;
                int32_t n_sub = s_cnt * chunk;

                AscendC::Cast(tmpFp32, xBuf[sub * chunk], AscendC::RoundMode::CAST_NONE, n_sub);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < s_cnt; ++j) {
                    AscendC::Mul(accFp32[j * chunk], tmpFp32[j * chunk], wFp32[0], chunk);
                }
                AscendC::PipeBarrier<PIPE_V>();

                for (int32_t k = 1; k < 4; ++k) {
                    AscendC::Cast(
                        tmpFp32, xBuf[(sub + k) * chunk], AscendC::RoundMode::CAST_NONE, n_sub);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int32_t j = 0; j < s_cnt; ++j) {
                        AscendC::Mul(
                            tmpFp32[j * chunk], tmpFp32[j * chunk], wFp32[k * chunk], chunk);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accFp32, accFp32, tmpFp32, n_sub);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                VecSilu(accFp32, accFp32, tmpFp32, n_sub);
                AscendC::Cast(oBuf[sub * chunk], accFp32, AscendC::RoundMode::CAST_RINT, n_sub);
                AscendC::PipeBarrier<PIPE_V>();
            }

            Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(slot);
            x_v_done[slot] = true;
            Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(slot);
            Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(slot);
            Q4GdnConvStoreTile(
                outG, oBuf, r_tbeg, r_cnt, c_off, conv_dim, chunk, n_chunks, out_gap_bytes);
            Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(slot);
            out_busy[slot] = true;
        }

        if (x_v_done[0]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        if (x_v_done[1]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }
        if (out_busy[0]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
        if (out_busy[1]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        task = run_end;
    }
}

extern "C" __global__ __aicore__ void qwen4_gdn_conv1d_prefill_state(
    GM_ADDR qkvzba_gm,
    GM_ADDR conv_states_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    GM_ADDR apc_conv_states_gm,
    GM_ADDR apc_src_rows_gm,
    GM_ADDR apc_dst_ids_gm,
    int32_t num_seqs,
    int32_t num_apc_ckpts,
    int32_t conv_dim,
    int32_t proj_dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_CHUNK = 1280;
    int32_t chunk = 256;
    if ((conv_dim % 1280) == 0) {
        chunk = 1280;
    } else if ((conv_dim % 640) == 0) {
        chunk = 640;
    } else if ((conv_dim % 512) == 0) {
        chunk = 512;
    }
    int32_t n_chunks = conv_dim / chunk;
    int32_t seq_tasks = num_seqs * n_chunks;
    int32_t total = seq_tasks + num_apc_ckpts * n_chunks;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || n_chunks <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto stBf16 = Q4UbAlloc<bfloat16_t>(ub, 3 * MAX_CHUNK, off);   // 7.5 KB
    auto xBf16 = Q4UbAlloc<bfloat16_t>(ub, MAX_CHUNK, off);        // 2.5 KB
    auto zeroBf16 = Q4UbAlloc<bfloat16_t>(ub, MAX_CHUNK, off);     // 2.5 KB
    auto tmpFp32 = Q4UbAlloc<float>(ub, MAX_CHUNK, off);           // 5.0 KB
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);                 // 64 B

    AscendC::GlobalTensor<bfloat16_t> inG, stG, apcStG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG, apcSrcG, apcDstG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    stG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_states_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    if (num_apc_ckpts > 0 && apc_conv_states_gm != nullptr && apc_src_rows_gm != nullptr &&
        apc_dst_ids_gm != nullptr) {
        apcStG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(apc_conv_states_gm));
        apcSrcG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(apc_src_rows_gm));
        apcDstG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(apc_dst_ids_gm));
    }

    AscendC::Duplicate(tmpFp32, 0.0f, chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(zeroBf16, tmpFp32, AscendC::RoundMode::CAST_RINT, chunk);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cpChunk{1, static_cast<uint32_t>(chunk * 2), 0, 0, 0};
    AscendC::DataCopyExtParams cp3Rows{
        3u,
        static_cast<uint32_t>(chunk * 2),
        static_cast<uint32_t>((proj_dim - chunk) * 2),
        0u,
        0u};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    for (int32_t task = bid; task < total; task += nblocks) {
        if (task >= seq_tasks) {
            // Fused APC conv checkpoint save: copy 3 contiguous rows [abs_row-2..abs_row] -> apcStG[cid]
            int32_t a_task = task - seq_tasks;
            int32_t c = a_task / n_chunks;
            int32_t ck = a_task % n_chunks;
            int32_t c_off = ck * chunk;
            AscendC::DataCopyPad(i32Buf, apcSrcG[c], cp1i32, pad32);
            AscendC::DataCopyPad(i32Buf[8], apcDstG[c], cp1i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t abs_row = i32Buf.GetValue(0);
            int32_t cid = i32Buf.GetValue(8);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            if (abs_row < 2 || cid < 0) {
                continue;
            }

            AscendC::DataCopyPad(
                stBf16,
                inG[static_cast<int64_t>(abs_row - 2) * proj_dim + c_off],
                cp3Rows,
                padBf16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            int64_t dst_base = static_cast<int64_t>(cid) * 3 * conv_dim + c_off;
            if (n_chunks == 1) {
                AscendC::DataCopy(apcStG[dst_base], stBf16, 3 * chunk);
            } else {
                for (int32_t j = 0; j < 3; ++j) {
                    AscendC::DataCopy(
                        apcStG[dst_base + static_cast<int64_t>(j) * conv_dim],
                        stBf16[j * chunk],
                        chunk);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            continue;
        }

        int32_t s = task / n_chunks;
        int32_t ck = task % n_chunks;
        int32_t c_off = ck * chunk;

        AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t q0 = i32Buf.GetValue(0);
        int32_t q1 = i32Buf.GetValue(1);
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        int64_t st_base = static_cast<int64_t>(slot) * 3 * conv_dim + c_off;
        if (n_chunks == 1) {
            AscendC::DataCopy(stBf16, stG[st_base], 3 * chunk);
        } else {
            for (int32_t j = 0; j < 3; ++j) {
                AscendC::DataCopy(
                    stBf16[j * chunk], stG[st_base + static_cast<int64_t>(j) * conv_dim], chunk);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        int32_t head = 0;
        int32_t start_rel = (q_len > 3) ? (q_len - 3) : 0;
        for (int32_t rel = start_rel; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            AscendC::DataCopyPad(
                xBf16, inG[static_cast<int64_t>(t) * proj_dim + c_off], cpChunk, padBf16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t pos = i32Buf.GetValue(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            if (pos == 0) {
                for (int32_t j = 0; j < 3; ++j) {
                    AscendC::DataCopy(stBf16[j * chunk], zeroBf16, chunk);
                }
                AscendC::PipeBarrier<PIPE_V>();
                head = 0;
            }
            AscendC::DataCopy(stBf16[head * chunk], xBf16, chunk);
            AscendC::PipeBarrier<PIPE_V>();
            head = (head + 1) % 3;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if (n_chunks == 1 && head == 0) {
            AscendC::DataCopy(stG[st_base], stBf16, 3 * chunk);
        } else {
            for (int32_t j = 0; j < 3; ++j) {
                int32_t phys = (head + j) % 3;
                AscendC::DataCopy(
                    stG[st_base + static_cast<int64_t>(j) * conv_dim],
                    stBf16[phys * chunk],
                    chunk);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 10. Mega-Fused GDN Delta Recurrence + Q/K L2 Norm + Decay/Beta + Gated RMSNorm
//     Entire 128x128 FP32 SSM state (64 KB) stays resident in UB across all tokens!
//     qkvzba [T, proj_dim] = [Q(n_k*128) | K(n_k*128) | V(n_v*128) | Z(n_v*128) | B(n_v) | A(n_v)]
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_delta_recurrence_gated_norm(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR ssm_states_gm,
    GM_ADDR save_ssm_states_gm,
    GM_ADDR save_ssm_deltas_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR out_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    int32_t is_decode,
    int32_t has_save)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_seqs * n_v;
    if (bid >= total) return;

    constexpr int32_t CHUNK_T = 16;
    const bool use_delta_save =
        (has_save != 0 && save_ssm_states_gm != nullptr && save_ssm_deltas_gm != nullptr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 148 * 1024);
    uint32_t off = 0;
    // Native V-major S[Dv=128, Dk=128] (64 KB) + 32 KB half-row prod (aliased during chunk prep) + Brcb (4 KB)
    auto S = Q4UbAlloc<float>(ub, Q4_GDN_D * Q4_GDN_D, off);
    auto prod = Q4UbAlloc<float>(ub, Q4_GDN_D * 64, off);
    auto brcFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D * 8, off);
    auto qChunkFp32 = Q4UbAlloc<float>(ub, CHUNK_T * Q4_GDN_D, off);
    auto kChunkFp32 = Q4UbAlloc<float>(ub, CHUNK_T * Q4_GDN_D, off);
    auto vChunkBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK_T * Q4_GDN_D, off);
    auto zChunkBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK_T * Q4_GDN_D, off);
    auto outChunkBf16 = Q4UbAlloc<bfloat16_t>(ub, CHUNK_T * Q4_GDN_D, off);
    auto deltasBuf = Q4UbAlloc<float>(ub, 3 * Q4_GDN_DELTA_STRIDE, off);
    auto kvFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto red = Q4UbAlloc<float>(ub, 64, off);
    auto redQ = Q4UbAlloc<float>(ub, 2 * CHUNK_T, off);
    auto redK = Q4UbAlloc<float>(ub, 2 * CHUNK_T, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_GDN_D, off);
    auto vFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto zFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto yFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto nwFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto aLogBuf = Q4UbAlloc<float>(ub, 64, off);
    auto dtBuf = Q4UbAlloc<float>(ub, 64, off);
    auto posChunk = Q4UbAlloc<int32_t>(ub, CHUNK_T, off);
    auto bVec = Q4UbAlloc<float>(ub, CHUNK_T, off);
    auto aVec = Q4UbAlloc<float>(ub, CHUNK_T, off);
    auto betaVec = Q4UbAlloc<float>(ub, CHUNK_T, off);
    auto decayVec = Q4UbAlloc<float>(ub, CHUNK_T, off);
    auto tmpVec = Q4UbAlloc<float>(ub, CHUNK_T, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);

    // Alias dead `prod` (32 KB) during chunk prep:
    // [0..4KB) qChunkBf16, [4KB..8KB) kChunkBf16, [8KB..12KB) baChunkBf16, [16KB..24KB) baChunkFp32
    auto prodBf16 = prod.ReinterpretCast<bfloat16_t>();
    auto qChunkBf16 = prodBf16[0];
    auto kChunkBf16 = prodBf16[CHUNK_T * Q4_GDN_D];
    auto baChunkBf16 = prodBf16[2 * CHUNK_T * Q4_GDN_D];
    auto baChunkFp32 = prod[4 * 1024];

    AscendC::GlobalTensor<bfloat16_t> qkvG, qkvzbaG, outG;
    AscendC::GlobalTensor<float> ssmG, saveSsmG, saveDeltasG, aLogG, dtG, nwG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
    qkvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_conv_gm));
    qkvzbaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    ssmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_states_gm));
    aLogG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    dtG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    nwG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    if (has_save && save_ssm_states_gm != nullptr) {
        saveSsmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(save_ssm_states_gm));
    }
    if (use_delta_save) {
        saveDeltasG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(save_ssm_deltas_gm));
    }

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cpNvF32{1, static_cast<uint32_t>(n_v * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    // Load per-layer constants once per core (zero-init unused lanes before Vector Exp)
    AscendC::Duplicate(aLogBuf, 0.0f, 64);
    AscendC::Duplicate(dtBuf, 0.0f, 64);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(nwFp32, nwG, Q4_GDN_D);
    AscendC::DataCopyPad(aLogBuf, aLogG[0], cpNvF32, padF32);
    AscendC::DataCopyPad(dtBuf, dtG[0], cpNvF32, padF32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    // Precompute -exp(a_log) into aLogBuf using Vector Exp!
    AscendC::Exp(aLogBuf, aLogBuf, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(aLogBuf, aLogBuf, -1.0f, 64);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float neg_exp_a[64], dt_b[64];
    for (int32_t h = 0; h < n_v; ++h) {
        neg_exp_a[h] = aLogBuf.GetValue(h);
        dt_b[h] = dtBuf.GetValue(h);
    }

    int32_t v_per_k = n_v / n_k;
    int32_t k_base_off = n_k * Q4_GDN_D;
    int32_t v_base_off = 2 * n_k * Q4_GDN_D;
    int32_t ba_col_off = conv_dim + n_v * Q4_GDN_D;
    int32_t ba_elems = 2 * n_v;
    int32_t ba_stride = (ba_elems + 15) & ~15;
    constexpr float Q_SCALE = 0.08838834764831845f;  // 128^-0.5

    AscendC::BinaryRepeatParams repMatVecHalf{1, 1, 1, 8, 16, 0};
    AscendC::BrcbRepeatParams brcParams{1, 8};
    AscendC::BinaryRepeatParams repOuter{1, 1, 0, 16, 0, 1};

    float sp_raw[CHUNK_T];
    float beta_arr[CHUNK_T];
    float decay_arr[CHUNK_T];
    int32_t pos_arr[CHUNK_T];

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t s = task / n_v;
        int32_t vh = task % n_v;
        int32_t kh = vh / v_per_k;

        int32_t q0 = s, q1 = s + 1;
        if (!is_decode) {
            AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            q0 = i32Buf.GetValue(0);
            q1 = i32Buf.GetValue(1);
        }
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        const int64_t ssm_off = (static_cast<int64_t>(slot) * n_v + vh) * (Q4_GDN_D * Q4_GDN_D);
        const bool do_delta_save = (use_delta_save && q_len > 1);
        const int64_t sv_s0_off = (static_cast<int64_t>(s) * n_v + vh) * (Q4_GDN_D * Q4_GDN_D);
        const int64_t sv_d_base =
            (static_cast<int64_t>(s) * n_v + vh) * (3 * Q4_GDN_DELTA_STRIDE);

        if (q_len <= 8) {
            AscendC::DataCopy(S, ssmG[ssm_off], Q4_GDN_D * Q4_GDN_D);
            if (do_delta_save) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                AscendC::DataCopy(saveSsmG[sv_s0_off], S, Q4_GDN_D * Q4_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            AscendC::DataCopyExtParams cp2NvBf16{1, static_cast<uint32_t>(ba_elems * 2), 0, 0, 0};
            AscendC::DataCopyExtParams cp128Bf16{1, 256u, 0, 0, 0};
            auto qBf16 = qChunkBf16;
            auto kBf16 = kChunkBf16;
            auto vBf16 = vChunkBf16;
            auto zBf16 = zChunkBf16;
            auto qFp32 = qChunkFp32;
            auto kFp32 = kChunkFp32;
            auto baBf16 = baChunkBf16;
            auto baFp32 = baChunkFp32;
            auto scVec = bVec;
            auto scTmp = aVec;
            AscendC::Duplicate(scVec, 0.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            bool s0_save_pending = do_delta_save;

            for (int32_t rel = 0; rel < q_len; ++rel) {
                int32_t t = q0 + rel;
                AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
                int64_t c_row = static_cast<int64_t>(t) * conv_dim;
                int64_t p_row = static_cast<int64_t>(t) * proj_dim;
                AscendC::DataCopy(qBf16, qkvG[c_row + kh * Q4_GDN_D], Q4_GDN_D);
                AscendC::DataCopy(kBf16, qkvG[c_row + k_base_off + kh * Q4_GDN_D], Q4_GDN_D);
                AscendC::DataCopy(vBf16, qkvG[c_row + v_base_off + vh * Q4_GDN_D], Q4_GDN_D);
                AscendC::DataCopyPad(
                    zBf16, qkvzbaG[p_row + conv_dim + vh * Q4_GDN_D], cp128Bf16, padBf16);
                AscendC::DataCopyPad(baBf16, qkvzbaG[p_row + ba_col_off], cp2NvBf16, padBf16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                int32_t pos = i32Buf.GetValue(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::Cast(vFp32, vBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::Cast(zFp32, zBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::Cast(baFp32, baBf16, AscendC::RoundMode::CAST_NONE, 128);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(tmpFp32, qFp32, qFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(red[0], tmpFp32, 64, 2, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpFp32, kFp32, kFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(red[8], tmpFp32, 64, 2, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float q_norm = Q_SCALE / sqrt(red.GetValue(0) + red.GetValue(1) + 1.0e-6f);
                float k_norm = 1.0f / sqrt(red.GetValue(8) + red.GetValue(9) + 1.0e-6f);
                float b_raw = baFp32.GetValue(vh);
                float a_raw = baFp32.GetValue(n_v + vh);
                float sp_in = a_raw + dt_b[vh];

                scVec.SetValue(0, -b_raw);
                scVec.SetValue(1, (sp_in > 20.0f) ? 20.0f : sp_in);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

                AscendC::Muls(qFp32, qFp32, q_norm, Q4_GDN_D);
                AscendC::Muls(kFp32, kFp32, k_norm, Q4_GDN_D);
                AscendC::Exp(scTmp, scVec, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(scTmp, scTmp, 1.0f, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(scVec, scTmp, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Ln(scTmp, scTmp, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                float beta = scVec.GetValue(0);
                float sp = (sp_in > 20.0f) ? sp_in : scTmp.GetValue(1);
                scVec.SetValue(0, neg_exp_a[vh] * sp);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::Exp(scVec, scVec, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                float decay = scVec.GetValue(0);

                if (s0_save_pending) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    s0_save_pending = false;
                }
                if (pos == 0) {
                    AscendC::Duplicate(S[0], 0.0f, 8192);
                    AscendC::Duplicate(S[8192], 0.0f, 8192);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Muls(S[0], S[0], decay, 8192);
                AscendC::Muls(S[8192], S[8192], decay, 8192);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(prod, S[0], kFp32[0], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(prod, S[64], kFp32[64], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(kvFp32, prod, 64, Q4_GDN_D, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Sub(tmpFp32, vFp32, kvFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpFp32, tmpFp32, beta, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                if (do_delta_save && rel < q_len - 1 && rel < 3) {
                    int32_t d_off = rel * Q4_GDN_DELTA_STRIDE;
                    AscendC::Adds(deltasBuf[d_off], kFp32, 0.0f, Q4_GDN_D);
                    AscendC::Adds(deltasBuf[d_off + Q4_GDN_D], tmpFp32, 0.0f, Q4_GDN_D);
                    deltasBuf.SetValue(d_off + 2 * Q4_GDN_D, (pos == 0) ? -1.0f : decay);
                }

                AscendC::Brcb(brcFp32, tmpFp32, Q4_GDN_D / 8, brcParams);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(S[0], kFp32[0], brcFp32, 64, Q4_GDN_D, repOuter);
                AscendC::MulAddDst(S[64], kFp32[64], brcFp32, 64, Q4_GDN_D, repOuter);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(prod, S[0], qFp32[0], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(prod, S[64], qFp32[64], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(yFp32, prod, 64, Q4_GDN_D, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpFp32, yFp32, yFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(red, tmpFp32, 64, 2, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float inv_rms =
                    1.0f / sqrt((red.GetValue(0) + red.GetValue(1)) * (1.0f / 128.0f) + eps);

                AscendC::Muls(yFp32, yFp32, inv_rms, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(yFp32, yFp32, nwFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                if (gate_is_sigmoid) {
                    VecSigmoid(zFp32, zFp32, tmpFp32, Q4_GDN_D);
                } else {
                    VecSilu(zFp32, zFp32, tmpFp32, Q4_GDN_D);
                }
                AscendC::Mul(yFp32, yFp32, zFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(
                    outG[(static_cast<int64_t>(t) * n_v + vh) * Q4_GDN_D], outBf16, Q4_GDN_D);
                if (!do_delta_save && has_save && save_ssm_states_gm != nullptr && rel < q_len - 1 && rel < 4) {
                    int64_t sv_off = (static_cast<int64_t>(s * 4 + rel) * n_v + vh)
                        * (Q4_GDN_D * Q4_GDN_D);
                    AscendC::DataCopy(saveSsmG[sv_off], S, Q4_GDN_D * Q4_GDN_D);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (do_delta_save) {
                int32_t n_d = (q_len - 1 < 3) ? (q_len - 1) : 3;
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopy(saveDeltasG[sv_d_base], deltasBuf, n_d * Q4_GDN_DELTA_STRIDE);
            }
            AscendC::DataCopy(ssmG[ssm_off], S, Q4_GDN_D * Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        AscendC::DataCopy(S, ssmG[ssm_off], Q4_GDN_D * Q4_GDN_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        if (do_delta_save) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::DataCopy(saveSsmG[sv_s0_off], S, Q4_GDN_D * Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        for (int32_t rel0 = 0; rel0 < q_len; rel0 += CHUNK_T) {
            int32_t c_len = q_len - rel0;
            if (c_len > CHUNK_T) c_len = CHUNK_T;
            int32_t c_al = (c_len + 7) & ~7;
            int64_t t_base = static_cast<int64_t>(q0 + rel0);

            AscendC::Duplicate(baChunkBf16, static_cast<bfloat16_t>(0), c_len * ba_stride);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(c_len * 4), 0, 0, 0};
            AscendC::DataCopyExtParams cpBaChunk{
                static_cast<uint16_t>(c_len),
                static_cast<uint32_t>(ba_elems * 2),
                static_cast<uint32_t>((proj_dim - ba_elems) * 2),
                0,
                0};
            AscendC::DataCopyExtParams cpZChunk{
                static_cast<uint16_t>(c_len),
                256u,
                static_cast<uint32_t>((proj_dim - Q4_GDN_D) * 2),
                0,
                0};
            AscendC::DataCopyParams cpQkv128{
                static_cast<uint16_t>(c_len),
                static_cast<uint16_t>(Q4_GDN_D / 16),
                static_cast<uint16_t>((conv_dim - Q4_GDN_D) / 16),
                0};

            AscendC::DataCopyPad(posChunk, posG[t_base], cpPos, pad32);
            AscendC::DataCopyPad(
                baChunkBf16, qkvzbaG[t_base * proj_dim + ba_col_off], cpBaChunk, padBf16);
            AscendC::DataCopyPad(
                zChunkBf16,
                qkvzbaG[t_base * proj_dim + conv_dim + static_cast<int64_t>(vh) * Q4_GDN_D],
                cpZChunk,
                padBf16);
            AscendC::DataCopy(qChunkBf16, qkvG[t_base * conv_dim + kh * Q4_GDN_D], cpQkv128);
            AscendC::DataCopy(
                kChunkBf16, qkvG[t_base * conv_dim + k_base_off + kh * Q4_GDN_D], cpQkv128);
            AscendC::DataCopy(
                vChunkBf16, qkvG[t_base * conv_dim + v_base_off + vh * Q4_GDN_D], cpQkv128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(qChunkFp32, qChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * Q4_GDN_D);
            AscendC::Cast(kChunkFp32, kChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * Q4_GDN_D);
            AscendC::Cast(baChunkFp32, baChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * ba_stride);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(prod[0], qChunkFp32, qChunkFp32, c_len * Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(redQ, prod[0], 64, 2 * c_len, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(prod[0], kChunkFp32, kChunkFp32, c_len * Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(redK, prod[0], 64, 2 * c_len, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            for (int32_t j = 0; j < c_len; ++j) {
                pos_arr[j] = posChunk.GetValue(j);
                float b_raw = baChunkFp32.GetValue(j * ba_stride + vh);
                float a_raw = baChunkFp32.GetValue(j * ba_stride + n_v + vh);
                float sp_in = a_raw + dt_b[vh];
                sp_raw[j] = sp_in;
                bVec.SetValue(j, -b_raw);
                aVec.SetValue(j, (sp_in > 20.0f) ? 20.0f : sp_in);
                float q_norm =
                    Q_SCALE / sqrt(redQ.GetValue(2 * j) + redQ.GetValue(2 * j + 1) + 1.0e-6f);
                float k_norm =
                    1.0f / sqrt(redK.GetValue(2 * j) + redK.GetValue(2 * j + 1) + 1.0e-6f);
                AscendC::Muls(
                    qChunkFp32[j * Q4_GDN_D], qChunkFp32[j * Q4_GDN_D], q_norm, Q4_GDN_D);
                AscendC::Muls(
                    kChunkFp32[j * Q4_GDN_D], kChunkFp32[j * Q4_GDN_D], k_norm, Q4_GDN_D);
            }
            for (int32_t j = c_len; j < c_al; ++j) {
                bVec.SetValue(j, 0.0f);
                aVec.SetValue(j, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            AscendC::Exp(tmpVec, bVec, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpVec, tmpVec, 1.0f, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(betaVec, tmpVec, c_al);

            AscendC::Exp(tmpVec, aVec, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpVec, tmpVec, 1.0f, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(tmpVec, tmpVec, c_al);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            for (int32_t j = 0; j < c_len; ++j) {
                float sp = (sp_raw[j] > 20.0f) ? sp_raw[j] : tmpVec.GetValue(j);
                aVec.SetValue(j, neg_exp_a[vh] * sp);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(decayVec, aVec, c_al);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

            for (int32_t j = 0; j < c_len; ++j) {
                beta_arr[j] = betaVec.GetValue(j);
                decay_arr[j] = decayVec.GetValue(j);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t j = 0; j < c_len; ++j) {
                int32_t rel = rel0 + j;
                int32_t pos = pos_arr[j];
                float beta = beta_arr[j];
                float decay = decay_arr[j];
                auto qRow = qChunkFp32[j * Q4_GDN_D];
                auto kRow = kChunkFp32[j * Q4_GDN_D];

                if (pos == 0) {
                    AscendC::Duplicate(S[0], 0.0f, 8192);
                    AscendC::Duplicate(S[8192], 0.0f, 8192);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Cast(
                    vFp32, vChunkBf16[j * Q4_GDN_D], AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::Cast(
                    zFp32, zChunkBf16[j * Q4_GDN_D], AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::Muls(S[0], S[0], decay, 8192);
                AscendC::Muls(S[8192], S[8192], decay, 8192);
                AscendC::PipeBarrier<PIPE_V>();

                // kv = S @ k
                AscendC::Mul(prod, S[0], kRow[0], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(prod, S[64], kRow[64], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(kvFp32, prod, 64, Q4_GDN_D, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                // delta = (v - kv) * beta
                AscendC::Sub(tmpFp32, vFp32, kvFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpFp32, tmpFp32, beta, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                if (do_delta_save && rel < 3) {
                    int32_t d_off = rel * Q4_GDN_DELTA_STRIDE;
                    AscendC::Adds(deltasBuf[d_off], kRow, 0.0f, Q4_GDN_D);
                    AscendC::Adds(deltasBuf[d_off + Q4_GDN_D], tmpFp32, 0.0f, Q4_GDN_D);
                    deltasBuf.SetValue(d_off + 2 * Q4_GDN_D, (pos == 0) ? -1.0f : decay);
                }

                // S += outer(delta, k)
                AscendC::Brcb(brcFp32, tmpFp32, Q4_GDN_D / 8, brcParams);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(S[0], kRow[0], brcFp32, 64, Q4_GDN_D, repOuter);
                AscendC::MulAddDst(S[64], kRow[64], brcFp32, 64, Q4_GDN_D, repOuter);
                AscendC::PipeBarrier<PIPE_V>();

                // y = S @ q
                AscendC::Mul(prod, S[0], qRow[0], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(prod, S[64], qRow[64], 64, Q4_GDN_D, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(yFp32, prod, 64, Q4_GDN_D, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                // Exact Gated Output Norm
                AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(tmpFp32, yFp32, yFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(red, tmpFp32, 64, 2, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float inv_rms =
                    1.0f / sqrt((red.GetValue(0) + red.GetValue(1)) * (1.0f / 128.0f) + eps);

                AscendC::Muls(yFp32, yFp32, inv_rms, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(yFp32, yFp32, nwFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                if (gate_is_sigmoid) {
                    VecSigmoid(zFp32, zFp32, tmpFp32, Q4_GDN_D);
                } else {
                    VecSilu(zFp32, zFp32, tmpFp32, Q4_GDN_D);
                }
                AscendC::Mul(yFp32, yFp32, zFp32, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(
                    outChunkBf16[j * Q4_GDN_D], yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                if (!do_delta_save && has_save && save_ssm_states_gm != nullptr && rel < q_len - 1 && rel < 4) {
                    int64_t sv_off = (static_cast<int64_t>(s * 4 + rel) * n_v + vh)
                        * (Q4_GDN_D * Q4_GDN_D);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(saveSsmG[sv_off], S, Q4_GDN_D * Q4_GDN_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
            }

            AscendC::DataCopyParams cpOut128{
                static_cast<uint16_t>(c_len),
                static_cast<uint16_t>(Q4_GDN_D / 16),
                0,
                static_cast<uint16_t>((n_v * Q4_GDN_D - Q4_GDN_D) / 16)};
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outG[(t_base * n_v + vh) * Q4_GDN_D], outChunkBf16, cpOut128);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        // Write final updated FP32 SSM state (and deltas if enabled) back to HBM ONCE!
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if (do_delta_save) {
            int32_t n_d = (q_len - 1 < 3) ? (q_len - 1) : 3;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::DataCopy(saveDeltasG[sv_d_base], deltasBuf, n_d * Q4_GDN_DELTA_STRIDE);
        }
        AscendC::DataCopy(ssmG[ssm_off], S, Q4_GDN_D * Q4_GDN_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 11. GDN Prefill Prep (for CANN npu_chunk_gated_delta_rule):
//     L2-norms Q, K -> q_out [T, n_k, 128] BF16, k_out [T, n_k, 128] BF16,
//     copies V -> v_out [T, n_v, 128] BF16, computes beta [T, n_v] BF16 & g [T, n_v] FP32
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_prefill_prep(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR q_out_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    GM_ADDR beta_out_gm,
    GM_ADDR g_out_gm,
    int32_t num_rows,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto xBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_GDN_D, off);
    auto xFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto red = Q4UbAlloc<float>(ub, 16, off);
    auto aLogBuf = Q4UbAlloc<float>(ub, 64, off);
    auto dtBuf = Q4UbAlloc<float>(ub, 64, off);
    auto baBf16 = Q4UbAlloc<bfloat16_t>(ub, 128, off);
    auto baFp32 = Q4UbAlloc<float>(ub, 128, off);
    auto bFp32 = Q4UbAlloc<float>(ub, 64, off);
    auto aFp32 = Q4UbAlloc<float>(ub, 64, off);
    auto spFp32 = Q4UbAlloc<float>(ub, 64, off);
    auto betaBf16 = Q4UbAlloc<bfloat16_t>(ub, 64, off);
    auto vBuf = Q4UbAlloc<bfloat16_t>(ub, 64 * Q4_GDN_D, off);

    AscendC::GlobalTensor<bfloat16_t> cG, pG, qG, kG, vG, betaG;
    AscendC::GlobalTensor<float> aLogG, dtG, gG;
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_conv_gm));
    pG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_gm));
    kG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_out_gm));
    vG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_out_gm));
    betaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(beta_out_gm));
    aLogG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    dtG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g_out_gm));

    AscendC::DataCopyExtParams cpNvF32{1, static_cast<uint32_t>(n_v * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpNvBf16{1, static_cast<uint32_t>(n_v * 2), 0, 0, 0};
    AscendC::DataCopyExtParams cp2NvBf16{1, static_cast<uint32_t>(2 * n_v * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    AscendC::Duplicate(aLogBuf, 0.0f, 64);
    AscendC::Duplicate(dtBuf, 0.0f, 64);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopyPad(aLogBuf, aLogG[0], cpNvF32, padF32);
    AscendC::DataCopyPad(dtBuf, dtG[0], cpNvF32, padF32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Exp(aLogBuf, aLogBuf, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(aLogBuf, aLogBuf, -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();

    int32_t k_off = n_k * Q4_GDN_D;
    int32_t v_off = 2 * n_k * Q4_GDN_D;
    int32_t ba_off = conv_dim + n_v * Q4_GDN_D;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t c_row = static_cast<int64_t>(r) * conv_dim;
        int64_t p_row = static_cast<int64_t>(r) * proj_dim;
        // L2-norm Q and K (no scale here — scale=128^-0.5 passed to npu_chunk_gated_delta_rule)
        for (int32_t h = 0; h < n_k; ++h) {
            AscendC::DataCopy(xBf16, cG[c_row + h * Q4_GDN_D], Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, xFp32, xFp32, Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(red, tmpFp32, 64, 2, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float sc = 1.0f / sqrt(red.GetValue(0) + red.GetValue(1) + 1.0e-6f);
            AscendC::Muls(xFp32, xFp32, sc, Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(qG[(static_cast<int64_t>(r) * n_k + h) * Q4_GDN_D], xBf16, Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);

            AscendC::DataCopy(xBf16, cG[c_row + k_off + h * Q4_GDN_D], Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpFp32, xFp32, xFp32, Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(red, tmpFp32, 64, 2, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float ksc = 1.0f / sqrt(red.GetValue(0) + red.GetValue(1) + 1.0e-6f);
            AscendC::Muls(xFp32, xFp32, ksc, Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(kG[(static_cast<int64_t>(r) * n_k + h) * Q4_GDN_D], xBf16, Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }

        // Copy V [n_v * 128]
        int32_t v_elems = n_v * Q4_GDN_D;
        AscendC::DataCopy(vBuf, cG[c_row + v_off], v_elems);
        AscendC::DataCopyPad(baBf16, pG[p_row + ba_off], cp2NvBf16, padBf16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopy(vG[static_cast<int64_t>(r) * v_elems], vBuf, v_elems);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        // Cast full 128-elem 32B-aligned baBf16 -> baFp32, then split B[0..n_v-1] & A[n_v..2*n_v-1]
        AscendC::Cast(baFp32, baBf16, AscendC::RoundMode::CAST_NONE, 128);
        AscendC::Duplicate(bFp32, 0.0f, 64);
        AscendC::Duplicate(aFp32, 0.0f, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        for (int32_t h = 0; h < n_v; ++h) {
            bFp32.SetValue(h, baFp32.GetValue(h));
            aFp32.SetValue(h, baFp32.GetValue(n_v + h));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        // beta = bf16(sigmoid(b))
        VecSigmoid(bFp32, bFp32, spFp32, 64);
        AscendC::Cast(betaBf16, bFp32, AscendC::RoundMode::CAST_RINT, 64);
        // g = -exp(a_log) * softplus(a + dt_bias)
        AscendC::Add(aFp32, aFp32, dtBuf, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(spFp32, aFp32, 20.0f, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(spFp32, spFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(spFp32, spFp32, 1.0f, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Ln(spFp32, spFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(spFp32, spFp32, aFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(spFp32, spFp32, aLogBuf, 64);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopyPad(betaG[static_cast<int64_t>(r) * n_v], betaBf16, cpNvBf16);
        AscendC::DataCopyPad(gG[static_cast<int64_t>(r) * n_v], spFp32, cpNvF32);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

// ============================================================================
// 11b. Chunk-128 WY-Representation GDN Pack (Zero-Copy Direct-View Input Prep)
//      Reads contiguous slices q_in [T, n_k, 128], k_in [T, n_k, 128],
//      v_in [T, n_v, 128], beta_in [T, n_v], g_in [T, n_v] (T = n_chunks * 128)
//      directly into static WY NPUGraph chunk buffers [n_chunks, n_k/n_v, 128, 128].
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy_pack(
    GM_ADDR q_in_gm,
    GM_ADDR k_in_gm,
    GM_ADDR v_in_gm,
    GM_ADDR beta_in_gm,
    GM_ADDR g_in_gm,
    GM_ADDR q_nk_out_gm,
    GM_ADDR k_nk_out_gm,
    GM_ADDR k_beta_out_gm,
    GM_ADDR v_beta_out_gm,
    GM_ADDR k_decay_out_gm,
    GM_ADDR q_decay_out_gm,
    GM_ADDR g_cum_out_gm,
    GM_ADDR beta_out_gm,
    GM_ADDR g_last_exp_out_gm,
    int32_t n_chunks,
    int32_t n_k,
    int32_t n_v,
    float scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t C = 128;
    constexpr int32_t TILE_T = 16;
    constexpr int32_t MAX_NV = 32;
    int32_t total = n_chunks * n_v;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || n_k <= 0 || n_v <= 0 || n_v > MAX_NV) return;
    int32_t v_per_k = n_v / n_k;
    if (v_per_k <= 0) v_per_k = 1;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 120 * 1024);
    uint32_t off = 0;
    auto betaRawBf16 = Q4UbAlloc<bfloat16_t>(ub, C * MAX_NV, off);   // 8 KB
    auto betaRawFp32 = Q4UbAlloc<float>(ub, C * MAX_NV, off);        // 16 KB
    auto gRawFp32    = Q4UbAlloc<float>(ub, C * MAX_NV, off);        // 16 KB
    auto gCumUb      = Q4UbAlloc<float>(ub, C, off);
    auto betaUb      = Q4UbAlloc<float>(ub, C, off);
    auto diffUb      = Q4UbAlloc<float>(ub, C, off);
    auto expGUb      = Q4UbAlloc<float>(ub, C, off);
    auto expDiffUb   = Q4UbAlloc<float>(ub, C, off);
    auto betaExpGUb  = Q4UbAlloc<float>(ub, C, off);
    auto qScaleUb    = Q4UbAlloc<float>(ub, C, off);
    auto glOutF32    = Q4UbAlloc<float>(ub, 8, off);
    auto glOutBf16   = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto qTileBf16   = Q4UbAlloc<bfloat16_t>(ub, TILE_T * Q4_GDN_D, off);  // 4 KB
    auto kTileBf16   = Q4UbAlloc<bfloat16_t>(ub, TILE_T * Q4_GDN_D, off);  // 4 KB
    auto vTileBf16   = Q4UbAlloc<bfloat16_t>(ub, TILE_T * Q4_GDN_D, off);  // 4 KB
    auto out0Bf16    = Q4UbAlloc<bfloat16_t>(ub, TILE_T * Q4_GDN_D, off);  // 4 KB
    auto out1Bf16    = Q4UbAlloc<bfloat16_t>(ub, TILE_T * Q4_GDN_D, off);  // 4 KB
    auto out2Bf16    = Q4UbAlloc<bfloat16_t>(ub, TILE_T * Q4_GDN_D, off);  // 4 KB
    auto out3Bf16    = Q4UbAlloc<bfloat16_t>(ub, TILE_T * Q4_GDN_D, off);  // 4 KB
    auto qFp32       = Q4UbAlloc<float>(ub, TILE_T * Q4_GDN_D, off);       // 8 KB
    auto kFp32       = Q4UbAlloc<float>(ub, TILE_T * Q4_GDN_D, off);       // 8 KB
    auto vFp32       = Q4UbAlloc<float>(ub, TILE_T * Q4_GDN_D, off);       // 8 KB
    auto tmpFp32     = Q4UbAlloc<float>(ub, TILE_T * Q4_GDN_D, off);       // 8 KB

    AscendC::GlobalTensor<bfloat16_t> qInG, kInG, vInG, betaInG;
    AscendC::GlobalTensor<bfloat16_t> qNkG, kNkG, kBetaG, vBetaG, kDecG, qDecG, gLastExpG;
    AscendC::GlobalTensor<float> gInG, gCumOutG, betaOutG;
    qInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_in_gm));
    kInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_in_gm));
    vInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_in_gm));
    betaInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(beta_in_gm));
    gInG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g_in_gm));
    qNkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_nk_out_gm));
    kNkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_nk_out_gm));
    kBetaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_beta_out_gm));
    vBetaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_beta_out_gm));
    kDecG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_decay_out_gm));
    qDecG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_decay_out_gm));
    gCumOutG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g_cum_out_gm));
    betaOutG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta_out_gm));
    gLastExpG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g_last_exp_out_gm));

    AscendC::DataCopyExtParams cpBeta{1, static_cast<uint32_t>(C * n_v * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpG{1, static_cast<uint32_t>(C * n_v * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyExtParams cp1bf16{1, 2u, 0, 0, 0};
    AscendC::DataCopyParams cpQ{
        static_cast<uint16_t>(TILE_T), 8u, static_cast<uint16_t>((n_k - 1) * 8), 0u};
    AscendC::DataCopyParams cpV{
        static_cast<uint16_t>(TILE_T), 8u, static_cast<uint16_t>((n_v - 1) * 8), 0u};

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t c = task / n_v;
        int32_t hv = task % n_v;
        int32_t hk = hv / v_per_k;
        bool write_nk = ((hv % v_per_k) == 0);
        int64_t chunk_t0 = static_cast<int64_t>(c) * C;

        AscendC::DataCopyPad(betaRawBf16, betaInG[chunk_t0 * n_v], cpBeta, padBf16);
        AscendC::DataCopyPad(gRawFp32, gInG[chunk_t0 * n_v], cpG, padF32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(betaRawFp32, betaRawBf16, AscendC::RoundMode::CAST_NONE, C * n_v);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float acc = 0.0f;
        for (int32_t t = 0; t < C; ++t) {
            acc += gRawFp32.GetValue(t * n_v + hv);
            gCumUb.SetValue(t, acc);
            betaUb.SetValue(t, betaRawFp32.GetValue(t * n_v + hv));
        }
        float g_last = acc;
        for (int32_t t = 0; t < C; ++t) {
            float d = g_last - gCumUb.GetValue(t);
            if (d > 0.0f) d = 0.0f;
            diffUb.SetValue(t, d);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(expGUb, gCumUb, C);
        AscendC::Exp(expDiffUb, diffUb, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(betaExpGUb, betaUb, expGUb, C);
        AscendC::Muls(qScaleUb, expGUb, scale, C);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gCumOutG[static_cast<int64_t>(task) * C], gCumUb, C);
        AscendC::DataCopy(betaOutG[static_cast<int64_t>(task) * C], betaUb, C);

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        glOutF32.SetValue(0, expGUb.GetValue(C - 1));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Cast(glOutBf16, glOutF32, AscendC::RoundMode::CAST_RINT, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopyPad(gLastExpG[task], glOutBf16, cp1bf16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

        int64_t dst_nk_base = static_cast<int64_t>(c * n_k + hk) * C * Q4_GDN_D;
        int64_t dst_nv_base = static_cast<int64_t>(task) * C * Q4_GDN_D;
        for (int32_t tb = 0; tb < C / TILE_T; ++tb) {
            int64_t t0 = chunk_t0 + tb * TILE_T;
            int64_t q_off = (t0 * n_k + hk) * Q4_GDN_D;
            int64_t v_off = (t0 * n_v + hv) * Q4_GDN_D;
            AscendC::DataCopy(qTileBf16, qInG[q_off], cpQ);
            AscendC::DataCopy(kTileBf16, kInG[q_off], cpQ);
            AscendC::DataCopy(vTileBf16, vInG[v_off], cpV);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            if (write_nk) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                int64_t nk_off = dst_nk_base + static_cast<int64_t>(tb * TILE_T) * Q4_GDN_D;
                AscendC::DataCopy(qNkG[nk_off], qTileBf16, TILE_T * Q4_GDN_D);
                AscendC::DataCopy(kNkG[nk_off], kTileBf16, TILE_T * Q4_GDN_D);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(qFp32, qTileBf16, AscendC::RoundMode::CAST_NONE, TILE_T * Q4_GDN_D);
            AscendC::Cast(kFp32, kTileBf16, AscendC::RoundMode::CAST_NONE, TILE_T * Q4_GDN_D);
            AscendC::Cast(vFp32, vTileBf16, AscendC::RoundMode::CAST_NONE, TILE_T * Q4_GDN_D);
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t j = 0; j < TILE_T; ++j) {
                int32_t t = tb * TILE_T + j;
                AscendC::Muls(tmpFp32[j * Q4_GDN_D], kFp32[j * Q4_GDN_D], betaExpGUb.GetValue(t), Q4_GDN_D);
                AscendC::Muls(vFp32[j * Q4_GDN_D], vFp32[j * Q4_GDN_D], betaUb.GetValue(t), Q4_GDN_D);
                AscendC::Muls(qFp32[j * Q4_GDN_D], qFp32[j * Q4_GDN_D], qScaleUb.GetValue(t), Q4_GDN_D);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t j = 0; j < TILE_T; ++j) {
                int32_t t = tb * TILE_T + j;
                AscendC::Muls(kFp32[j * Q4_GDN_D], kFp32[j * Q4_GDN_D], expDiffUb.GetValue(t), Q4_GDN_D);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out0Bf16, tmpFp32, AscendC::RoundMode::CAST_RINT, TILE_T * Q4_GDN_D);
            AscendC::Cast(out1Bf16, vFp32, AscendC::RoundMode::CAST_RINT, TILE_T * Q4_GDN_D);
            AscendC::Cast(out2Bf16, kFp32, AscendC::RoundMode::CAST_RINT, TILE_T * Q4_GDN_D);
            AscendC::Cast(out3Bf16, qFp32, AscendC::RoundMode::CAST_RINT, TILE_T * Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            int64_t nv_off = dst_nv_base + static_cast<int64_t>(tb * TILE_T) * Q4_GDN_D;
            AscendC::DataCopy(kBetaG[nv_off], out0Bf16, TILE_T * Q4_GDN_D);
            AscendC::DataCopy(vBetaG[nv_off], out1Bf16, TILE_T * Q4_GDN_D);
            AscendC::DataCopy(kDecG[nv_off], out2Bf16, TILE_T * Q4_GDN_D);
            AscendC::DataCopy(qDecG[nv_off], out3Bf16, TILE_T * Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 11b-2. Fused Conv1d-to-WY Pack with Tail Zero-Padding
//        Fuses qwen4_gdn_prefill_prep + qwen4_gdn_wy_pack in ONE launch,
//        eliminating intermediate q_l2/k_l2/v_in/beta/g GM roundtrips and
//        zero-padding rows >= valid_tokens (q=k=v=beta=g=0, g_last_exp=1 on
//        empty chunks) so a single WY-K Parallel-Scan NPUGraph handles both
//        all full 128-token APC checkpoints and the final partial tail chunk.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy_pack_from_conv(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR q_nk_out_gm,
    GM_ADDR k_nk_out_gm,
    GM_ADDR k_beta_out_gm,
    GM_ADDR v_beta_out_gm,
    GM_ADDR k_decay_out_gm,
    GM_ADDR q_decay_out_gm,
    GM_ADDR g_cum_out_gm,
    GM_ADDR beta_out_gm,
    GM_ADDR g_last_exp_out_gm,
    GM_ADDR g_diag16_out_gm,
    GM_ADDR chunk_meta_gm,
    int32_t valid_tokens,
    int32_t n_chunks,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float scale,
    int32_t nk_mat_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t C = 128;
    constexpr int32_t TILE_T = 16;
    constexpr int32_t TILE_ELEMS = TILE_T * Q4_GDN_D;
    constexpr int32_t MAX_NV = 32;
    constexpr int32_t MAX_CHUNKS = 64;
    int32_t total = n_chunks * n_v;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || n_k <= 0 || n_v <= 0 || n_v > MAX_NV) return;
    const bool has_chunk_meta = (chunk_meta_gm != nullptr);
    if (has_chunk_meta && (n_chunks <= 0 || n_chunks > MAX_CHUNKS)) return;
    int32_t v_per_k = n_v / n_k;
    if (v_per_k <= 0) v_per_k = 1;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);
    uint32_t off = 0;
    auto aLogBuf     = Q4UbAlloc<float>(ub, 64, off);
    auto dtBuf       = Q4UbAlloc<float>(ub, 64, off);
    auto metaBuf     = Q4UbAlloc<int32_t>(ub, MAX_CHUNKS * 2, off);  // 512 B
    // 48 KB union: holds (baRawBf16, baRawFp32) before tile loop, and 2-slot MTE3 outputs during tile loop.
    auto baArena     = Q4UbAlloc<bfloat16_t>(ub, 24 * 1024, off);    // 48 KB
    auto baRawBf16   = baArena[0];                                   // 16 KB
    auto baRawFp32   = baArena[8 * 1024].ReinterpretCast<float>();   // 32 KB
    auto bFp32       = Q4UbAlloc<float>(ub, C, off);
    auto aFp32       = Q4UbAlloc<float>(ub, C, off);
    auto spFp32      = Q4UbAlloc<float>(ub, C, off);
    auto betaBf16    = Q4UbAlloc<bfloat16_t>(ub, C, off);
    auto gCumUb      = Q4UbAlloc<float>(ub, C, off);
    auto betaUb      = Q4UbAlloc<float>(ub, C, off);
    auto diffUb      = Q4UbAlloc<float>(ub, C, off);
    auto expGUb      = Q4UbAlloc<float>(ub, C, off);
    auto expDiffUb   = Q4UbAlloc<float>(ub, C, off);
    auto betaExpGUb  = Q4UbAlloc<float>(ub, C, off);
    auto qScaleUb    = Q4UbAlloc<float>(ub, C, off);
    auto rowSum      = Q4UbAlloc<float>(ub, 16, off);
    auto rowSqrt     = Q4UbAlloc<float>(ub, 16, off);
    auto rowNrTmp    = Q4UbAlloc<float>(ub, 16, off);
    auto scBrc       = Q4UbAlloc<float>(ub, TILE_T * 8, off);        // 512 B
    auto glOutF32    = Q4UbAlloc<float>(ub, 8, off);
    auto glOutBf16   = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto gDiag16Bf16 = Q4UbAlloc<bfloat16_t>(ub, 256, off);          // 512 B
    // 2-slot MTE2 inputs (24 KB)
    auto qTileBf16_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);   // 4 KB
    auto kTileBf16_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);   // 4 KB
    auto vTileBf16_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);   // 4 KB
    auto qTileBf16_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);   // 4 KB
    auto kTileBf16_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);   // 4 KB
    auto vTileBf16_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);   // 4 KB
    // V-pipe FP32 scratch (32 KB)
    auto qFp32       = Q4UbAlloc<float>(ub, TILE_ELEMS, off);        // 8 KB
    auto kFp32       = Q4UbAlloc<float>(ub, TILE_ELEMS, off);        // 8 KB
    auto vFp32       = Q4UbAlloc<float>(ub, TILE_ELEMS, off);        // 8 KB
    auto tmpFp32     = Q4UbAlloc<float>(ub, TILE_ELEMS, off);        // 8 KB
    // 2-slot MTE3 outputs aliased inside dead baArena (2 * 6 * 4 KB = 48 KB)
    auto out0Bf16_0  = baArena[0 * TILE_ELEMS];
    auto out1Bf16_0  = baArena[1 * TILE_ELEMS];
    auto out2Bf16_0  = baArena[2 * TILE_ELEMS];
    auto out3Bf16_0  = baArena[3 * TILE_ELEMS];
    auto qNkOut_0    = baArena[4 * TILE_ELEMS];
    auto kNkOut_0    = baArena[5 * TILE_ELEMS];
    auto out0Bf16_1  = baArena[6 * TILE_ELEMS];
    auto out1Bf16_1  = baArena[7 * TILE_ELEMS];
    auto out2Bf16_1  = baArena[8 * TILE_ELEMS];
    auto out3Bf16_1  = baArena[9 * TILE_ELEMS];
    auto qNkOut_1    = baArena[10 * TILE_ELEMS];
    auto kNkOut_1    = baArena[11 * TILE_ELEMS];

    AscendC::GlobalTensor<bfloat16_t> cG, pG;
    AscendC::GlobalTensor<bfloat16_t> qNkG, kNkG, kBetaG, vBetaG, kDecG, qDecG, gLastExpG, gDiag16G;
    AscendC::GlobalTensor<float> aLogG, dtG, gCumOutG, betaOutG;
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_conv_gm));
    pG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    aLogG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    dtG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    qNkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_nk_out_gm));
    kNkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_nk_out_gm));
    kBetaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_beta_out_gm));
    vBetaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_beta_out_gm));
    kDecG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_decay_out_gm));
    qDecG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_decay_out_gm));
    gCumOutG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g_cum_out_gm));
    betaOutG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta_out_gm));
    gLastExpG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g_last_exp_out_gm));
    const bool emit_cube_scan_io = (g_diag16_out_gm != nullptr);
    if (emit_cube_scan_io) {
        gDiag16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g_diag16_out_gm));
    }

    AscendC::DataCopyExtParams cpNvF32{1, static_cast<uint32_t>(n_v * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::DataCopyExtParams cp1bf16{1, 2u, 0, 0, 0};
    AscendC::BrcbRepeatParams brc2{1, 8};
    AscendC::BinaryRepeatParams repRowFold{1, 1, 1, 16, 16, 16};
    AscendC::BinaryRepeatParams repRowScale{1, 1, 0, 16, 16, 1};

    AscendC::Duplicate(aLogBuf, 0.0f, 64);
    AscendC::Duplicate(dtBuf, 0.0f, 64);
    AscendC::Duplicate(rowSum, 0.0f, TILE_T);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopyPad(aLogBuf, aLogG[0], cpNvF32, padF32);
    AscendC::DataCopyPad(dtBuf, dtG[0], cpNvF32, padF32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Exp(aLogBuf, aLogBuf, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(aLogBuf, aLogBuf, -1.0f, 64);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float neg_exp_a[MAX_NV];
    float dt_b[MAX_NV];
    for (int32_t h = 0; h < n_v; ++h) {
        neg_exp_a[h] = aLogBuf.GetValue(h);
        dt_b[h] = dtBuf.GetValue(h);
    }

    int32_t meta_t0[MAX_CHUNKS];
    int32_t meta_valid[MAX_CHUNKS];
    if (has_chunk_meta) {
        AscendC::GlobalTensor<int32_t> metaG;
        metaG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(chunk_meta_gm));
        AscendC::DataCopyExtParams cpMeta{1, static_cast<uint32_t>(n_chunks * 8), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
        AscendC::DataCopyPad(metaBuf, metaG[0], cpMeta, padI32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            meta_t0[ci] = metaBuf.GetValue(2 * ci);
            meta_valid[ci] = metaBuf.GetValue(2 * ci + 1);
        }
    }

    const int32_t k_off = n_k * Q4_GDN_D;
    const int32_t v_off = 2 * n_k * Q4_GDN_D;
    const int32_t ba_off = conv_dim + n_v * Q4_GDN_D;
    const int32_t ba_elems = 2 * n_v;
    const int32_t ba_row_stride = (ba_elems + 15) & ~15;
    const uint32_t ba_src_gap = static_cast<uint32_t>((proj_dim - ba_elems) * 2);
    const uint16_t conv_stride_blk = static_cast<uint16_t>((conv_dim - Q4_GDN_D) / 16);

    if (nk_mat_stride < C * Q4_GDN_D) nk_mat_stride = C * Q4_GDN_D;

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t c = task / n_v;
        int32_t hv = task % n_v;
        int32_t hk = hv / v_per_k;
        bool write_nk = ((hv % v_per_k) == 0);
        int64_t chunk_t0 = has_chunk_meta
            ? static_cast<int64_t>(meta_t0[c])
            : static_cast<int64_t>(c) * C;
        int32_t chunk_valid = has_chunk_meta
            ? meta_valid[c]
            : (valid_tokens - static_cast<int32_t>(chunk_t0));
        if (chunk_valid < 0) chunk_valid = 0;
        if (chunk_valid > C) chunk_valid = C;

        const bool write_kq_stack = (nk_mat_stride >= 2 * C * Q4_GDN_D);
        int64_t dst_q_nk_base = static_cast<int64_t>(c * n_k + hk) * nk_mat_stride;
        int64_t dst_k_nk_base = static_cast<int64_t>(c * n_k + hk) * (C * Q4_GDN_D);
        int64_t dst_nv_base = static_cast<int64_t>(task) * C * Q4_GDN_D;

        if (chunk_valid == 0) {
            AscendC::Duplicate(gCumUb, 0.0f, C);
            AscendC::Duplicate(betaUb, 0.0f, C);
            AscendC::Duplicate(tmpFp32, 0.0f, TILE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out0Bf16_0, tmpFp32, AscendC::RoundMode::CAST_RINT, TILE_ELEMS);
            glOutF32.SetValue(0, 1.0f);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Cast(glOutBf16, glOutF32, AscendC::RoundMode::CAST_RINT, 8);
            if (emit_cube_scan_io) {
                AscendC::Duplicate(gDiag16Bf16, static_cast<bfloat16_t>(0.0f), 256);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                bfloat16_t g1 = glOutBf16.GetValue(0);
                for (int32_t d = 0; d < 16; ++d) {
                    gDiag16Bf16.SetValue(d * 16 + d, g1);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            AscendC::DataCopy(gCumOutG[static_cast<int64_t>(task) * C], gCumUb, C);
            AscendC::DataCopy(betaOutG[static_cast<int64_t>(task) * C], betaUb, C);
            AscendC::DataCopyPad(gLastExpG[task], glOutBf16, cp1bf16);
            if (emit_cube_scan_io) {
                AscendC::DataCopy(gDiag16G[static_cast<int64_t>(task) * 256], gDiag16Bf16, 256);
            }
            for (int32_t tb = 0; tb < C / TILE_T; ++tb) {
                int64_t nv_off = dst_nv_base + static_cast<int64_t>(tb * TILE_T) * Q4_GDN_D;
                if (write_nk) {
                    int64_t q_off = dst_q_nk_base + static_cast<int64_t>(tb * TILE_T) * Q4_GDN_D;
                    int64_t k_off_c = dst_k_nk_base + static_cast<int64_t>(tb * TILE_T) * Q4_GDN_D;
                    AscendC::DataCopy(qNkG[q_off], out0Bf16_0, TILE_ELEMS);
                    AscendC::DataCopy(kNkG[k_off_c], out0Bf16_0, TILE_ELEMS);
                    if (write_kq_stack) {
                        AscendC::DataCopy(qNkG[q_off - C * Q4_GDN_D], out0Bf16_0, TILE_ELEMS);
                    }
                }
                AscendC::DataCopy(kBetaG[nv_off], out0Bf16_0, TILE_ELEMS);
                AscendC::DataCopy(vBetaG[nv_off], out0Bf16_0, TILE_ELEMS);
                AscendC::DataCopy(kDecG[nv_off], out0Bf16_0, TILE_ELEMS);
                AscendC::DataCopy(qDecG[nv_off], out0Bf16_0, TILE_ELEMS);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            continue;
        }

        // Load [chunk_valid, 2*n_v] BF16 (b, a) via single 2D DataCopyPad
        AscendC::DataCopyExtParams cpBa{
            static_cast<uint16_t>(chunk_valid),
            static_cast<uint32_t>(ba_elems * 2),
            ba_src_gap,
            0u,
            0u};
        AscendC::DataCopyPad(
            baRawBf16, pG[chunk_t0 * proj_dim + ba_off], cpBa, padBf16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(
            baRawFp32, baRawBf16, AscendC::RoundMode::CAST_NONE, chunk_valid * ba_row_stride);
        AscendC::Duplicate(bFp32, 0.0f, C);
        AscendC::Duplicate(aFp32, 0.0f, C);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (int32_t t = 0; t < chunk_valid; ++t) {
            int32_t row_off = t * ba_row_stride;
            bFp32.SetValue(t, baRawFp32.GetValue(row_off + hv));
            aFp32.SetValue(t, baRawFp32.GetValue(row_off + n_v + hv));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        // Vectorized beta = float(bf16(sigmoid(b))) and g = -exp(a_log) * softplus(a + dt_bias)
        VecSigmoid(bFp32, bFp32, spFp32, C);
        AscendC::Cast(betaBf16, bFp32, AscendC::RoundMode::CAST_RINT, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(betaUb, betaBf16, AscendC::RoundMode::CAST_NONE, C);

        AscendC::Adds(aFp32, aFp32, dt_b[hv], C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(spFp32, aFp32, 20.0f, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(spFp32, spFp32, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(spFp32, spFp32, 1.0f, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Ln(spFp32, spFp32, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(spFp32, spFp32, aFp32, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(spFp32, spFp32, neg_exp_a[hv], C);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        // Zero tail positions [chunk_valid..C-1] so trailing padded tokens are an exact identity
        for (int32_t t = chunk_valid; t < C; ++t) {
            betaUb.SetValue(t, 0.0f);
            spFp32.SetValue(t, 0.0f);
        }
        float acc = 0.0f;
        for (int32_t t = 0; t < C; ++t) {
            acc += spFp32.GetValue(t);
            gCumUb.SetValue(t, acc);
        }
        float g_last = acc;
        for (int32_t t = 0; t < C; ++t) {
            float d = g_last - gCumUb.GetValue(t);
            if (d > 0.0f) d = 0.0f;
            diffUb.SetValue(t, d);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(expGUb, gCumUb, C);
        AscendC::Exp(expDiffUb, diffUb, C);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(betaExpGUb, betaUb, expGUb, C);
        if (emit_cube_scan_io) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(betaExpGUb, betaExpGUb, -1.0f, C);
        }
        AscendC::Muls(qScaleUb, expGUb, scale, C);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gCumOutG[static_cast<int64_t>(task) * C], gCumUb, C);
        AscendC::DataCopy(betaOutG[static_cast<int64_t>(task) * C], betaUb, C);

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        glOutF32.SetValue(0, expGUb.GetValue(C - 1));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Cast(glOutBf16, glOutF32, AscendC::RoundMode::CAST_RINT, 8);
        if (emit_cube_scan_io) {
            AscendC::Duplicate(gDiag16Bf16, static_cast<bfloat16_t>(0.0f), 256);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            bfloat16_t g_val = glOutBf16.GetValue(0);
            for (int32_t d = 0; d < 16; ++d) {
                gDiag16Bf16.SetValue(d * 16 + d, g_val);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopyPad(gLastExpG[task], glOutBf16, cp1bf16);
        if (emit_cube_scan_io) {
            AscendC::DataCopy(gDiag16G[static_cast<int64_t>(task) * 256], gDiag16Bf16, 256);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

        // 2-slot ping-pong tile loop (pure V-pipe Brcb+Mul scaling, zero V_S/S_V stalls)
        constexpr int32_t kNumTiles = C / TILE_T;
        bool mte3_v_pend[2] = {false, false};
        bool mte3_mte2_pend[2] = {false, false};

        // Prefetch tile 0 into slot 0 (chunk_valid > 0 guarantees tile 0 has >= 1 valid token)
        {
            int32_t tv0 = (chunk_valid > TILE_T) ? TILE_T : chunk_valid;
            int64_t c_row0 = chunk_t0 * conv_dim;
            AscendC::DataCopyParams cpConv0{
                static_cast<uint16_t>(tv0), 8u, conv_stride_blk, 0u};
            AscendC::DataCopy(qTileBf16_0, cG[c_row0 + hk * Q4_GDN_D], cpConv0);
            AscendC::DataCopy(kTileBf16_0, cG[c_row0 + k_off + hk * Q4_GDN_D], cpConv0);
            AscendC::DataCopy(vTileBf16_0, cG[c_row0 + v_off + hv * Q4_GDN_D], cpConv0);
            Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(0);
        }

        for (int32_t tb = 0; tb < kNumTiles; ++tb) {
            int32_t cur = tb & 1;
            int32_t nxt = cur ^ 1;
            int32_t t_rel = tb * TILE_T;
            int32_t tile_valid = chunk_valid - t_rel;
            if (tile_valid < 0) tile_valid = 0;
            if (tile_valid > TILE_T) tile_valid = TILE_T;
            int64_t nv_off = dst_nv_base + static_cast<int64_t>(t_rel) * Q4_GDN_D;
            int64_t q_nk_off = dst_q_nk_base + static_cast<int64_t>(t_rel) * Q4_GDN_D;
            int64_t k_nk_off = dst_k_nk_base + static_cast<int64_t>(t_rel) * Q4_GDN_D;

            // Prefetch next valid tile into slot `nxt` before running V-pipe on `cur`
            if (tb + 1 < kNumTiles) {
                int32_t nxt_valid = chunk_valid - (tb + 1) * TILE_T;
                if (nxt_valid > 0) {
                    if (nxt_valid > TILE_T) nxt_valid = TILE_T;
                    if (tb >= 1) {
                        Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                    }
                    int64_t c_row_n = (chunk_t0 + (tb + 1) * TILE_T) * conv_dim;
                    AscendC::DataCopyParams cpConvN{
                        static_cast<uint16_t>(nxt_valid), 8u, conv_stride_blk, 0u};
                    auto& qInN = (nxt == 0) ? qTileBf16_0 : qTileBf16_1;
                    auto& kInN = (nxt == 0) ? kTileBf16_0 : kTileBf16_1;
                    auto& vInN = (nxt == 0) ? vTileBf16_0 : vTileBf16_1;
                    AscendC::DataCopy(qInN, cG[c_row_n + hk * Q4_GDN_D], cpConvN);
                    AscendC::DataCopy(kInN, cG[c_row_n + k_off + hk * Q4_GDN_D], cpConvN);
                    AscendC::DataCopy(vInN, cG[c_row_n + v_off + hv * Q4_GDN_D], cpConvN);
                    Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(nxt);
                }
            }

            if (mte3_v_pend[cur]) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
                mte3_v_pend[cur] = false;
            }

            auto& out0 = (cur == 0) ? out0Bf16_0 : out0Bf16_1;
            auto& out1 = (cur == 0) ? out1Bf16_0 : out1Bf16_1;
            auto& out2 = (cur == 0) ? out2Bf16_0 : out2Bf16_1;
            auto& out3 = (cur == 0) ? out3Bf16_0 : out3Bf16_1;
            auto& qNkO = (cur == 0) ? qNkOut_0 : qNkOut_1;
            auto& kNkO = (cur == 0) ? kNkOut_0 : kNkOut_1;

            if (tile_valid == 0) {
                AscendC::Duplicate(tmpFp32, 0.0f, TILE_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out0, tmpFp32, AscendC::RoundMode::CAST_RINT, TILE_ELEMS);
                Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
                Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
                if (write_nk) {
                    AscendC::DataCopy(qNkG[q_nk_off], out0, TILE_ELEMS);
                    AscendC::DataCopy(kNkG[k_nk_off], out0, TILE_ELEMS);
                    if (write_kq_stack) {
                        AscendC::DataCopy(qNkG[q_nk_off - C * Q4_GDN_D], out0, TILE_ELEMS);
                    }
                }
                AscendC::DataCopy(kBetaG[nv_off], out0, TILE_ELEMS);
                AscendC::DataCopy(vBetaG[nv_off], out0, TILE_ELEMS);
                AscendC::DataCopy(kDecG[nv_off], out0, TILE_ELEMS);
                AscendC::DataCopy(qDecG[nv_off], out0, TILE_ELEMS);
            } else {
                auto& qIn = (cur == 0) ? qTileBf16_0 : qTileBf16_1;
                auto& kIn = (cur == 0) ? kTileBf16_0 : kTileBf16_1;
                auto& vIn = (cur == 0) ? vTileBf16_0 : vTileBf16_1;

                Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(cur);
                int32_t valid_elems = tile_valid * Q4_GDN_D;
                AscendC::Cast(qFp32, qIn, AscendC::RoundMode::CAST_NONE, valid_elems);
                AscendC::Cast(kFp32, kIn, AscendC::RoundMode::CAST_NONE, valid_elems);
                AscendC::Cast(vFp32, vIn, AscendC::RoundMode::CAST_NONE, valid_elems);
                if (tb + 2 < kNumTiles && (chunk_valid - (tb + 2) * TILE_T) > 0) {
                    Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
                }
                AscendC::PipeBarrier<PIPE_V>();

                // Vectorized L2-norm Q (zero V_S/S_V stalls)
                AscendC::Mul(tmpFp32, qFp32, qFp32, valid_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(
                    tmpFp32[0], tmpFp32[0], tmpFp32[64], 64, static_cast<uint8_t>(tile_valid),
                    repRowFold);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(
                    rowSum, tmpFp32, 64, static_cast<uint8_t>(tile_valid), 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(rowSum, rowSum, 1.0e-6f, TILE_T);
                AscendC::PipeBarrier<PIPE_V>();
                VecRsqrtExact(rowSum, rowSum, rowSqrt, rowNrTmp, TILE_T);
                AscendC::Brcb(scBrc, rowSum, 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(
                    qFp32[0], qFp32[0], scBrc, 64, static_cast<uint8_t>(tile_valid), repRowScale);
                AscendC::Mul(
                    qFp32[64], qFp32[64], scBrc, 64, static_cast<uint8_t>(tile_valid),
                    repRowScale);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qNkO, qFp32, AscendC::RoundMode::CAST_RINT, valid_elems);

                // Vectorized L2-norm K (zero V_S/S_V stalls)
                AscendC::Mul(tmpFp32, kFp32, kFp32, valid_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(
                    tmpFp32[0], tmpFp32[0], tmpFp32[64], 64, static_cast<uint8_t>(tile_valid),
                    repRowFold);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(
                    rowSum, tmpFp32, 64, static_cast<uint8_t>(tile_valid), 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(rowSum, rowSum, 1.0e-6f, TILE_T);
                AscendC::PipeBarrier<PIPE_V>();
                VecRsqrtExact(rowSum, rowSum, rowSqrt, rowNrTmp, TILE_T);
                AscendC::Brcb(scBrc, rowSum, 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(
                    kFp32[0], kFp32[0], scBrc, 64, static_cast<uint8_t>(tile_valid), repRowScale);
                AscendC::Mul(
                    kFp32[64], kFp32[64], scBrc, 64, static_cast<uint8_t>(tile_valid),
                    repRowScale);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(kNkO, kFp32, AscendC::RoundMode::CAST_RINT, valid_elems);
                AscendC::PipeBarrier<PIPE_V>();

                // Re-cast rounded BF16 Q/K -> FP32 so downstream scaling matches gdn_wy_pack
                AscendC::Cast(qFp32, qNkO, AscendC::RoundMode::CAST_NONE, valid_elems);
                AscendC::Cast(kFp32, kNkO, AscendC::RoundMode::CAST_NONE, valid_elems);
                if (tile_valid < TILE_T) {
                    int32_t pad_elems = (TILE_T - tile_valid) * Q4_GDN_D;
                    AscendC::Duplicate(qFp32[valid_elems], 0.0f, pad_elems);
                    AscendC::Duplicate(kFp32[valid_elems], 0.0f, pad_elems);
                    AscendC::Duplicate(vFp32[valid_elems], 0.0f, pad_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(
                        qNkO[valid_elems], qFp32[valid_elems], AscendC::RoundMode::CAST_RINT,
                        pad_elems);
                    AscendC::Cast(
                        kNkO[valid_elems], kFp32[valid_elems], AscendC::RoundMode::CAST_RINT,
                        pad_elems);
                }
                AscendC::PipeBarrier<PIPE_V>();

                // Vectorized Brcb + Mul row-wise scaling for k_beta, v_beta, q_decay, k_decay
                AscendC::Brcb(scBrc, betaExpGUb[t_rel], 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpFp32[0], kFp32[0], scBrc, 64, TILE_T, repRowScale);
                AscendC::Mul(tmpFp32[64], kFp32[64], scBrc, 64, TILE_T, repRowScale);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out0, tmpFp32, AscendC::RoundMode::CAST_RINT, TILE_ELEMS);

                AscendC::Brcb(scBrc, betaUb[t_rel], 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(vFp32[0], vFp32[0], scBrc, 64, TILE_T, repRowScale);
                AscendC::Mul(vFp32[64], vFp32[64], scBrc, 64, TILE_T, repRowScale);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out1, vFp32, AscendC::RoundMode::CAST_RINT, TILE_ELEMS);

                AscendC::Brcb(scBrc, expDiffUb[t_rel], 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(kFp32[0], kFp32[0], scBrc, 64, TILE_T, repRowScale);
                AscendC::Mul(kFp32[64], kFp32[64], scBrc, 64, TILE_T, repRowScale);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out2, kFp32, AscendC::RoundMode::CAST_RINT, TILE_ELEMS);

                AscendC::Brcb(scBrc, qScaleUb[t_rel], 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(qFp32[0], qFp32[0], scBrc, 64, TILE_T, repRowScale);
                AscendC::Mul(qFp32[64], qFp32[64], scBrc, 64, TILE_T, repRowScale);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out3, qFp32, AscendC::RoundMode::CAST_RINT, TILE_ELEMS);

                Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
                Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
                if (write_nk) {
                    AscendC::DataCopy(qNkG[q_nk_off], qNkO, TILE_ELEMS);
                    AscendC::DataCopy(kNkG[k_nk_off], kNkO, TILE_ELEMS);
                    if (write_kq_stack) {
                        AscendC::DataCopy(qNkG[q_nk_off - C * Q4_GDN_D], kNkO, TILE_ELEMS);
                    }
                }
                AscendC::DataCopy(kBetaG[nv_off], out0, TILE_ELEMS);
                AscendC::DataCopy(vBetaG[nv_off], out1, TILE_ELEMS);
                AscendC::DataCopy(kDecG[nv_off], out2, TILE_ELEMS);
                AscendC::DataCopy(qDecG[nv_off], out3, TILE_ELEMS);
            }

            if (tb + 2 < kNumTiles) {
                Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
                mte3_v_pend[cur] = true;
            } else {
                Q4SetFlagSlot<AscendC::HardEvent::MTE3_MTE2>(cur);
                mte3_mte2_pend[cur] = true;
            }
        }

        // Drain final MTE3 outputs before next task reloads baRawBf16 into aliased baArena
        // or executes chunk_valid==0 PIPE_V writes into out0Bf16_0.
        for (int32_t s = 0; s < 2; ++s) {
            if (mte3_mte2_pend[s]) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE3_MTE2>(s);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 11b-3. In-place WY Parallel-Scan Transition Prep:
//        M[m, i, j] = (i == j ? g_last_exp[m] : 0) - M[m, i, j]  (128x128 BF16)
//        Replaces eye*g_last_exp + neg_ + add_ (3 passes, 28 MB) with 1 pass.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy_neg_add_diag(
    GM_ADDR m_gm,
    GM_ADDR g_last_exp_gm,
    GM_ADDR keep_mask_gm,
    int32_t num_mats,
    int32_t n_v)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t C = 128;
    constexpr int32_t S = 32;
    constexpr int32_t STRIP = S * C;  // 4096 elems = 8 KB BF16 / 16 KB FP32
    constexpr int32_t MAX_MATS = 1024;
    constexpr int32_t MAX_CHUNKS = 128;
    int32_t total = num_mats * 4;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || num_mats <= 0 || num_mats > MAX_MATS) return;
    if (n_v <= 0) n_v = 1;
    int32_t n_chunks = (num_mats + n_v - 1) / n_v;
    const bool has_keep_mask = (keep_mask_gm != nullptr && n_chunks <= MAX_CHUNKS);

    // UB arena: 2 + 4 + 0.5 + 0.5 + 4 + 4 + 8 + 16 + 16 + 16 = 71 KB (< 76 KB).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 76 * 1024);
    uint32_t off = 0;
    auto gExpBf16   = Q4UbAlloc<bfloat16_t>(ub, MAX_MATS, off);    // 2 KB
    auto gExpFp32   = Q4UbAlloc<float>(ub, MAX_MATS, off);         // 4 KB
    auto kmBf16     = Q4UbAlloc<bfloat16_t>(ub, MAX_CHUNKS, off);  // 256 B
    auto kmFp32     = Q4UbAlloc<float>(ub, MAX_CHUNKS, off);       // 512 B
    auto eye32      = Q4UbAlloc<float>(ub, S * S, off);            // 4 KB
    auto diagTmp    = Q4UbAlloc<float>(ub, S * S, off);            // 4 KB
    auto zeroStrip  = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);       // 8 KB
    auto mIn_0      = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);       // 8 KB
    auto mIn_1      = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);       // 8 KB
    auto mOut_0     = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);       // 8 KB
    auto mOut_1     = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);       // 8 KB
    auto mFp32      = Q4UbAlloc<float>(ub, STRIP, off);            // 16 KB

    AscendC::GlobalTensor<bfloat16_t> mG, gG, kmG;
    mG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(m_gm));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g_last_exp_gm));
    if (has_keep_mask) {
        kmG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(keep_mask_gm));
    }

    // Preload all g_last_exp + keep_mask scalars once and build eye32/zeroStrip once per core.
    AscendC::DataCopyExtParams cpG{1, static_cast<uint32_t>(num_mats * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::DataCopyPad(gExpBf16, gG[0], cpG, padBf16);
    if (has_keep_mask) {
        AscendC::DataCopyExtParams cpKm{1, static_cast<uint32_t>(n_chunks * 2), 0, 0, 0};
        AscendC::DataCopyPad(kmBf16, kmG[0], cpKm, padBf16);
    }
    AscendC::Duplicate(eye32, 0.0f, S * S);
    if (has_keep_mask) {
        AscendC::Duplicate(zeroStrip, static_cast<bfloat16_t>(0.0f), STRIP);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    int32_t g_cnt = (num_mats + 7) & ~7;
    AscendC::Cast(gExpFp32, gExpBf16, AscendC::RoundMode::CAST_NONE, g_cnt);
    if (has_keep_mask) {
        int32_t km_cnt = (n_chunks + 7) & ~7;
        AscendC::Cast(kmFp32, kmBf16, AscendC::RoundMode::CAST_NONE, km_cnt);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    for (int32_t r = 0; r < S; ++r) {
        eye32.SetValue(r * S + r, 1.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    if (has_keep_mask) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    }

    AscendC::BinaryRepeatParams repAddDiag32{1, 1, 1, 16, 16, 4};

    // Prefetch first 8 KB strip into slot 0 (skip MTE2 read if keep_mask == 0).
    bool mte2_v_pend[2] = {false, false};
    bool v_mte2_pend[2] = {false, false};
    {
        float km0 = has_keep_mask ? kmFp32.GetValue((bid >> 2) / n_v) : 1.0f;
        if (km0 != 0.0f) {
            int64_t s_off0 = static_cast<int64_t>(bid) * STRIP;
            AscendC::DataCopy(mIn_0, mG[s_off0], STRIP);
            Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(0);
            mte2_v_pend[0] = true;
        }
    }

    bool mte3_v_pend[2] = {false, false};
    int32_t iter = 0;
    for (int32_t task = bid; task < total; task += nblocks, ++iter) {
        int32_t cur = iter & 1;
        int32_t nxt = cur ^ 1;
        int32_t next_task = task + nblocks;
        if (next_task < total) {
            float km_n = has_keep_mask ? kmFp32.GetValue((next_task >> 2) / n_v) : 1.0f;
            if (km_n != 0.0f) {
                if (v_mte2_pend[nxt]) {
                    Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                    v_mte2_pend[nxt] = false;
                }
                int64_t s_off_n = static_cast<int64_t>(next_task) * STRIP;
                auto& mInN = (nxt == 0) ? mIn_0 : mIn_1;
                AscendC::DataCopy(mInN, mG[s_off_n], STRIP);
                Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(nxt);
                mte2_v_pend[nxt] = true;
            }
        }

        int32_t mat = task >> 2;
        int32_t blk = task & 3;
        int64_t s_off = static_cast<int64_t>(task) * STRIP;
        float km = has_keep_mask ? kmFp32.GetValue(mat / n_v) : 1.0f;
        if (km == 0.0f) {
            AscendC::DataCopy(mG[s_off], zeroStrip, STRIP);
            continue;
        }

        float g_exp = gExpFp32.GetValue(mat);
        auto& mInC = (cur == 0) ? mIn_0 : mIn_1;
        auto& mOutC = (cur == 0) ? mOut_0 : mOut_1;

        if (mte2_v_pend[cur]) {
            Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(cur);
            mte2_v_pend[cur] = false;
        }
        AscendC::Cast(mFp32, mInC, AscendC::RoundMode::CAST_NONE, STRIP);
        if (task + 2 * nblocks < total) {
            Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
            v_mte2_pend[cur] = true;
        }
        AscendC::Muls(diagTmp, eye32, g_exp * km, S * S);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(mFp32, mFp32, -km, STRIP);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(mFp32[blk * S], mFp32[blk * S], diagTmp, 32u, S, repAddDiag32);
        AscendC::PipeBarrier<PIPE_V>();
        if (mte3_v_pend[cur]) {
            Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
            mte3_v_pend[cur] = false;
        }
        AscendC::Cast(mOutC, mFp32, AscendC::RoundMode::CAST_RINT, STRIP);
        Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
        Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);

        AscendC::DataCopy(mG[s_off], mOutC, STRIP);
        if (task + 2 * nblocks < total) {
            Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
            mte3_v_pend[cur] = true;
        }
    }
    for (int32_t s = 0; s < 2; ++s) {
        if (v_mte2_pend[s]) {
            Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(s);
        }
        if (mte3_v_pend[s]) {
            Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(s);
        }
    }
}

// ============================================================================
// 11c. Chunk-128 Block-16 Schur Prep & 8-Block-Wide 0-ULP Exact 16x16 Inversion
//      Grid: n_chunks * n_v tasks (1 full 128x128 matrix per task -> uniform load).
//      - Upper strips (blk=0..3) operate at causal half-width (16x64) with exact
//        exp(min(0, g_cum[i] - g_cum[j])) for 0-ULP bit-exact parity.
//      - All 8 diagonal 16x16 blocks invert simultaneously via pure-vector hardware
//        Gather + 64-wide T_lo/T_hi row-sweep with identical non-FMA Mul + binary-tree
//        Add order (1 Gather + 15 Brcb + 22 Mul + 45 Add vs 864 narrow ops),
//        preserving exact 0-ULP bit-for-bit FP32/BF16 parity with the legacy sweep.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy128_prep_schur(
    GM_ADDR kk_in_gm,
    GM_ADDR qk_in_gm,
    GM_ADDR g_cum_in_gm,
    GM_ADDR beta_in_gm,
    GM_ADDR qk_causal_out_gm,
    GM_ADDR t16_even_out_gm,
    GM_ADDR t16_odd_out_gm,
    GM_ADDR neg_b16_out_gm,
    GM_ADDR neg_b32_out_gm,
    GM_ADDR neg_b64_out_gm,
    int32_t n_chunks,
    int32_t n_k,
    int32_t n_v,
    float scale,
    int32_t nk_mat_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t C = 128;
    constexpr int32_t CH = 64;
    constexpr int32_t S = 16;
    constexpr int32_t STRIP = S * C;    // 2048 elements = 4 KB BF16 / 8 KB FP32
    constexpr int32_t HSTRIP = S * CH;  // 1024 elements = 2 KB BF16 / 4 KB FP32
    int32_t total = n_chunks * n_v;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || n_k <= 0 || n_v <= 0) return;
    int32_t v_per_k = n_v / n_k;
    if (v_per_k <= 0) v_per_k = 1;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 88 * 1024);
    uint32_t off = 0;
    // Constant masks & static Gather byte-offset table (12.84 KB)
    auto trilMask16    = Q4UbAlloc<float>(ub, S * S, off);         // 1 KB
    auto eyeLo         = Q4UbAlloc<float>(ub, S * 64, off);        // 4 KB
    auto eyeHi         = Q4UbAlloc<float>(ub, S * 64, off);        // 4 KB
    auto lColIdx       = Q4UbAlloc<uint32_t>(ub, 120 * 8, off);    // 3.84 KB
    // Per-matrix scalars (2 KB)
    auto gCumUb        = Q4UbAlloc<float>(ub, C, off);             // 512 B
    auto betaUb        = Q4UbAlloc<float>(ub, C, off);             // 512 B
    auto negGCum       = Q4UbAlloc<float>(ub, C, off);             // 512 B
    auto rowBrc        = Q4UbAlloc<float>(ub, S * 8, off);         // 512 B
    // 2-slot MTE2 strip inputs (16 KB)
    auto kkBf16_0      = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    auto qkBf16_0      = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    auto kkBf16_1      = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    auto qkBf16_1      = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    // 2-slot MTE3 strip outputs (16 KB)
    auto qkcBf16_0     = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    auto aNegBf16_0    = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    auto qkcBf16_1     = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    auto aNegBf16_1    = Q4UbAlloc<bfloat16_t>(ub, STRIP, off);    // 4 KB
    // Strip V-pipe FP32 scratch (24 KB; aliased as tLo/tHi, t16Fp32, lCol/brcCol post-loop)
    auto aFp32         = Q4UbAlloc<float>(ub, STRIP, off);         // 8 KB
    auto qkFp32        = Q4UbAlloc<float>(ub, STRIP, off);         // 8 KB
    auto diffFp32      = Q4UbAlloc<float>(ub, STRIP, off);         // 8 KB
    // 8-block 16x16 inversion extracted inputs + BF16 outputs (12 KB)
    auto negA16        = Q4UbAlloc<float>(ub, 8 * S * S, off);     // 8 KB
    auto t16EvenBf16   = Q4UbAlloc<bfloat16_t>(ub, 4 * S * S, off);// 2 KB
    auto t16OddBf16    = Q4UbAlloc<bfloat16_t>(ub, 4 * S * S, off);// 2 KB

    // Aliased inversion scratch inside dead strip buffers (aFp32, qkFp32, diffFp32)
    auto tLo     = aFp32[0];           // 16 x 64 float (4 KB)
    auto tHi     = aFp32[1024];        // 16 x 64 float (4 KB)
    auto prodLo  = qkFp32[0];          // 15 x 64 float (3.84 KB)
    auto prodHi  = qkFp32[1024];       // 15 x 64 float (3.84 KB)
    auto t16Fp32 = qkFp32[0];          // 8 x 256 float (8 KB; live after prodLo/prodHi)
    auto lRow    = diffFp32[0];        // 120 x 8 float (3.84 KB)
    auto brcRow  = diffFp32[1024];     // 15 x 64 float (3.84 KB)

    AscendC::GlobalTensor<bfloat16_t> kkG, qkG, qkcOutG, t16EvenG, t16OddG;
    AscendC::GlobalTensor<bfloat16_t> negB16G, negB32G, negB64G;
    AscendC::GlobalTensor<float> gCumG, betaG;
    kkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kk_in_gm));
    qkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qk_in_gm));
    gCumG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g_cum_in_gm));
    betaG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta_in_gm));
    qkcOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qk_causal_out_gm));
    t16EvenG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(t16_even_out_gm));
    t16OddG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(t16_odd_out_gm));
    negB16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(neg_b16_out_gm));
    negB32G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(neg_b32_out_gm));
    negB64G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(neg_b64_out_gm));

    // Precompute 16x16 lower-triangular mask, 8-block-wide I_16 halves, and Gather index table once per core
    AscendC::Duplicate(trilMask16, 0.0f, S * S);
    AscendC::Duplicate(eyeLo, 0.0f, S * 64);
    AscendC::Duplicate(eyeHi, 0.0f, S * 64);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (int32_t r = 0; r < S; ++r) {
        for (int32_t j = 0; j <= r; ++j) {
            trilMask16.SetValue(r * S + j, 1.0f);
        }
    }
    for (int32_t r = 0; r < 8; ++r) {
        for (int32_t b = 0; b < 8; ++b) {
            eyeLo.SetValue(r * 64 + b * 8 + r, 1.0f);
            eyeHi.SetValue((r + 8) * 64 + b * 8 + r, 1.0f);
        }
    }
    {
        int32_t row_idx = 0;
        for (int32_t r = 1; r < S; ++r) {
            for (int32_t j = 0; j < r; ++j) {
                uint32_t rc_bytes = static_cast<uint32_t>(r * S + j) * 4u;
                int32_t dst_off = row_idx * 8;
                for (int32_t b = 0; b < 8; ++b) {
                    lColIdx.SetValue(
                        dst_off + b, static_cast<uint32_t>(b * 256 * 4) + rc_bytes);
                }
                ++row_idx;
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    AscendC::DataCopyParams cpB16Half{16u, 1u, 3u, 0u};
    AscendC::DataCopyParams cpB32Half{16u, 2u, 2u, 0u};
    AscendC::DataCopyParams cpB16Full{16u, 1u, 7u, 0u};
    AscendC::DataCopyParams cpB32Full{16u, 2u, 6u, 0u};
    AscendC::DataCopyParams cpB64Full{16u, 4u, 4u, 0u};
    AscendC::BrcbRepeatParams brc2{1, 8};
    AscendC::UnaryRepeatParams repCastHalfIn{1, 1, 8, 8};
    AscendC::UnaryRepeatParams repCastHalfOut{1, 1, 8, 8};
    AscendC::BinaryRepeatParams repDiffAddHalf{1, 1, 0, 8, 0, 1};
    AscendC::BinaryRepeatParams repRowScaleHalf{1, 1, 0, 8, 8, 1};
    AscendC::BinaryRepeatParams repTrilMaskHalf{1, 1, 1, 8, 8, 2};
    AscendC::UnaryRepeatParams repExtractNegAHalf{1, 1, 2, 8};
    AscendC::BinaryRepeatParams repDiffAddFull{1, 1, 0, 16, 0, 1};
    AscendC::BinaryRepeatParams repRowScaleFull{1, 1, 0, 16, 16, 1};
    AscendC::BinaryRepeatParams repTrilMaskFull{1, 1, 1, 16, 16, 2};
    AscendC::UnaryRepeatParams repExtractNegAFull{1, 1, 2, 16};
    AscendC::UnaryRepeatParams repUnpackT16{1, 1, 2, 8};

    if (nk_mat_stride < C * C) nk_mat_stride = C * C;

    bool mte3_v_pend[2] = {false, false};
    bool t16_mte3_pend = false;
    int32_t mat_iter = 0;

    for (int32_t mat_id = bid; mat_id < total; mat_id += nblocks, ++mat_iter) {
        int32_t c = mat_id / n_v;
        int32_t hv = mat_id % n_v;
        int32_t hk = hv / v_per_k;
        int64_t nk_base = static_cast<int64_t>(c * n_k + hk) * nk_mat_stride;
        int64_t nv_base = static_cast<int64_t>(mat_id) * C * C;

        if (mat_iter > 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        }

        // Load g_cum and beta once per matrix + prefetch strip 0 (contiguous 4 KB) into slot 0
        AscendC::DataCopy(gCumUb, gCumG[static_cast<int64_t>(mat_id) * C], C);
        AscendC::DataCopy(betaUb, betaG[static_cast<int64_t>(mat_id) * C], C);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::DataCopy(kkBf16_0, kkG[nk_base], STRIP);
        AscendC::DataCopy(qkBf16_0, qkG[nk_base], STRIP);
        Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Muls(negGCum, gCumUb, -1.0f, C);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t blk = 0; blk < 8; ++blk) {
            int32_t cur = blk & 1;
            int32_t nxt = cur ^ 1;

            // Prefetch strip blk+1 into slot `nxt` (contiguous 4 KB bursts)
            if (blk + 1 < 8) {
                if (blk >= 1) {
                    Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                }
                int64_t nk_strip_n = nk_base + static_cast<int64_t>((blk + 1) * S) * C;
                auto& kkInN = (nxt == 0) ? kkBf16_0 : kkBf16_1;
                auto& qkInN = (nxt == 0) ? qkBf16_0 : qkBf16_1;
                AscendC::DataCopy(kkInN, kkG[nk_strip_n], STRIP);
                AscendC::DataCopy(qkInN, qkG[nk_strip_n], STRIP);
                Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(nxt);
            }

            int32_t r_base = blk * S;
            int64_t nv_strip = nv_base + static_cast<int64_t>(r_base) * C;
            auto& kkIn = (cur == 0) ? kkBf16_0 : kkBf16_1;
            auto& qkIn = (cur == 0) ? qkBf16_0 : qkBf16_1;
            auto& qkcO = (cur == 0) ? qkcBf16_0 : qkcBf16_1;
            auto& aNegO = (cur == 0) ? aNegBf16_0 : aNegBf16_1;

            Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(cur);
            if (blk < 4) {
                // Causal half-width (16x64) compute with exact 0-ULP Exp
                AscendC::Cast(
                    aFp32, kkIn, AscendC::RoundMode::CAST_NONE, 64u, S, repCastHalfIn);
                AscendC::Cast(
                    qkFp32, qkIn, AscendC::RoundMode::CAST_NONE, 64u, S, repCastHalfIn);
                if (blk + 2 < 8) {
                    Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
                }
                AscendC::Brcb(rowBrc, gCumUb[r_base], 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Add(diffFp32, negGCum, rowBrc, 64, S, repDiffAddHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(rowBrc, betaUb[r_base], 2, brc2);
                AscendC::Mins(diffFp32, diffFp32, 0.0f, HSTRIP);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(diffFp32, diffFp32, HSTRIP);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(qkFp32, qkFp32, diffFp32, HSTRIP);
                AscendC::Mul(aFp32, aFp32, diffFp32, HSTRIP);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(qkFp32, qkFp32, scale, HSTRIP);
                AscendC::Mul(aFp32, aFp32, rowBrc, 64, S, repRowScaleHalf);
                AscendC::PipeBarrier<PIPE_V>();

                // Causal mask on cols 0..63 + extract 16x16 diagonal into negA16[blk]
                AscendC::Mul(qkFp32[r_base], qkFp32[r_base], trilMask16, S, S, repTrilMaskHalf);
                int32_t hi_col = (blk + 1) * S;
                if (hi_col < CH) {
                    AscendC::Duplicate(
                        qkFp32[hi_col], 0.0f, static_cast<uint64_t>(CH - hi_col), S, 1, 8);
                }
                AscendC::Muls(
                    negA16[blk * S * S], aFp32[r_base], -1.0f, S, S, repExtractNegAHalf);

                if (mte3_v_pend[cur]) {
                    Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
                    mte3_v_pend[cur] = false;
                }
                AscendC::Cast(
                    qkcO[0], qkFp32, AscendC::RoundMode::CAST_RINT, 64u, S, repCastHalfOut);
                AscendC::Duplicate(
                    qkcO[CH], static_cast<bfloat16_t>(0.0f), 64u, S, 1, 8);
                if (blk > 0) {
                    AscendC::Muls(aFp32, aFp32, -1.0f, HSTRIP);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(aNegO, aFp32, AscendC::RoundMode::CAST_RINT, HSTRIP);
                }
                Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
                Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);

                AscendC::DataCopy(qkcOutG[nv_strip], qkcO, STRIP);
                if ((blk & 1) == 1) {
                    int64_t b16_idx = (static_cast<int64_t>(mat_id) * 4 + (blk >> 1)) * (S * S);
                    AscendC::DataCopy(negB16G[b16_idx], aNegO[(blk - 1) * S], cpB16Half);
                }
                if ((blk & 3) >= 2) {
                    int64_t b32_off =
                        (static_cast<int64_t>(mat_id) * 2 + (blk >> 2)) * (32 * 32)
                        + static_cast<int64_t>(blk & 1) * (16 * 32);
                    AscendC::DataCopy(negB32G[b32_off], aNegO, cpB32Half);
                }
            } else {
                // Full-width (16x128) for lower half blk = 4..7 with exact 0-ULP Exp
                AscendC::Cast(aFp32, kkIn, AscendC::RoundMode::CAST_NONE, STRIP);
                AscendC::Cast(qkFp32, qkIn, AscendC::RoundMode::CAST_NONE, STRIP);
                if (blk + 2 < 8) {
                    Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
                }
                AscendC::Brcb(rowBrc, gCumUb[r_base], 2, brc2);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Add(diffFp32[0], negGCum[0], rowBrc, 64, S, repDiffAddFull);
                AscendC::Add(diffFp32[64], negGCum[64], rowBrc, 64, S, repDiffAddFull);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(rowBrc, betaUb[r_base], 2, brc2);
                AscendC::Mins(diffFp32, diffFp32, 0.0f, STRIP);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(diffFp32, diffFp32, STRIP);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(qkFp32, qkFp32, diffFp32, STRIP);
                AscendC::Mul(aFp32, aFp32, diffFp32, STRIP);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(qkFp32, qkFp32, scale, STRIP);
                AscendC::Mul(aFp32[0], aFp32[0], rowBrc, 64, S, repRowScaleFull);
                AscendC::Mul(aFp32[64], aFp32[64], rowBrc, 64, S, repRowScaleFull);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(qkFp32[r_base], qkFp32[r_base], trilMask16, S, S, repTrilMaskFull);
                int32_t hi_col = (blk + 1) * S;
                if (hi_col < C) {
                    AscendC::Duplicate(
                        qkFp32[hi_col], 0.0f, static_cast<uint64_t>(C - hi_col), S, 1, 16);
                }
                AscendC::Muls(
                    negA16[blk * S * S], aFp32[r_base], -1.0f, S, S, repExtractNegAFull);

                if (mte3_v_pend[cur]) {
                    Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
                    mte3_v_pend[cur] = false;
                }
                AscendC::Cast(qkcO, qkFp32, AscendC::RoundMode::CAST_RINT, STRIP);
                AscendC::Muls(aFp32, aFp32, -1.0f, STRIP);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(aNegO, aFp32, AscendC::RoundMode::CAST_RINT, STRIP);
                Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
                Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);

                AscendC::DataCopy(qkcOutG[nv_strip], qkcO, STRIP);
                if ((blk & 1) == 1) {
                    int64_t b16_idx = (static_cast<int64_t>(mat_id) * 4 + (blk >> 1)) * (S * S);
                    AscendC::DataCopy(negB16G[b16_idx], aNegO[(blk - 1) * S], cpB16Full);
                }
                if ((blk & 3) >= 2) {
                    int64_t b32_off =
                        (static_cast<int64_t>(mat_id) * 2 + (blk >> 2)) * (32 * 32)
                        + static_cast<int64_t>(blk & 1) * (16 * 32);
                    AscendC::DataCopy(negB32G[b32_off], aNegO[(blk & ~3) * S], cpB32Full);
                }
                int64_t b64_off =
                    static_cast<int64_t>(mat_id) * (64 * 64)
                    + static_cast<int64_t>(blk - 4) * (16 * 64);
                AscendC::DataCopy(negB64G[b64_off], aNegO, cpB64Full);
            }

            Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
            mte3_v_pend[cur] = true;
        }

        // Gather strictly lower-triangular entries of all 8 blocks by row r=1..15, j=0..r-1
        // in 1 pure-vector hardware Gather (replaces 8x15 per-block Brcb & narrow 8-wide Mul/Add).
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(lRow, negA16, lColIdx, 0, 120 * 8);

        // 0-ULP bit-exact 8-block-wide 64-float SIMD row-sweep inversion (exact non-FMA Mul +
        // binary-tree Add order matching the legacy per-block sweep to 0 FP32 ULPs).
        AscendC::Adds(tLo, eyeLo, 0.0f, S * 64);
        AscendC::Adds(tHi, eyeHi, 0.0f, S * 64);
        AscendC::PipeBarrier<PIPE_V>();

        int32_t pair_off = 0;
        for (int32_t r = 1; r < S; ++r) {
            AscendC::Brcb(brcRow, lRow[pair_off * 8], static_cast<uint8_t>(r), brc2);
            AscendC::PipeBarrier<PIPE_V>();
            int32_t r_elems = r * 64;
            AscendC::Mul(prodLo, tLo, brcRow, r_elems);
            if (r >= 9) {
                AscendC::Mul(prodHi, tHi, brcRow, r_elems);
            }
            AscendC::PipeBarrier<PIPE_V>();
            int32_t cur_n = r;
            while (cur_n > 1) {
                int32_t half = cur_n >> 1;
                int32_t tail_off = (cur_n - half) * 64;
                int32_t cnt = half * 64;
                AscendC::Add(prodLo, prodLo, prodLo[tail_off], cnt);
                if (r >= 9) {
                    AscendC::Add(prodHi, prodHi, prodHi[tail_off], cnt);
                }
                AscendC::PipeBarrier<PIPE_V>();
                cur_n -= half;
            }
            AscendC::Add(tLo[r * 64], tLo[r * 64], prodLo, 64);
            if (r >= 9) {
                AscendC::Add(tHi[r * 64], tHi[r * 64], prodHi, 64);
            }
            AscendC::PipeBarrier<PIPE_V>();
            pair_off += r;
        }

        // Unpack [16, 8, 8] halves back to [8, 16, 16] and pack even/odd into 2 contiguous 2 KB bursts
        for (int32_t b = 0; b < 8; ++b) {
            AscendC::Adds(t16Fp32[b * 256 + 0], tLo[b * 8], 0.0f, 8u, S, repUnpackT16);
            AscendC::Adds(t16Fp32[b * 256 + 8], tHi[b * 8], 0.0f, 8u, S, repUnpackT16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (t16_mte3_pend) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            t16_mte3_pend = false;
        }
        for (int32_t p = 0; p < 4; ++p) {
            AscendC::Cast(
                t16EvenBf16[p * 256], t16Fp32[(2 * p) * 256], AscendC::RoundMode::CAST_RINT, 256);
            AscendC::Cast(
                t16OddBf16[p * 256], t16Fp32[(2 * p + 1) * 256], AscendC::RoundMode::CAST_RINT, 256);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        int64_t t16_mat_off = static_cast<int64_t>(mat_id) * 4 * 256;
        AscendC::DataCopy(t16EvenG[t16_mat_off], t16EvenBf16, 4 * 256);
        AscendC::DataCopy(t16OddG[t16_mat_off], t16OddBf16, 4 * 256);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        t16_mte3_pend = true;
    }
    for (int32_t s = 0; s < 2; ++s) {
        if (mte3_v_pend[s]) {
            Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(s);
        }
    }
    if (t16_mte3_pend) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }
}

// ============================================================================
// 11d. Pack 2x2 Block Lower-Triangular Matrix [[L0, 0], [Off, L1]] (S in {16, 32, 64})
//      Double-buffered 2-slot ping-pong MTE2/MTE3 hardware 2D DMA packing.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy_pack_2x2_tril(
    GM_ADDR l0_gm,
    GM_ADDR l1_gm,
    GM_ADDR off_gm,
    GM_ADDR dst_even_gm,
    GM_ADDR dst_odd_gm,
    int32_t num_mats,
    int32_t S)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_mats || S <= 0 || S > 64 || (S & 15) != 0) return;

    const bool split_eo = (dst_odd_gm != nullptr);
    int32_t s2 = S * S;
    int32_t dst_stride = 4 * s2;
    uint16_t s_blk = static_cast<uint16_t>(S / 16);

    // UB arena: 2 * 3 * 8 KB + 8 KB = 56 KB (< 64 KB).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);
    uint32_t uoff = 0;
    auto l0Buf_0  = Q4UbAlloc<bfloat16_t>(ub, 4096, uoff);
    auto l1Buf_0  = Q4UbAlloc<bfloat16_t>(ub, 4096, uoff);
    auto offBuf_0 = Q4UbAlloc<bfloat16_t>(ub, 4096, uoff);
    auto l0Buf_1  = Q4UbAlloc<bfloat16_t>(ub, 4096, uoff);
    auto l1Buf_1  = Q4UbAlloc<bfloat16_t>(ub, 4096, uoff);
    auto offBuf_1 = Q4UbAlloc<bfloat16_t>(ub, 4096, uoff);
    auto zeroF32  = Q4UbAlloc<float>(ub, 2048, uoff);

    AscendC::Duplicate(zeroF32, 0.0f, s2 / 2);
    auto zeroBuf = zeroF32.ReinterpretCast<bfloat16_t>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    AscendC::GlobalTensor<bfloat16_t> l0G, l1G, offG, dstEvenG, dstOddG;
    l0G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(l0_gm));
    l1G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(l1_gm));
    offG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(off_gm));
    dstEvenG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst_even_gm));
    if (split_eo) {
        dstOddG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst_odd_gm));
    }

    AscendC::DataCopyParams cpQuad{static_cast<uint16_t>(S), s_blk, 0u, s_blk};

    // Prefetch first matrix into slot 0
    {
        int64_t src_off0 = static_cast<int64_t>(bid) * s2;
        AscendC::DataCopy(l0Buf_0, l0G[src_off0], s2);
        AscendC::DataCopy(l1Buf_0, l1G[src_off0], s2);
        AscendC::DataCopy(offBuf_0, offG[src_off0], s2);
        Q4SetFlagSlot<AscendC::HardEvent::MTE2_MTE3>(0);
    }

    int32_t iter = 0;
    for (int32_t n = bid; n < num_mats; n += nblocks, ++iter) {
        int32_t cur = iter & 1;
        int32_t nxt = cur ^ 1;
        int32_t next_n = n + nblocks;
        if (next_n < num_mats) {
            if (iter >= 1) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE3_MTE2>(nxt);
            }
            int64_t src_off_n = static_cast<int64_t>(next_n) * s2;
            auto& l0N = (nxt == 0) ? l0Buf_0 : l0Buf_1;
            auto& l1N = (nxt == 0) ? l1Buf_0 : l1Buf_1;
            auto& offN = (nxt == 0) ? offBuf_0 : offBuf_1;
            AscendC::DataCopy(l0N, l0G[src_off_n], s2);
            AscendC::DataCopy(l1N, l1G[src_off_n], s2);
            AscendC::DataCopy(offN, offG[src_off_n], s2);
            Q4SetFlagSlot<AscendC::HardEvent::MTE2_MTE3>(nxt);
        }

        auto& l0C = (cur == 0) ? l0Buf_0 : l0Buf_1;
        auto& l1C = (cur == 0) ? l1Buf_0 : l1Buf_1;
        auto& offC = (cur == 0) ? offBuf_0 : offBuf_1;
        Q4WaitFlagSlot<AscendC::HardEvent::MTE2_MTE3>(cur);

        if (split_eo && (n & 1) != 0) {
            int64_t d_base = static_cast<int64_t>(n >> 1) * dst_stride;
            AscendC::DataCopy(dstOddG[d_base], l0C, cpQuad);
            AscendC::DataCopy(dstOddG[d_base + S], zeroBuf, cpQuad);
            AscendC::DataCopy(dstOddG[d_base + 2 * s2], offC, cpQuad);
            AscendC::DataCopy(dstOddG[d_base + 2 * s2 + S], l1C, cpQuad);
        } else {
            int64_t d_base = static_cast<int64_t>(split_eo ? (n >> 1) : n) * dst_stride;
            AscendC::DataCopy(dstEvenG[d_base], l0C, cpQuad);
            AscendC::DataCopy(dstEvenG[d_base + S], zeroBuf, cpQuad);
            AscendC::DataCopy(dstEvenG[d_base + 2 * s2], offC, cpQuad);
            AscendC::DataCopy(dstEvenG[d_base + 2 * s2 + S], l1C, cpQuad);
        }
        if (n + 2 * nblocks < num_mats) {
            Q4SetFlagSlot<AscendC::HardEvent::MTE3_MTE2>(cur);
        }
    }
}

// ============================================================================
// 11e. Fused WY Output Add & Transpose:
//      y_out[c*128 + t, hv, :] = bf16(y1[c, hv, t, :] + y2[c, hv, t, :])
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy_unpack_add(
    GM_ADDR y1_gm,
    GM_ADDR y2_gm,
    GM_ADDR y_out_gm,
    int32_t n_chunks,
    int32_t n_v)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t C = 128;
    constexpr int32_t TILE_T = 16;
    constexpr int32_t TILE_ELEMS = TILE_T * Q4_GDN_D;
    int32_t total = n_chunks * n_v;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || n_v <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto y1Bf16  = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto y2Bf16  = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto y1Fp32  = Q4UbAlloc<float>(ub, TILE_ELEMS, off);       // 8 KB
    auto y2Fp32  = Q4UbAlloc<float>(ub, TILE_ELEMS, off);       // 8 KB

    AscendC::GlobalTensor<bfloat16_t> y1G, y2G, outG;
    y1G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y1_gm));
    y2G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y2_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_out_gm));

    AscendC::DataCopyParams cpOut{
        static_cast<uint16_t>(TILE_T), 8u, 0u, static_cast<uint16_t>((n_v - 1) * 8)};

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t c = task / n_v;
        int32_t hv = task % n_v;
        int64_t src_base = static_cast<int64_t>(task) * C * Q4_GDN_D;
        int64_t chunk_t0 = static_cast<int64_t>(c) * C;
        for (int32_t tb = 0; tb < C / TILE_T; ++tb) {
            int64_t s_off = src_base + static_cast<int64_t>(tb * TILE_T) * Q4_GDN_D;
            int64_t d_off = ((chunk_t0 + tb * TILE_T) * n_v + hv) * Q4_GDN_D;
            AscendC::DataCopy(y1Bf16, y1G[s_off], TILE_ELEMS);
            AscendC::DataCopy(y2Bf16, y2G[s_off], TILE_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(y1Fp32, y1Bf16, AscendC::RoundMode::CAST_NONE, TILE_ELEMS);
            AscendC::Cast(y2Fp32, y2Bf16, AscendC::RoundMode::CAST_NONE, TILE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(y1Fp32, y1Fp32, y2Fp32, TILE_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf16, y1Fp32, AscendC::RoundMode::CAST_RINT, TILE_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outG[d_off], outBf16, cpOut);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
}

// ============================================================================
// 11f. Fused WY Output Add + Gated RMSNorm with Tail Truncation:
//      Fuses qwen4_gdn_wy_unpack_add + qwen4_gdn_rmsnorm_gated in ONE TILE_T=16
//      pass, eliminating the y_chunk GM roundtrip and 1-row DataCopy stalls.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_wy_unpack_add_rmsnorm_gated(
    GM_ADDR y1_gm,
    GM_ADDR y2_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR out_gm,
    GM_ADDR chunk_meta_gm,
    int32_t valid_tokens,
    int32_t n_chunks,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t C = 128;
    constexpr int32_t TILE_T = 16;
    constexpr int32_t TILE_ELEMS = TILE_T * Q4_GDN_D;
    constexpr int32_t MAX_CHUNKS = 64;
    const bool has_chunk_meta = (chunk_meta_gm != nullptr);
    int32_t active_chunks = has_chunk_meta ? n_chunks : ((valid_tokens + C - 1) / C);
    if (active_chunks > n_chunks) active_chunks = n_chunks;
    int32_t total = active_chunks * n_v;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total || valid_tokens <= 0 || n_v <= 0) return;
    if (has_chunk_meta && (active_chunks <= 0 || active_chunks > MAX_CHUNKS)) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 80 * 1024);
    uint32_t off = 0;
    // 2-slot MTE2 inputs (24 KB)
    auto y1Bf16_0  = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto y2Bf16_0  = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto zBf16_0   = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto y1Bf16_1  = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto y2Bf16_1  = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto zBf16_1   = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    // 2-slot MTE3 outputs (8 KB)
    auto outBf16_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    auto outBf16_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_ELEMS, off);  // 4 KB
    // V-pipe FP32 scratch (33 KB)
    auto yFp32     = Q4UbAlloc<float>(ub, TILE_ELEMS, off);       // 8 KB
    auto y2Fp32    = Q4UbAlloc<float>(ub, TILE_ELEMS, off);       // 8 KB
    auto zFp32     = Q4UbAlloc<float>(ub, TILE_ELEMS, off);       // 8 KB
    auto tmpFp32   = Q4UbAlloc<float>(ub, TILE_ELEMS, off);       // 8 KB
    auto nwFp32    = Q4UbAlloc<float>(ub, Q4_GDN_D, off);         // 512 B
    auto rowSum    = Q4UbAlloc<float>(ub, 16, off);               // 64 B
    auto rowSqrt   = Q4UbAlloc<float>(ub, 16, off);               // 64 B
    auto rowNrTmp  = Q4UbAlloc<float>(ub, 16, off);               // 64 B
    auto scBrc     = Q4UbAlloc<float>(ub, TILE_T * 8, off);       // 512 B
    auto metaBuf   = Q4UbAlloc<int32_t>(ub, MAX_CHUNKS * 2, off); // 512 B

    AscendC::GlobalTensor<bfloat16_t> y1G, y2G, pG, outG;
    AscendC::GlobalTensor<float> nwG;
    y1G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y1_gm));
    const bool has_y2 = (y2_gm != nullptr);
    if (has_y2) {
        y2G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y2_gm));
    }
    pG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    nwG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::Duplicate(rowSum, 0.0f, TILE_T);
    AscendC::DataCopy(nwFp32, nwG, Q4_GDN_D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    int32_t meta_t0[MAX_CHUNKS];
    int32_t meta_valid[MAX_CHUNKS];
    if (has_chunk_meta) {
        AscendC::GlobalTensor<int32_t> metaG;
        metaG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(chunk_meta_gm));
        AscendC::DataCopyExtParams cpMeta{1, static_cast<uint32_t>(active_chunks * 8), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
        AscendC::DataCopyPad(metaBuf, metaG[0], cpMeta, padI32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        for (int32_t ci = 0; ci < active_chunks; ++ci) {
            meta_t0[ci] = metaBuf.GetValue(2 * ci);
            meta_valid[ci] = metaBuf.GetValue(2 * ci + 1);
        }
    }

    const uint32_t z_src_gap = static_cast<uint32_t>((proj_dim - Q4_GDN_D) * 2);
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::BrcbRepeatParams brc2{1, 8};
    AscendC::BinaryRepeatParams repRowFold{1, 1, 1, 16, 16, 16};
    AscendC::BinaryRepeatParams repRowScale{1, 1, 0, 16, 16, 1};
    AscendC::BinaryRepeatParams repRowNw{1, 1, 1, 16, 16, 0};

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t c = task / n_v;
        int32_t hv = task % n_v;
        int64_t src_base = static_cast<int64_t>(task) * C * Q4_GDN_D;
        int64_t chunk_t0 = has_chunk_meta
            ? static_cast<int64_t>(meta_t0[c])
            : static_cast<int64_t>(c) * C;
        int32_t chunk_valid = has_chunk_meta
            ? meta_valid[c]
            : (valid_tokens - static_cast<int32_t>(chunk_t0));
        if (chunk_valid <= 0) continue;
        if (chunk_valid > C) chunk_valid = C;
        int32_t n_tiles = (chunk_valid + TILE_T - 1) / TILE_T;

        // Prefetch tile 0 into slot 0
        {
            int32_t tv0 = (chunk_valid > TILE_T) ? TILE_T : chunk_valid;
            int32_t n_elems0 = tv0 * Q4_GDN_D;
            int64_t z_off0 = chunk_t0 * proj_dim + conv_dim + hv * Q4_GDN_D;
            AscendC::DataCopyExtParams cpZ0{
                static_cast<uint16_t>(tv0), 256u, z_src_gap, 0u, 0u};
            AscendC::DataCopy(y1Bf16_0, y1G[src_base], n_elems0);
            if (has_y2) {
                AscendC::DataCopy(y2Bf16_0, y2G[src_base], n_elems0);
            }
            AscendC::DataCopyPad(zBf16_0, pG[z_off0], cpZ0, padBf16);
            Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(0);
        }

        bool mte3_v_pend[2] = {false, false};
        for (int32_t tb = 0; tb < n_tiles; ++tb) {
            int32_t cur = tb & 1;
            int32_t nxt = cur ^ 1;

            if (tb + 1 < n_tiles) {
                if (tb >= 1) {
                    Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                }
                int32_t t_rel_n = (tb + 1) * TILE_T;
                int32_t tv_n = chunk_valid - t_rel_n;
                if (tv_n > TILE_T) tv_n = TILE_T;
                int32_t n_elems_n = tv_n * Q4_GDN_D;
                int64_t s_off_n = src_base + static_cast<int64_t>(t_rel_n) * Q4_GDN_D;
                int64_t z_off_n = (chunk_t0 + t_rel_n) * proj_dim + conv_dim + hv * Q4_GDN_D;
                AscendC::DataCopyExtParams cpZN{
                    static_cast<uint16_t>(tv_n), 256u, z_src_gap, 0u, 0u};
                auto& y1InN = (nxt == 0) ? y1Bf16_0 : y1Bf16_1;
                auto& y2InN = (nxt == 0) ? y2Bf16_0 : y2Bf16_1;
                auto& zInN = (nxt == 0) ? zBf16_0 : zBf16_1;
                AscendC::DataCopy(y1InN, y1G[s_off_n], n_elems_n);
                if (has_y2) {
                    AscendC::DataCopy(y2InN, y2G[s_off_n], n_elems_n);
                }
                AscendC::DataCopyPad(zInN, pG[z_off_n], cpZN, padBf16);
                Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(nxt);
            }

            int64_t t0 = chunk_t0 + tb * TILE_T;
            int32_t tile_valid = chunk_valid - tb * TILE_T;
            if (tile_valid > TILE_T) tile_valid = TILE_T;
            int32_t n_elems = tile_valid * Q4_GDN_D;
            int64_t d_off = (t0 * n_v + hv) * Q4_GDN_D;

            auto& y1In = (cur == 0) ? y1Bf16_0 : y1Bf16_1;
            auto& y2In = (cur == 0) ? y2Bf16_0 : y2Bf16_1;
            auto& zIn = (cur == 0) ? zBf16_0 : zBf16_1;
            auto& outO = (cur == 0) ? outBf16_0 : outBf16_1;

            Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(cur);
            if (mte3_v_pend[cur]) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
                mte3_v_pend[cur] = false;
            }

            AscendC::Cast(yFp32, y1In, AscendC::RoundMode::CAST_NONE, n_elems);
            if (has_y2) {
                AscendC::Cast(y2Fp32, y2In, AscendC::RoundMode::CAST_NONE, n_elems);
            }
            AscendC::Cast(zFp32, zIn, AscendC::RoundMode::CAST_NONE, n_elems);
            if (tb + 2 < n_tiles) {
                Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if (has_y2) {
                AscendC::Add(yFp32, yFp32, y2Fp32, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
                // Match exact wy_unpack_add BF16 rounding before RMSNorm
                AscendC::Cast(outO, yFp32, AscendC::RoundMode::CAST_RINT, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(yFp32, outO, AscendC::RoundMode::CAST_NONE, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Vectorized RMSNorm + norm_w scaling (zero V_S/S_V stalls)
            AscendC::Mul(tmpFp32, yFp32, yFp32, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(
                tmpFp32[0], tmpFp32[0], tmpFp32[64], 64, static_cast<uint8_t>(tile_valid),
                repRowFold);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(
                rowSum, tmpFp32, 64, static_cast<uint8_t>(tile_valid), 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(rowSum, rowSum, 1.0f / 128.0f, TILE_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(rowSum, rowSum, eps, TILE_T);
            AscendC::PipeBarrier<PIPE_V>();
            VecRsqrtExact(rowSum, rowSum, rowSqrt, rowNrTmp, TILE_T);
            AscendC::Brcb(scBrc, rowSum, 2, brc2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(
                yFp32[0], yFp32[0], scBrc, 64, static_cast<uint8_t>(tile_valid), repRowScale);
            AscendC::Mul(
                yFp32[64], yFp32[64], scBrc, 64, static_cast<uint8_t>(tile_valid), repRowScale);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outO, yFp32, AscendC::RoundMode::CAST_RINT, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(yFp32, outO, AscendC::RoundMode::CAST_NONE, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(
                yFp32[0], yFp32[0], nwFp32[0], 64, static_cast<uint8_t>(tile_valid), repRowNw);
            AscendC::Mul(
                yFp32[64], yFp32[64], nwFp32[64], 64, static_cast<uint8_t>(tile_valid), repRowNw);
            if (gate_is_sigmoid) {
                VecSigmoid(zFp32, zFp32, tmpFp32, n_elems);
            } else {
                VecSilu(zFp32, zFp32, tmpFp32, n_elems);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(yFp32, yFp32, zFp32, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outO, yFp32, AscendC::RoundMode::CAST_RINT, n_elems);
            Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
            Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);

            AscendC::DataCopyParams cpOut{
                static_cast<uint16_t>(tile_valid), 8u, 0u, static_cast<uint16_t>((n_v - 1) * 8)};
            AscendC::DataCopy(outG[d_off], outO, cpOut);
            if (tb + 2 < n_tiles) {
                Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
                mte3_v_pend[cur] = true;
            }
        }
        // Drain final MTE3 outputs and V reads before next task reuses slot 0/1 buffers
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 12. GDN Gated Output Norm (post-chunk prefill):
//     y [T, n_v, 128] BF16, qkvzba [T, proj_dim] BF16 -> out [T, n_v, 128] BF16
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_gdn_rmsnorm_gated(
    GM_ADDR y_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * n_v;
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 12 * 1024);
    uint32_t off = 0;
    auto yBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_GDN_D, off);
    auto zBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_GDN_D, off);
    auto yFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto zFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto nwFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_GDN_D, off);
    auto red = Q4UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> yG, pG, outG;
    AscendC::GlobalTensor<float> nwG;
    yG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_gm));
    pG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    nwG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::DataCopy(nwFp32, nwG, Q4_GDN_D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    AscendC::DataCopyExtParams cp128{1, 256u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t r = task / n_v;
        int32_t vh = task % n_v;
        int64_t y_off = static_cast<int64_t>(task) * Q4_GDN_D;
        int64_t z_off = static_cast<int64_t>(r) * proj_dim + conv_dim + vh * Q4_GDN_D;

        AscendC::DataCopy(yBf16, yG[y_off], Q4_GDN_D);
        AscendC::DataCopyPad(zBf16, pG[z_off], cp128, padBf16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::Cast(yFp32, yBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
        AscendC::Cast(zFp32, zBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(tmpFp32, yFp32, yFp32, Q4_GDN_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(red, tmpFp32, 64, 2, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float inv_rms = 1.0f / sqrt((red.GetValue(0) + red.GetValue(1)) * (1.0f / 128.0f) + eps);

        AscendC::Muls(yFp32, yFp32, inv_rms, Q4_GDN_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_GDN_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(yFp32, yFp32, nwFp32, Q4_GDN_D);
        AscendC::PipeBarrier<PIPE_V>();

        if (gate_is_sigmoid) {
            VecSigmoid(zFp32, zFp32, tmpFp32, Q4_GDN_D);
        } else {
            VecSilu(zFp32, zFp32, tmpFp32, Q4_GDN_D);
        }
        AscendC::Mul(yFp32, yFp32, zFp32, Q4_GDN_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_GDN_D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[y_off], outBf16, Q4_GDN_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 13a. QSA Prologue Part 1 (40-core parallel over all T tokens):
//      qkv_idx [T, n_q*512 + 256 + 256 + 512 + 128]
//      -> q_out [T, n_q, 256] (GemmaRMSNorm + NeoX RoPE64)
//      -> gate_out [T, n_q, 256]
//      -> k_cache[slot] (GemmaRMSNorm + NeoX RoPE64), v_cache[slot] (if slot >= 0)
//      -> idx_q_out [T, 4, 128] (GemmaRMSNorm + NeoX RoPE64)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_qkv_norm_rope_scatter(
    GM_ADDR qkv_idx_gm,
    GM_ADDR q_norm_w_gm,
    GM_ADDR k_norm_w_gm,
    GM_ADDR idx_q_norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR slot_mapping_gm,
    GM_ADDR q_out_gm,
    GM_ADDR gate_out_gm,
    GM_ADDR idx_q_out_gm,
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    int32_t num_rows,
    int32_t n_q,
    int32_t n_kv,
    int64_t kv_head_stride,
    int32_t qkv_idx_dim,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto qwBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_QSA_D, off);
    auto kwBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_QSA_D, off);
    auto iqwBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_IDX_D, off);
    auto qwFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto kwFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto iqwFp32 = Q4UbAlloc<float>(ub, Q4_IDX_D, off);
    auto inBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_QSA_D, off);
    auto xFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto sqFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_QSA_D, off);
    auto csFp32 = Q4UbAlloc<float>(ub, 64, off);
    auto rt0 = Q4UbAlloc<float>(ub, 32, off);
    auto rt1 = Q4UbAlloc<float>(ub, 32, off);
    auto rt2 = Q4UbAlloc<float>(ub, 32, off);
    auto rt3 = Q4UbAlloc<float>(ub, 32, off);
    auto red = Q4UbAlloc<float>(ub, 16, off);
    auto posBuf = Q4UbAlloc<int32_t>(ub, 8, off);
    auto slotBuf = Q4UbAlloc<int64_t>(ub, 4, off);

    AscendC::GlobalTensor<bfloat16_t> inG, qwG, kwG, iqwG, qOutG, gOutG, iqOutG, kcG, vcG;
    AscendC::GlobalTensor<float> csG;
    AscendC::GlobalTensor<int32_t> posG;
    AscendC::GlobalTensor<int64_t> slotG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_idx_gm));
    qwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_norm_w_gm));
    kwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_norm_w_gm));
    iqwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    qOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_gm));
    gOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_out_gm));
    iqOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_out_gm));
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));

    AscendC::DataCopy(qwBf16, qwG, Q4_QSA_D);
    AscendC::DataCopy(kwBf16, kwG, Q4_QSA_D);
    AscendC::DataCopy(iqwBf16, iqwG, Q4_IDX_D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(qwFp32, qwBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
    AscendC::Cast(kwFp32, kwBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
    AscendC::Cast(iqwFp32, iqwBf16, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(qwFp32, qwFp32, 1.0f, Q4_QSA_D);
    AscendC::Adds(kwFp32, kwFp32, 1.0f, Q4_QSA_D);
    AscendC::Adds(iqwFp32, iqwFp32, 1.0f, Q4_IDX_D);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp1i64{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    int32_t k_col = n_q * 512;
    int32_t v_col = k_col + n_kv * Q4_QSA_D;
    int32_t iq_col = v_col + n_kv * Q4_QSA_D;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * qkv_idx_dim;
        AscendC::DataCopyPad(posBuf, posG[r], cp1i32, pad32);
        AscendC::DataCopyPad(slotBuf, slotG[r], cp1i64, pad64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t pos = posBuf.GetValue(0);
        if (pos < 0) pos = 0;
        int64_t kv_slot = slotBuf.GetValue(0);

        AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(pos) * 64], 64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        // 1. Q heads (packed [Q(256), Gate(256)] per head)
        for (int32_t h = 0; h < n_q; ++h) {
            int64_t dst_off = (static_cast<int64_t>(r) * n_q + h) * Q4_QSA_D;
            AscendC::DataCopy(inBf16, inG[row_off + h * 512], Q4_QSA_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(xFp32, inBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
            AscendC::PipeBarrier<PIPE_V>();
            GemmaRmsNormVec(xFp32, qwFp32, sqFp32, red, Q4_QSA_D, eps);
            // Match HF BF16 round after q_norm before RoPE
            AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_QSA_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
            AscendC::PipeBarrier<PIPE_V>();
            ApplyNeoxRope64Inplace(xFp32, csFp32, rt0, rt1, rt2, rt3);
            AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_QSA_D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(qOutG[dst_off], outBf16, Q4_QSA_D);

            // Copy Gate directly
            AscendC::DataCopy(inBf16, inG[row_off + h * 512 + Q4_QSA_D], Q4_QSA_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gOutG[dst_off], inBf16, Q4_QSA_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }

        // 2. K & V scatter to paged KV cache if kv_slot >= 0 (supports n_kv >= 1)
        if (kv_slot >= 0) {
            for (int32_t kh = 0; kh < n_kv; ++kh) {
                int64_t kv_off = static_cast<int64_t>(kh) * kv_head_stride + kv_slot * Q4_QSA_D;
                AscendC::DataCopy(inBf16, inG[row_off + k_col + kh * Q4_QSA_D], Q4_QSA_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Cast(xFp32, inBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
                AscendC::PipeBarrier<PIPE_V>();
                GemmaRmsNormVec(xFp32, kwFp32, sqFp32, red, Q4_QSA_D, eps);
                AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_QSA_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
                AscendC::PipeBarrier<PIPE_V>();
                ApplyNeoxRope64Inplace(xFp32, csFp32, rt0, rt1, rt2, rt3);
                AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_QSA_D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(kcG[kv_off], outBf16, Q4_QSA_D);

                AscendC::DataCopy(inBf16, inG[row_off + v_col + kh * Q4_QSA_D], Q4_QSA_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(vcG[kv_off], inBf16, Q4_QSA_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }

        // 3. Indexer Q (4 heads x 128): GemmaRMSNorm + NeoX RoPE64
        for (int32_t h = 0; h < 4; ++h) {
            int64_t iq_dst = (static_cast<int64_t>(r) * 4 + h) * Q4_IDX_D;
            AscendC::DataCopy(inBf16, inG[row_off + iq_col + h * Q4_IDX_D], Q4_IDX_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(xFp32, inBf16, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            GemmaRmsNormVec(xFp32, iqwFp32, sqFp32, red, Q4_IDX_D, eps);
            AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            ApplyNeoxRope64Inplace(xFp32, csFp32, rt0, rt1, rt2, rt3);
            AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, Q4_IDX_D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(iqOutG[iq_dst], outBf16, Q4_IDX_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

namespace {

__aicore__ inline void Q4QsaPrefillIssueLoad(
    AscendC::GlobalTensor<bfloat16_t>& inG,
    AscendC::GlobalTensor<float>& csG,
    AscendC::LocalTensor<int32_t>& posWin,
    AscendC::LocalTensor<bfloat16_t>& inBuf,
    AscendC::LocalTensor<float>& csBuf,
    int32_t r0,
    int32_t cnt,
    int32_t win_row_beg,
    int32_t qkv_idx_dim,
    int32_t slot)
{
    AscendC::DataCopy(inBuf, inG[static_cast<int64_t>(r0) * qkv_idx_dim], cnt * qkv_idx_dim);
    int32_t w_off = r0 - win_row_beg;
    int32_t p0 = posWin.GetValue(w_off);
    if (p0 < 0) p0 = 0;
    bool contig_pos = true;
    for (int32_t j = 1; j < cnt; ++j) {
        int32_t pj = posWin.GetValue(w_off + j);
        if (pj < 0) pj = 0;
        if (pj != p0 + j) {
            contig_pos = false;
            break;
        }
    }
    if (contig_pos) {
        AscendC::DataCopy(csBuf, csG[static_cast<int64_t>(p0) * 64], cnt * 64);
    } else {
        for (int32_t j = 0; j < cnt; ++j) {
            int32_t pj = posWin.GetValue(w_off + j);
            if (pj < 0) pj = 0;
            AscendC::DataCopy(csBuf[j * 64], csG[static_cast<int64_t>(pj) * 64], 64);
        }
    }
    Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(slot);
}

__aicore__ inline bool Q4QsaIdxKIsFast16Tile(
    AscendC::LocalTensor<int32_t>& qslBuf,
    AscendC::LocalTensor<int32_t>& posWin,
    AscendC::LocalTensor<int64_t>& slotWin,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t win_row_beg,
    int32_t win_row_end,
    int32_t ti)
{
    int32_t t_beg = ti * 16;
    if (t_beg + 16 > num_rows || t_beg + 16 > win_row_end) return false;
    int32_t s = Q4FindSeqForTok(qslBuf, num_seqs, t_beg);
    int32_t q1 = qslBuf.GetValue(s + 1);
    if (t_beg + 16 > q1) return false;
    int32_t w_off = t_beg - win_row_beg;
    int32_t p0 = posWin.GetValue(w_off);
    if (p0 < 0 || (p0 & 3) != 0) return false;
    for (int32_t j = 0; j < 16; ++j) {
        if (posWin.GetValue(w_off + j) != p0 + j || slotWin.GetValue(w_off + j) < 0) return false;
    }
    return true;
}

__aicore__ inline void Q4QsaIdxKLoadFast16(
    AscendC::GlobalTensor<bfloat16_t>& inG,
    AscendC::GlobalTensor<float>& csG,
    AscendC::LocalTensor<int32_t>& posWin,
    AscendC::LocalTensor<bfloat16_t>& kBuf,
    AscendC::LocalTensor<float>& csBuf,
    int32_t r_tbeg,
    int32_t win_row_beg,
    int32_t qkv_idx_dim,
    int32_t idx_k_col_off,
    int32_t slot)
{
    int32_t w_off = r_tbeg - win_row_beg;
    int32_t p0 = posWin.GetValue(w_off);
    AscendC::DataCopyExtParams cp16IdxK{
        16u,
        static_cast<uint32_t>(Q4_IDX_D * 2),
        static_cast<uint32_t>((qkv_idx_dim - Q4_IDX_D) * 2),
        0u,
        0u};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::DataCopyPad(
        kBuf,
        inG[static_cast<int64_t>(r_tbeg) * qkv_idx_dim + idx_k_col_off],
        cp16IdxK,
        padBf16);
    for (int32_t b = 0; b < 4; ++b) {
        AscendC::DataCopy(csBuf[b * 64], csG[static_cast<int64_t>(p0 + b * 4) * 64], 64);
    }
    Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(slot);
}

} // namespace

// ============================================================================
// 13a-pf. Prefill QSA Prologue Part 1: 2-slot ping-pong TILE_T=4 batched
//         Q/K/idx_q GemmaRMSNorm + NeoX RoPE(64) + KV burst scatter.
//         Dispatched for num_rows >= 32, n_q <= 4, n_kv <= 2, qkv_idx_dim <= 3072
//         (leaving T < 32 decode/verify 100% untouched on qwen4_qsa_qkv_norm_rope_scatter).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_qkv_norm_rope_scatter_prefill(
    GM_ADDR qkv_idx_gm,
    GM_ADDR q_norm_w_gm,
    GM_ADDR k_norm_w_gm,
    GM_ADDR idx_q_norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR slot_mapping_gm,
    GM_ADDR q_out_gm,
    GM_ADDR gate_out_gm,
    GM_ADDR idx_q_out_gm,
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    int32_t num_rows,
    int32_t n_q,
    int32_t n_kv,
    int64_t kv_head_stride,
    int32_t qkv_idx_dim,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t TILE_T = 4;
    constexpr int32_t MAX_NQ = 4;
    constexpr int32_t MAX_NKV = 2;
    constexpr int32_t MAX_QKV_DIM = 3072;
    constexpr int32_t META_WIN = 256;

    int32_t n_tiles = (num_rows + TILE_T - 1) / TILE_T;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= n_tiles || n_q <= 0 || n_q > MAX_NQ || n_kv <= 0 || n_kv > MAX_NKV ||
        qkv_idx_dim <= 0 || qkv_idx_dim > MAX_QKV_DIM) {
        return;
    }

    int32_t per = (n_tiles + nblocks - 1) / nblocks;
    int32_t tile_beg = bid * per;
    int32_t tile_end = tile_beg + per;
    if (tile_beg >= n_tiles) return;
    if (tile_end > n_tiles) tile_end = n_tiles;

    // UB arena: 2.5 + 3 + 48 + 2 + 16 + 16 + 8 + 8 + 8 + 16 + 16 + 1 = 144.6 KB (< 156 KB).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 156 * 1024);
    uint32_t off = 0;
    auto qwFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);                          // 1 KB
    auto kwFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);                          // 1 KB
    auto iqwFp32 = Q4UbAlloc<float>(ub, Q4_IDX_D, off);                         // 0.5 KB
    auto posWin = Q4UbAlloc<int32_t>(ub, META_WIN, off);                        // 1 KB
    auto slotWin = Q4UbAlloc<int64_t>(ub, META_WIN, off);                       // 2 KB
    auto inBf16_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_QKV_DIM, off);       // 24 KB
    auto inBf16_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_QKV_DIM, off);       // 24 KB
    auto csFp32_0 = Q4UbAlloc<float>(ub, TILE_T * 64, off);                     // 1 KB
    auto csFp32_1 = Q4UbAlloc<float>(ub, TILE_T * 64, off);                     // 1 KB
    auto qOut_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NQ * Q4_QSA_D, off);   // 8 KB
    auto qOut_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NQ * Q4_QSA_D, off);   // 8 KB
    auto gOut_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NQ * Q4_QSA_D, off);   // 8 KB
    auto gOut_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NQ * Q4_QSA_D, off);   // 8 KB
    auto kOut_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NKV * Q4_QSA_D, off);  // 4 KB
    auto kOut_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NKV * Q4_QSA_D, off);  // 4 KB
    auto vOut_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NKV * Q4_QSA_D, off);  // 4 KB
    auto vOut_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * MAX_NKV * Q4_QSA_D, off);  // 4 KB
    auto iqOut_0 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * 4 * Q4_IDX_D, off);       // 4 KB
    auto iqOut_1 = Q4UbAlloc<bfloat16_t>(ub, TILE_T * 4 * Q4_IDX_D, off);       // 4 KB
    auto xFp32 = Q4UbAlloc<float>(ub, TILE_T * MAX_NQ * Q4_QSA_D, off);         // 16 KB
    auto sqFp32 = Q4UbAlloc<float>(ub, TILE_T * MAX_NQ * Q4_QSA_D, off);        // 16 KB
    auto redFp32 = Q4UbAlloc<float>(ub, 128, off);                              // 512 B
    auto rt0 = Q4UbAlloc<float>(ub, 32, off);                                   // 128 B
    auto rt1 = Q4UbAlloc<float>(ub, 32, off);                                   // 128 B
    auto rt2 = Q4UbAlloc<float>(ub, 32, off);                                   // 128 B
    auto rt3 = Q4UbAlloc<float>(ub, 32, off);                                   // 128 B

    AscendC::GlobalTensor<bfloat16_t> inG, qwG, kwG, iqwG, qOutG, gOutG, iqOutG, kcG, vcG;
    AscendC::GlobalTensor<float> csG;
    AscendC::GlobalTensor<int32_t> posG;
    AscendC::GlobalTensor<int64_t> slotG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_idx_gm));
    qwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_norm_w_gm));
    kwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_norm_w_gm));
    iqwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    qOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_gm));
    gOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_out_gm));
    iqOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_out_gm));
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));

    // Load norm weights once via idle inBf16_0.
    AscendC::DataCopy(inBf16_0[0], qwG, Q4_QSA_D);
    AscendC::DataCopy(inBf16_0[Q4_QSA_D], kwG, Q4_QSA_D);
    AscendC::DataCopy(inBf16_0[2 * Q4_QSA_D], iqwG, Q4_IDX_D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(qwFp32, inBf16_0[0], AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
    AscendC::Cast(kwFp32, inBf16_0[Q4_QSA_D], AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
    AscendC::Cast(iqwFp32, inBf16_0[2 * Q4_QSA_D], AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(qwFp32, qwFp32, 1.0f, Q4_QSA_D);
    AscendC::Adds(kwFp32, kwFp32, 1.0f, Q4_QSA_D);
    AscendC::Adds(iqwFp32, iqwFp32, 1.0f, Q4_IDX_D);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_V>();

    int32_t k_col = n_q * 512;
    int32_t v_col = k_col + n_kv * Q4_QSA_D;
    int32_t iq_col = v_col + n_kv * Q4_QSA_D;
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
    AscendC::BinaryRepeatParams rep256{1, 1, 1, 32, 32, 0};
    AscendC::BinaryRepeatParams rep128{1, 1, 1, 16, 16, 0};

    // Process tile range in META_WIN-sized windows so pos/slot MTE2_S happens once per 256 rows.
    int32_t t_cur = tile_beg;
    while (t_cur < tile_end) {
        int32_t win_row_beg = t_cur * TILE_T;
        int32_t win_rows = num_rows - win_row_beg;
        if (win_rows > META_WIN) win_rows = META_WIN;
        int32_t win_tile_end = t_cur + (win_rows + TILE_T - 1) / TILE_T;
        if (win_tile_end > tile_end) win_tile_end = tile_end;
        int32_t actual_win_rows = win_tile_end * TILE_T - win_row_beg;
        if (win_row_beg + actual_win_rows > num_rows) {
            actual_win_rows = num_rows - win_row_beg;
        }

        AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(actual_win_rows * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cpSlot{1, static_cast<uint32_t>(actual_win_rows * 8), 0, 0, 0};
        AscendC::DataCopyPad(posWin, posG[win_row_beg], cpPos, pad32);
        AscendC::DataCopyPad(slotWin, slotG[win_row_beg], cpSlot, pad64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

        bool x_v_done[2] = {false, false};
        bool out_busy[2] = {false, false};
        {
            int32_t r0_init = t_cur * TILE_T;
            int32_t cnt_init = num_rows - r0_init;
            if (cnt_init > TILE_T) cnt_init = TILE_T;
            Q4QsaPrefillIssueLoad(
                inG, csG, posWin, inBf16_0, csFp32_0, r0_init, cnt_init, win_row_beg, qkv_idx_dim,
                0);
        }

        for (int32_t ti = t_cur; ti < win_tile_end; ++ti) {
            int32_t slot = (ti - t_cur) & 1;
            int32_t nxt = slot ^ 1;
            if (ti + 1 < win_tile_end) {
                if (x_v_done[nxt]) {
                    Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                    x_v_done[nxt] = false;
                }
                int32_t nr0 = (ti + 1) * TILE_T;
                int32_t ncnt = num_rows - nr0;
                if (ncnt > TILE_T) ncnt = TILE_T;
                auto& nIn = (nxt == 0) ? inBf16_0 : inBf16_1;
                auto& nCs = (nxt == 0) ? csFp32_0 : csFp32_1;
                Q4QsaPrefillIssueLoad(
                    inG, csG, posWin, nIn, nCs, nr0, ncnt, win_row_beg, qkv_idx_dim, nxt);
            }

            Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(slot);
            if (out_busy[slot]) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(slot);
                out_busy[slot] = false;
            }

            int32_t r0 = ti * TILE_T;
            int32_t cnt = num_rows - r0;
            if (cnt > TILE_T) cnt = TILE_T;
            int32_t w_off = r0 - win_row_beg;

            auto& inBuf = (slot == 0) ? inBf16_0 : inBf16_1;
            auto& csBuf = (slot == 0) ? csFp32_0 : csFp32_1;
            auto& qOut = (slot == 0) ? qOut_0 : qOut_1;
            auto& gOut = (slot == 0) ? gOut_0 : gOut_1;
            auto& kOut = (slot == 0) ? kOut_0 : kOut_1;
            auto& vOut = (slot == 0) ? vOut_0 : vOut_1;
            auto& iqOut = (slot == 0) ? iqOut_0 : iqOut_1;

            int64_t kv_slots[TILE_T];
            bool any_kv = false;
            bool contig_kv = (n_kv == 1);
            for (int32_t j = 0; j < cnt; ++j) {
                kv_slots[j] = slotWin.GetValue(w_off + j);
                if (kv_slots[j] >= 0) {
                    any_kv = true;
                } else {
                    contig_kv = false;
                }
                if (j > 0 && kv_slots[j] != kv_slots[0] + j) {
                    contig_kv = false;
                }
            }

            // 1. De-interleave Q, Gate, K, V, IQ inside UB (pure V-pipe, zero GM traffic).
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t row_off = j * qkv_idx_dim;
                for (int32_t h = 0; h < n_q; ++h) {
                    int32_t dst_h = (j * n_q + h) * Q4_QSA_D;
                    AscendC::DataCopy(qOut[dst_h], inBuf[row_off + h * 512], Q4_QSA_D);
                    AscendC::DataCopy(gOut[dst_h], inBuf[row_off + h * 512 + Q4_QSA_D], Q4_QSA_D);
                }
                if (any_kv) {
                    AscendC::DataCopy(
                        kOut[j * n_kv * Q4_QSA_D], inBuf[row_off + k_col], n_kv * Q4_QSA_D);
                    AscendC::DataCopy(
                        vOut[j * n_kv * Q4_QSA_D], inBuf[row_off + v_col], n_kv * Q4_QSA_D);
                }
                AscendC::DataCopy(iqOut[j * 4 * Q4_IDX_D], inBuf[row_off + iq_col], 4 * Q4_IDX_D);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // 2. Batched Q heads: GemmaRMSNorm -> BF16 round -> NeoX RoPE64 -> BF16.
            {
                int32_t m_q = cnt * n_q;
                int32_t n_el = m_q * Q4_QSA_D;
                AscendC::Cast(xFp32, qOut, AscendC::RoundMode::CAST_NONE, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sqFp32, xFp32, xFp32, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(redFp32, sqFp32, 64, m_q * 4, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (int32_t m = 0; m < m_q; ++m) {
                    int32_t rb = m * 4;
                    float s = redFp32.GetValue(rb + 0) + redFp32.GetValue(rb + 1) +
                              redFp32.GetValue(rb + 2) + redFp32.GetValue(rb + 3);
                    float rrms = 1.0f / sqrt(s * (1.0f / static_cast<float>(Q4_QSA_D)) + eps);
                    AscendC::Muls(xFp32[m * Q4_QSA_D], xFp32[m * Q4_QSA_D], rrms, Q4_QSA_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(xFp32[0], xFp32[0], qwFp32[0], 64, m_q, rep256);
                AscendC::Mul(xFp32[64], xFp32[64], qwFp32[64], 64, m_q, rep256);
                AscendC::Mul(xFp32[128], xFp32[128], qwFp32[128], 64, m_q, rep256);
                AscendC::Mul(xFp32[192], xFp32[192], qwFp32[192], 64, m_q, rep256);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qOut, xFp32, AscendC::RoundMode::CAST_RINT, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xFp32, qOut, AscendC::RoundMode::CAST_NONE, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < cnt; ++j) {
                    auto csRow = csBuf[j * 64];
                    for (int32_t h = 0; h < n_q; ++h) {
                        auto xh = xFp32[(j * n_q + h) * Q4_QSA_D];
                        ApplyNeoxRope64Inplace(xh, csRow, rt0, rt1, rt2, rt3);
                    }
                }
                AscendC::Cast(qOut, xFp32, AscendC::RoundMode::CAST_RINT, n_el);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // 3. Batched K heads (when any kv_slot >= 0): GemmaRMSNorm -> BF16 -> NeoX RoPE64.
            if (any_kv) {
                int32_t m_k = cnt * n_kv;
                int32_t n_el = m_k * Q4_QSA_D;
                AscendC::Cast(xFp32, kOut, AscendC::RoundMode::CAST_NONE, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sqFp32, xFp32, xFp32, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(redFp32, sqFp32, 64, m_k * 4, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (int32_t m = 0; m < m_k; ++m) {
                    int32_t rb = m * 4;
                    float s = redFp32.GetValue(rb + 0) + redFp32.GetValue(rb + 1) +
                              redFp32.GetValue(rb + 2) + redFp32.GetValue(rb + 3);
                    float rrms = 1.0f / sqrt(s * (1.0f / static_cast<float>(Q4_QSA_D)) + eps);
                    AscendC::Muls(xFp32[m * Q4_QSA_D], xFp32[m * Q4_QSA_D], rrms, Q4_QSA_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(xFp32[0], xFp32[0], kwFp32[0], 64, m_k, rep256);
                AscendC::Mul(xFp32[64], xFp32[64], kwFp32[64], 64, m_k, rep256);
                AscendC::Mul(xFp32[128], xFp32[128], kwFp32[128], 64, m_k, rep256);
                AscendC::Mul(xFp32[192], xFp32[192], kwFp32[192], 64, m_k, rep256);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(kOut, xFp32, AscendC::RoundMode::CAST_RINT, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xFp32, kOut, AscendC::RoundMode::CAST_NONE, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < cnt; ++j) {
                    auto csRow = csBuf[j * 64];
                    for (int32_t kh = 0; kh < n_kv; ++kh) {
                        auto xh = xFp32[(j * n_kv + kh) * Q4_QSA_D];
                        ApplyNeoxRope64Inplace(xh, csRow, rt0, rt1, rt2, rt3);
                    }
                }
                AscendC::Cast(kOut, xFp32, AscendC::RoundMode::CAST_RINT, n_el);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // 4. Batched Indexer Q (4 heads x 128): GemmaRMSNorm -> BF16 -> NeoX RoPE64.
            {
                int32_t m_iq = cnt * 4;
                int32_t n_el = m_iq * Q4_IDX_D;
                AscendC::Cast(xFp32, iqOut, AscendC::RoundMode::CAST_NONE, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sqFp32, xFp32, xFp32, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(redFp32, sqFp32, 64, m_iq * 2, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (int32_t m = 0; m < m_iq; ++m) {
                    int32_t rb = m * 2;
                    float s = redFp32.GetValue(rb + 0) + redFp32.GetValue(rb + 1);
                    float rrms = 1.0f / sqrt(s * (1.0f / static_cast<float>(Q4_IDX_D)) + eps);
                    AscendC::Muls(xFp32[m * Q4_IDX_D], xFp32[m * Q4_IDX_D], rrms, Q4_IDX_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(xFp32[0], xFp32[0], iqwFp32[0], 64, m_iq, rep128);
                AscendC::Mul(xFp32[64], xFp32[64], iqwFp32[64], 64, m_iq, rep128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(iqOut, xFp32, AscendC::RoundMode::CAST_RINT, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xFp32, iqOut, AscendC::RoundMode::CAST_NONE, n_el);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < cnt; ++j) {
                    auto csRow = csBuf[j * 64];
                    for (int32_t h = 0; h < 4; ++h) {
                        auto xh = xFp32[(j * 4 + h) * Q4_IDX_D];
                        ApplyNeoxRope64Inplace(xh, csRow, rt0, rt1, rt2, rt3);
                    }
                }
                AscendC::Cast(iqOut, xFp32, AscendC::RoundMode::CAST_RINT, n_el);
            }

            Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(slot);
            x_v_done[slot] = true;
            Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(slot);
            Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(slot);

            // 5. Burst MTE3 stores (contiguous for Q/Gate/IQ and contiguous KV when aligned).
            int64_t q_base = static_cast<int64_t>(r0) * n_q * Q4_QSA_D;
            AscendC::DataCopy(qOutG[q_base], qOut, cnt * n_q * Q4_QSA_D);
            AscendC::DataCopy(gOutG[q_base], gOut, cnt * n_q * Q4_QSA_D);
            AscendC::DataCopy(
                iqOutG[static_cast<int64_t>(r0) * 4 * Q4_IDX_D], iqOut, cnt * 4 * Q4_IDX_D);
            if (contig_kv) {
                int64_t kv_base = kv_slots[0] * Q4_QSA_D;
                AscendC::DataCopy(kcG[kv_base], kOut, cnt * Q4_QSA_D);
                AscendC::DataCopy(vcG[kv_base], vOut, cnt * Q4_QSA_D);
            } else if (any_kv) {
                for (int32_t j = 0; j < cnt; ++j) {
                    if (kv_slots[j] < 0) continue;
                    for (int32_t kh = 0; kh < n_kv; ++kh) {
                        int64_t kv_off =
                            static_cast<int64_t>(kh) * kv_head_stride + kv_slots[j] * Q4_QSA_D;
                        int32_t src_off = (j * n_kv + kh) * Q4_QSA_D;
                        AscendC::DataCopy(kcG[kv_off], kOut[src_off], Q4_QSA_D);
                        AscendC::DataCopy(vcG[kv_off], vOut[src_off], Q4_QSA_D);
                    }
                }
            }
            Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(slot);
            out_busy[slot] = true;
        }

        if (x_v_done[0]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        if (x_v_done[1]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }
        if (out_busy[0]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
        if (out_busy[1]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        t_cur = win_tile_end;
    }
}

// ============================================================================
// 13b. QSA Prologue Part 2: Block-4 Compressed-K Indexer Tail Update & Scatter
//      Per sequence: reads raw idx_k (last 128 cols of qkv_idx), updates
//      idx_k_tails [max_seqs+1, 3, 128], saves verify snapshots, and when
//      pos % 4 == 3 computes bf16(0.25*(t0+t1+t2+k)) -> GemmaRMSNorm(128)
//      -> NeoX RoPE(64) at pos-3 -> idx_k_comp_cache[page, blk%4, 128]!
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_idx_k_compress(
    GM_ADDR qkv_idx_gm,
    GM_ADDR idx_k_norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR slot_mapping_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR idx_k_tails_gm,
    GM_ADDR save_idx_k_tails_gm,
    GM_ADDR idx_k_comp_cache_gm,
    int32_t num_seqs,
    int32_t qkv_idx_dim,
    int32_t idx_k_col_off,
    float eps,
    int32_t is_decode,
    int32_t has_save)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_seqs) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 24 * 1024);
    uint32_t off = 0;
    auto wBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_IDX_D, off);
    auto wFp32 = Q4UbAlloc<float>(ub, Q4_IDX_D, off);
    auto tailBf16 = Q4UbAlloc<bfloat16_t>(ub, 3 * Q4_IDX_D, off);
    auto curBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_IDX_D, off);
    auto accFp32 = Q4UbAlloc<float>(ub, Q4_IDX_D, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, Q4_IDX_D, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_IDX_D, off);
    auto csFp32 = Q4UbAlloc<float>(ub, 64, off);
    auto rt0 = Q4UbAlloc<float>(ub, 32, off);
    auto rt1 = Q4UbAlloc<float>(ub, 32, off);
    auto rt2 = Q4UbAlloc<float>(ub, 32, off);
    auto rt3 = Q4UbAlloc<float>(ub, 32, off);
    auto red = Q4UbAlloc<float>(ub, 16, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto i64Buf = Q4UbAlloc<int64_t>(ub, 4, off);

    AscendC::GlobalTensor<bfloat16_t> inG, wG, tailG, saveG, compG;
    AscendC::GlobalTensor<float> csG;
    AscendC::GlobalTensor<int32_t> posG, qslG, reqG;
    AscendC::GlobalTensor<int64_t> slotG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_idx_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    reqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    tailG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_tails_gm));
    compG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_comp_cache_gm));
    if (has_save && save_idx_k_tails_gm != nullptr) {
        saveG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(save_idx_k_tails_gm));
    }

    AscendC::DataCopy(wBf16, wG, Q4_IDX_D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(wFp32, wFp32, 1.0f, Q4_IDX_D);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cp1i64{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    for (int32_t s = bid; s < num_seqs; s += nblocks) {
        int32_t q0 = s, q1 = s + 1;
        if (!is_decode) {
            AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            q0 = i32Buf.GetValue(0);
            q1 = i32Buf.GetValue(1);
        }
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, reqG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t req_slot = i32Buf.GetValue(0);

        int64_t tail_off = static_cast<int64_t>(req_slot) * 3 * Q4_IDX_D;
        AscendC::DataCopy(tailBf16, tailG[tail_off], 3 * Q4_IDX_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        for (int32_t rel = 0; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            AscendC::DataCopyPad(i64Buf, slotG[t], cp1i64, pad64);
            AscendC::DataCopy(curBf16, inG[static_cast<int64_t>(t) * qkv_idx_dim + idx_k_col_off], Q4_IDX_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t pos = i32Buf.GetValue(0);
            int64_t kv_slot = i64Buf.GetValue(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            if (kv_slot >= 0) {
                int32_t rem = pos & 3;
                if (rem < 3) {
                    AscendC::DataCopy(tailBf16[rem * Q4_IDX_D], curBf16, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    // Complete Block-4 group! mean -> BF16 -> GemmaRMSNorm -> NeoX RoPE(pos-3)
                    AscendC::Cast(accFp32, tailBf16[0 * Q4_IDX_D], AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
                    AscendC::Cast(tmpFp32, tailBf16[1 * Q4_IDX_D], AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accFp32, accFp32, tmpFp32, Q4_IDX_D);
                    AscendC::Cast(tmpFp32, tailBf16[2 * Q4_IDX_D], AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accFp32, accFp32, tmpFp32, Q4_IDX_D);
                    AscendC::Cast(tmpFp32, curBf16, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accFp32, accFp32, tmpFp32, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(accFp32, accFp32, 0.25f, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    // Mandatory BF16 round of block mean before GemmaRMSNorm!
                    AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    GemmaRmsNormVec(accFp32, wFp32, tmpFp32, red, Q4_IDX_D, eps);
                    AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);

                    int32_t blk_start = pos - 3;
                    if (blk_start < 0) blk_start = 0;
                    AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(blk_start) * 64], 64);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    ApplyNeoxRope64Inplace(accFp32, csFp32, rt0, rt1, rt2, rt3);
                    AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, Q4_IDX_D);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    int64_t phys_page = kv_slot >> 4;
                    int32_t blk_in_page = (pos >> 2) & 3;
                    AscendC::DataCopy(compG[(phys_page * 4 + blk_in_page) * Q4_IDX_D], outBf16, Q4_IDX_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
            }

            if (has_save && save_idx_k_tails_gm != nullptr && rel < q_len - 1 && rel < 4) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::DataCopy(
                    saveG[static_cast<int64_t>(s * 4 + rel) * 3 * Q4_IDX_D],
                    tailBf16,
                    3 * Q4_IDX_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(tailG[tail_off], tailBf16, 3 * Q4_IDX_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 13c. Parallel QSA Block-4 Indexer K Compress Prefill (40-core 2-slot ping-pong
//      16-row / 4-block page-batched fwd + 4-step tail update)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_idx_k_compress_prefill_fwd(
    GM_ADDR qkv_idx_gm,
    GM_ADDR idx_k_norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR slot_mapping_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR idx_k_tails_gm,
    GM_ADDR idx_k_comp_cache_gm,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t qkv_idx_dim,
    int32_t idx_k_col_off,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t TILE_T = 16;  // 4 Block-4s = 1 KV page
    constexpr int32_t MAX_SEQS = 512;
    constexpr int32_t META_WIN = 256;
    int32_t n_tiles = (num_rows + TILE_T - 1) / TILE_T;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= n_tiles || num_seqs <= 0 || num_seqs > MAX_SEQS) return;

    int32_t per = (n_tiles + nblocks - 1) / nblocks;
    int32_t tile_beg = bid * per;
    int32_t tile_end = tile_beg + per;
    if (tile_beg >= n_tiles) return;
    if (tile_end > n_tiles) tile_end = n_tiles;

    // UB arena: 0.5 + 8 + 2 + 2 + 8 + 2 + 2 + 0.5 + 4 + 3 = 32 KB (< 48 KB).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto wFp32 = Q4UbAlloc<float>(ub, Q4_IDX_D, off);                   // 0.5 KB
    auto k16Bf16_0 = Q4UbAlloc<bfloat16_t>(ub, 16 * Q4_IDX_D, off);     // 4 KB
    auto k16Bf16_1 = Q4UbAlloc<bfloat16_t>(ub, 16 * Q4_IDX_D, off);     // 4 KB
    auto cs4Fp32_0 = Q4UbAlloc<float>(ub, 4 * 64, off);                 // 1 KB
    auto cs4Fp32_1 = Q4UbAlloc<float>(ub, 4 * 64, off);                 // 1 KB
    auto out4Bf16_0 = Q4UbAlloc<bfloat16_t>(ub, 4 * Q4_IDX_D, off);     // 1 KB
    auto out4Bf16_1 = Q4UbAlloc<bfloat16_t>(ub, 4 * Q4_IDX_D, off);     // 1 KB
    auto k16Fp32 = Q4UbAlloc<float>(ub, 16 * Q4_IDX_D, off);            // 8 KB
    auto meanFp32 = Q4UbAlloc<float>(ub, 4 * Q4_IDX_D, off);            // 2 KB
    auto sqFp32 = Q4UbAlloc<float>(ub, 4 * Q4_IDX_D, off);              // 2 KB
    auto rt0 = Q4UbAlloc<float>(ub, 32, off);
    auto rt1 = Q4UbAlloc<float>(ub, 32, off);
    auto rt2 = Q4UbAlloc<float>(ub, 32, off);
    auto rt3 = Q4UbAlloc<float>(ub, 32, off);
    auto red = Q4UbAlloc<float>(ub, 32, off);
    auto qslBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);            // 2 KB
    auto reqBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 4, off);            // 2 KB
    auto posWin = Q4UbAlloc<int32_t>(ub, META_WIN, off);                // 1 KB
    auto slotWin = Q4UbAlloc<int64_t>(ub, META_WIN, off);               // 2 KB

    AscendC::GlobalTensor<bfloat16_t> inG, wG, tailG, compG;
    AscendC::GlobalTensor<float> csG;
    AscendC::GlobalTensor<int32_t> posG, qslG, reqG;
    AscendC::GlobalTensor<int64_t> slotG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_idx_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    reqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    tailG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_tails_gm));
    compG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_comp_cache_gm));

    AscendC::DataCopyExtParams cpQsl{1, static_cast<uint32_t>((num_seqs + 1) * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpReq{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cp16IdxK{
        16u,
        static_cast<uint32_t>(Q4_IDX_D * 2),
        static_cast<uint32_t>((qkv_idx_dim - Q4_IDX_D) * 2),
        0u,
        0u};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::BinaryRepeatParams rep128{1, 1, 1, 16, 16, 0};

    AscendC::DataCopy(k16Bf16_0[0], wG, Q4_IDX_D);
    AscendC::DataCopyPad(qslBuf, qslG[0], cpQsl, pad32);
    AscendC::DataCopyPad(reqBuf, reqG[0], cpReq, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(wFp32, k16Bf16_0[0], AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(wFp32, wFp32, 1.0f, Q4_IDX_D);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

    int32_t win_row_beg = -1;
    int32_t win_row_end = -1;

    int32_t ti = tile_beg;
    while (ti < tile_end) {
        int32_t t_beg = ti * TILE_T;
        int32_t cnt = num_rows - t_beg;
        if (cnt > TILE_T) cnt = TILE_T;
        if (!(t_beg >= win_row_beg && (t_beg + cnt) <= win_row_end)) {
            if (win_row_beg >= 0) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            }
            int32_t w_rows = num_rows - t_beg;
            if (w_rows > META_WIN) w_rows = META_WIN;
            AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(w_rows * 4), 0, 0, 0};
            AscendC::DataCopyExtParams cpSlot{1, static_cast<uint32_t>(w_rows * 8), 0, 0, 0};
            AscendC::DataCopyPad(posWin, posG[t_beg], cpPos, pad32);
            AscendC::DataCopyPad(slotWin, slotG[t_beg], cpSlot, pad64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            win_row_beg = t_beg;
            win_row_end = t_beg + w_rows;
        }

        if (!Q4QsaIdxKIsFast16Tile(
                qslBuf, posWin, slotWin, num_seqs, num_rows, win_row_beg, win_row_end, ti)) {
            int32_t w_off = t_beg - win_row_beg;
            int32_t s = Q4FindSeqForTok(qslBuf, num_seqs, t_beg);
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t pos = posWin.GetValue(w_off + j);
                int64_t kv_slot = slotWin.GetValue(w_off + j);
                if (kv_slot < 0 || (pos & 3) != 3) continue;

                int32_t t = t_beg + j;
                while (s + 1 < num_seqs && t >= qslBuf.GetValue(s + 1)) {
                    ++s;
                }
                int32_t q0 = qslBuf.GetValue(s);
                int32_t rel = t - q0;
                int32_t req_slot = reqBuf.GetValue(s);
                int64_t tail_off = static_cast<int64_t>(req_slot) * 3 * Q4_IDX_D;

                for (int32_t k = 0; k < 4; ++k) {
                    int32_t lag = 3 - k;
                    if (rel >= lag) {
                        AscendC::DataCopy(
                            k16Bf16_0[k * Q4_IDX_D],
                            inG[static_cast<int64_t>(t - lag) * qkv_idx_dim + idx_k_col_off],
                            Q4_IDX_D);
                    } else {
                        AscendC::DataCopy(
                            k16Bf16_0[k * Q4_IDX_D],
                            tailG[tail_off + static_cast<int64_t>(k) * Q4_IDX_D],
                            Q4_IDX_D);
                    }
                }
                int32_t blk_start = pos - 3;
                if (blk_start < 0) blk_start = 0;
                AscendC::DataCopy(cs4Fp32_0[0], csG[static_cast<int64_t>(blk_start) * 64], 64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Cast(k16Fp32, k16Bf16_0, AscendC::RoundMode::CAST_NONE, 4 * Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(k16Fp32[0], k16Fp32[0], k16Fp32[2 * Q4_IDX_D], 2 * Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(k16Fp32[0], k16Fp32[0], k16Fp32[Q4_IDX_D], Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(k16Fp32[0], k16Fp32[0], 0.25f, Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out4Bf16_0, k16Fp32[0], AscendC::RoundMode::CAST_RINT, Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(k16Fp32[0], out4Bf16_0, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                GemmaRmsNormVec(k16Fp32, wFp32, sqFp32, red, Q4_IDX_D, eps);
                AscendC::Cast(out4Bf16_0, k16Fp32[0], AscendC::RoundMode::CAST_RINT, Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(k16Fp32[0], out4Bf16_0, AscendC::RoundMode::CAST_NONE, Q4_IDX_D);
                AscendC::PipeBarrier<PIPE_V>();
                ApplyNeoxRope64Inplace(k16Fp32, cs4Fp32_0, rt0, rt1, rt2, rt3);
                AscendC::Cast(out4Bf16_0, k16Fp32[0], AscendC::RoundMode::CAST_RINT, Q4_IDX_D);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                int64_t phys_page = kv_slot >> 4;
                int32_t blk_in_page = (pos >> 2) & 3;
                AscendC::DataCopy(
                    compG[(phys_page * 4 + blk_in_page) * Q4_IDX_D], out4Bf16_0, Q4_IDX_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            ++ti;
            continue;
        }

        // Maximal contiguous run of fast 16-row (4-block) tiles in current metadata window.
        int32_t run_beg = ti;
        int32_t run_end = ti + 1;
        while (run_end < tile_end &&
               Q4QsaIdxKIsFast16Tile(
                   qslBuf, posWin, slotWin, num_seqs, num_rows, win_row_beg, win_row_end,
                   run_end)) {
            ++run_end;
        }

        bool x_v_done[2] = {false, false};
        bool out_busy[2] = {false, false};
        Q4QsaIdxKLoadFast16(
            inG, csG, posWin, k16Bf16_0, cs4Fp32_0, run_beg * TILE_T, win_row_beg, qkv_idx_dim,
            idx_k_col_off, 0);

        for (int32_t r_ti = run_beg; r_ti < run_end; ++r_ti) {
            int32_t slot = (r_ti - run_beg) & 1;
            int32_t nxt = slot ^ 1;
            if (r_ti + 1 < run_end) {
                if (x_v_done[nxt]) {
                    Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                    x_v_done[nxt] = false;
                }
                auto& nK = (nxt == 0) ? k16Bf16_0 : k16Bf16_1;
                auto& nCs = (nxt == 0) ? cs4Fp32_0 : cs4Fp32_1;
                Q4QsaIdxKLoadFast16(
                    inG, csG, posWin, nK, nCs, (r_ti + 1) * TILE_T, win_row_beg, qkv_idx_dim,
                    idx_k_col_off, nxt);
            }

            Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(slot);
            if (out_busy[slot]) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(slot);
                out_busy[slot] = false;
            }

            auto& kBuf = (slot == 0) ? k16Bf16_0 : k16Bf16_1;
            auto& csBuf = (slot == 0) ? cs4Fp32_0 : cs4Fp32_1;
            auto& oBuf = (slot == 0) ? out4Bf16_0 : out4Bf16_1;

            // Batched 4-block mean -> BF16 -> GemmaRMSNorm -> BF16 -> NeoX RoPE64 (0-ULP exact).
            AscendC::Cast(k16Fp32, kBuf, AscendC::RoundMode::CAST_NONE, 16 * Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t b = 0; b < 4; ++b) {
                int32_t bo = b * 4 * Q4_IDX_D;
                AscendC::Add(k16Fp32[bo], k16Fp32[bo], k16Fp32[bo + 2 * Q4_IDX_D], 2 * Q4_IDX_D);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t b = 0; b < 4; ++b) {
                int32_t bo = b * 4 * Q4_IDX_D;
                AscendC::Add(meanFp32[b * Q4_IDX_D], k16Fp32[bo], k16Fp32[bo + Q4_IDX_D], Q4_IDX_D);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(meanFp32, meanFp32, 0.25f, 4 * Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(oBuf, meanFp32, AscendC::RoundMode::CAST_RINT, 4 * Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(meanFp32, oBuf, AscendC::RoundMode::CAST_NONE, 4 * Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(sqFp32, meanFp32, meanFp32, 4 * Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(red, sqFp32, 64, 8, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (int32_t b = 0; b < 4; ++b) {
                float s = red.GetValue(b * 2) + red.GetValue(b * 2 + 1);
                float rrms = 1.0f / sqrt(s * (1.0f / static_cast<float>(Q4_IDX_D)) + eps);
                AscendC::Muls(meanFp32[b * Q4_IDX_D], meanFp32[b * Q4_IDX_D], rrms, Q4_IDX_D);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(meanFp32[0], meanFp32[0], wFp32[0], 64, 4, rep128);
            AscendC::Mul(meanFp32[64], meanFp32[64], wFp32[64], 64, 4, rep128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(oBuf, meanFp32, AscendC::RoundMode::CAST_RINT, 4 * Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(meanFp32, oBuf, AscendC::RoundMode::CAST_NONE, 4 * Q4_IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t b = 0; b < 4; ++b) {
                auto mb = meanFp32[b * Q4_IDX_D];
                auto csb = csBuf[b * 64];
                ApplyNeoxRope64Inplace(mb, csb, rt0, rt1, rt2, rt3);
            }
            AscendC::Cast(oBuf, meanFp32, AscendC::RoundMode::CAST_RINT, 4 * Q4_IDX_D);

            Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(slot);
            x_v_done[slot] = true;
            Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(slot);
            Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(slot);

            int32_t r_tbeg = r_ti * TILE_T;
            int32_t w_off = r_tbeg - win_row_beg;
            int32_t p0 = posWin.GetValue(w_off);
            int64_t kv0 = slotWin.GetValue(w_off + 3);
            int64_t kv1 = slotWin.GetValue(w_off + 7);
            int64_t kv2 = slotWin.GetValue(w_off + 11);
            int64_t kv3 = slotWin.GetValue(w_off + 15);
            int64_t pg0 = kv0 >> 4;
            if (((p0 >> 2) & 3) == 0 && (kv1 >> 4) == pg0 && (kv2 >> 4) == pg0 &&
                (kv3 >> 4) == pg0) {
                AscendC::DataCopy(compG[pg0 * 4 * Q4_IDX_D], oBuf, 4 * Q4_IDX_D);
            } else {
                int64_t kvs[4] = {kv0, kv1, kv2, kv3};
                for (int32_t b = 0; b < 4; ++b) {
                    int64_t phys_page = kvs[b] >> 4;
                    int32_t blk_in_page = ((p0 + b * 4) >> 2) & 3;
                    AscendC::DataCopy(
                        compG[(phys_page * 4 + blk_in_page) * Q4_IDX_D],
                        oBuf[b * Q4_IDX_D],
                        Q4_IDX_D);
                }
            }
            Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(slot);
            out_busy[slot] = true;
        }

        if (x_v_done[0]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        if (x_v_done[1]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }
        if (out_busy[0]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
        if (out_busy[1]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        ti = run_end;
    }
}

extern "C" __global__ __aicore__ void qwen4_qsa_idx_k_compress_prefill_tail(
    GM_ADDR qkv_idx_gm,
    GM_ADDR positions_gm,
    GM_ADDR slot_mapping_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR idx_k_tails_gm,
    int32_t num_seqs,
    int32_t qkv_idx_dim,
    int32_t idx_k_col_off)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_seqs) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);
    uint32_t off = 0;
    auto tailBf16 = Q4UbAlloc<bfloat16_t>(ub, 3 * Q4_IDX_D, off);
    auto curBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_IDX_D, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto i64Buf = Q4UbAlloc<int64_t>(ub, 4, off);

    AscendC::GlobalTensor<bfloat16_t> inG, tailG;
    AscendC::GlobalTensor<int32_t> posG, qslG, reqG;
    AscendC::GlobalTensor<int64_t> slotG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_idx_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    reqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    tailG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_tails_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cp1i64{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    for (int32_t s = bid; s < num_seqs; s += nblocks) {
        AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t q0 = i32Buf.GetValue(0);
        int32_t q1 = i32Buf.GetValue(1);
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, reqG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t req_slot = i32Buf.GetValue(0);

        int64_t tail_off = static_cast<int64_t>(req_slot) * 3 * Q4_IDX_D;
        AscendC::DataCopy(tailBf16, tailG[tail_off], 3 * Q4_IDX_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        int32_t start_rel = (q_len > 4) ? (q_len - 4) : 0;
        for (int32_t rel = start_rel; rel < q_len; ++rel) {
            int32_t t = q0 + rel;
            AscendC::DataCopyPad(i32Buf, posG[t], cp1i32, pad32);
            AscendC::DataCopyPad(i64Buf, slotG[t], cp1i64, pad64);
            AscendC::DataCopy(curBf16, inG[static_cast<int64_t>(t) * qkv_idx_dim + idx_k_col_off], Q4_IDX_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t pos = i32Buf.GetValue(0);
            int64_t kv_slot = i64Buf.GetValue(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            if (kv_slot >= 0) {
                int32_t rem = pos & 3;
                if (rem < 3) {
                    AscendC::DataCopy(tailBf16[rem * Q4_IDX_D], curBf16, Q4_IDX_D);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(tailG[tail_off], tailBf16, 3 * Q4_IDX_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 14. QSA Block-4 ReLU Indexer Scoring (for long context > 2051 tokens)
//     idx_q [T, 4, 128], idx_k_comp_cache [num_pages+1, 4, 128], block_table [B, max_pages]
//     -> scores [T, max_blks] FP32 (sum_{h=0..3} max(0, dot(iq[h], ik[b])), -1e30f beyond vis,
//        optional +1e20f forced-local when has_min_pos!=0 and blk >= (min_pos >> 2))
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_idx_score(
    GM_ADDR idx_q_gm,
    GM_ADDR idx_k_comp_gm,
    GM_ADDR block_table_gm,
    GM_ADDR positions_gm,
    GM_ADDR tok_to_seq_gm,
    GM_ADDR min_pos_gm,
    GM_ADDR scores_out_gm,
    int32_t num_rows,
    int32_t max_pages,
    int32_t max_blks,
    int32_t has_min_pos)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Tile 64 blocks (= 16 KV pages) per work item with DaVinci src1RepStride=0 broadcast!
    // Zero V_S stalls on full 64-block tiles, 24 vector instructions for all 64 blocks x 4 heads.
    constexpr int32_t BLK_TILE = 64;
    int32_t n_tiles = (max_blks + BLK_TILE - 1) / BLK_TILE;
    int32_t total = num_rows * n_tiles;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 96 * 1024);
    uint32_t off = 0;
    auto qBf16 = Q4UbAlloc<bfloat16_t>(ub, 4 * Q4_IDX_D, off);       // 1 KB
    auto qFp32 = Q4UbAlloc<float>(ub, 4 * Q4_IDX_D, off);            // 2 KB
    auto kBf16 = Q4UbAlloc<bfloat16_t>(ub, BLK_TILE * Q4_IDX_D, off);// 16 KB
    auto kFp32 = Q4UbAlloc<float>(ub, BLK_TILE * Q4_IDX_D, off);     // 32 KB
    auto prodFp32 = Q4UbAlloc<float>(ub, BLK_TILE * Q4_IDX_D, off);  // 32 KB
    auto dotVec = Q4UbAlloc<float>(ub, BLK_TILE, off);               // 256 B
    auto scOut = Q4UbAlloc<float>(ub, BLK_TILE, off);                // 256 B
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 32, off);                   // 128 B

    AscendC::GlobalTensor<bfloat16_t> iqG, ikG;
    AscendC::GlobalTensor<int32_t> btG, posG, seqG, minPosG;
    AscendC::GlobalTensor<float> scG;
    iqG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_gm));
    ikG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_comp_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    seqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_to_seq_gm));
    if (has_min_pos != 0) {
        minPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(min_pos_gm));
    }
    scG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scores_out_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::BinaryRepeatParams repRowBcast{1, 1, 1, 16, 16, 0};
    AscendC::BinaryRepeatParams repRowFold{1, 1, 1, 16, 16, 16};

    int32_t loaded_r = -1;
    int32_t cur_vis_blks = 0;
    int32_t cur_seq = 0;
    int32_t cur_local_start = 0x7fffffff;

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t r = task / n_tiles;
        int32_t ti = task % n_tiles;
        int32_t b_start = ti * BLK_TILE;
        int32_t b_cnt = max_blks - b_start;
        if (b_cnt > BLK_TILE) b_cnt = BLK_TILE;

        if (r != loaded_r) {
            AscendC::DataCopy(qBf16, iqG[static_cast<int64_t>(r) * 4 * Q4_IDX_D], 4 * Q4_IDX_D);
            AscendC::DataCopyPad(i32Buf, posG[r], cp1i32, pad32);
            AscendC::DataCopyPad(i32Buf[8], seqG[r], cp1i32, pad32);
            if (has_min_pos != 0) {
                AscendC::DataCopyPad(i32Buf[16], minPosG[r], cp1i32, pad32);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t pos = i32Buf.GetValue(0);
            cur_vis_blks = (pos >= 0) ? ((pos + 1) >> 2) : 0;
            cur_seq = i32Buf.GetValue(8);
            if (has_min_pos != 0) {
                int32_t mp = i32Buf.GetValue(16);
                cur_local_start = (mp > 0) ? (mp >> 2) : 0;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, 4 * Q4_IDX_D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            loaded_r = r;
        }

        int32_t valid = cur_vis_blks - b_start;
        if (valid <= 0) {
            AscendC::Duplicate(scOut, -1.0e30f, BLK_TILE);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (b_cnt == BLK_TILE) {
                AscendC::DataCopy(scG[static_cast<int64_t>(r) * max_blks + b_start], scOut, BLK_TILE);
            } else {
                AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(b_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPad(scG[static_cast<int64_t>(r) * max_blks + b_start], scOut, cpOut);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }
        if (valid > b_cnt) valid = b_cnt;

        if (has_min_pos != 0 && b_start >= cur_local_start) {
            AscendC::Duplicate(scOut, 1.0e20f, BLK_TILE);
            if (valid < b_cnt) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (int32_t j = valid; j < b_cnt; ++j) {
                    scOut.SetValue(j, -1.0e30f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            }
            if (b_cnt == BLK_TILE) {
                AscendC::DataCopy(scG[static_cast<int64_t>(r) * max_blks + b_start], scOut, BLK_TILE);
            } else {
                AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(b_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPad(scG[static_cast<int64_t>(r) * max_blks + b_start], scOut, cpOut);
            }
            if (valid < b_cnt) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        int32_t p_start = b_start >> 2;  // 4 blocks per page
        int32_t n_p = (valid + 3) >> 2;  // <= 16 pages
        AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(n_p * 4), 0, 0, 0};
        AscendC::DataCopyPad(i32Buf, btG[static_cast<int64_t>(cur_seq) * max_pages + p_start], cpBt, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        for (int32_t p = 0; p < n_p; ++p) {
            int32_t phys = i32Buf.GetValue(p);
            AscendC::DataCopy(
                kBf16[p * 4 * Q4_IDX_D], ikG[static_cast<int64_t>(phys) * 4 * Q4_IDX_D], 4 * Q4_IDX_D);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, valid * Q4_IDX_D);
        AscendC::Duplicate(scOut, 0.0f, BLK_TILE);
        AscendC::Duplicate(dotVec, 0.0f, BLK_TILE);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t h = 0; h < 4; ++h) {
            auto qh = qFp32[h * Q4_IDX_D];
            AscendC::Mul(prodFp32[0],  kFp32[0],  qh[0],  64, valid, repRowBcast);
            AscendC::Mul(prodFp32[64], kFp32[64], qh[64], 64, valid, repRowBcast);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(prodFp32[0], prodFp32[0], prodFp32[64], 64, valid, repRowFold);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(dotVec, prodFp32[0], 64, valid, 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(dotVec, dotVec, 0.0f, BLK_TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(scOut, scOut, dotVec, BLK_TILE);
            AscendC::PipeBarrier<PIPE_V>();
        }

        const bool has_local_patch = (has_min_pos != 0 && b_start + valid > cur_local_start);
        const bool need_scalar_patch = (valid < b_cnt) || has_local_patch;
        if (!need_scalar_patch && b_cnt == BLK_TILE) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(scG[static_cast<int64_t>(r) * max_blks + b_start], scOut, BLK_TILE);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        } else {
            if (need_scalar_patch) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                if (has_local_patch) {
                    int32_t loc_lo = cur_local_start - b_start;
                    if (loc_lo < 0) loc_lo = 0;
                    for (int32_t j = loc_lo; j < valid; ++j) {
                        scOut.SetValue(j, 1.0e20f);
                    }
                }
                for (int32_t j = valid; j < b_cnt; ++j) {
                    scOut.SetValue(j, -1.0e30f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            }
            if (b_cnt == BLK_TILE) {
                AscendC::DataCopy(scG[static_cast<int64_t>(r) * max_blks + b_start], scOut, BLK_TILE);
            } else {
                AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(b_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPad(scG[static_cast<int64_t>(r) * max_blks + b_start], scOut, cpOut);
            }
            if (need_scalar_patch) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 14a-1. QSA Tile Mean of Indexer Q ([T, 4, 128] BF16 -> [N, 4, 128] BF16)
//        Replaces eager .float().mean(dim=1).to(bf16) + torch.cat with 1 AIV launch.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_tile_mean_idx_q(
    GM_ADDR idx_q_gm,
    GM_ADDR tile_begs_gm,
    GM_ADDR tile_lens_gm,
    GM_ADDR out_gm,
    int32_t num_tiles)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t ROW_ELEMS = 4 * Q4_IDX_D;   // 512 BF16 = 1 KB
    constexpr int32_t CHUNK_ROWS = 16;            // 16 rows = 16 KB BF16 / 32 KB FP32
    constexpr int32_t CHUNK_ELEMS = CHUNK_ROWS * ROW_ELEMS;

    const int32_t bid = AscendC::GetBlockIdx();
    const int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_tiles) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 72 * 1024);
    uint32_t off = 0;
    auto inBf16_0 = Q4UbAlloc<bfloat16_t>(ub, CHUNK_ELEMS, off); // 16 KB
    auto inBf16_1 = Q4UbAlloc<bfloat16_t>(ub, CHUNK_ELEMS, off); // 16 KB
    auto inFp32 = Q4UbAlloc<float>(ub, CHUNK_ELEMS, off);        // 32 KB
    auto accFp32 = Q4UbAlloc<float>(ub, ROW_ELEMS, off);         // 2 KB
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, ROW_ELEMS, off);    // 1 KB
    auto metaI32 = Q4UbAlloc<int32_t>(ub, 16, off);              // 64 B

    AscendC::GlobalTensor<bfloat16_t> iqG, outG;
    AscendC::GlobalTensor<int32_t> begsG, lensG;
    iqG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    begsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_begs_gm));
    lensG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_lens_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    for (int32_t t = bid; t < num_tiles; t += nblocks) {
        AscendC::DataCopyPad(metaI32, begsG[t], cp1i32, pad32);
        AscendC::DataCopyPad(metaI32[8], lensG[t], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const int32_t beg = metaI32.GetValue(0);
        const int32_t cnt = metaI32.GetValue(8);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        AscendC::Duplicate(accFp32, 0.0f, ROW_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();

        if (cnt > 0) {
            const int32_t n_chunks = (cnt + CHUNK_ROWS - 1) / CHUNK_ROWS;
            const int32_t first_rows = (cnt < CHUNK_ROWS) ? cnt : CHUNK_ROWS;
            AscendC::DataCopy(
                inBf16_0, iqG[static_cast<int64_t>(beg) * ROW_ELEMS], first_rows * ROW_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            for (int32_t c = 0; c < n_chunks; ++c) {
                const bool use1 = (c & 1) != 0;
                const int32_t r0 = c * CHUNK_ROWS;
                const int32_t cur_rows = (cnt - r0 < CHUNK_ROWS) ? (cnt - r0) : CHUNK_ROWS;
                auto& curBuf = use1 ? inBf16_1 : inBf16_0;

                if (c + 1 < n_chunks) {
                    const int32_t nr0 = (c + 1) * CHUNK_ROWS;
                    const int32_t nxt_rows = (cnt - nr0 < CHUNK_ROWS) ? (cnt - nr0) : CHUNK_ROWS;
                    auto& nxtBuf = use1 ? inBf16_0 : inBf16_1;
                    if (c >= 1) {
                        if (use1) {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        } else {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        }
                    }
                    AscendC::DataCopy(
                        nxtBuf,
                        iqG[static_cast<int64_t>(beg + nr0) * ROW_ELEMS],
                        nxt_rows * ROW_ELEMS);
                    if (use1) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    } else {
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    }
                }

                if (use1) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                }
                AscendC::Cast(
                    inFp32, curBuf, AscendC::RoundMode::CAST_NONE, cur_rows * ROW_ELEMS);
                if (c + 2 < n_chunks) {
                    if (use1) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    } else {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();

                if (cur_rows == CHUNK_ROWS) {
                    AscendC::Add(inFp32[0], inFp32[0], inFp32[8 * ROW_ELEMS], 8 * ROW_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(inFp32[0], inFp32[0], inFp32[4 * ROW_ELEMS], 4 * ROW_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(inFp32[0], inFp32[0], inFp32[2 * ROW_ELEMS], 2 * ROW_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(inFp32[0], inFp32[0], inFp32[ROW_ELEMS], ROW_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accFp32, accFp32, inFp32[0], ROW_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    for (int32_t r = 0; r < cur_rows; ++r) {
                        AscendC::Add(accFp32, accFp32, inFp32[r * ROW_ELEMS], ROW_ELEMS);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
            }
            AscendC::Muls(accFp32, accFp32, 1.0f / static_cast<float>(cnt), ROW_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, ROW_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[static_cast<int64_t>(t) * ROW_ELEMS], outBf16, ROW_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 14a-1b. Fused QSA Cube Indexer Score Epilogue ([N, 4, B] BF16 -> [N, B] FP32)
//         Replaces 5 PyTorch ops:
//           sc = relu(dots.float()).view(N, 4, B).sum(dim=1)
//           sc.masked_fill_(blk >= vis_blk, -1.0e30)
//           sc.masked_fill_(blk >= local_start & blk < vis_blk, 1.0e20)  // optional
//         Uses 2D (row, col_tile) 40-core partitioning, preloaded pos metadata,
//         2-slot ping-pong MTE2/V/MTE3 double buffering, and zero-MTE2 bypass
//         for pure-future / pure-local tiles.
// ============================================================================
__aicore__ inline void Q4CubeIdxLoadTile(
    AscendC::LocalTensor<bfloat16_t>& dst,
    AscendC::GlobalTensor<bfloat16_t>& dotsG,
    int32_t row,
    int32_t c_beg,
    int32_t n,
    int32_t num_blks,
    int32_t tile_b)
{
    const bool aligned = ((num_blks & 15) == 0) && ((n & 15) == 0);
    if (aligned) {
        for (int32_t h = 0; h < 4; ++h) {
            const int64_t off = (static_cast<int64_t>(row) * 4 + h) * num_blks + c_beg;
            AscendC::DataCopy(dst[h * tile_b], dotsG[off], n);
        }
    } else {
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(n * 2), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
        for (int32_t h = 0; h < 4; ++h) {
            const int64_t off = (static_cast<int64_t>(row) * 4 + h) * num_blks + c_beg;
            AscendC::DataCopyPad(dst[h * tile_b], dotsG[off], cp, pad);
        }
    }
}

__aicore__ inline int32_t Q4CubeIdxClassifyTile(
    int32_t t,
    int32_t n_col_tiles,
    int32_t tile_b,
    int32_t num_blks,
    bool preload_meta,
    int32_t has_min_pos,
    AscendC::LocalTensor<int32_t>& maxPosUb,
    AscendC::LocalTensor<int32_t>& minPosUb,
    AscendC::GlobalTensor<int32_t>& maxPosG,
    AscendC::GlobalTensor<int32_t>& minPosG,
    int32_t& row,
    int32_t& c_beg,
    int32_t& n,
    int32_t& vis_blk,
    int32_t& local_start)
{
    row = t / n_col_tiles;
    c_beg = (t - row * n_col_tiles) * tile_b;
    n = num_blks - c_beg;
    if (n > tile_b) n = tile_b;
    int32_t max_p = 0;
    int32_t min_p = 0;
    if (preload_meta) {
        max_p = maxPosUb.GetValue(row);
        if (has_min_pos) {
            min_p = minPosUb.GetValue(row);
        }
    } else {
        AscendC::DataCopyExtParams cp1{1, 4u, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
        AscendC::DataCopyPad(maxPosUb, maxPosG[row], cp1, pad32);
        if (has_min_pos) {
            AscendC::DataCopyPad(minPosUb, minPosG[row], cp1, pad32);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        max_p = maxPosUb.GetValue(0);
        if (has_min_pos) {
            min_p = minPosUb.GetValue(0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
    }
    vis_blk = (max_p + 1 > 0) ? ((max_p + 1) >> 2) : 0;
    local_start = has_min_pos ? ((min_p > 0) ? (min_p >> 2) : 0) : vis_blk;
    if (c_beg >= vis_blk) return 2;
    if (c_beg >= local_start && c_beg + n <= vis_blk) return 1;
    return 0;
}

extern "C" __global__ __aicore__ void qwen4_qsa_cube_idx_score_epilogue(
    GM_ADDR dots_gm,
    GM_ADDR max_pos_gm,
    GM_ADDR min_pos_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t num_blks,
    int32_t tile_b,
    int32_t has_min_pos)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_TILE_B = 1024;
    constexpr int32_t MAX_META_ROWS = 256;

    const int32_t bid = AscendC::GetBlockIdx();
    const int32_t nblocks = AscendC::GetBlockNum();
    if (num_rows <= 0 || num_blks <= 0 || tile_b <= 0 || tile_b > MAX_TILE_B) return;

    const int32_t n_col_tiles = (num_blks + tile_b - 1) / tile_b;
    const int32_t total_tiles = num_rows * n_col_tiles;
    const int32_t per_core = (total_tiles + nblocks - 1) / nblocks;
    const int32_t t_beg = bid * per_core;
    int32_t t_end = t_beg + per_core;
    if (t_end > total_tiles) t_end = total_tiles;
    if (t_beg >= t_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);
    uint32_t off = 0;
    auto inBf16_0 = Q4UbAlloc<bfloat16_t>(ub, 4 * MAX_TILE_B, off); // 8 KB
    auto inBf16_1 = Q4UbAlloc<bfloat16_t>(ub, 4 * MAX_TILE_B, off); // 8 KB
    auto dotsFp32 = Q4UbAlloc<float>(ub, 4 * MAX_TILE_B, off);      // 16 KB
    auto outFp32_0 = Q4UbAlloc<float>(ub, MAX_TILE_B, off);         // 4 KB
    auto outFp32_1 = Q4UbAlloc<float>(ub, MAX_TILE_B, off);         // 4 KB
    auto iotaFp32 = Q4UbAlloc<float>(ub, MAX_TILE_B, off);          // 4 KB
    auto posFp32 = Q4UbAlloc<float>(ub, MAX_TILE_B, off);           // 4 KB
    auto constLocalF = Q4UbAlloc<float>(ub, MAX_TILE_B, off);       // 4 KB
    auto constFutureF = Q4UbAlloc<float>(ub, MAX_TILE_B, off);      // 4 KB
    auto maskBits = Q4UbAlloc<uint8_t>(ub, MAX_TILE_B / 8, off);    // 128 B
    auto maxPosUb = Q4UbAlloc<int32_t>(ub, MAX_META_ROWS, off);     // 1 KB
    auto minPosUb = Q4UbAlloc<int32_t>(ub, MAX_META_ROWS, off);     // 1 KB

    AscendC::GlobalTensor<bfloat16_t> dotsG;
    AscendC::GlobalTensor<int32_t> maxPosG, minPosG;
    AscendC::GlobalTensor<float> outG;
    dotsG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dots_gm));
    maxPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(max_pos_gm));
    if (has_min_pos) {
        minPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(min_pos_gm));
    }
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));

    // Preload row metadata once when num_rows <= MAX_META_ROWS (zero per-tile MTE2_S stalls).
    const bool preload_meta = (num_rows <= MAX_META_ROWS);
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    if (preload_meta) {
        AscendC::DataCopyExtParams cpMeta{1, static_cast<uint32_t>(num_rows * 4), 0, 0, 0};
        AscendC::DataCopyPad(maxPosUb, maxPosG, cpMeta, pad32);
        if (has_min_pos) {
            AscendC::DataCopyPad(minPosUb, minPosG, cpMeta, pad32);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }

    // Initialize V-pipe constant tables once per core (16 scalar writes + V-pipe doubling).
    for (int32_t i = 0; i < 16; ++i) {
        iotaFp32.SetValue(i, static_cast<float>(i));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    for (int32_t step = 16; step < tile_b; step <<= 1) {
        AscendC::Adds(iotaFp32[step], iotaFp32, static_cast<float>(step), step);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Duplicate(constLocalF, 1.0e20f, tile_b);
    AscendC::Duplicate(constFutureF, -1.0e30f, tile_b);
    AscendC::PipeBarrier<PIPE_V>();

    if (preload_meta) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }

    bool slot_in_flight[2] = {false, false};
    bool slot_v_done[2] = {false, false};
    bool slot_out_in_flight[2] = {false, false};

    // Prefetch first tile (t_beg) into slot 0 if it needs MTE2.
    {
        int32_t r0, cb0, n0, vb0, ls0;
        if (Q4CubeIdxClassifyTile(
                t_beg, n_col_tiles, tile_b, num_blks, preload_meta, has_min_pos,
                maxPosUb, minPosUb, maxPosG, minPosG, r0, cb0, n0, vb0, ls0) == 0) {
            Q4CubeIdxLoadTile(inBf16_0, dotsG, r0, cb0, n0, num_blks, tile_b);
            Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(0);
            slot_in_flight[0] = true;
        }
    }

    for (int32_t t = t_beg; t < t_end; ++t) {
        const int32_t cur = (t - t_beg) & 1;
        const int32_t nxt = cur ^ 1;
        int32_t row, c_beg, n, vis_blk, local_start;
        const int32_t kind = Q4CubeIdxClassifyTile(
            t, n_col_tiles, tile_b, num_blks, preload_meta, has_min_pos,
            maxPosUb, minPosUb, maxPosG, minPosG, row, c_beg, n, vis_blk, local_start);

        // Issue prefetch for t + 1 into nxt slot before V compute on cur slot.
        if (t + 1 < t_end) {
            int32_t nr, ncb, nn, nvb, nls;
            if (Q4CubeIdxClassifyTile(
                    t + 1, n_col_tiles, tile_b, num_blks, preload_meta, has_min_pos,
                    maxPosUb, minPosUb, maxPosG, minPosG, nr, ncb, nn, nvb, nls) == 0) {
                if (slot_v_done[nxt]) {
                    Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
                    slot_v_done[nxt] = false;
                }
                auto& inNxt = (nxt == 0) ? inBf16_0 : inBf16_1;
                Q4CubeIdxLoadTile(inNxt, dotsG, nr, ncb, nn, num_blks, tile_b);
                Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(nxt);
                slot_in_flight[nxt] = true;
            }
        }

        if (slot_out_in_flight[cur]) {
            Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
            slot_out_in_flight[cur] = false;
        }
        auto& outCur = (cur == 0) ? outFp32_0 : outFp32_1;
        const int32_t n_align = (n + 15) & ~15;

        if (kind == 2) {
            AscendC::Duplicate(outCur, -1.0e30f, n_align);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (kind == 1) {
            AscendC::Duplicate(outCur, 1.0e20f, n_align);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            if (slot_in_flight[cur]) {
                Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(cur);
                slot_in_flight[cur] = false;
            }
            auto& inCur = (cur == 0) ? inBf16_0 : inBf16_1;
            AscendC::Cast(dotsFp32, inCur, AscendC::RoundMode::CAST_NONE, 4 * tile_b);
            Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
            slot_v_done[cur] = true;
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Maxs(dotsFp32, dotsFp32, 0.0f, 4 * tile_b);
            AscendC::PipeBarrier<PIPE_V>();

            // Sequential sum ((h0 + h1) + h2) + h3 matches PyTorch sum(dim=1) exactly;
            // tree sum (h0 + h1) + (h2 + h3) uses 1 fewer PipeBarrier.
            AscendC::Add(dotsFp32[0], dotsFp32[0], dotsFp32[tile_b], n_align);
            AscendC::Add(dotsFp32[2 * tile_b], dotsFp32[2 * tile_b], dotsFp32[3 * tile_b], n_align);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(outCur, dotsFp32[0], dotsFp32[2 * tile_b], n_align);
            AscendC::PipeBarrier<PIPE_V>();

            const int32_t c_end = c_beg + n;
            const bool has_local = (local_start < vis_blk) && (c_end > local_start) && (c_beg < vis_blk);
            const bool has_future = (c_end > vis_blk);
            if (has_local || has_future) {
                const int32_t n_cmp = (n + 63) & ~63;
                AscendC::Adds(posFp32, iotaFp32, static_cast<float>(c_beg), n_cmp);
                AscendC::PipeBarrier<PIPE_V>();
                if (has_local) {
                    AscendC::CompareScalar(
                        maskBits, posFp32, static_cast<float>(local_start), AscendC::CMPMODE::GE, n_cmp);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(
                        outCur, maskBits, constLocalF, outCur, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n_cmp);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (has_future) {
                    AscendC::CompareScalar(
                        maskBits, posFp32, static_cast<float>(vis_blk), AscendC::CMPMODE::GE, n_cmp);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(
                        outCur, maskBits, constFutureF, outCur, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n_cmp);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        }

        Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
        Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
        const int64_t out_off = static_cast<int64_t>(row) * num_blks + c_beg;
        if (((num_blks & 7) == 0) && ((n & 7) == 0)) {
            AscendC::DataCopy(outG[out_off], outCur, n);
        } else {
            AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
            AscendC::DataCopyPad(outG[out_off], outCur, cpOut);
        }
        Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
        slot_out_in_flight[cur] = true;
    }

    for (int32_t s = 0; s < 2; ++s) {
        if (slot_v_done[s]) {
            Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(s);
        }
        if (slot_out_in_flight[s]) {
            Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(s);
        }
    }
}

// ============================================================================
// 14a-2. Exact Ascending int32 Row Sort (Hardware V-pipe Sort32 + MrgSort, K <= 1024)
//        Uses hardware Sort32 + 4-way MrgSort + Extract for |v| <= 2^23 (all QSA block IDs),
//        with exact LSD radix fallback for arbitrary large int32 values.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_sort_int32_rows(
    GM_ADDR in_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t k_len)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_K = 1024;

    const int32_t bid = AscendC::GetBlockIdx();
    const int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows || k_len <= 0 || k_len > MAX_K) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 40 * 1024);
    uint32_t off = 0;
    auto bufA = Q4UbAlloc<int32_t>(ub, MAX_K, off);        // 4 KB
    auto keyF32 = Q4UbAlloc<float>(ub, MAX_K, off);        // 4 KB
    auto sortA = Q4UbAlloc<float>(ub, MAX_K * 2, off);     // 8 KB (also aliases radix bufB)
    auto sortB = Q4UbAlloc<float>(ub, MAX_K * 2, off);     // 8 KB (also aliases radix cnt)
    auto extVal = Q4UbAlloc<float>(ub, MAX_K, off);        // 4 KB
    auto extIdx = Q4UbAlloc<uint32_t>(ub, MAX_K, off);     // 4 KB
    auto redBuf = Q4UbAlloc<float>(ub, 64, off);           // 256 B
    auto maxBuf = Q4UbAlloc<float>(ub, 16, off);           // 64 B

    AscendC::GlobalTensor<int32_t> inG, outG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(in_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_gm));

    AscendC::DataCopyExtParams cpRow{1, static_cast<uint32_t>(k_len * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    const bool aligned_copy = ((k_len & 7) == 0);
    const int32_t n_runs = (k_len + 31) / 32;
    const int32_t k_pad = n_runs * 32;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        const int64_t row_off = static_cast<int64_t>(r) * k_len;
        if (aligned_copy) {
            AscendC::DataCopy(bufA, inG[row_off], k_len);
        } else {
            AscendC::DataCopyPad(bufA, inG[row_off], cpRow, pad32);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        if (k_len == 1) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(outG[row_off], bufA, cpRow);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            continue;
        }

        AscendC::Cast(keyF32, bufA, AscendC::RoundMode::CAST_NONE, k_len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(extVal, keyF32, k_len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxBuf, extVal, redBuf, k_len, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float max_abs = maxBuf.GetValue(0);

        if (max_abs <= 8388608.0f) {
            // Negate so descending Sort32 + MrgSort yields exact ascending int32 order.
            // Raw int32 values travel directly in the uint32 payload slot of Sort32.
            AscendC::Muls(keyF32, keyF32, -1.0f, k_len);
            if (k_pad > k_len) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                for (int32_t i = k_len; i < k_pad; ++i) {
                    keyF32.SetValue(i, -3.4e38f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            } else {
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Sort32(sortA, keyF32, bufA.ReinterpretCast<uint32_t>(), n_runs);
            AscendC::PipeBarrier<PIPE_V>();

            int32_t cur_runs = n_runs;
            uint16_t full_len = 32;
            uint16_t last_len = 32;
            bool in_a = true;
            while (cur_runs > 1) {
                auto& src = in_a ? sortA : sortB;
                auto& dst = in_a ? sortB : sortA;
                int32_t next_runs = (cur_runs + 3) / 4;
                for (int32_t g = 0; g < next_runs; ++g) {
                    int32_t base = g * 4;
                    int32_t cnt = cur_runs - base;
                    if (cnt > 4) cnt = 4;
                    int32_t dst_off = base * static_cast<int32_t>(full_len) * 2;
                    if (cnt == 1) {
                        AscendC::Adds(
                            dst[dst_off], src[dst_off], 0.0f, static_cast<int32_t>(last_len) * 2);
                    } else {
                        uint16_t lens[4] = {0, 0, 0, 0};
                        int32_t offs[4] = {dst_off, dst_off, dst_off, dst_off};
                        for (int32_t j = 0; j < cnt; ++j) {
                            lens[j] = (base + j == cur_runs - 1) ? last_len : full_len;
                            offs[j] = (base + j) * static_cast<int32_t>(full_len) * 2;
                        }
                        uint16_t vbit = static_cast<uint16_t>((1u << cnt) - 1u);
                        AscendC::MrgSortSrcList<float> slist(
                            src[offs[0]], src[offs[1]], src[offs[2]], src[offs[3]]);
                        AscendC::MrgSort<float>(
                            dst[dst_off], slist, AscendC::MrgSort4Info(lens, false, vbit, 1));
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                last_len = static_cast<uint16_t>(((cur_runs - 1) % 4) * full_len + last_len);
                full_len = static_cast<uint16_t>(full_len * 4);
                cur_runs = next_runs;
                in_a = !in_a;
            }
            auto& finalSorted = in_a ? sortA : sortB;
            AscendC::Extract(extVal, extIdx, finalSorted, n_runs);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (aligned_copy) {
                AscendC::DataCopy(outG[row_off], extIdx.ReinterpretCast<int32_t>(), k_len);
            } else {
                AscendC::DataCopyPad(outG[row_off], extIdx.ReinterpretCast<int32_t>(), cpRow);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        } else {
            auto bufB = sortA.ReinterpretCast<int32_t>();
            auto cnt = sortB.ReinterpretCast<int32_t>();
            int32_t min_v = bufA.GetValue(0);
            int32_t max_v = min_v;
            for (int32_t i = 1; i < k_len; ++i) {
                int32_t v = bufA.GetValue(i);
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            bool flip_sign = false;
            int32_t n_passes = 0;
            if (min_v < max_v) {
                if (min_v >= 0) {
                    if (max_v < 256) {
                        n_passes = 1;
                    } else if (max_v < 65536) {
                        n_passes = 2;
                    } else if (max_v < 16777216) {
                        n_passes = 3;
                    } else {
                        n_passes = 4;
                    }
                } else {
                    flip_sign = true;
                    n_passes = 4;
                    for (int32_t i = 0; i < k_len; ++i) {
                        uint32_t u = static_cast<uint32_t>(bufA.GetValue(i)) ^ 0x80000000u;
                        bufA.SetValue(i, static_cast<int32_t>(u));
                    }
                }
            }
            for (int32_t pass = 0; pass < n_passes; ++pass) {
                const int32_t shift = pass * 8;
                auto& src = ((pass & 1) == 0) ? bufA : bufB;
                auto& dst = ((pass & 1) == 0) ? bufB : bufA;
                for (int32_t b = 0; b < 256; ++b) {
                    cnt.SetValue(b, 0);
                }
                for (int32_t i = 0; i < k_len; ++i) {
                    int32_t bucket = static_cast<int32_t>(
                        (static_cast<uint32_t>(src.GetValue(i)) >> shift) & 0xFFu);
                    cnt.SetValue(bucket, cnt.GetValue(bucket) + 1);
                }
                int32_t acc = 0;
                for (int32_t b = 0; b < 256; ++b) {
                    int32_t c = cnt.GetValue(b);
                    cnt.SetValue(b, acc);
                    acc += c;
                }
                for (int32_t i = 0; i < k_len; ++i) {
                    int32_t val = src.GetValue(i);
                    int32_t bucket = static_cast<int32_t>(
                        (static_cast<uint32_t>(val) >> shift) & 0xFFu);
                    int32_t pos = cnt.GetValue(bucket);
                    dst.SetValue(pos, val);
                    cnt.SetValue(bucket, pos + 1);
                }
            }
            auto& res = ((n_passes & 1) == 0) ? bufA : bufB;
            if (flip_sign) {
                for (int32_t i = 0; i < k_len; ++i) {
                    uint32_t u = static_cast<uint32_t>(res.GetValue(i)) ^ 0x80000000u;
                    res.SetValue(i, static_cast<int32_t>(u));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            if (aligned_copy) {
                AscendC::DataCopy(outG[row_off], res, k_len);
            } else {
                AscendC::DataCopyPad(outG[row_off], res, cpRow);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

// ============================================================================
// 14b. QSA Block-4 Sparse KV + Open-Tail Gather (pure 40-core DMA for Cube FIA!)
//      Gathers 512 selected Block-4 blocks (2048 tok) + 0..3 open-tail tokens into
//      contiguous k_out/v_out [T, out_kv_stride, 256] BF16 for CANN BSND Cube FIA!
//      If a sequence in a mixed batch has full_blks < max_sparse_blks, copies all
//      vis_len dense tokens [0..vis_len-1] directly (100% exact).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_gather_sparse_kv(
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    GM_ADDR block_table_gm,
    GM_ADDR positions_gm,
    GM_ADDR tok_to_seq_gm,
    GM_ADDR sparse_blks_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    int32_t num_rows,
    int32_t max_pages,
    int32_t max_sparse_blks,
    int32_t out_kv_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t BLK_CHUNK = 32;  // 32 Block-4 blocks = 128 KV tokens per task
    constexpr int32_t BT_CACHE_CAP = 2048;
    int32_t n_chunks = (max_sparse_blks + BLK_CHUNK - 1) / BLK_CHUNK;  // 16 for 512
    int32_t total = num_rows * n_chunks;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto btCache = Q4UbAlloc<int32_t>(ub, BT_CACHE_CAP, off);      // 8 KB
    auto blkBuf = Q4UbAlloc<int32_t>(ub, BLK_CHUNK, off);          // 128 B
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);                 // 64 B
    constexpr int32_t BATCH_BLKS = 4;                              // 4 Block-4 = 16 KV tokens = 8 KB
    constexpr int32_t BATCH_ELEMS = BATCH_BLKS * 4 * Q4_QSA_D;     // 4096 BF16 = 8 KB
    auto kBuf0 = Q4UbAlloc<bfloat16_t>(ub, BATCH_ELEMS, off);      // 8 KB
    auto vBuf0 = Q4UbAlloc<bfloat16_t>(ub, BATCH_ELEMS, off);      // 8 KB
    auto kBuf1 = Q4UbAlloc<bfloat16_t>(ub, BATCH_ELEMS, off);      // 8 KB
    auto vBuf1 = Q4UbAlloc<bfloat16_t>(ub, BATCH_ELEMS, off);      // 8 KB

    AscendC::GlobalTensor<bfloat16_t> kcG, vcG, koG, voG;
    AscendC::GlobalTensor<int32_t> btG, posG, seqG, sbG;
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));
    koG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_out_gm));
    voG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_out_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    seqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_to_seq_gm));
    sbG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparse_blks_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    int32_t bt_loaded_seq = -1;
    int32_t bt_loaded_pages = 0;

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t r = task / n_chunks;
        int32_t ck = task % n_chunks;
        int32_t b_start = ck * BLK_CHUNK;
        int32_t b_cnt = max_sparse_blks - b_start;
        if (b_cnt > BLK_CHUNK) b_cnt = BLK_CHUNK;

        AscendC::DataCopyPad(i32Buf, posG[r], cp1i32, pad32);
        AscendC::DataCopyPad(i32Buf[8], seqG[r], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t pos = i32Buf.GetValue(0);
        int32_t seq_i = i32Buf.GetValue(8);
        int32_t vis_len = (pos >= 0) ? (pos + 1) : 0;
        if (vis_len <= 0) continue;

        int64_t bt_row = static_cast<int64_t>(seq_i) * max_pages;
        int32_t n_pages = (vis_len + Q4_PAGE_TOK - 1) / Q4_PAGE_TOK;
        int32_t cap_pages = (max_pages < BT_CACHE_CAP) ? max_pages : BT_CACHE_CAP;
        int32_t need_cache = (n_pages < cap_pages) ? n_pages : cap_pages;
        if (seq_i != bt_loaded_seq || need_cache > bt_loaded_pages) {
            AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(need_cache * 4), 0, 0, 0};
            AscendC::DataCopyPad(btCache, btG[bt_row], cpBt, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            bt_loaded_seq = seq_i;
            bt_loaded_pages = need_cache;
        }

        int32_t full_blks = vis_len >> 2;
        int64_t dst_row = static_cast<int64_t>(r) * out_kv_stride;

        if (full_blks >= max_sparse_blks) {
            // Normal sparse long-ctx path: gather selected Block-4 blocks + open tail (ck==0)
            AscendC::DataCopyExtParams cpB{1, static_cast<uint32_t>(b_cnt * 4), 0, 0, 0};
            AscendC::DataCopyPad(
                blkBuf, sbG[static_cast<int64_t>(r) * max_sparse_blks + b_start], cpB, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

            int32_t n_batches = (b_cnt + BATCH_BLKS - 1) / BATCH_BLKS;
            for (int32_t batch = 0; batch < n_batches; ++batch) {
                int32_t j = batch * BATCH_BLKS;
                int32_t g_cnt = b_cnt - j;
                if (g_cnt > BATCH_BLKS) g_cnt = BATCH_BLKS;
                bool use_b1 = (batch & 1) != 0;
                auto& kb = use_b1 ? kBuf1 : kBuf0;
                auto& vb = use_b1 ? vBuf1 : vBuf0;
                if (batch >= 2) {
                    if (use_b1) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                }
                for (int32_t g = 0; g < g_cnt; ++g) {
                    int32_t blk = blkBuf.GetValue(j + g);
                    if (blk < 0 || blk >= full_blks) blk = 0;
                    int32_t pg = blk >> 2;
                    int32_t sub = (blk & 3) * 4;
                    int32_t phys = 0;
                    if (pg < bt_loaded_pages) {
                        phys = btCache.GetValue(pg);
                    } else {
                        AscendC::DataCopyPad(i32Buf, btG[bt_row + pg], cp1i32, pad32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                        phys = i32Buf.GetValue(0);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
                    }
                    int64_t s_off = (static_cast<int64_t>(phys) * Q4_PAGE_TOK + sub) * Q4_QSA_D;
                    int32_t u_off = g * 4 * Q4_QSA_D;
                    AscendC::DataCopy(kb[u_off], kcG[s_off], 4 * Q4_QSA_D);
                    AscendC::DataCopy(vb[u_off], vcG[s_off], 4 * Q4_QSA_D);
                }
                int64_t d_off = (dst_row + static_cast<int64_t>(b_start + j) * 4) * Q4_QSA_D;
                int32_t burst = g_cnt * 4 * Q4_QSA_D;
                if (use_b1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(koG[d_off], kb, burst);
                    AscendC::DataCopy(voG[d_off], vb, burst);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(koG[d_off], kb, burst);
                    AscendC::DataCopy(voG[d_off], vb, burst);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
            if (n_batches >= 1) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            if (n_batches >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            }

            if (ck == 0) {
                int32_t tail_cnt = vis_len & 3;
                if (tail_cnt > 0) {
                    int32_t tail_start = full_blks * 4;
                    int32_t pg = tail_start >> 4;
                    int32_t sub = tail_start & 15;
                    int32_t phys = 0;
                    if (pg < bt_loaded_pages) {
                        phys = btCache.GetValue(pg);
                    } else {
                        AscendC::DataCopyPad(i32Buf, btG[bt_row + pg], cp1i32, pad32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                        phys = i32Buf.GetValue(0);
                    }
                    int64_t s_off = (static_cast<int64_t>(phys) * Q4_PAGE_TOK + sub) * Q4_QSA_D;
                    int64_t d_off = (dst_row + static_cast<int64_t>(max_sparse_blks) * 4) * Q4_QSA_D;
                    AscendC::DataCopy(kBuf0, kcG[s_off], tail_cnt * Q4_QSA_D);
                    AscendC::DataCopy(vBuf0, vcG[s_off], tail_cnt * Q4_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(koG[d_off], kBuf0, tail_cnt * Q4_QSA_D);
                    AscendC::DataCopy(voG[d_off], vBuf0, tail_cnt * Q4_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
        } else {
            // Short seq mixed into a long-ctx batch: copy dense visible tokens directly (page-aligned 16-tok bursts)
            int32_t t_beg = b_start * 4;
            int32_t t_end = t_beg + b_cnt * 4;
            if (t_end > vis_len) t_end = vis_len;
            for (int32_t t = t_beg; t < t_end; ) {
                int32_t pg = t >> 4;
                int32_t sub = t & 15;
                int32_t cnt_t = Q4_PAGE_TOK - sub;
                if (t + cnt_t > t_end) cnt_t = t_end - t;
                int32_t phys = (pg < bt_loaded_pages) ? btCache.GetValue(pg) : 0;
                int64_t s_off = (static_cast<int64_t>(phys) * Q4_PAGE_TOK + sub) * Q4_QSA_D;
                int64_t d_off = (dst_row + static_cast<int64_t>(t)) * Q4_QSA_D;
                AscendC::DataCopy(kBuf0, kcG[s_off], cnt_t * Q4_QSA_D);
                AscendC::DataCopy(vBuf0, vcG[s_off], cnt_t * Q4_QSA_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(koG[d_off], kBuf0, cnt_t * Q4_QSA_D);
                AscendC::DataCopy(voG[d_off], vBuf0, cnt_t * Q4_QSA_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                t += cnt_t;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 15a. QSA Paged GQA + Fused Sigmoid Gate (Dense OR Block-4 Sparse + Open Tail)
//      1 work item per token row (for num_rows > 16 or short ctx <= 128).
//      Handles decode, verify (ragged/uniform), AND sparse prefill cleanly!
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_paged_gqa_fwd(
    GM_ADDR q_gm,
    GM_ADDR gate_gm,
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    GM_ADDR block_table_gm,
    GM_ADDR positions_gm,
    GM_ADDR tok_to_seq_gm,
    GM_ADDR sparse_blks_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_pages,
    int32_t max_sparse_blks,
    float sm_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;
    const bool is_sparse = (sparse_blks_gm != nullptr && max_sparse_blks > 0);

    constexpr int32_t BT_CACHE_CAP = 2048;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 144 * 1024);
    uint32_t off = 0;
    auto qBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto gBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto qFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto oFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto kBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto vBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto kFp32 = Q4UbAlloc<float>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto vFp32 = Q4UbAlloc<float>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto prodFp32 = Q4UbAlloc<float>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto partFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_REDUCE_STRIDE, off);
    auto scoresFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_SCORE_STRIDE, off);
    auto probsFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_SCORE_STRIDE, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto blkBuf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto btCache = Q4UbAlloc<int32_t>(ub, BT_CACHE_CAP, off);

    AscendC::GlobalTensor<bfloat16_t> qG, gG, kcG, vcG, outG;
    AscendC::GlobalTensor<int32_t> btG, posG, seqG, sbG;
    qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_gm));
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    seqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_to_seq_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    if (is_sparse) {
        sbG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparse_blks_gm));
    }

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    int32_t bt_loaded_seq = -1;
    int32_t bt_loaded_pages = 0;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t q_off = static_cast<int64_t>(r) * Hq * Q4_QSA_D;
        AscendC::DataCopy(qBf16, qG[q_off], Hq * Q4_QSA_D);
        AscendC::DataCopyPad(i32Buf, posG[r], cp1i32, pad32);
        AscendC::DataCopyPad(i32Buf[8], seqG[r], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t pos = i32Buf.GetValue(0);
        int32_t seq_i = i32Buf.GetValue(8);
        int32_t vis_len = (pos >= 0) ? (pos + 1) : 0;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, Hq * Q4_QSA_D);
        AscendC::Duplicate(oFp32, 0.0f, Hq * Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qFp32, qFp32, sm_scale, Hq * Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();

        float m_acc[Q4_MAX_NQ];
        float l_acc[Q4_MAX_NQ];
        for (int32_t h = 0; h < Hq; ++h) {
            m_acc[h] = -1.0e30f;
            l_acc[h] = 0.0f;
        }

        if (vis_len > 0) {
            int64_t bt_row = static_cast<int64_t>(seq_i) * max_pages;
            int32_t n_pages = (vis_len + Q4_PAGE_TOK - 1) / Q4_PAGE_TOK;
            int32_t cap_pages = (max_pages < BT_CACHE_CAP) ? max_pages : BT_CACHE_CAP;
            int32_t need_cache = (n_pages < cap_pages) ? n_pages : cap_pages;
            if (seq_i != bt_loaded_seq || need_cache > bt_loaded_pages) {
                AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(need_cache * 4), 0, 0, 0};
                AscendC::DataCopyPad(btCache, btG[bt_row], cpBt, pad32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                bt_loaded_seq = seq_i;
                bt_loaded_pages = need_cache;
            }
            if (!is_sparse) {
                // Dense paged path: 16 tokens = 1 full KV page per contiguous DMA!
                for (int32_t p = 0; p < n_pages; ++p) {
                    int32_t n_tok = vis_len - p * Q4_PAGE_TOK;
                    if (n_tok > Q4_PAGE_TOK) n_tok = Q4_PAGE_TOK;
                    int32_t phys = 0;
                    if (p < bt_loaded_pages) {
                        phys = btCache.GetValue(p);
                    } else {
                        AscendC::DataCopyPad(i32Buf, btG[bt_row + p], cp1i32, pad32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                        phys = i32Buf.GetValue(0);
                    }
                    int64_t p_off = static_cast<int64_t>(phys) * Q4_PAGE_TOK * Q4_QSA_D;
                    AscendC::DataCopy(kBf16, kcG[p_off], n_tok * Q4_QSA_D);
                    AscendC::DataCopy(vBf16, vcG[p_off], n_tok * Q4_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    ProcessQsaKvTile(
                        n_tok, Hq, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                        prodFp32, partFp32, scoresFp32, probsFp32, m_acc, l_acc);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                }
            } else {
                // Sparse Block-4 path: process 4 selected blocks (16 tokens) per tile
                int32_t full_blks = vis_len >> 2;
                int64_t sb_row = static_cast<int64_t>(r) * max_sparse_blks;
                for (int32_t bi = 0; bi < max_sparse_blks; bi += 4) {
                    int32_t rem_b = max_sparse_blks - bi;
                    if (rem_b > 4) rem_b = 4;
                    AscendC::DataCopyExtParams cpB{1, static_cast<uint32_t>(rem_b * 4), 0, 0, 0};
                    AscendC::DataCopyPad(blkBuf, sbG[sb_row + bi], cpB, pad32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    int32_t n_tok = 0;
                    for (int32_t j = 0; j < rem_b; ++j) {
                        int32_t blk = blkBuf.GetValue(j);
                        if (blk < 0 || blk >= full_blks) continue;
                        int32_t pg = blk >> 2;
                        int32_t sub = (blk & 3) * 4;
                        int32_t phys = 0;
                        if (pg < bt_loaded_pages) {
                            phys = btCache.GetValue(pg);
                        } else {
                            AscendC::DataCopyPad(i32Buf, btG[bt_row + pg], cp1i32, pad32);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                            phys = i32Buf.GetValue(0);
                        }
                        int64_t s_off = (static_cast<int64_t>(phys) * Q4_PAGE_TOK + sub) * Q4_QSA_D;
                        AscendC::DataCopy(kBf16[n_tok * Q4_QSA_D], kcG[s_off], 4 * Q4_QSA_D);
                        AscendC::DataCopy(vBf16[n_tok * Q4_QSA_D], vcG[s_off], 4 * Q4_QSA_D);
                        n_tok += 4;
                    }
                    if (n_tok > 0) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        ProcessQsaKvTile(
                            n_tok, Hq, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                            prodFp32, partFp32, scoresFp32, probsFp32, m_acc, l_acc);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    }
                }
                // Always include trailing open-group tokens [(vis_len//4)*4, vis_len)!
                int32_t tail_cnt = vis_len & 3;
                if (tail_cnt > 0) {
                    int32_t tail_start = full_blks * 4;
                    int32_t pg = tail_start >> 4;
                    int32_t sub = tail_start & 15;
                    int32_t phys = 0;
                    if (pg < bt_loaded_pages) {
                        phys = btCache.GetValue(pg);
                    } else {
                        AscendC::DataCopyPad(i32Buf, btG[bt_row + pg], cp1i32, pad32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                        phys = i32Buf.GetValue(0);
                    }
                    int64_t s_off = (static_cast<int64_t>(phys) * Q4_PAGE_TOK + sub) * Q4_QSA_D;
                    AscendC::DataCopy(kBf16, kcG[s_off], tail_cnt * Q4_QSA_D);
                    AscendC::DataCopy(vBf16, vcG[s_off], tail_cnt * Q4_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    ProcessQsaKvTile(
                        tail_cnt, Hq, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                        prodFp32, partFp32, scoresFp32, probsFp32, m_acc, l_acc);
                }
            }
        }

        // Normalize o / l, round to BF16, multiply by sigmoid(gate)!
        AscendC::DataCopy(gBf16, gG[q_off], Hq * Q4_QSA_D);
        for (int32_t h = 0; h < Hq; ++h) {
            float inv_l = (l_acc[h] > 0.0f) ? (1.0f / l_acc[h]) : 0.0f;
            AscendC::Muls(oFp32[h * Q4_QSA_D], oFp32[h * Q4_QSA_D], inv_l, Q4_QSA_D);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, oFp32, AscendC::RoundMode::CAST_RINT, Hq * Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(oFp32, outBf16, AscendC::RoundMode::CAST_NONE, Hq * Q4_QSA_D);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Cast(qFp32, gBf16, AscendC::RoundMode::CAST_NONE, Hq * Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        VecSigmoid(qFp32, qFp32, kFp32, Hq * Q4_QSA_D);
        AscendC::Mul(oFp32, oFp32, qFp32, Hq * Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, oFp32, AscendC::RoundMode::CAST_RINT, Hq * Q4_QSA_D);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[q_off], outBf16, Hq * Q4_QSA_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 15b. QSA Paged GQA Split-K Stage 1 (saturates 40 AIV cores for low-batch decode/verify!)
//      Launched with block_dim = num_rows * num_splits (<= 40).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_paged_gqa_splitk(
    GM_ADDR q_gm,
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    GM_ADDR block_table_gm,
    GM_ADDR positions_gm,
    GM_ADDR tok_to_seq_gm,
    GM_ADDR sparse_blks_gm,
    GM_ADDR part_o_gm,
    GM_ADDR part_m_gm,
    GM_ADDR part_l_gm,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_pages,
    int32_t max_sparse_blks,
    int32_t num_splits,
    float sm_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t r = bid / num_splits;
    int32_t sp = bid % num_splits;
    if (r >= num_rows) return;
    const bool is_sparse = (sparse_blks_gm != nullptr && max_sparse_blks > 0);

    constexpr int32_t BT_CACHE_CAP = 2048;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 148 * 1024);
    uint32_t off = 0;
    auto qBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto qFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto oFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_QSA_D, off);
    auto kBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto vBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto kBf16_1 = Q4UbAlloc<bfloat16_t>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto vBf16_1 = Q4UbAlloc<bfloat16_t>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto kFp32 = Q4UbAlloc<float>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto vFp32 = Q4UbAlloc<float>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto prodFp32 = Q4UbAlloc<float>(ub, Q4_PAGE_TOK * Q4_QSA_D, off);
    auto partFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_REDUCE_STRIDE, off);
    auto scoresFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_SCORE_STRIDE, off);
    auto probsFp32 = Q4UbAlloc<float>(ub, Q4_MAX_NQ * Q4_SCORE_STRIDE, off);
    auto mlOut = Q4UbAlloc<float>(ub, 16, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto blkBuf = Q4UbAlloc<int32_t>(ub, 16, off);
    auto btCache = Q4UbAlloc<int32_t>(ub, BT_CACHE_CAP, off);

    AscendC::GlobalTensor<bfloat16_t> qG, kcG, vcG;
    AscendC::GlobalTensor<int32_t> btG, posG, seqG, sbG;
    AscendC::GlobalTensor<float> poG, pmG, plG;
    qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    seqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_to_seq_gm));
    poG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_o_gm));
    pmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_m_gm));
    plG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_l_gm));
    if (is_sparse) {
        sbG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparse_blks_gm));
    }

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    AscendC::DataCopyPad(i32Buf, posG[r], cp1i32, pad32);
    AscendC::DataCopyPad(i32Buf[8], seqG[r], cp1i32, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    int32_t pos = i32Buf.GetValue(0);
    int32_t seq_i = i32Buf.GetValue(8);
    int32_t vis_len = (pos >= 0) ? (pos + 1) : 0;

    int32_t n_pages = (vis_len + Q4_PAGE_TOK - 1) / Q4_PAGE_TOK;
    int32_t per_dense = (n_pages + num_splits - 1) / num_splits;
    int32_t p_beg_dense = sp * per_dense;
    int32_t p_end_dense = p_beg_dense + per_dense;
    if (p_end_dense > n_pages) p_end_dense = n_pages;

    int64_t ml_base = (static_cast<int64_t>(r) * num_splits + sp) * Hq;
    AscendC::DataCopyExtParams cpHq{1, static_cast<uint32_t>(Hq * 4), 0, 0, 0};
    if (vis_len <= 0 || (!is_sparse && p_beg_dense >= p_end_dense)) {
        for (int32_t h = 0; h < Hq; ++h) mlOut.SetValue(h, -1.0e30f);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(pmG[ml_base], mlOut, cpHq);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        for (int32_t h = 0; h < Hq; ++h) mlOut.SetValue(h, 0.0f);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::DataCopyPad(plG[ml_base], mlOut, cpHq);
        return;
    }

    AscendC::DataCopy(qBf16, qG[static_cast<int64_t>(r) * Hq * Q4_QSA_D], Hq * Q4_QSA_D);
    int64_t bt_row = static_cast<int64_t>(seq_i) * max_pages;
    int32_t cap_pages = (max_pages < BT_CACHE_CAP) ? max_pages : BT_CACHE_CAP;
    int32_t bt_cached = (n_pages < cap_pages) ? n_pages : cap_pages;
    AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(bt_cached * 4), 0, 0, 0};
    AscendC::DataCopyPad(btCache, btG[bt_row], cpBt, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, Hq * Q4_QSA_D);
    AscendC::Duplicate(oFp32, 0.0f, Hq * Q4_QSA_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(qFp32, qFp32, sm_scale, Hq * Q4_QSA_D);
    AscendC::PipeBarrier<PIPE_V>();

    float m_acc[Q4_MAX_NQ];
    float l_acc[Q4_MAX_NQ];
    for (int32_t h = 0; h < Hq; ++h) {
        m_acc[h] = -1.0e30f;
        l_acc[h] = 0.0f;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

    if (!is_sparse) {
        // Double-buffered dense paged loop: overlaps page p+1 HBM load with ProcessQsaKvTile(p)
        int32_t n_iter = p_end_dense - p_beg_dense;
        int32_t p0 = p_beg_dense;
        int32_t cur_tok = vis_len - p0 * Q4_PAGE_TOK;
        if (cur_tok > Q4_PAGE_TOK) cur_tok = Q4_PAGE_TOK;
        int32_t phys0 = 0;
        if (p0 < bt_cached) {
            phys0 = btCache.GetValue(p0);
        } else {
            AscendC::DataCopyPad(i32Buf, btG[bt_row + p0], cp1i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            phys0 = i32Buf.GetValue(0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }
        int64_t p0_off = static_cast<int64_t>(phys0) * Q4_PAGE_TOK * Q4_QSA_D;
        AscendC::DataCopy(kBf16, kcG[p0_off], cur_tok * Q4_QSA_D);
        AscendC::DataCopy(vBf16, vcG[p0_off], cur_tok * Q4_QSA_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        int32_t next_tok = 0;
        for (int32_t idx_p = 0; idx_p < n_iter; ++idx_p) {
            int32_t slot = idx_p & 1;
            int32_t nxt_slot = slot ^ 1;
            if (idx_p + 1 < n_iter) {
                if (idx_p >= 1) {
                    if (nxt_slot == 0) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    }
                }
                int32_t pn = p_beg_dense + idx_p + 1;
                next_tok = vis_len - pn * Q4_PAGE_TOK;
                if (next_tok > Q4_PAGE_TOK) next_tok = Q4_PAGE_TOK;
                int32_t physn = 0;
                if (pn < bt_cached) {
                    physn = btCache.GetValue(pn);
                } else {
                    AscendC::DataCopyPad(i32Buf, btG[bt_row + pn], cp1i32, pad32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    physn = i32Buf.GetValue(0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                }
                int64_t pn_off = static_cast<int64_t>(physn) * Q4_PAGE_TOK * Q4_QSA_D;
                if (nxt_slot == 0) {
                    AscendC::DataCopy(kBf16, kcG[pn_off], next_tok * Q4_QSA_D);
                    AscendC::DataCopy(vBf16, vcG[pn_off], next_tok * Q4_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                } else {
                    AscendC::DataCopy(kBf16_1, kcG[pn_off], next_tok * Q4_QSA_D);
                    AscendC::DataCopy(vBf16_1, vcG[pn_off], next_tok * Q4_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                }
            }
            if (slot == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                ProcessQsaKvTile(
                    cur_tok, Hq, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                    prodFp32, partFp32, scoresFp32, probsFp32, m_acc, l_acc);
                if (idx_p + 2 < n_iter) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                }
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                ProcessQsaKvTile(
                    cur_tok, Hq, kBf16_1, vBf16_1, kFp32, vFp32, qFp32, oFp32,
                    prodFp32, partFp32, scoresFp32, probsFp32, m_acc, l_acc);
                if (idx_p + 2 < n_iter) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                }
            }
            cur_tok = next_tok;
        }
    } else {
        int32_t full_blks = vis_len >> 2;
        int32_t per = (max_sparse_blks + num_splits - 1) / num_splits;
        int32_t b_beg = sp * per;
        int32_t b_end = b_beg + per;
        if (b_end > max_sparse_blks) b_end = max_sparse_blks;
        int64_t sb_row = static_cast<int64_t>(r) * max_sparse_blks;
        for (int32_t bi = b_beg; bi < b_end; bi += 4) {
            int32_t rem_b = b_end - bi;
            if (rem_b > 4) rem_b = 4;
            AscendC::DataCopyExtParams cpB{1, static_cast<uint32_t>(rem_b * 4), 0, 0, 0};
            AscendC::DataCopyPad(blkBuf, sbG[sb_row + bi], cpB, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t n_tok = 0;
            for (int32_t j = 0; j < rem_b; ++j) {
                int32_t blk = blkBuf.GetValue(j);
                if (blk < 0 || blk >= full_blks) continue;
                int32_t pg = blk >> 2;
                int32_t sub = (blk & 3) * 4;
                int32_t phys = 0;
                if (pg < bt_cached) {
                    phys = btCache.GetValue(pg);
                } else {
                    AscendC::DataCopyPad(i32Buf, btG[bt_row + pg], cp1i32, pad32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    phys = i32Buf.GetValue(0);
                }
                int64_t s_off = (static_cast<int64_t>(phys) * Q4_PAGE_TOK + sub) * Q4_QSA_D;
                AscendC::DataCopy(kBf16[n_tok * Q4_QSA_D], kcG[s_off], 4 * Q4_QSA_D);
                AscendC::DataCopy(vBf16[n_tok * Q4_QSA_D], vcG[s_off], 4 * Q4_QSA_D);
                n_tok += 4;
            }
            if (n_tok > 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                ProcessQsaKvTile(
                    n_tok, Hq, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                    prodFp32, partFp32, scoresFp32, probsFp32, m_acc, l_acc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            }
        }
        // Split 0 handles trailing open-group tokens
        if (sp == 0) {
            int32_t tail_cnt = vis_len & 3;
            if (tail_cnt > 0) {
                int32_t tail_start = full_blks * 4;
                int32_t pg = tail_start >> 4;
                int32_t sub = tail_start & 15;
                int32_t phys = 0;
                if (pg < bt_cached) {
                    phys = btCache.GetValue(pg);
                } else {
                    AscendC::DataCopyPad(i32Buf, btG[bt_row + pg], cp1i32, pad32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    phys = i32Buf.GetValue(0);
                }
                int64_t s_off = (static_cast<int64_t>(phys) * Q4_PAGE_TOK + sub) * Q4_QSA_D;
                AscendC::DataCopy(kBf16, kcG[s_off], tail_cnt * Q4_QSA_D);
                AscendC::DataCopy(vBf16, vcG[s_off], tail_cnt * Q4_QSA_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                ProcessQsaKvTile(
                    tail_cnt, Hq, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                    prodFp32, partFp32, scoresFp32, probsFp32, m_acc, l_acc);
            }
        }
    }

    int64_t po_base = (static_cast<int64_t>(r) * num_splits + sp) * Hq * Q4_QSA_D;
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(poG[po_base], oFp32, Hq * Q4_QSA_D);

    for (int32_t h = 0; h < Hq; ++h) mlOut.SetValue(h, m_acc[h]);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopyPad(pmG[ml_base], mlOut, cpHq);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    for (int32_t h = 0; h < Hq; ++h) mlOut.SetValue(h, l_acc[h]);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::DataCopyPad(plG[ml_base], mlOut, cpHq);
}

// ============================================================================
// 15c. QSA Paged GQA Split-K Stage 2 Reduce + Fused Sigmoid Gate Epilogue
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_paged_gqa_splitk_reduce(
    GM_ADDR part_o_gm,
    GM_ADDR part_m_gm,
    GM_ADDR part_l_gm,
    GM_ADDR gate_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t Hq,
    int32_t num_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * Hq;
    if (bid >= total) return;

    constexpr int32_t ML_CAP = 64 * Q4_MAX_NQ;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto accFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto tmpFp32_0 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto tmpFp32_1 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto gFp32 = Q4UbAlloc<float>(ub, Q4_QSA_D, off);
    auto gBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_QSA_D, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, Q4_QSA_D, off);
    auto pmAll = Q4UbAlloc<float>(ub, ML_CAP, off);
    auto plAll = Q4UbAlloc<float>(ub, ML_CAP, off);
    auto mBuf = Q4UbAlloc<float>(ub, 64, off);
    auto lBuf = Q4UbAlloc<float>(ub, 64, off);
    auto wBuf = Q4UbAlloc<float>(ub, 64, off);
    auto scBuf = Q4UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<float> poG, pmG, plG;
    AscendC::GlobalTensor<bfloat16_t> gG, outG;
    poG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_o_gm));
    pmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_m_gm));
    plG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_l_gm));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::DataCopyExtParams cp1f{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF{false, 0, 0, 0};
    const int32_t ml_row_elems = num_splits * Hq;
    const bool batch_ml = (ml_row_elems <= ML_CAP);
    AscendC::DataCopyExtParams cpMlRow{1, static_cast<uint32_t>(ml_row_elems * 4), 0, 0, 0};
    int32_t act_sp[64];

    for (int32_t idx = bid; idx < total; idx += nblocks) {
        int32_t r = idx / Hq;
        int32_t h = idx % Hq;
        int64_t out_off = static_cast<int64_t>(idx) * Q4_QSA_D;

        // Overlap gate load and batched part_m/part_l row DMA (1 MTE2_S wait vs 2*num_splits).
        AscendC::DataCopy(gBf16, gG[out_off], Q4_QSA_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        float g_max = -1.0e30f;
        if (batch_ml) {
            int64_t ml_row_off = static_cast<int64_t>(r) * ml_row_elems;
            AscendC::DataCopyPad(pmAll, pmG[ml_row_off], cpMlRow, padF);
            AscendC::DataCopyPad(plAll, plG[ml_row_off], cpMlRow, padF);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (int32_t sp = 0; sp < num_splits; ++sp) {
                float mv = pmAll.GetValue(sp * Hq + h);
                float lv = plAll.GetValue(sp * Hq + h);
                mBuf.SetValue(sp, mv);
                lBuf.SetValue(sp, lv);
                if (lv > 0.0f && mv > g_max) g_max = mv;
            }
        } else {
            for (int32_t sp = 0; sp < num_splits; ++sp) {
                int64_t ml_off = (static_cast<int64_t>(r) * num_splits + sp) * Hq + h;
                AscendC::DataCopyPad(scBuf, pmG[ml_off], cp1f, padF);
                AscendC::DataCopyPad(scBuf[8], plG[ml_off], cp1f, padF);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                float mv = scBuf.GetValue(0);
                float lv = scBuf.GetValue(8);
                mBuf.SetValue(sp, mv);
                lBuf.SetValue(sp, lv);
                if (lv > 0.0f && mv > g_max) g_max = mv;
            }
        }

        int32_t n_act = 0;
        for (int32_t sp = 0; sp < num_splits; ++sp) {
            float lv = lBuf.GetValue(sp);
            if (lv > 0.0f) {
                wBuf.SetValue(sp, mBuf.GetValue(sp) - g_max);
                act_sp[n_act++] = sp;
            } else {
                wBuf.SetValue(sp, -80.0f);
            }
        }
        for (int32_t sp = num_splits; sp < 64; ++sp) wBuf.SetValue(sp, -80.0f);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(wBuf, wBuf, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        AscendC::Duplicate(accFp32, 0.0f, Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        float l_tot = 0.0f;
        if (n_act > 0) {
            int32_t sp0 = act_sp[0];
            int64_t po0 = ((static_cast<int64_t>(r) * num_splits + sp0) * Hq + h) * Q4_QSA_D;
            AscendC::DataCopy(tmpFp32_0, poG[po0], Q4_QSA_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            for (int32_t ai = 0; ai < n_act; ++ai) {
                int32_t sp = act_sp[ai];
                int32_t slot = ai & 1;
                int32_t nxt_slot = slot ^ 1;
                if (ai + 1 < n_act) {
                    if (ai >= 1) {
                        if (nxt_slot == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        } else {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        }
                    }
                    int32_t sp_n = act_sp[ai + 1];
                    int64_t po_n =
                        ((static_cast<int64_t>(r) * num_splits + sp_n) * Hq + h) * Q4_QSA_D;
                    if (nxt_slot == 0) {
                        AscendC::DataCopy(tmpFp32_0, poG[po_n], Q4_QSA_D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    } else {
                        AscendC::DataCopy(tmpFp32_1, poG[po_n], Q4_QSA_D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    }
                }
                float w = wBuf.GetValue(sp);
                l_tot += lBuf.GetValue(sp) * w;
                if (slot == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Axpy(accFp32, tmpFp32_0, w, Q4_QSA_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (ai + 2 < n_act) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    }
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Axpy(accFp32, tmpFp32_1, w, Q4_QSA_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (ai + 2 < n_act) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    }
                }
            }
        }

        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        AscendC::Muls(accFp32, accFp32, inv_l, Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(accFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Cast(gFp32, gBf16, AscendC::RoundMode::CAST_NONE, Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        VecSigmoid(gFp32, gFp32, tmpFp32_0, Q4_QSA_D);
        AscendC::Mul(accFp32, accFp32, gFp32, Q4_QSA_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, Q4_QSA_D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[out_off], outBf16, Q4_QSA_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 16. Standalone QSA Sigmoid Gate Mul (for FIA TND prefill epilogue):
//     out = bf16(attn_out * sigmoid(gate))
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_sigmoid_gate_mul(
    GM_ADDR attn_out_gm,
    GM_ADDR gate_gm,
    GM_ADDR out_gm,
    int32_t total_elems)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t TILE = 2048;
    int32_t n_tiles = (total_elems + TILE - 1) / TILE;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= n_tiles) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 40 * 1024);
    uint32_t off = 0;
    auto aBf16 = Q4UbAlloc<bfloat16_t>(ub, TILE, off);
    auto gBf16 = Q4UbAlloc<bfloat16_t>(ub, TILE, off);
    auto aFp32 = Q4UbAlloc<float>(ub, TILE, off);
    auto gFp32 = Q4UbAlloc<float>(ub, TILE, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, TILE, off);
    auto oBf16 = Q4UbAlloc<bfloat16_t>(ub, TILE, off);

    AscendC::GlobalTensor<bfloat16_t> aG, gG, oG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(attn_out_gm));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_gm));
    oG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    for (int32_t ti = bid; ti < n_tiles; ti += nblocks) {
        int64_t base = static_cast<int64_t>(ti) * TILE;
        int32_t cnt = total_elems - static_cast<int32_t>(base);
        if (cnt > TILE) cnt = TILE;
        AscendC::DataCopy(aBf16, aG[base], cnt);
        AscendC::DataCopy(gBf16, gG[base], cnt);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(aFp32, aBf16, AscendC::RoundMode::CAST_NONE, cnt);
        AscendC::Cast(gFp32, gBf16, AscendC::RoundMode::CAST_NONE, cnt);
        AscendC::PipeBarrier<PIPE_V>();
        VecSigmoid(gFp32, gFp32, tmpFp32, cnt);
        AscendC::Mul(aFp32, aFp32, gFp32, cnt);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(oBf16, aFp32, AscendC::RoundMode::CAST_RINT, cnt);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(oG[base], oBf16, cnt);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 17. Fused MoE Router (FP32 Softmax + Top-8 Renorm) + Shared Expert SwiGLU & Gate
//     router_shared [T, 257 + 2*sh_inter] BF16:
//       [0..255]: router logits -> topk_w [T, 8] FP32, topk_ids [T, 8] int32
//       [256]: shared_expert_gate logit -> shared_gate [T, 1] BF16 (sigmoid)
//       [257..257+sh_inter-1]: sh_g, [257+sh_inter..]: sh_u -> shared_act [T, sh_inter] BF16
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_router_softmax_topk8_shared(
    GM_ADDR router_shared_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR shared_act_gm,
    int32_t num_rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t sh_inter,
    int32_t row_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto inBf16 = Q4UbAlloc<bfloat16_t>(ub, 512 + 16, off);
    auto logFp32 = Q4UbAlloc<float>(ub, 512, off);
    auto probFp32 = Q4UbAlloc<float>(ub, 512, off);
    auto workBuf = Q4UbAlloc<float>(ub, 512, off);
    auto maxBuf = Q4UbAlloc<float>(ub, 16, off);
    auto redBuf = Q4UbAlloc<float>(ub, 16, off);
    auto outW = Q4UbAlloc<float>(ub, 16, off);
    auto outId = Q4UbAlloc<int32_t>(ub, 16, off);
    auto sgBf16 = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto sgFp32 = Q4UbAlloc<float>(ub, 16, off);
    auto sgTmp = Q4UbAlloc<float>(ub, 16, off);
    auto shGBf16 = Q4UbAlloc<bfloat16_t>(ub, 640, off);
    auto shUBf16 = Q4UbAlloc<bfloat16_t>(ub, 640, off);
    auto shGFp32 = Q4UbAlloc<float>(ub, 640, off);
    auto shUFp32 = Q4UbAlloc<float>(ub, 640, off);
    auto shTmp = Q4UbAlloc<float>(ub, 640, off);

    AscendC::GlobalTensor<bfloat16_t> inG, sgG, shActG;
    AscendC::GlobalTensor<float> twG;
    AscendC::GlobalTensor<int32_t> tidG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(router_shared_gm));
    twG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
    tidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
    sgG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_gm));
    shActG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_act_gm));

    AscendC::DataCopyExtParams cpLogits{1, static_cast<uint32_t>(num_experts * 2), 0, 0, 0};
    AscendC::DataCopyExtParams cp1bf16{1, 2u, 0, 0, 0};
    AscendC::DataCopyExtParams cpSh{1, static_cast<uint32_t>(sh_inter * 2), 0, 0, 0};
    AscendC::DataCopyExtParams cpTopk{1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * row_stride;
        AscendC::DataCopyPad(inBf16, inG[row_off], cpLogits, padBf16);
        AscendC::DataCopyPad(sgBf16, inG[row_off + num_experts], cp1bf16, padBf16);
        AscendC::DataCopyPad(shGBf16, inG[row_off + num_experts + 1], cpSh, padBf16);
        AscendC::DataCopyPad(shUBf16, inG[row_off + num_experts + 1 + sh_inter], cpSh, padBf16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        // 1. Router FP32 softmax
        AscendC::Cast(logFp32, inBf16, AscendC::RoundMode::CAST_NONE, num_experts);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxBuf, logFp32, workBuf, num_experts, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float max_l = maxBuf.GetValue(0);

        AscendC::Adds(probFp32, logFp32, -max_l, num_experts);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(probFp32, probFp32, num_experts);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, probFp32, 64, num_experts / 64, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float sum_e = 0.0f;
        for (int32_t i = 0; i < num_experts / 64; ++i) sum_e += redBuf.GetValue(i);
        AscendC::Muls(probFp32, probFp32, 1.0f / sum_e, num_experts);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. Deterministic Top-K (smallest index on tie) & renorm
        float w_arr[16];
        int32_t id_arr[16];
        float w_sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            AscendC::ReduceMax<float>(maxBuf, probFp32, workBuf, num_experts, true);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float val = maxBuf.GetValue(0);
            float idx_bits = maxBuf.GetValue(1);
            uint32_t raw_idx = *reinterpret_cast<uint32_t*>(&idx_bits);
            int32_t best_idx = static_cast<int32_t>(raw_idx);
            if (best_idx < 0 || best_idx >= num_experts) best_idx = 0;
            id_arr[k] = best_idx;
            w_arr[k] = val;
            w_sum += val;
            probFp32.SetValue(best_idx, -1.0f);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }
        float inv_w = (w_sum > 1.0e-20f) ? (1.0f / w_sum) : 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            outW.SetValue(k, w_arr[k] * inv_w);
            outId.SetValue(k, id_arr[k]);
        }

        // 3. Shared expert gate sigmoid & SwiGLU(sh_g) * sh_u
        AscendC::Cast(sgFp32, sgBf16, AscendC::RoundMode::CAST_NONE, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float sg0 = sgFp32.GetValue(0);
        AscendC::Duplicate(sgFp32, sg0, 8);
        AscendC::Cast(shGFp32, shGBf16, AscendC::RoundMode::CAST_NONE, sh_inter);
        AscendC::Cast(shUFp32, shUBf16, AscendC::RoundMode::CAST_NONE, sh_inter);
        AscendC::PipeBarrier<PIPE_V>();
        VecSigmoid(sgFp32, sgFp32, sgTmp, 8);
        AscendC::Cast(sgBf16, sgFp32, AscendC::RoundMode::CAST_RINT, 8);
        VecSilu(shGFp32, shGFp32, shTmp, sh_inter);
        AscendC::Mul(shGFp32, shGFp32, shUFp32, sh_inter);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(shGBf16, shGFp32, AscendC::RoundMode::CAST_RINT, sh_inter);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(twG[static_cast<int64_t>(r) * top_k], outW, cpTopk);
        AscendC::DataCopyPad(tidG[static_cast<int64_t>(r) * top_k], outId, cpTopk);
        AscendC::DataCopyPad(sgG[r], sgBf16, cp1bf16);
        AscendC::DataCopyPad(shActG[static_cast<int64_t>(r) * sh_inter], shGBf16, cpSh);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 17b. Prefill/Batched Fused MoE Router (Tie-Free 31-bit FP32 Key + Hardware
//      Sort32/MrgSort + Top-K-Only FP32 Softmax + Ping-Pong Shared SwiGLU)
//      Dispatched for E=256 (num_rows >= 768) and E=512 (num_rows > 512), top_k <= 16.
//      Tie-free key: positive normal FP32 bits 0x41000000 +/- (mag16 * 512) + (E - 1 - idx)
//      guarantee strict total order matching BF16 value + smallest-index tie-break with
//      ZERO ReduceMax fallback even under 100% BF16 ties.
// ============================================================================
template <int32_t E>
__aicore__ inline void Q4RouterPrefillIssueLoad(
    AscendC::LocalTensor<bfloat16_t>& dstLogits,
    AscendC::LocalTensor<bfloat16_t>& dstSg,
    AscendC::LocalTensor<bfloat16_t>& dstShG,
    AscendC::LocalTensor<bfloat16_t>& dstShU,
    const AscendC::GlobalTensor<bfloat16_t>& inG,
    int32_t r0,
    int32_t b_cnt,
    int32_t sh_inter,
    int32_t row_stride)
{
    const int64_t row_off = static_cast<int64_t>(r0) * row_stride;
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpLog2D{
        static_cast<uint16_t>(b_cnt),
        static_cast<uint32_t>(E * 2),
        static_cast<uint32_t>((row_stride - E) * 2),
        0u,
        0u};
    AscendC::DataCopyExtParams cpSg2D{
        static_cast<uint16_t>(b_cnt),
        2u,
        static_cast<uint32_t>((row_stride - 1) * 2),
        0u,
        0u};
    AscendC::DataCopyExtParams cpSh2D{
        static_cast<uint16_t>(b_cnt),
        static_cast<uint32_t>(sh_inter * 2),
        static_cast<uint32_t>((row_stride - sh_inter) * 2),
        0u,
        0u};
    AscendC::DataCopyPad(dstLogits, inG[row_off], cpLog2D, padBf16);
    AscendC::DataCopyPad(dstSg, inG[row_off + E], cpSg2D, padBf16);
    AscendC::DataCopyPad(dstShG, inG[row_off + E + 1], cpSh2D, padBf16);
    AscendC::DataCopyPad(dstShU, inG[row_off + E + 1 + sh_inter], cpSh2D, padBf16);
}

template <int32_t E, int32_t BATCH, bool FAST_CONTIG>
__aicore__ inline void Q4RouterPrefillRun(
    GM_ADDR router_shared_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR shared_act_gm,
    int32_t num_rows,
    int32_t top_k,
    int32_t sh_inter,
    int32_t row_stride)
{
    static_assert(E == 256 || E == 512, "Q4RouterPrefillRun supports E in {256, 512}");
    constexpr int32_t N_MRG_GROUPS = E / 128;  // 2 for E=256, 4 for E=512
    const int32_t bid = AscendC::GetBlockIdx();
    const int32_t nblocks = AscendC::GetBlockNum();
    const int32_t rows_per_core = (num_rows + nblocks - 1) / nblocks;
    const int32_t r_beg = bid * rows_per_core;
    if (r_beg >= num_rows) return;
    int32_t r_end = r_beg + rows_per_core;
    if (r_end > num_rows) r_end = num_rows;
    const int32_t my_rows = r_end - r_beg;
    const int32_t n_batches = (my_rows + BATCH - 1) / BATCH;
    const int32_t sh_stride = (sh_inter + 15) & ~15;
    const int32_t klen = (top_k <= 8) ? 8 : ((top_k <= 10) ? 10 : 16);
    const int32_t top_pad = (top_k <= 8) ? 8 : 16;
    const int32_t top_pad_blks = top_pad / 8;
    const int32_t b_grp_stride = (klen == 8) ? 64 : ((klen == 10) ? 80 : 128);
    const int32_t b_row_stride = N_MRG_GROUPS * b_grp_stride;
    const int32_t c_row_stride = b_grp_stride;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    constexpr uint32_t UB_BYTES = FAST_CONTIG ? (172u * 1024u) : (152u * 1024u);
    pipe.InitBuffer(ub, UB_BYTES);
    uint32_t off = 0;

    // 2-slot ping-pong input buffers
    AscendC::LocalTensor<bfloat16_t> inRaw[2];
    AscendC::LocalTensor<bfloat16_t> inLogits[2];
    AscendC::LocalTensor<bfloat16_t> inSg[2];
    AscendC::LocalTensor<bfloat16_t> inShG[2];
    AscendC::LocalTensor<bfloat16_t> inShU[2];
    AscendC::LocalTensor<bfloat16_t> sgPackIn;
    AscendC::LocalTensor<bfloat16_t> shGPackIn;
    AscendC::LocalTensor<bfloat16_t> shUPackIn;
    if constexpr (FAST_CONTIG) {
        for (int32_t s = 0; s < 2; ++s) {
            inRaw[s] = Q4UbAlloc<bfloat16_t>(ub, BATCH * row_stride, off);
        }
        sgPackIn = Q4UbAlloc<bfloat16_t>(ub, 16, off);
        shGPackIn = Q4UbAlloc<bfloat16_t>(ub, BATCH * sh_stride, off);
        shUPackIn = Q4UbAlloc<bfloat16_t>(ub, BATCH * sh_stride, off);
    } else {
        for (int32_t s = 0; s < 2; ++s) {
            inLogits[s] = Q4UbAlloc<bfloat16_t>(ub, BATCH * E, off);
            inSg[s] = Q4UbAlloc<bfloat16_t>(ub, BATCH * 16, off);
            inShG[s] = Q4UbAlloc<bfloat16_t>(ub, BATCH * sh_stride, off);
            inShU[s] = Q4UbAlloc<bfloat16_t>(ub, BATCH * sh_stride, off);
        }
        sgPackIn = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    }

    // 2-slot ping-pong output buffers
    AscendC::LocalTensor<float> outW[2];
    AscendC::LocalTensor<int32_t> outId[2];
    AscendC::LocalTensor<bfloat16_t> outSgPack[2];
    AscendC::LocalTensor<bfloat16_t> outShAct[2];
    for (int32_t s = 0; s < 2; ++s) {
        outW[s] = Q4UbAlloc<float>(ub, BATCH * 16, off);
        outId[s] = Q4UbAlloc<int32_t>(ub, BATCH * 16, off);
        outSgPack[s] = Q4UbAlloc<bfloat16_t>(ub, 16, off);
        outShAct[s] = Q4UbAlloc<bfloat16_t>(ub, BATCH * sh_stride, off);
    }

    // Shared V-pipe scratch buffers.
    // sortA (BATCH*E*2 floats) aliases Step-1 posKeyI32/negKeyI32;
    // sortB (BATCH*E floats) aliases Step-1 absI32; keyFp32 aliases magI32.
    auto logFp32 = Q4UbAlloc<float>(ub, BATCH * E, off);
    auto magI32 = Q4UbAlloc<int32_t>(ub, BATCH * E, off);
    auto keyFp32 = magI32.ReinterpretCast<float>();
    auto negMask = Q4UbAlloc<uint8_t>(ub, (BATCH * E) / 8, off);
    auto idxI32 = Q4UbAlloc<int32_t>(ub, BATCH * E, off);
    auto baseWithIdx = Q4UbAlloc<int32_t>(ub, E, off);
    auto maskHi7FFF = Q4UbAlloc<uint16_t>(ub, 128, off);
    auto sortA = Q4UbAlloc<float>(ub, BATCH * E * 2, off);
    auto posKeyI32 = sortA[0].ReinterpretCast<int32_t>();
    auto negKeyI32 = sortA[BATCH * E].ReinterpretCast<int32_t>();
    auto sortB = Q4UbAlloc<float>(ub, BATCH * E, off);
    auto absI32 = sortB[0].ReinterpretCast<int32_t>();
    auto sortC = Q4UbAlloc<float>(ub, BATCH * 128, off);
    auto extVal = Q4UbAlloc<float>(ub, BATCH * 32, off);
    auto extIdx = Q4UbAlloc<uint32_t>(ub, BATCH * 32, off);

    auto sgFp32 = Q4UbAlloc<float>(ub, 16, off);
    auto sgTmp = Q4UbAlloc<float>(ub, 16, off);
    auto shGFp32 = Q4UbAlloc<float>(ub, BATCH * sh_stride, off);
    auto shUFp32 = Q4UbAlloc<float>(ub, BATCH * sh_stride, off);
    auto shTmp = Q4UbAlloc<float>(ub, BATCH * sh_stride, off);

    // Pure V-pipe Stage-4 Top-K softmax scratch (zero V_S / S_V / S_MTE3 stalls in main loop)
    auto topIdPad = Q4UbAlloc<int32_t>(ub, BATCH * 16, off);
    auto topOffI32 = Q4UbAlloc<int32_t>(ub, BATCH * 16, off);
    auto topLogit = Q4UbAlloc<float>(ub, BATCH * 16, off);
    auto topMaxBcast = Q4UbAlloc<float>(ub, BATCH * 16, off);
    auto topDiff = Q4UbAlloc<float>(ub, BATCH * 16, off);
    auto topExp = Q4UbAlloc<float>(ub, BATCH * 16, off);
    auto wSum = Q4UbAlloc<float>(ub, 16, off);
    auto invW = Q4UbAlloc<float>(ub, 16, off);
    auto invWBcast = Q4UbAlloc<float>(ub, BATCH * 16, off);
    auto wTmp = Q4UbAlloc<float>(ub, 16, off);

    // Precomputed Gather byte-offset tables
    auto sgOff = Q4UbAlloc<uint32_t>(ub, 16, off);
    auto idPadOff = Q4UbAlloc<uint32_t>(ub, BATCH * 16, off);
    auto topRowByteOff = Q4UbAlloc<int32_t>(ub, BATCH * 16, off);
    auto maxBcastOff = Q4UbAlloc<uint32_t>(ub, BATCH * 16, off);
    auto invWBcastOff = Q4UbAlloc<uint32_t>(ub, BATCH * 16, off);
    auto idPackOff = Q4UbAlloc<uint32_t>(ub, BATCH * 16, off);
    auto wPackOff = Q4UbAlloc<uint32_t>(ub, BATCH * 16, off);
    AscendC::LocalTensor<uint32_t> shGOff;
    if constexpr (FAST_CONTIG) {
        shGOff = Q4UbAlloc<uint32_t>(ub, BATCH * sh_stride, off);
    }

    // One-time constant & offset table initialization before batch loop
    for (int32_t i = 0; i < 64; ++i) {
        maskHi7FFF.SetValue(2 * i, static_cast<uint16_t>(0x0000u));
        maskHi7FFF.SetValue(2 * i + 1, static_cast<uint16_t>(0x7FFFu));
    }
    for (int32_t i = 0; i < 16; ++i) {
        idxI32.SetValue(i, i);
        sgOff.SetValue(
            i,
            (i < BATCH)
                ? static_cast<uint32_t>(FAST_CONTIG ? ((i * row_stride + E) * 2) : ((i * 16) * 2))
                : 0u);
    }
    for (int32_t b = 0; b < BATCH; ++b) {
        for (int32_t k = 0; k < top_pad; ++k) {
            int32_t kk = (k < top_k) ? k : 0;
            idPadOff.SetValue(b * top_pad + k, static_cast<uint32_t>((b * 32 + kk) * 4));
            topRowByteOff.SetValue(b * top_pad + k, b * E * 4);
            maxBcastOff.SetValue(b * top_pad + k, static_cast<uint32_t>((b * top_pad) * 4));
            invWBcastOff.SetValue(b * top_pad + k, static_cast<uint32_t>(b * 4));
        }
    }
    if (top_k != top_pad) {
        const int32_t total_tk = BATCH * top_k;
        const int32_t total_tk_al = (total_tk + 7) & ~7;
        for (int32_t i = 0; i < total_tk_al; ++i) {
            if (i < total_tk) {
                int32_t b = i / top_k;
                int32_t k = i - b * top_k;
                idPackOff.SetValue(i, static_cast<uint32_t>((b * 32 + k) * 4));
                wPackOff.SetValue(i, static_cast<uint32_t>((b * top_pad + k) * 4));
            } else {
                idPackOff.SetValue(i, 0u);
                wPackOff.SetValue(i, 0u);
            }
        }
    }
    if constexpr (FAST_CONTIG) {
        auto shGOffI32 = shGOff.ReinterpretCast<int32_t>();
        for (int32_t j = 0; j < sh_stride; ++j) {
            int32_t jj = (j < sh_inter) ? j : 0;
            shGOffI32.SetValue(j, (E + 1 + jj) * 2);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    if constexpr (FAST_CONTIG) {
        auto shGOffI32 = shGOff.ReinterpretCast<int32_t>();
        for (int32_t b = 1; b < BATCH; ++b) {
            AscendC::Adds(shGOffI32[b * sh_stride], shGOffI32, b * row_stride * 2, sh_stride);
        }
    }
    AscendC::Duplicate(wSum, 1.0f, 16);
    AscendC::Duplicate(extIdx, static_cast<uint32_t>(0u), BATCH * 32);
    for (int32_t step = 16; step < E; step <<= 1) {
        AscendC::Adds(idxI32[step], idxI32, step, step);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Duplicate(posKeyI32, static_cast<int32_t>(0x41000000 + E - 1), E);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(baseWithIdx, posKeyI32, idxI32, E);
    AscendC::PipeBarrier<PIPE_V>();
    for (int32_t rep = 1; rep < BATCH; rep <<= 1) {
        AscendC::Adds(idxI32[rep * E], idxI32, 0, rep * E);
        AscendC::PipeBarrier<PIPE_V>();
    }
    auto idxU32 = idxI32.ReinterpretCast<uint32_t>();

    AscendC::GlobalTensor<bfloat16_t> inG, sgG, shActG;
    AscendC::GlobalTensor<float> twG;
    AscendC::GlobalTensor<int32_t> tidG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(router_shared_gm));
    twG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
    tidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
    sgG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_gm));
    shActG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_act_gm));

    const uint16_t lenK[4] = {
        static_cast<uint16_t>(klen),
        static_cast<uint16_t>(klen),
        static_cast<uint16_t>(klen),
        static_cast<uint16_t>(klen)};
    const AscendC::MrgSort4Info mrgInfo(lenK, true, 0xF, 1);
    const uint16_t lenK2[4] = {
        static_cast<uint16_t>(klen), static_cast<uint16_t>(klen), 0u, 0u};
    const AscendC::MrgSort4Info mrgInfo2(lenK2, true, 0x3, 1);
    const AscendC::BinaryRepeatParams andMaskParams{1, 1, 1, 8, 8, 0};

    // Prefetch batch 0 into slot 0
    {
        int32_t b0 = (my_rows < BATCH) ? my_rows : BATCH;
        if constexpr (FAST_CONTIG) {
            AscendC::DataCopy(
                inRaw[0], inG[static_cast<int64_t>(r_beg) * row_stride], b0 * row_stride);
        } else {
            Q4RouterPrefillIssueLoad<E>(
                inLogits[0], inSg[0], inShG[0], inShU[0], inG, r_beg, b0, sh_inter, row_stride);
        }
        Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(0);
    }

    bool mte3_inflight[2] = {false, false};
    for (int32_t bi = 0; bi < n_batches; ++bi) {
        const int32_t cur = bi & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t r0 = r_beg + bi * BATCH;
        int32_t b_cnt = r_end - r0;
        if (b_cnt > BATCH) b_cnt = BATCH;

        if (bi + 1 < n_batches) {
            if (bi >= 1) {
                Q4WaitFlagSlot<AscendC::HardEvent::V_MTE2>(nxt);
            }
            const int32_t rn = r_beg + (bi + 1) * BATCH;
            int32_t bn = r_end - rn;
            if (bn > BATCH) bn = BATCH;
            if constexpr (FAST_CONTIG) {
                AscendC::DataCopy(
                    inRaw[nxt], inG[static_cast<int64_t>(rn) * row_stride], bn * row_stride);
            } else {
                Q4RouterPrefillIssueLoad<E>(
                    inLogits[nxt], inSg[nxt], inShG[nxt], inShU[nxt], inG, rn, bn, sh_inter,
                    row_stride);
            }
            Q4SetFlagSlot<AscendC::HardEvent::MTE2_V>(nxt);
        }

        Q4WaitFlagSlot<AscendC::HardEvent::MTE2_V>(cur);

        // 1. Unpack & cast inputs + streamlined tie-free 31-bit FP32 key construction
        const int32_t n_log = b_cnt * E;
        const int32_t n_sh = b_cnt * sh_stride;
        if constexpr (FAST_CONTIG) {
            for (int32_t b = 0; b < b_cnt; ++b) {
                AscendC::Cast(
                    logFp32[b * E], inRaw[cur][b * row_stride], AscendC::RoundMode::CAST_NONE, E);
            }
            auto rawU16 = inRaw[cur].ReinterpretCast<uint16_t>();
            AscendC::Gather(sgPackIn.ReinterpretCast<uint16_t>(), rawU16, sgOff, 0u, 16);
            AscendC::Gather(shGPackIn.ReinterpretCast<uint16_t>(), rawU16, shGOff, 0u, n_sh);
            AscendC::Gather(
                shUPackIn.ReinterpretCast<uint16_t>(),
                rawU16,
                shGOff,
                static_cast<uint32_t>(sh_inter * 2),
                n_sh);
            if (bi + 2 < n_batches) {
                Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(sgFp32, sgPackIn, AscendC::RoundMode::CAST_NONE, 16);
            AscendC::Cast(shGFp32, shGPackIn, AscendC::RoundMode::CAST_NONE, n_sh);
            AscendC::Cast(shUFp32, shUPackIn, AscendC::RoundMode::CAST_NONE, n_sh);
        } else {
            AscendC::Cast(logFp32, inLogits[cur], AscendC::RoundMode::CAST_NONE, n_log);
            AscendC::Gather(
                sgPackIn.ReinterpretCast<uint16_t>(),
                inSg[cur].ReinterpretCast<uint16_t>(),
                sgOff,
                0u,
                16);
            AscendC::Cast(shGFp32, inShG[cur], AscendC::RoundMode::CAST_NONE, n_sh);
            AscendC::Cast(shUFp32, inShU[cur], AscendC::RoundMode::CAST_NONE, n_sh);
            if (bi + 2 < n_batches) {
                Q4SetFlagSlot<AscendC::HardEvent::V_MTE2>(cur);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(sgFp32, sgPackIn, AscendC::RoundMode::CAST_NONE, 16);
        }

        // Exact BF16->FP32 bit layout has [sign:1 | exp:8 | mant:7] in bits [31:16], [15:0]=0.
        // Masking with 0x7FFF0000 and shifting right by 7 yields mag15 * 512 in 2 V-pipe ops.
        AscendC::And(
            absI32.ReinterpretCast<uint16_t>(),
            logFp32.ReinterpretCast<uint16_t>(),
            maskHi7FFF,
            static_cast<uint64_t>(128),
            static_cast<uint8_t>((2 * n_log) / 128),
            andMaskParams);
        AscendC::CompareScalar(negMask, logFp32, 0.0f, AscendC::CMPMODE::LT, n_log);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(magI32, absI32, static_cast<int32_t>(7), n_log);
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 0; b < b_cnt; ++b) {
            AscendC::Add(posKeyI32[b * E], baseWithIdx, magI32[b * E], E);
            AscendC::Sub(negKeyI32[b * E], baseWithIdx, magI32[b * E], E);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(
            keyFp32,
            negMask,
            negKeyI32.ReinterpretCast<float>(),
            posKeyI32.ReinterpretCast<float>(),
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            n_log);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. Batched Sort32 + tightened 2-level exhausted-suspension MrgSort (klen = 8 or 16) + Extract
        AscendC::Sort32(sortA, keyFp32, idxU32, b_cnt * (E / 32));
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 0; b < b_cnt; ++b) {
            const int32_t rbase_a = b * (E * 2);
            const int32_t rbase_b = b * b_row_stride;
            for (int32_t g = 0; g < N_MRG_GROUPS; ++g) {
                int32_t abase = rbase_a + g * 256;
                AscendC::MrgSortSrcList<float> s1(
                    sortA[abase], sortA[abase + 64], sortA[abase + 128], sortA[abase + 192]);
                AscendC::MrgSort<float>(sortB[rbase_b + g * b_grp_stride], s1, mrgInfo);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 0; b < b_cnt; ++b) {
            const int32_t rbase_b = b * b_row_stride;
            if constexpr (N_MRG_GROUPS == 2) {
                AscendC::MrgSortSrcList<float> s2(
                    sortB[rbase_b],
                    sortB[rbase_b + b_grp_stride],
                    sortB[rbase_b],
                    sortB[rbase_b]);
                AscendC::MrgSort<float>(sortC[b * c_row_stride], s2, mrgInfo2);
            } else {
                AscendC::MrgSortSrcList<float> s2(
                    sortB[rbase_b],
                    sortB[rbase_b + b_grp_stride],
                    sortB[rbase_b + 2 * b_grp_stride],
                    sortB[rbase_b + 3 * b_grp_stride]);
                AscendC::MrgSort<float>(sortC[b * c_row_stride], s2, mrgInfo);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (klen == 8) {
            AscendC::Extract(extVal, extIdx, sortC, static_cast<uint8_t>(b_cnt));
        } else {
            for (int32_t b = 0; b < b_cnt; ++b) {
                AscendC::Extract(extVal[b * 32], extIdx[b * 32], sortC[b * c_row_stride], 1);
            }
        }

        // Wait for previous MTE3 on this output slot before writing outputs
        if (mte3_inflight[cur]) {
            Q4WaitFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
            mte3_inflight[cur] = false;
        }

        // 3. Shared expert gate sigmoid & SwiGLU(sh_g) * sh_u across all b_cnt rows
        VecSigmoid(sgFp32, sgFp32, sgTmp, 16);
        AscendC::Cast(outSgPack[cur], sgFp32, AscendC::RoundMode::CAST_RINT, 16);
        VecSilu(shGFp32, shGFp32, shTmp, n_sh);
        AscendC::Mul(shGFp32, shGFp32, shUFp32, n_sh);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outShAct[cur], shGFp32, AscendC::RoundMode::CAST_RINT, n_sh);

        // 4. 100% V-pipe Top-K-only FP32 softmax (zero V_S / S_V / S_MTE3 stalls)
        const int32_t n_top = b_cnt * top_pad;
        if (top_k == top_pad) {
            AscendC::Gather(
                outId[cur].ReinterpretCast<uint32_t>(),
                extIdx,
                idPadOff,
                0u,
                static_cast<uint32_t>(n_top));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftLeft(topOffI32, outId[cur], static_cast<int32_t>(2), n_top);
        } else {
            AscendC::Gather(
                topIdPad.ReinterpretCast<uint32_t>(),
                extIdx,
                idPadOff,
                0u,
                static_cast<uint32_t>(n_top));
            AscendC::Gather(
                outId[cur].ReinterpretCast<uint32_t>(),
                extIdx,
                idPackOff,
                0u,
                static_cast<uint32_t>((b_cnt * top_k + 7) & ~7));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftLeft(topOffI32, topIdPad, static_cast<int32_t>(2), n_top);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(topOffI32, topOffI32, topRowByteOff, n_top);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(topLogit, logFp32, topOffI32.ReinterpretCast<uint32_t>(), 0u, n_top);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(topMaxBcast, topLogit, maxBcastOff, 0u, n_top);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(topDiff, topLogit, topMaxBcast, n_top);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(topExp, topDiff, n_top);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(
            wSum,
            topExp,
            static_cast<uint64_t>(top_k),
            b_cnt,
            1,
            1,
            static_cast<uint16_t>(top_pad_blks));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(wSum, wSum, 1.0e-20f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(invW, wSum, 8);
        AscendC::PipeBarrier<PIPE_V>();
        // 2 Newton-Raphson steps refine hardware Reciprocal to full 24-bit FP32 precision
        for (int32_t nr = 0; nr < 2; ++nr) {
            AscendC::Mul(wTmp, wSum, invW, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(wTmp, wTmp, -1.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(wTmp, wTmp, 2.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(invW, invW, wTmp, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Gather(invWBcast, invW, invWBcastOff, 0u, n_top);
        AscendC::PipeBarrier<PIPE_V>();
        if (top_k == top_pad) {
            AscendC::Mul(outW[cur], topExp, invWBcast, n_top);
        } else {
            AscendC::Mul(topExp, topExp, invWBcast, n_top);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(
                outW[cur],
                topExp,
                wPackOff,
                0u,
                static_cast<uint32_t>((b_cnt * top_k + 7) & ~7));
        }

        // 5. Batched MTE3 stores for all b_cnt rows
        Q4SetFlagSlot<AscendC::HardEvent::V_MTE3>(cur);
        Q4WaitFlagSlot<AscendC::HardEvent::V_MTE3>(cur);

        if (top_k == 8 || top_k == 16) {
            AscendC::DataCopy(
                twG[static_cast<int64_t>(r0) * top_k], outW[cur], b_cnt * top_k);
            AscendC::DataCopy(
                tidG[static_cast<int64_t>(r0) * top_k], outId[cur], b_cnt * top_k);
        } else {
            AscendC::DataCopyExtParams cpTopkB{1, static_cast<uint32_t>(b_cnt * top_k * 4), 0, 0, 0};
            AscendC::DataCopyPad(twG[static_cast<int64_t>(r0) * top_k], outW[cur], cpTopkB);
            AscendC::DataCopyPad(tidG[static_cast<int64_t>(r0) * top_k], outId[cur], cpTopkB);
        }
        AscendC::DataCopyExtParams cpSgB{1, static_cast<uint32_t>(b_cnt * 2), 0, 0, 0};
        AscendC::DataCopyPad(sgG[r0], outSgPack[cur], cpSgB);
        if (sh_stride == sh_inter) {
            AscendC::DataCopy(
                shActG[static_cast<int64_t>(r0) * sh_inter], outShAct[cur], b_cnt * sh_inter);
        } else {
            AscendC::DataCopyExtParams cpShOut{
                static_cast<uint16_t>(b_cnt), static_cast<uint32_t>(sh_inter * 2), 0u, 0u, 0u};
            AscendC::DataCopyPad(
                shActG[static_cast<int64_t>(r0) * sh_inter], outShAct[cur], cpShOut);
        }

        if (bi + 2 < n_batches) {
            Q4SetFlagSlot<AscendC::HardEvent::MTE3_V>(cur);
            mte3_inflight[cur] = true;
        }
    }
}

extern "C" __global__ __aicore__ void qwen4_router_softmax_topk8_shared_prefill(
    GM_ADDR router_shared_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR shared_act_gm,
    int32_t num_rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t sh_inter,
    int32_t row_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t sh_stride = (sh_inter + 15) & ~15;
    if (num_experts == 256) {
        if ((row_stride & 15) == 0 && sh_stride <= 128) {
            Q4RouterPrefillRun<256, 8, true>(
                router_shared_gm,
                topk_w_gm,
                topk_ids_gm,
                shared_gate_gm,
                shared_act_gm,
                num_rows,
                top_k,
                sh_inter,
                row_stride);
        } else {
            Q4RouterPrefillRun<256, 4, false>(
                router_shared_gm,
                topk_w_gm,
                topk_ids_gm,
                shared_gate_gm,
                shared_act_gm,
                num_rows,
                top_k,
                sh_inter,
                row_stride);
        }
        return;
    }
    if ((row_stride & 15) == 0 && sh_stride <= 128) {
        Q4RouterPrefillRun<512, 8, true>(
            router_shared_gm,
            topk_w_gm,
            topk_ids_gm,
            shared_gate_gm,
            shared_act_gm,
            num_rows,
            top_k,
            sh_inter,
            row_stride);
    } else {
        Q4RouterPrefillRun<512, 4, false>(
            router_shared_gm,
            topk_w_gm,
            topk_ids_gm,
            shared_gate_gm,
            shared_act_gm,
            num_rows,
            top_k,
            sh_inter,
            row_stride);
    }
}

// ============================================================================
// 18. Fused Batch State Rollback (1 launch restores all 30 GDN + 10 QSA + PLE!)
//     Copies src_slots[k] -> dst_slots[k] for k in 0..num_rb-1 across all buffers.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_batch_rollback_states(
    GM_ADDR ssm_states_gm,
    GM_ADDR save_ssm_gm,
    GM_ADDR save_ssm_deltas_gm,
    GM_ADDR conv_states_gm,
    GM_ADDR save_conv_gm,
    GM_ADDR idx_k_tails_gm,
    GM_ADDR save_idx_k_gm,
    GM_ADDR ple_conv_gm,
    GM_ADDR save_ple_conv_gm,
    GM_ADDR ple_hist_gm,
    GM_ADDR save_ple_hist_gm,
    GM_ADDR dst_slots_gm,
    GM_ADDR src_slots_gm,
    int32_t num_rb,
    int32_t n_gdn_layers,
    int32_t n_qsa_layers,
    int32_t max_slots_state,
    int32_t max_slots_save,
    int32_t max_slots_save_ssm,
    int32_t n_v,
    int32_t conv_dim,
    int32_t hc_hidden)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const bool use_deltas = (save_ssm_deltas_gm != nullptr);
    const int32_t gdn_ssm_tasks = use_deltas ? (num_rb * n_gdn_layers * n_v) : 0;
    const int32_t gdn_conv_tasks = num_rb * n_gdn_layers;
    const int32_t total = gdn_ssm_tasks + gdn_conv_tasks + num_rb;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 84 * 1024);
    uint32_t off = 0;
    auto fBuf = Q4UbAlloc<float>(ub, Q4_GDN_D * Q4_GDN_D, off);         // 64 KB
    auto brcFp32 = Q4UbAlloc<float>(ub, Q4_GDN_D * 8, off);             // 4 KB
    auto deltasBuf = Q4UbAlloc<float>(ub, 3 * Q4_GDN_DELTA_STRIDE, off);// 3.1 KB
    auto bBuf = Q4UbAlloc<bfloat16_t>(ub, 4096, off);                   // 8 KB
    auto i64Buf = Q4UbAlloc<int64_t>(ub, 4, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 16, off);

    AscendC::GlobalTensor<float> ssmG, svSsmG, svDeltasG;
    AscendC::GlobalTensor<bfloat16_t> convG, svConvG, ikG, svIkG, pleG, svPleG;
    AscendC::GlobalTensor<int64_t> histG, svHistG;
    AscendC::GlobalTensor<int32_t> dstG, srcG;
    ssmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_states_gm));
    svSsmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(save_ssm_gm));
    if (use_deltas) {
        svDeltasG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(save_ssm_deltas_gm));
    }
    convG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_states_gm));
    svConvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(save_conv_gm));
    ikG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_tails_gm));
    svIkG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(save_idx_k_gm));
    pleG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ple_conv_gm));
    svPleG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(save_ple_conv_gm));
    histG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ple_hist_gm));
    svHistG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(save_ple_hist_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dst_slots_gm));
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_slots_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i64{1, 16u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
    AscendC::BrcbRepeatParams brcParams{1, 8};
    AscendC::BinaryRepeatParams repOuter{1, 1, 0, 16, 0, 1};

    int64_t ssm_per_slot = static_cast<int64_t>(n_v) * Q4_GDN_D * Q4_GDN_D;
    int64_t conv_per_slot = static_cast<int64_t>(3) * conv_dim;
    int64_t ik_per_slot = static_cast<int64_t>(3) * Q4_IDX_D;
    int64_t ple_per_slot = static_cast<int64_t>(9) * hc_hidden;

    for (int32_t task = bid; task < total; task += nblocks) {
        if (task < gdn_ssm_tasks) {
            int32_t rb = task / (n_gdn_layers * n_v);
            int32_t rem = task % (n_gdn_layers * n_v);
            int32_t lyr = rem / n_v;
            int32_t vh = rem % n_v;
            AscendC::DataCopyPad(i32Buf, dstG[rb], cp1i32, pad32);
            AscendC::DataCopyPad(i32Buf[8], srcG[rb], cp1i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t dst_slot = i32Buf.GetValue(0);
            int32_t src_slot = i32Buf.GetValue(8);
            if (dst_slot < 0 || src_slot < 0) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                continue;
            }
            int32_t s_idx = src_slot >> 2;
            int32_t n_acc = (src_slot & 3) + 1;
            if (n_acc > 3) n_acc = 3;

            int64_t dst_off =
                ((static_cast<int64_t>(lyr) * max_slots_state + dst_slot) * n_v + vh)
                * (Q4_GDN_D * Q4_GDN_D);
            int64_t src_s0_off =
                ((static_cast<int64_t>(lyr) * max_slots_save_ssm + s_idx) * n_v + vh)
                * (Q4_GDN_D * Q4_GDN_D);
            int64_t src_d_off =
                ((static_cast<int64_t>(lyr) * max_slots_save_ssm + s_idx) * n_v + vh)
                * (3 * Q4_GDN_DELTA_STRIDE);

            AscendC::DataCopy(fBuf, svSsmG[src_s0_off], Q4_GDN_D * Q4_GDN_D);
            AscendC::DataCopy(deltasBuf, svDeltasG[src_d_off], n_acc * Q4_GDN_DELTA_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            for (int32_t t = 0; t < n_acc; ++t) {
                int32_t d_off = t * Q4_GDN_DELTA_STRIDE;
                float dec = deltasBuf.GetValue(d_off + 2 * Q4_GDN_D);
                if (dec < 0.0f) {
                    AscendC::Duplicate(fBuf[0], 0.0f, 8192);
                    AscendC::Duplicate(fBuf[8192], 0.0f, 8192);
                } else {
                    AscendC::Muls(fBuf[0], fBuf[0], dec, 8192);
                    AscendC::Muls(fBuf[8192], fBuf[8192], dec, 8192);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(brcFp32, deltasBuf[d_off + Q4_GDN_D], Q4_GDN_D / 8, brcParams);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(fBuf[0], deltasBuf[d_off], brcFp32, 64, Q4_GDN_D, repOuter);
                AscendC::MulAddDst(
                    fBuf[64], deltasBuf[d_off + 64], brcFp32, 64, Q4_GDN_D, repOuter);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(ssmG[dst_off], fBuf, Q4_GDN_D * Q4_GDN_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        } else if (task < gdn_ssm_tasks + gdn_conv_tasks) {
            int32_t c_task = task - gdn_ssm_tasks;
            int32_t rb = c_task / n_gdn_layers;
            int32_t lyr = c_task % n_gdn_layers;
            AscendC::DataCopyPad(i32Buf, dstG[rb], cp1i32, pad32);
            AscendC::DataCopyPad(i32Buf[8], srcG[rb], cp1i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t dst_slot = i32Buf.GetValue(0);
            int32_t src_slot = i32Buf.GetValue(8);
            if (dst_slot < 0 || src_slot < 0) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                continue;
            }

            if (!use_deltas) {
                // Legacy direct copy (e.g. APC restore or non-delta rollback)
                int64_t dst_ssm_l =
                    (static_cast<int64_t>(lyr) * max_slots_state + dst_slot) * ssm_per_slot;
                int64_t src_ssm_l =
                    (static_cast<int64_t>(lyr) * max_slots_save_ssm + src_slot) * ssm_per_slot;
                for (int32_t vh = 0; vh < n_v; ++vh) {
                    int64_t hoff = static_cast<int64_t>(vh) * Q4_GDN_D * Q4_GDN_D;
                    AscendC::DataCopy(fBuf, svSsmG[src_ssm_l + hoff], Q4_GDN_D * Q4_GDN_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(ssmG[dst_ssm_l + hoff], fBuf, Q4_GDN_D * Q4_GDN_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }

            // Copy conv_state (3 * conv_dim BF16 in 4096-elem chunks)
            int64_t dst_c = (static_cast<int64_t>(lyr) * max_slots_state + dst_slot) * conv_per_slot;
            int64_t src_c = (static_cast<int64_t>(lyr) * max_slots_save + src_slot) * conv_per_slot;
            for (int64_t off_c = 0; off_c < conv_per_slot; off_c += 4096) {
                int32_t cnt = static_cast<int32_t>(conv_per_slot - off_c);
                if (cnt > 4096) cnt = 4096;
                AscendC::DataCopy(bBuf, svConvG[src_c + off_c], cnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(convG[dst_c + off_c], bBuf, cnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        } else {
            int32_t rb = task - (gdn_ssm_tasks + gdn_conv_tasks);
            AscendC::DataCopyPad(i32Buf, dstG[rb], cp1i32, pad32);
            AscendC::DataCopyPad(i32Buf[8], srcG[rb], cp1i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t dst_slot = i32Buf.GetValue(0);
            int32_t src_slot = i32Buf.GetValue(8);
            if (dst_slot < 0 || src_slot < 0) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                continue;
            }

            // Restore all 10 QSA idx_k_tails
            for (int32_t ql = 0; ql < n_qsa_layers; ++ql) {
                int64_t dst_k = (static_cast<int64_t>(ql) * max_slots_state + dst_slot) * ik_per_slot;
                int64_t src_k = (static_cast<int64_t>(ql) * max_slots_save + src_slot) * ik_per_slot;
                AscendC::DataCopy(bBuf, svIkG[src_k], static_cast<int32_t>(ik_per_slot));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(ikG[dst_k], bBuf, static_cast<int32_t>(ik_per_slot));
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }

            // Restore PLE conv_state (9 * hc_hidden BF16 in <=4096-elem chunks)
            int64_t dst_p = static_cast<int64_t>(dst_slot) * ple_per_slot;
            int64_t src_p = static_cast<int64_t>(src_slot) * ple_per_slot;
            for (int64_t off_p = 0; off_p < ple_per_slot; off_p += 4096) {
                int32_t cnt = static_cast<int32_t>(ple_per_slot - off_p);
                if (cnt > 4096) cnt = 4096;
                AscendC::DataCopy(bBuf, svPleG[src_p + off_p], cnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(pleG[dst_p + off_p], bBuf, cnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }

            // Restore PLE tok_hist (2 int64)
            AscendC::DataCopyPad(i64Buf, svHistG[static_cast<int64_t>(src_slot) * 2], cp2i64, pad64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(histG[static_cast<int64_t>(dst_slot) * 2], i64Buf, cp2i64);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ============================================================================
// 19. MTP Helpers:
//     (a) qwen4_mtp_fuse_streams: out[r, b, d] = bf16(fc_emb[r, d] + fc_hid[r, b, d])
//     (b) qwen4_mtp_idx_k_tail_copy: NPUGraph-safe save (mode=0) or restore (mode=1)
//         between idx_k_tails[req_slots[s]] and saved_buf[s] ([B, 3, 128] BF16)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_mtp_fuse_streams(
    GM_ADDR fc_emb_gm,
    GM_ADDR fc_hid_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t hidden_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t total = num_rows * Q4_HC_STREAMS;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= total) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto eBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto hBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto eFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto hFp32 = Q4UbAlloc<float>(ub, hidden_size, off);
    auto oBf16 = Q4UbAlloc<bfloat16_t>(ub, hidden_size, off);

    AscendC::GlobalTensor<bfloat16_t> eG, hG, oG;
    eG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(fc_emb_gm));
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(fc_hid_gm));
    oG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    for (int32_t idx = bid; idx < total; idx += nblocks) {
        int32_t r = idx >> 2;
        int64_t h_off = static_cast<int64_t>(idx) * hidden_size;
        AscendC::DataCopy(eBf16, eG[static_cast<int64_t>(r) * hidden_size], hidden_size);
        AscendC::DataCopy(hBf16, hG[h_off], hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(eFp32, eBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::Cast(hFp32, hBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(hFp32, hFp32, eFp32, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(oBf16, hFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(oG[h_off], oBf16, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void qwen4_mtp_idx_k_tail_copy(
    GM_ADDR tails_gm,
    GM_ADDR saved_gm,
    GM_ADDR req_slots_gm,
    int32_t num_seqs,
    int32_t restore_mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_seqs) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 4 * 1024);
    uint32_t off = 0;
    auto buf = Q4UbAlloc<bfloat16_t>(ub, 3 * Q4_IDX_D, off);
    auto i32Buf = Q4UbAlloc<int32_t>(ub, 8, off);

    AscendC::GlobalTensor<bfloat16_t> tG, sG;
    AscendC::GlobalTensor<int32_t> slotG;
    tG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(tails_gm));
    sG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(saved_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    constexpr int32_t ELEMS = 3 * Q4_IDX_D;

    for (int32_t s = bid; s < num_seqs; s += nblocks) {
        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);
        int64_t t_off = static_cast<int64_t>(slot) * ELEMS;
        int64_t s_off = static_cast<int64_t>(s) * ELEMS;
        if (restore_mode == 0) {
            AscendC::DataCopy(buf, tG[t_off], ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(sG[s_off], buf, ELEMS);
        } else {
            AscendC::DataCopy(buf, sG[s_off], ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(tG[t_off], buf, ELEMS);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 20. Device-Side Greedy Verify + Rollback + MTP-K Staging (Zero CPU Sync)
//     Single AIV core: reads verify_graph outputs (`out_tokens[:, 0]`) and
//     staged verify metadata, computes greedy acceptance lengths bit-identically
//     to `spec_decode.verify_greedy`, populates `rb_dst`/`rb_src` (-1 for
//     no-rollback slots), and stages all 12 MTP full-graph NPU input buffers.
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_stage_verify_rollback_mtp(
    GM_ADDR out_tokens_gm,
    GM_ADDR token_ids_gm,
    GM_ADDR positions_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR qsl_gm,
    GM_ADDR runner_bt_gm,
    GM_ADDR rb_dst_gm,
    GM_ADDR rb_src_gm,
    GM_ADDR mtp_tokens_gm,
    GM_ADDR mtp_positions_gm,
    GM_ADDR mtp_req_slots_gm,
    GM_ADDR mtp_slot_mapping_gm,
    GM_ADDR mtp_row_seq_ids_gm,
    GM_ADDR mtp_accept_src_rows_gm,
    GM_ADDR mtp_qsl_gm,
    GM_ADDR mtp_bt_gm,
    GM_ADDR mtp_batch_last_rows_gm,
    GM_ADDR mtp_tail_req_slots_gm,
    GM_ADDR mtp_tail_positions_gm,
    GM_ADDR mtp_tail_slot_mapping_gm,
    int32_t num_seqs,
    int32_t mtp_bucket,
    int32_t total_verify_rows,
    int32_t k_draft,
    int32_t bt_stride,
    int32_t active_pages,
    int32_t page_block_tokens,
    int32_t dummy_slot,
    int32_t dummy_kv_page,
    int32_t tail_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_SEQS = 128;
    constexpr int32_t MAX_ROWS = 1024;
    constexpr int32_t MAX_TAIL_STEPS = 7;
    constexpr int32_t MAX_PAGES = 2048;

    int32_t bid = AscendC::GetBlockIdx();
    int32_t mtp_max_rows = mtp_bucket * (k_draft + 1);
    if (bid != 0 || num_seqs <= 0 || mtp_bucket < num_seqs || mtp_bucket > MAX_SEQS ||
        k_draft <= 0 || k_draft > MAX_TAIL_STEPS || total_verify_rows <= 0 ||
        total_verify_rows > MAX_ROWS || mtp_max_rows <= 0 || mtp_max_rows > MAX_ROWS ||
        active_pages <= 0 || active_pages > MAX_PAGES || page_block_tokens <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 84 * 1024);
    uint32_t off = 0;
    auto qslBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 1, off);
    auto reqSlotsBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto outTokBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS * 2, off);
    auto tokIdsBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto posBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS, off);
    auto rbDstBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto rbSrcBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto mtpTokBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto mtpPosBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS, off);
    auto mtpReqBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto mtpSmBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto mtpRseqBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS, off);
    auto mtpSrcRowBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto mtpQslBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 1, off);
    auto mtpLastRowBuf = Q4UbAlloc<int64_t>(ub, MAX_SEQS, off);
    auto tailPosBuf = Q4UbAlloc<int32_t>(ub, MAX_TAIL_STEPS * MAX_SEQS, off);
    auto tailSmBuf = Q4UbAlloc<int64_t>(ub, MAX_TAIL_STEPS * MAX_SEQS, off);
    auto btRowBuf = Q4UbAlloc<int32_t>(ub, MAX_PAGES, off);

    AscendC::GlobalTensor<int32_t> outTokG, posG, reqSlotsG, qslG, runnerBtG;
    AscendC::GlobalTensor<int32_t> rbDstG, rbSrcG, mtpPosG, mtpReqSlotsG, mtpRseqG;
    AscendC::GlobalTensor<int32_t> mtpQslG, mtpBtG, mtpTailReqSlotsG, mtpTailPosG;
    AscendC::GlobalTensor<int64_t> tokIdsG, mtpTokG, mtpSmG, mtpSrcRowG, mtpLastRowG, mtpTailSmG;

    outTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tokens_gm));
    tokIdsG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(token_ids_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    reqSlotsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    runnerBtG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(runner_bt_gm));
    rbDstG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rb_dst_gm));
    rbSrcG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rb_src_gm));
    mtpTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_tokens_gm));
    mtpPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_positions_gm));
    mtpReqSlotsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_req_slots_gm));
    mtpSmG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_slot_mapping_gm));
    mtpRseqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_row_seq_ids_gm));
    mtpSrcRowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_accept_src_rows_gm));
    mtpQslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_qsl_gm));
    mtpBtG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_bt_gm));
    mtpLastRowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_batch_last_rows_gm));
    mtpTailReqSlotsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_tail_req_slots_gm));
    mtpTailPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_tail_positions_gm));
    mtpTailSmG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_tail_slot_mapping_gm));

    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    AscendC::DataCopyExtParams cpInQsl{1, static_cast<uint32_t>((num_seqs + 1) * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpInReq{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpInOutTok{1, static_cast<uint32_t>(total_verify_rows * 2 * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpInTokIds{1, static_cast<uint32_t>(total_verify_rows * 8), 0, 0, 0};
    AscendC::DataCopyExtParams cpInPos{1, static_cast<uint32_t>(total_verify_rows * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpBtRow{1, static_cast<uint32_t>(active_pages * 4), 0, 0, 0};

    AscendC::DataCopyPad(qslBuf, qslG[0], cpInQsl, pad32);
    AscendC::DataCopyPad(reqSlotsBuf, reqSlotsG[0], cpInReq, pad32);
    AscendC::DataCopyPad(outTokBuf, outTokG[0], cpInOutTok, pad32);
    AscendC::DataCopyPad(tokIdsBuf, tokIdsG[0], cpInTokIds, pad64);
    AscendC::DataCopyPad(posBuf, posG[0], cpInPos, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

    int32_t cur = 0;
    mtpQslBuf.SetValue(0, 0);
    const int32_t max_col = active_pages - 1;

    for (int32_t s = 0; s < num_seqs; ++s) {
        int64_t bt_off = static_cast<int64_t>(s) * bt_stride;
        AscendC::DataCopyPad(btRowBuf, runnerBtG[bt_off], cpBtRow, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(mtpBtG[bt_off], btRowBuf, cpBtRow);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        int32_t beg = qslBuf.GetValue(s);
        int32_t end = qslBuf.GetValue(s + 1);
        int32_t q_len = end - beg;
        int32_t req_slot = reqSlotsBuf.GetValue(s);

        int32_t n_acc = 1;
        int32_t prev_pred = outTokBuf.GetValue(beg * 2);
        for (int32_t j = 1; j < q_len; ++j) {
            int64_t inp_tok = tokIdsBuf.GetValue(beg + j);
            if (static_cast<int64_t>(prev_pred) != inp_tok) {
                break;
            }
            n_acc += 1;
            prev_pred = outTokBuf.GetValue((beg + j) * 2);
        }

        if (q_len > 1 && n_acc >= 1 && n_acc < q_len) {
            rbDstBuf.SetValue(s, req_slot);
            rbSrcBuf.SetValue(s, s * 4 + (n_acc - 1));
        } else {
            rbDstBuf.SetValue(s, -1);
            rbSrcBuf.SetValue(s, -1);
        }

        mtpReqBuf.SetValue(s, req_slot);
        int32_t last_p = 0;
        for (int32_t j = 0; j < n_acc; ++j) {
            int32_t src_row = beg + j;
            int32_t dst_row = cur + j;
            int32_t acc_tok = outTokBuf.GetValue(src_row * 2);
            int32_t pos = posBuf.GetValue(src_row);
            last_p = pos;
            int32_t p_col = pos / page_block_tokens;
            if (p_col < 0) p_col = 0;
            if (p_col > max_col) p_col = max_col;
            int64_t phys_p = static_cast<int64_t>(btRowBuf.GetValue(p_col));
            mtpTokBuf.SetValue(dst_row, static_cast<int64_t>(acc_tok));
            mtpPosBuf.SetValue(dst_row, pos);
            mtpSmBuf.SetValue(
                dst_row,
                phys_p * static_cast<int64_t>(page_block_tokens) +
                    static_cast<int64_t>(pos % page_block_tokens));
            mtpRseqBuf.SetValue(dst_row, s);
            mtpSrcRowBuf.SetValue(dst_row, static_cast<int64_t>(src_row));
        }
        mtpLastRowBuf.SetValue(s, static_cast<int64_t>(cur + n_acc - 1));
        cur += n_acc;
        mtpQslBuf.SetValue(s + 1, cur);

        for (int32_t step_i = 1; step_i < k_draft; ++step_i) {
            int32_t tp = last_p + step_i;
            int32_t pc = tp / page_block_tokens;
            if (pc < 0) pc = 0;
            if (pc > max_col) pc = max_col;
            int64_t phys_p = static_cast<int64_t>(btRowBuf.GetValue(pc));
            int32_t ub_idx = (step_i - 1) * MAX_SEQS + s;
            tailPosBuf.SetValue(ub_idx, tp);
            tailSmBuf.SetValue(
                ub_idx,
                phys_p * static_cast<int64_t>(page_block_tokens) +
                    static_cast<int64_t>(tp % page_block_tokens));
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }

    if (num_seqs < mtp_bucket) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        for (int32_t p = 0; p < active_pages; ++p) {
            btRowBuf.SetValue(p, dummy_kv_page);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        for (int32_t s = num_seqs; s < mtp_bucket; ++s) {
            AscendC::DataCopyPad(mtpBtG[static_cast<int64_t>(s) * bt_stride], btRowBuf, cpBtRow);
            mtpReqBuf.SetValue(s, dummy_slot);
            mtpQslBuf.SetValue(s + 1, cur);
            mtpLastRowBuf.SetValue(s, 0);
            for (int32_t step_i = 1; step_i < k_draft; ++step_i) {
                int32_t ub_idx = (step_i - 1) * MAX_SEQS + s;
                tailPosBuf.SetValue(ub_idx, 1);
                tailSmBuf.SetValue(ub_idx, -1);
            }
        }
    }

    for (int32_t r = cur; r < mtp_max_rows; ++r) {
        mtpTokBuf.SetValue(r, 0);
        mtpPosBuf.SetValue(r, 1);
        mtpSmBuf.SetValue(r, -1);
        mtpRseqBuf.SetValue(r, mtp_bucket - 1);
        mtpSrcRowBuf.SetValue(r, 0);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

    AscendC::DataCopyExtParams cpRb{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpOutRow64{1, static_cast<uint32_t>(mtp_max_rows * 8), 0, 0, 0};
    AscendC::DataCopyExtParams cpOutRow32{1, static_cast<uint32_t>(mtp_max_rows * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpOutSeq32{1, static_cast<uint32_t>(mtp_bucket * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpOutSeq64{1, static_cast<uint32_t>(mtp_bucket * 8), 0, 0, 0};
    AscendC::DataCopyExtParams cpOutQsl{1, static_cast<uint32_t>((mtp_bucket + 1) * 4), 0, 0, 0};

    AscendC::DataCopyPad(rbDstG[0], rbDstBuf, cpRb);
    AscendC::DataCopyPad(rbSrcG[0], rbSrcBuf, cpRb);
    AscendC::DataCopyPad(mtpTokG[0], mtpTokBuf, cpOutRow64);
    AscendC::DataCopyPad(mtpPosG[0], mtpPosBuf, cpOutRow32);
    AscendC::DataCopyPad(mtpReqSlotsG[0], mtpReqBuf, cpOutSeq32);
    AscendC::DataCopyPad(mtpTailReqSlotsG[0], mtpReqBuf, cpOutSeq32);
    AscendC::DataCopyPad(mtpSmG[0], mtpSmBuf, cpOutRow64);
    AscendC::DataCopyPad(mtpRseqG[0], mtpRseqBuf, cpOutRow32);
    AscendC::DataCopyPad(mtpSrcRowG[0], mtpSrcRowBuf, cpOutRow64);
    AscendC::DataCopyPad(mtpQslG[0], mtpQslBuf, cpOutQsl);
    AscendC::DataCopyPad(mtpLastRowG[0], mtpLastRowBuf, cpOutSeq64);

    for (int32_t step_i = 1; step_i < k_draft; ++step_i) {
        int32_t ub_row_off = (step_i - 1) * MAX_SEQS;
        int64_t gm_row_off = static_cast<int64_t>(step_i - 1) * tail_stride;
        AscendC::DataCopyPad(mtpTailPosG[gm_row_off], tailPosBuf[ub_row_off], cpOutSeq32);
        AscendC::DataCopyPad(mtpTailSmG[gm_row_off], tailSmBuf[ub_row_off], cpOutSeq64);
    }
}

namespace {

constexpr int64_t Q4_AIV_P2P_FLAG_SLOT_BYTES = 2048;
constexpr int64_t Q4_AIV_P2P_DATA_BASE_OFF   = 8192;
constexpr int64_t Q4_AIV_P2P_DATA_SLOT_BYTES = 8 * 1024 * 1024;
constexpr int64_t Q4_AIV_P2P_MC_FLAG_SLOT_BYTES = 8192;  // 64 blocks * 128B stride
constexpr int64_t Q4_AIV_P2P_MC_DATA_BASE_OFF   = 32768; // 4 flag slots * 8192B
constexpr int64_t Q4_AIV_P2P_MC_DATA_SLOT_BYTES = 32 * 1024 * 1024;

__aicore__ inline int64_t q4_aiv_p2p_load_i64_mte2(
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

__aicore__ inline void q4_aiv_p2p_copy_stream_2buf(
    AscendC::GlobalTensor<int8_t>& srcG,
    AscendC::GlobalTensor<int8_t>& dstG,
    AscendC::LocalTensor<int8_t>& buf0,
    AscendC::LocalTensor<int8_t>& buf1,
    int32_t chunk_bytes)
{
    constexpr int32_t CHUNK = 49152;
    if (chunk_bytes <= CHUNK) {
        AscendC::DataCopy(buf0, srcG[0], chunk_bytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopy(dstG[0], buf0, chunk_bytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        return;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    int32_t ci = 0;
    for (int32_t off = 0; off < chunk_bytes; off += CHUNK, ++ci) {
        int32_t n = chunk_bytes - off;
        if (n > CHUNK) {
            n = CHUNK;
        }
        if ((ci & 1) == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::DataCopy(buf0, srcG[off], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(dstG[off], buf0, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::DataCopy(buf1, srcG[off], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::DataCopy(dstG[off], buf1, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

}  // namespace

// ============================================================================
// Pure AIV-Only Fused Multi-Core HCCS P2P ReduceScatter BF16 + HC Combine +
// GroupedGemmaRMSNorm (`world_size * k_sub <= 64`, 40 cores on Atlas A2, shares
// MC symmetric pool & epoch table in strict lockstep with
// `dsv41_hccs_p2p_{allgather,reducescatter}_mc`, 0-ULP bit-exact).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_p2p_rs_hc_combine_rmsnorm_mc(
    GM_ADDR local_in_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR hyper_gm,
    GM_ADDR inj_gm,
    GM_ADDR next_w_gm,
    GM_ADDR next_h_norm_gm,
    int32_t local_rows,
    int32_t H,
    int32_t rank,
    int32_t world_size,
    int32_t k_sub,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t total_blocks = world_size * k_sub;
    if (bid >= total_blocks || k_sub <= 0 || world_size <= 1 || local_rows <= 0 || H <= 0) {
        return;
    }
    int32_t p = bid / k_sub;
    int32_t s = bid % k_sub;
    const bool do_norm = (next_w_gm != nullptr && next_h_norm_gm != nullptr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 168 * 1024);
    auto flagUb = ub.Get<int64_t>()[21376];  // dedicated 1 KB at [167 KB .. 168 KB)

    __gm__ int64_t* my_ep_ptr =
        reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = q4_aiv_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base =
        Q4_AIV_P2P_MC_DATA_BASE_OFF + static_cast<int64_t>(slot) * Q4_AIV_P2P_MC_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * Q4_AIV_P2P_MC_FLAG_SLOT_BYTES;
    int64_t slice_elems = static_cast<int64_t>(local_rows) * H;
    int64_t slice_bytes = slice_elems * 2;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    // Partition whole rows across `k_sub` sub-slices so Phase 2 owns contiguous 4-stream rows.
    int32_t base_r = local_rows / k_sub;
    int32_t rem_r = local_rows % k_sub;
    int32_t sub_r_beg = s * base_r + (s < rem_r ? s : rem_r);
    int32_t sub_r_cnt = base_r + (s < rem_r ? 1 : 0);
    int64_t sub_off_bytes = static_cast<int64_t>(sub_r_beg) * H * 2;
    int32_t sub_bytes = sub_r_cnt * H * 2;

    // Phase 1: 2-buffer ping-pong HCCS push to remote peer `p` and signal peer flag.
    if (p != rank) {
        if (sub_bytes > 0) {
            auto sendBuf0 = ub.Get<int8_t>();
            auto sendBuf1 = ub.Get<int8_t>()[49152];
            AscendC::GlobalTensor<int8_t> inBytesG, dstBytesG;
            inBytesG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(local_in_gm)
                + static_cast<int64_t>(p) * slice_bytes + sub_off_bytes);
            dstBytesG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(
                    peer_base + data_base + static_cast<int64_t>(rank) * slice_bytes
                    + sub_off_bytes));
            q4_aiv_p2p_copy_stream_2buf(inBytesG, dstBytesG, sendBuf0, sendBuf1, sub_bytes);
        }

        AscendC::PipeBarrier<PIPE_MTE3>();
        flagUb.SetValue(0, next_ep);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::GlobalTensor<int64_t> peerFlagG;
        peerFlagG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(
                peer_base + flag_base + static_cast<int64_t>(rank * k_sub + s) * 128));
        AscendC::DataCopy(peerFlagG, flagUb, 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    }

    // Partition sub-slice rows evenly across all `world_size` blocks owning sub-slice `s`.
    int32_t p_base = sub_r_cnt / world_size;
    int32_t p_rem = sub_r_cnt % world_size;
    int32_t r_beg = sub_r_beg + p * p_base + (p < p_rem ? p : p_rem);
    int32_t r_cnt = p_base + (p < p_rem ? 1 : 0);

    // Phase 2 UB layout (<= 166.13 KB at H=2560, world_size=8; flagUb at [167..168 KB)).
    uint32_t off = 0;
    auto inAll = Q4UbAlloc<bfloat16_t>(ub, static_cast<uint32_t>(world_size * H), off);
    auto hBuf0 = Q4UbAlloc<bfloat16_t>(ub, static_cast<uint32_t>(Q4_HC_STREAMS * H), off);
    auto hBuf1 = Q4UbAlloc<bfloat16_t>(ub, static_cast<uint32_t>(Q4_HC_STREAMS * H), off);
    auto sBf16 = Q4UbAlloc<bfloat16_t>(ub, static_cast<uint32_t>(H), off);
    auto nhOut0 = Q4UbAlloc<bfloat16_t>(ub, static_cast<uint32_t>(H), off);
    auto nhOut1 = Q4UbAlloc<bfloat16_t>(ub, static_cast<uint32_t>(H), off);
    auto accF = Q4UbAlloc<float>(ub, static_cast<uint32_t>(H), off);
    auto tmpF0 = Q4UbAlloc<float>(ub, static_cast<uint32_t>(H), off);
    auto tmpF1 = Q4UbAlloc<float>(ub, static_cast<uint32_t>(H), off);
    auto wFp32 = Q4UbAlloc<float>(ub, do_norm ? static_cast<uint32_t>(Q4_HC_STREAMS * H) : 8u, off);
    auto injBf16_0 = Q4UbAlloc<bfloat16_t>(ub, 16u, off);
    auto injBf16_1 = Q4UbAlloc<bfloat16_t>(ub, 16u, off);
    auto injFp32 = Q4UbAlloc<float>(ub, 16u, off);
    auto red = Q4UbAlloc<float>(ub, 256u, off);

    // Preload all 4 RMSNorm weights (1 + w) while remote peers' HCCS transfers are in flight.
    if (do_norm && r_cnt > 0) {
        AscendC::GlobalTensor<bfloat16_t> wG;
        wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_w_gm));
        AscendC::DataCopy(hBuf0, wG[0], Q4_HC_STREAMS * H);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Cast(wFp32, hBuf0, AscendC::RoundMode::CAST_NONE, Q4_HC_STREAMS * H);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(wFp32, wFp32, 1.0f, Q4_HC_STREAMS * H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    }

    // Monotonic 32B peer flag poll for sub-slice `s` (avoids bulk-poll cacheline contention).
    for (int32_t q = 0; q < world_size; ++q) {
        if (q == rank) {
            continue;
        }
        GM_ADDR fp = reinterpret_cast<GM_ADDR>(
            self_base + flag_base + static_cast<int64_t>(q * k_sub + s) * 128);
        while (q4_aiv_p2p_load_i64_mte2(fp, flagUb) < next_ep) {
        }
    }

    // Phase 2: Pipelined 0-ULP ascending FP32 peer reduction + double-buffered 4-stream HC
    // combine (in-place 20 KB hG burst) + 1x-V_S batched 4-stream GroupedGemmaRMSNorm.
    if (r_cnt > 0) {
        AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, hG, injG, nhG;
        selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
        selfInG.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm)
            + static_cast<int64_t>(rank) * slice_elems);
        hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
        injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_gm));
        if (do_norm) {
            nhG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_h_norm_gm));
        }

        AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> bf16Pad{false, 0, 0, 0};
        const int32_t n_rep = H / 64;
        const float inv_h = 1.0f / static_cast<float>(H);
        const int32_t total_streams = r_cnt * Q4_HC_STREAMS;

        // Prologue: prefetch row 0's 8 peers + row 0/1's contiguous 20 KB 4-stream hyper & inj.
        {
            int64_t row_off0 = static_cast<int64_t>(r_beg) * H;
            for (int32_t q = 0; q < world_size; ++q) {
                if (q == rank) {
                    AscendC::DataCopy(inAll[q * H], selfInG[row_off0], H);
                } else {
                    AscendC::DataCopy(
                        inAll[q * H],
                        selfDataG[static_cast<int64_t>(q) * slice_elems + row_off0],
                        H);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::DataCopy(
                hBuf0, hG[static_cast<int64_t>(r_beg) * Q4_HC_STREAMS * H], Q4_HC_STREAMS * H);
            AscendC::DataCopyPad(
                injBf16_0, injG[static_cast<int64_t>(r_beg) * Q4_HC_STREAMS], injCp, bf16Pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            if (r_cnt >= 2) {
                int32_t r1 = r_beg + 1;
                AscendC::DataCopy(
                    hBuf1, hG[static_cast<int64_t>(r1) * Q4_HC_STREAMS * H], Q4_HC_STREAMS * H);
                AscendC::DataCopyPad(
                    injBf16_1, injG[static_cast<int64_t>(r1) * Q4_HC_STREAMS], injCp, bf16Pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            }
        }

        for (int32_t ri = 0; ri < r_cnt; ++ri) {
            const int32_t r = r_beg + ri;
            const int32_t cur = ri & 1;
            auto& hBuf = (cur == 0) ? hBuf0 : hBuf1;
            auto& injCur = (cur == 0) ? injBf16_0 : injBf16_1;

            // Step A: Exact ascending q=0..world_size-1 FP32 sum with double-buffered Cast/Add.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(accF, inAll[0], AscendC::RoundMode::CAST_NONE, H);
            AscendC::Cast(tmpF0, inAll[H], AscendC::RoundMode::CAST_NONE, H);
            for (int32_t q = 1; q < world_size; ++q) {
                AscendC::PipeBarrier<PIPE_V>();
                auto& t_cur = ((q & 1) == 1) ? tmpF0 : tmpF1;
                auto& t_nxt = ((q & 1) == 1) ? tmpF1 : tmpF0;
                AscendC::Add(accF, accF, t_cur, H);
                if (q + 1 < world_size) {
                    AscendC::Cast(t_nxt, inAll[(q + 1) * H], AscendC::RoundMode::CAST_NONE, H);
                }
            }
            if (ri + 1 < r_cnt) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                int64_t nxt_row_off = static_cast<int64_t>(r + 1) * H;
                for (int32_t q = 0; q < world_size; ++q) {
                    if (q == rank) {
                        AscendC::DataCopy(inAll[q * H], selfInG[nxt_row_off], H);
                    } else {
                        AscendC::DataCopy(
                            inAll[q * H],
                            selfDataG[static_cast<int64_t>(q) * slice_elems + nxt_row_off],
                            H);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
            // Match unfused BF16 round of ReduceScatter output before Axpy (0-ULP parity).
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(sBf16, accF, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(accF, sBf16, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();

            // Step B: Wait for row `r`'s 4-stream hyper and injection weights.
            if (cur == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            }
            AscendC::Cast(injFp32, injCur, AscendC::RoundMode::CAST_NONE, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            float inj0 = injFp32.GetValue(0);
            float inj1 = injFp32.GetValue(1);
            float inj2 = injFp32.GetValue(2);
            float inj3 = injFp32.GetValue(3);

            // Step C (Pass 1): In-place 4-stream Axpy + BF16 round + batched sum-of-squares.
            for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
                float inj_val = (b == 0) ? inj0 : ((b == 1) ? inj1 : ((b == 2) ? inj2 : inj3));
                AscendC::Cast(tmpF1, hBuf[b * H], AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(tmpF1, accF, inj_val, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(hBuf[b * H], tmpF1, AscendC::RoundMode::CAST_RINT, H);
                if (do_norm) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(tmpF1, hBuf[b * H], AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(tmpF0, tmpF1, tmpF1, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(red[b * 64], tmpF0, 64, n_rep, 1, 1, 8);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Single contiguous 20 KB store of all 4 updated hyper streams.
            if (cur == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            }
            AscendC::DataCopy(
                hG[static_cast<int64_t>(r) * Q4_HC_STREAMS * H], hBuf, Q4_HC_STREAMS * H);
            if (ri + 2 < r_cnt) {
                if (cur == 0) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                }
            }

            // Step D (Pass 2): Single V_S barrier for all 4 streams' exact rrms + norm stores.
            if (do_norm) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
                float s0 = 0.0f;
                float s1 = 0.0f;
                float s2 = 0.0f;
                float s3 = 0.0f;
                for (int32_t i = 0; i < n_rep; ++i) {
                    s0 += red.GetValue(i);
                    s1 += red.GetValue(64 + i);
                    s2 += red.GetValue(128 + i);
                    s3 += red.GetValue(192 + i);
                }
                float rrms0 = 1.0f / sqrt(s0 * inv_h + eps);
                float rrms1 = 1.0f / sqrt(s1 * inv_h + eps);
                float rrms2 = 1.0f / sqrt(s2 * inv_h + eps);
                float rrms3 = 1.0f / sqrt(s3 * inv_h + eps);

                for (int32_t b = 0; b < Q4_HC_STREAMS; ++b) {
                    int32_t s_idx = ri * Q4_HC_STREAMS + b;
                    int32_t slot_o = b & 1;
                    int64_t h_off = (static_cast<int64_t>(r) * Q4_HC_STREAMS + b) * H;
                    float rrms_val =
                        (b == 0) ? rrms0 : ((b == 1) ? rrms1 : ((b == 2) ? rrms2 : rrms3));

                    AscendC::Cast(tmpF1, hBuf[b * H], AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(tmpF1, tmpF1, rrms_val, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(tmpF1, tmpF1, wFp32[b * H], H);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (s_idx >= 2) {
                        if (slot_o == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                        } else {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                        }
                    }
                    auto& nhOut = (slot_o == 0) ? nhOut0 : nhOut1;
                    AscendC::Cast(nhOut, tmpF1, AscendC::RoundMode::CAST_RINT, H);
                    if (slot_o == 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                    } else {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    }
                    AscendC::DataCopy(nhG[h_off], nhOut, H);
                    if (s_idx + 2 < total_streams) {
                        if (slot_o == 0) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                        }
                    }
                }
            }

            // Step E: Prefetch `hBuf` + `injCur` for row `ri + 2` once V and hG MTE3 finish.
            if (ri + 2 < r_cnt) {
                int32_t r2 = r + 2;
                if (cur == 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(
                        hBuf0,
                        hG[static_cast<int64_t>(r2) * Q4_HC_STREAMS * H],
                        Q4_HC_STREAMS * H);
                    AscendC::DataCopyPad(
                        injBf16_0,
                        injG[static_cast<int64_t>(r2) * Q4_HC_STREAMS],
                        injCp,
                        bf16Pad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    AscendC::DataCopy(
                        hBuf1,
                        hG[static_cast<int64_t>(r2) * Q4_HC_STREAMS * H],
                        Q4_HC_STREAMS * H);
                    AscendC::DataCopyPad(
                        injBf16_1,
                        injG[static_cast<int64_t>(r2) * Q4_HC_STREAMS],
                        injCp,
                        bf16Pad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                }
            }
        }
    }

    // Phase 3: Flush all MTE3 stores and advance this block's MC epoch counter.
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

// ============================================================================
// Pure AIV-Only Fused HCCS P2P AllReduce BF16 + HC Combine + GroupedGemmaRMSNorm
// (blockDim = world_size, zero MIX FFTS overhead, zero SyncAll, 0-ULP bit-exact!)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_p2p_ar_hc_combine_rmsnorm(
    GM_ADDR local_in_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR hyper_gm,
    GM_ADDR inj_gm,
    GM_ADDR next_w_gm,
    GM_ADDR next_h_norm_gm,
    int32_t T,
    int32_t H,
    int32_t rank,
    int32_t world_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    if (bid >= world_size || T <= 0 || H <= 0 || world_size <= 1) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 120 * 1024);
    auto flagUb = ub.Get<int64_t>()[14848];  // dedicated 2 KB at [116 KB .. 118 KB)

    __gm__ int64_t* my_ep_ptr =
        reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = q4_aiv_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base =
        Q4_AIV_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * Q4_AIV_P2P_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * Q4_AIV_P2P_FLAG_SLOT_BYTES;
    int32_t num_elems = T * H;
    int64_t elem_bytes = static_cast<int64_t>(num_elems) * 2;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[bid];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    // Phase 1: Push local_in to remote peer `bid` and signal peer flag.
    if (bid != rank) {
        auto copyBuf = ub.Get<bfloat16_t>();
        AscendC::GlobalTensor<bfloat16_t> inG, dstG;
        inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm));
        dstG.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(
                peer_base + data_base + static_cast<int64_t>(rank) * elem_bytes));

        constexpr int32_t ELEM_CHUNK = 32768;
        for (int32_t e_off = 0; e_off < num_elems; e_off += ELEM_CHUNK) {
            int32_t n = num_elems - e_off;
            if (n > ELEM_CHUNK) n = ELEM_CHUNK;
            AscendC::DataCopy(copyBuf, inG[e_off], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(dstG[e_off], copyBuf, n);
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
    }

    // Batch-poll all remote peers' flags in one MTE2 burst.
    AscendC::GlobalTensor<int64_t> allFlagsG;
    allFlagsG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(self_base + flag_base));
    while (true) {
        AscendC::DataCopy(flagUb, allFlagsG, world_size * 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        bool ready = true;
        for (int32_t q = 0; q < world_size; ++q) {
            if (q != rank && flagUb.GetValue(q * 16) < next_ep) {
                ready = false;
                break;
            }
        }
        if (ready) {
            break;
        }
    }

    // Phase 2: Fused 0-ULP peer reduction + HC combine + GroupedGemmaRMSNorm.
    const int32_t streams_per_task =
        (T * Q4_HC_STREAMS <= world_size) ? 1 : ((T * 2 <= world_size) ? 2 : 4);
    const int32_t groups_per_row = Q4_HC_STREAMS / streams_per_task;
    const int32_t total_tasks = T * groups_per_row;
    const bool do_norm = (next_w_gm != nullptr && next_h_norm_gm != nullptr);

    if (bid < total_tasks) {
        uint32_t off = 0;
        auto inBf16_0 = Q4UbAlloc<bfloat16_t>(ub, H, off);
        auto inBf16_1 = Q4UbAlloc<bfloat16_t>(ub, H, off);
        auto sBf16 = Q4UbAlloc<bfloat16_t>(ub, H, off);
        auto hBf16 = Q4UbAlloc<bfloat16_t>(ub, H, off);
        auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, H, off);
        auto nhBf16 = Q4UbAlloc<bfloat16_t>(ub, H, off);
        auto tmpF = Q4UbAlloc<float>(ub, H, off);
        auto accF = Q4UbAlloc<float>(ub, H, off);
        auto hFp32 = Q4UbAlloc<float>(ub, H, off);
        auto wFp32 = Q4UbAlloc<float>(ub, do_norm ? (Q4_HC_STREAMS * H) : 8, off);
        auto injBf16 = Q4UbAlloc<bfloat16_t>(ub, 16, off);
        auto injFp32 = Q4UbAlloc<float>(ub, 16, off);
        auto red = Q4UbAlloc<float>(ub, 64, off);

        AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, hG, injG, wG, nhG;
        selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
        selfInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm));
        hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
        injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_gm));
        if (do_norm) {
            wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_w_gm));
            nhG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_h_norm_gm));
            const int32_t w_b_beg = (streams_per_task == 4)
                ? 0
                : ((bid % groups_per_row) * streams_per_task);
            const int32_t w_b_end = (streams_per_task == 4)
                ? Q4_HC_STREAMS
                : (w_b_beg + streams_per_task);
            for (int32_t b = w_b_beg; b < w_b_end; ++b) {
                AscendC::DataCopy(inBf16_0, wG[static_cast<int64_t>(b) * H], H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(wFp32[b * H], inBf16_0, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(wFp32[b * H], wFp32[b * H], 1.0f, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        int32_t peers[16];
        int32_t n_peers = 0;
        for (int32_t q = 0; q < world_size; ++q) {
            if (q != rank) {
                peers[n_peers++] = q;
            }
        }

        AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> bf16Pad{false, 0, 0, 0};
        const int32_t n_rep = H / 64;
        const float inv_h = 1.0f / static_cast<float>(H);

        for (int32_t task = bid; task < total_tasks; task += world_size) {
            int32_t r = task / groups_per_row;
            int32_t grp = task % groups_per_row;
            int32_t b_beg = grp * streams_per_task;
            int32_t b_end = b_beg + streams_per_task;
            int64_t row_off = static_cast<int64_t>(r) * H;

            AscendC::DataCopy(inBf16_0, selfInG[row_off], H);
            AscendC::DataCopyPad(
                injBf16, injG[static_cast<int64_t>(r) * Q4_HC_STREAMS], injCp, bf16Pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if (n_peers > 0) {
                AscendC::DataCopy(
                    inBf16_1,
                    selfDataG[static_cast<int64_t>(peers[0]) * num_elems + row_off],
                    H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(injFp32, injBf16, AscendC::RoundMode::CAST_NONE, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::Cast(accF, inBf16_0, AscendC::RoundMode::CAST_NONE, H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            for (int32_t pi = 0; pi < n_peers; ++pi) {
                const bool cur_is_1 = ((pi & 1) == 0);
                if (cur_is_1) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    if (pi + 1 < n_peers) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::DataCopy(
                            inBf16_0,
                            selfDataG[static_cast<int64_t>(peers[pi + 1]) * num_elems + row_off],
                            H);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    }
                    AscendC::Cast(tmpF, inBf16_1, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accF, accF, tmpF, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    if (pi + 1 < n_peers) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        AscendC::DataCopy(
                            inBf16_1,
                            selfDataG[static_cast<int64_t>(peers[pi + 1]) * num_elems + row_off],
                            H);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    }
                    AscendC::Cast(tmpF, inBf16_0, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accF, accF, tmpF, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            if (n_peers > 0) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }

            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(sBf16, accF, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(accF, sBf16, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            for (int32_t b = b_beg; b < b_end; ++b) {
                int64_t h_off = (static_cast<int64_t>(r) * Q4_HC_STREAMS + b) * H;
                float inj_val = injFp32.GetValue(b);

                AscendC::DataCopy(hBf16, hG[h_off], H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                AscendC::Cast(hFp32, hBf16, AscendC::RoundMode::CAST_NONE, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(hFp32, accF, inj_val, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, hFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(hG[h_off], outBf16, H);

                if (do_norm) {
                    AscendC::Cast(hFp32, outBf16, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(tmpF, hFp32, hFp32, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(red, tmpF, 64, n_rep, 1, 1, 8);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    float sum_sq = 0.0f;
                    for (int32_t i = 0; i < n_rep; ++i) {
                        sum_sq += red.GetValue(i);
                    }
                    float rrms = 1.0f / sqrt(sum_sq * inv_h + eps);
                    AscendC::Muls(hFp32, hFp32, rrms, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(hFp32, hFp32, wFp32[b * H], H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(nhBf16, hFp32, AscendC::RoundMode::CAST_RINT, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
                    AscendC::DataCopy(nhG[h_off], nhBf16, H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }
    }

    // Phase 3: Advance this core's epoch counter (matches dsv41_hccs_p2p_allreduce_bf16).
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

// ============================================================================
// Single-Core Packed H2D Step Input Unpack (eliminates 7-8 H2D copies + 2D strided BT DMA)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_unpack_step_inputs(
    GM_ADDR packed_i32_gm,
    GM_ADDR token_ids_gm,
    GM_ADDR positions_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR slots_i64_gm,
    GM_ADDR qsl_gm,
    GM_ADDR tok_to_seq_gm,
    GM_ADDR block_table_gm,
    GM_ADDR slot_mapping_gm,
    GM_ADDR sample_rows_gm,
    int32_t total_tokens,
    int32_t copy_rows,
    int32_t num_seqs,
    int32_t copy_seqs,
    int32_t active_pages,
    int32_t bt_stride,
    int32_t bt_pack_stride,
    int32_t page_block_tokens,
    int32_t dummy_slot,
    int32_t dummy_kv_page,
    int32_t off_pos,
    int32_t off_rs,
    int32_t off_qsl,
    int32_t off_sr,
    int32_t off_bt,
    int32_t num_sample_pack,
    int32_t sample_pad_len,
    int32_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_ROWS = 1024;
    constexpr int32_t MAX_SEQS = 128;
    constexpr int32_t MAX_PAGES = 2048;
    constexpr int32_t MAX_HEAD_I32 = 2 * MAX_ROWS + 3 * MAX_SEQS + 32;

    const int32_t bid = AscendC::GetBlockIdx();
    if (bid != 0 || total_tokens <= 0 || copy_rows < total_tokens || copy_rows > MAX_ROWS ||
        num_seqs <= 0 || copy_seqs < num_seqs || copy_seqs > MAX_SEQS || active_pages <= 0 ||
        active_pages > MAX_PAGES || page_block_tokens <= 0 || off_bt <= 0 ||
        off_bt > MAX_HEAD_I32 || num_sample_pack < 0 || sample_pad_len < num_sample_pack ||
        sample_pad_len > MAX_SEQS) {
        return;
    }

    const bool use_dev_tok = (flags & 1) != 0;
    const bool write_qsl_tts = (flags & 2) != 0;
    const bool write_slots_i64 = (flags & 4) != 0;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 60 * 1024);
    uint32_t off = 0;
    auto headBuf = Q4UbAlloc<int32_t>(ub, MAX_HEAD_I32, off);
    auto tokI64Buf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto posOutBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS, off);
    auto rsOutBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto slotsI64Buf = Q4UbAlloc<int64_t>(ub, MAX_SEQS, off);
    auto qslOutBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 1, off);
    auto ttsOutBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS, off);
    auto smOutBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto srOutBuf = Q4UbAlloc<int64_t>(ub, MAX_SEQS, off);
    auto btRowBuf = Q4UbAlloc<int32_t>(ub, MAX_PAGES, off);

    AscendC::GlobalTensor<int32_t> packedG, posG, rsG, qslG, ttsG, btG;
    AscendC::GlobalTensor<int64_t> tokG, slotsI64G, smG, srG;
    packedG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packed_i32_gm));
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(token_ids_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    rsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    slotsI64G.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots_i64_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    ttsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_to_seq_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    smG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    srG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sample_rows_gm));

    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpHead{1, static_cast<uint32_t>(off_bt * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpBtRow{1, static_cast<uint32_t>(active_pages * 4), 0, 0, 0};

    AscendC::DataCopyPad(headBuf, packedG[0], cpHead, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

    if (!use_dev_tok) {
        for (int32_t r = 0; r < total_tokens; ++r) {
            tokI64Buf.SetValue(r, static_cast<int64_t>(headBuf.GetValue(r)));
        }
        for (int32_t r = total_tokens; r < copy_rows; ++r) {
            tokI64Buf.SetValue(r, 0);
        }
    }
    for (int32_t r = 0; r < total_tokens; ++r) {
        posOutBuf.SetValue(r, headBuf.GetValue(off_pos + r));
    }
    for (int32_t r = total_tokens; r < copy_rows; ++r) {
        posOutBuf.SetValue(r, 1);
    }
    for (int32_t s = 0; s < num_seqs; ++s) {
        int32_t rs_val = headBuf.GetValue(off_rs + s);
        rsOutBuf.SetValue(s, rs_val);
        if (write_slots_i64) {
            slotsI64Buf.SetValue(s, static_cast<int64_t>(rs_val));
        }
    }
    for (int32_t s = num_seqs; s < copy_seqs; ++s) {
        rsOutBuf.SetValue(s, dummy_slot);
    }
    if (write_qsl_tts) {
        for (int32_t s = 0; s <= num_seqs; ++s) {
            qslOutBuf.SetValue(s, headBuf.GetValue(off_qsl + s));
        }
        for (int32_t s = num_seqs + 1; s <= copy_seqs; ++s) {
            qslOutBuf.SetValue(s, total_tokens);
        }
    }
    if (sample_pad_len > 0) {
        for (int32_t i = 0; i < num_sample_pack; ++i) {
            srOutBuf.SetValue(i, static_cast<int64_t>(headBuf.GetValue(off_sr + i)));
        }
        for (int32_t i = num_sample_pack; i < sample_pad_len; ++i) {
            srOutBuf.SetValue(i, 0);
        }
    }

    const int32_t max_col = active_pages - 1;
    for (int32_t s = 0; s < num_seqs; ++s) {
        int64_t src_off = static_cast<int64_t>(off_bt) + static_cast<int64_t>(s) * bt_pack_stride;
        int64_t dst_off = static_cast<int64_t>(s) * bt_stride;
        AscendC::DataCopyPad(btRowBuf, packedG[src_off], cpBtRow, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(btG[dst_off], btRowBuf, cpBtRow);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        int32_t beg = write_qsl_tts ? qslOutBuf.GetValue(s) : s;
        int32_t end = write_qsl_tts ? qslOutBuf.GetValue(s + 1) : (s + 1);
        if (beg < 0) beg = 0;
        if (end > total_tokens) end = total_tokens;
        for (int32_t r = beg; r < end; ++r) {
            if (write_qsl_tts) {
                ttsOutBuf.SetValue(r, s);
            }
            int32_t pos = posOutBuf.GetValue(r);
            int32_t p_col = pos / page_block_tokens;
            if (p_col < 0) p_col = 0;
            if (p_col > max_col) p_col = max_col;
            int64_t phys_p = static_cast<int64_t>(btRowBuf.GetValue(p_col));
            smOutBuf.SetValue(
                r,
                phys_p * static_cast<int64_t>(page_block_tokens) +
                    static_cast<int64_t>(pos % page_block_tokens));
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }

    if (copy_seqs > num_seqs) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        for (int32_t p = 0; p < active_pages; ++p) {
            btRowBuf.SetValue(p, dummy_kv_page);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        for (int32_t s = num_seqs; s < copy_seqs; ++s) {
            AscendC::DataCopyPad(btG[static_cast<int64_t>(s) * bt_stride], btRowBuf, cpBtRow);
        }
    }

    for (int32_t r = total_tokens; r < copy_rows; ++r) {
        if (write_qsl_tts) {
            ttsOutBuf.SetValue(r, copy_seqs - 1);
        }
        smOutBuf.SetValue(r, -1);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

    AscendC::DataCopyExtParams cpRow64{1, static_cast<uint32_t>(copy_rows * 8), 0, 0, 0};
    AscendC::DataCopyExtParams cpRow32{1, static_cast<uint32_t>(copy_rows * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpSeq32{1, static_cast<uint32_t>(copy_seqs * 4), 0, 0, 0};

    if (!use_dev_tok) {
        AscendC::DataCopyPad(tokG[0], tokI64Buf, cpRow64);
    }
    AscendC::DataCopyPad(posG[0], posOutBuf, cpRow32);
    AscendC::DataCopyPad(rsG[0], rsOutBuf, cpSeq32);
    AscendC::DataCopyPad(smG[0], smOutBuf, cpRow64);
    if (write_slots_i64) {
        AscendC::DataCopyExtParams cpSlots64{1, static_cast<uint32_t>(num_seqs * 8), 0, 0, 0};
        AscendC::DataCopyPad(slotsI64G[0], slotsI64Buf, cpSlots64);
    }
    if (write_qsl_tts) {
        AscendC::DataCopyExtParams cpQsl{1, static_cast<uint32_t>((copy_seqs + 1) * 4), 0, 0, 0};
        AscendC::DataCopyPad(qslG[0], qslOutBuf, cpQsl);
        AscendC::DataCopyPad(ttsG[0], ttsOutBuf, cpRow32);
    }
    if (sample_pad_len > 0) {
        AscendC::DataCopyExtParams cpSr64{1, static_cast<uint32_t>(sample_pad_len * 8), 0, 0, 0};
        AscendC::DataCopyPad(srG[0], srOutBuf, cpSr64);
    }
}

// ============================================================================
// Single-Core Zero-H2D Prefill -> MTP Staging (replaces 11 MTP H2D copies + splice)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_stage_prefill_mtp(
    GM_ADDR out_tokens_gm,
    GM_ADDR runner_tokens_gm,
    GM_ADDR runner_positions_gm,
    GM_ADDR runner_req_slots_gm,
    GM_ADDR runner_slot_mapping_gm,
    GM_ADDR runner_tok_to_seq_gm,
    GM_ADDR runner_qsl_gm,
    GM_ADDR runner_bt_gm,
    GM_ADDR slot_last_tok_gm,
    GM_ADDR mtp_tokens_gm,
    GM_ADDR mtp_positions_gm,
    GM_ADDR mtp_req_slots_gm,
    GM_ADDR mtp_slot_mapping_gm,
    GM_ADDR mtp_row_seq_ids_gm,
    GM_ADDR mtp_qsl_gm,
    GM_ADDR mtp_bt_gm,
    GM_ADDR mtp_batch_last_rows_gm,
    GM_ADDR mtp_tail_req_slots_gm,
    GM_ADDR mtp_tail_positions_gm,
    GM_ADDR mtp_tail_slot_mapping_gm,
    int32_t num_seqs,
    int32_t p_seq_b,
    int32_t total_tokens,
    int32_t p_rows_b,
    int32_t k_draft,
    int32_t bt_stride,
    int32_t active_pages,
    int32_t page_block_tokens,
    int32_t dummy_slot,
    int32_t dummy_kv_page,
    int32_t tail_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_SEQS = 128;
    constexpr int32_t MAX_ROWS = 1024;
    constexpr int32_t MAX_TAIL_STEPS = 7;
    constexpr int32_t MAX_PAGES = 2048;

    const int32_t bid = AscendC::GetBlockIdx();
    if (bid != 0 || num_seqs <= 0 || p_seq_b < num_seqs || p_seq_b > MAX_SEQS ||
        total_tokens <= 0 || p_rows_b < total_tokens || p_rows_b > MAX_ROWS ||
        k_draft <= 0 || k_draft > MAX_TAIL_STEPS || active_pages <= 0 ||
        active_pages > MAX_PAGES || page_block_tokens <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 72 * 1024);
    uint32_t off = 0;
    auto outTokBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS * 2, off);
    auto rTokBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto rPosBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS, off);
    auto rSmBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto rTtsBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS, off);
    auto rReqBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto rQslBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS + 1, off);
    auto mtpTokBuf = Q4UbAlloc<int64_t>(ub, MAX_ROWS, off);
    auto mtpReqBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto mtpLastRowBuf = Q4UbAlloc<int64_t>(ub, MAX_SEQS, off);
    auto tailPosBuf = Q4UbAlloc<int32_t>(ub, MAX_TAIL_STEPS * MAX_SEQS, off);
    auto tailSmBuf = Q4UbAlloc<int64_t>(ub, MAX_TAIL_STEPS * MAX_SEQS, off);
    auto btRowBuf = Q4UbAlloc<int32_t>(ub, MAX_PAGES, off);
    auto lastTokTmp = Q4UbAlloc<int64_t>(ub, 4, off);

    AscendC::GlobalTensor<int32_t> outTokG, rPosG, rReqG, rTtsG, rQslG, rBtG;
    AscendC::GlobalTensor<int32_t> mtpPosG, mtpReqG, mtpRseqG, mtpQslG, mtpBtG, mtpTailReqG, mtpTailPosG;
    AscendC::GlobalTensor<int64_t> rTokG, rSmG, slotLastTokG, mtpTokG, mtpSmG, mtpLastRowG, mtpTailSmG;

    outTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tokens_gm));
    rTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(runner_tokens_gm));
    rPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(runner_positions_gm));
    rReqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(runner_req_slots_gm));
    rSmG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(runner_slot_mapping_gm));
    rTtsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(runner_tok_to_seq_gm));
    rQslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(runner_qsl_gm));
    rBtG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(runner_bt_gm));
    slotLastTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_last_tok_gm));
    mtpTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_tokens_gm));
    mtpPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_positions_gm));
    mtpReqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_req_slots_gm));
    mtpSmG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_slot_mapping_gm));
    mtpRseqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_row_seq_ids_gm));
    mtpQslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_qsl_gm));
    mtpBtG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_bt_gm));
    mtpLastRowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_batch_last_rows_gm));
    mtpTailReqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_tail_req_slots_gm));
    mtpTailPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mtp_tail_positions_gm));
    mtpTailSmG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mtp_tail_slot_mapping_gm));

    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    AscendC::DataCopyExtParams cpOutTok{1, static_cast<uint32_t>(num_seqs * 2 * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpRow64{1, static_cast<uint32_t>(p_rows_b * 8), 0, 0, 0};
    AscendC::DataCopyExtParams cpRow32{1, static_cast<uint32_t>(p_rows_b * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpReqIn{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpQsl{1, static_cast<uint32_t>((p_seq_b + 1) * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpBtRow{1, static_cast<uint32_t>(active_pages * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpOne64{1, 8u, 0, 0, 0};

    AscendC::DataCopyPad(outTokBuf, outTokG[0], cpOutTok, pad32);
    AscendC::DataCopyPad(rTokBuf, rTokG[0], cpRow64, pad64);
    AscendC::DataCopyPad(rPosBuf, rPosG[0], cpRow32, pad32);
    AscendC::DataCopyPad(rSmBuf, rSmG[0], cpRow64, pad64);
    AscendC::DataCopyPad(rTtsBuf, rTtsG[0], cpRow32, pad32);
    AscendC::DataCopyPad(rReqBuf, rReqG[0], cpReqIn, pad32);
    AscendC::DataCopyPad(rQslBuf, rQslG[0], cpQsl, pad32);

    // Direct passthrough of runner buffers that are already identically padded to p_rows_b / p_seq_b
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
    AscendC::DataCopyPad(mtpPosG[0], rPosBuf, cpRow32);
    AscendC::DataCopyPad(mtpSmG[0], rSmBuf, cpRow64);
    AscendC::DataCopyPad(mtpRseqG[0], rTtsBuf, cpRow32);
    AscendC::DataCopyPad(mtpQslG[0], rQslBuf, cpQsl);

    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

    const int32_t max_col = active_pages - 1;
    for (int32_t s = 0; s < num_seqs; ++s) {
        int64_t bt_off = static_cast<int64_t>(s) * bt_stride;
        AscendC::DataCopyPad(btRowBuf, rBtG[bt_off], cpBtRow, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(mtpBtG[bt_off], btRowBuf, cpBtRow);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        int32_t beg = rQslBuf.GetValue(s);
        int32_t end = rQslBuf.GetValue(s + 1);
        int32_t req_slot = rReqBuf.GetValue(s);
        int64_t first_tok = static_cast<int64_t>(outTokBuf.GetValue(s * 2));

        for (int32_t r = beg; r < end - 1; ++r) {
            mtpTokBuf.SetValue(r, rTokBuf.GetValue(r + 1));
        }
        mtpTokBuf.SetValue(end - 1, first_tok);
        mtpReqBuf.SetValue(s, req_slot);
        mtpLastRowBuf.SetValue(s, static_cast<int64_t>(end - 1));

        // Update slot_last_tok[req_slot] = first_tok directly on NPU
        lastTokTmp.SetValue(0, first_tok);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::DataCopyPad(slotLastTokG[req_slot], lastTokTmp, cpOne64);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);

        int32_t last_p = rPosBuf.GetValue(end - 1);
        for (int32_t step_i = 1; step_i < k_draft; ++step_i) {
            int32_t tp = last_p + step_i;
            int32_t pc = tp / page_block_tokens;
            if (pc < 0) pc = 0;
            if (pc > max_col) pc = max_col;
            int64_t phys_p = static_cast<int64_t>(btRowBuf.GetValue(pc));
            int32_t ub_idx = (step_i - 1) * MAX_SEQS + s;
            tailPosBuf.SetValue(ub_idx, tp);
            tailSmBuf.SetValue(
                ub_idx,
                phys_p * static_cast<int64_t>(page_block_tokens) +
                    static_cast<int64_t>(tp % page_block_tokens));
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }

    if (num_seqs < p_seq_b) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        for (int32_t p = 0; p < active_pages; ++p) {
            btRowBuf.SetValue(p, dummy_kv_page);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        for (int32_t s = num_seqs; s < p_seq_b; ++s) {
            AscendC::DataCopyPad(mtpBtG[static_cast<int64_t>(s) * bt_stride], btRowBuf, cpBtRow);
            mtpReqBuf.SetValue(s, dummy_slot);
            mtpLastRowBuf.SetValue(s, 0);
            for (int32_t step_i = 1; step_i < k_draft; ++step_i) {
                int32_t ub_idx = (step_i - 1) * MAX_SEQS + s;
                tailPosBuf.SetValue(ub_idx, 1);
                tailSmBuf.SetValue(ub_idx, -1);
            }
        }
    }

    for (int32_t r = total_tokens; r < p_rows_b; ++r) {
        mtpTokBuf.SetValue(r, 0);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

    AscendC::DataCopyExtParams cpSeq32{1, static_cast<uint32_t>(p_seq_b * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpSeq64{1, static_cast<uint32_t>(p_seq_b * 8), 0, 0, 0};
    AscendC::DataCopyPad(mtpTokG[0], mtpTokBuf, cpRow64);
    AscendC::DataCopyPad(mtpReqG[0], mtpReqBuf, cpSeq32);
    AscendC::DataCopyPad(mtpTailReqG[0], mtpReqBuf, cpSeq32);
    AscendC::DataCopyPad(mtpLastRowG[0], mtpLastRowBuf, cpSeq64);

    for (int32_t step_i = 1; step_i < k_draft; ++step_i) {
        int32_t ub_row_off = (step_i - 1) * MAX_SEQS;
        int64_t gm_row_off = static_cast<int64_t>(step_i - 1) * tail_stride;
        AscendC::DataCopyPad(mtpTailPosG[gm_row_off], tailPosBuf[ub_row_off], cpSeq32);
        AscendC::DataCopyPad(mtpTailSmG[gm_row_off], tailSmBuf[ub_row_off], cpSeq64);
    }
}

// ============================================================================
// Single-Core Contiguous D2H Output Pack (eliminates 3 D2H copies + 122us 2D strided draft DMA)
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_pack_step_outputs(
    GM_ADDR out_tokens_gm,
    GM_ADDR out_logprobs_gm,
    GM_ADDR draft_tokens_gm,
    GM_ADDR packed_out_gm,
    int32_t num_out,
    int32_t num_seqs,
    int32_t k_draft,
    int32_t draft_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_ROWS = 1024;
    constexpr int32_t MAX_SEQS = 128;
    constexpr int32_t MAX_K = 7;

    const int32_t bid = AscendC::GetBlockIdx();
    if (bid != 0 || num_out <= 0 || num_out > MAX_ROWS || num_seqs <= 0 || num_seqs > MAX_SEQS ||
        k_draft <= 0 || k_draft > MAX_K || draft_stride < num_seqs) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 36 * 1024);
    uint32_t off = 0;
    auto tokInBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS * 2, off);
    auto lpInBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS * 2, off);
    auto drRowBuf = Q4UbAlloc<int32_t>(ub, MAX_SEQS, off);
    auto packBuf = Q4UbAlloc<int32_t>(ub, MAX_ROWS * 2 + MAX_K * MAX_SEQS, off);

    AscendC::GlobalTensor<int32_t> tokG, lpG, drG, packG;
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tokens_gm));
    lpG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_logprobs_gm));
    drG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(draft_tokens_gm));
    packG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packed_out_gm));

    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpIn2{1, static_cast<uint32_t>(num_out * 2 * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cpDrRow{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};

    AscendC::DataCopyPad(tokInBuf, tokG[0], cpIn2, pad32);
    AscendC::DataCopyPad(lpInBuf, lpG[0], cpIn2, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

    for (int32_t i = 0; i < num_out; ++i) {
        packBuf.SetValue(i, tokInBuf.GetValue(i * 2));
        packBuf.SetValue(num_out + i, lpInBuf.GetValue(i * 2));
    }

    int32_t base = 2 * num_out;
    for (int32_t step_i = 0; step_i < k_draft; ++step_i) {
        AscendC::DataCopyPad(drRowBuf, drG[static_cast<int64_t>(step_i) * draft_stride], cpDrRow, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        for (int32_t s = 0; s < num_seqs; ++s) {
            packBuf.SetValue(base + step_i * num_seqs + s, drRowBuf.GetValue(s));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

    const int32_t total_out = base + k_draft * num_seqs;
    AscendC::DataCopyExtParams cpPackOut{1, static_cast<uint32_t>(total_out * 4), 0, 0, 0};
    AscendC::DataCopyPad(packG[0], packBuf, cpPackOut);
}

// ============================================================================
// Fused MoE Token Unpermute + Shared Expert Gated Add + Optional Tail Zero-Pad
// Replaces cat(dn, zero_row) + where + index_select + bmm/fp32-reduce +
// (routed + shared_partial * shared_gate) + sp_ag_buf copy/zero with 1 launch.
// Skips remote-expert `-1` sentinels completely (75% of slots at EP=4).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_moe_unpermute_add_shared(
    GM_ADDR dn_gm,
    GM_ADDR row_idx_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR shared_partial_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR out_gm,
    int32_t num_tokens,
    int32_t rows_pad,
    int32_t dn_rows,
    int32_t top_k,
    int32_t hidden,
    int32_t tile_cols)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_TOPK = 64;
    if (num_tokens <= 0 || rows_pad < num_tokens || hidden <= 0 || tile_cols <= 0 ||
        (hidden % tile_cols) != 0 || tile_cols > 2048 || top_k <= 0 || top_k > MAX_TOPK) {
        return;
    }

    const int32_t bid = AscendC::GetBlockIdx();
    const int32_t nblocks = AscendC::GetBlockNum();
    const int32_t n_col_tiles = hidden / tile_cols;
    const int32_t total_tasks = rows_pad * n_col_tiles;
    if (bid >= total_tasks) {
        return;
    }

    const bool has_shared = (shared_partial_gm != nullptr);
    const bool has_sg = (has_shared && shared_gate_gm != nullptr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 40 * 1024);
    uint32_t off = 0;
    auto accFp32 = Q4UbAlloc<float>(ub, tile_cols, off);
    auto tmpFp32 = Q4UbAlloc<float>(ub, tile_cols, off);
    auto dnBf16_0 = Q4UbAlloc<bfloat16_t>(ub, tile_cols, off);
    auto dnBf16_1 = Q4UbAlloc<bfloat16_t>(ub, tile_cols, off);
    auto shBf16 = Q4UbAlloc<bfloat16_t>(ub, tile_cols, off);
    auto outBf16 = Q4UbAlloc<bfloat16_t>(ub, tile_cols, off);
    auto idxBuf = Q4UbAlloc<int32_t>(ub, MAX_TOPK, off);
    auto wBuf = Q4UbAlloc<float>(ub, MAX_TOPK, off);
    auto sgBf16 = Q4UbAlloc<bfloat16_t>(ub, 16, off);
    auto sgFp32 = Q4UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> dnG, shG, sgG, outG;
    AscendC::GlobalTensor<int32_t> idxG;
    AscendC::GlobalTensor<float> wG;
    dnG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dn_gm));
    idxG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_idx_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    if (has_shared) {
        shG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_partial_gm));
    }
    if (has_sg) {
        sgG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_gm));
    }

    AscendC::DataCopyExtParams idxCp{1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};
    AscendC::DataCopyExtParams wCp{1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};
    AscendC::DataCopyExtParams sgCp{1, 2u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    int32_t valid_idx[MAX_TOPK];
    float valid_w[MAX_TOPK];

    for (int32_t task = bid; task < total_tasks; task += nblocks) {
        const int32_t r = task / n_col_tiles;
        const int32_t col0 = (task - r * n_col_tiles) * tile_cols;
        const int64_t out_off = static_cast<int64_t>(r) * hidden + col0;

        if (r >= num_tokens) {
            AscendC::Duplicate(accFp32, 0.0f, tile_cols);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, tile_cols);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outG[out_off], outBf16, tile_cols);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        const int64_t meta_off = static_cast<int64_t>(r) * top_k;
        AscendC::DataCopyPad(idxBuf, idxG[meta_off], idxCp, pad32);
        AscendC::DataCopyPad(wBuf, wG[meta_off], wCp, padF32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        if (has_shared) {
            AscendC::DataCopy(shBf16, shG[out_off], tile_cols);
            if (has_sg) {
                AscendC::DataCopyPad(sgBf16, sgG[r], sgCp, padBf16);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        int32_t n_valid = 0;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t idx = idxBuf.GetValue(k);
            if (idx >= 0 && idx < dn_rows) {
                valid_idx[n_valid] = idx;
                valid_w[n_valid] = wBuf.GetValue(k);
                ++n_valid;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        // Prefetch up to 2 valid routed expert rows while PIPE_V initializes shared expert.
        if (n_valid > 0) {
            AscendC::DataCopy(
                dnBf16_0,
                dnG[static_cast<int64_t>(valid_idx[0]) * hidden + col0],
                tile_cols);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (n_valid > 1) {
            AscendC::DataCopy(
                dnBf16_1,
                dnG[static_cast<int64_t>(valid_idx[1]) * hidden + col0],
                tile_cols);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        }

        if (has_shared) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if (has_sg) {
                AscendC::Cast(sgFp32, sgBf16, AscendC::RoundMode::CAST_NONE, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::Cast(accFp32, shBf16, AscendC::RoundMode::CAST_NONE, tile_cols);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float sg_val = sgFp32.GetValue(0);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(accFp32, accFp32, sg_val, tile_cols);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Cast(accFp32, shBf16, AscendC::RoundMode::CAST_NONE, tile_cols);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            AscendC::Duplicate(accFp32, 0.0f, tile_cols);
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (int32_t j = 0; j < n_valid; ++j) {
            if ((j & 1) == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Cast(tmpFp32, dnBf16_0, AscendC::RoundMode::CAST_NONE, tile_cols);
                if (j + 2 < n_valid) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(
                        dnBf16_0,
                        dnG[static_cast<int64_t>(valid_idx[j + 2]) * hidden + col0],
                        tile_cols);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                }
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::Cast(tmpFp32, dnBf16_1, AscendC::RoundMode::CAST_NONE, tile_cols);
                if (j + 2 < n_valid) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::DataCopy(
                        dnBf16_1,
                        dnG[static_cast<int64_t>(valid_idx[j + 2]) * hidden + col0],
                        tile_cols);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Axpy(accFp32, tmpFp32, valid_w[j], tile_cols);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, tile_cols);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[out_off], outBf16, tile_cols);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 24. Exact-Length Double-Buffered Contiguous KV Gather + Optional Mask
//     Replaces 2x full-capacity torch.index_select per QSA layer with 1 fused
//     AIV launch copying only 0..ceil((pos+1)/16) pages per sequence across all
//     AIV cores, and optionally emits a 32B-aligned bool atten_mask ([B, S_cap])
//     for zero-host-sync masked Contiguous-KV FIA (e.g., fused MTP-3 graphs).
// ============================================================================
extern "C" __global__ __aicore__ void qwen4_qsa_gather_contig_kv(
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    GM_ADDR block_table_gm,
    GM_ADDR positions_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    GM_ADDR mask_out_gm,
    int32_t num_seqs,
    int32_t bt_stride,
    int32_t max_contig_pages,
    int32_t num_kv_pages,
    int32_t row_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t MAX_SEQS = 256;
    constexpr int32_t MAX_POS_LOAD = 2048;
    constexpr int32_t MAX_PAGES_CAP = 256;
    constexpr int32_t MAX_MASK_U16 = 2048;
    constexpr int32_t PAGE_ELEMS = Q4_PAGE_TOK * Q4_QSA_D;

    if (num_seqs <= 0 || num_seqs > MAX_SEQS || bt_stride <= 0 || max_contig_pages <= 0 ||
        max_contig_pages > MAX_PAGES_CAP || num_kv_pages <= 0 || row_stride <= 0) {
        return;
    }

    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= nblocks || nblocks <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 52 * 1024);
    uint32_t off = 0;
    auto kBuf0 = Q4UbAlloc<bfloat16_t>(ub, PAGE_ELEMS, off);
    auto vBuf0 = Q4UbAlloc<bfloat16_t>(ub, PAGE_ELEMS, off);
    auto kBuf1 = Q4UbAlloc<bfloat16_t>(ub, PAGE_ELEMS, off);
    auto vBuf1 = Q4UbAlloc<bfloat16_t>(ub, PAGE_ELEMS, off);
    auto posBuf = Q4UbAlloc<int32_t>(ub, MAX_POS_LOAD, off);
    auto btCache = Q4UbAlloc<int32_t>(ub, MAX_PAGES_CAP, off);
    auto maskU16 = Q4UbAlloc<uint16_t>(ub, MAX_MASK_U16, off);

    AscendC::GlobalTensor<bfloat16_t> kcG, vcG, koG, voG;
    AscendC::GlobalTensor<int32_t> btG, posG;
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));
    koG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_out_gm));
    voG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_out_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));

    const int32_t max_contig_kv = max_contig_pages * Q4_PAGE_TOK;
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    int32_t kv_lens[MAX_SEQS];
    int32_t cum_pages[MAX_SEQS + 1];
    cum_pages[0] = 0;

    const int32_t pos_elems = num_seqs * row_stride;
    if (pos_elems <= MAX_POS_LOAD) {
        AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(pos_elems * 4), 0, 0, 0};
        AscendC::DataCopyPad(posBuf, posG[0], cpPos, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        for (int32_t s = 0; s < num_seqs; ++s) {
            int32_t pos = posBuf.GetValue(s * row_stride + row_stride - 1);
            int32_t kv = pos + 1;
            if (kv < 1) kv = 1;
            if (kv > max_contig_kv) kv = max_contig_kv;
            kv_lens[s] = kv;
            int32_t np = (kv + Q4_PAGE_TOK - 1) / Q4_PAGE_TOK;
            if (np > max_contig_pages) np = max_contig_pages;
            if (np > bt_stride) np = bt_stride;
            cum_pages[s + 1] = cum_pages[s] + np;
        }
    } else {
        AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
        for (int32_t s = 0; s < num_seqs; ++s) {
            AscendC::DataCopyPad(
                posBuf, posG[static_cast<int64_t>(s) * row_stride + row_stride - 1], cp1i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t pos = posBuf.GetValue(0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            int32_t kv = pos + 1;
            if (kv < 1) kv = 1;
            if (kv > max_contig_kv) kv = max_contig_kv;
            kv_lens[s] = kv;
            int32_t np = (kv + Q4_PAGE_TOK - 1) / Q4_PAGE_TOK;
            if (np > max_contig_pages) np = max_contig_pages;
            if (np > bt_stride) np = bt_stride;
            cum_pages[s + 1] = cum_pages[s] + np;
        }
    }

    if (mask_out_gm != nullptr && (max_contig_kv & 31) == 0 && (max_contig_kv >> 1) <= MAX_MASK_U16) {
        AscendC::GlobalTensor<uint16_t> maskG;
        maskG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(mask_out_gm));
        const int32_t mask_u16_len = max_contig_kv >> 1;
        for (int32_t s = bid; s < num_seqs; s += nblocks) {
            int32_t kv = kv_lens[s];
            int32_t full_u16 = kv >> 1;
            AscendC::Duplicate<uint16_t>(maskU16, static_cast<uint16_t>(0x0101u), mask_u16_len);
            if (full_u16 > 0) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Duplicate<uint16_t>(maskU16, static_cast<uint16_t>(0x0000u), full_u16);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            if ((kv & 1) != 0 && full_u16 < mask_u16_len) {
                maskU16.SetValue(full_u16, static_cast<uint16_t>(0x0100u));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(
                maskG[static_cast<int64_t>(s) * mask_u16_len], maskU16, mask_u16_len);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }
    }

    int32_t total_pages = cum_pages[num_seqs];
    if (total_pages <= 0) return;

    int32_t per = (total_pages + nblocks - 1) / nblocks;
    int32_t t_beg = bid * per;
    int32_t t_end = t_beg + per;
    if (t_end > total_pages) t_end = total_pages;
    int32_t count = t_end - t_beg;
    if (count <= 0) return;

    int32_t cur_s = 0;
    while (cur_s + 1 < num_seqs && cum_pages[cur_s + 1] <= t_beg) {
        ++cur_s;
    }
    int32_t cur_p = t_beg - cum_pages[cur_s];
    int32_t cur_np = cum_pages[cur_s + 1] - cum_pages[cur_s];

    AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(cur_np * 4), 0, 0, 0};
    AscendC::DataCopyPad(btCache, btG[static_cast<int64_t>(cur_s) * bt_stride], cpBt, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

    for (int32_t idx = 0; idx < count; ++idx) {
        if (cur_p >= cur_np) {
            ++cur_s;
            while (cur_s + 1 < num_seqs && cum_pages[cur_s + 1] == cum_pages[cur_s]) {
                ++cur_s;
            }
            cur_p = 0;
            cur_np = cum_pages[cur_s + 1] - cum_pages[cur_s];
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::DataCopyExtParams cpBtN{1, static_cast<uint32_t>(cur_np * 4), 0, 0, 0};
            AscendC::DataCopyPad(
                btCache, btG[static_cast<int64_t>(cur_s) * bt_stride], cpBtN, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        }

        int32_t phys = btCache.GetValue(cur_p);
        if (phys < 0) phys = 0;
        if (phys >= num_kv_pages) phys = num_kv_pages - 1;
        int64_t src_off = static_cast<int64_t>(phys) * PAGE_ELEMS;
        int64_t dst_off =
            (static_cast<int64_t>(cur_s) * max_contig_pages + cur_p) * PAGE_ELEMS;
        ++cur_p;

        if ((idx & 1) == 0) {
            if (idx >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            AscendC::DataCopy(kBuf0, kcG[src_off], PAGE_ELEMS);
            AscendC::DataCopy(vBuf0, vcG[src_off], PAGE_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(koG[dst_off], kBuf0, PAGE_ELEMS);
            AscendC::DataCopy(voG[dst_off], vBuf0, PAGE_ELEMS);
            if (idx + 2 < count) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        } else {
            if (idx >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
            AscendC::DataCopy(kBuf1, kcG[src_off], PAGE_ELEMS);
            AscendC::DataCopy(vBuf1, vcG[src_off], PAGE_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::DataCopy(koG[dst_off], kBuf1, PAGE_ELEMS);
            AscendC::DataCopy(voG[dst_off], vBuf1, PAGE_ELEMS);
            if (idx + 2 < count) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
    }
}
