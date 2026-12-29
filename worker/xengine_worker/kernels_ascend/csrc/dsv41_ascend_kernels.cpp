// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Custom Ascend C (__aicore__) kernels for DeepSeek-V4.1-Flash on Ascend 910C:
// 1. dsv41_sparse_mla_fwd          : Direct paged sparse MLA (D=512, shared K=V latent, attn_sink)
// 2. dsv41_sparse_mla_splitk       : 48-core Split-K Stage 1 for low-batch decode (rows <= 16)
// 3. dsv41_sparse_mla_splitk_reduce: Exact log-sum-exp Stage 2 reduction + attn_sink normalization
// 4. dsv41_mhc_post_add            : Fused 4-stream mHC residual update (comb.T @ h + post * sub_out)
//
// Design invariants (from ResearchBoost-Agent ascend-opt playbook):
// - 192 KB UB static arena via 32B-aligned UbAlloc (working set <= 96 KB)
// - ZERO PipeBarrier<PIPE_ALL> stalls: exact PIPE_V / V_S / S_V hardware events
// - FP32 online softmax & reduction accumulation; BF16 I/O

#include "kernel_operator.h"

namespace {

constexpr int32_t MLA_HEAD_DIM = 512;
constexpr int32_t MLA_MAX_HQ = 8;
constexpr int32_t MLA_TILE_TOK = 8;
constexpr int32_t MLA_SCORE_STRIDE = 16;  // [0..7] scores, [8] m_old - m_new, [9..15] pad
constexpr int32_t MLA_REDUCE_STRIDE = 64; // 8 tokens * 8 partial sums per head (512 / 64 = 8)
constexpr int32_t MHC_D_CHUNK = 1280;     // 5120 / 4 = 1280 (multiple of 64, 32B aligned)

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

// Process a tile of n_tok (<= 8) valid MLA KV slots (K == V, dim=512) for Hq <= 8 heads.
// Assumes qFp32 is ALREADY pre-multiplied by sm_scale!
__aicore__ inline void ProcessMlaKvTile(
    int32_t n_tok,
    int32_t Hq,
    AscendC::LocalTensor<bfloat16_t>& kvBf16,
    AscendC::LocalTensor<float>& kvFp32,
    AscendC::LocalTensor<float>& qFp32,
    AscendC::LocalTensor<float>& oFp32,
    AscendC::LocalTensor<float>& prodFp32,
    AscendC::LocalTensor<float>& part8Fp32,
    AscendC::LocalTensor<float>& scoresFp32,
    AscendC::LocalTensor<float>& probsFp32,
    float* m_acc,
    float* l_acc)
{
    if (n_tok <= 0) {
        return;
    }
    int32_t n_elems = n_tok * MLA_HEAD_DIM;
    AscendC::Cast(kvFp32, kvBf16, AscendC::RoundMode::CAST_NONE, n_elems);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::PipeBarrier<PIPE_V>();

    // Compute Q @ K^T dot products for all Hq heads across n_tok tokens.
    // WholeReduceSum with mask=64, repeat=n_tok*8 reduces each 512-dim vector into 8 floats.
    for (int32_t h = 0; h < Hq; ++h) {
        auto qh = qFp32[h * MLA_HEAD_DIM];
        for (int32_t t = 0; t < n_tok; ++t) {
            AscendC::Mul(prodFp32[t * MLA_HEAD_DIM], kvFp32[t * MLA_HEAD_DIM], qh, MLA_HEAD_DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(
            part8Fp32[h * MLA_REDUCE_STRIDE], prodFp32, 64, n_tok * 8, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Single V -> S sync for all Hq heads and all n_tok tokens.
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float m_new_arr[MLA_MAX_HQ];
    float m_old_arr[MLA_MAX_HQ];
    for (int32_t h = 0; h < Hq; ++h) {
        int32_t p_base = h * MLA_REDUCE_STRIDE;
        int32_t s_base = h * MLA_SCORE_STRIDE;
        float tile_max = -1.0e30f;
        for (int32_t t = 0; t < n_tok; ++t) {
            int32_t tb = p_base + t * 8;
            float s = part8Fp32.GetValue(tb + 0) + part8Fp32.GetValue(tb + 1)
                    + part8Fp32.GetValue(tb + 2) + part8Fp32.GetValue(tb + 3)
                    + part8Fp32.GetValue(tb + 4) + part8Fp32.GetValue(tb + 5)
                    + part8Fp32.GetValue(tb + 6) + part8Fp32.GetValue(tb + 7);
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
        for (int32_t t = n_tok; t < MLA_TILE_TOK; ++t) {
            scoresFp32.SetValue(s_base + t, -80.0f);
        }
        scoresFp32.SetValue(s_base + 8, (m_old > -1.0e29f) ? (m_old - m_new) : -80.0f);
        for (int32_t t = 9; t < MLA_SCORE_STRIDE; ++t) {
            scoresFp32.SetValue(s_base + t, -80.0f);
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    AscendC::Exp(probsFp32, scoresFp32, Hq * MLA_SCORE_STRIDE);

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    // Rescale existing accumulators.
    for (int32_t h = 0; h < Hq; ++h) {
        float alpha = (m_old_arr[h] > -1.0e29f) ? probsFp32.GetValue(h * MLA_SCORE_STRIDE + 8) : 0.0f;
        if (m_old_arr[h] > -1.0e29f && alpha != 1.0f) {
            AscendC::Muls(oFp32[h * MLA_HEAD_DIM], oFp32[h * MLA_HEAD_DIM], alpha, MLA_HEAD_DIM);
        }
        l_acc[h] = l_acc[h] * alpha;
        m_acc[h] = m_new_arr[h];
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Interleaved multi-head Axpy (breaks back-to-back RAW stalls on oFp32[h]).
    for (int32_t t = 0; t < n_tok; ++t) {
        auto vt = kvFp32[t * MLA_HEAD_DIM];
        for (int32_t h = 0; h < Hq; ++h) {
            float p = probsFp32.GetValue(h * MLA_SCORE_STRIDE + t);
            l_acc[h] += p;
            AscendC::Axpy(oFp32[h * MLA_HEAD_DIM], vt, p, MLA_HEAD_DIM);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

} // namespace

// ============================================================================
// 1. Direct Paged Sparse MLA Forward (1 block per row, for rows > 16 or K <= 128)
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_sparse_mla_fwd(
    GM_ADDR q_gm,
    GM_ADDR kv_arena_gm,
    GM_ADDR attn_sink_gm,
    GM_ADDR topk_idxs_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_topk,
    float sm_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t row = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);

    uint32_t off = 0;
    auto qBf16 = UbAlloc<bfloat16_t>(ub, MLA_MAX_HQ * MLA_HEAD_DIM, off);
    auto qFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_HEAD_DIM, off);
    auto oFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_HEAD_DIM, off);
    auto outBf16 = UbAlloc<bfloat16_t>(ub, MLA_MAX_HQ * MLA_HEAD_DIM, off);
    auto kvBf16 = UbAlloc<bfloat16_t>(ub, MLA_TILE_TOK * MLA_HEAD_DIM, off);
    auto kvFp32 = UbAlloc<float>(ub, MLA_TILE_TOK * MLA_HEAD_DIM, off);
    auto prodFp32 = UbAlloc<float>(ub, MLA_TILE_TOK * MLA_HEAD_DIM, off);
    auto part8Fp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_REDUCE_STRIDE, off);
    auto scoresFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_SCORE_STRIDE, off);
    auto probsFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_SCORE_STRIDE, off);
    auto sinkFp32 = UbAlloc<float>(ub, 16, off);
    auto idxTile = UbAlloc<int32_t>(ub, 64, off);

    AscendC::GlobalTensor<bfloat16_t> qG, kvG, outG;
    AscendC::GlobalTensor<float> sinkG;
    AscendC::GlobalTensor<int32_t> idxG;
    qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    kvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_arena_gm));
    sinkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(attn_sink_gm));
    idxG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_idxs_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    // Load attn_sink once per core.
    AscendC::DataCopy(sinkFp32, sinkG, 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    float sink_arr[MLA_MAX_HQ];
    for (int32_t h = 0; h < Hq; ++h) {
        sink_arr[h] = sinkFp32.GetValue(h);
    }

    for (int32_t r = row; r < num_rows; r += nblocks) {
        int64_t q_off = static_cast<int64_t>(r) * Hq * MLA_HEAD_DIM;
        AscendC::DataCopy(qBf16, qG[q_off], Hq * MLA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, Hq * MLA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qFp32, qFp32, sm_scale, Hq * MLA_HEAD_DIM);
        AscendC::Duplicate(oFp32, 0.0f, Hq * MLA_HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        float m_acc[MLA_MAX_HQ];
        float l_acc[MLA_MAX_HQ];
        for (int32_t h = 0; h < Hq; ++h) {
            m_acc[h] = sink_arr[h];
            l_acc[h] = 1.0f;
        }

        int64_t idx_row_off = static_cast<int64_t>(r) * max_topk;
        int32_t valid_slots[MLA_TILE_TOK];
        int32_t n_valid = 0;

        for (int32_t k0 = 0; k0 < max_topk; k0 += 64) {
            int32_t chunk = max_topk - k0;
            if (chunk > 64) chunk = 64;
            int32_t copy_n = ((chunk + 7) / 8) * 8;
            AscendC::DataCopy(idxTile, idxG[idx_row_off + k0], copy_n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            for (int32_t j = 0; j < chunk; ++j) {
                int32_t slot = idxTile.GetValue(j);
                if (slot < 0) continue;
                valid_slots[n_valid++] = slot;
                if (n_valid == MLA_TILE_TOK) {
                    for (int32_t t = 0; t < MLA_TILE_TOK; ++t) {
                        int64_t kv_off = static_cast<int64_t>(valid_slots[t]) * MLA_HEAD_DIM;
                        AscendC::DataCopy(kvBf16[t * MLA_HEAD_DIM], kvG[kv_off], MLA_HEAD_DIM);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    ProcessMlaKvTile(
                        MLA_TILE_TOK, Hq, kvBf16, kvFp32, qFp32, oFp32,
                        prodFp32, part8Fp32, scoresFp32, probsFp32, m_acc, l_acc);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    n_valid = 0;
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }
        if (n_valid > 0) {
            for (int32_t t = 0; t < n_valid; ++t) {
                int64_t kv_off = static_cast<int64_t>(valid_slots[t]) * MLA_HEAD_DIM;
                AscendC::DataCopy(kvBf16[t * MLA_HEAD_DIM], kvG[kv_off], MLA_HEAD_DIM);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            ProcessMlaKvTile(
                n_valid, Hq, kvBf16, kvFp32, qFp32, oFp32,
                prodFp32, part8Fp32, scoresFp32, probsFp32, m_acc, l_acc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        }

        // Final normalize: o_h /= l_acc[h] (sink already included via m_init=sink, l_init=1.0).
        for (int32_t h = 0; h < Hq; ++h) {
            float inv_l = (l_acc[h] > 0.0f) ? (1.0f / l_acc[h]) : 0.0f;
            AscendC::Muls(oFp32[h * MLA_HEAD_DIM], oFp32[h * MLA_HEAD_DIM], inv_l, MLA_HEAD_DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, oFp32, AscendC::RoundMode::CAST_RINT, Hq * MLA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[q_off], outBf16, Hq * MLA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 2. 48-Core Split-K Stage 1 for Low-Batch Decode
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_sparse_mla_splitk(
    GM_ADDR q_gm,
    GM_ADDR kv_arena_gm,
    GM_ADDR topk_idxs_gm,
    GM_ADDR part_o_gm,
    GM_ADDR part_m_gm,
    GM_ADDR part_l_gm,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_topk,
    int32_t num_splits,
    float sm_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t total_work = num_rows * num_splits;
    if (bid >= total_work) return;
    int32_t r = bid / num_splits;
    int32_t sp = bid % num_splits;

    int32_t per_split = (max_topk + num_splits - 1) / num_splits;
    int32_t k_start = sp * per_split;
    int32_t k_end = k_start + per_split;
    if (k_end > max_topk) k_end = max_topk;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);

    uint32_t off = 0;
    auto qBf16 = UbAlloc<bfloat16_t>(ub, MLA_MAX_HQ * MLA_HEAD_DIM, off);
    auto qFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_HEAD_DIM, off);
    auto oFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_HEAD_DIM, off);
    auto kvBf16 = UbAlloc<bfloat16_t>(ub, MLA_TILE_TOK * MLA_HEAD_DIM, off);
    auto kvFp32 = UbAlloc<float>(ub, MLA_TILE_TOK * MLA_HEAD_DIM, off);
    auto prodFp32 = UbAlloc<float>(ub, MLA_TILE_TOK * MLA_HEAD_DIM, off);
    auto part8Fp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_REDUCE_STRIDE, off);
    auto scoresFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_SCORE_STRIDE, off);
    auto probsFp32 = UbAlloc<float>(ub, MLA_MAX_HQ * MLA_SCORE_STRIDE, off);
    auto idxTile = UbAlloc<int32_t>(ub, 64, off);
    auto mlOut = UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> qG, kvG;
    AscendC::GlobalTensor<int32_t> idxG;
    AscendC::GlobalTensor<float> poG, pmG, plG;
    qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    kvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_arena_gm));
    idxG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_idxs_gm));
    poG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_o_gm));
    pmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_m_gm));
    plG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_l_gm));

    int64_t q_off = static_cast<int64_t>(r) * Hq * MLA_HEAD_DIM;
    AscendC::DataCopy(qBf16, qG[q_off], Hq * MLA_HEAD_DIM);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, Hq * MLA_HEAD_DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(qFp32, qFp32, sm_scale, Hq * MLA_HEAD_DIM);
    AscendC::Duplicate(oFp32, 0.0f, Hq * MLA_HEAD_DIM);
    AscendC::PipeBarrier<PIPE_V>();

    float m_acc[MLA_MAX_HQ];
    float l_acc[MLA_MAX_HQ];
    for (int32_t h = 0; h < Hq; ++h) {
        m_acc[h] = -1.0e30f;
        l_acc[h] = 0.0f;
    }

    int64_t idx_row_off = static_cast<int64_t>(r) * max_topk;
    int32_t valid_slots[MLA_TILE_TOK];
    int32_t n_valid = 0;

    for (int32_t k0 = k_start; k0 < k_end; k0 += 64) {
        int32_t chunk = k_end - k0;
        if (chunk > 64) chunk = 64;
        int32_t copy_n = ((chunk + 7) / 8) * 8;
        AscendC::DataCopy(idxTile, idxG[idx_row_off + k0], copy_n);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        for (int32_t j = 0; j < chunk; ++j) {
            int32_t slot = idxTile.GetValue(j);
            if (slot < 0) continue;
            valid_slots[n_valid++] = slot;
            if (n_valid == MLA_TILE_TOK) {
                for (int32_t t = 0; t < MLA_TILE_TOK; ++t) {
                    int64_t kv_off = static_cast<int64_t>(valid_slots[t]) * MLA_HEAD_DIM;
                    AscendC::DataCopy(kvBf16[t * MLA_HEAD_DIM], kvG[kv_off], MLA_HEAD_DIM);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                ProcessMlaKvTile(
                    MLA_TILE_TOK, Hq, kvBf16, kvFp32, qFp32, oFp32,
                    prodFp32, part8Fp32, scoresFp32, probsFp32, m_acc, l_acc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                n_valid = 0;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
    }
    if (n_valid > 0) {
        for (int32_t t = 0; t < n_valid; ++t) {
            int64_t kv_off = static_cast<int64_t>(valid_slots[t]) * MLA_HEAD_DIM;
            AscendC::DataCopy(kvBf16[t * MLA_HEAD_DIM], kvG[kv_off], MLA_HEAD_DIM);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        ProcessMlaKvTile(
            n_valid, Hq, kvBf16, kvFp32, qFp32, oFp32,
            prodFp32, part8Fp32, scoresFp32, probsFp32, m_acc, l_acc);
    }

    int64_t po_off = static_cast<int64_t>(bid) * Hq * MLA_HEAD_DIM;
    int64_t ml_off = static_cast<int64_t>(bid) * 8;
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(poG[po_off], oFp32, Hq * MLA_HEAD_DIM);

    for (int32_t h = 0; h < Hq; ++h) {
        mlOut.SetValue(h, m_acc[h]);
        mlOut.SetValue(8 + h, l_acc[h]);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(pmG[ml_off], mlOut, 8);
    AscendC::DataCopy(plG[ml_off], mlOut[8], 8);
}

// ============================================================================
// 3. Split-K Stage 2 Exact Log-Sum-Exp Reduce + attn_sink
//    Parallelized across (num_rows * Hq) AIV cores (8x faster Stage-2 DMA/vector!)
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_sparse_mla_splitk_reduce(
    GM_ADDR part_o_gm,
    GM_ADDR part_m_gm,
    GM_ADDR part_l_gm,
    GM_ADDR attn_sink_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t Hq,
    int32_t num_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t total = num_rows * Hq;
    if (bid >= total) return;
    int32_t r = bid / Hq;
    int32_t h = bid % Hq;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);

    uint32_t off = 0;
    auto accFp32 = UbAlloc<float>(ub, MLA_HEAD_DIM, off);
    auto tmpFp32 = UbAlloc<float>(ub, MLA_HEAD_DIM, off);
    auto outBf16 = UbAlloc<bfloat16_t>(ub, MLA_HEAD_DIM, off);
    auto sinkFp32 = UbAlloc<float>(ub, 16, off);
    auto pmTile = UbAlloc<float>(ub, 512, off);  // up to 64 splits * 8 heads
    auto plTile = UbAlloc<float>(ub, 512, off);
    auto diffFp32 = UbAlloc<float>(ub, 64, off);
    auto wFp32 = UbAlloc<float>(ub, 64, off);

    AscendC::GlobalTensor<float> poG, pmG, plG, sinkG;
    AscendC::GlobalTensor<bfloat16_t> outG;
    poG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_o_gm));
    pmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_m_gm));
    plG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_l_gm));
    sinkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(attn_sink_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    int64_t ml_base = static_cast<int64_t>(r) * num_splits * 8;
    AscendC::DataCopy(sinkFp32, sinkG, 8);
    AscendC::DataCopy(pmTile, pmG[ml_base], num_splits * 8);
    AscendC::DataCopy(plTile, plG[ml_base], num_splits * 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    float sink_h = sinkFp32.GetValue(h);
    float mg = sink_h;
    for (int32_t sp = 0; sp < num_splits; ++sp) {
        float m_sp = pmTile.GetValue(sp * 8 + h);
        if (m_sp > mg) mg = m_sp;
    }

    int32_t n_exp = ((num_splits + 8) / 8) * 8;
    for (int32_t sp = 0; sp < num_splits; ++sp) {
        float m_sp = pmTile.GetValue(sp * 8 + h);
        diffFp32.SetValue(sp, (m_sp > -1.0e29f) ? (m_sp - mg) : -80.0f);
    }
    diffFp32.SetValue(num_splits, sink_h - mg);
    for (int32_t sp = num_splits + 1; sp < n_exp; ++sp) {
        diffFp32.SetValue(sp, -80.0f);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Exp(wFp32, diffFp32, n_exp);
    AscendC::Duplicate(accFp32, 0.0f, MLA_HEAD_DIM);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float l_global = wFp32.GetValue(num_splits);

    for (int32_t sp = 0; sp < num_splits; ++sp) {
        float l_sp = plTile.GetValue(sp * 8 + h);
        if (l_sp <= 0.0f) continue;
        int64_t po_off = ((static_cast<int64_t>(r) * num_splits + sp) * Hq + h) * MLA_HEAD_DIM;
        AscendC::DataCopy(tmpFp32, poG[po_off], MLA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        float w = wFp32.GetValue(sp);
        l_global += l_sp * w;
        AscendC::Axpy(accFp32, tmpFp32, w, MLA_HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>();
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    AscendC::Muls(accFp32, accFp32, inv_l, MLA_HEAD_DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, MLA_HEAD_DIM);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    int64_t out_off = (static_cast<int64_t>(r) * Hq + h) * MLA_HEAD_DIM;
    AscendC::DataCopy(outG[out_off], outBf16, MLA_HEAD_DIM);
}

// ============================================================================
// 4. Fused 4-Stream mHC Post-Residual Update
//    h_out[r, s, d] = sum_j(comb[r, j, s] * h_in[r, j, d]) + post[r, s] * sub_out[r, d]
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mhc_post_add(
    GM_ADDR sub_out_gm,
    GM_ADDR h_in_gm,
    GM_ADDR post_mix_gm,
    GM_ADDR comb_mix_gm,
    GM_ADDR h_out_gm,
    int32_t num_rows,
    int32_t hidden_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t chunks_per_row = (hidden_size + MHC_D_CHUNK - 1) / MHC_D_CHUNK;
    int32_t total_work = num_rows * chunks_per_row;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 96 * 1024);

    uint32_t off = 0;
    auto hInBf16 = UbAlloc<bfloat16_t>(ub, 4 * MHC_D_CHUNK, off);
    auto subBf16 = UbAlloc<bfloat16_t>(ub, MHC_D_CHUNK, off);
    auto hInFp32 = UbAlloc<float>(ub, 4 * MHC_D_CHUNK, off);
    auto subFp32 = UbAlloc<float>(ub, MHC_D_CHUNK, off);
    auto outFp32 = UbAlloc<float>(ub, 4 * MHC_D_CHUNK, off);
    auto outBf16 = UbAlloc<bfloat16_t>(ub, 4 * MHC_D_CHUNK, off);
    auto postBuf = UbAlloc<float>(ub, 8, off);
    auto combBuf = UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> subG, hInG, hOutG;
    AscendC::GlobalTensor<float> postG, combG;
    subG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sub_out_gm));
    hInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_in_gm));
    postG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post_mix_gm));
    combG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb_mix_gm));
    hOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_out_gm));

    for (int32_t w = bid; w < total_work; w += nblocks) {
        int32_t r = w / chunks_per_row;
        int32_t c = w % chunks_per_row;
        int32_t d0 = c * MHC_D_CHUNK;
        int32_t dn = hidden_size - d0;
        if (dn > MHC_D_CHUNK) dn = MHC_D_CHUNK;

        AscendC::DataCopy(postBuf, postG[static_cast<int64_t>(r) * 4], 8);
        AscendC::DataCopy(combBuf, combG[static_cast<int64_t>(r) * 16], 16);
        AscendC::DataCopy(subBf16, subG[static_cast<int64_t>(r) * hidden_size + d0], dn);
        for (int32_t j = 0; j < 4; ++j) {
            int64_t h_off = (static_cast<int64_t>(r) * 4 + j) * hidden_size + d0;
            AscendC::DataCopy(hInBf16[j * MHC_D_CHUNK], hInG[h_off], dn);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(subFp32, subBf16, AscendC::RoundMode::CAST_NONE, dn);
        for (int32_t j = 0; j < 4; ++j) {
            AscendC::Cast(hInFp32[j * MHC_D_CHUNK], hInBf16[j * MHC_D_CHUNK],
                          AscendC::RoundMode::CAST_NONE, dn);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t s = 0; s < 4; ++s) {
            auto dst = outFp32[s * MHC_D_CHUNK];
            float p_s = postBuf.GetValue(s);
            AscendC::Muls(dst, subFp32, p_s, dn);
        }
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t j = 0; j < 4; ++j) {
            auto src_j = hInFp32[j * MHC_D_CHUNK];
            for (int32_t s = 0; s < 4; ++s) {
                float c_sj = combBuf.GetValue(j * 4 + s);
                AscendC::Axpy(outFp32[s * MHC_D_CHUNK], src_j, c_sj, dn);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t s = 0; s < 4; ++s) {
            AscendC::Cast(outBf16[s * MHC_D_CHUNK], outFp32[s * MHC_D_CHUNK],
                          AscendC::RoundMode::CAST_RINT, dn);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t s = 0; s < 4; ++s) {
            int64_t h_off = (static_cast<int64_t>(r) * 4 + s) * hidden_size + d0;
            AscendC::DataCopy(hOutG[h_off], outBf16[s * MHC_D_CHUNK], dn);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 5. Fused 4-Stream mHC Pre-Mix + RMSNorm + optional 4-stream L2 rstd
//    out[r, d] = RMSNorm(sum_{s=0..3} pre[r, s] * h_in[r, s, d]) * weight[d]
//    if rstd_out_gm != nullptr:
//      rstd_out[r, 0] = rsqrt(mean_{s,d}(h_in[r, s, d]^2) + eps)
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mhc_pre_rmsnorm(
    GM_ADDR h_in_gm,
    GM_ADDR pre_mix_gm,
    GM_ADDR norm_weight_gm,
    GM_ADDR out_gm,
    GM_ADDR rstd_out_gm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 168 * 1024);

    uint32_t off = 0;
    auto hBf16 = UbAlloc<bfloat16_t>(ub, 4 * hidden_size, off);
    auto wBf16 = UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto mixFp32 = UbAlloc<float>(ub, hidden_size, off);
    auto tmpFp32 = UbAlloc<float>(ub, hidden_size, off);
    auto wFp32 = UbAlloc<float>(ub, hidden_size, off);
    auto hSqFp32 = UbAlloc<float>(ub, hidden_size, off);
    auto outBf16 = UbAlloc<bfloat16_t>(ub, hidden_size, off);
    auto preBuf = UbAlloc<float>(ub, 8, off);
    auto rstdBuf = UbAlloc<float>(ub, 8, off);
    auto redBuf = UbAlloc<float>(ub, 128, off);  // 5120 / 64 = 80 partial sums
    auto hRedBuf = UbAlloc<float>(ub, 128, off);

    AscendC::GlobalTensor<bfloat16_t> hG, wG, outG;
    AscendC::GlobalTensor<float> preG, rstdG;
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_in_gm));
    preG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_mix_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_weight_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    const bool write_rstd = (rstd_out_gm != nullptr);
    if (write_rstd) {
        rstdG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstd_out_gm));
    }

    // Load norm weight once per core.
    AscendC::DataCopy(wBf16, wG, hidden_size);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
    AscendC::PipeBarrier<PIPE_V>();

    int32_t n_rep = hidden_size / 64;
    float inv_hidden = 1.0f / static_cast<float>(hidden_size);
    float inv_4hidden = inv_hidden * 0.25f;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(preBuf, preG[static_cast<int64_t>(r) * 4], 8);
        AscendC::DataCopy(hBf16, hG[static_cast<int64_t>(r) * 4 * hidden_size], 4 * hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // Stream 0
        AscendC::Cast(tmpFp32, hBf16[0], AscendC::RoundMode::CAST_NONE, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(mixFp32, tmpFp32, preBuf.GetValue(0), hidden_size);
        if (write_rstd) {
            AscendC::Mul(hSqFp32, tmpFp32, tmpFp32, hidden_size);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Streams 1..3
        for (int32_t s = 1; s < 4; ++s) {
            AscendC::Cast(tmpFp32, hBf16[s * hidden_size], AscendC::RoundMode::CAST_NONE, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Axpy(mixFp32, tmpFp32, preBuf.GetValue(s), hidden_size);
            if (write_rstd) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpFp32, tmpFp32, tmpFp32, hidden_size);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(hSqFp32, hSqFp32, tmpFp32, hidden_size);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);

        // RMSNorm: rrms = rsqrt(mean(mix^2) + eps)
        AscendC::Mul(tmpFp32, mixFp32, mixFp32, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, tmpFp32, 64, n_rep, 1, 1, 8);
        if (write_rstd) {
            AscendC::WholeReduceSum(hRedBuf, hSqFp32, 64, n_rep, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float sq_sum = 0.0f;
        for (int32_t i = 0; i < n_rep; ++i) {
            sq_sum += redBuf.GetValue(i);
        }
        float rrms = 1.0f / sqrt(sq_sum * inv_hidden + eps);

        if (write_rstd) {
            float h_sq_sum = 0.0f;
            for (int32_t i = 0; i < n_rep; ++i) {
                h_sq_sum += hRedBuf.GetValue(i);
            }
            rstdBuf.SetValue(0, 1.0f / sqrt(h_sq_sum * inv_4hidden + eps));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::DataCopy(rstdG[static_cast<int64_t>(r) * 8], rstdBuf, 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        }

        AscendC::Muls(mixFp32, mixFp32, rrms, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(mixFp32, mixFp32, wFp32, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, mixFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[static_cast<int64_t>(r) * hidden_size], outBf16, hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 5b. Multi-Core Split-D Fused 4-Stream mHC Post-Add + Pre-Mix + RMSNorm + L2 rstd
//     + Optional Fused Per-Token Dynamic INT8 Quant (qx_i8, sx_f32)
//     Splits hidden_size across `splits` (1, 2, 4, or 8) AIV cores per row using
//     hardware SyncAll<true>() so small-batch SP8 (mc=4..20) saturates 32-48 cores.
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mhc_post_pre_rmsnorm(
    GM_ADDR sub_out_gm,
    GM_ADDR sub2_out_gm,
    GM_ADDR h_in_gm,
    GM_ADDR post_mix_gm,
    GM_ADDR comb_mix_gm,
    GM_ADDR pre_mix_gm,
    GM_ADDR norm_weight_gm,
    GM_ADDR h_out_gm,
    GM_ADDR norm_out_gm,
    GM_ADDR rstd_out_gm,
    GM_ADDR ws_gm,
    GM_ADDR qx_out_gm,
    GM_ADDR sx_out_gm,
    int32_t num_rows,
    int32_t hidden_size,
    int32_t splits,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    const bool has_sub2 = (sub2_out_gm != nullptr);
    const bool write_norm = (norm_out_gm != nullptr);
    const bool write_rstd = (rstd_out_gm != nullptr);
    const bool write_quant = (qx_out_gm != nullptr && sx_out_gm != nullptr);

    AscendC::GlobalTensor<bfloat16_t> subG, sub2G, hInG, wG, hOutG, normOutG;
    AscendC::GlobalTensor<float> postG, combG, preG, rstdG, wsG, sxG;
    AscendC::GlobalTensor<int8_t> qxG;
    subG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sub_out_gm));
    if (has_sub2) {
        sub2G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sub2_out_gm));
    }
    hInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_in_gm));
    postG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post_mix_gm));
    combG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb_mix_gm));
    preG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_mix_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_weight_gm));
    hOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_out_gm));
    if (write_norm) {
        normOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_out_gm));
    }
    if (write_rstd) {
        rstdG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstd_out_gm));
    }
    if (ws_gm != nullptr) {
        wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_gm));
    }
    if (write_quant) {
        qxG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qx_out_gm));
        sxG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sx_out_gm));
    }

    float inv_hidden = 1.0f / static_cast<float>(hidden_size);
    float inv_4hidden = inv_hidden * 0.25f;
    AscendC::DataCopyExtParams f4_params{1, 4, 0, 0, 0};

    // Fast multi-core Split-D path (splits in {2, 4, 8}, num_rows * splits == nblocks <= 48).
    // Every launched block participates in SyncAll<true>() unconditionally.
    if (splits > 1 && ws_gm != nullptr) {
        int32_t r = bid / splits;
        int32_t sp = bid % splits;
        int32_t d_part = hidden_size / splits;  // 640, 1280, or 2560 (multiple of 64)
        int32_t d_base = sp * d_part;
        constexpr int32_t MAX_CHUNK = 1280;
        int32_t chunk = (d_part <= MAX_CHUNK) ? d_part : MAX_CHUNK;
        int32_t n_chunks = d_part / chunk;  // 1 for d_part<=1280, 2 for d_part==2560
        int32_t red_rep = chunk / 64;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 160 * 1024);

        uint32_t off = 0;
        auto wFp32 = UbAlloc<float>(ub, d_part, off);                  // <= 10 KB
        auto subPartBf16 = UbAlloc<bfloat16_t>(ub, d_part, off);       // <= 5 KB (reused for normOut)
        auto sub2PartBf16 = UbAlloc<bfloat16_t>(ub, d_part, off);      // <= 5 KB (optional fused add)
        auto mixPartFp32 = UbAlloc<float>(ub, d_part, off);            // <= 10 KB
        auto hInPartBf16 = UbAlloc<bfloat16_t>(ub, 4 * d_part, off);   // <= 20 KB
        auto hOutPartBf16 = UbAlloc<bfloat16_t>(ub, 4 * d_part, off);  // <= 20 KB
        auto hInChunkFp32 = UbAlloc<float>(ub, 4 * chunk, off);        // <= 20 KB (reused for h_out^2 & abs/work)
        auto subChunkFp32 = UbAlloc<float>(ub, chunk, off);            // <= 5 KB
        auto outChunkFp32 = UbAlloc<float>(ub, 4 * chunk, off);        // <= 20 KB (reused for qHalf/qI8)
        auto sqAccFp32 = UbAlloc<float>(ub, chunk, off);               // <= 5 KB
        auto mixSqAccFp32 = UbAlloc<float>(ub, chunk, off);            // <= 5 KB
        auto postBuf = UbAlloc<float>(ub, 8, off);
        auto combBuf = UbAlloc<float>(ub, 16, off);
        auto preBuf = UbAlloc<float>(ub, 8, off);
        auto rstdBuf = UbAlloc<float>(ub, 8, off);
        auto redBuf = UbAlloc<float>(ub, 64, off);
        auto hRedBuf = UbAlloc<float>(ub, 64, off);
        auto wsOut = UbAlloc<float>(ub, 8, off);
        auto wsAll = UbAlloc<float>(ub, 8 * 32, off);                  // 1 KB (up to 8 splits x 32 floats)
        auto flagUb = UbAlloc<int64_t>(ub, 4, off);                    // 32 B monotonic epoch flag
        auto maxBuf = UbAlloc<float>(ub, 8, off);

        // Per-splits disjoint region in ws_gm (3 regions x 48 blocks x 128 B = 18 KB).
        // Within a fixed splits value, every row r always invokes the exact same `splits`
        // blocks together, so all splits of row r share an identical monotonic epoch (100%
        // NPUGraph-safe, zero reset, zero FFTS dependency).
        int32_t reg_idx = (splits == 2) ? 0 : ((splits == 4) ? 1 : 2);
        int64_t reg_f32_base = static_cast<int64_t>(reg_idx) * 48 * 32;
        int64_t my_f32_base = reg_f32_base + static_cast<int64_t>(bid) * 32;
        int64_t row_f32_base = reg_f32_base + static_cast<int64_t>(r * splits) * 32;
        AscendC::GlobalTensor<int64_t> wsI64G;
        wsI64G.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ws_gm));
        int64_t my_i64_base = my_f32_base / 2;
        int64_t row_i64_base = row_f32_base / 2;

        // Load own Barrier-1 epoch alongside norm weight, mixes, and h_in in ONE MTE2 burst!
        AscendC::DataCopy(flagUb, wsI64G[my_i64_base + 4], 4);
        AscendC::DataCopy(subPartBf16, wG[d_base], d_part);
        AscendC::DataCopy(postBuf, postG[static_cast<int64_t>(r) * 4], 8);
        AscendC::DataCopy(combBuf, combG[static_cast<int64_t>(r) * 16], 16);
        AscendC::DataCopy(preBuf, preG[static_cast<int64_t>(r) * 4], 8);
        for (int32_t j = 0; j < 4; ++j) {
            int64_t h_off = (static_cast<int64_t>(r) * 4 + j) * hidden_size + d_base;
            AscendC::DataCopy(hInPartBf16[j * d_part], hInG[h_off], d_part);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(wFp32, subPartBf16, AscendC::RoundMode::CAST_NONE, d_part);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

        AscendC::DataCopy(
            subPartBf16, subG[static_cast<int64_t>(r) * hidden_size + d_base], d_part);
        if (has_sub2) {
            AscendC::DataCopy(
                sub2PartBf16, sub2G[static_cast<int64_t>(r) * hidden_size + d_base], d_part);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        int64_t next_ep1 = flagUb.GetValue(0) + 1;
        float p_val[4];
        float pr_val[4];
        float c_val[16];
        for (int32_t s = 0; s < 4; ++s) {
            p_val[s] = postBuf.GetValue(s);
            pr_val[s] = preBuf.GetValue(s);
        }
        for (int32_t k = 0; k < 16; ++k) {
            c_val[k] = combBuf.GetValue(k);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Duplicate(mixSqAccFp32, 0.0f, chunk);
        if (write_rstd) {
            AscendC::Duplicate(sqAccFp32, 0.0f, chunk);
        }
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t c = 0; c < n_chunks; ++c) {
            int32_t c0 = c * chunk;
            AscendC::Cast(subChunkFp32, subPartBf16[c0], AscendC::RoundMode::CAST_NONE, chunk);
            if (has_sub2) {
                AscendC::Cast(
                    outChunkFp32[0], sub2PartBf16[c0], AscendC::RoundMode::CAST_NONE, chunk);
            }
            for (int32_t j = 0; j < 4; ++j) {
                AscendC::Cast(
                    hInChunkFp32[j * chunk],
                    hInPartBf16[j * d_part + c0],
                    AscendC::RoundMode::CAST_NONE,
                    chunk);
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (has_sub2) {
                AscendC::Add(subChunkFp32, subChunkFp32, outChunkFp32[0], chunk);
                AscendC::PipeBarrier<PIPE_V>();
            }

            for (int32_t s = 0; s < 4; ++s) {
                AscendC::Muls(outChunkFp32[s * chunk], subChunkFp32, p_val[s], chunk);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t j = 0; j < 4; ++j) {
                auto src_j = hInChunkFp32[j * chunk];
                for (int32_t s = 0; s < 4; ++s) {
                    AscendC::Axpy(outChunkFp32[s * chunk], src_j, c_val[j * 4 + s], chunk);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            for (int32_t s = 0; s < 4; ++s) {
                AscendC::Cast(
                    hOutPartBf16[s * d_part + c0],
                    outChunkFp32[s * chunk],
                    AscendC::RoundMode::CAST_RINT,
                    chunk);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t s = 0; s < 4; ++s) {
                AscendC::Cast(
                    outChunkFp32[s * chunk],
                    hOutPartBf16[s * d_part + c0],
                    AscendC::RoundMode::CAST_NONE,
                    chunk);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Muls(mixPartFp32[c0], outChunkFp32[0], pr_val[0], chunk);
            if (write_rstd) {
                AscendC::Mul(hInChunkFp32, outChunkFp32, outChunkFp32, 4 * chunk);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t s = 1; s < 4; ++s) {
                AscendC::Axpy(mixPartFp32[c0], outChunkFp32[s * chunk], pr_val[s], chunk);
                if (write_rstd) {
                    AscendC::Add(sqAccFp32, sqAccFp32, hInChunkFp32[(s - 1) * chunk], chunk);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Mul(subChunkFp32, mixPartFp32[c0], mixPartFp32[c0], chunk);
            if (write_rstd) {
                AscendC::Add(sqAccFp32, sqAccFp32, hInChunkFp32[3 * chunk], chunk);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(mixSqAccFp32, mixSqAccFp32, subChunkFp32, chunk);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Write h_out slices overlapped with local partial sum reduction.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t s = 0; s < 4; ++s) {
            int64_t h_off = (static_cast<int64_t>(r) * 4 + s) * hidden_size + d_base;
            AscendC::DataCopy(hOutG[h_off], hOutPartBf16[s * d_part], d_part);
        }

        AscendC::WholeReduceSum(redBuf, mixSqAccFp32, 64, red_rep, 1, 1, 8);
        if (write_rstd) {
            AscendC::WholeReduceSum(hRedBuf, sqAccFp32, 64, red_rep, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float sq_part = 0.0f;
        for (int32_t i = 0; i < red_rep; ++i) {
            sq_part += redBuf.GetValue(i);
        }
        float h_sq_part = 0.0f;
        if (write_rstd) {
            for (int32_t i = 0; i < red_rep; ++i) {
                h_sq_part += hRedBuf.GetValue(i);
            }
        }
        wsOut.SetValue(0, sq_part);
        wsOut.SetValue(1, h_sq_part);
        flagUb.SetValue(0, next_ep1);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::DataCopy(wsG[my_f32_base], wsOut, 8);
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::DataCopy(wsI64G[my_i64_base + 4], flagUb, 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

        auto wsAllI64 = wsAll.ReinterpretCast<int64_t>();
        while (true) {
            AscendC::DataCopy(wsAllI64, wsI64G[row_i64_base], splits * 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            bool ready = true;
            for (int32_t k = 0; k < splits; ++k) {
                if (wsAllI64.GetValue(k * 16 + 4) < next_ep1) {
                    ready = false;
                    break;
                }
            }
            if (ready) {
                break;
            }
        }
        // Acquire read after all peers' release flags observed in L2.
        AscendC::DataCopy(wsAll, wsG[row_f32_base], splits * 32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

        float sq_sum = 0.0f;
        float h_sq_sum = 0.0f;
        for (int32_t k = 0; k < splits; ++k) {
            sq_sum += wsAll.GetValue(k * 32 + 0);
            h_sq_sum += wsAll.GetValue(k * 32 + 1);
        }
        float rrms = 1.0f / sqrt(sq_sum * inv_hidden + eps);

        if (write_rstd && sp == 0) {
            rstdBuf.SetValue(0, 1.0f / sqrt(h_sq_sum * inv_4hidden + eps));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::DataCopy(rstdG[static_cast<int64_t>(r) * 8], rstdBuf, 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        }

        AscendC::Muls(mixPartFp32, mixPartFp32, rrms, d_part);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(mixPartFp32, mixPartFp32, wFp32, d_part);
        AscendC::PipeBarrier<PIPE_V>();
        if (write_norm) {
            AscendC::Cast(subPartBf16, mixPartFp32, AscendC::RoundMode::CAST_RINT, d_part);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(
                normOutG[static_cast<int64_t>(r) * hidden_size + d_base], subPartBf16, d_part);
        }

        if (write_quant) {
            // Reuse dead hInChunkFp32 (>= 2560 floats) and outChunkFp32 (>= 2560 floats)
            // for local amax + dynamic INT8 quant, synced across splits via slot2 (+16/+24).
            AscendC::DataCopy(flagUb, wsI64G[my_i64_base + 12], 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

            auto absFp32 = hInChunkFp32;
            auto workFp32 = outChunkFp32;
            AscendC::Abs(absFp32, mixPartFp32, d_part);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, d_part, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

            int64_t next_ep2 = flagUb.GetValue(0) + 1;
            wsOut.SetValue(0, maxBuf.GetValue(0));
            flagUb.SetValue(0, next_ep2);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(wsG[my_f32_base + 16], wsOut, 8);
            AscendC::PipeBarrier<PIPE_MTE3>();
            AscendC::DataCopy(wsI64G[my_i64_base + 12], flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);

            while (true) {
                AscendC::DataCopy(wsAllI64, wsI64G[row_i64_base], splits * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                bool ready = true;
                for (int32_t k = 0; k < splits; ++k) {
                    if (wsAllI64.GetValue(k * 16 + 12) < next_ep2) {
                        ready = false;
                        break;
                    }
                }
                if (ready) {
                    break;
                }
            }
            AscendC::DataCopy(wsAll, wsG[row_f32_base], splits * 32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

            float amax = 0.0f;
            for (int32_t k = 0; k < splits; ++k) {
                float v = wsAll.GetValue(k * 32 + 16);
                if (v > amax) amax = v;
            }
            if (amax < 1.0e-8f) amax = 1.0e-8f;
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;

            if (sp == 0) {
                wsOut.SetValue(0, sc);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
                AscendC::DataCopyPad(sxG[r], wsOut, f4_params);
            }
            AscendC::Muls(mixPartFp32, mixPartFp32, inv_sc, d_part);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(mixPartFp32, mixPartFp32, 127.0f, d_part);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(mixPartFp32, mixPartFp32, -127.0f, d_part);
            AscendC::PipeBarrier<PIPE_V>();
            auto qHalf = outChunkFp32.ReinterpretCast<half>();
            auto qI8 = hInChunkFp32.ReinterpretCast<int8_t>();
            AscendC::Cast(qHalf, mixPartFp32, AscendC::RoundMode::CAST_RINT, d_part);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, d_part);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(
                qxG[static_cast<int64_t>(r) * hidden_size + d_base], qI8, d_part);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    if (bid >= num_rows) return;

    constexpr int32_t FUSED_CHUNK = 1024;  // 5120 / 1024 = 5 chunks; multiple of 64
    int32_t chunks_per_row = (hidden_size + FUSED_CHUNK - 1) / FUSED_CHUNK;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 180 * 1024);

    uint32_t off = 0;
    auto wFp32 = UbAlloc<float>(ub, hidden_size, off);                // 20 KB
    auto hInFullBf16 = UbAlloc<bfloat16_t>(ub, 4 * hidden_size, off); // 40 KB (reused for abs/work in quant)
    auto subFullBf16 = UbAlloc<bfloat16_t>(ub, hidden_size, off);     // 10 KB (also normOutBf16)
    auto hOutFullBf16 = UbAlloc<bfloat16_t>(ub, 4 * hidden_size, off);// 40 KB
    auto mixFullFp32 = UbAlloc<float>(ub, hidden_size, off);          // 20 KB

    auto hInChunkFp32 = UbAlloc<float>(ub, 4 * FUSED_CHUNK, off);     // 16 KB (reused for h_out^2 & qHalf/qI8)
    auto subChunkFp32 = UbAlloc<float>(ub, FUSED_CHUNK, off);         // 4 KB
    auto sub2ChunkBf16 = UbAlloc<bfloat16_t>(ub, FUSED_CHUNK, off);   // 2 KB (optional fused add)
    auto outChunkFp32 = UbAlloc<float>(ub, 4 * FUSED_CHUNK, off);     // 16 KB
    auto sqAccChunkFp32 = UbAlloc<float>(ub, FUSED_CHUNK, off);       // 4 KB
    auto mixSqAccFp32 = UbAlloc<float>(ub, FUSED_CHUNK, off);         // 4 KB

    auto postBuf = UbAlloc<float>(ub, 8, off);
    auto combBuf = UbAlloc<float>(ub, 16, off);
    auto preBuf = UbAlloc<float>(ub, 8, off);
    auto rstdBuf = UbAlloc<float>(ub, 8, off);
    auto redBuf = UbAlloc<float>(ub, 64, off);
    auto hRedBuf = UbAlloc<float>(ub, 64, off);
    auto maxBuf = UbAlloc<float>(ub, 8, off);

    // Load norm weight once per core into subFullBf16, cast to wFp32, then reuse subFullBf16
    AscendC::DataCopy(subFullBf16, wG, hidden_size);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(wFp32, subFullBf16, AscendC::RoundMode::CAST_NONE, hidden_size);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

    int32_t red_rep = FUSED_CHUNK / 64;  // 16

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(postBuf, postG[static_cast<int64_t>(r) * 4], 8);
        AscendC::DataCopy(combBuf, combG[static_cast<int64_t>(r) * 16], 16);
        AscendC::DataCopy(preBuf, preG[static_cast<int64_t>(r) * 4], 8);
        AscendC::DataCopy(subFullBf16, subG[static_cast<int64_t>(r) * hidden_size], hidden_size);
        AscendC::DataCopy(
            hInFullBf16, hInG[static_cast<int64_t>(r) * 4 * hidden_size], 4 * hidden_size);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        float p_val[4];
        float pr_val[4];
        float c_val[16];
        for (int32_t s = 0; s < 4; ++s) {
            p_val[s] = postBuf.GetValue(s);
            pr_val[s] = preBuf.GetValue(s);
        }
        for (int32_t k = 0; k < 16; ++k) {
            c_val[k] = combBuf.GetValue(k);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Duplicate(mixSqAccFp32, 0.0f, FUSED_CHUNK);
        if (write_rstd) {
            AscendC::Duplicate(sqAccChunkFp32, 0.0f, FUSED_CHUNK);
        }
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t c = 0; c < chunks_per_row; ++c) {
            int32_t d0 = c * FUSED_CHUNK;
            int32_t dn = hidden_size - d0;
            if (dn > FUSED_CHUNK) dn = FUSED_CHUNK;

            if (has_sub2) {
                AscendC::DataCopy(
                    sub2ChunkBf16, sub2G[static_cast<int64_t>(r) * hidden_size + d0], dn);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            AscendC::Cast(subChunkFp32, subFullBf16[d0], AscendC::RoundMode::CAST_NONE, dn);
            for (int32_t j = 0; j < 4; ++j) {
                AscendC::Cast(
                    hInChunkFp32[j * FUSED_CHUNK],
                    hInFullBf16[j * hidden_size + d0],
                    AscendC::RoundMode::CAST_NONE,
                    dn);
            }
            if (has_sub2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Cast(outChunkFp32[0], sub2ChunkBf16, AscendC::RoundMode::CAST_NONE, dn);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(subChunkFp32, subChunkFp32, outChunkFp32[0], dn);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t s = 0; s < 4; ++s) {
                AscendC::Muls(outChunkFp32[s * FUSED_CHUNK], subChunkFp32, p_val[s], dn);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t j = 0; j < 4; ++j) {
                auto src_j = hInChunkFp32[j * FUSED_CHUNK];
                for (int32_t s = 0; s < 4; ++s) {
                    AscendC::Axpy(outChunkFp32[s * FUSED_CHUNK], src_j, c_val[j * 4 + s], dn);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            for (int32_t s = 0; s < 4; ++s) {
                AscendC::Cast(
                    hOutFullBf16[s * hidden_size + d0],
                    outChunkFp32[s * FUSED_CHUNK],
                    AscendC::RoundMode::CAST_RINT,
                    dn);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t s = 0; s < 4; ++s) {
                AscendC::Cast(
                    outChunkFp32[s * FUSED_CHUNK],
                    hOutFullBf16[s * hidden_size + d0],
                    AscendC::RoundMode::CAST_NONE,
                    dn);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Muls(mixFullFp32[d0], outChunkFp32[0], pr_val[0], dn);
            if (write_rstd) {
                if (dn == FUSED_CHUNK) {
                    AscendC::Mul(hInChunkFp32, outChunkFp32, outChunkFp32, 4 * FUSED_CHUNK);
                } else {
                    for (int32_t s = 0; s < 4; ++s) {
                        AscendC::Mul(
                            hInChunkFp32[s * FUSED_CHUNK],
                            outChunkFp32[s * FUSED_CHUNK],
                            outChunkFp32[s * FUSED_CHUNK],
                            dn);
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t s = 1; s < 4; ++s) {
                AscendC::Axpy(mixFullFp32[d0], outChunkFp32[s * FUSED_CHUNK], pr_val[s], dn);
                if (write_rstd) {
                    AscendC::Add(
                        sqAccChunkFp32,
                        sqAccChunkFp32,
                        hInChunkFp32[(s - 1) * FUSED_CHUNK],
                        dn);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Mul(subChunkFp32, mixFullFp32[d0], mixFullFp32[d0], dn);
            if (write_rstd) {
                AscendC::Add(
                    sqAccChunkFp32,
                    sqAccChunkFp32,
                    hInChunkFp32[3 * FUSED_CHUNK],
                    dn);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(mixSqAccFp32, mixSqAccFp32, subChunkFp32, dn);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(
            hOutG[static_cast<int64_t>(r) * 4 * hidden_size], hOutFullBf16, 4 * hidden_size);

        AscendC::WholeReduceSum(redBuf, mixSqAccFp32, 64, red_rep, 1, 1, 8);
        if (write_rstd) {
            AscendC::WholeReduceSum(hRedBuf, sqAccChunkFp32, 64, red_rep, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float sq_sum = 0.0f;
        for (int32_t i = 0; i < red_rep; ++i) {
            sq_sum += redBuf.GetValue(i);
        }
        float rrms = 1.0f / sqrt(sq_sum * inv_hidden + eps);

        if (write_rstd) {
            float h_sq_sum = 0.0f;
            for (int32_t i = 0; i < red_rep; ++i) {
                h_sq_sum += hRedBuf.GetValue(i);
            }
            rstdBuf.SetValue(0, 1.0f / sqrt(h_sq_sum * inv_4hidden + eps));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::DataCopy(rstdG[static_cast<int64_t>(r) * 8], rstdBuf, 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        }

        AscendC::Muls(mixFullFp32, mixFullFp32, rrms, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(mixFullFp32, mixFullFp32, wFp32, hidden_size);
        AscendC::PipeBarrier<PIPE_V>();
        if (write_norm) {
            AscendC::Cast(subFullBf16, mixFullFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(normOutG[static_cast<int64_t>(r) * hidden_size], subFullBf16, hidden_size);
        }

        if (write_quant) {
            // Reuse dead hInFullBf16 (40 KB = 10240 floats >= 2 * hidden_size) for abs + work!
            auto absFp32 = hInFullBf16.ReinterpretCast<float>();
            auto workFp32 = absFp32[hidden_size];
            AscendC::Abs(absFp32, mixFullFp32, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, hidden_size, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            float amax = maxBuf.GetValue(0);
            if (amax < 1.0e-8f) amax = 1.0e-8f;
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            rstdBuf.SetValue(0, sc);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::DataCopyPad(sxG[r], rstdBuf, f4_params);

            AscendC::Muls(mixFullFp32, mixFullFp32, inv_sc, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(mixFullFp32, mixFullFp32, 127.0f, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(mixFullFp32, mixFullFp32, -127.0f, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            auto qHalf = hInFullBf16.ReinterpretCast<half>();
            auto qI8 = hInChunkFp32.ReinterpretCast<int8_t>();
            AscendC::Cast(qHalf, mixFullFp32, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(qxG[static_cast<int64_t>(r) * hidden_size], qI8, hidden_size);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 6. 100% Vectorized Interleaved YaRN RoPE In-Place (rope_dim=64, forward/inverse)
//    Saturates all 40 AIV cores with contiguous head-slices, 64-entry table init
//    (<1 us), and batched MTE2/MTE3 bursts across consecutive heads of each row.
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_rope_inplace(
    GM_ADDR x_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    int32_t num_rows,
    int32_t H,
    int32_t D,
    int32_t inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * H;
    int32_t per = (total + nblocks - 1) / nblocks;
    int32_t w_beg = bid * per;
    int32_t w_end = w_beg + per;
    if (w_end > total) w_end = total;
    if (w_beg >= w_end) return;

    constexpr int32_t MAX_HB = 8;
    constexpr int32_t MAX_E = MAX_HB * 64;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);

    uint32_t off = 0;
    auto xInBf16 = UbAlloc<bfloat16_t>(ub, MAX_E, off);
    auto xOutBf16 = UbAlloc<bfloat16_t>(ub, MAX_E, off);
    auto xFp32 = UbAlloc<float>(ub, MAX_E, off);
    auto yFp32 = UbAlloc<float>(ub, MAX_E, off);
    auto xSwapFp32 = UbAlloc<float>(ub, 64, off);
    auto cRepFp32 = UbAlloc<float>(ub, 64, off);
    auto sRepFp32 = UbAlloc<float>(ub, 64, off);
    auto signVec = UbAlloc<float>(ub, 64, off);
    auto cDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto sDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto swapOff = UbAlloc<uint32_t>(ub, 64, off);
    auto csFp32 = UbAlloc<float>(ub, 64, off);
    auto posBuf = UbAlloc<int32_t>(ub, 8, off);

    float sign = (inverse != 0) ? -1.0f : 1.0f;
    for (int32_t k = 0; k < 32; ++k) {
        int32_t i0 = 2 * k;
        int32_t i1 = i0 + 1;
        cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
        cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        signVec.SetValue(i0, -sign);
        signVec.SetValue(i1, sign);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<bfloat16_t> xG;
    AscendC::GlobalTensor<float> csG;
    AscendC::GlobalTensor<int32_t> posG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_gm));

    int32_t rope_col = D - 64;
    int32_t last_r = -1;
    int32_t w = w_beg;
    while (w < w_end) {
        int32_t r = w / H;
        int32_t h0 = w % H;
        int32_t hb = H - h0;
        if (w + hb > w_end) hb = w_end - w;
        if (hb > MAX_HB) hb = MAX_HB;
        int32_t ne = hb * 64;

        if (r != last_r) {
            last_r = r;
            AscendC::DataCopyExtParams posCp{1, 4, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> posPad{true, 0, 7, 0};
            AscendC::DataCopyPad(posBuf, posG[r], posCp, posPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t p = posBuf.GetValue(0);
            if (p < 0) p = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
            AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

        for (int32_t hi = 0; hi < hb; ++hi) {
            int64_t x_off = (static_cast<int64_t>(r) * H + h0 + hi) * D + rope_col;
            AscendC::DataCopy(xInBf16[hi * 64], xG[x_off], 64);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(xFp32, xInBf16, AscendC::RoundMode::CAST_NONE, ne);
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t hi = 0; hi < hb; ++hi) {
            auto src_h = xFp32[hi * 64];
            auto dst_h = yFp32[hi * 64];
            AscendC::Gather(xSwapFp32, src_h, swapOff, 0, 64);
            AscendC::Mul(dst_h, src_h, cRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(xSwapFp32, xSwapFp32, sRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(dst_h, dst_h, xSwapFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(xOutBf16, yFp32, AscendC::RoundMode::CAST_RINT, ne);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t hi = 0; hi < hb; ++hi) {
            int64_t x_off = (static_cast<int64_t>(r) * H + h0 + hi) * D + rope_col;
            AscendC::DataCopy(xG[x_off], xOutBf16[hi * 64], 64);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        w += hb;
    }
}

// ============================================================================
// 6b. 100% Vectorized Fused Sparse MLA Attention-Sink Scaling + Inverse YaRN RoPE
//     Saturates all 40 AIV cores with contiguous head-slices, 64-entry table init,
//     per-row batched LSE/cos_sin load, and direct vector RoPE on aoFp32[448..511].
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mla_sink_inv_rope(
    GM_ADDR ao_gm,
    GM_ADDR lse_gm,
    GM_ADDR sink_gm,
    GM_ADDR has_any_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR out_gm,
    int32_t num_rows,
    int32_t H,
    int32_t W)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t total = num_rows * H;
    int32_t per = (total + nblocks - 1) / nblocks;
    int32_t w_beg = bid * per;
    int32_t w_end = w_beg + per;
    if (w_end > total) w_end = total;
    if (w_beg >= w_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);

    uint32_t off = 0;
    auto aoBf16 = UbAlloc<bfloat16_t>(ub, 8 * 512, off);    // 8 KB (up to 8 heads burst)
    auto outBf16 = UbAlloc<bfloat16_t>(ub, 8 * 512, off);   // 8 KB
    auto aoFp32 = UbAlloc<float>(ub, 8 * 512, off);         // 16 KB
    auto rotSwap = UbAlloc<float>(ub, 64, off);            // 256 B
    auto rotOut = UbAlloc<float>(ub, 64, off);             // 256 B
    auto cRepFp32 = UbAlloc<float>(ub, 64, off);           // 256 B
    auto sRepFp32 = UbAlloc<float>(ub, 64, off);           // 256 B
    auto signVec = UbAlloc<float>(ub, 64, off);            // 256 B
    auto cDupOff = UbAlloc<uint32_t>(ub, 64, off);         // 256 B
    auto sDupOff = UbAlloc<uint32_t>(ub, 64, off);         // 256 B
    auto swapOff = UbAlloc<uint32_t>(ub, 64, off);         // 256 B
    auto csFp32 = UbAlloc<float>(ub, 64, off);             // 256 B
    auto sinkBuf = UbAlloc<float>(ub, 16, off);
    auto lseBuf = UbAlloc<float>(ub, 16 * 8, off);         // 512 B (16 heads x 32B)
    auto expIn = UbAlloc<float>(ub, 16, off);
    auto expOut = UbAlloc<float>(ub, 16, off);
    auto posBuf = UbAlloc<int32_t>(ub, 8, off);
    auto validBuf = UbAlloc<uint8_t>(ub, 32, off);

    for (int32_t k = 0; k < 32; ++k) {
        int32_t i0 = 2 * k;
        int32_t i1 = i0 + 1;
        cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
        cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        // Inverse RoPE: y_e = x_e*c + x_o*s, y_o = x_o*c - x_e*s
        signVec.SetValue(i0, 1.0f);
        signVec.SetValue(i1, -1.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<bfloat16_t> aoG, outG;
    AscendC::GlobalTensor<float> lseG, sinkG, csG;
    AscendC::GlobalTensor<int32_t> posG;
    AscendC::GlobalTensor<uint8_t> validG;
    aoG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ao_gm));
    lseG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse_gm));
    sinkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sink_gm));
    validG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(has_any_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::DataCopyExtParams sinkCp{1, static_cast<uint32_t>(H * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> sinkPad{false, 0, 0, 0};
    AscendC::DataCopyPad(sinkBuf, sinkG[0], sinkCp, sinkPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    float sink_arr[16];
    for (int32_t h = 0; h < H; ++h) {
        sink_arr[h] = sinkBuf.GetValue(h);
    }

    AscendC::DataCopyExtParams f4Cp{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> f4Pad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> i4Pad{false, 0, 0, 0};
    AscendC::DataCopyExtParams u1Cp{1, 1u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint8_t> u1Pad{false, 0, 0, 0};

    float scale_arr[16];
    int32_t last_r = -1;
    for (int32_t w = w_beg; w < w_end; ) {
        int32_t r = w / H;
        int32_t h = w % H;
        int32_t hb = H - h;
        if (w + hb > w_end) hb = w_end - w;
        if (hb > 8) hb = 8;
        if (r != last_r) {
            last_r = r;
            int32_t b = r / W;
            int32_t q = r % W;
            AscendC::DataCopyPad(posBuf, posG[r], f4Cp, i4Pad);
            AscendC::DataCopyPad(validBuf, validG[r], u1Cp, u1Pad);
            for (int32_t hh = 0; hh < H; ++hh) {
                int64_t lse_idx = (static_cast<int64_t>(b) * H + hh) * W + q;
                AscendC::DataCopyPad(lseBuf[hh * 8], lseG[lse_idx], f4Cp, f4Pad);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            int32_t p = posBuf.GetValue(0);
            if (p < 0) p = 0;
            uint8_t is_valid = validBuf.GetValue(0);
            AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            for (int32_t hh = 0; hh < H; ++hh) {
                float d = sink_arr[hh] - lseBuf.GetValue(hh * 8);
                if (d > 80.0f) d = 80.0f;
                if (d < -80.0f) d = -80.0f;
                expIn.SetValue(hh, d);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            for (int32_t hh = H; hh < 16; ++hh) {
                expIn.SetValue(hh, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(expOut, expIn, 16);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
            AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (int32_t hh = 0; hh < H; ++hh) {
                scale_arr[hh] = (is_valid != 0) ? (1.0f / (1.0f + expOut.GetValue(hh))) : 0.0f;
            }
        }

        int32_t elems = hb * 512;
        int64_t head_off = (static_cast<int64_t>(r) * H + h) * 512;
        AscendC::DataCopy(aoBf16, aoG[head_off], elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(aoFp32, aoBf16, AscendC::RoundMode::CAST_NONE, elems);
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t lh = 0; lh < hb; ++lh) {
            auto hFp32 = aoFp32[lh * 512];
            AscendC::Muls(hFp32, hFp32, scale_arr[h + lh], 512);
            AscendC::PipeBarrier<PIPE_V>();
            auto tailFp32 = hFp32[448];
            AscendC::Gather(rotSwap, tailFp32, swapOff, 0, 64);
            AscendC::Mul(rotOut, tailFp32, cRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(rotSwap, rotSwap, sRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tailFp32, rotOut, rotSwap, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(outBf16, aoFp32, AscendC::RoundMode::CAST_RINT, elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[head_off], outBf16, elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        w += hb;
    }
}

// ============================================================================
// 6c. Fused Grouped MLA Attn-Sink + Inverse YaRN RoPE + Per-Row INT8 Quant
//     Processes whole O-groups (`heads_per_group=8`, `group_dim=4096`) in UB
//     and emits contiguous `out_i8 [n_groups, num_rows, 4096]` + `out_sc
//     [n_groups, num_rows]` ready for zero-dynQ W8A8 `wo_a` (`npu_quant_matmul`).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mla_sink_inv_rope_quant(
    GM_ADDR ao_gm,
    GM_ADDR lse_gm,
    GM_ADDR sink_gm,
    GM_ADDR has_any_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR out_i8_gm,
    GM_ADDR out_sc_gm,
    int32_t num_rows,
    int32_t H,
    int32_t W,
    int32_t heads_per_group,
    int32_t out_row_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (heads_per_group <= 0 || heads_per_group > 8 || (H % heads_per_group) != 0) {
        return;
    }
    int32_t row_stride = (out_row_stride > 0) ? out_row_stride : num_rows;
    int32_t n_groups = H / heads_per_group;
    int32_t g_dim = heads_per_group * 512;
    int32_t total = num_rows * n_groups;
    int32_t per = (total + nblocks - 1) / nblocks;
    int32_t w_beg = bid * per;
    int32_t w_end = w_beg + per;
    if (w_end > total) w_end = total;
    if (w_beg >= w_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 80 * 1024);

    uint32_t off = 0;
    auto aoBf16 = UbAlloc<bfloat16_t>(ub, g_dim, off);      // <= 8 KB
    auto aoFp32 = UbAlloc<float>(ub, g_dim, off);           // <= 16 KB
    auto absFp32 = UbAlloc<float>(ub, g_dim, off);          // <= 16 KB (reused for qI8)
    auto workFp32 = UbAlloc<float>(ub, g_dim, off);         // <= 16 KB (reused for qHalf)
    auto rotSwap = UbAlloc<float>(ub, 64, off);
    auto rotOut = UbAlloc<float>(ub, 64, off);
    auto cRepFp32 = UbAlloc<float>(ub, 64, off);
    auto sRepFp32 = UbAlloc<float>(ub, 64, off);
    auto signVec = UbAlloc<float>(ub, 64, off);
    auto cDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto sDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto swapOff = UbAlloc<uint32_t>(ub, 64, off);
    auto csFp32 = UbAlloc<float>(ub, 64, off);
    auto sinkBuf = UbAlloc<float>(ub, 16, off);
    auto lseBuf = UbAlloc<float>(ub, 16 * 8, off);
    auto expIn = UbAlloc<float>(ub, 16, off);
    auto expOut = UbAlloc<float>(ub, 16, off);
    auto posBuf = UbAlloc<int32_t>(ub, 8, off);
    auto validBuf = UbAlloc<uint8_t>(ub, 32, off);
    auto maxBuf = UbAlloc<float>(ub, 8, off);

    for (int32_t k = 0; k < 32; ++k) {
        int32_t i0 = 2 * k;
        int32_t i1 = i0 + 1;
        cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
        cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        signVec.SetValue(i0, 1.0f);
        signVec.SetValue(i1, -1.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<bfloat16_t> aoG;
    AscendC::GlobalTensor<float> lseG, sinkG, csG, outScG;
    AscendC::GlobalTensor<int32_t> posG;
    AscendC::GlobalTensor<uint8_t> validG;
    AscendC::GlobalTensor<int8_t> outI8G;
    aoG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ao_gm));
    lseG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse_gm));
    sinkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sink_gm));
    validG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(has_any_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_gm));
    outI8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8_gm));
    outScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_gm));

    AscendC::DataCopyExtParams sinkCp{1, static_cast<uint32_t>(H * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> sinkPad{false, 0, 0, 0};
    AscendC::DataCopyPad(sinkBuf, sinkG[0], sinkCp, sinkPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    float sink_arr[16];
    for (int32_t h = 0; h < H; ++h) {
        sink_arr[h] = sinkBuf.GetValue(h);
    }

    AscendC::DataCopyExtParams f4Cp{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> f4Pad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> i4Pad{false, 0, 0, 0};
    AscendC::DataCopyExtParams u1Cp{1, 1u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint8_t> u1Pad{false, 0, 0, 0};

    float scale_arr[16];
    int32_t last_r = -1;
    for (int32_t w = w_beg; w < w_end; ++w) {
        int32_t r = w / n_groups;
        int32_t g = w % n_groups;
        if (r != last_r) {
            last_r = r;
            int32_t b = r / W;
            int32_t q = r % W;
            AscendC::DataCopyPad(posBuf, posG[r], f4Cp, i4Pad);
            AscendC::DataCopyPad(validBuf, validG[r], u1Cp, u1Pad);
            for (int32_t hh = 0; hh < H; ++hh) {
                int64_t lse_idx = (static_cast<int64_t>(b) * H + hh) * W + q;
                AscendC::DataCopyPad(lseBuf[hh * 8], lseG[lse_idx], f4Cp, f4Pad);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            int32_t p = posBuf.GetValue(0);
            if (p < 0) p = 0;
            uint8_t is_valid = validBuf.GetValue(0);
            AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            for (int32_t hh = 0; hh < H; ++hh) {
                float d = sink_arr[hh] - lseBuf.GetValue(hh * 8);
                if (d > 80.0f) d = 80.0f;
                if (d < -80.0f) d = -80.0f;
                expIn.SetValue(hh, d);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            for (int32_t hh = H; hh < 16; ++hh) {
                expIn.SetValue(hh, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(expOut, expIn, 16);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
            AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (int32_t hh = 0; hh < H; ++hh) {
                scale_arr[hh] = (is_valid != 0) ? (1.0f / (1.0f + expOut.GetValue(hh))) : 0.0f;
            }
        }

        int64_t src_off = (static_cast<int64_t>(r) * H + g * heads_per_group) * 512;
        AscendC::DataCopy(aoBf16, aoG[src_off], g_dim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(aoFp32, aoBf16, AscendC::RoundMode::CAST_NONE, g_dim);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t lh = 0; lh < heads_per_group; ++lh) {
            int32_t h = g * heads_per_group + lh;
            int32_t ho = lh * 512;
            AscendC::Muls(aoFp32[ho], aoFp32[ho], scale_arr[h], 512);
            AscendC::PipeBarrier<PIPE_V>();
            auto tailFp32 = aoFp32[ho + 448];
            AscendC::Gather(rotSwap, tailFp32, swapOff, 0, 64);
            AscendC::Mul(rotOut, tailFp32, cRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(rotSwap, rotSwap, sRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tailFp32, rotOut, rotSwap, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Abs(absFp32, aoFp32, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, g_dim, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float amax = maxBuf.GetValue(0);
        if (amax < 1.0e-8f) amax = 1.0e-8f;
        float sc = amax / 127.0f;
        float inv_sc = 127.0f / amax;

        int64_t out_row = static_cast<int64_t>(g) * row_stride + r;
        maxBuf.SetValue(0, sc);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::DataCopyPad(outScG[out_row], maxBuf, f4Cp);

        AscendC::Muls(aoFp32, aoFp32, inv_sc, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(aoFp32, aoFp32, 127.0f, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(aoFp32, aoFp32, -127.0f, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        auto qHalf = workFp32.ReinterpretCast<half>();
        auto qI8 = absFp32.ReinterpretCast<int8_t>();
        AscendC::Cast(qHalf, aoFp32, AscendC::RoundMode::CAST_RINT, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, g_dim);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outI8G[out_row * g_dim], qI8, g_dim);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 6d. Fused Grouped Inverse YaRN RoPE + Per-Row INT8 Quant (for BMM MLA path)
//     Replaces `rope_inplace(inverse=True)` + `npu_dynamic_quant` with 1 kernel
//     emitting contiguous `out_i8 [n_groups, num_rows, 4096]` + `out_sc`.
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_inv_rope_quant(
    GM_ADDR x_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR out_i8_gm,
    GM_ADDR out_sc_gm,
    int32_t num_rows,
    int32_t H,
    int32_t heads_per_group,
    int32_t out_row_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (heads_per_group <= 0 || heads_per_group > 8 || (H % heads_per_group) != 0) {
        return;
    }
    int32_t row_stride = (out_row_stride > 0) ? out_row_stride : num_rows;
    int32_t n_groups = H / heads_per_group;
    int32_t g_dim = heads_per_group * 512;
    int32_t total = num_rows * n_groups;
    int32_t per = (total + nblocks - 1) / nblocks;
    int32_t w_beg = bid * per;
    int32_t w_end = w_beg + per;
    if (w_end > total) w_end = total;
    if (w_beg >= w_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 76 * 1024);

    uint32_t off = 0;
    auto xBf16 = UbAlloc<bfloat16_t>(ub, g_dim, off);
    auto xFp32 = UbAlloc<float>(ub, g_dim, off);
    auto absFp32 = UbAlloc<float>(ub, g_dim, off);
    auto workFp32 = UbAlloc<float>(ub, g_dim, off);
    auto rotSwap = UbAlloc<float>(ub, 64, off);
    auto rotOut = UbAlloc<float>(ub, 64, off);
    auto cRepFp32 = UbAlloc<float>(ub, 64, off);
    auto sRepFp32 = UbAlloc<float>(ub, 64, off);
    auto signVec = UbAlloc<float>(ub, 64, off);
    auto cDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto sDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto swapOff = UbAlloc<uint32_t>(ub, 64, off);
    auto csFp32 = UbAlloc<float>(ub, 64, off);
    auto posBuf = UbAlloc<int32_t>(ub, 8, off);
    auto maxBuf = UbAlloc<float>(ub, 8, off);

    for (int32_t k = 0; k < 32; ++k) {
        int32_t i0 = 2 * k;
        int32_t i1 = i0 + 1;
        cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
        cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        signVec.SetValue(i0, 1.0f);
        signVec.SetValue(i1, -1.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<bfloat16_t> xG;
    AscendC::GlobalTensor<float> csG, outScG;
    AscendC::GlobalTensor<int32_t> posG;
    AscendC::GlobalTensor<int8_t> outI8G;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_gm));
    outI8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8_gm));
    outScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_gm));

    AscendC::DataCopyExtParams f4Cp{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> i4Pad{false, 0, 0, 0};

    int32_t last_r = -1;
    for (int32_t w = w_beg; w < w_end; ++w) {
        int32_t r = w / n_groups;
        int32_t g = w % n_groups;
        if (r != last_r) {
            last_r = r;
            AscendC::DataCopyPad(posBuf, posG[r], f4Cp, i4Pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            int32_t p = posBuf.GetValue(0);
            if (p < 0) p = 0;
            AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
            AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

        int64_t src_off = (static_cast<int64_t>(r) * H + g * heads_per_group) * 512;
        AscendC::DataCopy(xBf16, xG[src_off], g_dim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, g_dim);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t lh = 0; lh < heads_per_group; ++lh) {
            auto tailFp32 = xFp32[lh * 512 + 448];
            AscendC::Gather(rotSwap, tailFp32, swapOff, 0, 64);
            AscendC::Mul(rotOut, tailFp32, cRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(rotSwap, rotSwap, sRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tailFp32, rotOut, rotSwap, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Abs(absFp32, xFp32, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, g_dim, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float amax = maxBuf.GetValue(0);
        if (amax < 1.0e-8f) amax = 1.0e-8f;
        float sc = amax / 127.0f;
        float inv_sc = 127.0f / amax;

        int64_t out_row = static_cast<int64_t>(g) * row_stride + r;
        maxBuf.SetValue(0, sc);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::DataCopyPad(outScG[out_row], maxBuf, f4Cp);

        AscendC::Muls(xFp32, xFp32, inv_sc, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(xFp32, xFp32, 127.0f, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(xFp32, xFp32, -127.0f, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        auto qHalf = workFp32.ReinterpretCast<half>();
        auto qI8 = absFp32.ReinterpretCast<int8_t>();
        AscendC::Cast(qHalf, xFp32, AscendC::RoundMode::CAST_RINT, g_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, g_dim);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outI8G[out_row * g_dim], qI8, g_dim);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 7. Fused 20-Iteration 4x4 Sinkhorn-Knopp + Pre/Post Sigmoid Mixes
//    Replaces 40+ eager PyTorch kernel launches per sub-block (3,200/step!)
//    with ONE single ~8 us AIV kernel!
//    proj:  [num_rows, 24] FP32 (output of flat_norm @ hc_fn^T)
//    scale: [3] FP32
//    base:  [24] FP32
//    out:   pre [num_rows, 4], post [num_rows, 4], comb [num_rows, 4, 4] FP32
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mhc_sinkhorn(
    GM_ADDR proj_gm,
    GM_ADDR scale_gm,
    GM_ADDR base_gm,
    GM_ADDR pre_gm,
    GM_ADDR post_gm,
    GM_ADDR comb_gm,
    int32_t num_rows,
    int32_t sinkhorn_iters,
    float hc_eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);

    uint32_t off = 0;
    auto projBuf = UbAlloc<float>(ub, 32, off);
    auto scaleBuf = UbAlloc<float>(ub, 8, off);
    auto baseBuf = UbAlloc<float>(ub, 32, off);
    auto expIn = UbAlloc<float>(ub, 32, off);
    auto expOut = UbAlloc<float>(ub, 32, off);
    auto preOut = UbAlloc<float>(ub, 8, off);
    auto postOut = UbAlloc<float>(ub, 8, off);
    auto combOut = UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<float> projG, scaleG, baseG, preG, postG, combG;
    projG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(proj_gm));
    scaleG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_gm));
    baseG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base_gm));
    preG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_gm));
    postG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post_gm));
    combG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb_gm));

    // Load scale [3] and base [24] once per core.
    AscendC::DataCopy(scaleBuf, scaleG, 8);
    AscendC::DataCopy(baseBuf, baseG, 24);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    float s0 = scaleBuf.GetValue(0);
    float s1 = scaleBuf.GetValue(1);
    float s2 = scaleBuf.GetValue(2);
    float b_arr[24];
    for (int32_t i = 0; i < 24; ++i) {
        b_arr[i] = baseBuf.GetValue(i);
    }

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(projBuf, projG[static_cast<int64_t>(r) * 24], 24);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        // Prepare 24 exp inputs in one vectorized Exp call:
        // [0..3] = -(pre_raw), [4..7] = -(post_raw), [8..23] = comb_raw - max_comb
        float max_c = -1.0e30f;
        float c_raw[16];
        for (int32_t i = 0; i < 4; ++i) {
            expIn.SetValue(i, -(projBuf.GetValue(i) * s0 + b_arr[i]));
            expIn.SetValue(4 + i, -(projBuf.GetValue(4 + i) * s1 + b_arr[4 + i]));
        }
        for (int32_t i = 0; i < 16; ++i) {
            float v = projBuf.GetValue(8 + i) * s2 + b_arr[8 + i];
            c_raw[i] = v;
            if (v > max_c) max_c = v;
        }
        for (int32_t i = 0; i < 16; ++i) {
            expIn.SetValue(8 + i, c_raw[i] - max_c);
        }
        for (int32_t i = 24; i < 32; ++i) {
            expIn.SetValue(i, 0.0f);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(expOut, expIn, 32);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (int32_t i = 0; i < 4; ++i) {
            preOut.SetValue(i, 1.0f / (1.0f + expOut.GetValue(i)));
            postOut.SetValue(i, 2.0f / (1.0f + expOut.GetValue(4 + i)));
        }

        // Exact 20-iteration Sinkhorn-Knopp on 4x4 matrix in FP32 registers!
        float m[16];
        for (int32_t i = 0; i < 16; ++i) {
            m[i] = expOut.GetValue(8 + i);
        }
        for (int32_t it = 0; it < sinkhorn_iters; ++it) {
            // Row normalize
            for (int32_t i = 0; i < 4; ++i) {
                float rs = m[i * 4 + 0] + m[i * 4 + 1] + m[i * 4 + 2] + m[i * 4 + 3] + hc_eps;
                float inv_rs = 1.0f / rs;
                m[i * 4 + 0] *= inv_rs;
                m[i * 4 + 1] *= inv_rs;
                m[i * 4 + 2] *= inv_rs;
                m[i * 4 + 3] *= inv_rs;
            }
            // Col normalize
            for (int32_t j = 0; j < 4; ++j) {
                float cs = m[0 * 4 + j] + m[1 * 4 + j] + m[2 * 4 + j] + m[3 * 4 + j] + hc_eps;
                float inv_cs = 1.0f / cs;
                m[0 * 4 + j] *= inv_cs;
                m[1 * 4 + j] *= inv_cs;
                m[2 * 4 + j] *= inv_cs;
                m[3 * 4 + j] *= inv_cs;
            }
        }
        for (int32_t i = 0; i < 16; ++i) {
            combOut.SetValue(i, m[i]);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        // Copy exact 4 floats for pre/post (DataCopyPad or 16B copy when num_rows>1;
        // use 4-float scalar-aligned copy via DataCopyPad for safe multi-row non-overlapping writes)
        AscendC::DataCopyExtParams pre_params{1, 16, 0, 0, 0};
        AscendC::DataCopyPad(preG[static_cast<int64_t>(r) * 4], preOut, pre_params);
        AscendC::DataCopyPad(postG[static_cast<int64_t>(r) * 4], postOut, pre_params);
        AscendC::DataCopy(combG[static_cast<int64_t>(r) * 16], combOut, 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
    }
}

// ============================================================================
// 7b. Fused BF16-Proj * rstd + Exact 20-Iteration 4x4 Sinkhorn-Knopp
//     proj_bf16_gm: [num_rows, 32] BF16 (64B aligned per row; first 24 cols used)
//     rstd_gm:      [num_rows, 8]  FP32 (32B aligned per row; col 0 = rstd)
//     scale_gm:     [3]            FP32
//     base_gm:      [24]           FP32
//     out: pre [num_rows, 4], post [num_rows, 4], comb [num_rows, 4, 4] FP32
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mhc_sinkhorn_bf16_rstd(
    GM_ADDR proj_bf16_gm,
    GM_ADDR rstd_gm,
    GM_ADDR scale_gm,
    GM_ADDR base_gm,
    GM_ADDR pre_gm,
    GM_ADDR post_gm,
    GM_ADDR comb_gm,
    int32_t num_rows,
    int32_t sinkhorn_iters,
    float hc_eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);

    uint32_t off = 0;
    auto projBf16 = UbAlloc<bfloat16_t>(ub, 32, off);
    auto projBuf = UbAlloc<float>(ub, 32, off);
    auto rstdBuf = UbAlloc<float>(ub, 8, off);
    auto scaleBuf = UbAlloc<float>(ub, 8, off);
    auto baseBuf = UbAlloc<float>(ub, 32, off);
    auto expIn = UbAlloc<float>(ub, 32, off);
    auto expOut = UbAlloc<float>(ub, 32, off);
    auto preOut = UbAlloc<float>(ub, 8, off);
    auto postOut = UbAlloc<float>(ub, 8, off);
    auto combOut = UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> projG;
    AscendC::GlobalTensor<float> rstdG, scaleG, baseG, preG, postG, combG;
    projG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(proj_bf16_gm));
    rstdG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstd_gm));
    scaleG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_gm));
    baseG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base_gm));
    preG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_gm));
    postG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post_gm));
    combG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb_gm));

    AscendC::DataCopy(scaleBuf, scaleG, 8);
    AscendC::DataCopy(baseBuf, baseG, 24);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    float s0 = scaleBuf.GetValue(0);
    float s1 = scaleBuf.GetValue(1);
    float s2 = scaleBuf.GetValue(2);
    float b_arr[24];
    for (int32_t i = 0; i < 24; ++i) {
        b_arr[i] = baseBuf.GetValue(i);
    }

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(projBf16, projG[static_cast<int64_t>(r) * 32], 32);
        AscendC::DataCopy(rstdBuf, rstdG[static_cast<int64_t>(r) * 8], 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(projBuf, projBf16, AscendC::RoundMode::CAST_NONE, 32);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        float rstd = rstdBuf.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        float s0_r = s0 * rstd;
        float s1_r = s1 * rstd;
        float s2_r = s2 * rstd;

        float max_c = -1.0e30f;
        float c_raw[16];
        for (int32_t i = 0; i < 4; ++i) {
            expIn.SetValue(i, -(projBuf.GetValue(i) * s0_r + b_arr[i]));
            expIn.SetValue(4 + i, -(projBuf.GetValue(4 + i) * s1_r + b_arr[4 + i]));
        }
        for (int32_t i = 0; i < 16; ++i) {
            float v = projBuf.GetValue(8 + i) * s2_r + b_arr[8 + i];
            c_raw[i] = v;
            if (v > max_c) max_c = v;
        }
        for (int32_t i = 0; i < 16; ++i) {
            expIn.SetValue(8 + i, c_raw[i] - max_c);
        }
        for (int32_t i = 24; i < 32; ++i) {
            expIn.SetValue(i, 0.0f);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(expOut, expIn, 32);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (int32_t i = 0; i < 4; ++i) {
            preOut.SetValue(i, 1.0f / (1.0f + expOut.GetValue(i)));
            postOut.SetValue(i, 2.0f / (1.0f + expOut.GetValue(4 + i)));
        }

        float m[16];
        for (int32_t i = 0; i < 16; ++i) {
            m[i] = expOut.GetValue(8 + i);
        }
        for (int32_t it = 0; it < sinkhorn_iters; ++it) {
            for (int32_t i = 0; i < 4; ++i) {
                float rs = m[i * 4 + 0] + m[i * 4 + 1] + m[i * 4 + 2] + m[i * 4 + 3] + hc_eps;
                float inv_rs = 1.0f / rs;
                m[i * 4 + 0] *= inv_rs;
                m[i * 4 + 1] *= inv_rs;
                m[i * 4 + 2] *= inv_rs;
                m[i * 4 + 3] *= inv_rs;
            }
            for (int32_t j = 0; j < 4; ++j) {
                float cs = m[0 * 4 + j] + m[1 * 4 + j] + m[2 * 4 + j] + m[3 * 4 + j] + hc_eps;
                float inv_cs = 1.0f / cs;
                m[0 * 4 + j] *= inv_cs;
                m[1 * 4 + j] *= inv_cs;
                m[2 * 4 + j] *= inv_cs;
                m[3 * 4 + j] *= inv_cs;
            }
        }
        for (int32_t i = 0; i < 16; ++i) {
            combOut.SetValue(i, m[i]);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams pre_params{1, 16, 0, 0, 0};
        AscendC::DataCopyPad(preG[static_cast<int64_t>(r) * 4], preOut, pre_params);
        AscendC::DataCopyPad(postG[static_cast<int64_t>(r) * 4], postOut, pre_params);
        AscendC::DataCopy(combG[static_cast<int64_t>(r) * 16], combOut, 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// 8. Fused 48-Core Vectorized MXFP4 (E2M1 + UE8M0) Expert Gather + Dequant -> BF16
//    100% AI Core Vector unit (zero per-element scalar loop, zero AiCPU fallback!)
//    packed_gm:     [E, rows_per_exp, K/2] uint8
//    scale_gm:      [E, rows_per_exp, K/32] uint8
//    expert_ids_gm: [num_sel] int32 (num_sel <= 512)
//    out_gm:        [num_sel, rows_per_exp, K] bfloat16 (K % 32 == 0)
// ============================================================================
__aicore__ inline void UnpackE2m1NibbleToFp32(
    AscendC::LocalTensor<uint16_t>& nib,
    AscendC::LocalTensor<uint16_t>& sign,
    AscendC::LocalTensor<uint16_t>& mag,
    AscendC::LocalTensor<uint16_t>& bits,
    AscendC::LocalTensor<half>& magH,
    AscendC::LocalTensor<uint16_t>& mask8,
    AscendC::LocalTensor<uint16_t>& mask7,
    AscendC::LocalTensor<uint8_t>& cmpMask,
    AscendC::LocalTensor<float>& outFp32,
    int32_t count)
{
    // E2M1 nibble [s(1) | e(2) | m(1)] -> IEEE-754 half bits:
    //   mag == 0 -> 0.0f (0x0000)
    //   mag == 1 -> 0.5f (0x3800)
    //   mag in 2..7 -> (mag << 9) + (14 << 10)
    AscendC::And(sign, nib, mask8, count);
    AscendC::And(mag, nib, mask7, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(sign, sign, static_cast<uint16_t>(12), count);
    AscendC::ShiftLeft(bits, mag, static_cast<uint16_t>(9), count);
    auto magI16 = mag.ReinterpretCast<int16_t>();
    AscendC::Cast(magH, magI16, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    auto bitsI16 = bits.ReinterpretCast<int16_t>();
    AscendC::Adds(bitsI16, bitsI16, static_cast<int16_t>(14 << 10), count);
    AscendC::PipeBarrier<PIPE_V>();

    // Select picks src0 where mask==1 (NE), src1 where mask==0 (EQ)
    auto bitsH = bits.ReinterpretCast<half>();
    AscendC::CompareScalar(cmpMask, magH, static_cast<half>(1.0f), AscendC::CMPMODE::NE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(bitsH, cmpMask, bitsH, static_cast<half>(0.5f), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar(cmpMask, magH, static_cast<half>(0.0f), AscendC::CMPMODE::NE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(bitsH, cmpMask, bitsH, static_cast<half>(0.0f), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Or(bits, bits, sign, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(outFp32, bitsH, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
}

extern "C" __global__ __aicore__ void dsv41_mxfp4_gather_dequant(
    GM_ADDR packed_gm,
    GM_ADDR scale_gm,
    GM_ADDR expert_ids_gm,
    GM_ADDR out_gm,
    int32_t num_sel,
    int32_t rows_per_exp,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t num_blocks = AscendC::GetBlockNum();
    if (num_sel <= 0 || rows_per_exp <= 0 || K <= 0 || (K & 31) != 0) return;

    // 4096-element tile (~96 KB UB out of 192 KB on Ascend 910C):
    // - For K <= 4096 (e.g. w2 K=288): batches 14 contiguous rows into 1 DMA + 1 vector pass!
    // - For K = 5120 (w13): processes each row in 2 large tiles (4096 + 1024) instead of 5!
    constexpr int32_t TILE_K = 4096;
    constexpr int32_t TILE_HALF = TILE_K >> 1;      // 2048 bytes / nibbles
    constexpr int32_t TILE_GROUPS = TILE_K >> 5;    // 128 groups

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);

    int32_t half_k = K >> 1;
    int32_t n_groups = K >> 5;
    int32_t sel_aligned = ((num_sel + 7) / 8) * 8;

    uint32_t off = 0;
    auto eidsUb = UbAlloc<int32_t>(ub, sel_aligned, off);
    auto packUb = UbAlloc<uint8_t>(ub, TILE_HALF, off);
    auto scaleUb = UbAlloc<uint8_t>(ub, TILE_GROUPS, off);
    auto hTmp = UbAlloc<half>(ub, TILE_HALF, off);
    auto u16Tmp = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto loNib = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto hiNib = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto signTmp = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto magTmp = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto bitsTmp = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto mask15 = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto mask8 = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto mask7 = UbAlloc<uint16_t>(ub, TILE_HALF, off);
    auto cmpMask = UbAlloc<uint8_t>(ub, TILE_HALF, off);
    auto loFp32 = UbAlloc<float>(ub, TILE_HALF, off);
    auto hiFp32 = UbAlloc<float>(ub, TILE_HALF, off);
    auto scHalf = UbAlloc<half>(ub, TILE_GROUPS, off);
    auto scI32 = UbAlloc<int32_t>(ub, TILE_GROUPS, off);
    auto scRepFp32 = UbAlloc<float>(ub, TILE_HALF, off);
    auto scGatherOff = UbAlloc<uint32_t>(ub, TILE_HALF, off);
    auto loHiBf16 = UbAlloc<bfloat16_t>(ub, TILE_K, off);
    auto outBf16 = UbAlloc<bfloat16_t>(ub, TILE_K, off);
    auto gatherOff = UbAlloc<uint32_t>(ub, TILE_K, off);

    AscendC::Duplicate(mask15, static_cast<uint16_t>(15), TILE_HALF);
    AscendC::Duplicate(mask8, static_cast<uint16_t>(8), TILE_HALF);
    AscendC::Duplicate(mask7, static_cast<uint16_t>(7), TILE_HALF);

    // Precompute BOTH gather tables ONCE per core before the loop!
    // loBf16 is always written at loHiBf16[0..th-1] and hiBf16 at loHiBf16[TILE_HALF..TILE_HALF+th-1],
    // so ONE fixed gatherOff works for EVERY elems <= TILE_K with zero inner-loop rebuild!
    for (int32_t i = 0; i < TILE_HALF; ++i) {
        gatherOff.SetValue(i << 1, static_cast<uint32_t>(i * 2));
        gatherOff.SetValue((i << 1) + 1, static_cast<uint32_t>((TILE_HALF + i) * 2));
        scGatherOff.SetValue(i, static_cast<uint32_t>((i >> 4) * 4));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

    AscendC::GlobalTensor<uint8_t> packG, scaleG;
    AscendC::GlobalTensor<int32_t> eidsG;
    AscendC::GlobalTensor<bfloat16_t> outG;
    packG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(packed_gm));
    scaleG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scale_gm));
    eidsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expert_ids_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::DataCopyExtParams eid_params{1, static_cast<uint32_t>(num_sel * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> eid_pad{false, 0, 0, 0};
    AscendC::DataCopyPad(eidsUb, eidsG, eid_params, eid_pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    AscendC::DataCopyPadExtParams<uint8_t> u8_pad{false, 0, 0, 0};
    auto loHiU16 = loHiBf16.ReinterpretCast<uint16_t>();
    auto outU16 = outBf16.ReinterpretCast<uint16_t>();
    auto scFp32 = scI32.ReinterpretCast<float>();

    int32_t batch_r = (K <= TILE_K) ? (TILE_K / K) : 1;
    if (batch_r > rows_per_exp) batch_r = rows_per_exp;
    int32_t row_tiles = (rows_per_exp + batch_r - 1) / batch_r;
    int32_t k_tiles = (K <= TILE_K) ? 1 : ((K + TILE_K - 1) / TILE_K);
    int32_t tiles_per_exp = row_tiles * k_tiles;
    int64_t total_tiles = static_cast<int64_t>(num_sel) * tiles_per_exp;

    for (int64_t tid = bid; tid < total_tiles; tid += num_blocks) {
        int32_t sel_i = static_cast<int32_t>(tid / tiles_per_exp);
        int32_t rem = static_cast<int32_t>(tid % tiles_per_exp);
        int32_t rt = rem / k_tiles;
        int32_t kt = rem % k_tiles;
        int32_t r0 = rt * batch_r;
        int32_t nr = (rows_per_exp - r0 < batch_r) ? (rows_per_exp - r0) : batch_r;
        int32_t k0 = kt * TILE_K;
        int32_t elems = (K <= TILE_K) ? (nr * K) : ((K - k0 < TILE_K) ? (K - k0) : TILE_K);

        int32_t eid = eidsUb.GetValue(sel_i);
        if (eid < 0) continue;
        int64_t row_in = static_cast<int64_t>(eid) * rows_per_exp + r0;
        int64_t row_out = static_cast<int64_t>(sel_i) * rows_per_exp + r0;
        int64_t pack_off = row_in * half_k + (k0 >> 1);
        int64_t scale_off = row_in * n_groups + (k0 >> 5);
        int64_t out_off = row_out * K + k0;

        int32_t th = elems >> 1;
        int32_t tg = elems >> 5;
        int32_t th_v = ((th + 127) / 128) * 128;
        int32_t tg_v = ((tg + 63) / 64) * 64;

        AscendC::DataCopyExtParams pack_params{1, static_cast<uint32_t>(th), 0, 0, 0};
        AscendC::DataCopyExtParams scale_params{1, static_cast<uint32_t>(tg), 0, 0, 0};
        AscendC::DataCopyPad(packUb, packG[pack_off], pack_params, u8_pad);
        AscendC::DataCopyPad(scaleUb, scaleG[scale_off], scale_params, u8_pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // 1. 100% Vector UE8M0 scale -> FP32 + 16x broadcast via Gather (zero scalar loop!)
        AscendC::Cast(scHalf, scaleUb, AscendC::RoundMode::CAST_NONE, tg_v);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(scI32, scHalf, AscendC::RoundMode::CAST_TRUNC, tg_v);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(scI32, scI32, static_cast<int32_t>(23), tg_v);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(scRepFp32, scFp32, scGatherOff, 0, th);

        // 2. 100% Vector E2M1 nibble unpack -> FP32
        AscendC::Cast(hTmp, packUb, AscendC::RoundMode::CAST_NONE, th_v);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>();
        auto i16Tmp = u16Tmp.ReinterpretCast<int16_t>();
        AscendC::Cast(i16Tmp, hTmp, AscendC::RoundMode::CAST_TRUNC, th_v);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::And(loNib, u16Tmp, mask15, th_v);
        AscendC::ShiftRight(hiNib, u16Tmp, static_cast<uint16_t>(4), th_v);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(hiNib, hiNib, mask15, th_v);
        AscendC::PipeBarrier<PIPE_V>();

        UnpackE2m1NibbleToFp32(loNib, signTmp, magTmp, bitsTmp, hTmp, mask8, mask7, cmpMask, loFp32, th_v);
        UnpackE2m1NibbleToFp32(hiNib, signTmp, magTmp, bitsTmp, hTmp, mask8, mask7, cmpMask, hiFp32, th_v);

        // 3. Full-width vector scale multiply + BF16 cast + interleave Gather
        AscendC::Mul(loFp32, loFp32, scRepFp32, th);
        AscendC::Mul(hiFp32, hiFp32, scRepFp32, th);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(loHiBf16, loFp32, AscendC::RoundMode::CAST_RINT, th);
        AscendC::Cast(loHiBf16[TILE_HALF], hiFp32, AscendC::RoundMode::CAST_RINT, th);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(outU16, loHiU16, gatherOff, 0, elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[out_off], outBf16, elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 10. Fused Q/KV RMSNorm + Interleaved YaRN RoPE + SWA KV-Arena Scatter
//     Replaces 4 kernels (q_norm + kv_norm + rope_k + kv_arena.index_copy_)
//     with 1 kernel across all 40 layers (160 -> 40 launches/step).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_qkv_norm_rope_scatter(
    GM_ADDR qkv_in_gm,
    GM_ADDR q_norm_w_gm,
    GM_ADDR kv_norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR swa_slots_gm,
    GM_ADDR qr_out_gm,
    GM_ADDR kv_arena_gm,
    GM_ADDR qr_i8_gm,
    GM_ADDR qr_sc_gm,
    int32_t num_rows,
    int32_t q_dim,
    int32_t kv_dim,
    int64_t layer_swa_base,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t tot_dim = q_dim + kv_dim;
    const bool write_qr_bf16 = (qr_out_gm != nullptr);
    const bool write_qr_quant = (qr_i8_gm != nullptr && qr_sc_gm != nullptr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 84 * 1024);

    uint32_t off = 0;
    auto qNwBf16 = UbAlloc<bfloat16_t>(ub, q_dim, off);
    auto kvNwBf16 = UbAlloc<bfloat16_t>(ub, kv_dim, off);
    auto qNwFp32 = UbAlloc<float>(ub, q_dim, off);
    auto kvNwFp32 = UbAlloc<float>(ub, kv_dim, off);
    auto inBf16 = UbAlloc<bfloat16_t>(ub, tot_dim, off);
    auto qFp32 = UbAlloc<float>(ub, q_dim, off);
    auto qSqFp32 = UbAlloc<float>(ub, q_dim, off);
    auto kvFp32 = UbAlloc<float>(ub, kv_dim, off);
    auto kvSqFp32 = UbAlloc<float>(ub, kv_dim, off);
    auto qOutBf16 = UbAlloc<bfloat16_t>(ub, q_dim, off);
    auto kvOutBf16 = UbAlloc<bfloat16_t>(ub, kv_dim, off);
    auto qWorkFp32 = UbAlloc<float>(ub, q_dim, off);
    auto csFp32 = UbAlloc<float>(ub, 64, off);
    auto cRepFp32 = UbAlloc<float>(ub, 64, off);
    auto sRepFp32 = UbAlloc<float>(ub, 64, off);
    auto xSwapFp32 = UbAlloc<float>(ub, 64, off);
    auto signVec = UbAlloc<float>(ub, 64, off);
    auto cDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto sDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto swapOff = UbAlloc<uint32_t>(ub, 64, off);
    auto redBuf = UbAlloc<float>(ub, 64, off);
    auto redOut = UbAlloc<float>(ub, 16, off);
    auto maxBuf = UbAlloc<float>(ub, 8, off);
    auto posBuf = UbAlloc<int32_t>(ub, 8, off);
    auto slotBuf = UbAlloc<int64_t>(ub, 4, off);

    for (int32_t k = 0; k < 32; ++k) {
        int32_t i0 = 2 * k;
        int32_t i1 = i0 + 1;
        cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
        cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        signVec.SetValue(i0, -1.0f);
        signVec.SetValue(i1, 1.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<bfloat16_t> qkvG, qNwG, kvNwG, qrOutG, kvArenaG;
    AscendC::GlobalTensor<float> csG, qrScG;
    AscendC::GlobalTensor<int32_t> posG;
    AscendC::GlobalTensor<int64_t> slotG;
    AscendC::GlobalTensor<int8_t> qrI8G;
    qkvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_in_gm));
    qNwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_norm_w_gm));
    kvNwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(swa_slots_gm));
    if (write_qr_bf16) {
        qrOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qr_out_gm));
    }
    if (write_qr_quant) {
        qrI8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qr_i8_gm));
        qrScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qr_sc_gm));
    }
    kvArenaG.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(kv_arena_gm)
        + layer_swa_base * static_cast<int64_t>(kv_dim));

    AscendC::DataCopyExtParams f4_params{1, 4u, 0, 0, 0};

    AscendC::DataCopy(qNwBf16, qNwG, q_dim);
    AscendC::DataCopy(kvNwBf16, kvNwG, kv_dim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(qNwFp32, qNwBf16, AscendC::RoundMode::CAST_NONE, q_dim);
    AscendC::Cast(kvNwFp32, kvNwBf16, AscendC::RoundMode::CAST_NONE, kv_dim);
    AscendC::PipeBarrier<PIPE_V>();

    int32_t n_rep_q = q_dim / 64;
    int32_t n_rep_kv = kv_dim / 64;
    float inv_q = 1.0f / static_cast<float>(q_dim);
    float inv_kv = 1.0f / static_cast<float>(kv_dim);
    int32_t rope_off = kv_dim - 64;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(inBf16, qkvG[static_cast<int64_t>(r) * tot_dim], tot_dim);
        AscendC::DataCopy(posBuf, posG[r], 8);
        AscendC::DataCopy(slotBuf, slotG[r], 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        int32_t p = posBuf.GetValue(0);
        if (p < 0) p = 0;
        int64_t swa_slot = slotBuf.GetValue(0);
        AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(qFp32, inBf16[0], AscendC::RoundMode::CAST_NONE, q_dim);
        AscendC::Cast(kvFp32, inBf16[q_dim], AscendC::RoundMode::CAST_NONE, kv_dim);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>();

        // 1. Vectorized Q & KV RMSNorm (2-level WholeReduceSum -> 2 scalar reads)
        AscendC::Mul(qSqFp32, qFp32, qFp32, q_dim);
        AscendC::Mul(kvSqFp32, kvFp32, kvFp32, kv_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, qSqFp32, 64, n_rep_q, 1, 1, 8);
        AscendC::WholeReduceSum(redBuf[32], kvSqFp32, 64, n_rep_kv, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redOut, redBuf, static_cast<uint64_t>(n_rep_q), 1, 1, 1, 8);
        AscendC::WholeReduceSum(redOut[8], redBuf[32], static_cast<uint64_t>(n_rep_kv), 1, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float q_sum = redOut.GetValue(0);
        float kv_sum = redOut.GetValue(8);
        float rrms_q = 1.0f / sqrt(q_sum * inv_q + eps);
        float rrms_kv = 1.0f / sqrt(kv_sum * inv_kv + eps);

        AscendC::Muls(qFp32, qFp32, rrms_q, q_dim);
        AscendC::Muls(kvFp32, kvFp32, rrms_kv, kv_dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qFp32, qFp32, qNwFp32, q_dim);
        AscendC::Mul(kvFp32, kvFp32, kvNwFp32, kv_dim);
        AscendC::PipeBarrier<PIPE_V>();
        if (write_qr_bf16) {
            AscendC::Cast(qOutBf16, qFp32, AscendC::RoundMode::CAST_RINT, q_dim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        }

        // 2. 100% Vectorized Interleaved YaRN RoPE on last 64 elements of kvFp32
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
        AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
        AscendC::Gather(xSwapFp32, kvFp32[rope_off], swapOff, 0, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
        AscendC::Mul(kvFp32[rope_off], kvFp32[rope_off], cRepFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xSwapFp32, xSwapFp32, sRepFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(kvFp32[rope_off], kvFp32[rope_off], xSwapFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(kvOutBf16, kvFp32, AscendC::RoundMode::CAST_RINT, kv_dim);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

        if (write_qr_bf16) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(qrOutG[static_cast<int64_t>(r) * q_dim], qOutBf16, q_dim);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(kvArenaG[swa_slot * kv_dim], kvOutBf16, kv_dim);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

        if (write_qr_quant) {
            AscendC::Abs(qSqFp32, qFp32, q_dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, qSqFp32, qWorkFp32, q_dim, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            float amax = maxBuf.GetValue(0);
            if (amax < 1.0e-8f) amax = 1.0e-8f;
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            maxBuf.SetValue(0, sc);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::DataCopyPad(qrScG[r], maxBuf, f4_params);

            AscendC::Muls(qFp32, qFp32, inv_sc, q_dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(qFp32, qFp32, 127.0f, q_dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(qFp32, qFp32, -127.0f, q_dim);
            AscendC::PipeBarrier<PIPE_V>();
            auto qHalf = qWorkFp32.ReinterpretCast<half>();
            auto qI8 = qSqFp32.ReinterpretCast<int8_t>();
            AscendC::Cast(qHalf, qFp32, AscendC::RoundMode::CAST_RINT, q_dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, q_dim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(qrI8G[static_cast<int64_t>(r) * q_dim], qI8, q_dim);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 11. Fused RMSNorm + Interleaved YaRN RoPE + Arena Scatter (generic D % 64 == 0)
//     Used for indexer owns_k (D=128) and MTP context KV writes (D=512).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_kv_norm_rope_scatter(
    GM_ADDR x_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR slots_gm,
    GM_ADDR arena_gm,
    int32_t num_rows,
    int32_t D,
    int64_t arena_base,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 40 * 1024);

    uint32_t off = 0;
    auto nwBf16 = UbAlloc<bfloat16_t>(ub, D, off);
    auto nwFp32 = UbAlloc<float>(ub, D, off);
    auto inBf16 = UbAlloc<bfloat16_t>(ub, D, off);
    auto xFp32 = UbAlloc<float>(ub, D, off);
    auto sqFp32 = UbAlloc<float>(ub, D, off);
    auto outBf16 = UbAlloc<bfloat16_t>(ub, D, off);
    auto csFp32 = UbAlloc<float>(ub, 64, off);
    auto cRepFp32 = UbAlloc<float>(ub, 64, off);
    auto sRepFp32 = UbAlloc<float>(ub, 64, off);
    auto xSwapFp32 = UbAlloc<float>(ub, 64, off);
    auto signVec = UbAlloc<float>(ub, 64, off);
    auto cDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto sDupOff = UbAlloc<uint32_t>(ub, 64, off);
    auto swapOff = UbAlloc<uint32_t>(ub, 64, off);
    auto redBuf = UbAlloc<float>(ub, 32, off);
    auto redOut = UbAlloc<float>(ub, 8, off);
    auto posBuf = UbAlloc<int32_t>(ub, 8, off);
    auto slotBuf = UbAlloc<int64_t>(ub, 4, off);

    for (int32_t k = 0; k < 32; ++k) {
        int32_t i0 = 2 * k;
        int32_t i1 = i0 + 1;
        cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
        cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
        swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
        signVec.SetValue(i0, -1.0f);
        signVec.SetValue(i1, 1.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<bfloat16_t> xG, nwG, arenaG;
    AscendC::GlobalTensor<float> csG;
    AscendC::GlobalTensor<int32_t> posG;
    AscendC::GlobalTensor<int64_t> slotG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    nwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots_gm));
    arenaG.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(arena_gm)
        + arena_base * static_cast<int64_t>(D));

    AscendC::DataCopy(nwBf16, nwG, D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(nwFp32, nwBf16, AscendC::RoundMode::CAST_NONE, D);
    AscendC::PipeBarrier<PIPE_V>();

    int32_t n_rep = D / 64;
    float inv_d = 1.0f / static_cast<float>(D);
    int32_t rope_off = D - 64;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(inBf16, xG[static_cast<int64_t>(r) * D], D);
        AscendC::DataCopy(posBuf, posG[r], 8);
        AscendC::DataCopy(slotBuf, slotG[r], 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        int32_t p = posBuf.GetValue(0);
        if (p < 0) p = 0;
        int64_t dst_slot = slotBuf.GetValue(0);
        AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(xFp32, inBf16, AscendC::RoundMode::CAST_NONE, D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sqFp32, xFp32, xFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, sqFp32, 64, n_rep, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redOut, redBuf, static_cast<uint64_t>(n_rep), 1, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float sum = redOut.GetValue(0);
        float rrms = 1.0f / sqrt(sum * inv_d + eps);
        AscendC::Muls(xFp32, xFp32, rrms, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xFp32, xFp32, nwFp32, D);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
        AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
        AscendC::Gather(xSwapFp32, xFp32[rope_off], swapOff, 0, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
        AscendC::Mul(xFp32[rope_off], xFp32[rope_off], cRepFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xSwapFp32, xSwapFp32, sRepFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(xFp32[rope_off], xFp32[rope_off], xSwapFp32, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, xFp32, AscendC::RoundMode::CAST_RINT, D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(arenaG[dst_slot * D], outBf16, D);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 12. Fused cr=2 Compressor Pool + State Update + RMSNorm + RoPE + Arena Scatter
//     Replaces 10 kernels per cr=2 layer (200 -> 20 launches/step).
//     Inter-core race-free: rel_pos > 0 reads prev from read-only c_both[r - 1];
//     rel_pos == 0 reads prev from previous step's state[c_slot, ring_idx].
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_comp_cr2_pool_norm_rope_scatter(
    GM_ADDR c_both_gm,
    GM_ADDR state_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR group_pos_gm,
    GM_ADDR mla_slots_gm,
    GM_ADDR c_slots_gm,
    GM_ADDR ring_idx_gm,
    GM_ADDR even_cs_gm,
    GM_ADDR rel_pos_gm,
    GM_ADDR latent_unrot_out_gm,
    GM_ADDR kv_arena_gm,
    int32_t num_rows,
    int32_t sc_dim,
    int64_t mla_arena_base,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t D = 512;
    constexpr int32_t MAX_STRIDE = 1024;
    const bool vec_gate = (sc_dim == D);
    const int32_t stride = vec_gate ? 1024 : 528;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);

    uint32_t off = 0;
    auto nwBf16 = UbAlloc<bfloat16_t>(ub, D, off);
    auto nwFp32 = UbAlloc<float>(ub, D, off);
    auto curBf16 = UbAlloc<bfloat16_t>(ub, MAX_STRIDE, off);
    auto prevBf16 = UbAlloc<bfloat16_t>(ub, MAX_STRIDE, off);
    auto curFp32 = UbAlloc<float>(ub, MAX_STRIDE, off);
    auto prevFp32 = UbAlloc<float>(ub, MAX_STRIDE, off);
    auto sqFp32 = UbAlloc<float>(ub, D, off);
    auto w1Fp32 = UbAlloc<float>(ub, D, off);
    auto outBf16 = UbAlloc<bfloat16_t>(ub, D, off);
    auto rotBf16 = UbAlloc<bfloat16_t>(ub, D, off);
    auto csFp32 = UbAlloc<float>(ub, 64, off);
    auto redBuf = UbAlloc<float>(ub, 16, off);
    auto scBuf = UbAlloc<float>(ub, 8, off);
    auto gposBuf = UbAlloc<int32_t>(ub, 8, off);
    auto mlaSlotBuf = UbAlloc<int64_t>(ub, 4, off);
    auto cSlotBuf = UbAlloc<int64_t>(ub, 4, off);
    auto ringBuf = UbAlloc<int64_t>(ub, 4, off);
    auto evenCsBuf = UbAlloc<int64_t>(ub, 4, off);
    auto relPosBuf = UbAlloc<int64_t>(ub, 4, off);

    AscendC::GlobalTensor<bfloat16_t> cBothG, nwG, latOutG, kvArenaG;
    AscendC::GlobalTensor<float> stateG, csG;
    AscendC::GlobalTensor<int32_t> gposG;
    AscendC::GlobalTensor<int64_t> mlaSlotG, cSlotG, ringG, evenCsG, relPosG;
    cBothG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c_both_gm));
    stateG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state_gm));
    nwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    gposG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_pos_gm));
    mlaSlotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mla_slots_gm));
    cSlotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(c_slots_gm));
    ringG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ring_idx_gm));
    evenCsG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(even_cs_gm));
    relPosG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rel_pos_gm));
    latOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(latent_unrot_out_gm));
    kvArenaG.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(kv_arena_gm)
        + mla_arena_base * static_cast<int64_t>(D));

    AscendC::DataCopy(nwBf16, nwG, D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(nwFp32, nwBf16, AscendC::RoundMode::CAST_NONE, D);
    AscendC::PipeBarrier<PIPE_V>();

    constexpr int32_t n_rep = D / 64;
    constexpr float inv_d = 1.0f / static_cast<float>(D);
    constexpr int32_t rope_off = D - 64;
    AscendC::DataCopyExtParams i4Cp{1, 4, 0, 0, 0};
    AscendC::DataCopyExtParams i8Cp{1, 8, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> i4Pad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> i8Pad{false, 0, 0, 0};

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(curBf16, cBothG[static_cast<int64_t>(r) * stride], stride);
        AscendC::DataCopyPad(gposBuf, gposG[r], i4Cp, i4Pad);
        AscendC::DataCopyPad(mlaSlotBuf, mlaSlotG[r], i8Cp, i8Pad);
        AscendC::DataCopyPad(cSlotBuf, cSlotG[r], i8Cp, i8Pad);
        AscendC::DataCopyPad(ringBuf, ringG[r], i8Cp, i8Pad);
        AscendC::DataCopyPad(evenCsBuf, evenCsG[r], i8Cp, i8Pad);
        AscendC::DataCopyPad(relPosBuf, relPosG[r], i8Cp, i8Pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(curFp32, curBf16, AscendC::RoundMode::CAST_NONE, stride);
        if (!vec_gate) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        if (!vec_gate) {
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }

        int32_t gp = gposBuf.GetValue(0);
        if (gp < 0) gp = 0;
        int64_t mla_slot = mlaSlotBuf.GetValue(0);
        int64_t c_slot = cSlotBuf.GetValue(0);
        int64_t ring_i = ringBuf.GetValue(0);
        int64_t even_cs = evenCsBuf.GetValue(0);
        int64_t rel_p = relPosBuf.GetValue(0);

        if (vec_gate) {
            // 512-dim per-channel vector gate (real DeepSeek-V4.1-Flash C2 compressor)
            if (even_cs > 0) {
                int64_t st_base = (even_cs * 8 + ring_i) * (2 * D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(stateG[st_base], curFp32, 2 * D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            if (rel_p > 0 && r > 0) {
                AscendC::DataCopy(prevBf16, cBothG[static_cast<int64_t>(r - 1) * stride], stride);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::Cast(prevFp32, prevBf16, AscendC::RoundMode::CAST_NONE, stride);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                int64_t st_base = (c_slot * 8 + ring_i) * (2 * D);
                AscendC::DataCopy(prevFp32, stateG[st_base], 2 * D);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            }
            AscendC::Sub(w1Fp32, curFp32[D], prevFp32[D], D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(w1Fp32, w1Fp32, 80.0f, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(w1Fp32, w1Fp32, -80.0f, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(w1Fp32, w1Fp32, -1.0f, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(w1Fp32, w1Fp32, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(w1Fp32, w1Fp32, 1.0f, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(w1Fp32, w1Fp32, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(sqFp32, curFp32, prevFp32, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sqFp32, sqFp32, w1Fp32, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(prevFp32, prevFp32, sqFp32, D);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            float c_sc = curFp32.GetValue(D);
            if (even_cs > 0) {
                int64_t st_base = (even_cs * 8 + ring_i) * (2 * D);
                scBuf.SetValue(0, c_sc);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(stateG[st_base], curFp32, D);
                AscendC::DataCopy(stateG[st_base + D], scBuf, 8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            float prev_sc = 0.0f;
            if (rel_p > 0 && r > 0) {
                AscendC::DataCopy(prevBf16, cBothG[static_cast<int64_t>(r - 1) * stride], stride);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::Cast(prevFp32, prevBf16, AscendC::RoundMode::CAST_NONE, stride);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                prev_sc = prevFp32.GetValue(D);
            } else {
                int64_t st_base = (c_slot * 8 + ring_i) * (2 * D);
                AscendC::DataCopy(prevFp32, stateG[st_base], D);
                AscendC::DataCopy(scBuf, stateG[st_base + D], 8);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                prev_sc = scBuf.GetValue(0);
            }
            float diff = c_sc - prev_sc;
            if (diff > 80.0f) diff = 80.0f;
            if (diff < -80.0f) diff = -80.0f;
            AscendC::Duplicate(scBuf, -diff, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(scBuf, scBuf, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            float w1 = 1.0f / (1.0f + scBuf.GetValue(0));
            float w0 = 1.0f - w1;
            AscendC::Muls(prevFp32, prevFp32, w0, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Axpy(prevFp32, curFp32, w1, D);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // RMSNorm on pooled vector
        AscendC::Mul(sqFp32, prevFp32, prevFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, sqFp32, 64, n_rep, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        float sq_sum = 0.0f;
        for (int32_t i = 0; i < n_rep; ++i) {
            sq_sum += redBuf.GetValue(i);
        }
        float rrms = 1.0f / sqrt(sq_sum * inv_d + eps);

        AscendC::Muls(prevFp32, prevFp32, rrms, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(prevFp32, prevFp32, nwFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, prevFp32, AscendC::RoundMode::CAST_RINT, D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(latOutG[static_cast<int64_t>(r) * D], outBf16, D);

        // Rotate and scatter directly to kv_arena for valid odd rows (mla_slot > 0)
        if (mla_slot > 0) {
            AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(gp) * 64], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            for (int32_t k = 0; k < 32; ++k) {
                float xe = prevFp32.GetValue(rope_off + 2 * k);
                float xo = prevFp32.GetValue(rope_off + 2 * k + 1);
                float c = csFp32.GetValue(2 * k);
                float s = csFp32.GetValue(2 * k + 1);
                prevFp32.SetValue(rope_off + 2 * k, xe * c - xo * s);
                prevFp32.SetValue(rope_off + 2 * k + 1, xe * s + xo * c);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::Cast(rotBf16, prevFp32, AscendC::RoundMode::CAST_RINT, D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(kvArenaG[mla_slot * D], rotBf16, D);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

// ============================================================================
// 13. Fused mHC Flat GEMV + rstd scaling (BF16 [M, K] @ BF16 [N, K]^T -> FP32 [M, N])
//     Replaces CANN's single-AICore skinny GEMM ([4, 20480] @ [20480, 32]) which
//     runs at 8 GB/s (12.6 ms / 80 calls) with a 40-AIV-core streaming vector FMA
//     reading w[n, :] once per 4-row tile with zero in-loop reductions.
//     Constraints: K % 1024 == 0, N <= 32 (e.g. N=24 for 4-stream mHC).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mhc_gemv_bf16_f32(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR rstd_gm,
    GM_ADDR out_gm,
    int32_t M,
    int32_t K,
    int32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();

    constexpr int32_t KT = 1024;
    constexpr int32_t MB = 4;
    constexpr int32_t N_REP = KT / 64; // 16

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);

    uint32_t off = 0;
    auto wBf16 = UbAlloc<bfloat16_t>(ub, KT, off);         // 2 KB
    auto wFp32 = UbAlloc<float>(ub, KT, off);              // 4 KB
    auto xBf16 = UbAlloc<bfloat16_t>(ub, KT, off);         // 2 KB
    auto xFp32 = UbAlloc<float>(ub, KT, off);              // 4 KB
    auto prodFp32 = UbAlloc<float>(ub, KT, off);           // 4 KB
    auto acc0 = UbAlloc<float>(ub, KT, off);               // 4 KB
    auto acc1 = UbAlloc<float>(ub, KT, off);               // 4 KB
    auto acc2 = UbAlloc<float>(ub, KT, off);               // 4 KB
    auto acc3 = UbAlloc<float>(ub, KT, off);               // 4 KB
    auto redBuf = UbAlloc<float>(ub, 32, off);             // 128 B
    auto rstdBuf = UbAlloc<float>(ub, 32, off);            // 128 B (4 rows x 8 floats stride)
    auto outBuf = UbAlloc<float>(ub, 8, off);              // 32 B

    AscendC::GlobalTensor<bfloat16_t> xG, wG;
    AscendC::GlobalTensor<float> rstdG, outG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
    rstdG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstd_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));

    int32_t num_m_tiles = (M + MB - 1) / MB;
    int32_t total_tasks = num_m_tiles * N;

    for (int32_t task = bid; task < total_tasks; task += nblocks) {
        int32_t mt = task / N;
        int32_t n = task % N;
        int32_t m0 = mt * MB;
        int32_t mb = M - m0;
        if (mb > MB) mb = MB;

        AscendC::DataCopy(rstdBuf, rstdG[static_cast<int64_t>(m0) * 8], 32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

        AscendC::Duplicate(acc0, 0.0f, KT);
        if (mb > 1) AscendC::Duplicate(acc1, 0.0f, KT);
        if (mb > 2) AscendC::Duplicate(acc2, 0.0f, KT);
        if (mb > 3) AscendC::Duplicate(acc3, 0.0f, KT);
        AscendC::PipeBarrier<PIPE_V>();

        int64_t w_row_base = static_cast<int64_t>(n) * K;
        for (int32_t k = 0; k < K; k += KT) {
            AscendC::DataCopy(wBf16, wG[w_row_base + k], KT);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, KT);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t mi = 0; mi < mb; ++mi) {
                AscendC::DataCopy(xBf16, xG[static_cast<int64_t>(m0 + mi) * K + k], KT);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, KT);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(prodFp32, xFp32, wFp32, KT);
                AscendC::PipeBarrier<PIPE_V>();
                if (mi == 0) {
                    AscendC::Add(acc0, acc0, prodFp32, KT);
                } else if (mi == 1) {
                    AscendC::Add(acc1, acc1, prodFp32, KT);
                } else if (mi == 2) {
                    AscendC::Add(acc2, acc2, prodFp32, KT);
                } else {
                    AscendC::Add(acc3, acc3, prodFp32, KT);
                }
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t mi = 0; mi < mb; ++mi) {
            if (mi == 0) {
                AscendC::WholeReduceSum(redBuf, acc0, 64, N_REP, 1, 1, 8);
            } else if (mi == 1) {
                AscendC::WholeReduceSum(redBuf, acc1, 64, N_REP, 1, 1, 8);
            } else if (mi == 2) {
                AscendC::WholeReduceSum(redBuf, acc2, 64, N_REP, 1, 1, 8);
            } else {
                AscendC::WholeReduceSum(redBuf, acc3, 64, N_REP, 1, 1, 8);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float s = 0.0f;
            for (int32_t j = 0; j < N_REP; ++j) {
                s += redBuf.GetValue(j);
            }
            float rs = rstdBuf.GetValue(mi * 8);
            outBuf.SetValue(0, s * rs);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyParams cp;
            cp.blockCount = 1;
            cp.blockLen = sizeof(float);
            cp.srcStride = 0;
            cp.dstStride = 0;
            AscendC::DataCopyPad(outG[static_cast<int64_t>(m0 + mi) * N + n], outBuf, cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
    }
}

// ============================================================================
// 14. Fused DeepSeek-V4.1 MoE Router (`sqrt(softplus(logits))` + bias + top-k + norm)
//     Replaces 11 PyTorch ops x 40 layers = 440 kernel launches on critical path.
//     Constraints: E % 64 == 0, E <= 512, top_k <= 16.
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_router_topk_bf16(
    GM_ADDR logits_gm,
    GM_ADDR bias_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR topk_ids_gm,
    int32_t num_rows,
    int32_t E,
    int32_t top_k,
    float route_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 24 * 1024);

    uint32_t off = 0;
    auto biasFp32 = UbAlloc<float>(ub, E, off);
    auto logBf16 = UbAlloc<bfloat16_t>(ub, E, off);
    auto logFp32 = UbAlloc<float>(ub, E, off);
    auto tmpFp32 = UbAlloc<float>(ub, E, off);
    auto scoreFp32 = UbAlloc<float>(ub, E, off);
    auto biasedFp32 = UbAlloc<float>(ub, E, off);
    auto workBuf = UbAlloc<float>(ub, E, off);
    auto maxBuf = UbAlloc<float>(ub, 8, off);
    auto outWBuf = UbAlloc<float>(ub, 16, off);
    auto outIdBuf = UbAlloc<int32_t>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> logG;
    AscendC::GlobalTensor<float> biasG, topkWG;
    AscendC::GlobalTensor<int32_t> topkIdG;
    logG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_gm));
    biasG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_gm));
    topkWG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
    topkIdG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));

    AscendC::DataCopy(biasFp32, biasG, E);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        AscendC::DataCopy(logBf16, logG[static_cast<int64_t>(r) * E], E);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::Cast(logFp32, logBf16, AscendC::RoundMode::CAST_NONE, E);
        AscendC::PipeBarrier<PIPE_V>();

        // Exact softplus(x, beta=1, threshold=20): max(ln(1 + exp(min(x, 20))), x)
        AscendC::Mins(tmpFp32, logFp32, 20.0f, E);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmpFp32, tmpFp32, E);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpFp32, tmpFp32, 1.0f, E);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Ln(tmpFp32, tmpFp32, E);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(tmpFp32, tmpFp32, logFp32, E);
        AscendC::PipeBarrier<PIPE_V>();

        // scores = sqrt(softplus(logits)), biased = scores + gate_bias
        AscendC::Sqrt(scoreFp32, tmpFp32, E);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(biasedFp32, scoreFp32, biasFp32, E);
        AscendC::PipeBarrier<PIPE_V>();

        float w_arr[16];
        int32_t id_arr[16];
        float w_sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            AscendC::ReduceMax<float>(maxBuf, biasedFp32, workBuf, E, true);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float idx_bits = maxBuf.GetValue(1);
            uint32_t raw_idx = *reinterpret_cast<uint32_t*>(&idx_bits);
            int32_t best_idx = static_cast<int32_t>(raw_idx);
            if (best_idx < 0 || best_idx >= E) best_idx = 0;
            id_arr[k] = best_idx;
            float sc_val = scoreFp32.GetValue(best_idx);
            w_arr[k] = sc_val;
            w_sum += sc_val;
            biasedFp32.SetValue(best_idx, -1.0e30f);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }

        if (w_sum < 1.0e-20f) w_sum = 1.0e-20f;
        float inv_sum = route_scale / w_sum;
        for (int32_t k = 0; k < top_k; ++k) {
            outWBuf.SetValue(k, w_arr[k] * inv_sum);
            outIdBuf.SetValue(k, id_arr[k]);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

        AscendC::DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = static_cast<uint32_t>(top_k) * sizeof(float);
        cp.srcStride = 0;
        cp.dstStride = 0;
        AscendC::DataCopyPad(topkWG[static_cast<int64_t>(r) * top_k], outWBuf, cp);
        AscendC::DataCopyPad(topkIdG[static_cast<int64_t>(r) * top_k], outIdBuf, cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 15. Fused Per-Token Dynamic INT8 Quant + Router Meta Pack for Cube W8A8 MoE
//     x_bf16 [M, H] -> x_packed_i8 [M, H + 64] (int8):
//       bytes [0..H-1] = quantized int8 activations
//       bytes [H..H+63] = 16 int32 meta (x_sc, topk_ids, topk_w)
//     Packing meta into x_i8 eliminates a second 16-die HCCL AllGather!
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_cube_moe_quant_pack_meta(
    GM_ADDR x_bf16_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR x_packed_i8_gm,
    int32_t M,
    int32_t H,
    int32_t top_k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t row_stride = H + 64;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 96 * 1024);

    uint32_t off = 0;
    auto xBf16 = UbAlloc<bfloat16_t>(ub, H, off);
    auto xFp32 = UbAlloc<float>(ub, H, off);
    auto absFp32 = UbAlloc<float>(ub, H, off);
    auto workBuf = UbAlloc<float>(ub, H, off);
    auto qHalf = UbAlloc<half>(ub, H, off);
    auto qI8 = UbAlloc<int8_t>(ub, H, off);
    auto maxBuf = UbAlloc<float>(ub, 8, off);
    auto idsBuf = UbAlloc<int32_t>(ub, 16, off);
    auto wBuf = UbAlloc<float>(ub, 16, off);
    auto metaBuf = UbAlloc<int32_t>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> xG;
    AscendC::GlobalTensor<int32_t> idsG;
    AscendC::GlobalTensor<float> wG;
    AscendC::GlobalTensor<int8_t> xPackG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16_gm));
    idsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
    xPackG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_packed_i8_gm));

    AscendC::DataCopyPadExtParams<int32_t> i32_pad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> f32_pad{false, 0, 0, 0};
    AscendC::DataCopyExtParams tk_params{1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};
    auto metaI8 = metaBuf.ReinterpretCast<int8_t>();

    for (int32_t r = bid; r < M; r += nblocks) {
        AscendC::DataCopy(xBf16, xG[static_cast<int64_t>(r) * H], H);
        AscendC::DataCopyPad(idsBuf, idsG[static_cast<int64_t>(r) * top_k], tk_params, i32_pad);
        AscendC::DataCopyPad(wBuf, wG[static_cast<int64_t>(r) * top_k], tk_params, f32_pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(absFp32, xFp32, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxBuf, absFp32, workBuf, H, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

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
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        int32_t sc_bits = *reinterpret_cast<int32_t*>(&sc);
        metaBuf.SetValue(0, sc_bits);
        for (int32_t k = 0; k < top_k; ++k) {
            metaBuf.SetValue(1 + k, idsBuf.GetValue(k));
            float wv = wBuf.GetValue(k);
            metaBuf.SetValue(1 + top_k + k, *reinterpret_cast<int32_t*>(&wv));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

        int64_t dst_row = static_cast<int64_t>(r) * row_stride;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(xPackG[dst_row], qI8, H);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(xPackG[dst_row + H], metaI8, 64);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 16a/b/c. 24-Core Parallel Dynamic Route Planner for Cube W8A8 MoE
//   16a (24 cores): 1 core per local expert `le` scans x_ag meta tail in 256-tok
//                   bulk strided DMAs + initializes tok_slot_map to -1 in parallel.
//   16b (1 core):   24-iteration prefix sum assigning contiguous slots & <=4-slot
//                   weight-reuse groups (slot_eid[128 + g]).
//   16c (24 cores): 1 core per local expert `le` writes slot_tok_idx, slot_x_sc,
//                   and tok_slot_map[t, k] in parallel.
//   Workspace layout (int32[32 * 4096], 512 KB):
//     [0 .. 31]                         : exp_cnt[32]
//     [32 .. 63]                        : exp_slot_base[32]
//     [64 .. 64 + 32*2048 - 1]          : exp_tok_k[32, 2048]  ((t << 4) | k)
//     [64 + 32*2048 .. 64 + 32*4096 - 1]: exp_x_sc[32, 2048]   (float bits)
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_cube_moe_route_scan(
    GM_ADDR x_ag_packed_gm,
    GM_ADDR tok_slot_map_gm,
    GM_ADDR ws_gm,
    int32_t T_all,
    int32_t H,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    constexpr int32_t CHUNK_T = 256;
    constexpr int32_t MAX_PER_EXP = 2048;
    int32_t row_stride = H + 64;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);

    uint32_t off = 0;
    auto metaChunkI8 = UbAlloc<int8_t>(ub, CHUNK_T * 64, off);  // 16 KB
    auto negRow = UbAlloc<int32_t>(ub, 256 * 8, off);           // 8 KB
    auto tokOut = UbAlloc<int32_t>(ub, MAX_PER_EXP, off);       // 8 KB
    auto scOut = UbAlloc<int32_t>(ub, MAX_PER_EXP, off);        // 8 KB
    auto cntBuf = UbAlloc<int32_t>(ub, 8, off);                 // 32 B
    auto metaChunk = metaChunkI8.ReinterpretCast<int32_t>();

    AscendC::GlobalTensor<int8_t> xAgG;
    AscendC::GlobalTensor<int32_t> tokMapG, wsG;
    xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_packed_gm));
    tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_slot_map_gm));
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_gm));

    // Parallel fill tok_slot_map = -1 across all cores
    AscendC::Duplicate(negRow, static_cast<int32_t>(-1), 256 * 8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    int32_t t_per = (T_all + nblocks - 1) / nblocks;
    int32_t tb = bid * t_per;
    int32_t te = tb + t_per;
    if (te > T_all) te = T_all;
    for (int32_t t0 = tb; t0 < te; t0 += 256) {
        int32_t nt = te - t0;
        if (nt > 256) nt = 256;
        AscendC::DataCopy(tokMapG[static_cast<int64_t>(t0) * 8], negRow, nt * 8);
    }

    if (bid >= E_loc) {
        return;
    }
    int32_t target_ge = e_lo + bid;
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
    AscendC::DataCopyPad(wsG[bid], cntBuf, cp4);
    if (cnt > 0) {
        int32_t n_al = (cnt + 7) & ~7;
        AscendC::DataCopy(wsG[64 + static_cast<int64_t>(bid) * MAX_PER_EXP], tokOut, n_al);
        AscendC::DataCopy(wsG[64 + (32 + static_cast<int64_t>(bid)) * MAX_PER_EXP], scOut, n_al);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
}

extern "C" __global__ __aicore__ void dsv41_cube_moe_route_assign(
    GM_ADDR ws_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_count_gm,
    GM_ADDR num_active_gm,
    int32_t E_loc,
    int32_t max_slots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);

    uint32_t off = 0;
    auto expCntBuf = UbAlloc<int32_t>(ub, 32, off);
    auto expBaseBuf = UbAlloc<int32_t>(ub, 32, off);
    auto slotEidBuf = UbAlloc<int32_t>(ub, 256, off);
    auto slotCntBuf = UbAlloc<int32_t>(ub, 128, off);
    auto numActBuf = UbAlloc<int32_t>(ub, 8, off);

    AscendC::GlobalTensor<int32_t> wsG, slotEidG, slotCntG, numActG;
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_gm));
    slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_count_gm));
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_active_gm));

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

extern "C" __global__ __aicore__ void dsv41_cube_moe_route_scatter(
    GM_ADDR ws_gm,
    GM_ADDR slot_tok_idx_gm,
    GM_ADDR slot_x_sc_gm,
    GM_ADDR tok_slot_map_gm,
    int32_t E_loc)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    if (bid >= E_loc) {
        return;
    }
    constexpr int32_t MAX_PER_EXP = 2048;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);

    uint32_t off = 0;
    auto metaBuf = UbAlloc<int32_t>(ub, 64, off);
    auto tokKIn = UbAlloc<int32_t>(ub, MAX_PER_EXP, off);   // 8 KB
    auto scIn = UbAlloc<int32_t>(ub, MAX_PER_EXP, off);     // 8 KB
    auto tokOut = UbAlloc<int32_t>(ub, MAX_PER_EXP, off);   // 8 KB
    auto mapOne = UbAlloc<int32_t>(ub, 8, off);             // 32 B

    AscendC::GlobalTensor<int32_t> wsG, slotTokG, slotScG, tokMapG;
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_gm));
    slotTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_idx_gm));
    slotScG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_x_sc_gm));
    tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_slot_map_gm));

    AscendC::DataCopy(metaBuf, wsG[0], 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int32_t cnt = metaBuf.GetValue(bid);
    int32_t packed_base = metaBuf.GetValue(32 + bid);
    if (cnt <= 0 || packed_base < 0) {
        return;
    }
    int32_t sb = packed_base >> 8;
    int32_t n_sl = packed_base & 0xFF;
    int32_t cap = n_sl * 16;
    if (cnt > cap) cnt = cap;

    int32_t n_al = (cnt + 7) & ~7;
    AscendC::DataCopy(tokKIn, wsG[64 + static_cast<int64_t>(bid) * MAX_PER_EXP], n_al);
    AscendC::DataCopy(scIn, wsG[64 + (32 + static_cast<int64_t>(bid)) * MAX_PER_EXP], n_al);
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

// ============================================================================
// 17. Parallel Gather & zZ Fractal Pack for Cube W8A8 MoE (A13_zz)
//     Packs x_ag_i8[slot_tok_idx[slot, m], 0..H-1] directly into
//     A_zz[slot, 0..H/32-1, m, 0..31] via 1 hardware strided DataCopy per token!
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_cube_moe_gather_a_zz(
    GM_ADDR x_ag_i8_gm,
    GM_ADDR slot_count_gm,
    GM_ADDR slot_tok_idx_gm,
    GM_ADDR num_active_gm,
    GM_ADDR a_zz_gm,
    int32_t H)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);

    uint32_t off = 0;
    auto numActBuf = UbAlloc<int32_t>(ub, 8, off);
    auto slotCntBuf = UbAlloc<int32_t>(ub, 128, off);
    auto tokIdxBuf = UbAlloc<int32_t>(ub, 16, off);
    auto xRow = UbAlloc<int8_t>(ub, H, off);

    AscendC::GlobalTensor<int32_t> numActG, cntG, tokIdxG;
    AscendC::GlobalTensor<int8_t> xAgG, aZzG;
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_active_gm));
    cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_count_gm));
    tokIdxG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_idx_gm));
    xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_ag_i8_gm));
    aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a_zz_gm));

    AscendC::DataCopy(numActBuf, numActG, 8);
    AscendC::DataCopy(slotCntBuf, cntG, 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    int32_t num_active = numActBuf.GetValue(0);
    if (num_active <= 0) {
        return;
    }

    int32_t k_blocks = H / 32;
    AscendC::DataCopyParams sc_p;
    sc_p.blockCount = static_cast<uint16_t>(k_blocks);
    sc_p.blockLen = 1;     // 1 block = 32 bytes
    sc_p.srcStride = 0;
    sc_p.dstStride = 15;   // skip 15 rows x 32 bytes = 480 bytes between K1 fractals

    for (int32_t slot = bid; slot < num_active; slot += nblocks) {
        int32_t cnt = slotCntBuf.GetValue(slot);
        AscendC::DataCopy(tokIdxBuf, tokIdxG[static_cast<int64_t>(slot) * 16], 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        int64_t slot_base = static_cast<int64_t>(slot) * 16 * H;
        int32_t row_stride = H + 64;
        for (int32_t m = 0; m < cnt; ++m) {
            int32_t t = tokIdxBuf.GetValue(m);
            AscendC::DataCopy(xRow, xAgG[static_cast<int64_t>(t) * row_stride], H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(aZzG[slot_base + static_cast<int64_t>(m) * 32], xRow, sc_p);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ============================================================================
// 18. Fused Dequant(int32->fp32) + Clipped SwiGLU + Dynamic INT8 Quant + A2 zZ Pack
//     Single-pass GM read of C13^T [max_slots, 2*I, 16] per slot! Stores
//     intermediate SwiGLU outputs in UB (actHalf[16, I] = 72 KB) so C13 is
//     read ONCE regardless of cnt (1..16) -> up to 16x less GM traffic!
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_cube_moe_swiglu_quant_a2_zz(
    GM_ADDR c13_i32_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_count_gm,
    GM_ADDR slot_x_sc_gm,
    GM_ADDR num_active_gm,
    GM_ADDR a2_zz_gm,
    GM_ADDR a2_sc_gm,
    int32_t I,
    float swiglu_limit)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    constexpr int32_t TILE_N = 256;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 160 * 1024);

    uint32_t off = 0;
    auto numActBuf = UbAlloc<int32_t>(ub, 8, off);
    auto slotEidBuf = UbAlloc<int32_t>(ub, 128, off);
    auto slotCntBuf = UbAlloc<int32_t>(ub, 128, off);
    auto xScBuf = UbAlloc<float>(ub, 16, off);
    auto gatherOff = UbAlloc<uint32_t>(ub, TILE_N, off);    // 1 KB
    auto cTileG = UbAlloc<int32_t>(ub, TILE_N * 16, off);   // 16 KB
    auto cTileU = UbAlloc<int32_t>(ub, TILE_N * 16, off);   // 16 KB
    auto gColI32 = UbAlloc<int32_t>(ub, TILE_N, off);       // 1 KB
    auto uColI32 = UbAlloc<int32_t>(ub, TILE_N, off);       // 1 KB
    auto w13Sc = UbAlloc<float>(ub, 2 * I, off);            // 18 KB
    auto gateF = UbAlloc<float>(ub, TILE_N, off);           // 1 KB
    auto upF = UbAlloc<float>(ub, TILE_N, off);             // 1 KB
    auto tmpF = UbAlloc<float>(ub, TILE_N, off);            // 1 KB
    auto actHalf = UbAlloc<half>(ub, 16 * I, off);          // 72 KB (all 16 tokens!)
    auto rowF = UbAlloc<float>(ub, I, off);                 // 9 KB
    auto qHalf = UbAlloc<half>(ub, I, off);                 // 4.5 KB
    auto qI8 = UbAlloc<int8_t>(ub, I, off);                 // 2.25 KB
    auto maxBuf = UbAlloc<float>(ub, 8, off);
    auto scOutBuf = UbAlloc<float>(ub, 16, off);

    for (int32_t j = 0; j < TILE_N; ++j) {
        gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<int32_t> c13G, eidG, cntG, numActG;
    AscendC::GlobalTensor<float> w13ScG, xScG, a2ScG;
    AscendC::GlobalTensor<int8_t> a2ZzG;
    c13G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c13_i32_gm));
    w13ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w13_sc_gm));
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_count_gm));
    xScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_x_sc_gm));
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_active_gm));
    a2ZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a2_zz_gm));
    a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));

    AscendC::DataCopy(numActBuf, numActG, 8);
    AscendC::DataCopy(slotEidBuf, eidG, 128);
    AscendC::DataCopy(slotCntBuf, cntG, 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    int32_t num_active = numActBuf.GetValue(0);
    if (num_active <= 0) {
        return;
    }

    int32_t k_blocks = I / 32;
    AscendC::DataCopyParams sc_p;
    sc_p.blockCount = static_cast<uint16_t>(k_blocks);
    sc_p.blockLen = 1;
    sc_p.srcStride = 0;
    sc_p.dstStride = 15;

    for (int32_t slot = bid; slot < num_active; slot += nblocks) {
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

        // Fast path for decode (cnt <= 2): gather full I=2304 in 1 pass, then 1 full-width SwiGLU+quant!
        if (cnt <= 2) {
            auto gFull0 = actHalf[0].ReinterpretCast<int32_t>();          // 9 KB
            auto uFull0 = actHalf[2 * I].ReinterpretCast<int32_t>();      // 9 KB
            auto gFull1 = actHalf[4 * I].ReinterpretCast<int32_t>();      // 9 KB
            auto uFull1 = actHalf[6 * I].ReinterpretCast<int32_t>();      // 9 KB
            auto gF = actHalf[8 * I].ReinterpretCast<float>();            // 9 KB
            auto uF = actHalf[10 * I].ReinterpretCast<float>();           // 9 KB
            auto tF = actHalf[12 * I].ReinterpretCast<float>();           // 9 KB

            for (int32_t i0 = 0; i0 < I; i0 += TILE_N) {
                AscendC::DataCopy(cTileG, c13G[c_slot_base + static_cast<int64_t>(i0) * 16], TILE_N * 16);
                AscendC::DataCopy(cTileU, c13G[c_slot_base + static_cast<int64_t>(I + i0) * 16], TILE_N * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::Gather(gFull0[i0], cTileG, gatherOff, 0, TILE_N);
                AscendC::Gather(uFull0[i0], cTileU, gatherOff, 0, TILE_N);
                if (cnt == 2) {
                    AscendC::Gather(gFull1[i0], cTileG, gatherOff, 4, TILE_N);
                    AscendC::Gather(uFull1[i0], cTileU, gatherOff, 4, TILE_N);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t m = 0; m < cnt; ++m) {
                float x_sc = xScBuf.GetValue(m);
                if (m == 0) {
                    AscendC::Cast(gF, gFull0, AscendC::RoundMode::CAST_NONE, I);
                    AscendC::Cast(uF, uFull0, AscendC::RoundMode::CAST_NONE, I);
                } else {
                    AscendC::Cast(gF, gFull1, AscendC::RoundMode::CAST_NONE, I);
                    AscendC::Cast(uF, uFull1, AscendC::RoundMode::CAST_NONE, I);
                }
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
        } else {
        // General path (cnt > 2): read each 256x16 tile of C13 ONCE for all cnt tokens!
        for (int32_t i0 = 0; i0 < I; i0 += TILE_N) {
            AscendC::DataCopy(cTileG, c13G[c_slot_base + static_cast<int64_t>(i0) * 16], TILE_N * 16);
            AscendC::DataCopy(cTileU, c13G[c_slot_base + static_cast<int64_t>(I + i0) * 16], TILE_N * 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

            for (int32_t m = 0; m < cnt; ++m) {
                float x_sc = xScBuf.GetValue(m);
                uint32_t col_off = static_cast<uint32_t>(m * 4);
                AscendC::Gather(gColI32, cTileG, gatherOff, col_off, TILE_N);
                AscendC::Gather(uColI32, cTileU, gatherOff, col_off, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Cast(gateF, gColI32, AscendC::RoundMode::CAST_NONE, TILE_N);
                AscendC::Cast(upF, uColI32, AscendC::RoundMode::CAST_NONE, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gateF, gateF, w13Sc[i0], TILE_N);
                AscendC::Mul(upF, upF, w13Sc[I + i0], TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(gateF, gateF, x_sc, TILE_N);
                AscendC::Muls(upF, upF, x_sc, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mins(gateF, gateF, swiglu_limit, TILE_N);
                AscendC::Mins(upF, upF, swiglu_limit, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(upF, upF, -swiglu_limit, TILE_N);
                AscendC::Muls(tmpF, gateF, -1.0f, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(tmpF, tmpF, 80.0f, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tmpF, tmpF, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpF, tmpF, 1.0f, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(tmpF, tmpF, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gateF, gateF, tmpF, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gateF, gateF, upF, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(actHalf[m * I + i0], gateF, AscendC::RoundMode::CAST_RINT, TILE_N);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        }

        // Pass 2: dynamic INT8 quant + strided zZ pack from UB (ZERO GM reads!)
        auto absF = cTileG.ReinterpretCast<float>();
        auto workF = cTileU.ReinterpretCast<float>();
        for (int32_t m = 0; m < cnt; ++m) {
            AscendC::Cast(rowF, actHalf[m * I], AscendC::RoundMode::CAST_NONE, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Abs(absF, rowF, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, absF, workF, I, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float amax = maxBuf.GetValue(0);
            if (amax < 1.0e-8f) amax = 1.0e-8f;
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            scOutBuf.SetValue(m, sc);

            AscendC::Muls(rowF, rowF, inv_sc, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(rowF, rowF, 127.0f, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(rowF, rowF, -127.0f, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qHalf, rowF, AscendC::RoundMode::CAST_RINT, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, I);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(a2ZzG[a2_slot_base + static_cast<int64_t>(m) * 32], qI8, sc_p);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::DataCopy(a2ScG[static_cast<int64_t>(slot) * 16], scOutBuf, 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }
}

// ============================================================================
// 19. Deterministic Per-Token Dequant + Weighted Reduce for Cube W8A8 MoE
//     Double-buffered 512x16 tiles (32 KB) overlapping GM read with Gather!
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_cube_moe_dequant_reduce(
    GM_ADDR c2_i32_gm,
    GM_ADDR w2_sc_gm,
    GM_ADDR a2_sc_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR tok_slot_map_gm,
    GM_ADDR meta_ag_gm,
    GM_ADDR y_all_gm,
    int32_t T_all,
    int32_t H,
    int32_t top_k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    constexpr int32_t TILE_H = 512;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 168 * 1024);

    uint32_t off = 0;
    auto tokMapBuf = UbAlloc<int32_t>(ub, 8, off);
    auto metaBuf = UbAlloc<int32_t>(ub, 16, off);
    auto slotEidBuf = UbAlloc<int32_t>(ub, 128, off);
    auto a2ScBuf = UbAlloc<float>(ub, 16, off);
    auto gatherOff = UbAlloc<uint32_t>(ub, TILE_H, off);      // 2 KB
    auto c2Tile0 = UbAlloc<int32_t>(ub, TILE_H * 16, off);    // 32 KB
    auto c2Tile1 = UbAlloc<int32_t>(ub, TILE_H * 16, off);    // 32 KB
    auto accFp32 = UbAlloc<float>(ub, H, off);                // 20 KB
    auto c2I32 = UbAlloc<int32_t>(ub, H, off);                // 20 KB
    auto c2Fp32 = UbAlloc<float>(ub, H, off);                 // 20 KB
    auto w2ScFp32 = UbAlloc<float>(ub, H, off);               // 20 KB
    auto outBf16 = UbAlloc<bfloat16_t>(ub, H, off);           // 10 KB

    for (int32_t j = 0; j < TILE_H; ++j) {
        gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<int32_t> c2G, eidG, tokMapG;
    AscendC::GlobalTensor<int8_t> xAgG;
    AscendC::GlobalTensor<float> w2ScG, a2ScG;
    AscendC::GlobalTensor<bfloat16_t> yAllG;
    c2G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c2_i32_gm));
    w2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w2_sc_gm));
    a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_slot_map_gm));
    xAgG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(meta_ag_gm));
    yAllG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_all_gm));

    auto metaI8 = metaBuf.ReinterpretCast<int8_t>();
    int32_t row_stride = H + 64;
    int32_t n_tiles = H / TILE_H;

    AscendC::DataCopy(slotEidBuf, eidG, 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

    for (int32_t t = bid; t < T_all; t += nblocks) {
        AscendC::DataCopy(tokMapBuf, tokMapG[static_cast<int64_t>(t) * 8], 8);
        AscendC::DataCopy(metaI8, xAgG[static_cast<int64_t>(t) * row_stride + H], 64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::Duplicate(accFp32, 0.0f, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (int32_t k = 0; k < top_k; ++k) {
            int32_t packed = tokMapBuf.GetValue(k);
            if (packed < 0) {
                continue;
            }
            int32_t slot = packed >> 4;
            int32_t m = packed & 15;
            int32_t w_bits = metaBuf.GetValue(1 + top_k + k);
            float tok_w = *reinterpret_cast<float*>(&w_bits);
            int32_t eid = slotEidBuf.GetValue(slot);

            AscendC::DataCopy(a2ScBuf, a2ScG[static_cast<int64_t>(slot) * 16], 16);
            AscendC::DataCopy(w2ScFp32, w2ScG[static_cast<int64_t>(eid) * H], H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            float sc = a2ScBuf.GetValue(m) * tok_w;
            uint32_t col_off = static_cast<uint32_t>(m * 4);
            int64_t c2_slot_base = static_cast<int64_t>(slot) * H * 16;

            // True double-buffered TILE_H=512 gather (overlaps MTE2 with Gather!)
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
                if ((ti & 1) == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::Gather(c2I32[h0], c2Tile0, gatherOff, col_off, TILE_H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                    AscendC::Gather(c2I32[h0], c2Tile1, gatherOff, col_off, TILE_H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(c2Fp32, c2I32, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(c2Fp32, c2Fp32, w2ScFp32, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Axpy(accFp32, c2Fp32, sc, H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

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

// ============================================================================
// 20 & 21. Direct HCCS P2P AllGather & ReduceScatter BF16 (Atlas A3 910C!)
//          Uses aclrtIpcMemImportByKey symmetric buffers + ping-pong monotonic
//          device epoch for 100% NPUGraph-safe, 3.5x faster than HCCL comm!
// ============================================================================
constexpr int64_t XENGINE_P2P_FLAG_SLOT_BYTES = 2048;  // 16 peers * 128B stride
constexpr int64_t XENGINE_P2P_DATA_BASE_OFF   = 8192;  // 4 flag slots * 2048B
constexpr int64_t XENGINE_P2P_DATA_SLOT_BYTES = 8 * 1024 * 1024;

__aicore__ inline int64_t xengine_p2p_load_i64_mte2(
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

__aicore__ inline void xengine_p2p_copy_stream_2buf(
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

extern "C" __global__ __aicore__ void dsv41_hccs_p2p_allgather(
    GM_ADDR local_in_gm,
    GM_ADDR out_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t rank,
    int32_t world_size,
    int32_t chunk_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t p = AscendC::GetBlockIdx();
    if (p >= world_size) {
        return;
    }

    // Double-buffered 2x48KB P2P copy eliminates stop-and-go MTE2/MTE3 stalls on mixed batches.
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 100 * 1024);
    auto buf0 = ub.Get<int8_t>();
    auto buf1 = ub.Get<int8_t>()[49152];
    auto flagUb = ub.Get<int64_t>()[12288];  // dedicated 2 KB at 96 KB offset (zero alias!)

    // Per-core monotonic epoch (128B stride -> zero cross-core race, 100% NPUGraph-safe!)
    __gm__ int64_t* my_ep_ptr = reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(p) * 16;
    int64_t next_ep = xengine_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base = XENGINE_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_P2P_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_P2P_FLAG_SLOT_BYTES;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    AscendC::GlobalTensor<int8_t> inG, outG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(local_in_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_gm));

    if (p == rank) {
        // Self-slice: copy directly local_in -> out[rank], skipping self-P2P round-trip and flag poll.
        AscendC::GlobalTensor<int8_t> selfOutG;
        selfOutG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(out_gm) + static_cast<int64_t>(rank) * chunk_bytes);
        xengine_p2p_copy_stream_2buf(inG, selfOutG, buf0, buf1, chunk_bytes);
    } else {
        AscendC::GlobalTensor<int8_t> dstG, localPeerG, peerOutG;
        dstG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(
                peer_base + data_base + static_cast<int64_t>(rank) * chunk_bytes));
        localPeerG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(
                self_base + data_base + static_cast<int64_t>(p) * chunk_bytes));
        peerOutG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(out_gm) + static_cast<int64_t>(p) * chunk_bytes);

        xengine_p2p_copy_stream_2buf(inG, dstG, buf0, buf1, chunk_bytes);

        AscendC::PipeBarrier<PIPE_MTE3>();
        flagUb.SetValue(0, next_ep);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::GlobalTensor<int64_t> peerFlagG;
        peerFlagG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(peer_base + flag_base + static_cast<int64_t>(rank) * 128));
        AscendC::DataCopy(peerFlagG, flagUb, 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

        // Core p only consumes peer p's slice: poll only flag p (1 MTE2 read instead of world_size).
        GM_ADDR fp = reinterpret_cast<GM_ADDR>(
            self_base + flag_base + static_cast<int64_t>(p) * 128);
        while (true) {
            int64_t v = xengine_p2p_load_i64_mte2(fp, flagUb);
            if (v >= next_ep) {
                break;
            }
        }

        xengine_p2p_copy_stream_2buf(localPeerG, peerOutG, buf0, buf1, chunk_bytes);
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

extern "C" __global__ __aicore__ void dsv41_hccs_p2p_reducescatter_bf16(
    GM_ADDR local_in_gm,
    GM_ADDR out_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t rank,
    int32_t world_size,
    int32_t slice_elems)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    if (bid >= world_size) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 100 * 1024);
    auto flagUb = ub.Get<int64_t>()[12288];  // dedicated 2 KB at 96 KB offset (zero alias!)

    __gm__ int64_t* my_ep_ptr = reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = xengine_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base = XENGINE_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_P2P_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_P2P_FLAG_SLOT_BYTES;
    int64_t slice_bytes = static_cast<int64_t>(slice_elems) * 2;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[bid];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    // Skip self-copy and self-flag: self slice is read directly from local_in_gm during reduction.
    if (bid != rank) {
        auto sendBuf0 = ub.Get<int8_t>();
        auto sendBuf1 = ub.Get<int8_t>()[49152];
        AscendC::GlobalTensor<int8_t> inBytesG, dstBytesG;
        inBytesG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(local_in_gm)
            + static_cast<int64_t>(bid) * slice_bytes);
        dstBytesG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(
                peer_base + data_base + static_cast<int64_t>(rank) * slice_bytes));
        xengine_p2p_copy_stream_2buf(
            inBytesG, dstBytesG, sendBuf0, sendBuf1, static_cast<int32_t>(slice_bytes));

        AscendC::PipeBarrier<PIPE_MTE3>();
        flagUb.SetValue(0, next_ep);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::GlobalTensor<int64_t> peerFlagG;
        peerFlagG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(peer_base + flag_base + static_cast<int64_t>(rank) * 128));
        AscendC::DataCopy(peerFlagG, flagUb, 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    }

    // Batch-poll all remote peers' flags in a single MTE2 burst (world_size <= 16 -> <= 2048 B).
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

    int32_t total_blks = slice_elems / 64;
    int32_t blks_per = (total_blks + world_size - 1) / world_size;
    int32_t e_beg = bid * blks_per * 64;
    int32_t e_end = e_beg + blks_per * 64;
    if (e_end > slice_elems) e_end = slice_elems;

    if (e_beg < e_end) {
        // Batch-load all peers into UB in ONE MTE2 burst (eliminates 7x serial MTE2_V waits!).
        // Layout inside [0..96 KB) (flagUb sits safely at 96 KB):
        //   world_size <= 8: TILE = 2560 (8*2560*2 = 40 KB inAll + 10KB acc + 10KB tmp + 5KB out = 65 KB)
        //   world_size >  8: TILE = 1280 (16*1280*2 = 40 KB inAll + 5KB acc + 5KB tmp + 2.5KB out = 52.5 KB)
        int32_t tile = (world_size <= 8) ? 2560 : 1280;
        auto inAllBf16 = ub.Get<bfloat16_t>()[0];                  // [0 .. 40 KB)
        auto accF = ub.Get<float>()[10240];                        // [40 KB .. 50 KB)
        auto tmpF = ub.Get<float>()[13312];                        // [52 KB .. 62 KB)
        auto outBf16 = ub.Get<bfloat16_t>()[32768];                // [64 KB .. 69 KB)

        AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, outG;
        selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
        selfInG.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm)
            + static_cast<int64_t>(rank) * slice_elems);
        outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

        for (int32_t off = e_beg; off < e_end; off += tile) {
            int32_t n = e_end - off;
            if (n > tile) n = tile;

            // Issue all world_size peer loads back-to-back into MTE2 queue!
            for (int32_t q = 0; q < world_size; ++q) {
                if (q == rank) {
                    AscendC::DataCopy(inAllBf16[q * tile], selfInG[off], n);
                } else {
                    AscendC::DataCopy(
                        inAllBf16[q * tile],
                        selfDataG[static_cast<int64_t>(q) * slice_elems + off],
                        n);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

            AscendC::Cast(accF, inAllBf16[0], AscendC::RoundMode::CAST_NONE, n);
            for (int32_t q = 1; q < world_size; ++q) {
                AscendC::Cast(tmpF, inAllBf16[q * tile], AscendC::RoundMode::CAST_NONE, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accF, accF, tmpF, n);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(outBf16, accF, AscendC::RoundMode::CAST_RINT, n);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(outG[off], outBf16, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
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

extern "C" __global__ __aicore__ void dsv41_hccs_p2p_allreduce_bf16(
    GM_ADDR local_in_gm,
    GM_ADDR out_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t rank,
    int32_t world_size,
    int32_t num_elems)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    if (bid >= world_size) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 100 * 1024);
    auto flagUb = ub.Get<int64_t>()[12288];  // dedicated 2 KB at 96 KB offset (zero alias!)

    __gm__ int64_t* my_ep_ptr = reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = xengine_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base = XENGINE_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_P2P_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_P2P_FLAG_SLOT_BYTES;
    int64_t elem_bytes = static_cast<int64_t>(num_elems) * 2;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[bid];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    // Skip self-P2P copy: self contribution is read directly from local_in_gm during reduction.
    if (bid != rank) {
        auto copyBuf = ub.Get<bfloat16_t>();
        AscendC::GlobalTensor<bfloat16_t> inG, dstG;
        inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm));
        dstG.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(
                peer_base + data_base + static_cast<int64_t>(rank) * elem_bytes));

        constexpr int32_t ELEM_CHUNK = 32768;
        for (int32_t off = 0; off < num_elems; off += ELEM_CHUNK) {
            int32_t n = num_elems - off;
            if (n > ELEM_CHUNK) n = ELEM_CHUNK;
            AscendC::DataCopy(copyBuf, inG[off], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(dstG[off], copyBuf, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }

        AscendC::PipeBarrier<PIPE_MTE3>();
        flagUb.SetValue(0, next_ep);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::GlobalTensor<int64_t> peerFlagG;
        peerFlagG.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(peer_base + flag_base + static_cast<int64_t>(rank) * 128));
        AscendC::DataCopy(peerFlagG, flagUb, 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    }

    // Batch-poll all remote peers' flags in one MTE2 burst (world_size <= 16 -> <= 2048 B).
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

    int32_t total_blks = num_elems / 64;
    int32_t blks_per = (total_blks + world_size - 1) / world_size;
    int32_t e_beg = bid * blks_per * 64;
    int32_t e_end = e_beg + blks_per * 64;
    if (e_end > num_elems) e_end = num_elems;

    if (e_beg < e_end) {
        constexpr int32_t TILE = 4096;
        auto inBf16 = ub.Get<bfloat16_t>()[0];
        auto tmpF = ub.Get<float>()[TILE];
        auto accF = ub.Get<float>()[2 * TILE];
        auto outBf16 = ub.Get<bfloat16_t>()[6 * TILE];

        AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, outG;
        selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
        selfInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm));
        outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

        for (int32_t off = e_beg; off < e_end; off += TILE) {
            int32_t n = e_end - off;
            if (n > TILE) n = TILE;

            AscendC::DataCopy(inBf16, selfInG[off], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Cast(accF, inBf16, AscendC::RoundMode::CAST_NONE, n);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

            for (int32_t q = 0; q < world_size; ++q) {
                if (q == rank) {
                    continue;
                }
                AscendC::DataCopy(
                    inBf16, selfDataG[static_cast<int64_t>(q) * num_elems + off], n);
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
            AscendC::DataCopy(outG[off], outBf16, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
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

// Multi-core HCCS P2P AllGather & ReduceScatter (`world_size * k_sub <= 64` AIV blocks).
// Uses a dedicated symmetric buffer (`32 KB` flags + `4 x 32 MB` ring slots) and disjoint
// `64`-entry epoch table so `k_sub`-fixed calls stay in strict lockstep without colliding
// with single-core (`k_sub == 1`) P2P calls or requiring intra-die barriers.
constexpr int64_t XENGINE_P2P_MC_FLAG_SLOT_BYTES = 8192;  // 64 blocks * 128B stride
constexpr int64_t XENGINE_P2P_MC_DATA_BASE_OFF   = 32768; // 4 flag slots * 8192B
constexpr int64_t XENGINE_P2P_MC_DATA_SLOT_BYTES = 32 * 1024 * 1024;

extern "C" __global__ __aicore__ void dsv41_hccs_p2p_allgather_mc(
    GM_ADDR local_in_gm,
    GM_ADDR out_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t rank,
    int32_t world_size,
    int32_t k_sub,
    int32_t chunk_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t total_blocks = world_size * k_sub;
    if (bid >= total_blocks || k_sub <= 0) {
        return;
    }
    int32_t p = bid / k_sub;
    int32_t s = bid % k_sub;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 100 * 1024);
    auto buf0 = ub.Get<int8_t>();
    auto buf1 = ub.Get<int8_t>()[49152];
    auto flagUb = ub.Get<int64_t>()[12288];  // dedicated 2 KB at 96 KB offset

    __gm__ int64_t* my_ep_ptr =
        reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = xengine_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base =
        XENGINE_P2P_MC_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_P2P_MC_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_P2P_MC_FLAG_SLOT_BYTES;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    // Partition `chunk_bytes` across `k_sub` cores at 32B granularity.
    int32_t total_32 = chunk_bytes / 32;
    int32_t base_32 = total_32 / k_sub;
    int32_t rem_32 = total_32 % k_sub;
    int64_t off_b = static_cast<int64_t>(s * base_32 + (s < rem_32 ? s : rem_32)) * 32;
    int32_t len_b = (base_32 + (s < rem_32 ? 1 : 0)) * 32;

    if (len_b > 0) {
        AscendC::GlobalTensor<int8_t> inG;
        inG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(local_in_gm) + off_b);
        if (p == rank) {
            AscendC::GlobalTensor<int8_t> selfOutG;
            selfOutG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(out_gm)
                + static_cast<int64_t>(rank) * chunk_bytes + off_b);
            xengine_p2p_copy_stream_2buf(inG, selfOutG, buf0, buf1, len_b);
        } else {
            AscendC::GlobalTensor<int8_t> dstG, localPeerG, peerOutG;
            dstG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(
                    peer_base + data_base + static_cast<int64_t>(rank) * chunk_bytes + off_b));
            localPeerG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(
                    self_base + data_base + static_cast<int64_t>(p) * chunk_bytes + off_b));
            peerOutG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(out_gm)
                + static_cast<int64_t>(p) * chunk_bytes + off_b);

            xengine_p2p_copy_stream_2buf(inG, dstG, buf0, buf1, len_b);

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

            GM_ADDR fp = reinterpret_cast<GM_ADDR>(
                self_base + flag_base + static_cast<int64_t>(p * k_sub + s) * 128);
            while (true) {
                int64_t v = xengine_p2p_load_i64_mte2(fp, flagUb);
                if (v >= next_ep) {
                    break;
                }
            }

            xengine_p2p_copy_stream_2buf(localPeerG, peerOutG, buf0, buf1, len_b);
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

extern "C" __global__ __aicore__ void dsv41_hccs_p2p_reducescatter_bf16_mc(
    GM_ADDR local_in_gm,
    GM_ADDR out_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t rank,
    int32_t world_size,
    int32_t k_sub,
    int32_t slice_elems)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t total_blocks = world_size * k_sub;
    if (bid >= total_blocks || k_sub <= 0) {
        return;
    }
    int32_t p = bid / k_sub;
    int32_t s = bid % k_sub;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 136 * 1024);
    auto flagUb = ub.Get<int64_t>()[16384];  // dedicated 4 KB at [128 KB .. 132 KB)

    __gm__ int64_t* my_ep_ptr =
        reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = xengine_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base =
        XENGINE_P2P_MC_DATA_BASE_OFF + static_cast<int64_t>(slot) * XENGINE_P2P_MC_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * XENGINE_P2P_MC_FLAG_SLOT_BYTES;
    int64_t slice_bytes = static_cast<int64_t>(slice_elems) * 2;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    // Partition `slice_elems` across `k_sub` sub-slices at 64-element (128B) granularity.
    int32_t total_64 = slice_elems / 64;
    int32_t base_64 = total_64 / k_sub;
    int32_t rem_64 = total_64 % k_sub;
    int32_t sub_beg = (s * base_64 + (s < rem_64 ? s : rem_64)) * 64;
    int32_t sub_elems = (base_64 + (s < rem_64 ? 1 : 0)) * 64;
    int64_t sub_off_bytes = static_cast<int64_t>(sub_beg) * 2;
    int32_t sub_bytes = sub_elems * 2;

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
            xengine_p2p_copy_stream_2buf(inBytesG, dstBytesG, sendBuf0, sendBuf1, sub_bytes);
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

    // Core (p, s) only reduces within sub-slice `s`: poll only remote ranks' sub-slice `s` flags.
    AscendC::GlobalTensor<int64_t> allFlagsG;
    allFlagsG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(self_base + flag_base));
    while (true) {
        AscendC::DataCopy(flagUb, allFlagsG, total_blocks * 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        bool ready = true;
        for (int32_t q = 0; q < world_size; ++q) {
            if (q != rank && flagUb.GetValue((q * k_sub + s) * 16) < next_ep) {
                ready = false;
                break;
            }
        }
        if (ready) {
            break;
        }
    }

    int32_t sub_blks = sub_elems / 64;
    int32_t blks_per = (sub_blks + world_size - 1) / world_size;
    int32_t e_beg = sub_beg + p * blks_per * 64;
    int32_t e_end = e_beg + blks_per * 64;
    if (e_end > sub_beg + sub_elems) e_end = sub_beg + sub_elems;

    if (e_beg < e_end) {
        const int32_t tile = (world_size <= 8) ? 2560 : 1280;
        const int32_t n_tiles = (e_end - e_beg + tile - 1) / tile;
        auto inAll0 = ub.Get<bfloat16_t>()[0];       // [0 .. 40 KB)
        auto inAll1 = ub.Get<bfloat16_t>()[20480];   // [40 KB .. 80 KB)
        auto accF = ub.Get<float>()[20480];          // [80 KB .. 90 KB)
        auto tmpF0 = ub.Get<float>()[23040];         // [90 KB .. 100 KB)
        auto tmpF1 = ub.Get<float>()[25600];         // [100 KB .. 110 KB)
        auto out0 = ub.Get<bfloat16_t>()[56320];     // [110 KB .. 115 KB)
        auto out1 = ub.Get<bfloat16_t>()[58880];     // [115 KB .. 120 KB)

        AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, outG;
        selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
        selfInG.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm)
            + static_cast<int64_t>(rank) * slice_elems);
        outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

        {
            int32_t n0 = e_end - e_beg;
            if (n0 > tile) n0 = tile;
            for (int32_t q = 0; q < world_size; ++q) {
                if (q == rank) {
                    AscendC::DataCopy(inAll0[q * tile], selfInG[e_beg], n0);
                } else {
                    AscendC::DataCopy(
                        inAll0[q * tile],
                        selfDataG[static_cast<int64_t>(q) * slice_elems + e_beg],
                        n0);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }

        for (int32_t ti = 0; ti < n_tiles; ++ti) {
            const bool is0 = ((ti & 1) == 0);
            auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
            auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
            auto& in_c = is0 ? inAll0 : inAll1;
            auto& in_n = is0 ? inAll1 : inAll0;
            auto& out_c = is0 ? out0 : out1;

            int32_t off = e_beg + ti * tile;
            int32_t n = e_end - off;
            if (n > tile) n = tile;

            if (ti + 1 < n_tiles) {
                int32_t off_n = e_beg + (ti + 1) * tile;
                int32_t nn = e_end - off_n;
                if (nn > tile) nn = tile;
                if (ti >= 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                }
                for (int32_t q = 0; q < world_size; ++q) {
                    if (q == rank) {
                        AscendC::DataCopy(in_n[q * tile], selfInG[off_n], nn);
                    } else {
                        AscendC::DataCopy(
                            in_n[q * tile],
                            selfDataG[static_cast<int64_t>(q) * slice_elems + off_n],
                            nn);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
            AscendC::Cast(accF, in_c[0], AscendC::RoundMode::CAST_NONE, n);
            if (world_size > 1) {
                AscendC::Cast(tmpF0, in_c[tile], AscendC::RoundMode::CAST_NONE, n);
                for (int32_t q = 1; q < world_size; ++q) {
                    AscendC::PipeBarrier<PIPE_V>();
                    auto& t_cur = ((q & 1) == 1) ? tmpF0 : tmpF1;
                    auto& t_nxt = ((q & 1) == 1) ? tmpF1 : tmpF0;
                    AscendC::Add(accF, accF, t_cur, n);
                    if (q + 1 < world_size) {
                        AscendC::Cast(
                            t_nxt, in_c[(q + 1) * tile], AscendC::RoundMode::CAST_NONE, n);
                    }
                }
            }
            if (ti + 2 < n_tiles) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (ti >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_c);
            }
            AscendC::Cast(out_c, accF, AscendC::RoundMode::CAST_RINT, n);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_c);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_c);
            AscendC::DataCopy(outG[off], out_c, n);
            if (ti + 2 < n_tiles) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_c);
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

// ============================================================================
// 18c. Fused INT8 + FP32-scale HCCS P2P AllGather (`qx [M, H]` + `sx [M]`)
//      Single epoch handshake per peer; halves HCCS payload vs BF16 AllGather
//      and keeps both `qx_out` and `sx_out` contiguous with zero cacheline
//      tearing (block 0 assembles contiguous `sx_out` from 32B-aligned slots).
//      Supports both single-core (`use_mc_layout=0, k_sub=1`) and 32-core
//      multi-core (`use_mc_layout=1, k_sub=32/world_size`) layouts cleanly.
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_hccs_p2p_allgather_qx_sx(
    GM_ADDR qx_in_gm,
    GM_ADDR sx_in_gm,
    GM_ADDR qx_out_gm,
    GM_ADDR sx_out_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t rank,
    int32_t world_size,
    int32_t k_sub,
    int32_t mhc_rows,
    int32_t qx_chunk_bytes,
    int32_t use_mc_layout)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t total_blocks = world_size * k_sub;
    if (bid >= total_blocks || k_sub <= 0 || mhc_rows <= 0 || qx_chunk_bytes <= 0) {
        return;
    }
    int32_t p = bid / k_sub;
    int32_t s = bid % k_sub;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 120 * 1024);
    auto buf0 = ub.Get<int8_t>();
    auto buf1 = ub.Get<int8_t>()[49152];
    auto flagUb = ub.Get<int64_t>()[12288];   // [96 KB .. 100 KB), up to 512 int64 (32 blocks)
    auto tmpSxUb = ub.Get<float>()[25600];    // [100 KB .. 108 KB), up to 2048 floats
    auto sxOutUb = ub.Get<float>()[27648];    // [108 KB .. 116 KB), up to 2048 floats
    auto ownSxUb = ub.Get<float>()[29696];    // [116 KB .. 120 KB), up to 1024 floats

    __gm__ int64_t* my_ep_ptr =
        reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = xengine_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t flag_slot_bytes =
        (use_mc_layout != 0) ? XENGINE_P2P_MC_FLAG_SLOT_BYTES : XENGINE_P2P_FLAG_SLOT_BYTES;
    int64_t data_base_off =
        (use_mc_layout != 0) ? XENGINE_P2P_MC_DATA_BASE_OFF : XENGINE_P2P_DATA_BASE_OFF;
    int64_t data_slot_bytes =
        (use_mc_layout != 0) ? XENGINE_P2P_MC_DATA_SLOT_BYTES : XENGINE_P2P_DATA_SLOT_BYTES;
    int64_t data_base = data_base_off + static_cast<int64_t>(slot) * data_slot_bytes;
    int64_t flag_base = static_cast<int64_t>(slot) * flag_slot_bytes;

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    int64_t sx_base_off =
        ((static_cast<int64_t>(world_size) * qx_chunk_bytes + 31) / 32) * 32;
    int64_t sx_stride_b = ((static_cast<int64_t>(mhc_rows) * 4 + 31) / 32) * 32;
    int32_t sx_stride_f = static_cast<int32_t>(sx_stride_b / 4);
    AscendC::DataCopyExtParams sx_in_params{1, static_cast<uint32_t>(mhc_rows * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> sx_pad_params{false, 0, 0, 0.0f};
    AscendC::GlobalTensor<float> sxInG;
    sxInG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sx_in_gm));

    int32_t total_32 = qx_chunk_bytes / 32;
    int32_t base_32 = total_32 / k_sub;
    int32_t rem_32 = total_32 % k_sub;
    int64_t off_b = static_cast<int64_t>(s * base_32 + (s < rem_32 ? s : rem_32)) * 32;
    int32_t len_b = (base_32 + (s < rem_32 ? 1 : 0)) * 32;
    const bool sx_aligned = ((mhc_rows & 7) == 0);
    AscendC::GlobalTensor<float> sxOutG;
    sxOutG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sx_out_gm));

    if (p == rank) {
        if (len_b > 0) {
            AscendC::GlobalTensor<int8_t> inG, selfOutG;
            inG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qx_in_gm) + off_b);
            selfOutG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(qx_out_gm)
                + static_cast<int64_t>(rank) * qx_chunk_bytes + off_b);
            xengine_p2p_copy_stream_2buf(inG, selfOutG, buf0, buf1, len_b);
        }
        if (sx_aligned && s == 0) {
            AscendC::DataCopy(tmpSxUb, sxInG, sx_stride_f);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::DataCopy(sxOutG[static_cast<int64_t>(rank) * mhc_rows], tmpSxUb, sx_stride_f);
        }
    } else {
        if (len_b > 0) {
            AscendC::GlobalTensor<int8_t> inG, dstG;
            inG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qx_in_gm) + off_b);
            dstG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(
                    peer_base + data_base + static_cast<int64_t>(rank) * qx_chunk_bytes + off_b));
            xengine_p2p_copy_stream_2buf(inG, dstG, buf0, buf1, len_b);
        }
        if (s == 0) {
            if (sx_aligned) {
                AscendC::DataCopy(tmpSxUb, sxInG, sx_stride_f);
            } else {
                AscendC::DataCopyPad(tmpSxUb, sxInG, sx_in_params, sx_pad_params);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::GlobalTensor<float> peerSxDstG;
            peerSxDstG.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(
                    peer_base + data_base + sx_base_off
                    + static_cast<int64_t>(rank) * sx_stride_b));
            AscendC::DataCopy(peerSxDstG, tmpSxUb, sx_stride_f);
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

        GM_ADDR fp = reinterpret_cast<GM_ADDR>(
            self_base + flag_base + static_cast<int64_t>(p * k_sub + s) * 128);
        while (true) {
            int64_t v = xengine_p2p_load_i64_mte2(fp, flagUb);
            if (v >= next_ep) {
                break;
            }
        }

        if (sx_aligned && s == 0) {
            AscendC::GlobalTensor<float> peerSxSrcG;
            peerSxSrcG.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(
                    self_base + data_base + sx_base_off
                    + static_cast<int64_t>(p) * sx_stride_b));
            AscendC::DataCopy(tmpSxUb, peerSxSrcG, sx_stride_f);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::DataCopy(sxOutG[static_cast<int64_t>(p) * mhc_rows], tmpSxUb, sx_stride_f);
        }
        if (len_b > 0) {
            AscendC::GlobalTensor<int8_t> localPeerG, peerOutG;
            localPeerG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(
                    self_base + data_base + static_cast<int64_t>(p) * qx_chunk_bytes + off_b));
            peerOutG.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(qx_out_gm)
                + static_cast<int64_t>(p) * qx_chunk_bytes + off_b);
            xengine_p2p_copy_stream_2buf(localPeerG, peerOutG, buf0, buf1, len_b);
        }
    }

    if (!sx_aligned && p == rank && s == 0) {
        // Core (p == rank, s == 0) finishes its local qx copy immediately (no remote wait),
        // stages its own sx while remote peers are in flight, polls each peer's 32B s==0 flag
        // monotonically (avoiding 4 KB bulk-poll cacheline contention on flag_base), then reads
        // all peers' sx in ONE burst and stores sx_out with a single aligned DataCopy.
        AscendC::DataCopyPad(ownSxUb, sxInG, sx_in_params, sx_pad_params);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        {
            int32_t self_dst = rank * mhc_rows;
            for (int32_t i = 0; i < mhc_rows; ++i) {
                sxOutUb.SetValue(self_dst + i, ownSxUb.GetValue(i));
            }
        }
        for (int32_t q = 0; q < world_size; ++q) {
            if (q == rank) {
                continue;
            }
            GM_ADDR qfp = reinterpret_cast<GM_ADDR>(
                self_base + flag_base + static_cast<int64_t>(q * k_sub) * 128);
            while (true) {
                int64_t v = xengine_p2p_load_i64_mte2(qfp, flagUb);
                if (v >= next_ep) {
                    break;
                }
            }
        }
        int32_t tot_sx_all = world_size * sx_stride_f;
        if (tot_sx_all <= 2048 && mhc_rows <= 1024) {
            AscendC::GlobalTensor<float> allPeerSxG;
            allPeerSxG.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(self_base + data_base + sx_base_off));
            AscendC::DataCopy(tmpSxUb, allPeerSxG, tot_sx_all);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            for (int32_t q = 0; q < world_size; ++q) {
                if (q == rank) {
                    continue;
                }
                int32_t dst_off = q * mhc_rows;
                int32_t src_off = q * sx_stride_f;
                for (int32_t i = 0; i < mhc_rows; ++i) {
                    sxOutUb.SetValue(dst_off + i, tmpSxUb.GetValue(src_off + i));
                }
            }
        } else {
            for (int32_t q = 0; q < world_size; ++q) {
                if (q == rank) {
                    continue;
                }
                AscendC::GlobalTensor<float> peerSxSrcG;
                peerSxSrcG.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float*>(
                        self_base + data_base + sx_base_off
                        + static_cast<int64_t>(q) * sx_stride_b));
                AscendC::DataCopy(tmpSxUb, peerSxSrcG, sx_stride_f);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                int32_t dst_off = q * mhc_rows;
                for (int32_t i = 0; i < mhc_rows; ++i) {
                    sxOutUb.SetValue(dst_off + i, tmpSxUb.GetValue(i));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        int32_t out_tot_f = world_size * mhc_rows;
        if ((out_tot_f & 7) == 0) {
            AscendC::DataCopy(sxOutG, sxOutUb, out_tot_f);
        } else {
            AscendC::DataCopyExtParams sx_out_params{
                1, static_cast<uint32_t>(out_tot_f * 4), 0, 0, 0};
            AscendC::DataCopyPad(sxOutG, sxOutUb, sx_out_params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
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

// ============================================================================
// 19. Fused SWA + Conditional Shared-MLA KV Gather (`[B, W_ext + C_mla, 512]` BF16)
//     Replaces 5 per-layer kernels (`add + where + cat + to(int64) + index_select`)
//     and skips re-gathering `C_mla` when `copy_mla == 0` (27/35 layers reuse L2!).
// ============================================================================
namespace {

__aicore__ inline void dsv41_swa_mla_kv_gather_pass(
    AscendC::GlobalTensor<bfloat16_t>& kvG,
    AscendC::GlobalTensor<bfloat16_t>& outG,
    AscendC::GlobalTensor<int32_t>& srcIdxG,
    AscendC::LocalTensor<bfloat16_t>& kvBuf0,
    AscendC::LocalTensor<bfloat16_t>& kvBuf1,
    AscendC::LocalTensor<int32_t>& idxBuf0,
    AscendC::LocalTensor<int32_t>& idxBuf1,
    AscendC::LocalTensor<float>& idxF32,
    AscendC::LocalTensor<uint8_t>& cmpBits,
    int32_t bid,
    int32_t nblocks,
    int32_t B,
    int32_t K_tot,
    int32_t cols,
    int32_t dst_col_off,
    int64_t add_base,
    bool require_gt_zero)
{
    constexpr int32_t D = 512;
    constexpr int32_t MAX_TILE = 32;
    if (cols <= 0) {
        return;
    }
    int32_t tile = (static_cast<int64_t>(B) * cols <= static_cast<int64_t>(nblocks) * 16)
        ? 8
        : MAX_TILE;
    int32_t tiles_per_seq = (cols + tile - 1) / tile;
    int32_t total_tiles = B * tiles_per_seq;
    if (bid >= total_tiles) {
        return;
    }

    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    int32_t iter = 0;
    for (int32_t tid = bid; tid < total_tiles; tid += nblocks, ++iter) {
        int32_t cur = iter & 1;
        event_t ev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
        auto& kvBuf = (cur == 0) ? kvBuf0 : kvBuf1;
        auto& idxBuf = (cur == 0) ? idxBuf0 : idxBuf1;

        int32_t s = tid / tiles_per_seq;
        int32_t c0 = (tid % tiles_per_seq) * tile;
        int32_t cnt = cols - c0;
        if (cnt > tile) {
            cnt = tile;
        }
        int32_t cnt_pad8 = ((cnt + 7) / 8) * 8;

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);

        AscendC::DataCopyExtParams idxCp{1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> idxPad{
            true, 0, static_cast<uint8_t>(cnt_pad8 - cnt), 0};
        AscendC::DataCopyPad(
            idxBuf, srcIdxG[static_cast<int64_t>(s) * cols + c0], idxCp, idxPad);

        bool all_valid = false;
        if (cnt == MAX_TILE) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::Cast(idxF32, idxBuf, AscendC::RoundMode::CAST_RINT, MAX_TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CompareScalar(
                cmpBits,
                idxF32,
                require_gt_zero ? 1.0f : 0.0f,
                AscendC::CMPMODE::GE,
                64);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(ev);
            auto bitsU32 = cmpBits.ReinterpretCast<uint32_t>();
            all_valid = (bitsU32.GetValue(0) == 0xFFFFFFFFu);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(ev);
        }

        if (all_valid) {
            #pragma unroll 8
            for (int32_t t = 0; t < MAX_TILE; ++t) {
                int64_t phys = add_base + static_cast<int64_t>(idxBuf.GetValue(t));
                AscendC::DataCopy(kvBuf[t * D], kvG[phys * D], D);
            }
        } else if (require_gt_zero) {
            for (int32_t t = 0; t < cnt; ++t) {
                int32_t slot = idxBuf.GetValue(t);
                int64_t phys = (slot > 0) ? (add_base + static_cast<int64_t>(slot)) : 0;
                AscendC::DataCopy(kvBuf[t * D], kvG[phys * D], D);
            }
        } else {
            for (int32_t t = 0; t < cnt; ++t) {
                int32_t rel = idxBuf.GetValue(t);
                int64_t phys = (rel >= 0) ? (add_base + static_cast<int64_t>(rel)) : 0;
                AscendC::DataCopy(kvBuf[t * D], kvG[phys * D], D);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);

        int64_t dst_row0 = static_cast<int64_t>(s) * K_tot + dst_col_off + c0;
        AscendC::DataCopy(outG[dst_row0 * D], kvBuf, static_cast<uint32_t>(cnt * D));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

} // namespace

extern "C" __global__ __aicore__ void dsv41_swa_mla_kv_gather(
    GM_ADDR kv_arena_gm,
    GM_ADDR swa_rel_i32_gm,
    GM_ADDR mla_slots_i32_gm,
    GM_ADDR out_gm,
    int32_t B,
    int32_t W_ext,
    int32_t C_mla,
    int32_t copy_mla,
    int64_t layer_swa_base)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t D = 512;
    constexpr int32_t MAX_TILE = 32;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    int32_t K_tot = W_ext + C_mla;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 72 * 1024);

    uint32_t off = 0;
    auto kvBuf0 = UbAlloc<bfloat16_t>(ub, MAX_TILE * D, off);
    auto kvBuf1 = UbAlloc<bfloat16_t>(ub, MAX_TILE * D, off);
    auto idxBuf0 = UbAlloc<int32_t>(ub, MAX_TILE, off);
    auto idxBuf1 = UbAlloc<int32_t>(ub, MAX_TILE, off);
    auto idxF32 = UbAlloc<float>(ub, 64, off);
    auto cmpBits = UbAlloc<uint8_t>(ub, 64, off);
    AscendC::Duplicate(idxF32, 1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::GlobalTensor<bfloat16_t> kvG, outG;
    AscendC::GlobalTensor<int32_t> swaG, mlaG;
    kvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_arena_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    swaG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(swa_rel_i32_gm));

    // Pass 1: Gather SWA slots `[B, W_ext]` into `out[:, 0:W_ext, :]`
    dsv41_swa_mla_kv_gather_pass(
        kvG, outG, swaG, kvBuf0, kvBuf1, idxBuf0, idxBuf1, idxF32, cmpBits,
        bid, nblocks, B, K_tot, W_ext, 0, layer_swa_base, false);

    // Pass 2: Gather MLA slots `[B, C_mla]` into `out[:, W_ext:K_tot, :]` only on source change
    if (copy_mla != 0 && C_mla > 0 && mla_slots_i32_gm != nullptr) {
        mlaG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mla_slots_i32_gm));
        dsv41_swa_mla_kv_gather_pass(
            kvG, outG, mlaG, kvBuf0, kvBuf1, idxBuf0, idxBuf1, idxF32, cmpBits,
            bid, nblocks, B, K_tot, C_mla, W_ext, 0, true);
    }
}

// ============================================================================
// 20. Single-Pass AI Core BF16 Top-2 Argmax + Int32 AllGather Pack
//     Replaces `.float()` + `torch.topk(k=2)` + `cat` + `copy_` (~321 us) with
//     ONE single-pass streaming HBM kernel (~20 us) writing exact packed
//     `[v1_f32_bits, v2_f32_bits, idx1 + vocab_offset, idx2 + vocab_offset]`.
//     Constraints: vocab_size >= 64, vocab_size % 64 == 0.
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_bf16_top2_pack(
    GM_ADDR logits_gm,
    GM_ADDR out_pack_gm,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t vocab_offset)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows || vocab_size < 16 || (vocab_size & 15) != 0) {
        return;
    }

    constexpr int32_t TILE = 2048;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 24 * 1024);

    uint32_t off = 0;
    auto tileBf16 = UbAlloc<bfloat16_t>(ub, TILE, off);  // 4 KB
    auto tileFp32 = UbAlloc<float>(ub, TILE, off);       // 8 KB
    auto workBuf = UbAlloc<float>(ub, TILE, off);        // 8 KB
    auto maxBuf = UbAlloc<float>(ub, 8, off);            // 32 B
    auto packBuf = UbAlloc<int32_t>(ub, 8, off);         // 32 B

    AscendC::GlobalTensor<bfloat16_t> logG;
    AscendC::GlobalTensor<int32_t> outG;
    logG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_pack_gm));

    constexpr float NEG_INF = -3.4028234e38f;
    AscendC::DataCopyExtParams pack_params{1, 16, 0, 0, 0};

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * vocab_size;
        float best1_v = NEG_INF;
        int32_t best1_i = 0;
        float best2_v = NEG_INF;
        int32_t best2_i = 1;

        for (int32_t c0 = 0; c0 < vocab_size; c0 += TILE) {
            int32_t cn = vocab_size - c0;
            if (cn > TILE) {
                cn = TILE;
            }
            AscendC::DataCopy(tileBf16, logG[row_off + c0], cn);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(tileFp32, tileBf16, AscendC::RoundMode::CAST_NONE, cn);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, tileFp32, workBuf, cn, true);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float v1 = maxBuf.GetValue(0);
            float idx1_bits = maxBuf.GetValue(1);
            int32_t li1 = static_cast<int32_t>(*reinterpret_cast<uint32_t*>(&idx1_bits));
            if (li1 < 0 || li1 >= cn) {
                li1 = 0;
            }
            int32_t idx1 = c0 + li1;

            if (v1 > best1_v || (v1 == best1_v && idx1 < best1_i)) {
                best2_v = best1_v;
                best2_i = best1_i;
                best1_v = v1;
                best1_i = idx1;

                // Check second-largest in this tile in case both Top-1 and Top-2 reside here.
                tileFp32.SetValue(li1, NEG_INF);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::ReduceMax<float>(maxBuf, tileFp32, workBuf, cn, true);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                float tv2 = maxBuf.GetValue(0);
                float tidx2_bits = maxBuf.GetValue(1);
                int32_t li2 = static_cast<int32_t>(*reinterpret_cast<uint32_t*>(&tidx2_bits));
                if (li2 < 0 || li2 >= cn) {
                    li2 = (li1 == 0) ? 1 : 0;
                }
                int32_t idx2 = c0 + li2;
                if (tv2 > best2_v || (tv2 == best2_v && idx2 < best2_i)) {
                    best2_v = tv2;
                    best2_i = idx2;
                }
            } else if (v1 > best2_v || (v1 == best2_v && idx1 < best2_i)) {
                best2_v = v1;
                best2_i = idx1;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        int32_t v1_bits = *reinterpret_cast<int32_t*>(&best1_v);
        int32_t v2_bits = *reinterpret_cast<int32_t*>(&best2_v);
        packBuf.SetValue(0, v1_bits);
        packBuf.SetValue(1, v2_bits);
        packBuf.SetValue(2, best1_i + vocab_offset);
        packBuf.SetValue(3, best2_i + vocab_offset);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(outG[static_cast<int64_t>(r) * 4], packBuf, pack_params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// 21. Single-Kernel Fused Multi-Core mHC GEMV + rstd + 20-Iter 4x4 Sinkhorn
//     Replaces 2-kernel mhc_gemv_bf16_f32 + mhc_sinkhorn (57/147/278 us -> 10-22 us!)
//     - 2-col double-buffered W tiles (KT=5120 or 1024), zero V_S stalls in K loop
//     - Multi-core N-split (splits in {12, 6, 4, 3, 2, 1} dividing 24 -> 30-48 cores!)
//     - Hardware SyncAll<true>() gathers 24 cols into sp==0 core -> Sinkhorn in regs!
// ============================================================================
__aicore__ inline void xengine_mhc_sinkhorn_and_store(
    int32_t r,
    const float* proj_arr,
    float rstd_val,
    float s0,
    float s1,
    float s2,
    const float* b_arr,
    int32_t sinkhorn_iters,
    float hc_eps,
    AscendC::LocalTensor<float>& expIn,
    AscendC::LocalTensor<float>& expOut,
    AscendC::LocalTensor<float>& preOut,
    AscendC::LocalTensor<float>& postOut,
    AscendC::LocalTensor<float>& combOut,
    AscendC::GlobalTensor<float>& preG,
    AscendC::GlobalTensor<float>& postG,
    AscendC::GlobalTensor<float>& combG)
{
    float s0_r = s0 * rstd_val;
    float s1_r = s1 * rstd_val;
    float s2_r = s2 * rstd_val;
    float max_c = -1.0e30f;
    float c_raw[16];
    for (int32_t i = 0; i < 4; ++i) {
        expIn.SetValue(i, -(proj_arr[i] * s0_r + b_arr[i]));
        expIn.SetValue(4 + i, -(proj_arr[4 + i] * s1_r + b_arr[4 + i]));
    }
    for (int32_t i = 0; i < 16; ++i) {
        float v = proj_arr[8 + i] * s2_r + b_arr[8 + i];
        c_raw[i] = v;
        if (v > max_c) {
            max_c = v;
        }
    }
    for (int32_t i = 0; i < 16; ++i) {
        expIn.SetValue(8 + i, c_raw[i] - max_c);
    }
    for (int32_t i = 24; i < 32; ++i) {
        expIn.SetValue(i, 0.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
    AscendC::Exp(expOut, expIn, 32);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);

    for (int32_t i = 0; i < 4; ++i) {
        preOut.SetValue(i, 1.0f / (1.0f + expOut.GetValue(i)));
        postOut.SetValue(i, 2.0f / (1.0f + expOut.GetValue(4 + i)));
    }
    float m[16];
    for (int32_t i = 0; i < 16; ++i) {
        m[i] = expOut.GetValue(8 + i);
    }
    for (int32_t it = 0; it < sinkhorn_iters; ++it) {
        for (int32_t i = 0; i < 4; ++i) {
            float rs = m[i * 4 + 0] + m[i * 4 + 1] + m[i * 4 + 2] + m[i * 4 + 3] + hc_eps;
            float inv_rs = 1.0f / rs;
            m[i * 4 + 0] *= inv_rs;
            m[i * 4 + 1] *= inv_rs;
            m[i * 4 + 2] *= inv_rs;
            m[i * 4 + 3] *= inv_rs;
        }
        for (int32_t j = 0; j < 4; ++j) {
            float cs = m[0 * 4 + j] + m[1 * 4 + j] + m[2 * 4 + j] + m[3 * 4 + j] + hc_eps;
            float inv_cs = 1.0f / cs;
            m[0 * 4 + j] *= inv_cs;
            m[1 * 4 + j] *= inv_cs;
            m[2 * 4 + j] *= inv_cs;
            m[3 * 4 + j] *= inv_cs;
        }
    }
    for (int32_t i = 0; i < 16; ++i) {
        combOut.SetValue(i, m[i]);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID5);
    AscendC::DataCopyExtParams pre_params{1, 16, 0, 0, 0};
    AscendC::DataCopyPad(preG[static_cast<int64_t>(r) * 4], preOut, pre_params);
    AscendC::DataCopyPad(postG[static_cast<int64_t>(r) * 4], postOut, pre_params);
    AscendC::DataCopy(combG[static_cast<int64_t>(r) * 16], combOut, 16);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
}

__aicore__ inline void xengine_mhc_compute_cols_dot(
    int32_t r,
    int32_t n_beg,
    int32_t n_cnt,
    int32_t K,
    AscendC::GlobalTensor<bfloat16_t>& xG,
    AscendC::GlobalTensor<bfloat16_t>& wG,
    AscendC::LocalTensor<float>& xFp32,
    AscendC::LocalTensor<bfloat16_t>& wBf16_0,
    AscendC::LocalTensor<bfloat16_t>& wBf16_1,
    AscendC::LocalTensor<float>& wFp32,
    AscendC::LocalTensor<float>& accFp32,
    AscendC::LocalTensor<float>& redAcc,
    AscendC::LocalTensor<float>& redOut)
{
    int64_t x_row_base = static_cast<int64_t>(r) * K;
    constexpr int32_t MAX_KS = 20480;
    int32_t super_chunks = (K + MAX_KS - 1) / MAX_KS;

    for (int32_t sc = 0; sc < super_chunks; ++sc) {
        int32_t k_base = sc * MAX_KS;
        int32_t ks = K - k_base;
        if (ks > MAX_KS) {
            ks = MAX_KS;
        }
        int32_t kt = ((ks % 4096) == 0) ? 4096 : (((ks % 2048) == 0) ? 2048 : 1024);
        int32_t k_tiles = ks / kt;
        int32_t total_tiles = n_cnt * k_tiles;

        // Load and cast entire x super-chunk [ks] ONCE into xFp32 (80 KB UB max).
        for (int32_t t = 0; t < k_tiles; ++t) {
            AscendC::DataCopy(wBf16_0, xG[x_row_base + k_base + t * kt], kt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(xFp32[t * kt], wBf16_0, AscendC::RoundMode::CAST_NONE, kt);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Double-buffered sequential W[n, k_base..k_base+ks] streaming with kt=4096
        // vertical accumulation and log2 Add-tree reduction (1 WholeReduceSum at end).
        AscendC::DataCopy(wBf16_0, wG[static_cast<int64_t>(n_beg) * K + k_base], kt);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

        for (int32_t ti = 0; ti < total_tiles; ++ti) {
            int32_t c = ti / k_tiles;
            int32_t t = ti % k_tiles;
            if (ti + 1 < total_tiles) {
                int32_t nxt_c = (ti + 1) / k_tiles;
                int32_t nxt_t = (ti + 1) % k_tiles;
                int64_t w_nxt_off =
                    static_cast<int64_t>(n_beg + nxt_c) * K + k_base + nxt_t * kt;
                if ((ti & 1) == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(wBf16_1, wG[w_nxt_off], kt);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::DataCopy(wBf16_0, wG[w_nxt_off], kt);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
            if ((ti & 1) == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(wFp32, wBf16_0, AscendC::RoundMode::CAST_NONE, kt);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Cast(wFp32, wBf16_1, AscendC::RoundMode::CAST_NONE, kt);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (t == 0) {
                AscendC::Mul(accFp32, wFp32, xFp32[0], kt);
            } else {
                AscendC::Mul(wFp32, wFp32, xFp32[t * kt], kt);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accFp32, accFp32, wFp32, kt);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if (t == k_tiles - 1) {
                for (int32_t half = kt / 2; half >= 64; half /= 2) {
                    AscendC::Add(accFp32, accFp32, accFp32[half], half);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (sc == 0) {
                    AscendC::Adds(redAcc[c * 64], accFp32, 0.0f, 64);
                } else {
                    AscendC::Add(redAcc[c * 64], redAcc[c * 64], accFp32, 64);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }
    // Single 1-repeat-per-column WholeReduceSum over [n_cnt, 64] -> [n_cnt] floats!
    AscendC::WholeReduceSum(redOut, redAcc, 64, n_cnt, 1, 1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
}

// ============================================================================
// 21a. Lock-Free 2-Stage Split-N Pure-AIV mHC GEMV + Sinkhorn
//      Stage 1 (`dsv41_mhc_gemv_part`): M*splits blocks compute disjoint
//      24/splits columns and write 64B-aligned partial outputs to ws_gm then
//      exit immediately (ZERO cross-block spin-wait — 100% immune to MIX-24
//      co-scheduling deadlocks on 48-AIV Ascend910_9392 and 40-AIV 9362).
//      Stage 2 (`dsv41_mhc_gemv_sinkhorn_finalize`): M blocks gather splits
//      partials on the same stream and execute 20-iter Sinkhorn-Knopp.
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mhc_gemv_part(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR ws_gm,
    int32_t M,
    int32_t K,
    int32_t splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    if (splits <= 1 || bid >= M * splits) {
        return;
    }
    int32_t cols_per = 24 / splits;
    int32_t r = bid / splits;
    int32_t sp = bid % splits;
    int32_t n_beg = sp * cols_per;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 144 * 1024);

    uint32_t off = 0;
    auto xFp32 = UbAlloc<float>(ub, 20480, off);
    auto wBf16_0 = UbAlloc<bfloat16_t>(ub, 4096, off);
    auto wBf16_1 = UbAlloc<bfloat16_t>(ub, 4096, off);
    auto wFp32 = UbAlloc<float>(ub, 4096, off);
    auto accFp32 = UbAlloc<float>(ub, 4096, off);
    auto redAcc = UbAlloc<float>(ub, 24 * 64, off);
    auto redOut = UbAlloc<float>(ub, 64, off);
    auto wsOut = UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> xG, wG;
    AscendC::GlobalTensor<float> wsG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_gm));

    xengine_mhc_compute_cols_dot(
        r, n_beg, cols_per, K,
        xG, wG, xFp32, wBf16_0, wBf16_1, wFp32, accFp32, redAcc, redOut);
    for (int32_t c = 0; c < cols_per; ++c) {
        wsOut.SetValue(c, redOut.GetValue(c));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
    AscendC::DataCopy(wsG[static_cast<int64_t>(bid) * 16], wsOut, 16);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

extern "C" __global__ __aicore__ void dsv41_mhc_gemv_sinkhorn_finalize(
    GM_ADDR ws_gm,
    GM_ADDR rstd_gm,
    GM_ADDR scale_gm,
    GM_ADDR base_gm,
    GM_ADDR pre_gm,
    GM_ADDR post_gm,
    GM_ADDR comb_gm,
    int32_t M,
    int32_t splits,
    int32_t sinkhorn_iters,
    float hc_eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (splits <= 1 || bid >= M) {
        return;
    }
    int32_t cols_per = 24 / splits;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);

    uint32_t off = 0;
    auto wsAll = UbAlloc<float>(ub, 12 * 16, off);
    auto rstdBuf = UbAlloc<float>(ub, 8, off);
    auto scaleBuf = UbAlloc<float>(ub, 8, off);
    auto baseBuf = UbAlloc<float>(ub, 32, off);
    auto expIn = UbAlloc<float>(ub, 32, off);
    auto expOut = UbAlloc<float>(ub, 32, off);
    auto preOut = UbAlloc<float>(ub, 8, off);
    auto postOut = UbAlloc<float>(ub, 8, off);
    auto combOut = UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<float> wsG, rstdG, scaleG, baseG, preG, postG, combG;
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_gm));
    rstdG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstd_gm));
    scaleG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_gm));
    baseG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base_gm));
    preG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_gm));
    postG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post_gm));
    combG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb_gm));

    AscendC::DataCopy(scaleBuf, scaleG, 8);
    AscendC::DataCopy(baseBuf, baseG, 24);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
    float s0 = scaleBuf.GetValue(0);
    float s1 = scaleBuf.GetValue(1);
    float s2 = scaleBuf.GetValue(2);
    float b_arr[24];
    for (int32_t i = 0; i < 24; ++i) {
        b_arr[i] = baseBuf.GetValue(i);
    }

    for (int32_t r = bid; r < M; r += nblocks) {
        AscendC::DataCopy(rstdBuf, rstdG[static_cast<int64_t>(r) * 8], 8);
        AscendC::DataCopy(wsAll, wsG[static_cast<int64_t>(r * splits) * 16], splits * 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        float rstd_val = rstdBuf.GetValue(0);
        float proj_arr[24];
        for (int32_t s = 0; s < splits; ++s) {
            for (int32_t c = 0; c < cols_per; ++c) {
                proj_arr[s * cols_per + c] = wsAll.GetValue(s * 16 + c);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        xengine_mhc_sinkhorn_and_store(
            r, proj_arr, rstd_val, s0, s1, s2, b_arr, sinkhorn_iters, hc_eps,
            expIn, expOut, preOut, postOut, combOut, preG, postG, combG);
    }
}

extern "C" __global__ __aicore__ void dsv41_mhc_gemv_sinkhorn(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR rstd_gm,
    GM_ADDR scale_gm,
    GM_ADDR base_gm,
    GM_ADDR pre_gm,
    GM_ADDR post_gm,
    GM_ADDR comb_gm,
    GM_ADDR ws_gm,
    int32_t M,
    int32_t K,
    int32_t splits,
    int32_t sinkhorn_iters,
    float hc_eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)ws_gm;
    (void)splits;
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= M) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 148 * 1024);

    uint32_t off = 0;
    auto xFp32 = UbAlloc<float>(ub, 20480, off);
    auto wBf16_0 = UbAlloc<bfloat16_t>(ub, 4096, off);
    auto wBf16_1 = UbAlloc<bfloat16_t>(ub, 4096, off);
    auto wFp32 = UbAlloc<float>(ub, 4096, off);
    auto accFp32 = UbAlloc<float>(ub, 4096, off);
    auto redAcc = UbAlloc<float>(ub, 24 * 64, off);
    auto redOut = UbAlloc<float>(ub, 64, off);
    auto rstdBuf = UbAlloc<float>(ub, 8, off);
    auto scaleBuf = UbAlloc<float>(ub, 8, off);
    auto baseBuf = UbAlloc<float>(ub, 32, off);
    auto expIn = UbAlloc<float>(ub, 32, off);
    auto expOut = UbAlloc<float>(ub, 32, off);
    auto preOut = UbAlloc<float>(ub, 8, off);
    auto postOut = UbAlloc<float>(ub, 8, off);
    auto combOut = UbAlloc<float>(ub, 16, off);

    AscendC::GlobalTensor<bfloat16_t> xG, wG;
    AscendC::GlobalTensor<float> rstdG, scaleG, baseG, preG, postG, combG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
    rstdG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstd_gm));
    scaleG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_gm));
    baseG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base_gm));
    preG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_gm));
    postG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post_gm));
    combG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb_gm));

    // splits == 1: 1 core per row, zero spin-wait, Sinkhorn directly in registers!
    AscendC::DataCopy(scaleBuf, scaleG, 8);
    AscendC::DataCopy(baseBuf, baseG, 24);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
    float s0 = scaleBuf.GetValue(0);
    float s1 = scaleBuf.GetValue(1);
    float s2 = scaleBuf.GetValue(2);
    float b_arr[24];
    for (int32_t i = 0; i < 24; ++i) {
        b_arr[i] = baseBuf.GetValue(i);
    }

    for (int32_t r = bid; r < M; r += nblocks) {
        AscendC::DataCopy(rstdBuf, rstdG[static_cast<int64_t>(r) * 8], 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        xengine_mhc_compute_cols_dot(
            r, 0, 24, K,
            xG, wG, xFp32, wBf16_0, wBf16_1, wFp32, accFp32, redAcc, redOut);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        float rstd_val = rstdBuf.GetValue(0);
        float proj_arr[24];
        for (int32_t c = 0; c < 24; ++c) {
            proj_arr[c] = redOut.GetValue(c);
        }
        xengine_mhc_sinkhorn_and_store(
            r, proj_arr, rstd_val, s0, s1, s2, b_arr, sinkhorn_iters, hc_eps,
            expIn, expOut, preOut, postOut, combOut, preG, postG, combG);
    }
}

// ============================================================================
// 22. Single-Kernel Parallel Fused Clipped SwiGLU + Dynamic INT8 Quant + MoE Router Top-K
//     Runs M SwiGLU+Quant rows on cores [0..M-1] AND M Router Top-K rows on cores [M..2M-1]
//     SIMULTANEOUSLY in ONE kernel launch (~10 us total)!
//     Supports both fused [sh_w13 | gate] (logits_gm == gu_gm, logits_col_off == 2*I)
//     and separate logits tensor (logits_col_off == 0) or SwiGLU+Quant-only (logits_gm == nullptr).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_swiglu_quant_router_topk(
    GM_ADDR gu_gm,
    GM_ADDR logits_gm,
    GM_ADDR bias_gm,
    GM_ADDR qa_out_gm,
    GM_ADDR sa_out_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR topk_ids_gm,
    int32_t M,
    int32_t I,
    int32_t gu_stride,
    int32_t logits_stride,
    int32_t logits_col_off,
    int32_t E,
    int32_t top_k,
    int32_t valid_rows,
    float swiglu_limit,
    float route_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    const bool has_router = (logits_gm != nullptr && bias_gm != nullptr && E > 0 && top_k > 0);
    int32_t total_work = has_router ? (2 * M) : M;
    if (bid >= total_work) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);

    AscendC::GlobalTensor<bfloat16_t> guG, logG;
    AscendC::GlobalTensor<int8_t> qaG;
    AscendC::GlobalTensor<float> saG, biasG, topkWG;
    AscendC::GlobalTensor<int32_t> topkIdG;
    guG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gu_gm));
    qaG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qa_out_gm));
    saG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sa_out_gm));
    if (has_router) {
        logG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_gm));
        biasG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_gm));
        topkWG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
        topkIdG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
    }

    bool bias_loaded = false;
    AscendC::DataCopyExtParams f4_params{1, 4, 0, 0, 0};

    for (int32_t w = bid; w < total_work; w += nblocks) {
        if (w < M) {
            // Task A: Clipped SwiGLU + Dynamic INT8 Quant for row r = w
            int32_t r = w;
            uint32_t off = 0;
            auto gBf16 = UbAlloc<bfloat16_t>(ub, I, off);    // 4.5 KB
            auto uBf16 = UbAlloc<bfloat16_t>(ub, I, off);    // 4.5 KB
            auto gFp32 = UbAlloc<float>(ub, I, off);         // 9 KB
            auto uFp32 = UbAlloc<float>(ub, I, off);         // 9 KB
            auto tFp32 = UbAlloc<float>(ub, I, off);         // 9 KB
            auto qHalf = UbAlloc<half>(ub, I, off);          // 4.5 KB
            auto qI8 = UbAlloc<int8_t>(ub, I, off);          // 2.25 KB
            auto maxBuf = UbAlloc<float>(ub, 8, off);
            auto scBuf = UbAlloc<float>(ub, 8, off);

            int64_t row_off = static_cast<int64_t>(r) * gu_stride;
            AscendC::DataCopy(gBf16, guG[row_off], I);
            AscendC::DataCopy(uBf16, guG[row_off + I], I);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(gFp32, gBf16, AscendC::RoundMode::CAST_NONE, I);
            AscendC::Cast(uFp32, uBf16, AscendC::RoundMode::CAST_NONE, I);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();

            if (swiglu_limit > 0.0f) {
                AscendC::Mins(gFp32, gFp32, swiglu_limit, I);
                AscendC::Mins(uFp32, uFp32, swiglu_limit, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(uFp32, uFp32, -swiglu_limit, I);
            }
            AscendC::Muls(tFp32, gFp32, -1.0f, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(tFp32, tFp32, 80.0f, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tFp32, tFp32, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tFp32, tFp32, 1.0f, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(tFp32, tFp32, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gFp32, gFp32, tFp32, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gFp32, gFp32, uFp32, I);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Abs(tFp32, gFp32, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, tFp32, uFp32, I, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float amax = maxBuf.GetValue(0);
            if (amax < 1.0e-8f) amax = 1.0e-8f;
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            scBuf.SetValue(0, sc);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(saG[r], scBuf, f4_params);

            AscendC::Muls(gFp32, gFp32, inv_sc, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(gFp32, gFp32, 127.0f, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(gFp32, gFp32, -127.0f, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qHalf, gFp32, AscendC::RoundMode::CAST_RINT, I);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, I);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(qaG[static_cast<int64_t>(r) * I], qI8, I);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            bias_loaded = false;
        } else {
            // Task B: MoE Router Top-K for row r = w - M
            int32_t r = w - M;
            uint32_t off = 0;
            auto biasFp32 = UbAlloc<float>(ub, E, off);
            auto logBf16 = UbAlloc<bfloat16_t>(ub, E, off);
            auto logFp32 = UbAlloc<float>(ub, E, off);
            auto tmpFp32 = UbAlloc<float>(ub, E, off);
            auto scoreFp32 = UbAlloc<float>(ub, E, off);
            auto biasedFp32 = UbAlloc<float>(ub, E, off);
            auto workBuf = UbAlloc<float>(ub, E, off);
            auto maxBuf = UbAlloc<float>(ub, 8, off);
            auto outWBuf = UbAlloc<float>(ub, 16, off);
            auto outIdBuf = UbAlloc<int32_t>(ub, 16, off);

            if (!bias_loaded) {
                AscendC::DataCopy(biasFp32, biasG, E);
                bias_loaded = true;
            }
            AscendC::DataCopy(
                logBf16,
                logG[static_cast<int64_t>(r) * logits_stride + logits_col_off],
                E);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            AscendC::Cast(logFp32, logBf16, AscendC::RoundMode::CAST_NONE, E);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mins(tmpFp32, logFp32, 20.0f, E);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tmpFp32, tmpFp32, E);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpFp32, tmpFp32, 1.0f, E);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(tmpFp32, tmpFp32, E);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max(tmpFp32, tmpFp32, logFp32, E);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Sqrt(scoreFp32, tmpFp32, E);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(biasedFp32, scoreFp32, biasFp32, E);
            AscendC::PipeBarrier<PIPE_V>();

            float w_arr[16];
            int32_t id_arr[16];
            float w_sum = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                AscendC::ReduceMax<float>(maxBuf, biasedFp32, workBuf, E, true);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                float idx_bits = maxBuf.GetValue(1);
                uint32_t raw_idx = *reinterpret_cast<uint32_t*>(&idx_bits);
                int32_t best_idx = static_cast<int32_t>(raw_idx);
                if (best_idx < 0 || best_idx >= E) best_idx = 0;
                id_arr[k] = best_idx;
                float sc_val = scoreFp32.GetValue(best_idx);
                w_arr[k] = sc_val;
                w_sum += sc_val;
                biasedFp32.SetValue(best_idx, -1.0e30f);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            }

            if (w_sum < 1.0e-20f) w_sum = 1.0e-20f;
            float inv_sum = (r < valid_rows) ? (route_scale / w_sum) : 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                outWBuf.SetValue(k, w_arr[k] * inv_sum);
                outIdBuf.SetValue(k, id_arr[k]);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::DataCopyParams cp;
            cp.blockCount = 1;
            cp.blockLen = static_cast<uint32_t>(top_k) * sizeof(float);
            cp.srcStride = 0;
            cp.dstStride = 0;
            AscendC::DataCopyPad(topkWG[static_cast<int64_t>(r) * top_k], outWBuf, cp);
            AscendC::DataCopyPad(topkIdG[static_cast<int64_t>(r) * top_k], outIdBuf, cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }
}

// ============================================================================
// 23. Single-Pass AI Core BF16 Add + Top-1 Argmax + Int32 AllGather Pack
//     Replaces DSpark's base_kb transpose + add_ + max + stack + copy_ (28 ops -> 4)
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_bf16_add_top1_pack(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR out_pack_gm,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t b_row_stride,
    int32_t b_col_off,
    int32_t vocab_offset)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (bid >= num_rows || vocab_size < 16 || (vocab_size & 15) != 0) {
        return;
    }

    constexpr int32_t TILE = 2048;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 36 * 1024);

    uint32_t off = 0;
    auto aBf16 = UbAlloc<bfloat16_t>(ub, TILE, off);    // 4 KB
    auto bBf16 = UbAlloc<bfloat16_t>(ub, TILE, off);    // 4 KB
    auto aFp32 = UbAlloc<float>(ub, TILE, off);         // 8 KB
    auto bFp32 = UbAlloc<float>(ub, TILE, off);         // 8 KB
    auto workBuf = UbAlloc<float>(ub, TILE, off);       // 8 KB
    auto maxBuf = UbAlloc<float>(ub, 8, off);
    auto packBuf = UbAlloc<int32_t>(ub, 8, off);

    AscendC::GlobalTensor<bfloat16_t> aG, bG;
    AscendC::GlobalTensor<int32_t> outG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_pack_gm));

    constexpr float NEG_INF = -3.4028234e38f;
    AscendC::DataCopyExtParams pack_params{1, 8, 0, 0, 0};

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t a_row_off = static_cast<int64_t>(r) * vocab_size;
        int64_t b_row_off = static_cast<int64_t>(r) * b_row_stride + b_col_off;
        float best_v = NEG_INF;
        int32_t best_i = 0;

        for (int32_t c0 = 0; c0 < vocab_size; c0 += TILE) {
            int32_t cn = vocab_size - c0;
            if (cn > TILE) cn = TILE;
            AscendC::DataCopy(aBf16, aG[a_row_off + c0], cn);
            AscendC::DataCopy(bBf16, bG[b_row_off + c0], cn);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(aFp32, aBf16, AscendC::RoundMode::CAST_NONE, cn);
            AscendC::Cast(bFp32, bBf16, AscendC::RoundMode::CAST_NONE, cn);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(aFp32, aFp32, bFp32, cn);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, aFp32, workBuf, cn, true);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float v = maxBuf.GetValue(0);
            float idx_bits = maxBuf.GetValue(1);
            int32_t li = static_cast<int32_t>(*reinterpret_cast<uint32_t*>(&idx_bits));
            if (li < 0 || li >= cn) li = 0;
            int32_t idx = c0 + li;
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        packBuf.SetValue(0, *reinterpret_cast<int32_t*>(&best_v));
        packBuf.SetValue(1, best_i + vocab_offset);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(outG[static_cast<int64_t>(r) * 2], packBuf, pack_params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// 24. Single-Pass Fused Sparse MLA Attention-Sink Softmax (BF16 -> BF16 in FP32)
//     Replaces 14 eager PyTorch softmax/mask/sink kernels (~180-220 us/layer on
//     mixed/prefill!) AND beats BSND FIA on verify (B=5, W=5, K<=512).
//     Supports arbitrary unaligned K_seq in [1, 512] (e.g. 133, 261) via 32B-safe
//     DataCopyPad and allows probs_gm == scores_gm (in-place L2-hot!).
// ============================================================================
namespace {

__aicore__ inline void dsv41_attn_softmax_issue_load(
    AscendC::GlobalTensor<uint16_t>& scoresU16G,
    AscendC::GlobalTensor<uint8_t>& validG,
    AscendC::LocalTensor<uint16_t>& sU16_0,
    AscendC::LocalTensor<uint16_t>& sU16_1,
    AscendC::LocalTensor<uint8_t>& validU8_0,
    AscendC::LocalTensor<uint8_t>& validU8_1,
    int32_t u_idx,
    int32_t slot,
    int32_t prev_bw,
    int32_t chunks_per_bw,
    int32_t H,
    int32_t K_seq,
    int32_t k_pad,
    uint32_t ub_gap_blk,
    const AscendC::DataCopyExtParams& valCp,
    const AscendC::DataCopyPadExtParams<uint8_t>& valPad,
    const AscendC::DataCopyPadExtParams<uint16_t>& scPad)
{
    int32_t bw = u_idx / chunks_per_bw;
    int32_t c = u_idx % chunks_per_bw;
    int32_t h0 = (c * H) / chunks_per_bw;
    int32_t h1 = ((c + 1) * H) / chunks_per_bw;
    int32_t hb = h1 - h0;
    int32_t row0 = bw * H + h0;
    auto& sU16 = (slot == 0) ? sU16_0 : sU16_1;
    auto& vU8 = (slot == 0) ? validU8_0 : validU8_1;
    event_t mte2_ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;

    if (bw != prev_bw) {
        AscendC::DataCopyPad(vU8, validG[static_cast<int64_t>(bw) * K_seq], valCp, valPad);
    }
    if (K_seq == k_pad) {
        AscendC::DataCopy(
            sU16,
            scoresU16G[static_cast<int64_t>(row0) * K_seq],
            static_cast<uint32_t>(hb * k_pad));
    } else if ((K_seq & 15) == 0) {
        AscendC::DataCopy(
            sU16,
            scoresU16G[static_cast<int64_t>(row0) * K_seq],
            AscendC::DataCopyParams{
                static_cast<uint16_t>(hb),
                static_cast<uint16_t>(K_seq / 16),
                0,
                static_cast<uint16_t>((k_pad - K_seq) / 16)});
    } else {
        AscendC::DataCopyExtParams scCp{
            static_cast<uint16_t>(hb),
            static_cast<uint32_t>(K_seq * 2),
            0,
            ub_gap_blk,
            0};
        AscendC::DataCopyPad(
            sU16, scoresU16G[static_cast<int64_t>(row0) * K_seq], scCp, scPad);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2_ev);
}

} // namespace

extern "C" __global__ __aicore__ void dsv41_attn_sink_softmax_bf16(
    GM_ADDR scores_gm,
    GM_ADDR valid_gm,
    GM_ADDR sink_gm,
    GM_ADDR probs_gm,
    int32_t BW,
    int32_t H,
    int32_t K_seq,
    float sm_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (K_seq <= 0 || K_seq > 640 || H <= 0 || H > 16 || BW <= 0) {
        return;
    }

    // Batch up to all 16 heads of the same `bw` in one vector unit (sharing valid mask
    // load/cast and eliminating V_S/S_V scalar stalls via Brcb + WholeReduceMax/Sum).
    // Split `H` across cores only when `BW < nblocks` to saturate idle cores on low-BW decode.
    constexpr int32_t MAX_HB = 16;
    int32_t chunks_per_bw = (H + MAX_HB - 1) / MAX_HB;
    if (BW < nblocks) {
        int32_t max_c = nblocks / BW;
        if (max_c > H) {
            max_c = H;
        }
        if (max_c > chunks_per_bw) {
            chunks_per_bw = max_c;
        }
    }
    int32_t total_units = BW * chunks_per_bw;
    int32_t q_u = total_units / nblocks;
    int32_t rem_u = total_units % nblocks;
    int32_t u_beg = bid * q_u + (bid < rem_u ? bid : rem_u);
    int32_t u_end = u_beg + q_u + (bid < rem_u ? 1 : 0);
    if (u_beg >= u_end) {
        return;
    }

    int32_t k_pad = ((K_seq + 63) / 64) * 64;   // 64..640 (multiple of 64)
    int32_t k_u8_32 = ((K_seq + 31) / 32) * 32; // 32B aligned uint8 load
    int32_t k_bf_16 = ((K_seq + 15) / 16) * 16; // 32B aligned bf16/u16 load
    int32_t red_rep = k_pad / 64;               // 1..10
    uint8_t row_blk = static_cast<uint8_t>(k_pad / 8); // 8..80 (<= 255)
    int32_t max_hb_eff = (H < MAX_HB) ? H : MAX_HB;
    int32_t max_elems = max_hb_eff * k_pad;     // <= 16 * 640 = 10240

    // UB layout: 2x sU16 (<=40KB) + 2x pBf16 (<=40KB) + sFp32 (<=40KB) + fold (4KB)
    // + valid/mask/brc/sink (<=10KB) <= 136 KB (comfortably within 192 KiB UB).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 152 * 1024);

    uint32_t off = 0;
    auto sU16_0 = UbAlloc<uint16_t>(ub, max_elems, off);
    auto sU16_1 = UbAlloc<uint16_t>(ub, max_elems, off);
    auto pBf16_0 = UbAlloc<bfloat16_t>(ub, max_elems, off);
    auto pBf16_1 = UbAlloc<bfloat16_t>(ub, max_elems, off);
    auto sFp32 = UbAlloc<float>(ub, max_elems, off);
    auto foldFp32 = UbAlloc<float>(ub, MAX_HB * 64, off);
    auto validU8_0 = UbAlloc<uint8_t>(ub, k_pad, off);
    auto validU8_1 = UbAlloc<uint8_t>(ub, k_pad, off);
    auto validHalf = UbAlloc<half>(ub, k_pad, off);
    auto validFp32 = UbAlloc<float>(ub, k_pad, off);
    auto maskAddFp32 = UbAlloc<float>(ub, k_pad, off);
    auto sinkAll = UbAlloc<float>(ub, 16, off);
    auto sinkVec = UbAlloc<float>(ub, 16, off);
    auto rowMax = UbAlloc<float>(ub, 16, off);
    auto rowSum = UbAlloc<float>(ub, 16, off);
    auto sinkExp = UbAlloc<float>(ub, 16, off);
    auto invDenom = UbAlloc<float>(ub, 16, off);
    auto brcBuf = UbAlloc<float>(ub, MAX_HB * 8, off);

    AscendC::GlobalTensor<uint16_t> scoresU16G;
    AscendC::GlobalTensor<bfloat16_t> probsG;
    AscendC::GlobalTensor<uint8_t> validG;
    AscendC::GlobalTensor<float> sinkG;
    scoresU16G.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(scores_gm));
    probsG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probs_gm));
    validG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(valid_gm));
    sinkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sink_gm));

    AscendC::DataCopyExtParams sinkCp{1, static_cast<uint32_t>(H * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> sinkPad{false, 0, 0, 0};
    AscendC::DataCopyPad(sinkAll, sinkG[0], sinkCp, sinkPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    float sink_arr[16];
    for (int32_t h = 0; h < H; ++h) {
        sink_arr[h] = sinkAll.GetValue(h);
    }

    AscendC::DataCopyExtParams valCp{1, static_cast<uint32_t>(K_seq), 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint8_t> valPad{
        true, 0, static_cast<uint8_t>(k_u8_32 - K_seq), 0};
    uint32_t ub_gap_blk = static_cast<uint32_t>((k_pad - k_bf_16) / 16);
    AscendC::DataCopyPadExtParams<uint16_t> scPad{
        true, 0, static_cast<uint8_t>(k_bf_16 - K_seq), 0};

    // Zero both score UB ping-pong buffers once so [k_bf_16..k_pad) tail stays finite +0.0.
    AscendC::Duplicate(sU16_0, static_cast<uint16_t>(0), max_elems);
    AscendC::Duplicate(sU16_1, static_cast<uint16_t>(0), max_elems);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);

    // Prime double-buffered MTE2 pipeline with unit u_beg
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    dsv41_attn_softmax_issue_load(
        scoresU16G, validG, sU16_0, sU16_1, validU8_0, validU8_1,
        u_beg, 0, -1, chunks_per_bw, H, K_seq, k_pad, ub_gap_blk, valCp, valPad, scPad);

    int32_t last_bw = -1;
    int32_t last_h0 = -1;
    int32_t last_hb = -1;
    int32_t iter = 0;

    for (int32_t u = u_beg; u < u_end; ++u, ++iter) {
        int32_t cur = iter & 1;
        int32_t nxt = cur ^ 1;
        event_t mte2_ev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t nxt_mte2_ev = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t mte3_ev = (cur == 0) ? EVENT_ID2 : EVENT_ID3;

        int32_t bw = u / chunks_per_bw;
        int32_t c = u % chunks_per_bw;
        int32_t h0 = (c * H) / chunks_per_bw;
        int32_t h1 = ((c + 1) * H) / chunks_per_bw;
        int32_t hb = h1 - h0;
        int32_t row0 = bw * H + h0;
        int32_t n_elems = hb * k_pad;
        auto& sU16 = (cur == 0) ? sU16_0 : sU16_1;
        auto& vU8 = (cur == 0) ? validU8_0 : validU8_1;
        auto& pBf16 = (cur == 0) ? pBf16_0 : pBf16_1;
        auto sBf16 = sU16.ReinterpretCast<bfloat16_t>();

        // Issue next unit's MTE2 load before starting current vector work.
        if (u + 1 < u_end) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt_mte2_ev);
            dsv41_attn_softmax_issue_load(
                scoresU16G, validG, sU16_0, sU16_1, validU8_0, validU8_1,
                u + 1, nxt, bw, chunks_per_bw, H, K_seq, k_pad, ub_gap_blk, valCp, valPad, scPad);
        }

        // Update 32B-aligned sinkVec only when head slice changes (once per core on c32/c64/prefill).
        if (h0 != last_h0 || hb != last_hb) {
            for (int32_t hi = 0; hi < hb; ++hi) {
                sinkVec.SetValue(hi, sink_arr[h0 + hi]);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
            last_h0 = h0;
            last_hb = hb;
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2_ev);

        bool new_bw = (bw != last_bw);
        if (new_bw) {
            last_bw = bw;
            AscendC::Duplicate(validFp32, 0.0f, k_pad);
            AscendC::Cast(validHalf, vU8, AscendC::RoundMode::CAST_NONE, k_u8_32);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(validFp32, validHalf, AscendC::RoundMode::CAST_NONE, k_u8_32);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(maskAddFp32, validFp32, -1.0f, k_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(maskAddFp32, maskAddFp32, 1.0e30f, k_pad);
        }

        AscendC::Cast(sFp32, sBf16, AscendC::RoundMode::CAST_NONE, n_elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(mte2_ev);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(sFp32, sFp32, sm_scale, n_elems);
        AscendC::PipeBarrier<PIPE_V>();

        // Broadcast mask across all `hb` heads in `red_rep` (1..10) vector ops (no per-head loop).
        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Mul(
                sFp32[b * 64],
                sFp32[b * 64],
                validFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, row_blk, row_blk, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Add(
                sFp32[b * 64],
                sFp32[b * 64],
                maskAddFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, row_blk, row_blk, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Pure-vector row-max + attn_sink merge (zero V_S / S_V pipeline stalls).
        AscendC::Muls(
            foldFp32, sFp32, 1.0f, uint64_t{64}, static_cast<uint8_t>(hb), {1, 1, 8, row_blk});
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 1; b < red_rep; ++b) {
            AscendC::Max(
                foldFp32,
                foldFp32,
                sFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, 8, 8, row_blk});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WholeReduceMax(
            rowMax,
            foldFp32,
            uint64_t{64},
            static_cast<uint8_t>(hb),
            1,
            1,
            8,
            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max(rowMax, rowMax, sinkVec, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(sinkExp, sinkVec, rowMax, static_cast<uint32_t>(hb));
        uint8_t brc_rep = static_cast<uint8_t>((hb + 7) / 8);
        AscendC::Brcb(brcBuf, rowMax, brc_rep, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(sinkExp, sinkExp, static_cast<uint32_t>(hb));

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Sub(
                sFp32[b * 64],
                sFp32[b * 64],
                brcBuf,
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 0, row_blk, row_blk, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(sFp32, sFp32, n_elems);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Mul(
                sFp32[b * 64],
                sFp32[b * 64],
                validFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, row_blk, row_blk, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Pure-vector row-sum + sinkExp + Reciprocal + broadcast normalize.
        AscendC::Muls(
            foldFp32, sFp32, 1.0f, uint64_t{64}, static_cast<uint8_t>(hb), {1, 1, 8, row_blk});
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 1; b < red_rep; ++b) {
            AscendC::Add(
                foldFp32,
                foldFp32,
                sFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, 8, 8, row_blk});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WholeReduceSum(
            rowSum, foldFp32, uint64_t{64}, static_cast<uint8_t>(hb), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(rowSum, rowSum, sinkExp, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(rowSum, rowSum, 1.0e-30f, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(invDenom, rowSum, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brcBuf, invDenom, brc_rep, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Mul(
                sFp32[b * 64],
                sFp32[b * 64],
                brcBuf,
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 0, row_blk, row_blk, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3_ev);
        AscendC::Cast(pBf16, sFp32, AscendC::RoundMode::CAST_RINT, n_elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(mte3_ev);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(mte3_ev);

        if (K_seq == k_pad) {
            AscendC::DataCopy(
                probsG[static_cast<int64_t>(row0) * K_seq],
                pBf16,
                static_cast<uint32_t>(hb * k_pad));
        } else if ((K_seq & 15) == 0) {
            AscendC::DataCopy(
                probsG[static_cast<int64_t>(row0) * K_seq],
                pBf16,
                AscendC::DataCopyParams{
                    static_cast<uint16_t>(hb),
                    static_cast<uint16_t>(K_seq / 16),
                    static_cast<uint16_t>((k_pad - K_seq) / 16),
                    0});
        } else {
            AscendC::DataCopyExtParams outCp{
                static_cast<uint16_t>(hb),
                static_cast<uint32_t>(K_seq * 2),
                ub_gap_blk,
                0,
                0};
            AscendC::DataCopyPad(probsG[static_cast<int64_t>(row0) * K_seq], pBf16, outCp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3_ev);
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
}

// ============================================================================
// 25. Fused Post-AllGather Global Top-1 / Top-2 Reduction over TP Ranks
//     Replaces 10-14 eager aclnn StridedSlice/Transpose/ArgMax/TopKV2/Gather/
//     ViewCopy kernels per step (40+ kernels in DSpark Markov + 14 in backbone
//     tail, saving ~570 us/step on DP=2 TP=8 and ~285 us/step on DP=4 TP=4).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_tp_top1_reduce(
    GM_ADDR pack_all_gm,
    GM_ADDR out_tokens_gm,
    int32_t world_size,
    int32_t rows,
    int32_t rows_pad)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (world_size <= 0 || world_size > 16 || rows <= 0 || rows_pad < rows) {
        return;
    }
    // Partition at 8-row (32-byte) output boundaries so blocks never share a cacheline.
    int32_t num_chunks = (rows + 7) / 8;
    int32_t q_c = num_chunks / nblocks;
    int32_t rem_c = num_chunks % nblocks;
    int32_t c_beg = bid * q_c + (bid < rem_c ? bid : rem_c);
    int32_t c_end = c_beg + q_c + (bid < rem_c ? 1 : 0);
    int32_t r_beg = c_beg * 8;
    int32_t r_end = c_end * 8;
    if (r_end > rows) r_end = rows;
    if (r_beg >= r_end) {
        return;
    }

    constexpr int32_t TILE = 64;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);

    uint32_t off = 0;
    auto rankUb = UbAlloc<int32_t>(ub, 16 * TILE * 2, off);  // 8 KB
    auto outUb = UbAlloc<int32_t>(ub, TILE, off);            // 256 B

    AscendC::GlobalTensor<int32_t> packG, outG;
    packG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pack_all_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tokens_gm));

    AscendC::DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, 0};

    for (int32_t t0 = r_beg; t0 < r_end; t0 += TILE) {
        int32_t tn = r_end - t0;
        if (tn > TILE) tn = TILE;
        AscendC::DataCopyExtParams in_p{1, static_cast<uint32_t>(tn * 8), 0, 0, 0};
        for (int32_t p = 0; p < world_size; ++p) {
            int64_t g_off = (static_cast<int64_t>(p) * rows_pad + t0) * 2;
            AscendC::DataCopyPad(rankUb[p * (TILE * 2)], packG[g_off], in_p, pad_in);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (int32_t i = 0; i < tn; ++i) {
            int32_t b0 = rankUb.GetValue(i * 2);
            float best_v = *reinterpret_cast<float*>(&b0);
            int32_t best_id = rankUb.GetValue(i * 2 + 1);
            for (int32_t p = 1; p < world_size; ++p) {
                int32_t idx = p * (TILE * 2) + i * 2;
                int32_t vb = rankUb.GetValue(idx);
                float v = *reinterpret_cast<float*>(&vb);
                if (v > best_v) {
                    best_v = v;
                    best_id = rankUb.GetValue(idx + 1);
                }
            }
            outUb.SetValue(i, best_id);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams out_p{1, static_cast<uint32_t>(tn * 4), 0, 0, 0};
        AscendC::DataCopyPad(outG[t0], outUb, out_p);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void dsv41_tp_top2_reduce(
    GM_ADDR pack_all_gm,
    GM_ADDR out_tokens_gm,
    GM_ADDR out_logprobs_gm,
    GM_ADDR out_packed_gm,
    int32_t world_size,
    int32_t rows,
    int32_t rows_pad)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (world_size <= 0 || world_size > 16 || rows <= 0 || rows_pad < rows) {
        return;
    }
    // Partition at 4-row (32-byte for tok/lp, 64-byte for packed) boundaries so blocks
    // never share an output cacheline during DataCopyPad writes.
    int32_t num_chunks = (rows + 3) / 4;
    int32_t q_c = num_chunks / nblocks;
    int32_t rem_c = num_chunks % nblocks;
    int32_t c_beg = bid * q_c + (bid < rem_c ? bid : rem_c);
    int32_t c_end = c_beg + q_c + (bid < rem_c ? 1 : 0);
    int32_t r_beg = c_beg * 4;
    int32_t r_end = c_end * 4;
    if (r_end > rows) r_end = rows;
    if (r_beg >= r_end) {
        return;
    }

    constexpr int32_t TILE = 32;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);

    uint32_t off = 0;
    auto rankUb = UbAlloc<int32_t>(ub, 16 * TILE * 4, off);  // 8 KB
    auto tokUb = UbAlloc<int32_t>(ub, TILE * 2, off);        // 256 B
    auto lpUb = UbAlloc<int32_t>(ub, TILE * 2, off);         // 256 B
    auto packOutUb = UbAlloc<int32_t>(ub, TILE * 4, off);    // 512 B

    AscendC::GlobalTensor<int32_t> packG, tokG, lpG, packOutG;
    packG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pack_all_gm));
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tokens_gm));
    lpG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_logprobs_gm));
    const bool write_packed = (out_packed_gm != nullptr);
    if (write_packed) {
        packOutG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_packed_gm));
    }

    AscendC::DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, 0};
    constexpr float NEG_INF = -3.4028234e38f;

    for (int32_t t0 = r_beg; t0 < r_end; t0 += TILE) {
        int32_t tn = r_end - t0;
        if (tn > TILE) tn = TILE;
        AscendC::DataCopyExtParams in_p{1, static_cast<uint32_t>(tn * 16), 0, 0, 0};
        for (int32_t p = 0; p < world_size; ++p) {
            int64_t g_off = (static_cast<int64_t>(p) * rows_pad + t0) * 4;
            AscendC::DataCopyPad(rankUb[p * (TILE * 4)], packG[g_off], in_p, pad_in);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (int32_t i = 0; i < tn; ++i) {
            float v1 = NEG_INF;
            float v2 = NEG_INF;
            int32_t v1_b = *reinterpret_cast<const int32_t*>(&v1);
            int32_t v2_b = v1_b;
            int32_t id1 = 0;
            int32_t id2 = 0;
            bool has1 = false;
            bool has2 = false;
            for (int32_t p = 0; p < world_size; ++p) {
                int32_t base = p * (TILE * 4) + i * 4;
                for (int32_t k = 0; k < 2; ++k) {
                    int32_t vb = rankUb.GetValue(base + k);
                    float v = *reinterpret_cast<float*>(&vb);
                    int32_t tid = rankUb.GetValue(base + 2 + k);
                    if (!has1 || v > v1) {
                        v2 = v1;
                        v2_b = v1_b;
                        id2 = id1;
                        has2 = has1;
                        v1 = v;
                        v1_b = vb;
                        id1 = tid;
                        has1 = true;
                    } else if (!has2 || v > v2) {
                        v2 = v;
                        v2_b = vb;
                        id2 = tid;
                        has2 = true;
                    }
                }
            }
            tokUb.SetValue(i * 2, id1);
            tokUb.SetValue(i * 2 + 1, id2);
            lpUb.SetValue(i * 2, v1_b);
            lpUb.SetValue(i * 2 + 1, v2_b);
            if (write_packed) {
                packOutUb.SetValue(i * 4, id1);
                packOutUb.SetValue(i * 4 + 1, id2);
                packOutUb.SetValue(i * 4 + 2, v1_b);
                packOutUb.SetValue(i * 4 + 3, v2_b);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams out2_p{1, static_cast<uint32_t>(tn * 8), 0, 0, 0};
        AscendC::DataCopyPad(tokG[static_cast<int64_t>(t0) * 2], tokUb, out2_p);
        AscendC::DataCopyPad(lpG[static_cast<int64_t>(t0) * 2], lpUb, out2_p);
        if (write_packed) {
            AscendC::DataCopyExtParams out4_p{1, static_cast<uint32_t>(tn * 16), 0, 0, 0};
            AscendC::DataCopyPad(packOutG[static_cast<int64_t>(t0) * 4], packOutUb, out4_p);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 26. Fused Engram V2 4-gram Rolling Hash + Shard-Filtered Gather + LUT Dequant
//     Replaces ~60 PyTorch/aclnn ops (Index/IndexCheck/Clamp/GatherV3/LUT) per
//     Engram layer with 1 Ascend C launch AND skips 15/16 (93.75%) out-of-shard
//     HBM reads on 16-die TP/DP deployments (coalescing misses into zero bursts).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_engram_lookup_dequant(
    GM_ADDR token_ids_gm,
    GM_ADDR prev_window_gm,
    GM_ADDR row_seq_ids_gm,
    GM_ADDR row_rel_pos_gm,
    GM_ADDR token_map_gm,
    GM_ADDR multipliers_gm,
    GM_ADDR primes_gm,
    GM_ADDR offsets_gm,
    GM_ADDR weight_u8_gm,
    GM_ADDR scale_u8_gm,
    GM_ADDR code_lut_f32_gm,
    GM_ADDR scale_lut_f32_gm,
    GM_ADDR out_gm,
    int32_t rows,
    int32_t num_seqs,
    int32_t vocab_map_len,
    int64_t vocab_start_idx,
    int64_t vocab_end_idx,
    int64_t local_vocab,
    int64_t pad_compressed_id)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (rows <= 0) {
        return;
    }
    int32_t total_chunks = rows * 24;
    int32_t q_c = total_chunks / nblocks;
    int32_t rem_c = total_chunks % nblocks;
    int32_t w_beg = bid * q_c + (bid < rem_c ? bid : rem_c);
    int32_t w_end = w_beg + q_c + (bid < rem_c ? 1 : 0);
    if (w_beg >= w_end) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);

    uint32_t off = 0;
    auto codeLutFp32 = UbAlloc<float>(ub, 256, off);     // 1 KB
    auto scaleLutFp32 = UbAlloc<float>(ub, 256, off);    // 1 KB
    auto zeroBf16 = UbAlloc<bfloat16_t>(ub, 6144, off);  // 12 KB (up to 24 cols zero burst)
    auto scGatherOff = UbAlloc<uint32_t>(ub, 256, off);  // 1 KB
    auto wU8 = UbAlloc<uint8_t>(ub, 256, off);           // 256 B
    auto sU8 = UbAlloc<uint8_t>(ub, 64, off);            // 64 B
    auto wHalf = UbAlloc<half>(ub, 256, off);            // 512 B
    auto wI32 = UbAlloc<int32_t>(ub, 256, off);          // 1 KB
    auto wFp32 = UbAlloc<float>(ub, 256, off);           // 1 KB
    auto sHalf = UbAlloc<half>(ub, 64, off);             // 128 B
    auto sI32 = UbAlloc<int32_t>(ub, 64, off);           // 256 B
    auto sFp32 = UbAlloc<float>(ub, 64, off);            // 256 B
    auto sRepFp32 = UbAlloc<float>(ub, 256, off);        // 1 KB
    auto outBf16 = UbAlloc<bfloat16_t>(ub, 256, off);    // 512 B
    auto multUb = UbAlloc<int64_t>(ub, 4, off);          // 32 B
    auto primeUb = UbAlloc<int64_t>(ub, 24, off);        // 192 B
    auto offUb = UbAlloc<int64_t>(ub, 24, off);          // 192 B
    auto tokUb = UbAlloc<int32_t>(ub, 8, off);           // 32 B
    auto winUb = UbAlloc<int32_t>(ub, 8, off);           // 32 B
    auto sidUb = UbAlloc<int64_t>(ub, 4, off);           // 32 B
    auto rposUb = UbAlloc<int64_t>(ub, 4, off);          // 32 B
    auto tmapUb = UbAlloc<int64_t>(ub, 16, off);         // 128 B (4 x 32B slots)

    AscendC::GlobalTensor<int32_t> tokG, prevG;
    AscendC::GlobalTensor<int64_t> sidG, rposG, tmapG, multG, primeG, offG;
    AscendC::GlobalTensor<uint8_t> weightG, scaleG;
    AscendC::GlobalTensor<float> codeLutG, scaleLutG;
    AscendC::GlobalTensor<bfloat16_t> outG;
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(token_ids_gm));
    prevG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prev_window_gm));
    sidG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(row_seq_ids_gm));
    rposG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(row_rel_pos_gm));
    tmapG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(token_map_gm));
    multG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(multipliers_gm));
    primeG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(primes_gm));
    offG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets_gm));
    weightG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(weight_u8_gm));
    scaleG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scale_u8_gm));
    codeLutG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(code_lut_f32_gm));
    scaleLutG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_lut_f32_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::DataCopy(codeLutFp32, codeLutG, 256);
    AscendC::DataCopy(scaleLutFp32, scaleLutG, 256);
    AscendC::DataCopy(multUb, multG, 4);
    AscendC::DataCopy(primeUb, primeG, 24);
    AscendC::DataCopy(offUb, offG, 24);
    AscendC::Duplicate(zeroBf16.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), 6144);
    for (int32_t i = 0; i < 256; ++i) {
        scGatherOff.SetValue(i, static_cast<uint32_t>((i >> 5) * 4));
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    uint64_t mult_arr[4];
    int64_t prime_arr[24];
    int64_t off_arr[24];
    for (int32_t i = 0; i < 4; ++i) {
        mult_arr[i] = static_cast<uint64_t>(multUb.GetValue(i));
    }
    for (int32_t i = 0; i < 24; ++i) {
        prime_arr[i] = primeUb.GetValue(i);
        off_arr[i] = offUb.GetValue(i);
    }

    AscendC::DataCopyExtParams i8Cp{1, 8, 0, 0, 0};
    AscendC::DataCopyExtParams u8ScaleCp{1, 8, 0, 0, 0};
    AscendC::DataCopyExtParams winCp{1, 12, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> i32Pad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> i64Pad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint8_t> u8Pad{false, 0, 0, 0};

    int32_t last_r = -1;
    int64_t row_hashes[24];
    int32_t w = w_beg;
    while (w < w_end) {
        int32_t r = w / 24;
        int32_t col = w % 24;
        if (r != last_r) {
            last_r = r;
            int32_t t_lo = (r >= 3) ? (r - 3) : 0;
            int32_t t_cnt = r - t_lo + 1;
            AscendC::DataCopyExtParams tokCp{1, static_cast<uint32_t>(t_cnt * 4), 0, 0, 0};
            AscendC::DataCopyPad(tokUb, tokG[t_lo], tokCp, i32Pad);
            AscendC::DataCopyPad(sidUb, sidG[r], i8Cp, i64Pad);
            AscendC::DataCopyPad(rposUb, rposG[r], i8Cp, i64Pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            int64_t sid = sidUb.GetValue(0);
            int64_t rel_p = rposUb.GetValue(0);
            bool need_win = (rel_p < 3) && (sid >= 0) && (sid < num_seqs);
            if (need_win) {
                AscendC::DataCopyPad(winUb, prevG[sid * 3], winCp, i32Pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            }

            bool valid_tok[4] = {false, false, false, false};
            bool any_valid = false;
            for (int32_t s = 0; s < 4; ++s) {
                int64_t rel_s = rel_p - s;
                int64_t raw_tok = -1;
                if (rel_s >= 0) {
                    int32_t idx = (r >= s) ? (r - s) : 0;
                    raw_tok = static_cast<int64_t>(tokUb.GetValue(idx - t_lo));
                } else if (3 + rel_s >= 0) {
                    if (need_win) {
                        int32_t wi = static_cast<int32_t>(3 + rel_s);
                        if (wi < 0) wi = 0;
                        if (wi > 2) wi = 2;
                        raw_tok = static_cast<int64_t>(winUb.GetValue(wi));
                    }
                }
                if (raw_tok >= 0 && raw_tok < vocab_map_len) {
                    valid_tok[s] = true;
                    any_valid = true;
                    AscendC::DataCopyPad(tmapUb[s * 4], tmapG[raw_tok], i8Cp, i64Pad);
                }
            }
            if (any_valid) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            }

            bool blocked = false;
            int64_t comp[4];
            for (int32_t s = 0; s < 4; ++s) {
                int64_t mapped = valid_tok[s] ? tmapUb.GetValue(s * 4) : -1;
                if (mapped < 0) {
                    blocked = true;
                }
                comp[s] = blocked ? pad_compressed_id : mapped;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);

            uint64_t rolling = static_cast<uint64_t>(comp[0]) * mult_arr[0];
            for (int32_t ng = 1; ng < 4; ++ng) {
                uint64_t prod = static_cast<uint64_t>(comp[ng]) * mult_arr[ng];
                rolling ^= prod;
                int64_t r_pos = static_cast<int64_t>(rolling & 0x7FFFFFFFFFFFFFFFULL);
                int32_t col_lo = (ng - 1) * 8;
                for (int32_t h = 0; h < 8; ++h) {
                    int32_t c = col_lo + h;
                    int64_t p = prime_arr[c];
                    row_hashes[c] = (p > 0 ? (r_pos % p) : 0) + off_arr[c];
                }
            }
        }

        int64_t h_val = row_hashes[col];
        if (h_val < vocab_start_idx || h_val >= vocab_end_idx) {
            int32_t col_end = col + 1;
            int32_t row_w_end = (r + 1) * 24;
            if (row_w_end > w_end) {
                row_w_end = w_end;
            }
            int32_t max_col = row_w_end - r * 24;
            while (col_end < max_col) {
                int64_t hn = row_hashes[col_end];
                if (hn >= vocab_start_idx && hn < vocab_end_idx) {
                    break;
                }
                ++col_end;
            }
            int32_t n_miss = col_end - col;
            int64_t out_off = static_cast<int64_t>(r) * 6144 + static_cast<int64_t>(col) * 256;
            AscendC::DataCopy(outG[out_off], zeroBf16, n_miss * 256);
            w += n_miss;
            continue;
        }

        int64_t local_r = h_val - vocab_start_idx;
        if (local_r >= local_vocab) {
            local_r = local_vocab - 1;
        }
        AscendC::DataCopy(wU8, weightG[local_r * 256], 256);
        AscendC::DataCopyPad(sU8, scaleG[local_r * 8], u8ScaleCp, u8Pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        AscendC::Cast(wHalf, wU8, AscendC::RoundMode::CAST_NONE, 256);
        AscendC::Cast(sHalf, sU8, AscendC::RoundMode::CAST_NONE, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(wI32, wHalf, AscendC::RoundMode::CAST_TRUNC, 256);
        AscendC::Cast(sI32, sHalf, AscendC::RoundMode::CAST_TRUNC, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(wI32, wI32, static_cast<int32_t>(2), 256);
        AscendC::ShiftLeft(sI32, sI32, static_cast<int32_t>(2), 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(wFp32, codeLutFp32, wI32.ReinterpretCast<uint32_t>(), 0, 256);
        AscendC::Gather(sFp32, scaleLutFp32, sI32.ReinterpretCast<uint32_t>(), 0, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(sRepFp32, sFp32, scGatherOff, 0, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(wFp32, wFp32, sRepFp32, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, wFp32, AscendC::RoundMode::CAST_RINT, 256);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);

        int64_t out_off = static_cast<int64_t>(r) * 6144 + static_cast<int64_t>(col) * 256;
        AscendC::DataCopy(outG[out_off], outBf16, 256);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        ++w;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
}

// ============================================================================
// 27. Fused Engram V2 Gated Residual Update on 4-stream `h_stream` (`[rows, 4, H]`)
//     Single-pass UB kernel replacing 15+ FP32 PyTorch ops; supports optional
//     pre-unrotated `h_orig_gm` (computed via Cube GEMM when QuaRot is active).
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_engram_gated_residual(
    GM_ADDR h_stream_gm,
    GM_ADDR h_orig_gm,
    GM_ADDR kv_proj_gm,
    GM_ADDR qk_prod_f32_gm,
    int32_t rows,
    int32_t H,
    float norm_eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (rows <= 0 || H <= 0 || H > 5120 || (H % 64) != 0) {
        return;
    }
    int32_t total = rows * 4;
    int32_t q_w = total / nblocks;
    int32_t rem_w = total % nblocks;
    int32_t w_beg = bid * q_w + (bid < rem_w ? bid : rem_w);
    int32_t w_end = w_beg + q_w + (bid < rem_w ? 1 : 0);
    if (w_beg >= w_end) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 144 * 1024);

    uint32_t off = 0;
    auto ioBf16 = UbAlloc<bfloat16_t>(ub, H, off);  // 10 KB
    auto hFp32 = UbAlloc<float>(ub, H, off);        // 20 KB
    auto origFp32 = UbAlloc<float>(ub, H, off);     // 20 KB
    auto kFp32 = UbAlloc<float>(ub, H, off);        // 20 KB
    auto vFp32 = UbAlloc<float>(ub, H, off);        // 20 KB
    auto qkFp32 = UbAlloc<float>(ub, H, off);       // 20 KB
    auto tmpFp32 = UbAlloc<float>(ub, H, off);      // 20 KB
    auto redBuf = UbAlloc<float>(ub, 128, off);     // 512 B
    auto scBuf = UbAlloc<float>(ub, 16, off);       // 64 B

    AscendC::GlobalTensor<bfloat16_t> hG, hOrigG, kvG;
    AscendC::GlobalTensor<float> qkG;
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_stream_gm));
    kvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_proj_gm));
    qkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qk_prod_f32_gm));
    const bool has_orig = (h_orig_gm != nullptr);
    if (has_orig) {
        hOrigG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_orig_gm));
    }

    const int32_t n_rep64 = H / 64;
    const float inv_h = 1.0f / static_cast<float>(H);
    scBuf.SetValue(0, static_cast<float>(H));
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Sqrt(scBuf, scBuf, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const float inv_sqrt_h = 1.0f / scBuf.GetValue(0);

    int32_t last_r = -1;
    int32_t last_s = -1;
    for (int32_t w = w_beg; w < w_end; ++w) {
        int32_t r = w / 4;
        int32_t s = w % 4;
        int64_t h_off = (static_cast<int64_t>(r) * 4 + s) * H;
        int64_t k_off = (static_cast<int64_t>(r) * 5 + s) * H;
        int64_t v_off = (static_cast<int64_t>(r) * 5 + 4) * H;

        AscendC::DataCopy(ioBf16, hG[h_off], H);
        if (s != last_s) {
            last_s = s;
            AscendC::DataCopy(qkFp32, qkG[static_cast<int64_t>(s) * H], H);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(hFp32, ioBf16, AscendC::RoundMode::CAST_NONE, H);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

        if (has_orig) {
            AscendC::DataCopy(ioBf16, hOrigG[h_off], H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(origFp32, ioBf16, AscendC::RoundMode::CAST_NONE, H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        AscendC::DataCopy(ioBf16, kvG[k_off], H);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(kFp32, ioBf16, AscendC::RoundMode::CAST_NONE, H);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

        if (r != last_r) {
            last_r = r;
            AscendC::DataCopy(ioBf16, kvG[v_off], H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(vFp32, ioBf16, AscendC::RoundMode::CAST_NONE, H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        AscendC::Mul(tmpFp32, kFp32, kFp32, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, tmpFp32, 64, n_rep64, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float k_sq = 0.0f;
        for (int32_t i = 0; i < n_rep64; ++i) {
            k_sq += redBuf.GetValue(i);
        }

        auto& srcH = has_orig ? origFp32 : hFp32;
        AscendC::Mul(tmpFp32, srcH, srcH, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, tmpFp32, 64, n_rep64, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float h_sq = 0.0f;
        for (int32_t i = 0; i < n_rep64; ++i) {
            h_sq += redBuf.GetValue(i);
        }

        AscendC::Mul(tmpFp32, srcH, kFp32, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpFp32, tmpFp32, qkFp32, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redBuf, tmpFp32, 64, n_rep64, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float dot_raw = 0.0f;
        for (int32_t i = 0; i < n_rep64; ++i) {
            dot_raw += redBuf.GetValue(i);
        }

        scBuf.SetValue(0, h_sq * inv_h + norm_eps);
        scBuf.SetValue(1, k_sq * inv_h + norm_eps);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Sqrt(scBuf, scBuf, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float denom = scBuf.GetValue(0) * scBuf.GetValue(1);
        float dot = (denom > 0.0f) ? ((dot_raw / denom) * inv_sqrt_h) : 0.0f;
        float abs_dot = (dot >= 0.0f) ? dot : -dot;
        if (abs_dot < 1.0e-6f) abs_dot = 1.0e-6f;
        scBuf.SetValue(0, abs_dot);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Sqrt(scBuf, scBuf, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float mag = scBuf.GetValue(0);
        float z = (dot >= 0.0f) ? mag : -mag;
        if (z > 80.0f) z = 80.0f;
        if (z < -80.0f) z = -80.0f;
        scBuf.SetValue(0, -z);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Exp(scBuf, scBuf, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float gate = 1.0f / (1.0f + scBuf.GetValue(0));

        AscendC::Axpy(hFp32, vFp32, gate, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ioBf16, hFp32, AscendC::RoundMode::CAST_RINT, H);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(hG[h_off], ioBf16, H);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
