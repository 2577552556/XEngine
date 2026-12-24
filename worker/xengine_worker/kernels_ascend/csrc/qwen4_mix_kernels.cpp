// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Single-Kernel Mix (20 AIC + 40 AIV, KERNEL_TYPE_MIX_AIC_1_2) Fused W8A8 MoE
// for Qwen4-35B-A3B on Huawei Ascend 910C (Atlas A3).
//
// Fuses the entire Qwen4 routed + shared MoE + optional HCCS P2P AllReduce
// into ONE kernel launch per layer (supports TP/EP in {2, 4, 8, 16}, E_loc <= 128,
// H=2048, I=512, top_k=8, unclamped exact SwiGLU):
//   AIV Stage 1: dynamic INT8 quant mx -> route_scan (E_loc<=128) -> route_assign
//                -> route_scatter -> gather_a_zz
//   AIC Stage 2: 4-deep direct GM->L0A Cube W8A8 GMM13 (N=2*I=1024, K=H=2048)
//   AIV Stage 3: fused dequant + unclamped SwiGLU + dynamic INT8 quant + a2_zz pack
//   AIC Stage 4: 4-deep direct GM->L0A Cube W8A8 GMM2  (N=H=2048, K=I=512)
//   AIV Stage 5: dequant_reduce + fused (+ shared_partial * shared_gate)
//                + optional in-kernel 40-core HCCS P2P AllReduce BF16

#include "kernel_operator.h"

namespace {

constexpr int64_t Q4_MIX_P2P_FLAG_SLOT_BYTES = 2048;
constexpr int64_t Q4_MIX_P2P_DATA_BASE_OFF   = 8192;
constexpr int64_t Q4_MIX_P2P_DATA_SLOT_BYTES = 8 * 1024 * 1024;
constexpr int64_t Q4_MIX_P2P_MC_FLAG_SLOT_BYTES = 4096;
constexpr int64_t Q4_MIX_P2P_MC_DATA_BASE_OFF   = 16384;
constexpr int64_t Q4_MIX_P2P_MC_DATA_SLOT_BYTES = 32 * 1024 * 1024;
constexpr int32_t Q4_MIX_MAX_E_LOC           = 128;
constexpr int32_t Q4_MIX_MAX_SLOTS           = 768;
constexpr int32_t Q4_MIX_MAX_PER_EXP         = 1024;
constexpr int32_t Q4_MIX_HC_STREAMS          = 4;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> Q4MixUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

__aicore__ inline int64_t q4_mix_p2p_load_i64_mte2(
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

__aicore__ inline void q4_mix_p2p_copy_stream_2buf(
    AscendC::GlobalTensor<bfloat16_t>& inG,
    AscendC::GlobalTensor<bfloat16_t>& dstG,
    AscendC::LocalTensor<bfloat16_t>& buf0,
    AscendC::LocalTensor<bfloat16_t>& buf1,
    int32_t total_elems)
{
    constexpr int32_t CHUNK = 24576;  // 48 KB per buffer -> 96 KB total
    if (total_elems <= 0) {
        return;
    }
    if (total_elems <= CHUNK) {
        AscendC::DataCopy(buf0, inG[0], total_elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopy(dstG[0], buf0, total_elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        return;
    }
    int32_t n0 = CHUNK;
    AscendC::DataCopy(buf0, inG[0], n0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    int32_t cur_off = n0;
    int32_t prev_off = 0;
    int32_t prev_n = n0;
    int32_t slot = 0;
    while (cur_off < total_elems) {
        int32_t next_n = total_elems - cur_off;
        if (next_n > CHUNK) next_n = CHUNK;
        if (slot == 0) {
            AscendC::DataCopy(buf1, inG[cur_off], next_n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(dstG[prev_off], buf0, prev_n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            AscendC::DataCopy(buf0, inG[cur_off], next_n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::DataCopy(dstG[prev_off], buf1, prev_n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
        prev_off = cur_off;
        prev_n = next_n;
        cur_off += next_n;
        slot ^= 1;
    }
    if (slot == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopy(dstG[prev_off], buf0, prev_n);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    } else {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
        AscendC::DataCopy(dstG[prev_off], buf1, prev_n);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

__aicore__ inline void q4_mix_p2p_push_and_sync(
    int32_t v_id,
    GM_ADDR local_in_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t rank,
    int32_t world_size,
    int32_t num_elems,
    int32_t use_mc_p2p,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub)
{
    int64_t elem_bytes = static_cast<int64_t>(num_elems) * 2;
    int32_t k_sub = (use_mc_p2p != 0 && (world_size == 4 || world_size == 8))
        ? (32 / world_size)
        : 1;
    int32_t total_push = world_size * k_sub;
    if (v_id < total_push) {
        int32_t p = v_id / k_sub;
        int32_t s = v_id % k_sub;
        auto flagUb = ub.Get<int64_t>()[12288];  // dedicated 96 KB offset
        __gm__ int64_t* my_ep_ptr =
            reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(v_id) * 16;
        int64_t next_ep = q4_mix_p2p_load_i64_mte2(
            reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
        int32_t slot = static_cast<int32_t>(next_ep & 3);
        int64_t data_base = (use_mc_p2p != 0)
            ? (Q4_MIX_P2P_MC_DATA_BASE_OFF
                + static_cast<int64_t>(slot) * Q4_MIX_P2P_MC_DATA_SLOT_BYTES)
            : (Q4_MIX_P2P_DATA_BASE_OFF
                + static_cast<int64_t>(slot) * Q4_MIX_P2P_DATA_SLOT_BYTES);
        int64_t flag_base = (use_mc_p2p != 0)
            ? (static_cast<int64_t>(slot) * Q4_MIX_P2P_MC_FLAG_SLOT_BYTES)
            : (static_cast<int64_t>(slot) * Q4_MIX_P2P_FLAG_SLOT_BYTES);

        uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[p];
        uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

        if (p != rank) {
            int32_t total_64 = num_elems / 64;
            int32_t base_64 = total_64 / k_sub;
            int32_t rem_64 = total_64 % k_sub;
            int32_t sub_beg = (s * base_64 + (s < rem_64 ? s : rem_64)) * 64;
            int32_t sub_elems = (base_64 + (s < rem_64 ? 1 : 0)) * 64;
            if (sub_elems > 0) {
                auto buf0 = ub.Get<bfloat16_t>()[0];
                auto buf1 = ub.Get<bfloat16_t>()[24576];
                AscendC::GlobalTensor<bfloat16_t> inG, dstG;
                inG.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm) + sub_beg);
                dstG.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(
                        peer_base + data_base + static_cast<int64_t>(rank) * elem_bytes)
                    + sub_beg);
                q4_mix_p2p_copy_stream_2buf(inG, dstG, buf0, buf1, sub_elems);
            }

            AscendC::PipeBarrier<PIPE_MTE3>();
            flagUb.SetValue(0, next_ep);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::GlobalTensor<int64_t> peerFlagG;
            peerFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
                peer_base + flag_base + static_cast<int64_t>(rank * k_sub + s) * 128));
            AscendC::DataCopy(peerFlagG, flagUb, 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);

            GM_ADDR fq = reinterpret_cast<GM_ADDR>(
                self_base + flag_base + static_cast<int64_t>(p * k_sub + s) * 128);
            while (true) {
                int64_t v = q4_mix_p2p_load_i64_mte2(fq, flagUb);
                if (v >= next_ep) break;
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
}

__aicore__ inline void q4_mix_p2p_reduce_hc_combine_rmsnorm(
    int32_t v_id,
    int32_t v_num,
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
    int32_t use_mc_p2p,
    float eps,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub)
{
    const int32_t streams_per_task = (T <= 10) ? 1 : ((T <= 20) ? 2 : 4);
    const int32_t groups_per_row = Q4_MIX_HC_STREAMS / streams_per_task;
    const int32_t total_tasks = T * groups_per_row;
    if (v_id >= total_tasks) {
        return;
    }

    auto epTmp = ub.Get<int64_t>()[12288];
    int64_t cur_ep = q4_mix_p2p_load_i64_mte2(epoch_gm, epTmp);
    int32_t slot = static_cast<int32_t>(cur_ep & 3);
    int64_t data_base = (use_mc_p2p != 0)
        ? (Q4_MIX_P2P_MC_DATA_BASE_OFF
            + static_cast<int64_t>(slot) * Q4_MIX_P2P_MC_DATA_SLOT_BYTES)
        : (Q4_MIX_P2P_DATA_BASE_OFF
            + static_cast<int64_t>(slot) * Q4_MIX_P2P_DATA_SLOT_BYTES);
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];
    const int32_t num_elems = T * H;
    const bool do_norm = (next_w_gm != nullptr && next_h_norm_gm != nullptr);

    uint32_t off = 0;
    auto inBf16_0 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
    auto inBf16_1 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
    auto sBf16 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
    auto hBf16 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
    auto outBf16 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
    auto nhBf16 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
    auto tmpF = Q4MixUbAlloc<float>(ub, H, off);
    auto accF = Q4MixUbAlloc<float>(ub, H, off);
    auto hFp32 = Q4MixUbAlloc<float>(ub, H, off);
    auto wFp32 = Q4MixUbAlloc<float>(ub, do_norm ? (Q4_MIX_HC_STREAMS * H) : 8, off);
    auto injBf16 = Q4MixUbAlloc<bfloat16_t>(ub, 16, off);
    auto injFp32 = Q4MixUbAlloc<float>(ub, 16, off);
    auto red = Q4MixUbAlloc<float>(ub, 64, off);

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
            : ((v_id % groups_per_row) * streams_per_task);
        const int32_t w_b_end = (streams_per_task == 4)
            ? Q4_MIX_HC_STREAMS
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

    for (int32_t task = v_id; task < total_tasks; task += v_num) {
        int32_t r = task / groups_per_row;
        int32_t grp = task % groups_per_row;
        int32_t b_beg = grp * streams_per_task;
        int32_t b_end = b_beg + streams_per_task;
        int64_t row_off = static_cast<int64_t>(r) * H;

        // Double-buffered 0-ULP peer reduction (exact self + ascending remote q order).
        AscendC::DataCopy(inBf16_0, selfInG[row_off], H);
        AscendC::DataCopyPad(
            injBf16, injG[static_cast<int64_t>(r) * Q4_MIX_HC_STREAMS], injCp, bf16Pad);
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
        // Drain pending V_MTE2 flags before reusing inBf16_0/1 on the next task.
        if (n_peers == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        } else if (n_peers == 1) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

        // Exact BF16 rounding of AllReduce result before HC combine.
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(sBf16, accF, AscendC::RoundMode::CAST_RINT, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(accF, sBf16, AscendC::RoundMode::CAST_NONE, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (int32_t b = b_beg; b < b_end; ++b) {
            int64_t h_off = (static_cast<int64_t>(r) * Q4_MIX_HC_STREAMS + b) * H;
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
                // Overlap hG store with GroupedGemmaRMSNorm (separate nhBf16 output).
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

template <int32_t KT>
__aicore__ inline void q4_mix_cube_w8a8_gmm_pass(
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
    constexpr int32_t W_SUB = NT_SUB * KT;   // 16 KB (KT=256) or 8 KB (KT=128)
    constexpr int32_t W_TILE = NT * KT;      // 64 KB (KT=256) or 32 KB (KT=128)
    constexpr int32_t X_TILE = KT * MT;      // 4 KB (KT=256) or 2 KB (KT=128)
    constexpr int32_t C_TILE = NT * MT;      // 4096 int32 = 16 KB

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
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 0 * NT_SUB * MT],
                    wL0A[0 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
                AscendC::LoadData(wL0A[0 * W_SUB], wG[w_off + W_TILE + 0 * W_SUB], ldpW);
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
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
                AscendC::LoadData(wL0A[1 * W_SUB], wG[w_off + W_TILE + 1 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 2 * NT_SUB * MT],
                    wL0A[2 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
                AscendC::LoadData(wL0A[2 * W_SUB], wG[w_off + W_TILE + 2 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 3 * NT_SUB * MT],
                    wL0A[3 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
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

}  // namespace

extern "C" __global__ __aicore__ void qwen4_mix_w8a8_moe(
    GM_ADDR x_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR shared_partial_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR w13_nz_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR w2_nz_gm,
    GM_ADDR w2_sc_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR x_i8_gm,
    GM_ADDR x_sc_gm,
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
    GM_ADDR y_local_gm,
    GM_ADDR moe_out_gm,
    GM_ADDR hyper_gm,
    GM_ADDR inj_gm,
    GM_ADDR next_w_gm,
    GM_ADDR next_h_norm_gm,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t rank,
    int32_t world_size,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t has_shared,
    int32_t do_p2p_ar,
    int32_t use_mc_p2p,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // ========================================================================
    // AIC PATH (20 Cube Cores): Overlapped 2-Half GMM13 + GMM2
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

        pipe.InitBuffer(inQB1, 1, MAX_SUB * MT * 2560);
        pipe.InitBuffer(wL0ABuf, 4 * W_SUB);
        pipe.InitBuffer(inQB2, 2, MAX_SUB * X_TILE);
        pipe.InitBuffer(outQCO1, 1, MAX_SUB * C_TILE * sizeof(int32_t));
        auto wL0A = wL0ABuf.Get<int8_t>();

        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

        // Barrier 1: Wait for AIV Stage 1 (quant + route + gather_a_zz)
        AscendC::SyncAll<false>();

        AscendC::GlobalTensor<int32_t> numActG, eidG;
        numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
        eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
        AscendC::DataCacheCleanAndInvalid<
            int32_t,
            AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_OUT>(numActG);
        int32_t num_groups = numActG.GetValue(1);
        if (num_groups > Q4_MIX_MAX_SLOTS) num_groups = Q4_MIX_MAX_SLOTS;
        int32_t grp_desc[Q4_MIX_MAX_SLOTS];
        for (int32_t g = 0; g < num_groups; g += 16) {
            AscendC::DataCacheCleanAndInvalid<
                int32_t,
                AscendC::CacheLine::SINGLE_CACHE_LINE,
                AscendC::DcciDst::CACHELINE_OUT>(eidG[Q4_MIX_MAX_SLOTS + g]);
        }
        for (int32_t g = 0; g < num_groups; ++g) {
            grp_desc[g] = eidG.GetValue(Q4_MIX_MAX_SLOTS + g);
        }

        int32_t g_mid = (num_groups >= 10) ? (num_groups / 2) : 0;

        // Barrier 2: AIC GMM13[0..g_mid)
        q4_mix_cube_w8a8_gmm_pass<256>(
            bid, nblocks, 0, g_mid, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Barrier 3: AIC GMM13[g_mid..num_groups) || AIV SwiGLU[0..s_mid)
        q4_mix_cube_w8a8_gmm_pass<256>(
            bid, nblocks, g_mid, num_groups, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Barrier 4: AIC GMM2[0..g_mid) || AIV SwiGLU[s_mid..num_active)
        if ((I & 255) == 0) {
            q4_mix_cube_w8a8_gmm_pass<256>(
                bid, nblocks, 0, g_mid, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        } else {
            q4_mix_cube_w8a8_gmm_pass<128>(
                bid, nblocks, 0, g_mid, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        }
        AscendC::SyncAll<false>();

        // Barrier 5: AIC GMM2[g_mid..num_groups) || AIV Dequant5a1[0..s_mid)
        if ((I & 255) == 0) {
            q4_mix_cube_w8a8_gmm_pass<256>(
                bid, nblocks, g_mid, num_groups, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        } else {
            q4_mix_cube_w8a8_gmm_pass<128>(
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
        // Stage 1a: Dynamic per-token INT8 quant mx [T, H] -> x_i8 [T, H], x_sc [T]
        //           Double-buffered MTE2/V/MTE3 on contiguous core slices + batched x_sc write.
        // --------------------------------------------------------------------
        {
            constexpr int32_t XSC_FLUSH = 256;
            uint32_t off = 0;
            auto xBf16_0 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
            auto xBf16_1 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
            auto xFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto absFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto workFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto qHalf = Q4MixUbAlloc<half>(ub, H, off);
            auto qI8_0 = Q4MixUbAlloc<int8_t>(ub, H, off);
            auto qI8_1 = Q4MixUbAlloc<int8_t>(ub, H, off);
            auto maxBuf = Q4MixUbAlloc<float>(ub, 8, off);
            auto scChunk = Q4MixUbAlloc<float>(ub, XSC_FLUSH, off);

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
                int32_t n_loc = te - tb;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(xBf16_0, xG[static_cast<int64_t>(tb) * H], H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                int32_t sc_base = tb;
                int32_t sc_cnt = 0;

                for (int32_t idx = 0; idx < n_loc; ++idx) {
                    int32_t t = tb + idx;
                    const bool is0 = ((idx & 1) == 0);
                    auto ev_cur = is0 ? EVENT_ID0 : EVENT_ID1;
                    auto ev_nxt = is0 ? EVENT_ID1 : EVENT_ID0;
                    auto& xIn = is0 ? xBf16_0 : xBf16_1;
                    auto& xNxt = is0 ? xBf16_1 : xBf16_0;
                    auto& qOut = is0 ? qI8_0 : qI8_1;

                    if (idx + 1 < n_loc) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_nxt);
                        AscendC::DataCopy(xNxt, xG[static_cast<int64_t>(t + 1) * H], H);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_nxt);
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_cur);
                    AscendC::Cast(xFp32, xIn, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_cur);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Abs(absFp32, xFp32, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, H, false);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

                    float amax = maxBuf.GetValue(0);
                    if (amax < 1.0e-8f) amax = 1.0e-8f;
                    float sc = amax / 127.0f;
                    float inv_sc = 127.0f / amax;
                    scChunk.SetValue(sc_cnt, sc);
                    sc_cnt += 1;

                    AscendC::Muls(xFp32, xFp32, inv_sc, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(xFp32, xFp32, 127.0f, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(xFp32, xFp32, -127.0f, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(qHalf, xFp32, AscendC::RoundMode::CAST_RINT, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_cur);
                    AscendC::Cast(qOut, qHalf, AscendC::RoundMode::CAST_RINT, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_cur);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_cur);
                    AscendC::DataCopy(xi8G[static_cast<int64_t>(t) * H], qOut, H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_cur);

                    if (sc_cnt == XSC_FLUSH || idx + 1 == n_loc) {
                        AscendC::DataCopyExtParams cpSc{
                            1, static_cast<uint32_t>(sc_cnt * 4), 0, 0, 0};
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                        AscendC::DataCopyPad(xscG[sc_base], scChunk, cpSc);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                        sc_base = t + 1;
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
        // Stage 1b: Vectorized V-pipe route_scan (init tok_map=-1 + CompareScalar bitmask scan)
        //           Loads topk_ids ONCE per 512-token chunk across all experts owned by this core.
        // --------------------------------------------------------------------
        {
            constexpr int32_t CHUNK_T = 512;
            constexpr int32_t MAX_CHUNK_ELEMS = CHUNK_T * 16;  // 8192
            constexpr int32_t MAP_STRIDE = 16;
            constexpr int32_t NEG_CHUNK_T = 256;
            constexpr int32_t EXP_BATCH = 4;
            uint32_t off = 0;
            auto idsI32 = Q4MixUbAlloc<int32_t>(ub, MAX_CHUNK_ELEMS, off);      // 32 KB
            auto idsF32 = Q4MixUbAlloc<float>(ub, MAX_CHUNK_ELEMS, off);        // 32 KB
            auto cmpMask = Q4MixUbAlloc<uint8_t>(ub, MAX_CHUNK_ELEMS / 8, off); // 1 KB
            auto negRow = Q4MixUbAlloc<int32_t>(ub, NEG_CHUNK_T * MAP_STRIDE, off);  // 16 KB
            auto tokOut = Q4MixUbAlloc<int32_t>(ub, EXP_BATCH * Q4_MIX_MAX_PER_EXP, off);  // 16 KB
            auto cntBuf = Q4MixUbAlloc<int32_t>(ub, 8, off);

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

                for (int32_t t0 = 0; t0 < T; t0 += CHUNK_T) {
                    int32_t nt = T - t0;
                    if (nt > CHUNK_T) nt = CHUNK_T;
                    int32_t n_elems = nt * top_k;
                    int32_t n_pad = (n_elems + 63) & ~63;
                    int32_t n_words = n_pad >> 6;

                    AscendC::DataCopyExtParams cpIds{
                        1, static_cast<uint32_t>(n_elems * 4), 0, 0, 0};
                    AscendC::DataCopyPad(
                        idsI32, idsG[static_cast<int64_t>(t0) * top_k], cpIds, padI32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                    AscendC::Cast(idsF32, idsI32, AscendC::RoundMode::CAST_NONE, n_pad);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::PipeBarrier<PIPE_V>();

                    for (int32_t m = 0; m < n_my; ++m) {
                        float target_f = static_cast<float>(e_lo + my_le[m]);
                        AscendC::CompareScalar(
                            cmpMask, idsF32, target_f, AscendC::CMPMODE::EQ, n_pad);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                        int32_t cur_c = my_cnt[m];
                        int32_t out_base = m * Q4_MIX_MAX_PER_EXP;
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
                                if (cur_c < Q4_MIX_MAX_PER_EXP) {
                                    tokOut.SetValue(out_base + cur_c, ((t0 + rel_t) << 4) | k);
                                    cur_c += 1;
                                }
                            }
                        }
                        my_cnt[m] = cur_c;
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }

                for (int32_t m = 0; m < n_my; ++m) {
                    int32_t le = my_le[m];
                    int32_t cnt = my_cnt[m];
                    cntBuf.SetValue(0, cnt);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::DataCopyPad(wsG[le], cntBuf, cp1i32);
                    if (cnt > 0) {
                        int32_t n_al = (cnt + 7) & ~7;
                        AscendC::DataCopy(
                            wsG[256 + static_cast<int64_t>(le) * Q4_MIX_MAX_PER_EXP],
                            tokOut[m * Q4_MIX_MAX_PER_EXP],
                            n_al);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1c: route_assign (v_id == 0, supports E_loc <= 128, max_slots <= 768)
        // --------------------------------------------------------------------
        if (v_id == 0) {
            uint32_t off = 0;
            auto expCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_E_LOC, off);
            auto expBaseBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_E_LOC, off);
            auto slotEidBuf = Q4MixUbAlloc<int32_t>(ub, 2 * Q4_MIX_MAX_SLOTS, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto numActBuf = Q4MixUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotEidG, slotCntG, numActG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));

            AscendC::DataCopy(expCntBuf, wsG[0], Q4_MIX_MAX_E_LOC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t cap_slots = (max_slots < Q4_MIX_MAX_SLOTS) ? max_slots : Q4_MIX_MAX_SLOTS;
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
                while (rem_sl > 0 && num_groups < Q4_MIX_MAX_SLOTS) {
                    int32_t take = (rem_sl > 4) ? 4 : rem_sl;
                    slotEidBuf.SetValue(
                        Q4_MIX_MAX_SLOTS + num_groups,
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
            AscendC::DataCopy(wsG[Q4_MIX_MAX_E_LOC], expBaseBuf, Q4_MIX_MAX_E_LOC);
            AscendC::DataCopy(numActG, numActBuf, 8);
            if (num_slots > 0) {
                int32_t n_al = (num_slots + 7) & ~7;
                int32_t g_al = (num_groups + 7) & ~7;
                AscendC::DataCopy(slotEidG, slotEidBuf, n_al);
                AscendC::DataCopy(slotEidG[Q4_MIX_MAX_SLOTS], slotEidBuf[Q4_MIX_MAX_SLOTS], g_al);
                AscendC::DataCopy(slotCntG, slotCntBuf, n_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1d: Batched MTE3 route_scatter (for le = v_id; le < E_loc; le += v_num)
        // --------------------------------------------------------------------
        {
            constexpr int32_t XSC_CACHE_CAP = 4096;
            constexpr int32_t MAP_BATCH = 64;
            uint32_t off = 0;
            auto metaBuf = Q4MixUbAlloc<int32_t>(ub, 2 * Q4_MIX_MAX_E_LOC, off);
            auto xScAll = Q4MixUbAlloc<float>(ub, XSC_CACHE_CAP, off);
            auto tokKIn = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_PER_EXP, off);
            auto tokOut = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_PER_EXP, off);
            auto scOut = Q4MixUbAlloc<float>(ub, Q4_MIX_MAX_PER_EXP, off);
            auto mapBatch = Q4MixUbAlloc<int32_t>(ub, MAP_BATCH * 8, off);
            auto scOne = Q4MixUbAlloc<float>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotTokG, tokMapG;
            AscendC::GlobalTensor<float> xscG, slotScG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            slotScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            xscG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sc_gm));

            AscendC::DataCopy(metaBuf, wsG[0], 2 * Q4_MIX_MAX_E_LOC);
            int32_t t_al = (T + 7) & ~7;
            if (t_al <= XSC_CACHE_CAP) {
                AscendC::DataCopy(xScAll, xscG[0], t_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

            for (int32_t le = v_id; le < E_loc; le += v_num) {
                int32_t cnt = metaBuf.GetValue(le);
                int32_t packed_base = metaBuf.GetValue(Q4_MIX_MAX_E_LOC + le);
                if (cnt <= 0 || packed_base < 0) continue;

                int32_t sb = packed_base >> 8;
                int32_t n_sl = packed_base & 0xFF;
                int32_t cap = n_sl * 16;
                if (cnt > cap) cnt = cap;

                int32_t n_al = (cnt + 7) & ~7;
                AscendC::DataCopy(
                    tokKIn,
                    wsG[256 + static_cast<int64_t>(le) * Q4_MIX_MAX_PER_EXP],
                    n_al);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                for (int32_t i0 = 0; i0 < cnt; i0 += MAP_BATCH) {
                    int32_t nb = cnt - i0;
                    if (nb > MAP_BATCH) nb = MAP_BATCH;
                    int64_t map_dst_off[MAP_BATCH];
                    for (int32_t j = 0; j < nb; ++j) {
                        int32_t i = i0 + j;
                        int32_t tk = tokKIn.GetValue(i);
                        int32_t t = tk >> 4;
                        int32_t k = tk & 15;
                        int32_t sl = sb + (i >> 4);
                        int32_t m = i & 15;
                        tokOut.SetValue(i, t);
                        if (t < XSC_CACHE_CAP && t_al <= XSC_CACHE_CAP) {
                            scOut.SetValue(i, xScAll.GetValue(t));
                        } else {
                            AscendC::DataCopyPad(scOne, xscG[t], cp1i32, padF32);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                            scOut.SetValue(i, scOne.GetValue(0));
                            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                        }
                        mapBatch.SetValue(j * 8, (sl << 4) | m);
                        map_dst_off[j] = static_cast<int64_t>(t) * 16 + k;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    for (int32_t j = 0; j < nb; ++j) {
                        AscendC::DataCopyPad(tokMapG[map_dst_off[j]], mapBatch[j * 8], cp1i32);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                }

                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopy(slotTokG[static_cast<int64_t>(sb) * 16], tokOut, n_sl * 16);
                AscendC::DataCopy(slotScG[static_cast<int64_t>(sb) * 16], scOut, n_sl * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1e: gather_a_zz (x_i8 -> a13_zz)
        //           For cnt>=4: batched MTE2 load + V-pipe UB transpose + double-buffered 40KB burst.
        //           For cnt<4: batched MTE2 load + compact strided MTE3 (zero write amplification).
        // --------------------------------------------------------------------
        int32_t num_active = 0;
        int32_t num_groups_v = 0;
        int32_t s_mid = 0;
        {
            uint32_t off = 0;
            auto numActBuf = Q4MixUbAlloc<int32_t>(ub, 8, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto slotEidAll = Q4MixUbAlloc<int32_t>(ub, 2 * Q4_MIX_MAX_SLOTS, off);
            auto tokIdxBuf = Q4MixUbAlloc<int32_t>(ub, 16, off);
            auto rawBuf = Q4MixUbAlloc<int8_t>(ub, 16 * H, off);
            auto zzSlot0 = Q4MixUbAlloc<int8_t>(ub, 16 * H, off);
            auto zzSlot1 = Q4MixUbAlloc<int8_t>(ub, 16 * H, off);

            AscendC::GlobalTensor<int8_t> xi8G, aZzG;
            AscendC::GlobalTensor<int32_t> cntG, tokG, numActG, eidG;
            xi8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a13_zz_gm));

            AscendC::DataCopy(numActBuf, numActG, 8);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_MIX_MAX_SLOTS);
            AscendC::DataCopy(slotEidAll, eidG, 2 * Q4_MIX_MAX_SLOTS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            num_active = numActBuf.GetValue(0);
            num_groups_v = numActBuf.GetValue(1);
            if (num_groups_v > Q4_MIX_MAX_SLOTS) num_groups_v = Q4_MIX_MAX_SLOTS;
            int32_t g_mid_v = (num_groups_v >= 10) ? (num_groups_v / 2) : 0;
            if (g_mid_v > 0) {
                s_mid = (slotEidAll.GetValue(Q4_MIX_MAX_SLOTS + g_mid_v) >> 4) & 0xFFF;
            }

            int32_t k_blocks = H / 32;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            auto rawU16 = rawBuf.ReinterpretCast<uint16_t>();
            auto zzU16_0 = zzSlot0.ReinterpretCast<uint16_t>();
            auto zzU16_1 = zzSlot1.ReinterpretCast<uint16_t>();
            const int32_t h_u16 = H / 2;
            const uint8_t rep_8blk = static_cast<uint8_t>(k_blocks / 8);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            int32_t zz_par = 0;

            for (int32_t slot = v_id; slot < num_active; slot += v_num) {
                int32_t cnt = slotCntBuf.GetValue(slot);
                AscendC::DataCopy(tokIdxBuf, tokG[static_cast<int64_t>(slot) * 16], 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                for (int32_t m = 0; m < cnt; ++m) {
                    int32_t t = tokIdxBuf.GetValue(m);
                    AscendC::DataCopy(rawBuf[m * H], xi8G[static_cast<int64_t>(t) * H], H);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;

                if (cnt >= 4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    auto ev_zz = (zz_par == 0) ? EVENT_ID0 : EVENT_ID1;
                    auto& zzSlot = (zz_par == 0) ? zzSlot0 : zzSlot1;
                    auto& zzU16 = (zz_par == 0) ? zzU16_0 : zzU16_1;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_zz);
                    for (int32_t m = 0; m < cnt; ++m) {
                        AscendC::Copy(
                            zzU16[m * 16],
                            rawU16[m * h_u16],
                            uint64_t{128},
                            rep_8blk,
                            AscendC::CopyRepeatParams{16, 1, 128, 8});
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_zz);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_zz);
                    AscendC::DataCopy(aZzG[dst_slot_base], zzSlot, 16 * H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_zz);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    zz_par ^= 1;
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    for (int32_t m = 0; m < cnt; ++m) {
                        AscendC::DataCopy(
                            aZzG[dst_slot_base + static_cast<int64_t>(m) * 32],
                            rawBuf[m * H],
                            sc_p);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                }
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        // Barrier 1: Signal AIC GMM13[0..g_mid); Barrier 2: Wait for AIC GMM13[0..g_mid)
        AscendC::SyncAll<false>();
        AscendC::SyncAll<false>();

        // --------------------------------------------------------------------
        // Stage 3: Single-pass 16-row UB Dequant + Exact Unclamped SwiGLU + Dynamic INT8 Quant
        //          Reads c13_i32 ONCE per slot (4x less GM traffic at cnt=16) and emits
        //          contiguous 10KB a2_zz bursts for cnt>=4.
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_N = 128;
            uint32_t off = 0;
            auto slotEidBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto xScBuf = Q4MixUbAlloc<float>(ub, 16, off);
            auto gatherOff = Q4MixUbAlloc<uint32_t>(ub, TILE_N, off);
            auto cTileG0 = Q4MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto cTileU0 = Q4MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto cTileG1 = Q4MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto cTileU1 = Q4MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto w13Sc = Q4MixUbAlloc<float>(ub, 2 * I, off);
            auto actI32 = Q4MixUbAlloc<int32_t>(ub, 32 * I, off);  // up to 16 tokens x (gate, up)
            auto gF = Q4MixUbAlloc<float>(ub, I, off);
            auto uF = Q4MixUbAlloc<float>(ub, I, off);
            auto tF = Q4MixUbAlloc<float>(ub, I, off);
            auto qHalf = Q4MixUbAlloc<half>(ub, I, off);
            auto qI8 = Q4MixUbAlloc<int8_t>(ub, I, off);
            auto maxBuf = Q4MixUbAlloc<float>(ub, 8, off);
            auto scOutBuf0 = Q4MixUbAlloc<float>(ub, 16, off);
            auto scOutBuf1 = Q4MixUbAlloc<float>(ub, 16, off);
            auto a2ZzSlot0 = Q4MixUbAlloc<int8_t>(ub, 16 * I, off);
            auto a2ZzSlot1 = Q4MixUbAlloc<int8_t>(ub, 16 * I, off);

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

            AscendC::DataCopy(slotEidBuf, eidG, Q4_MIX_MAX_SLOTS);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_MIX_MAX_SLOTS);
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

                    // Double-buffered single-pass gather of all cnt tokens across I tiles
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

                    for (int32_t m = 0; m < cnt; ++m) {
                        float x_sc = xScBuf.GetValue(m);
                        auto gRow = actI32[(2 * m) * I];
                        auto uRow = actI32[(2 * m + 1) * I];
                        AscendC::Cast(gF, gRow, AscendC::RoundMode::CAST_NONE, I);
                        AscendC::Cast(uF, uRow, AscendC::RoundMode::CAST_NONE, I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(gF, gF, w13Sc[0], I);
                        AscendC::Mul(uF, uF, w13Sc[I], I);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(gF, gF, x_sc, I);
                        AscendC::Muls(uF, uF, x_sc, I);
                        AscendC::PipeBarrier<PIPE_V>();

                        // Exact unclamped SwiGLU: silu(gate) * up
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
                        if (cnt >= 4) {
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Copy(
                                a2ZzU16[m * 16],
                                qI8U16,
                                uint64_t{64},
                                rep_4blk,
                                AscendC::CopyRepeatParams{16, 1, 64, 4});
                            AscendC::PipeBarrier<PIPE_V>();
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::DataCopy(
                                a2ZzG[a2_slot_base + static_cast<int64_t>(m) * 32], qI8, sc_p);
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
        // Stage 5a-1: Double-buffered (Slot x H-Tile)-parallel dequant c2_i32 -> BF16
        //             with single 2D DataCopy store per tile.
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_H = 512;
            uint32_t off = 0;
            auto slotEidBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto a2ScBuf0 = Q4MixUbAlloc<float>(ub, 16, off);
            auto a2ScBuf1 = Q4MixUbAlloc<float>(ub, 16, off);
            auto gatherOff = Q4MixUbAlloc<uint32_t>(ub, TILE_H, off);
            auto c2Tile0 = Q4MixUbAlloc<int32_t>(ub, TILE_H * 16, off);
            auto c2Tile1 = Q4MixUbAlloc<int32_t>(ub, TILE_H * 16, off);
            auto w2ScTile0 = Q4MixUbAlloc<float>(ub, TILE_H, off);
            auto w2ScTile1 = Q4MixUbAlloc<float>(ub, TILE_H, off);
            auto rowI32 = Q4MixUbAlloc<int32_t>(ub, TILE_H, off);
            auto rowFp32 = Q4MixUbAlloc<float>(ub, TILE_H, off);
            auto slotOutBf16_0 = Q4MixUbAlloc<bfloat16_t>(ub, 16 * TILE_H, off);
            auto slotOutBf16_1 = Q4MixUbAlloc<bfloat16_t>(ub, 16 * TILE_H, off);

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

            AscendC::DataCopy(slotEidBuf, eidG, Q4_MIX_MAX_SLOTS);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_MIX_MAX_SLOTS);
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

                    // Prefetch first task into slot 0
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

                        for (int32_t m = 0; m < cnt; ++m) {
                            float a2sc = a2Sc_c.GetValue(m);
                            AscendC::Gather(
                                rowI32, c2T_c, gatherOff, static_cast<uint32_t>(m * 4), TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(rowFp32, rowI32, AscendC::RoundMode::CAST_NONE, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(rowFp32, rowFp32, w2Sc_c, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Muls(rowFp32, rowFp32, a2sc, TILE_H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(
                                out_c[m * TILE_H],
                                rowFp32,
                                AscendC::RoundMode::CAST_RINT,
                                TILE_H);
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
        //             Batched metadata load + double-buffered inBf16 & outBf16.
        // --------------------------------------------------------------------
        GM_ADDR stage5_out_gm = (do_p2p_ar && world_size > 1 && peer_ptrs_gm != nullptr)
            ? y_local_gm
            : moe_out_gm;
        {
            constexpr int32_t TB = 16;
            uint32_t off = 0;
            auto tokMapChunk = Q4MixUbAlloc<int32_t>(ub, TB * 16, off);
            auto wChunk = Q4MixUbAlloc<float>(ub, TB * 16, off);
            auto sgBf16 = Q4MixUbAlloc<bfloat16_t>(ub, TB, off);
            auto sgFp32 = Q4MixUbAlloc<float>(ub, TB, off);
            auto inBf16_0 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
            auto inBf16_1 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
            auto inFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto accFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto outBf16_0 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
            auto outBf16_1 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);

            AscendC::GlobalTensor<int32_t> tokMapG;
            AscendC::GlobalTensor<float> topkWG;
            AscendC::GlobalTensor<bfloat16_t> c2Bf16G, outG, shG, sgG;
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            topkWG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(stage5_out_gm));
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

                        AscendC::Duplicate(accFp32, 0.0f, H);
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
                                AscendC::Axpy(accFp32, inFp32, src_w[j], H);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        } else {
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

        // --------------------------------------------------------------------
        // Stage 5b: Optional In-Kernel 40-Core HCCS P2P AllReduce BF16
        //           (+ optional fused HC Combine + GroupedGemmaRMSNorm)!
        //           Supports standard 8 MB P2P (8-core push) and 32 MB MC P2P (32-core push).
        // --------------------------------------------------------------------
        if (do_p2p_ar && world_size > 1 && peer_ptrs_gm != nullptr && epoch_gm != nullptr) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<true>();

            int32_t num_elems = T * H;
            q4_mix_p2p_push_and_sync(
                v_id,
                y_local_gm,
                peer_ptrs_gm,
                epoch_gm,
                rank,
                world_size,
                num_elems,
                use_mc_p2p,
                ub);

            if (hyper_gm != nullptr && inj_gm != nullptr) {
                q4_mix_p2p_reduce_hc_combine_rmsnorm(
                    v_id,
                    v_num,
                    y_local_gm,
                    peer_ptrs_gm,
                    epoch_gm,
                    hyper_gm,
                    inj_gm,
                    next_w_gm,
                    next_h_norm_gm,
                    T,
                    H,
                    rank,
                    world_size,
                    use_mc_p2p,
                    eps,
                    ub);
            } else {
                // All 40 AIV cores reduce local + remote peer slices in FP32 -> BF16
                auto flagUb = ub.Get<int64_t>()[12288];
                int64_t cur_ep = q4_mix_p2p_load_i64_mte2(epoch_gm, flagUb);
                int32_t slot = static_cast<int32_t>(cur_ep & 3);
                int64_t data_base = (use_mc_p2p != 0)
                    ? (Q4_MIX_P2P_MC_DATA_BASE_OFF
                        + static_cast<int64_t>(slot) * Q4_MIX_P2P_MC_DATA_SLOT_BYTES)
                    : (Q4_MIX_P2P_DATA_BASE_OFF
                        + static_cast<int64_t>(slot) * Q4_MIX_P2P_DATA_SLOT_BYTES);
                uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

                int32_t total_blks = num_elems / 64;
                int32_t blks_per = (total_blks + v_num - 1) / v_num;
                int32_t e_beg = v_id * blks_per * 64;
                int32_t e_end = e_beg + blks_per * 64;
                if (e_end > num_elems) e_end = num_elems;

                if (e_beg < e_end) {
                    constexpr int32_t TILE = 4096;
                    auto inBf16 = ub.Get<bfloat16_t>()[0];
                    auto tmpF = ub.Get<float>()[TILE];
                    auto accF = ub.Get<float>()[2 * TILE];
                    auto outBf16 = ub.Get<bfloat16_t>()[6 * TILE];

                    AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, outG;
                    selfDataG.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
                    selfInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_local_gm));
                    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(moe_out_gm));

                    for (int32_t e_off = e_beg; e_off < e_end; e_off += TILE) {
                        int32_t n = e_end - e_off;
                        if (n > TILE) n = TILE;

                        AscendC::DataCopy(inBf16, selfInG[e_off], n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::Cast(accF, inBf16, AscendC::RoundMode::CAST_NONE, n);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

                        for (int32_t q = 0; q < world_size; ++q) {
                            if (q == rank) continue;
                            AscendC::DataCopy(
                                inBf16,
                                selfDataG[static_cast<int64_t>(q) * num_elems + e_off],
                                n);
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
}

namespace {

constexpr int32_t Q4_MIX_GDN_D = 128;

__aicore__ inline void Q4MixVecSigmoid(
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

__aicore__ inline void Q4MixVecSilu(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& tmp,
    int32_t count)
{
    Q4MixVecSigmoid(tmp, src, tmp, count);
    AscendC::Mul(dst, src, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

// ============================================================================
// Dv-Split Multi-Core GatedDeltaNet Recurrence + Parallel Gated RMSNorm
// (KERNEL_TYPE_MIX_AIC_1_2 in MIX translation unit for hardware FFTS SyncAll<true>())
// ============================================================================
template <bool HAS_APC_SAVE>
__aicore__ inline void qwen4_gdn_delta_recurrence_splitv_gated_norm_impl(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR ssm_states_gm,
    GM_ADDR save_ssm_states_gm,
    GM_ADDR save_ssm_deltas_gm,
    GM_ADDR apc_ssm_states_gm,
    GM_ADDR apc_save_row_gm,
    GM_ADDR apc_save_dst_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR y_raw_gm,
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
    int32_t has_save,
    int32_t v_splits)
{
    if ASCEND_IS_AIC {
        return;
    }
    if ASCEND_IS_AIV {
        int32_t bid = AscendC::GetBlockIdx();
        int32_t nblocks = AscendC::GetBlockNum() * AscendC::GetTaskRatio();
        if (v_splits != 2 && v_splits != 4 && v_splits != 8) {
            v_splits = 2;
        }
        const int32_t dv_sub = Q4_MIX_GDN_D / v_splits;
        const int32_t s_elems = dv_sub * Q4_MIX_GDN_D;
        constexpr int32_t MAX_DV_SUB = 64;
        constexpr int32_t CHUNK_T = 32;
        constexpr int32_t DELTA_STRIDE = 264;
        const bool use_delta_save =
            (has_save != 0 && save_ssm_states_gm != nullptr && save_ssm_deltas_gm != nullptr);

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 120 * 1024);

        AscendC::GlobalTensor<bfloat16_t> qkvG, qkvzbaG, yRawG, outG;
        AscendC::GlobalTensor<float> ssmG, saveSsmG, saveDeltasG, apcSsmG, aLogG, dtG, nwG;
        AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
        qkvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_conv_gm));
        qkvzbaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
        ssmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_states_gm));
        aLogG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
        dtG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
        nwG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_gm));
        yRawG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_raw_gm));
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
        if constexpr (HAS_APC_SAVE) {
            if (apc_ssm_states_gm != nullptr) {
                apcSsmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(apc_ssm_states_gm));
            }
        }

        AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
        AscendC::DataCopyExtParams cpNvF32{1, static_cast<uint32_t>(n_v * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cp128Bf16{1, 256u, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

        // --------------------------------------------------------------------
        // Phase 1: (seq x n_v x v_splits)-parallel Dv-sliced GDN recurrence
        //          with chunked Q/K/V/BA preload and zero inner-loop stalls!
        // --------------------------------------------------------------------
        {
            uint32_t off = 0;
            auto S = Q4MixUbAlloc<float>(ub, MAX_DV_SUB * Q4_MIX_GDN_D, off);
            auto prod = Q4MixUbAlloc<float>(ub, MAX_DV_SUB * Q4_MIX_GDN_D, off);
            auto brcFp32 = Q4MixUbAlloc<float>(ub, MAX_DV_SUB * 8, off);
            auto qChunkFp32 = Q4MixUbAlloc<float>(ub, CHUNK_T * Q4_MIX_GDN_D, off);
            auto kChunkFp32 = Q4MixUbAlloc<float>(ub, CHUNK_T * Q4_MIX_GDN_D, off);
            auto vChunkBf16 = Q4MixUbAlloc<bfloat16_t>(ub, CHUNK_T * MAX_DV_SUB, off);
            auto yChunkBf16 = Q4MixUbAlloc<bfloat16_t>(ub, CHUNK_T * MAX_DV_SUB, off);
            auto kvFp32 = Q4MixUbAlloc<float>(ub, MAX_DV_SUB, off);
            auto vFp32 = Q4MixUbAlloc<float>(ub, MAX_DV_SUB, off);
            auto yFp32 = Q4MixUbAlloc<float>(ub, MAX_DV_SUB, off);
            auto tmpFp32 = Q4MixUbAlloc<float>(ub, MAX_DV_SUB, off);
            auto redQ = Q4MixUbAlloc<float>(ub, 2 * CHUNK_T, off);
            auto redK = Q4MixUbAlloc<float>(ub, 2 * CHUNK_T, off);
            auto aLogBuf = Q4MixUbAlloc<float>(ub, 64, off);
            auto dtBuf = Q4MixUbAlloc<float>(ub, 64, off);
            auto posChunk = Q4MixUbAlloc<int32_t>(ub, CHUNK_T, off);
            auto bVec = Q4MixUbAlloc<float>(ub, CHUNK_T, off);
            auto aVec = Q4MixUbAlloc<float>(ub, CHUNK_T, off);
            auto betaVec = Q4MixUbAlloc<float>(ub, CHUNK_T, off);
            auto decayVec = Q4MixUbAlloc<float>(ub, CHUNK_T, off);
            auto tmpVec = Q4MixUbAlloc<float>(ub, CHUNK_T, off);
            auto decScalarUb = Q4MixUbAlloc<float>(ub, 8, off);
            auto i32Buf = Q4MixUbAlloc<int32_t>(ub, 16, off);

            // Alias dead `prod` (32 KB) during chunk prep:
            // [0..8KB) qChunkBf16, [8KB..16KB) kChunkBf16, [16KB..20KB) baChunkBf16, [20KB..28KB) baChunkFp32
            auto prodBf16 = prod.ReinterpretCast<bfloat16_t>();
            auto qChunkBf16 = prodBf16[0];
            auto kChunkBf16 = prodBf16[CHUNK_T * Q4_MIX_GDN_D];
            auto baChunkBf16 = prodBf16[2 * CHUNK_T * Q4_MIX_GDN_D];
            auto baChunkFp32 = prod[5 * 1024];

            const int32_t total = num_seqs * n_v * v_splits;
            if (bid < total) {
                AscendC::Duplicate(aLogBuf, 0.0f, 64);
                AscendC::Duplicate(dtBuf, 0.0f, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopyPad(aLogBuf, aLogG[0], cpNvF32, padF32);
                AscendC::DataCopyPad(dtBuf, dtG[0], cpNvF32, padF32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Exp(aLogBuf, aLogBuf, 64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(aLogBuf, aLogBuf, -1.0f, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float neg_exp_a[32], dt_b[32];
                for (int32_t h = 0; h < n_v; ++h) {
                    neg_exp_a[h] = aLogBuf.GetValue(h);
                    dt_b[h] = dtBuf.GetValue(h);
                }

                const int32_t v_per_k = n_v / n_k;
                const int32_t k_base_off = n_k * Q4_MIX_GDN_D;
                const int32_t v_base_off = 2 * n_k * Q4_MIX_GDN_D;
                const int32_t ba_col_off = conv_dim + n_v * Q4_MIX_GDN_D;
                const int32_t ba_elems = 2 * n_v;
                const int32_t ba_stride = (ba_elems + 15) & ~15;
                constexpr float Q_SCALE = 0.08838834764831845f;

                AscendC::BinaryRepeatParams repMatVecHalf{1, 1, 1, 8, 16, 0};
                AscendC::BrcbRepeatParams brcParams{1, 8};
                AscendC::BinaryRepeatParams repOuter{1, 1, 0, 16, 0, 1};

                float sp_raw[CHUNK_T];
                float beta_arr[CHUNK_T];
                float decay_arr[CHUNK_T];
                int32_t pos_arr[CHUNK_T];

                int32_t apc_row = -1;
                int32_t apc_dst = -1;
                if constexpr (HAS_APC_SAVE) {
                    if (apc_ssm_states_gm != nullptr && apc_save_row_gm != nullptr &&
                        apc_save_dst_gm != nullptr) {
                        AscendC::GlobalTensor<int32_t> apcRowG, apcDstG;
                        apcRowG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(apc_save_row_gm));
                        apcDstG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(apc_save_dst_gm));
                        AscendC::DataCopyPad(i32Buf, apcRowG[0], cp1i32, pad32);
                        AscendC::DataCopyPad(i32Buf[8], apcDstG[0], cp1i32, pad32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        apc_row = i32Buf.GetValue(0);
                        apc_dst = i32Buf.GetValue(8);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    }
                }

                for (int32_t task = bid; task < total; task += nblocks) {
                    int32_t head_task = task / v_splits;
                    int32_t vs = task % v_splits;
                    int32_t s = head_task / n_v;
                    int32_t vh = head_task % n_v;
                    int32_t kh = vh / v_per_k;
                    int32_t dv0 = vs * dv_sub;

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

                    int64_t ssm_off =
                        (static_cast<int64_t>(slot) * n_v + vh) * (Q4_MIX_GDN_D * Q4_MIX_GDN_D)
                        + static_cast<int64_t>(dv0) * Q4_MIX_GDN_D;
                    const bool do_delta_save = (use_delta_save && q_len > 1);
                    AscendC::DataCopy(S, ssmG[ssm_off], s_elems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    if (do_delta_save) {
                        int64_t sv_s0_off =
                            (static_cast<int64_t>(s) * n_v + vh) * (Q4_MIX_GDN_D * Q4_MIX_GDN_D)
                            + static_cast<int64_t>(dv0) * Q4_MIX_GDN_D;
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                        AscendC::DataCopy(saveSsmG[sv_s0_off], S, s_elems);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    bool s0_save_pending = do_delta_save;

                    for (int32_t rel0 = 0; rel0 < q_len; rel0 += CHUNK_T) {
                        int32_t c_len = q_len - rel0;
                        if (c_len > CHUNK_T) c_len = CHUNK_T;
                        int32_t c_al = (c_len + 7) & ~7;
                        int64_t t_base = static_cast<int64_t>(q0 + rel0);

                        // Zero padding lanes of baChunkBf16 before 2D burst load
                        AscendC::Duplicate(
                            baChunkBf16, static_cast<bfloat16_t>(0), c_len * ba_stride);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

                        // Burst-load pos, ba, Q, K, and V_sub for the entire chunk!
                        AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(c_len * 4), 0, 0, 0};
                        AscendC::DataCopyExtParams cpBaChunk{
                            static_cast<uint16_t>(c_len),
                            static_cast<uint32_t>(ba_elems * 2),
                            static_cast<uint32_t>((proj_dim - ba_elems) * 2),
                            0,
                            0};
                        AscendC::DataCopyParams cpQkv128{
                            static_cast<uint16_t>(c_len),
                            static_cast<uint16_t>(Q4_MIX_GDN_D / 16),
                            static_cast<uint16_t>((conv_dim - Q4_MIX_GDN_D) / 16),
                            0};
                        AscendC::DataCopyParams cpVSub{
                            static_cast<uint16_t>(c_len),
                            static_cast<uint16_t>(dv_sub / 16),
                            static_cast<uint16_t>((conv_dim - dv_sub) / 16),
                            0};

                        AscendC::DataCopyPad(posChunk, posG[t_base], cpPos, pad32);
                        AscendC::DataCopyPad(
                            baChunkBf16,
                            qkvzbaG[t_base * proj_dim + ba_col_off],
                            cpBaChunk,
                            padBf16);
                        AscendC::DataCopy(
                            qChunkBf16,
                            qkvG[t_base * conv_dim + kh * Q4_MIX_GDN_D],
                            cpQkv128);
                        AscendC::DataCopy(
                            kChunkBf16,
                            qkvG[t_base * conv_dim + k_base_off + kh * Q4_MIX_GDN_D],
                            cpQkv128);
                        AscendC::DataCopy(
                            vChunkBf16,
                            qkvG[t_base * conv_dim + v_base_off + vh * Q4_MIX_GDN_D + dv0],
                            cpVSub);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                        // Cast Q, K, BA to FP32 in one pass
                        AscendC::Cast(
                            qChunkFp32, qChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * Q4_MIX_GDN_D);
                        AscendC::Cast(
                            kChunkFp32, kChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * Q4_MIX_GDN_D);
                        AscendC::Cast(
                            baChunkFp32, baChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * ba_stride);
                        AscendC::PipeBarrier<PIPE_V>();

                        // Batch Q/K L2-norm reductions using prod[0..c_len*128) (disjoint from baChunkFp32!)
                        AscendC::Mul(prod[0], qChunkFp32, qChunkFp32, c_len * Q4_MIX_GDN_D);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceSum(redQ, prod[0], 64, 2 * c_len, 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(prod[0], kChunkFp32, kChunkFp32, c_len * Q4_MIX_GDN_D);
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
                                qChunkFp32[j * Q4_MIX_GDN_D],
                                qChunkFp32[j * Q4_MIX_GDN_D],
                                q_norm,
                                Q4_MIX_GDN_D);
                            AscendC::Muls(
                                kChunkFp32[j * Q4_MIX_GDN_D],
                                kChunkFp32[j * Q4_MIX_GDN_D],
                                k_norm,
                                Q4_MIX_GDN_D);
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

                        // Pure unstalled PIPE_V recurrence loop (zero MTE2 / V_S / S_V stalls!)
                        if (s0_save_pending) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                            s0_save_pending = false;
                        }
                        for (int32_t j = 0; j < c_len; ++j) {
                            int32_t rel = rel0 + j;
                            int32_t pos = pos_arr[j];
                            float beta = beta_arr[j];
                            float decay = decay_arr[j];
                            auto qRow = qChunkFp32[j * Q4_MIX_GDN_D];
                            auto kRow = kChunkFp32[j * Q4_MIX_GDN_D];

                            if (pos == 0) {
                                AscendC::Duplicate(S, 0.0f, s_elems);
                                AscendC::PipeBarrier<PIPE_V>();
                            }

                            AscendC::Cast(
                                vFp32, vChunkBf16[j * dv_sub], AscendC::RoundMode::CAST_NONE, dv_sub);
                            AscendC::Muls(S, S, decay, s_elems);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Mul(prod, S[0], kRow[0], 64, dv_sub, repMatVecHalf);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::MulAddDst(prod, S[64], kRow[64], 64, dv_sub, repMatVecHalf);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::WholeReduceSum(kvFp32, prod, 64, dv_sub, 1, 1, 8);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Sub(tmpFp32, vFp32, kvFp32, dv_sub);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Muls(tmpFp32, tmpFp32, beta, dv_sub);
                            AscendC::PipeBarrier<PIPE_V>();

                            if (do_delta_save && rel < q_len - 1 && rel < 3) {
                                int64_t d_off =
                                    ((static_cast<int64_t>(s) * n_v + vh) * 3 + rel) * DELTA_STRIDE;
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                AscendC::DataCopy(saveDeltasG[d_off + Q4_MIX_GDN_D + dv0], tmpFp32, dv_sub);
                                if (vs == 0) {
                                    decScalarUb.SetValue(0, (pos == 0) ? -1.0f : decay);
                                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                                    AscendC::DataCopy(saveDeltasG[d_off], kRow, Q4_MIX_GDN_D);
                                    AscendC::DataCopy(
                                        saveDeltasG[d_off + 2 * Q4_MIX_GDN_D], decScalarUb, 8);
                                }
                                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                            }

                            AscendC::Brcb(brcFp32, tmpFp32, dv_sub / 8, brcParams);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::MulAddDst(S[0], kRow[0], brcFp32, 64, dv_sub, repOuter);
                            AscendC::MulAddDst(S[64], kRow[64], brcFp32, 64, dv_sub, repOuter);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Mul(prod, S[0], qRow[0], 64, dv_sub, repMatVecHalf);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::MulAddDst(prod, S[64], qRow[64], 64, dv_sub, repMatVecHalf);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::WholeReduceSum(yFp32, prod, 64, dv_sub, 1, 1, 8);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(
                                yChunkBf16[j * dv_sub], yFp32, AscendC::RoundMode::CAST_RINT, dv_sub);
                            AscendC::PipeBarrier<PIPE_V>();

                            if (!do_delta_save && has_save && save_ssm_states_gm != nullptr && rel < q_len - 1 && rel < 4) {
                                int64_t sv_off =
                                    (static_cast<int64_t>(s * 4 + rel) * n_v + vh)
                                        * (Q4_MIX_GDN_D * Q4_MIX_GDN_D)
                                    + static_cast<int64_t>(dv0) * Q4_MIX_GDN_D;
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                AscendC::DataCopy(saveSsmG[sv_off], S, s_elems);
                                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                            }
                            if constexpr (HAS_APC_SAVE) {
                                if (apc_dst >= 0 && (q0 + rel) == apc_row &&
                                    apc_ssm_states_gm != nullptr) {
                                    int64_t apc_off =
                                        (static_cast<int64_t>(apc_dst) * n_v + vh)
                                            * (Q4_MIX_GDN_D * Q4_MIX_GDN_D)
                                        + static_cast<int64_t>(dv0) * Q4_MIX_GDN_D;
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                    AscendC::DataCopy(apcSsmG[apc_off], S, s_elems);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                }
                            }
                        }

                        // Burst-write all c_len output slices to yRawG in ONE 2D DataCopy!
                        AscendC::DataCopyParams cpYSub{
                            static_cast<uint16_t>(c_len),
                            static_cast<uint16_t>(dv_sub / 16),
                            0,
                            static_cast<uint16_t>((n_v * Q4_MIX_GDN_D - dv_sub) / 16)};
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::DataCopy(
                            yRawG[(t_base * n_v + vh) * Q4_MIX_GDN_D + dv0],
                            yChunkBf16,
                            cpYSub);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    }

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(ssmG[ssm_off], S, s_elems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
        }

        // Hardware FFTS AIV-only barrier across all 2*block_dim AIV cores.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Phase 2: All-core parallel Gated RMSNorm on y_raw_gm -> out_gm
        // --------------------------------------------------------------------
        {
            uint32_t off2 = 0;
            auto nwFp32 = Q4MixUbAlloc<float>(ub, Q4_MIX_GDN_D, off2);
            auto yBf16 = Q4MixUbAlloc<bfloat16_t>(ub, Q4_MIX_GDN_D, off2);
            auto zBf16 = Q4MixUbAlloc<bfloat16_t>(ub, Q4_MIX_GDN_D, off2);
            auto outBf16 = Q4MixUbAlloc<bfloat16_t>(ub, Q4_MIX_GDN_D, off2);
            auto yFp32 = Q4MixUbAlloc<float>(ub, Q4_MIX_GDN_D, off2);
            auto zFp32 = Q4MixUbAlloc<float>(ub, Q4_MIX_GDN_D, off2);
            auto tmpFp32 = Q4MixUbAlloc<float>(ub, Q4_MIX_GDN_D, off2);
            auto red2 = Q4MixUbAlloc<float>(ub, 64, off2);
            auto totBuf = Q4MixUbAlloc<int32_t>(ub, 16, off2);

            AscendC::DataCopy(nwFp32, nwG, Q4_MIX_GDN_D);
            int32_t total_tokens = num_seqs;
            if (!is_decode) {
                AscendC::DataCopyPad(totBuf, qslG[num_seqs], cp1i32, pad32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                total_tokens = totBuf.GetValue(0);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            const int32_t total_norm = total_tokens * n_v;
            for (int32_t idx = bid; idx < total_norm; idx += nblocks) {
                int32_t t = idx / n_v;
                int32_t vh = idx % n_v;
                int64_t y_off = static_cast<int64_t>(idx) * Q4_MIX_GDN_D;
                int64_t z_off = static_cast<int64_t>(t) * proj_dim + conv_dim
                    + static_cast<int64_t>(vh) * Q4_MIX_GDN_D;

                AscendC::DataCopy(yBf16, yRawG[y_off], Q4_MIX_GDN_D);
                AscendC::DataCopyPad(zBf16, qkvzbaG[z_off], cp128Bf16, padBf16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                AscendC::Cast(yFp32, yBf16, AscendC::RoundMode::CAST_NONE, Q4_MIX_GDN_D);
                AscendC::Cast(zFp32, zBf16, AscendC::RoundMode::CAST_NONE, Q4_MIX_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(tmpFp32, yFp32, yFp32, Q4_MIX_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(red2, tmpFp32, 64, 2, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float inv_rms =
                    1.0f / sqrt((red2.GetValue(0) + red2.GetValue(1)) * (1.0f / 128.0f) + eps);

                AscendC::Muls(yFp32, yFp32, inv_rms, Q4_MIX_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_MIX_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, Q4_MIX_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(yFp32, yFp32, nwFp32, Q4_MIX_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();

                if (gate_is_sigmoid) {
                    Q4MixVecSigmoid(zFp32, zFp32, tmpFp32, Q4_MIX_GDN_D);
                } else {
                    Q4MixVecSilu(zFp32, zFp32, tmpFp32, Q4_MIX_GDN_D);
                }
                AscendC::Mul(yFp32, yFp32, zFp32, Q4_MIX_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, Q4_MIX_GDN_D);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(outG[y_off], outBf16, Q4_MIX_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
        }
    }
}

extern "C" __global__ __aicore__ void qwen4_gdn_delta_recurrence_splitv_gated_norm(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR ssm_states_gm,
    GM_ADDR save_ssm_states_gm,
    GM_ADDR save_ssm_deltas_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR y_raw_gm,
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
    int32_t has_save,
    int32_t v_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    qwen4_gdn_delta_recurrence_splitv_gated_norm_impl<false>(
        qkv_conv_gm, qkvzba_gm, ssm_states_gm, save_ssm_states_gm, save_ssm_deltas_gm,
        nullptr, nullptr, nullptr,
        a_log_gm, dt_bias_gm, norm_w_gm, y_raw_gm, out_gm,
        qsl_gm, req_slots_gm, positions_gm,
        num_seqs, n_k, n_v, conv_dim, proj_dim, eps,
        gate_is_sigmoid, is_decode, has_save, v_splits);
}

extern "C" __global__ __aicore__ void qwen4_gdn_delta_recurrence_splitv_apc_gated_norm(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR ssm_states_gm,
    GM_ADDR save_ssm_states_gm,
    GM_ADDR save_ssm_deltas_gm,
    GM_ADDR apc_ssm_states_gm,
    GM_ADDR apc_save_row_gm,
    GM_ADDR apc_save_dst_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR y_raw_gm,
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
    int32_t has_save,
    int32_t v_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    qwen4_gdn_delta_recurrence_splitv_gated_norm_impl<true>(
        qkv_conv_gm, qkvzba_gm, ssm_states_gm, save_ssm_states_gm, save_ssm_deltas_gm,
        apc_ssm_states_gm, apc_save_row_gm, apc_save_dst_gm,
        a_log_gm, dt_bias_gm, norm_w_gm, y_raw_gm, out_gm,
        qsl_gm, req_slots_gm, positions_gm,
        num_seqs, n_k, n_v, conv_dim, proj_dim, eps,
        gate_is_sigmoid, is_decode, has_save, v_splits);
}
