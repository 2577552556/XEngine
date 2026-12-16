// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Hygon DCU BW1000_H (gfx936, Wave64, 8-card full-mesh HSW) P2P collectives.
// Hardware invariants verified on 8x BW1000_H (DTK 26.10, rock-6.4.x):
// - Peer staging and barrier flags live in `hipDeviceMallocFinegrained` memory
//   so cross-HCU atomic acquire/release visibility holds across HSW without
//   host synchronization (hipGraph-capturable).
// - 1-shot vectorized bf16x8 wins for bytes <= 64 KiB (22.8 us at M=1, H=5120
//   vs 86.7 us RCCL).
// - 2-shot ReduceScatter+AllGather wins for 64 KiB < bytes <= 8 MiB
//   (35.3-172.5 us vs 69.1-208.1 us RCCL).

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace xengine_dcu {

constexpr int kMaxHswRanks = 8;
constexpr int kMaxBarrierBlocks = 1024;
constexpr int kSeqOffset = kMaxBarrierBlocks * kMaxHswRanks;

// Disjoint arena partitions inside the 16 MiB finegrained IPC buffer so
// double-buffered (trailing-barrier-free) 2-shot collectives NEVER alias legacy
// single-buffered collectives across arbitrary M transitions:
//   [ 0.0 MiB, 14.0 MiB): legacy 1-shot (<=64 KiB), legacy 3-barrier 2-shot (<=7 MiB), top2 merge
//   [14.0 MiB, 15.5 MiB): 2-barrier double-buffered 2-shot (2 slots x 768 KiB, <=384 KiB/call)
constexpr size_t kTwoShotDbBaseBf16 = (14u * 1024u * 1024u) / sizeof(hip_bfloat16);
constexpr size_t kTwoShotDbSlotStrideBf16 = (768u * 1024u) / sizeof(hip_bfloat16);
constexpr int kTwoShotDbMaxBytes = 384 * 1024;
constexpr int kTwoShotDbFixedBlocks = 32;
constexpr int kTwoShotDbBlkBase = 256;

struct HswPeerArena {
  hip_bfloat16* data[kMaxHswRanks];
  uint32_t* flags[kMaxHswRanks];
};

// Wraparound-safe serial-number comparison (RFC 1982): returns true once `cur` has reached
// or passed `seq` modulo 2^32, preventing premature pass or deadlock across UINT32_MAX -> 0.
__device__ __forceinline__ bool hsw_seq_reached(uint32_t cur, uint32_t seq) {
  return static_cast<int32_t>(cur - seq) >= 0;
}

// HIP-Graph-safe per-channel barrier: increments a finegrained device counter per
// channel `chan` so captured HIP Graphs replay cleanly without host seq updates.
__device__ __forceinline__ void hsw_block_barrier_chan(
    HswPeerArena peers, int rank, int world_size, int chan) {
  __syncthreads();
  __shared__ uint32_t s_seq;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    const uint32_t next_seq = peers.flags[rank][kSeqOffset + chan] + 1u;
    peers.flags[rank][kSeqOffset + chan] = next_seq;
    s_seq = next_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int base = chan * kMaxHswRanks;
  if (tid < world_size) {
    __atomic_store_n(&peers.flags[tid][base + rank], seq, __ATOMIC_RELEASE);
  }
  if (tid < world_size) {
    volatile uint32_t* my_flag = &peers.flags[rank][base + tid];
    while (!hsw_seq_reached(__atomic_load_n(my_flag, __ATOMIC_ACQUIRE), seq)) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
}

__global__ void hsw_seed_barrier_seq_kernel(uint32_t* flags, int n_words, uint32_t seed_seq) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = tid; i < n_words; i += stride) {
    flags[i] = seed_seq;
  }
}

__device__ __forceinline__ void hsw_block_barrier(
    HswPeerArena peers, int rank, int world_size) {
  hsw_block_barrier_chan(peers, rank, world_size, static_cast<int>(blockIdx.x));
}

__global__ void hsw_allreduce_1shot_vec8_bf16_kernel(
    const hip_bfloat16* __restrict__ src,
    hip_bfloat16* __restrict__ dst,
    HswPeerArena peers,
    int rank,
    int world_size,
    int n_vec8,
    uint32_t seq) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  uint4* my_stage = reinterpret_cast<uint4*>(peers.data[rank]);

  for (int i = tid; i < n_vec8; i += stride) {
    my_stage[i] = src4[i];
  }
  __threadfence_system();
  hsw_block_barrier(peers, rank, world_size);

  uint4* dst4 = reinterpret_cast<uint4*>(dst);
  for (int i = tid; i < n_vec8; i += stride) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int p = 0; p < world_size; ++p) {
      const uint4 v = reinterpret_cast<const uint4*>(peers.data[p])[i];
      const hip_bfloat16* b = reinterpret_cast<const hip_bfloat16*>(&v);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] += static_cast<float>(b[j]);
      }
    }
    uint4 out_v;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      ob[j] = hip_bfloat16(acc[j]);
    }
    dst4[i] = out_v;
  }
  hsw_block_barrier(peers, rank, world_size);
}

__global__ void hsw_allreduce_2shot_vec8_bf16_kernel(
    const hip_bfloat16* __restrict__ src,
    hip_bfloat16* __restrict__ dst,
    HswPeerArena peers,
    int rank,
    int world_size,
    int n_vec8,
    uint32_t seq) {
  // Partition [0, n_vec8) into disjoint per-block slices FIRST so that
  // hsw_block_barrier (which synchronizes matching blockIdx.x across peers)
  // guarantees zero cross-block data races across all 3 phases.
  const int blk = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);
  const int ltid = static_cast<int>(threadIdx.x);
  const int lstride = static_cast<int>(blockDim.x);
  const int blk_start = static_cast<int>(
      (static_cast<int64_t>(n_vec8) * static_cast<int64_t>(blk)) / static_cast<int64_t>(n_blks));
  const int blk_end = static_cast<int>(
      (static_cast<int64_t>(n_vec8) * static_cast<int64_t>(blk + 1)) /
      static_cast<int64_t>(n_blks));
  const int blk_len = blk_end - blk_start;

  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  uint4* my_in = reinterpret_cast<uint4*>(peers.data[rank]);
  uint4* my_red = my_in + n_vec8;

  for (int j = ltid; j < blk_len; j += lstride) {
    const int i = blk_start + j;
    my_in[i] = src4[i];
  }
  __threadfence_system();
  hsw_block_barrier(peers, rank, world_size);

  if (blk_len > 0) {
    const int r_chunk = (blk_len + world_size - 1) / world_size;
    const int r_start = blk_start + rank * r_chunk;
    const int r_end = (r_start + r_chunk < blk_end) ? (r_start + r_chunk) : blk_end;
    for (int i = r_start + ltid; i < r_end; i += lstride) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int p = 0; p < world_size; ++p) {
        const uint4 v = reinterpret_cast<const uint4*>(peers.data[p])[i];
        const hip_bfloat16* b = reinterpret_cast<const hip_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc[k] += static_cast<float>(b[k]);
        }
      }
      uint4 out_v;
      hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_v);
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        ob[k] = hip_bfloat16(acc[k]);
      }
      my_red[i] = out_v;
    }
  }
  __threadfence_system();
  hsw_block_barrier(peers, rank, world_size);

  if (blk_len > 0) {
    const int r_chunk = (blk_len + world_size - 1) / world_size;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int j = ltid; j < blk_len; j += lstride) {
      const int i = blk_start + j;
      const int owner = j / r_chunk;
      const uint4* owner_red =
          reinterpret_cast<const uint4*>(peers.data[owner]) + n_vec8;
      dst4[i] = owner_red[i];
    }
  }
  hsw_block_barrier(peers, rank, world_size);
}

// 2-barrier double-buffered 2-shot ReduceScatter + AllGather for <= 384 KiB payloads.
// Fixed 32-block grid on dedicated barrier channels [256..287] and alternating 768 KiB
// slots in [14.0 MiB, 15.5 MiB) eliminates the trailing barrier with zero cross-call races.
__global__ void hsw_allreduce_2shot_db_vec8_bf16_kernel(
    const hip_bfloat16* __restrict__ src,
    hip_bfloat16* __restrict__ dst,
    HswPeerArena peers,
    int rank,
    int world_size,
    int n_vec8) {
  const int blk = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);
  const int ltid = static_cast<int>(threadIdx.x);
  const int lstride = static_cast<int>(blockDim.x);
  const int chan = kTwoShotDbBlkBase + blk;

  __shared__ uint32_t s_slot;
  if (ltid == 0) {
    // Each call increments this channel's seq twice (b1, b2), so (cur_seq >> 1) & 1 alternates 0/1.
    s_slot = (peers.flags[rank][kSeqOffset + chan] >> 1) & 1u;
  }
  __syncthreads();
  const size_t slot_bf16_off =
      kTwoShotDbBaseBf16 + static_cast<size_t>(s_slot) * kTwoShotDbSlotStrideBf16;

  const int blk_start = static_cast<int>(
      (static_cast<int64_t>(n_vec8) * static_cast<int64_t>(blk)) / static_cast<int64_t>(n_blks));
  const int blk_end = static_cast<int>(
      (static_cast<int64_t>(n_vec8) * static_cast<int64_t>(blk + 1)) /
      static_cast<int64_t>(n_blks));
  const int blk_len = blk_end - blk_start;

  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  uint4* my_in = reinterpret_cast<uint4*>(peers.data[rank] + slot_bf16_off);
  uint4* my_red = my_in + n_vec8;

  for (int j = ltid; j < blk_len; j += lstride) {
    const int i = blk_start + j;
    my_in[i] = src4[i];
  }
  __threadfence_system();
  hsw_block_barrier_chan(peers, rank, world_size, chan);

  if (blk_len > 0) {
    const int r_chunk = (blk_len + world_size - 1) / world_size;
    const int r_start = blk_start + rank * r_chunk;
    const int r_end = (r_start + r_chunk < blk_end) ? (r_start + r_chunk) : blk_end;
    for (int i = r_start + ltid; i < r_end; i += lstride) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int p = 0; p < world_size; ++p) {
        const uint4 v =
            reinterpret_cast<const uint4*>(peers.data[p] + slot_bf16_off)[i];
        const hip_bfloat16* b = reinterpret_cast<const hip_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc[k] += static_cast<float>(b[k]);
        }
      }
      uint4 out_v;
      hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_v);
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        ob[k] = hip_bfloat16(acc[k]);
      }
      my_red[i] = out_v;
    }
  }
  __threadfence_system();
  hsw_block_barrier_chan(peers, rank, world_size, chan);

  if (blk_len > 0) {
    const int r_chunk = (blk_len + world_size - 1) / world_size;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int j = ltid; j < blk_len; j += lstride) {
      const int i = blk_start + j;
      const int owner = j / r_chunk;
      const uint4* owner_red =
          reinterpret_cast<const uint4*>(peers.data[owner] + slot_bf16_off) + n_vec8;
      dst4[i] = owner_red[i];
    }
  }
}

__global__ void hsw_allreduce_residual_rmsnorm_bf16_kernel(
    const hip_bfloat16* __restrict__ partial_in,
    hip_bfloat16* __restrict__ residual_inout,
    const hip_bfloat16* __restrict__ norm_w,
    hip_bfloat16* __restrict__ norm_out,
    HswPeerArena peers,
    int rank,
    int world_size,
    int hidden_size,
    float eps,
    int zero_centered,
    uint32_t seq) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int h8 = hidden_size >> 3;
  const size_t row_off8 = static_cast<size_t>(row) * static_cast<size_t>(h8);

  const uint4* src4 = reinterpret_cast<const uint4*>(partial_in) + row_off8;
  uint4* my_stage = reinterpret_cast<uint4*>(peers.data[rank]) + row_off8;
  for (int i = tid; i < h8; i += static_cast<int>(blockDim.x)) {
    my_stage[i] = src4[i];
  }
  __threadfence_system();
  hsw_block_barrier(peers, rank, world_size);

  uint4* res4 = reinterpret_cast<uint4*>(residual_inout) + row_off8;
  float sum_sq = 0.f;
  for (int i = tid; i < h8; i += static_cast<int>(blockDim.x)) {
    const uint4 r_raw = res4[i];
    const hip_bfloat16* rb = reinterpret_cast<const hip_bfloat16*>(&r_raw);
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = static_cast<float>(rb[j]);
    }
    for (int p = 0; p < world_size; ++p) {
      const uint4 v =
          (reinterpret_cast<const uint4*>(peers.data[p]) + row_off8)[i];
      const hip_bfloat16* b = reinterpret_cast<const hip_bfloat16*>(&v);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] += static_cast<float>(b[j]);
      }
    }
    uint4 out_r;
    hip_bfloat16* orb = reinterpret_cast<hip_bfloat16*>(&out_r);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const hip_bfloat16 r_bf = hip_bfloat16(acc[j]);
      orb[j] = r_bf;
      const float rf = static_cast<float>(r_bf);
      sum_sq = fmaf(rf, rf, sum_sq);
    }
    res4[i] = out_r;
  }

  // Wave64 butterfly reduction across 4 waves (256 threads).
  sum_sq += __shfl_xor(sum_sq, 32, 64);
  sum_sq += __shfl_xor(sum_sq, 16, 64);
  sum_sq += __shfl_xor(sum_sq, 8, 64);
  sum_sq += __shfl_xor(sum_sq, 4, 64);
  sum_sq += __shfl_xor(sum_sq, 2, 64);
  sum_sq += __shfl_xor(sum_sq, 1, 64);

  __shared__ float s_wave[16];
  const int num_waves = static_cast<int>(blockDim.x) >> 6;
  if ((tid & 63) == 0) {
    s_wave[tid >> 6] = sum_sq;
  }
  __syncthreads();
  float total_sq = 0.f;
  for (int w = 0; w < num_waves; ++w) {
    total_sq += s_wave[w];
  }
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

  const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
  uint4* out4 = reinterpret_cast<uint4*>(norm_out) + row_off8;
  for (int i = tid; i < h8; i += static_cast<int>(blockDim.x)) {
    const uint4 r_raw = res4[i];
    const uint4 w_raw = w4[i];
    const hip_bfloat16* rb = reinterpret_cast<const hip_bfloat16*>(&r_raw);
    const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&w_raw);
    uint4 o_raw;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&o_raw);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wf = zero_centered ? (1.f + static_cast<float>(wb[j]))
                                     : static_cast<float>(wb[j]);
      ob[j] = hip_bfloat16(static_cast<float>(rb[j]) * inv_rms * wf);
    }
    out4[i] = o_raw;
  }
  hsw_block_barrier(peers, rank, world_size);
}

__global__ void hsw_top2_argmax_merge_kernel(
    const uint32_t* __restrict__ local_stats,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_logprob_bits,
    HswPeerArena peers,
    int rank,
    int world_size,
    int num_rows) {
  const int tid = static_cast<int>(threadIdx.x);
  const int n_words = num_rows * 6;
  uint32_t* my_stage = reinterpret_cast<uint32_t*>(peers.data[rank]);
  for (int i = tid; i < n_words; i += static_cast<int>(blockDim.x)) {
    my_stage[i] = local_stats[i];
  }
  __threadfence_system();
  hsw_block_barrier(peers, rank, world_size);

  for (int row = tid; row < num_rows; row += static_cast<int>(blockDim.x)) {
    float v1 = -1.0e30f;
    int i1 = 0x7fffffff;
    float v2 = -1.0e30f;
    int i2 = 0x7fffffff;
    float m = -1.0e30f;
    float l = 0.0f;
    const size_t off = static_cast<size_t>(row) * 6u;
    for (int p = 0; p < world_size; ++p) {
      const uint32_t* ps = reinterpret_cast<const uint32_t*>(peers.data[p]) + off;
      const float pv1 = __uint_as_float(ps[0]);
      const int pi1 = static_cast<int>(ps[1]);
      const float pv2 = __uint_as_float(ps[2]);
      const int pi2 = static_cast<int>(ps[3]);
      const float pm = __uint_as_float(ps[4]);
      const float pl = __uint_as_float(ps[5]);
      if (pv1 > v1 || (pv1 == v1 && pi1 < i1)) {
        v2 = v1;
        i2 = i1;
        v1 = pv1;
        i1 = pi1;
      } else if (pv1 > v2 || (pv1 == v2 && pi1 < i2)) {
        v2 = pv1;
        i2 = pi1;
      }
      if (pv2 > v2 || (pv2 == v2 && pi2 < i2)) {
        v2 = pv2;
        i2 = pi2;
      }
      if (pl > 0.0f) {
        if (l <= 0.0f) {
          m = pm;
          l = pl;
        } else {
          const float m_new = fmaxf(m, pm);
          l = l * expf(m - m_new) + pl * expf(pm - m_new);
          m = m_new;
        }
      }
    }
    const float lse = m + logf(l);
    out_tokens[row * 2 + 0] = i1;
    out_tokens[row * 2 + 1] = i2;
    out_logprob_bits[row * 2 + 0] = __float_as_int(v1 - lse);
    out_logprob_bits[row * 2 + 1] = __float_as_int(v2 - lse);
  }
  hsw_block_barrier(peers, rank, world_size);
}

}  // namespace xengine_dcu

extern "C" {

hipError_t xengine_dcu_hsw_alloc_ipc_arena(
    size_t data_bytes,
    size_t flag_bytes,
    void** data_ptr_out,
    void** flag_ptr_out,
    void* data_handle_out,
    void* flag_handle_out) {
  if (data_bytes == 0 || flag_bytes == 0 || data_ptr_out == nullptr || flag_ptr_out == nullptr ||
      data_handle_out == nullptr || flag_handle_out == nullptr) {
    return hipErrorInvalidValue;
  }
  void* d_ptr = nullptr;
  void* f_ptr = nullptr;
  hipError_t err = hipExtMallocWithFlags(&d_ptr, data_bytes, hipDeviceMallocFinegrained);
  if (err != hipSuccess) return err;
  err = hipExtMallocWithFlags(&f_ptr, flag_bytes, hipDeviceMallocFinegrained);
  if (err != hipSuccess) {
    (void)hipFree(d_ptr);
    return err;
  }
  err = hipMemset(f_ptr, 0, flag_bytes);
  if (err != hipSuccess) {
    (void)hipFree(d_ptr);
    (void)hipFree(f_ptr);
    return err;
  }
  hipIpcMemHandle_t d_hdl{};
  hipIpcMemHandle_t f_hdl{};
  err = hipIpcGetMemHandle(&d_hdl, d_ptr);
  if (err != hipSuccess) {
    (void)hipFree(d_ptr);
    (void)hipFree(f_ptr);
    return err;
  }
  err = hipIpcGetMemHandle(&f_hdl, f_ptr);
  if (err != hipSuccess) {
    (void)hipFree(d_ptr);
    (void)hipFree(f_ptr);
    return err;
  }
  std::memcpy(data_handle_out, &d_hdl, sizeof(hipIpcMemHandle_t));
  std::memcpy(flag_handle_out, &f_hdl, sizeof(hipIpcMemHandle_t));
  *data_ptr_out = d_ptr;
  *flag_ptr_out = f_ptr;
  return hipSuccess;
}

hipError_t xengine_dcu_hsw_open_ipc_handle(const void* handle_bytes, void** ptr_out) {
  if (handle_bytes == nullptr || ptr_out == nullptr) return hipErrorInvalidValue;
  hipIpcMemHandle_t hdl{};
  std::memcpy(&hdl, handle_bytes, sizeof(hipIpcMemHandle_t));
  return hipIpcOpenMemHandle(ptr_out, hdl, hipIpcMemLazyEnablePeerAccess);
}

hipError_t xengine_dcu_hsw_close_ipc_handle(void* ptr) {
  if (ptr == nullptr) return hipSuccess;
  return hipIpcCloseMemHandle(ptr);
}

hipError_t xengine_dcu_hsw_free_arena(void* ptr) {
  if (ptr == nullptr) return hipSuccess;
  return hipFree(ptr);
}

hipError_t xengine_dcu_hsw_seed_barrier_seq(
    uint32_t* local_flags, uint32_t seed_seq, hipStream_t stream) {
  if (local_flags == nullptr) return hipErrorInvalidValue;
  constexpr int kTotalWords =
      xengine_dcu::kMaxBarrierBlocks * (xengine_dcu::kMaxHswRanks + 1);
  hipLaunchKernelGGL(
      xengine_dcu::hsw_seed_barrier_seq_kernel,
      dim3(32u),
      dim3(256u),
      0,
      stream,
      local_flags,
      kTotalWords,
      seed_seq);
  return hipGetLastError();
}

hipError_t xengine_dcu_hsw_allreduce_1shot_bf16(
    const void* src,
    void* dst,
    void* const* peer_data,
    uint32_t* const* peer_flags,
    int rank,
    int world_size,
    int numel,
    int blocks,
    int threads,
    uint32_t seq,
    hipStream_t stream) {
  if (world_size <= 0 || world_size > xengine_dcu::kMaxHswRanks || (numel & 7) != 0) {
    return hipErrorInvalidValue;
  }
  xengine_dcu::HswPeerArena peers{};
  for (int i = 0; i < world_size; ++i) {
    peers.data[i] = static_cast<hip_bfloat16*>(peer_data[i]);
    peers.flags[i] = peer_flags[i];
  }
  const int n_vec8 = numel >> 3;
  const int needed_blocks = (n_vec8 + threads - 1) / threads;
  const int eff_blocks =
      (needed_blocks < 1) ? 1 : ((needed_blocks < blocks) ? needed_blocks : blocks);
  hipLaunchKernelGGL(
      xengine_dcu::hsw_allreduce_1shot_vec8_bf16_kernel,
      dim3(static_cast<unsigned int>(eff_blocks)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      static_cast<const hip_bfloat16*>(src),
      static_cast<hip_bfloat16*>(dst),
      peers,
      rank,
      world_size,
      n_vec8,
      seq);
  return hipGetLastError();
}

hipError_t xengine_dcu_hsw_allreduce_2shot_bf16(
    const void* src,
    void* dst,
    void* const* peer_data,
    uint32_t* const* peer_flags,
    int rank,
    int world_size,
    int numel,
    int blocks,
    int threads,
    uint32_t seq,
    hipStream_t stream) {
  if (world_size <= 0 || world_size > xengine_dcu::kMaxHswRanks || (numel & 7) != 0) {
    return hipErrorInvalidValue;
  }
  xengine_dcu::HswPeerArena peers{};
  for (int i = 0; i < world_size; ++i) {
    peers.data[i] = static_cast<hip_bfloat16*>(peer_data[i]);
    peers.flags[i] = peer_flags[i];
  }
  hipLaunchKernelGGL(
      xengine_dcu::hsw_allreduce_2shot_vec8_bf16_kernel,
      dim3(static_cast<unsigned int>(blocks)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      static_cast<const hip_bfloat16*>(src),
      static_cast<hip_bfloat16*>(dst),
      peers,
      rank,
      world_size,
      numel >> 3,
      seq);
  return hipGetLastError();
}

hipError_t xengine_dcu_hsw_allreduce_2shot_db_bf16(
    const void* src,
    void* dst,
    void* const* peer_data,
    uint32_t* const* peer_flags,
    int rank,
    int world_size,
    int numel,
    int threads,
    hipStream_t stream) {
  const int num_bytes = numel * static_cast<int>(sizeof(hip_bfloat16));
  if (world_size <= 0 || world_size > xengine_dcu::kMaxHswRanks || numel <= 0 || (numel & 7) != 0 ||
      num_bytes > xengine_dcu::kTwoShotDbMaxBytes || (threads & 63) != 0 || threads > 1024) {
    return hipErrorInvalidValue;
  }
  xengine_dcu::HswPeerArena peers{};
  for (int i = 0; i < world_size; ++i) {
    peers.data[i] = static_cast<hip_bfloat16*>(peer_data[i]);
    peers.flags[i] = peer_flags[i];
  }
  hipLaunchKernelGGL(
      xengine_dcu::hsw_allreduce_2shot_db_vec8_bf16_kernel,
      dim3(static_cast<unsigned int>(xengine_dcu::kTwoShotDbFixedBlocks)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      static_cast<const hip_bfloat16*>(src),
      static_cast<hip_bfloat16*>(dst),
      peers,
      rank,
      world_size,
      numel >> 3);
  return hipGetLastError();
}

hipError_t xengine_dcu_hsw_allreduce_rmsnorm_bf16(
    const void* partial_in,
    void* residual_inout,
    const void* norm_w,
    void* norm_out,
    void* const* peer_data,
    uint32_t* const* peer_flags,
    int rank,
    int world_size,
    int rows,
    int hidden_size,
    float eps,
    int zero_centered,
    int threads,
    uint32_t seq,
    hipStream_t stream) {
  if (world_size <= 0 || world_size > xengine_dcu::kMaxHswRanks || rows <= 0 ||
      (hidden_size & 7) != 0 || (threads & 63) != 0 || threads > 1024) {
    return hipErrorInvalidValue;
  }
  xengine_dcu::HswPeerArena peers{};
  for (int i = 0; i < world_size; ++i) {
    peers.data[i] = static_cast<hip_bfloat16*>(peer_data[i]);
    peers.flags[i] = peer_flags[i];
  }
  hipLaunchKernelGGL(
      xengine_dcu::hsw_allreduce_residual_rmsnorm_bf16_kernel,
      dim3(static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      static_cast<const hip_bfloat16*>(partial_in),
      static_cast<hip_bfloat16*>(residual_inout),
      static_cast<const hip_bfloat16*>(norm_w),
      static_cast<hip_bfloat16*>(norm_out),
      peers,
      rank,
      world_size,
      hidden_size,
      eps,
      zero_centered,
      seq);
  return hipGetLastError();
}

hipError_t xengine_dcu_hsw_top2_argmax_merge(
    const uint32_t* local_stats,
    int32_t* out_tokens,
    int32_t* out_logprob_bits,
    void* const* peer_data,
    uint32_t* const* peer_flags,
    int rank,
    int world_size,
    int num_rows,
    hipStream_t stream) {
  if (world_size <= 0 || world_size > xengine_dcu::kMaxHswRanks || num_rows <= 0) {
    return hipErrorInvalidValue;
  }
  xengine_dcu::HswPeerArena peers{};
  for (int i = 0; i < world_size; ++i) {
    peers.data[i] = static_cast<hip_bfloat16*>(peer_data[i]);
    peers.flags[i] = peer_flags[i];
  }
  hipLaunchKernelGGL(
      xengine_dcu::hsw_top2_argmax_merge_kernel,
      dim3(1u),
      dim3(64u),
      0,
      stream,
      local_stats,
      out_tokens,
      out_logprob_bits,
      peers,
      rank,
      world_size,
      num_rows);
  return hipGetLastError();
}

}  // extern "C"
