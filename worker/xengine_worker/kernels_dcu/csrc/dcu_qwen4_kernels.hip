// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Hygon DCU BW1000_H (gfx936, Wave64, 64 KiB LDS) native HIP C++ kernels for
// Qwen4-35B-A3B (`qwen4_moe`):
// 1. 4-stream Hyper-Connections (`mHC`): widen_streams_4x, grouped GemmaRMSNorm,
//    hc_down_silu_split, hc_up_gate_mean, hc_combine, and fused
//    hc_combine_and_grouped_rmsnorm (preserving exact post-combine BF16 rounding).
// 2. Layer-1 Per-Layer Embedding (`PLE`): 16-head SplitMix64 n-gram hashing with
//    exact floor-modulo & `prev1 == eos_id` clamping, sharded HBM lookup,
//    signed-sqrt sigmoid gate, and 9-frame dilated (`k=4, d=3`) causal conv1d.
// 3. Qwen Sparse Attention (`QSA`): fused Q/Gate/K/V + 4-head indexer prologue,
//    Block-4 compressed-K cache, Top-512 block scorer/selector, and constant-time
//    O(512) Wave64 Split-K sparse paged GQA decode for `seq_len > 2051`.
// 4. Sparse MoE (256 experts, Top-8 softmax + sigmoid shared expert):
//    - Router + deterministic smallest-index Top-8 + shared expert SwiGLU
//    - Wave64 vectorized `uint4` decode GEMV (`M <= 32`) with fused Top-8 + shared combine
//    - GPU-only counting-sort tile alignment + Wave64 tiled GEMM (`M > 32`), 100% HIP-Graph-safe.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace xengine_dcu {

__device__ __forceinline__ float q4_wave64_sum(float v) {
  v += __shfl_xor(v, 32, 64);
  v += __shfl_xor(v, 16, 64);
  v += __shfl_xor(v, 8, 64);
  v += __shfl_xor(v, 4, 64);
  v += __shfl_xor(v, 2, 64);
  v += __shfl_xor(v, 1, 64);
  return v;
}

__device__ __forceinline__ float q4_halfwave32_sum(float v) {
  v += __shfl_xor(v, 16, 32);
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 1, 32);
  return v;
}

__device__ __forceinline__ float q4_silu(float x) {
  return x / (1.0f + exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ float q4_sigmoid(float x) {
  return 1.0f / (1.0f + exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ float q4_round_bf16(float x) {
  return static_cast<float>(hip_bfloat16(x));
}

__device__ __forceinline__ int64_t q4_floor_mod_i64(int64_t a, int64_t b) {
  int64_t r = a % b;
  if (r < 0) r += b;
  return r;
}

// ============================================================================
// 1. 4-Stream Hyper-Connections (`mHC`, hidden=2048, hc_count=4 -> 8192)
// ============================================================================

__global__ void dcu_qwen4_widen_streams_4x_kernel(
    const hip_bfloat16* __restrict__ embed,
    hip_bfloat16* __restrict__ out,
    int num_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || tid >= 256) return;
  // 2048 BF16 = 256 uint4 (8 BF16 per thread).
  const uint4* src4 = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(row) * 2048u);
  const uint4 v = src4[tid];
  uint4* dst4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * 8192u);
  dst4[0 * 256 + tid] = v;
  dst4[1 * 256 + tid] = v;
  dst4[2 * 256 + tid] = v;
  dst4[3 * 256 + tid] = v;
}

__global__ void dcu_qwen4_grouped_gemma_rmsnorm_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int num_rows,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int branch = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || branch >= 4 || tid >= 256) return;

  const size_t b_off = static_cast<size_t>(branch) * 2048u;
  const size_t row_off = static_cast<size_t>(row) * 8192u + b_off;
  const uint4 xv = reinterpret_cast<const uint4*>(x + row_off)[tid];
  const uint4 wv = reinterpret_cast<const uint4*>(weight + b_off)[tid];
  const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
  const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);

  float xf[8];
  float ssq = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    xf[j] = static_cast<float>(xb[j]);
    ssq = fmaf(xf[j], xf[j], ssq);
  }
  ssq = q4_wave64_sum(ssq);

  __shared__ float s_wave[4];
  if ((tid & 63) == 0) {
    s_wave[tid >> 6] = ssq;
  }
  __syncthreads();
  const float total_sq = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
  const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float w = 1.0f + static_cast<float>(wb[j]);
    ob[j] = hip_bfloat16((xf[j] * inv_rms) * w);
  }
  reinterpret_cast<uint4*>(out + row_off)[tid] = ov;
}

__global__ void dcu_qwen4_hc_down_silu_split_kernel(
    const hip_bfloat16* __restrict__ down_inj,
    hip_bfloat16* __restrict__ low_out,
    hip_bfloat16* __restrict__ inj_out,
    int stride_in_row,
    int num_rows,
    int has_inject) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows) return;
  const hip_bfloat16* in_row =
      down_inj + static_cast<size_t>(row) * static_cast<size_t>(stride_in_row);
  if (tid < 256) {
    const float d = static_cast<float>(in_row[tid]);
    const float scaled = q4_round_bf16(d * 0.25f);
    low_out[static_cast<size_t>(row) * 256u + static_cast<size_t>(tid)] =
        hip_bfloat16(q4_silu(scaled));
  }
  if (has_inject && tid < 4) {
    inj_out[static_cast<size_t>(row) * 4u + static_cast<size_t>(tid)] = in_row[256 + tid];
  }
}

__global__ void dcu_qwen4_hc_up_gate_mean_u2_kernel(
    const hip_bfloat16* __restrict__ up,
    const hip_bfloat16* __restrict__ h_norm,
    hip_bfloat16* __restrict__ mixed_out,
    int num_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int c2 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  if (row >= num_rows || c2 >= 1024) return;
  const uint32_t* up2 = reinterpret_cast<const uint32_t*>(up + static_cast<size_t>(row) * 8192u);
  const uint32_t* hn2 =
      reinterpret_cast<const uint32_t*>(h_norm + static_cast<size_t>(row) * 8192u);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint32_t uv = up2[b * 1024 + c2];
    const uint32_t hv = hn2[b * 1024 + c2];
    const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&uv);
    const hip_bfloat16* hb = reinterpret_cast<const hip_bfloat16*>(&hv);
    const float g0 = q4_round_bf16(q4_sigmoid(static_cast<float>(ub[0])));
    const float g1 = q4_round_bf16(q4_sigmoid(static_cast<float>(ub[1])));
    acc0 += q4_round_bf16(g0 * static_cast<float>(hb[0]));
    acc1 += q4_round_bf16(g1 * static_cast<float>(hb[1]));
  }
  uint32_t ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  ob[0] = hip_bfloat16(acc0 * 0.25f);
  ob[1] = hip_bfloat16(acc1 * 0.25f);
  reinterpret_cast<uint32_t*>(mixed_out + static_cast<size_t>(row) * 2048u)[c2] = ov;
}

__global__ void dcu_qwen4_hc_up_gate_mean_kernel(
    const hip_bfloat16* __restrict__ up,
    const hip_bfloat16* __restrict__ h_norm,
    hip_bfloat16* __restrict__ mixed_out,
    int num_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int col_blk = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= num_rows || col_blk >= 4 || lane >= 64) return;
  // 512 cols per block = 64 lanes * 8 BF16 (`uint4`).
  const int vec_idx = col_blk * 64 + lane;
  const uint4* up4 = reinterpret_cast<const uint4*>(up + static_cast<size_t>(row) * 8192u);
  const uint4* hn4 = reinterpret_cast<const uint4*>(h_norm + static_cast<size_t>(row) * 8192u);

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint4 uv = up4[b * 256 + vec_idx];
    const uint4 hv = hn4[b * 256 + vec_idx];
    const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&uv);
    const hip_bfloat16* hb = reinterpret_cast<const hip_bfloat16*>(&hv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gate = q4_round_bf16(q4_sigmoid(static_cast<float>(ub[j])));
      const float prod = q4_round_bf16(gate * static_cast<float>(hb[j]));
      acc[j] += prod;
    }
  }
  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(acc[j] * 0.25f);
  }
  reinterpret_cast<uint4*>(mixed_out + static_cast<size_t>(row) * 2048u)[vec_idx] = ov;
}

__global__ void dcu_qwen4_hc_combine_kernel(
    const hip_bfloat16* __restrict__ sub_out,
    hip_bfloat16* __restrict__ hyper,
    const hip_bfloat16* __restrict__ inj_logits,
    int num_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int branch = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || branch >= 4 || tid >= 256) return;

  const float inj = static_cast<float>(inj_logits[static_cast<size_t>(row) * 4u + branch]);
  const float scale = q4_round_bf16(2.0f * q4_sigmoid(inj * 0.25f));

  const size_t h_off = static_cast<size_t>(row) * 8192u + static_cast<size_t>(branch) * 2048u;
  const uint4 sv = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(row) * 2048u)[tid];
  const uint4 hv = reinterpret_cast<const uint4*>(hyper + h_off)[tid];
  const hip_bfloat16* sb = reinterpret_cast<const hip_bfloat16*>(&sv);
  const hip_bfloat16* hb = reinterpret_cast<const hip_bfloat16*>(&hv);

  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(static_cast<float>(hb[j]) + static_cast<float>(sb[j]) * scale);
  }
  reinterpret_cast<uint4*>(hyper + h_off)[tid] = ov;
}

__global__ void dcu_qwen4_hc_combine_and_grouped_rmsnorm_kernel(
    const hip_bfloat16* __restrict__ sub_out,
    hip_bfloat16* __restrict__ hyper,
    const hip_bfloat16* __restrict__ inj_logits,
    const hip_bfloat16* __restrict__ next_w,
    hip_bfloat16* __restrict__ next_norm_out,
    int num_rows,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int branch = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || branch >= 4 || tid >= 256) return;

  const float inj = static_cast<float>(inj_logits[static_cast<size_t>(row) * 4u + branch]);
  const float scale = q4_round_bf16(2.0f * q4_sigmoid(inj * 0.25f));

  const size_t b_off = static_cast<size_t>(branch) * 2048u;
  const size_t h_off = static_cast<size_t>(row) * 8192u + b_off;
  const uint4 sv = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(row) * 2048u)[tid];
  const uint4 hv = reinterpret_cast<const uint4*>(hyper + h_off)[tid];
  const uint4 wv = reinterpret_cast<const uint4*>(next_w + b_off)[tid];
  const hip_bfloat16* sb = reinterpret_cast<const hip_bfloat16*>(&sv);
  const hip_bfloat16* hb = reinterpret_cast<const hip_bfloat16*>(&hv);
  const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);

  uint4 comb_v;
  hip_bfloat16* cb = reinterpret_cast<hip_bfloat16*>(&comb_v);
  float cf[8];
  float ssq = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    // Mandatory Qwen4 rounding invariant: round hyper' to BF16 BEFORE GroupedGemmaRMSNorm.
    const hip_bfloat16 c_bf =
        hip_bfloat16(static_cast<float>(hb[j]) + static_cast<float>(sb[j]) * scale);
    cb[j] = c_bf;
    cf[j] = static_cast<float>(c_bf);
    ssq = fmaf(cf[j], cf[j], ssq);
  }
  reinterpret_cast<uint4*>(hyper + h_off)[tid] = comb_v;

  ssq = q4_wave64_sum(ssq);
  __shared__ float s_wave[4];
  if ((tid & 63) == 0) {
    s_wave[tid >> 6] = ssq;
  }
  __syncthreads();
  const float total_sq = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
  const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float w = 1.0f + static_cast<float>(wb[j]);
    ob[j] = hip_bfloat16((cf[j] * inv_rms) * w);
  }
  reinterpret_cast<uint4*>(next_norm_out + h_off)[tid] = ov;
}

// ============================================================================
// 2. Layer-1 PLE: SplitMix64 N-Gram Hash + Sharded Lookup, Signed-Sqrt Gate,
//    and 9-Frame Dilated (`k=4, d=3`) Depthwise Causal Conv1d
// ============================================================================

__global__ void dcu_qwen4_ple_build_mix_decode_kernel(
    const int64_t* __restrict__ tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    int64_t* __restrict__ ple_hist,
    const int64_t* __restrict__ multipliers,
    int64_t* __restrict__ mix_out,
    int64_t eos_token_id,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_active_rows) return;
  const int slot = req_slots[row];
  const int pos = positions[row];
  const int64_t t0 = tokens[row];
  int64_t* hist = ple_hist + static_cast<size_t>(slot) * 2u;
  int64_t prev2 = eos_token_id;
  int64_t prev1 = eos_token_id;
  if (pos != 0) {
    prev2 = hist[0];
    prev1 = hist[1];
  }
  hist[0] = prev1;
  hist[1] = t0;

  const int64_t t1 = prev1;
  const int64_t t2 = (prev1 == eos_token_id) ? eos_token_id : prev2;
  const int64_t m0 = multipliers[0];
  const int64_t m1 = multipliers[1];
  const int64_t m2 = multipliers[2];
  const int64_t mix2 = (t0 * m0) ^ (t1 * m1);
  const int64_t mix3 = mix2 ^ (t2 * m2);
  mix_out[static_cast<size_t>(row) * 2u + 0u] = mix2;
  mix_out[static_cast<size_t>(row) * 2u + 1u] = mix3;
}

__global__ void dcu_qwen4_ple_build_mix_varlen_kernel(
    const int64_t* __restrict__ tokens,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    int64_t* __restrict__ ple_hist,
    const int64_t* __restrict__ multipliers,
    int64_t* __restrict__ mix_out,
    const int32_t* __restrict__ save_slot_ids,
    int64_t* __restrict__ cached_ple_hist,
    int64_t eos_token_id,
    int num_seqs) {
  const int seq = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (seq >= num_seqs) return;
  const int q_start = query_start_loc[seq];
  const int q_end = query_start_loc[seq + 1];
  if (q_start >= q_end) return;

  const int slot = req_slots[q_start];
  const int start_pos = positions[q_start];
  int64_t* hist = ple_hist + static_cast<size_t>(slot) * 2u;
  int64_t prev2 = eos_token_id;
  int64_t prev1 = eos_token_id;
  if (start_pos != 0) {
    prev2 = hist[0];
    prev1 = hist[1];
  }
  const int64_t m0 = multipliers[0];
  const int64_t m1 = multipliers[1];
  const int64_t m2 = multipliers[2];
  for (int row = q_start; row < q_end; ++row) {
    const int64_t t0 = tokens[row];
    const int64_t t1 = prev1;
    const int64_t t2 = (prev1 == eos_token_id) ? eos_token_id : prev2;
    const int64_t mix2 = (t0 * m0) ^ (t1 * m1);
    const int64_t mix3 = mix2 ^ (t2 * m2);
    mix_out[static_cast<size_t>(row) * 2u + 0u] = mix2;
    mix_out[static_cast<size_t>(row) * 2u + 1u] = mix3;
    prev2 = prev1;
    prev1 = t0;
    if (save_slot_ids != nullptr && cached_ple_hist != nullptr) {
      const int s_slot = save_slot_ids[row];
      if (s_slot >= 0) {
        int64_t* dst_h = cached_ple_hist + static_cast<size_t>(s_slot) * 2u;
        dst_h[0] = prev2;
        dst_h[1] = prev1;
      }
    }
  }
  hist[0] = prev2;
  hist[1] = prev1;
}

__global__ void dcu_qwen4_ple_gather_ngram_kernel(
    const int64_t* __restrict__ mix_in,
    const int64_t* __restrict__ vocab_sizes,
    const int64_t* __restrict__ offsets,
    const hip_bfloat16* __restrict__ ngram_shard,
    hip_bfloat16* __restrict__ local_embed_out,
    int64_t row_start,
    int64_t row_end,
    int num_rows,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= num_rows || h >= 16 || lane >= 64) return;

  hip_bfloat16* dst =
      local_embed_out + static_cast<size_t>(row) * 2048u + static_cast<size_t>(h) * 128u;
  if (row >= num_active_rows) {
    dst[lane] = hip_bfloat16(0.0f);
    dst[lane + 64] = hip_bfloat16(0.0f);
    return;
  }

  const int64_t mix = mix_in[static_cast<size_t>(row) * 2u + ((h < 8) ? 0u : 1u)];
  const int64_t vh = vocab_sizes[h];
  const int64_t off_h = offsets[h];
  const int64_t gid = q4_floor_mod_i64(mix, vh) + off_h;
  if (gid >= row_start && gid < row_end) {
    const hip_bfloat16* src = ngram_shard + static_cast<size_t>(gid - row_start) * 128u;
    dst[lane] = src[lane];
    dst[lane + 64] = src[lane + 64];
  } else {
    dst[lane] = hip_bfloat16(0.0f);
    dst[lane + 64] = hip_bfloat16(0.0f);
  }
}

__global__ void dcu_qwen4_ple_signed_sqrt_gate_kernel(
    const hip_bfloat16* __restrict__ key_normed,
    const hip_bfloat16* __restrict__ query_normed,
    const hip_bfloat16* __restrict__ value,
    hip_bfloat16* __restrict__ gated_value_out,
    int stride_val_row,
    int num_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int branch = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || branch >= 4 || tid >= 256) return;

  const size_t b_off = static_cast<size_t>(branch) * 2048u;
  const size_t kq_off = static_cast<size_t>(row) * 8192u + b_off;
  const uint4 kv = reinterpret_cast<const uint4*>(key_normed + kq_off)[tid];
  const uint4 qv = reinterpret_cast<const uint4*>(query_normed + kq_off)[tid];
  const hip_bfloat16* kb = reinterpret_cast<const hip_bfloat16*>(&kv);
  const hip_bfloat16* qb = reinterpret_cast<const hip_bfloat16*>(&qv);

  float dot = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    dot = fmaf(static_cast<float>(kb[j]), static_cast<float>(qb[j]), dot);
  }
  dot = q4_wave64_sum(dot);
  __shared__ float s_wave[4];
  if ((tid & 63) == 0) {
    s_wave[tid >> 6] = dot;
  }
  __syncthreads();
  const float total_dot =
      (s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) * 0.02209708691207961f;  // 2048^-0.5
  const float sign = (total_dot > 0.0f) ? 1.0f : ((total_dot < 0.0f) ? -1.0f : 0.0f);
  const float ssqrt = sqrtf(fmaxf(fabsf(total_dot), 1.0e-6f)) * sign;
  const float gate = q4_sigmoid(ssqrt);

  const uint4 vv = reinterpret_cast<const uint4*>(
      value + static_cast<size_t>(row) * static_cast<size_t>(stride_val_row))[tid];
  const hip_bfloat16* vb = reinterpret_cast<const hip_bfloat16*>(&vv);
  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(gate * static_cast<float>(vb[j]));
  }
  reinterpret_cast<uint4*>(gated_value_out + kq_off)[tid] = ov;
}

__global__ void dcu_qwen4_ple_dilated_conv1d_decode_kernel(
    const hip_bfloat16* __restrict__ gv_normed,
    const hip_bfloat16* __restrict__ gated_value,
    hip_bfloat16* __restrict__ hyper,
    hip_bfloat16* __restrict__ ple_conv_state,
    const hip_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_active_rows || c >= 8192) return;

  const int slot = req_slots[row];
  const int pos = positions[row];
  const size_t rc = static_cast<size_t>(row) * 8192u + static_cast<size_t>(c);
  const float x = static_cast<float>(gv_normed[rc]);
  const float gv = static_cast<float>(gated_value[rc]);
  const float hyp = static_cast<float>(hyper[rc]);

  hip_bfloat16* st =
      ple_conv_state + (static_cast<size_t>(slot) * 8192u + static_cast<size_t>(c)) * 9u;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f, s8 = 0.f;
  if (pos != 0) {
    s0 = static_cast<float>(st[0]);
    s1 = static_cast<float>(st[1]);
    s2 = static_cast<float>(st[2]);
    s3 = static_cast<float>(st[3]);
    s4 = static_cast<float>(st[4]);
    s5 = static_cast<float>(st[5]);
    s6 = static_cast<float>(st[6]);
    s7 = static_cast<float>(st[7]);
    s8 = static_cast<float>(st[8]);
  }

  const hip_bfloat16* cw = conv_w + static_cast<size_t>(c) * 4u;
  const float w0 = static_cast<float>(cw[0]);
  const float w1 = static_cast<float>(cw[1]);
  const float w2 = static_cast<float>(cw[2]);
  const float w3 = static_cast<float>(cw[3]);

  const float acc = q4_round_bf16(w0 * s0 + w1 * s3 + w2 * s6 + w3 * x);
  const float conv_act = q4_round_bf16(q4_silu(acc));
  const float ple_out = q4_round_bf16(gv + conv_act);
  hyper[rc] = hip_bfloat16(hyp + ple_out);

  st[0] = hip_bfloat16(s1);
  st[1] = hip_bfloat16(s2);
  st[2] = hip_bfloat16(s3);
  st[3] = hip_bfloat16(s4);
  st[4] = hip_bfloat16(s5);
  st[5] = hip_bfloat16(s6);
  st[6] = hip_bfloat16(s7);
  st[7] = hip_bfloat16(s8);
  st[8] = hip_bfloat16(x);
}

__global__ void dcu_qwen4_ple_dilated_conv1d_varlen_kernel(
    const hip_bfloat16* __restrict__ gv_normed,
    const hip_bfloat16* __restrict__ gated_value,
    hip_bfloat16* __restrict__ hyper,
    hip_bfloat16* __restrict__ ple_conv_state,
    const hip_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ save_slot_ids,
    hip_bfloat16* __restrict__ cached_ple_conv,
    int num_seqs) {
  const int seq = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (seq >= num_seqs || c >= 8192) return;

  const int q_start = query_start_loc[seq];
  const int q_end = query_start_loc[seq + 1];
  if (q_start >= q_end) return;

  const int slot = req_slots[q_start];
  const int start_pos = positions[q_start];
  hip_bfloat16* st =
      ple_conv_state + (static_cast<size_t>(slot) * 8192u + static_cast<size_t>(c)) * 9u;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f, s8 = 0.f;
  if (start_pos != 0) {
    s0 = static_cast<float>(st[0]);
    s1 = static_cast<float>(st[1]);
    s2 = static_cast<float>(st[2]);
    s3 = static_cast<float>(st[3]);
    s4 = static_cast<float>(st[4]);
    s5 = static_cast<float>(st[5]);
    s6 = static_cast<float>(st[6]);
    s7 = static_cast<float>(st[7]);
    s8 = static_cast<float>(st[8]);
  }
  const hip_bfloat16* cw = conv_w + static_cast<size_t>(c) * 4u;
  const float w0 = static_cast<float>(cw[0]);
  const float w1 = static_cast<float>(cw[1]);
  const float w2 = static_cast<float>(cw[2]);
  const float w3 = static_cast<float>(cw[3]);

  for (int row = q_start; row < q_end; ++row) {
    const size_t rc = static_cast<size_t>(row) * 8192u + static_cast<size_t>(c);
    const float x = static_cast<float>(gv_normed[rc]);
    const float gv = static_cast<float>(gated_value[rc]);
    const float hyp = static_cast<float>(hyper[rc]);
    const float acc = q4_round_bf16(w0 * s0 + w1 * s3 + w2 * s6 + w3 * x);
    const float conv_act = q4_round_bf16(q4_silu(acc));
    const float ple_out = q4_round_bf16(gv + conv_act);
    hyper[rc] = hip_bfloat16(hyp + ple_out);

    s0 = s1;
    s1 = s2;
    s2 = s3;
    s3 = s4;
    s4 = s5;
    s5 = s6;
    s6 = s7;
    s7 = s8;
    s8 = x;
    if (save_slot_ids != nullptr && cached_ple_conv != nullptr) {
      const int s_slot = save_slot_ids[row];
      if (s_slot >= 0) {
        hip_bfloat16* dst_st =
            cached_ple_conv + (static_cast<size_t>(s_slot) * 8192u + static_cast<size_t>(c)) * 9u;
        dst_st[0] = hip_bfloat16(s0);
        dst_st[1] = hip_bfloat16(s1);
        dst_st[2] = hip_bfloat16(s2);
        dst_st[3] = hip_bfloat16(s3);
        dst_st[4] = hip_bfloat16(s4);
        dst_st[5] = hip_bfloat16(s5);
        dst_st[6] = hip_bfloat16(s6);
        dst_st[7] = hip_bfloat16(s7);
        dst_st[8] = hip_bfloat16(s8);
      }
    }
  }
  st[0] = hip_bfloat16(s0);
  st[1] = hip_bfloat16(s1);
  st[2] = hip_bfloat16(s2);
  st[3] = hip_bfloat16(s3);
  st[4] = hip_bfloat16(s4);
  st[5] = hip_bfloat16(s5);
  st[6] = hip_bfloat16(s6);
  st[7] = hip_bfloat16(s7);
  st[8] = hip_bfloat16(s8);
}

// ============================================================================
// 3. QSA Prologue, Block-4 Compressed-K Cache, Top-512 Scorer & Sparse Decode
// ============================================================================

__global__ void dcu_qwen4_qsa_prologue_kernel(
    const hip_bfloat16* __restrict__ qkv_idx,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ page_table,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    const hip_bfloat16* __restrict__ idx_q_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ gate_out,
    hip_bfloat16* __restrict__ idx_q_out,
    hip_bfloat16* __restrict__ k_cache,
    hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ k_contig_out,
    hip_bfloat16* __restrict__ v_contig_out,
    int stride_in_row,
    int max_pages_per_seq,
    int n_q_local,
    int n_kv_local,
    int num_rows,
    float eps) {
  // 1 block (256 threads = 4 Wave64) per token row.
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || tid >= 256) return;

  const int pos = positions[row];
  const int slot = req_slots[row];
  const int page_idx = pos >> 4;
  const int page_off = pos & 15;
  const int phys_page =
      page_table[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_seq) +
                 static_cast<size_t>(page_idx)];

  const hip_bfloat16* base =
      qkv_idx + static_cast<size_t>(row) * static_cast<size_t>(stride_in_row);
  const float qw = 1.0f + static_cast<float>(q_norm_w[tid]);
  const float kw = 1.0f + static_cast<float>(k_norm_w[tid]);

  // Pre-load cos/sin (rotary_dim=64, cos_table stride=64 or half=32; we use half=32 layout).
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
  __shared__ float s_wave[4];
  __shared__ float s_head[256];
  if (tid < 32) {
    s_cos[tid] = q4_round_bf16(cos_table[static_cast<size_t>(pos) * 32u + static_cast<size_t>(tid)]);
    s_sin[tid] = q4_round_bf16(sin_table[static_cast<size_t>(pos) * 32u + static_cast<size_t>(tid)]);
  }
  __syncthreads();

  const int q_row_stride = n_q_local * 256;
  for (int qh = 0; qh < n_q_local; ++qh) {
    const hip_bfloat16 g_val = base[qh * 512 + 256 + tid];
    gate_out[static_cast<size_t>(row) * static_cast<size_t>(q_row_stride) +
             static_cast<size_t>(qh * 256 + tid)] = g_val;

    const float qv = static_cast<float>(base[qh * 512 + tid]);
    float ssq = q4_wave64_sum(qv * qv);
    if ((tid & 63) == 0) s_wave[tid >> 6] = ssq;
    __syncthreads();
    const float inv_rms =
        rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) * (1.0f / 256.0f) + eps);
    const float qn = q4_round_bf16(qv * inv_rms * qw);
    s_head[tid] = qn;
    __syncthreads();
    float out_v = qn;
    if (tid < 32) {
      out_v = s_head[tid] * s_cos[tid] - s_head[tid + 32] * s_sin[tid];
    } else if (tid < 64) {
      const int k = tid - 32;
      out_v = s_head[tid] * s_cos[k] + s_head[k] * s_sin[k];
    }
    q_out[static_cast<size_t>(row) * static_cast<size_t>(q_row_stride) +
          static_cast<size_t>(qh * 256 + tid)] = hip_bfloat16(out_v);
    __syncthreads();
  }

  const int k_in_off = n_q_local * 512;
  const int v_in_off = k_in_off + n_kv_local * 256;
  const size_t page_stride = static_cast<size_t>(16 * n_kv_local * 256);
  for (int kvh = 0; kvh < n_kv_local; ++kvh) {
    const float kv = static_cast<float>(base[k_in_off + kvh * 256 + tid]);
    float ssq = q4_wave64_sum(kv * kv);
    if ((tid & 63) == 0) s_wave[tid >> 6] = ssq;
    __syncthreads();
    const float inv_rms =
        rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) * (1.0f / 256.0f) + eps);
    const float kn = q4_round_bf16(kv * inv_rms * kw);
    s_head[tid] = kn;
    __syncthreads();
    float out_k = kn;
    if (tid < 32) {
      out_k = s_head[tid] * s_cos[tid] - s_head[tid + 32] * s_sin[tid];
    } else if (tid < 64) {
      const int k = tid - 32;
      out_k = s_head[tid] * s_cos[k] + s_head[k] * s_sin[k];
    }
    const hip_bfloat16 k_bf = hip_bfloat16(out_k);
    const hip_bfloat16 v_bf = base[v_in_off + kvh * 256 + tid];
    const size_t kv_dst =
        static_cast<size_t>(phys_page) * page_stride +
        static_cast<size_t>((page_off * n_kv_local + kvh) * 256 + tid);
    k_cache[kv_dst] = k_bf;
    v_cache[kv_dst] = v_bf;
    if (k_contig_out != nullptr && v_contig_out != nullptr) {
      const size_t c_dst =
          (static_cast<size_t>(row) * static_cast<size_t>(n_kv_local) + static_cast<size_t>(kvh)) *
              256u +
          static_cast<size_t>(tid);
      k_contig_out[c_dst] = k_bf;
      v_contig_out[c_dst] = v_bf;
    }
    __syncthreads();
  }

  // 4-head indexer Q (128 dim each): lanes 0..127 compute all 4 heads cleanly.
  const int idx_q_off = n_q_local * 512 + n_kv_local * 512;
  hip_bfloat16* iq_dst = idx_q_out + static_cast<size_t>(row) * 512u;
  const float iqw = (tid < 128) ? (1.0f + static_cast<float>(idx_q_norm_w[tid])) : 0.0f;
  for (int ih = 0; ih < 4; ++ih) {
    float iv = 0.0f;
    if (tid < 128) {
      iv = static_cast<float>(base[idx_q_off + ih * 128 + tid]);
    }
    float ssq = q4_wave64_sum(iv * iv);
    if ((tid & 63) == 0) s_wave[tid >> 6] = ssq;
    __syncthreads();
    if (tid < 128) {
      const float inv_rms = rsqrtf((s_wave[0] + s_wave[1]) * (1.0f / 128.0f) + eps);
      s_head[tid] = q4_round_bf16(iv * inv_rms * iqw);
    }
    __syncthreads();
    if (tid < 128) {
      float out_iq = s_head[tid];
      if (tid < 32) {
        out_iq = s_head[tid] * s_cos[tid] - s_head[tid + 32] * s_sin[tid];
      } else if (tid < 64) {
        const int k = tid - 32;
        out_iq = s_head[tid] * s_cos[k] + s_head[k] * s_sin[k];
      }
      iq_dst[ih * 128 + tid] = hip_bfloat16(out_iq);
    }
    __syncthreads();
  }
}

__global__ void dcu_qwen4_qsa_idxk_decode_kernel(
    const hip_bfloat16* __restrict__ qkv_idx,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ page_table,
    const hip_bfloat16* __restrict__ idx_k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    hip_bfloat16* __restrict__ idx_k_tail,
    hip_bfloat16* __restrict__ idx_k_comp_cache,
    int stride_in_row,
    int max_pages_per_seq,
    int idx_k_offset,
    int num_active_rows,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_active_rows || tid >= 128) return;

  const int pos = positions[row];
  const int slot = req_slots[row];
  const hip_bfloat16 k_raw =
      qkv_idx[static_cast<size_t>(row) * static_cast<size_t>(stride_in_row) +
              static_cast<size_t>(idx_k_offset + tid)];
  hip_bfloat16* tail_base = idx_k_tail + static_cast<size_t>(slot) * (3u * 128u);
  if (pos == 0) {
    tail_base[128 + tid] = hip_bfloat16(0.0f);
    tail_base[256 + tid] = hip_bfloat16(0.0f);
  }
  const int rem = pos & 3;
  if (rem < 3) {
    tail_base[rem * 128 + tid] = k_raw;
    return;
  }

  const float t0 = static_cast<float>(tail_base[0 + tid]);
  const float t1 = static_cast<float>(tail_base[128 + tid]);
  const float t2 = static_cast<float>(tail_base[256 + tid]);
  const float t3 = static_cast<float>(k_raw);
  const float k_mean = q4_round_bf16((t0 + t1 + t2 + t3) * 0.25f);

  float ssq = q4_wave64_sum(k_mean * k_mean);
  __shared__ float s_wave[2];
  __shared__ float s_kn[128];
  if ((tid & 63) == 0) s_wave[tid >> 6] = ssq;
  __syncthreads();
  const float inv_rms = rsqrtf((s_wave[0] + s_wave[1]) * (1.0f / 128.0f) + eps);
  const float ikw = 1.0f + static_cast<float>(idx_k_norm_w[tid]);
  s_kn[tid] = q4_round_bf16(k_mean * inv_rms * ikw);
  __syncthreads();

  const int blk = pos >> 2;
  const int blk_start = blk << 2;
  float out_k = s_kn[tid];
  if (tid < 32) {
    const float c = q4_round_bf16(cos_table[static_cast<size_t>(blk_start) * 32u + tid]);
    const float s = q4_round_bf16(sin_table[static_cast<size_t>(blk_start) * 32u + tid]);
    out_k = s_kn[tid] * c - s_kn[tid + 32] * s;
  } else if (tid < 64) {
    const int k = tid - 32;
    const float c = q4_round_bf16(cos_table[static_cast<size_t>(blk_start) * 32u + k]);
    const float s = q4_round_bf16(sin_table[static_cast<size_t>(blk_start) * 32u + k]);
    out_k = s_kn[tid] * c + s_kn[k] * s;
  }

  const int page_idx = blk >> 2;
  const int blk_in_page = blk & 3;
  const int phys_page =
      page_table[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_seq) +
                 static_cast<size_t>(page_idx)];
  idx_k_comp_cache[static_cast<size_t>(phys_page) * 512u +
                   static_cast<size_t>(blk_in_page * 128 + tid)] = hip_bfloat16(out_k);
}

__global__ void dcu_qwen4_qsa_idxk_varlen_kernel(
    const hip_bfloat16* __restrict__ qkv_idx,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ page_table,
    const hip_bfloat16* __restrict__ idx_k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    hip_bfloat16* __restrict__ idx_k_tail,
    hip_bfloat16* __restrict__ idx_k_comp_cache,
    const int32_t* __restrict__ save_slot_ids,
    hip_bfloat16* __restrict__ cached_idx_k_tail,
    int stride_in_row,
    int max_pages_per_seq,
    int idx_k_offset,
    int num_seqs,
    float eps) {
  const int seq = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (seq >= num_seqs || tid >= 128) return;

  const int q_start = query_start_loc[seq];
  const int q_end = query_start_loc[seq + 1];
  if (q_start >= q_end) return;

  const int slot = req_slots[q_start];
  const int start_pos = positions[q_start];
  hip_bfloat16* tail_base = idx_k_tail + static_cast<size_t>(slot) * (3u * 128u);
  hip_bfloat16 t0 = hip_bfloat16(0.0f);
  hip_bfloat16 t1 = hip_bfloat16(0.0f);
  hip_bfloat16 t2 = hip_bfloat16(0.0f);
  if (start_pos != 0) {
    t0 = tail_base[0 + tid];
    t1 = tail_base[128 + tid];
    t2 = tail_base[256 + tid];
  }
  const float ikw = 1.0f + static_cast<float>(idx_k_norm_w[tid]);
  __shared__ float s_wave[2];
  __shared__ float s_kn[128];

  for (int row = q_start; row < q_end; ++row) {
    const int pos = positions[row];
    const hip_bfloat16 k_raw =
        qkv_idx[static_cast<size_t>(row) * static_cast<size_t>(stride_in_row) +
                static_cast<size_t>(idx_k_offset + tid)];
    const int rem = pos & 3;
    if (rem == 0) {
      t0 = k_raw;
    } else if (rem == 1) {
      t1 = k_raw;
    } else if (rem == 2) {
      t2 = k_raw;
    } else {
      const float k_mean = q4_round_bf16(
          (static_cast<float>(t0) + static_cast<float>(t1) + static_cast<float>(t2) +
           static_cast<float>(k_raw)) *
          0.25f);
      float ssq = q4_wave64_sum(k_mean * k_mean);
      if ((tid & 63) == 0) s_wave[tid >> 6] = ssq;
      __syncthreads();
      const float inv_rms = rsqrtf((s_wave[0] + s_wave[1]) * (1.0f / 128.0f) + eps);
      s_kn[tid] = q4_round_bf16(k_mean * inv_rms * ikw);
      __syncthreads();

      const int blk = pos >> 2;
      const int blk_start = blk << 2;
      float out_k = s_kn[tid];
      if (tid < 32) {
        const float c = q4_round_bf16(cos_table[static_cast<size_t>(blk_start) * 32u + tid]);
        const float s = q4_round_bf16(sin_table[static_cast<size_t>(blk_start) * 32u + tid]);
        out_k = s_kn[tid] * c - s_kn[tid + 32] * s;
      } else if (tid < 64) {
        const int k = tid - 32;
        const float c = q4_round_bf16(cos_table[static_cast<size_t>(blk_start) * 32u + k]);
        const float s = q4_round_bf16(sin_table[static_cast<size_t>(blk_start) * 32u + k]);
        out_k = s_kn[tid] * c + s_kn[k] * s;
      }
      const int page_idx = blk >> 2;
      const int blk_in_page = blk & 3;
      const int phys_page =
          page_table[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_seq) +
                     static_cast<size_t>(page_idx)];
      idx_k_comp_cache[static_cast<size_t>(phys_page) * 512u +
                       static_cast<size_t>(blk_in_page * 128 + tid)] = hip_bfloat16(out_k);
      __syncthreads();
    }
    if (save_slot_ids != nullptr && cached_idx_k_tail != nullptr) {
      const int s_slot = save_slot_ids[row];
      if (s_slot >= 0) {
        hip_bfloat16* dst_t = cached_idx_k_tail + static_cast<size_t>(s_slot) * (3u * 128u);
        dst_t[0 + tid] = t0;
        dst_t[128 + tid] = t1;
        dst_t[256 + tid] = t2;
      }
    }
  }
  tail_base[0 + tid] = t0;
  tail_base[128 + tid] = t1;
  tail_base[256 + tid] = t2;
}

// Parallel Split-K Block-4 QSA scorer (`vis_len > 2051`): 16 blocks/row x 4 Wave64s = 64 blocks
// scored simultaneously, eliminating 16x serial HBM pointer-chase latency at M <= 8!
__global__ void dcu_qwen4_qsa_score_parallel_kernel(
    const hip_bfloat16* __restrict__ idx_q,
    const hip_bfloat16* __restrict__ idx_k_comp_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    float* __restrict__ scores_scratch,
    int max_pages_per_seq,
    int stride_score_row,
    int num_active_rows,
    int num_score_splits) {
  const int split_id = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (split_id >= num_score_splits || row >= num_active_rows || tid >= 256) return;

  const int vis_len = positions[row] + 1;
  if (vis_len <= 2051) return;

  const int slot = req_slots[row];
  const int num_blocks = vis_len >> 2;

  __shared__ float s_q[4][128];
  const hip_bfloat16* iq_row = idx_q + static_cast<size_t>(row) * 512u;
  s_q[tid >> 7][tid & 127] = static_cast<float>(iq_row[tid]);
  s_q[2 + (tid >> 7)][tid & 127] = static_cast<float>(iq_row[256 + tid]);
  __syncthreads();

  float* score_row =
      scores_scratch + static_cast<size_t>(row) * static_cast<size_t>(stride_score_row);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int stride_b = num_score_splits * 4;
  for (int b = split_id * 4 + wave_id; b < num_blocks; b += stride_b) {
    const int p_idx = b >> 2;
    const int b_off = b & 3;
    const int phys_p =
        page_table[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_seq) +
                   static_cast<size_t>(p_idx)];
    const hip_bfloat16* kc =
        idx_k_comp_cache + static_cast<size_t>(phys_p) * 512u + static_cast<size_t>(b_off * 128);
    const float k0 = static_cast<float>(kc[lane]);
    const float k1 = static_cast<float>(kc[lane + 64]);
    float d0 = q4_wave64_sum(k0 * s_q[0][lane] + k1 * s_q[0][lane + 64]);
    float d1 = q4_wave64_sum(k0 * s_q[1][lane] + k1 * s_q[1][lane + 64]);
    float d2 = q4_wave64_sum(k0 * s_q[2][lane] + k1 * s_q[2][lane + 64]);
    float d3 = q4_wave64_sum(k0 * s_q[3][lane] + k1 * s_q[3][lane + 64]);
    if (lane == 0) {
      const float sc =
          (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) *
          0.08838834764831845f;  // 128^-0.5
      score_row[b] = sc;
    }
  }
}

// LDS-cached exact FP32 bisection + Wave64 ballot parallel ascending Top-512 emitter.
__global__ void dcu_qwen4_qsa_top512_select_kernel(
    const int32_t* __restrict__ positions,
    const float* __restrict__ scores_scratch,
    int32_t* __restrict__ top512_out,
    int stride_score_row,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_active_rows || tid >= 256) return;

  const int vis_len = positions[row] + 1;
  if (vis_len <= 2051) return;

  const int num_blocks = vis_len >> 2;  // > 512
  const int wave_id = tid >> 6;
  const int lane = tid & 63;

  __shared__ float s_scores[4096];
  __shared__ float s_max[4];
  __shared__ int s_cnt[4];
  __shared__ int s_cur;
  __shared__ int s_rem_ties;

  const float* hbm_row =
      scores_scratch + static_cast<size_t>(row) * static_cast<size_t>(stride_score_row);
  const bool use_lds = (num_blocks <= 4096);
  float local_max = 0.0f;
  for (int b = tid; b < num_blocks; b += 256) {
    const float sc = hbm_row[b];
    if (use_lds) s_scores[b] = sc;
    if (sc > local_max) local_max = sc;
  }
  const float* score_row = use_lds ? s_scores : hbm_row;

  float w_max = local_max;
  w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
  w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
  w_max = fmaxf(w_max, __shfl_xor(w_max, 8, 64));
  w_max = fmaxf(w_max, __shfl_xor(w_max, 4, 64));
  w_max = fmaxf(w_max, __shfl_xor(w_max, 2, 64));
  w_max = fmaxf(w_max, __shfl_xor(w_max, 1, 64));
  if (lane == 0) s_max[wave_id] = w_max;
  __syncthreads();

  float hi = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  float lo = 0.0f;

  // 28-step exact FP32 bisection in LDS (`2^-28 < 4e-9`).
  for (int it = 0; it < 28; ++it) {
    const float mid = 0.5f * (lo + hi);
    int local_cnt = 0;
    for (int b = tid; b < num_blocks; b += 256) {
      if (score_row[b] > mid) ++local_cnt;
    }
    int w_cnt = local_cnt;
    w_cnt += __shfl_xor(w_cnt, 32, 64);
    w_cnt += __shfl_xor(w_cnt, 16, 64);
    w_cnt += __shfl_xor(w_cnt, 8, 64);
    w_cnt += __shfl_xor(w_cnt, 4, 64);
    w_cnt += __shfl_xor(w_cnt, 2, 64);
    w_cnt += __shfl_xor(w_cnt, 1, 64);
    if (lane == 0) s_cnt[wave_id] = w_cnt;
    __syncthreads();
    const int tot = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
    if (tot == 512) {
      lo = mid;
      hi = mid;
      __syncthreads();
      break;
    }
    if (tot >= 512) {
      lo = mid;
    } else {
      hi = mid;
    }
    __syncthreads();
  }

  int local_strict = 0;
  for (int b = tid; b < num_blocks; b += 256) {
    if (score_row[b] > hi) ++local_strict;
  }
  int w_strict = local_strict;
  w_strict += __shfl_xor(w_strict, 32, 64);
  w_strict += __shfl_xor(w_strict, 16, 64);
  w_strict += __shfl_xor(w_strict, 8, 64);
  w_strict += __shfl_xor(w_strict, 4, 64);
  w_strict += __shfl_xor(w_strict, 2, 64);
  w_strict += __shfl_xor(w_strict, 1, 64);
  if (lane == 0) s_cnt[wave_id] = w_strict;
  __syncthreads();

  if (tid == 0) {
    const int strict_cnt = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
    s_cur = 0;
    s_rem_ties = 512 - strict_cnt;
  }
  __syncthreads();

  int32_t* dst = top512_out + static_cast<size_t>(row) * 512u;
  const uint64_t lane_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);

  // Parallel 256-wide Wave64 ballot scan emits exact ascending Top-512 indices (zero serial loop!).
  for (int base = 0; base < num_blocks; base += 256) {
    const int cur_base = s_cur;
    if (cur_base >= 512) break;
    const int rem_t = s_rem_ties;
    const int b = base + tid;
    const float sc = (b < num_blocks) ? score_row[b] : -1.0f;
    const bool is_strict = (b < num_blocks) && (sc > hi);
    const bool is_tie = (b < num_blocks) && (!is_strict) && (sc >= lo) && (rem_t > 0);

    // Count ties in this 256-wide chunk to respect `rem_t` deterministically left-to-right.
    const uint64_t tie_ballot = __ballot(is_tie);
    const int tie_wave_tot = __popcll(tie_ballot);
    if (lane == 0) s_cnt[wave_id] = tie_wave_tot;
    __syncthreads();
    int tie_wave_off = 0;
    for (int w = 0; w < wave_id; ++w) tie_wave_off += s_cnt[w];
    const int tie_rank = tie_wave_off + __popcll(tie_ballot & lane_mask);
    const int chunk_ties_used =
        (s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] < rem_t)
            ? (s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3])
            : rem_t;
    const bool take = is_strict || (is_tie && tie_rank < rem_t);
    __syncthreads();

    const uint64_t take_ballot = __ballot(take);
    const int take_wave_tot = __popcll(take_ballot);
    if (lane == 0) s_cnt[wave_id] = take_wave_tot;
    __syncthreads();
    int take_wave_off = 0;
    for (int w = 0; w < wave_id; ++w) take_wave_off += s_cnt[w];
    if (take) {
      const int pos_out = cur_base + take_wave_off + __popcll(take_ballot & lane_mask);
      if (pos_out < 512) {
        dst[pos_out] = b;
      }
    }
    if (tid == 0) {
      s_cur = cur_base + s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
      s_rem_ties = rem_t - chunk_ties_used;
    }
    __syncthreads();
  }
}

// Constant-time O(512) 32-lane uint4 zero-ds_bpermute Split-K Paged GQA for QSA decode
// (`seq_len > 2051` sparse or `<= 2051` dense). Two 32-lane half-waves process 2 tokens in
// parallel per 4-token block and merge once in LDS at the end (1.42x-1.73x faster, bit-exact).
template <int Q_PER_KV>
__global__ void dcu_qwen4_qsa_decode_splitk_stage1_kernel(
    const hip_bfloat16* __restrict__ q_all,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ vis_lens,
    const int32_t* __restrict__ top512_blocks,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int n_q_local,
    int n_kv_local,
    int max_pages_per_seq,
    int num_active_rows,
    int num_splits) {
  const int split_id = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 5;
  const int lane32 = tid & 31;
  if (split_id >= num_splits || kv_head >= n_kv_local || row >= num_active_rows || tid >= 64) {
    return;
  }

  const int seq_len = vis_lens[row];
  const int slot = req_slots[row];
  const bool is_sparse = (seq_len > 2051);
  const int num_blocks = is_sparse ? 512 : ((seq_len + 3) >> 2);
  const int blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
  const int b_start = split_id * blocks_per_split;
  const int b_end =
      (b_start + blocks_per_split < num_blocks) ? (b_start + blocks_per_split) : num_blocks;

  const size_t head_meta_stride = static_cast<size_t>(num_splits);
  const float scale_log2e = 0.0625f * 1.4426950408889634f;

  float qv[Q_PER_KV][8];
  float m_i[Q_PER_KV], l_i[Q_PER_KV];
  float ov[Q_PER_KV][8];
  #pragma unroll
  for (int qi = 0; qi < Q_PER_KV; ++qi) {
    const int q_head = kv_head * Q_PER_KV + qi;
    const uint4 q4 = reinterpret_cast<const uint4*>(
        q_all + (static_cast<size_t>(row) * static_cast<size_t>(n_q_local) +
                 static_cast<size_t>(q_head)) *
                    256u)[lane32];
    const hip_bfloat16* qb = reinterpret_cast<const hip_bfloat16*>(&q4);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      qv[qi][j] = static_cast<float>(qb[j]) * scale_log2e;
      ov[qi][j] = 0.0f;
    }
    m_i[qi] = -1.0e30f;
    l_i[qi] = 0.0f;
  }

  const int32_t* bt_row =
      page_table + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_seq);
  const int32_t* top_row = top512_blocks + static_cast<size_t>(row) * 512u;
  const size_t page_stride = static_cast<size_t>(16 * n_kv_local * 256);

  auto process_token_with_page = [&](int phys_p, int p_off) {
    const size_t kv_off =
        static_cast<size_t>(phys_p) * page_stride +
        static_cast<size_t>((p_off * n_kv_local + kv_head) * 256);
    const uint4 k4 = reinterpret_cast<const uint4*>(k_cache + kv_off)[lane32];
    const uint4 v4 = reinterpret_cast<const uint4*>(v_cache + kv_off)[lane32];
    const hip_bfloat16* kb = reinterpret_cast<const hip_bfloat16*>(&k4);
    const hip_bfloat16* vb = reinterpret_cast<const hip_bfloat16*>(&v4);
    float kf[8], vf[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      kf[j] = static_cast<float>(kb[j]);
      vf[j] = static_cast<float>(vb[j]);
    }
    #pragma unroll
    for (int qi = 0; qi < Q_PER_KV; ++qi) {
      const float dot = q4_halfwave32_sum(
          qv[qi][0] * kf[0] + qv[qi][1] * kf[1] + qv[qi][2] * kf[2] + qv[qi][3] * kf[3] +
          qv[qi][4] * kf[4] + qv[qi][5] * kf[5] + qv[qi][6] * kf[6] + qv[qi][7] * kf[7]);
      if (dot > m_i[qi]) {
        const float alpha = (l_i[qi] > 0.0f) ? exp2f(m_i[qi] - dot) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ov[qi][j] = fmaf(ov[qi][j], alpha, vf[j]);
        l_i[qi] = fmaf(l_i[qi], alpha, 1.0f);
        m_i[qi] = dot;
      } else {
        const float p = exp2f(dot - m_i[qi]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ov[qi][j] = fmaf(p, vf[j], ov[qi][j]);
        l_i[qi] += p;
      }
    }
  };

  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = is_sparse ? top_row[bi] : bi;
    const int base_pos = blk << 2;
    const int phys_p = bt_row[base_pos >> 4];
    const int base_off = base_pos & 15;
    if (base_pos + 3 < seq_len) {
      process_token_with_page(phys_p, base_off + hw);
      process_token_with_page(phys_p, base_off + 2 + hw);
    } else {
      if (base_pos + hw < seq_len) process_token_with_page(phys_p, base_off + hw);
      if (base_pos + 2 + hw < seq_len) process_token_with_page(phys_p, base_off + 2 + hw);
    }
  }
  if (is_sparse && split_id == num_splits - 1) {
    const int tail_start = (seq_len >> 2) << 2;
    if (tail_start < seq_len) {
      const int phys_p = bt_row[tail_start >> 4];
      const int base_off = tail_start & 15;
      if (tail_start + hw < seq_len) process_token_with_page(phys_p, base_off + hw);
      if (tail_start + 2 + hw < seq_len) process_token_with_page(phys_p, base_off + 2 + hw);
    }
  }

  __shared__ float s_m[2];
  __shared__ float s_l[2];
  __shared__ float s_o[2][256];

  #pragma unroll
  for (int qi = 0; qi < Q_PER_KV; ++qi) {
    if (lane32 == 0) {
      s_m[hw] = m_i[qi];
      s_l[hw] = l_i[qi];
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_o[hw][lane32 * 8 + j] = ov[qi][j];
    __syncthreads();
    const int q_head = kv_head * Q_PER_KV + qi;
    const size_t meta_idx =
        (static_cast<size_t>(row) * static_cast<size_t>(n_q_local) + static_cast<size_t>(q_head)) *
            head_meta_stride +
        static_cast<size_t>(split_id);
    const float m0 = s_m[0], l0 = s_l[0];
    const float m1 = s_m[1], l1 = s_l[1];
    float m_out = -1.0e30f, l_out = 0.0f, sc0 = 0.0f, sc1 = 0.0f;
    if (l0 > 0.0f && l1 > 0.0f) {
      m_out = fmaxf(m0, m1);
      sc0 = exp2f(m0 - m_out);
      sc1 = exp2f(m1 - m_out);
      l_out = l0 * sc0 + l1 * sc1;
    } else if (l0 > 0.0f) {
      m_out = m0;
      l_out = l0;
      sc0 = 1.0f;
    } else if (l1 > 0.0f) {
      m_out = m1;
      l_out = l1;
      sc1 = 1.0f;
    }
    if (tid == 0) {
      partial_m[meta_idx] = m_out;
      partial_l[meta_idx] = l_out;
    }
    float4* po4 = reinterpret_cast<float4*>(partial_o + meta_idx * 256u);
    const float4 a0 = reinterpret_cast<const float4*>(s_o[0])[tid];
    const float4 a1 = reinterpret_cast<const float4*>(s_o[1])[tid];
    po4[tid] = make_float4(
        a0.x * sc0 + a1.x * sc1,
        a0.y * sc0 + a1.y * sc1,
        a0.z * sc0 + a1.z * sc1,
        a0.w * sc0 + a1.w * sc1);
    __syncthreads();
  }
}

__global__ void dcu_qwen4_qsa_decode_splitk_stage2_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const hip_bfloat16* __restrict__ gate_all,
    hip_bfloat16* __restrict__ attn_out,
    int n_q_local,
    int num_active_seqs,
    int num_splits) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int seq = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_head >= n_q_local || seq >= num_active_seqs || lane >= 64) return;

  const size_t head_base =
      (static_cast<size_t>(seq) * static_cast<size_t>(n_q_local) + static_cast<size_t>(q_head)) *
      static_cast<size_t>(num_splits);
  float m = -1.0e30f;
  float l = 0.0f;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const float ps_l = partial_l[head_base + static_cast<size_t>(s)];
    if (ps_l <= 0.0f) continue;
    const float ps_m = partial_m[head_base + static_cast<size_t>(s)];
    const float* po = partial_o + (head_base + static_cast<size_t>(s)) * 256u;
    const float m_new = fmaxf(m, ps_m);
    const float a_old = (l > 0.0f) ? exp2f(m - m_new) : 0.0f;
    const float a_new = exp2f(ps_m - m_new);
    l = l * a_old + ps_l * a_new;
    o0 = o0 * a_old + po[lane * 4 + 0] * a_new;
    o1 = o1 * a_old + po[lane * 4 + 1] * a_new;
    o2 = o2 * a_old + po[lane * 4 + 2] * a_new;
    o3 = o3 * a_old + po[lane * 4 + 3] * a_new;
    m = m_new;
  }
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const size_t out_off =
      (static_cast<size_t>(seq) * static_cast<size_t>(n_q_local) + static_cast<size_t>(q_head)) *
      256u;
  const uint2 gv = reinterpret_cast<const uint2*>(gate_all + out_off)[lane];
  const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&gv);
  uint2 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  ob[0] = hip_bfloat16((o0 * inv_l) * q4_sigmoid(static_cast<float>(gb[0])));
  ob[1] = hip_bfloat16((o1 * inv_l) * q4_sigmoid(static_cast<float>(gb[1])));
  ob[2] = hip_bfloat16((o2 * inv_l) * q4_sigmoid(static_cast<float>(gb[2])));
  ob[3] = hip_bfloat16((o3 * inv_l) * q4_sigmoid(static_cast<float>(gb[3])));
  reinterpret_cast<uint2*>(attn_out + out_off)[lane] = ov;
}

// ============================================================================
// 4. Sparse MoE (256 experts, Top-8 softmax + sigmoid shared expert)
//    Weights stored as `gate` first: w_gate_up [256, 2*inter_local, 2048]
//    and w_down [256, 2048, inter_local].
// ============================================================================

// Single-Wave64 zero-barrier router softmax + deterministic smallest-index Top-8 + shared SwiGLU.
// 64 threads x 4 logits = 256 experts in VGPRs -> eliminates all 18 __syncthreads() & LDS arrays.
__global__ void dcu_qwen4_router_topk8_shared_act_kernel(
    const hip_bfloat16* __restrict__ router_shared,
    int32_t* __restrict__ topk_ids,
    hip_bfloat16* __restrict__ topk_weights,
    float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ shared_inter,
    int stride_rs_row,
    int inter_local,
    int num_rows,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= num_rows || lane >= 64) return;

  if (row >= num_active_rows) {
    if (lane < 8) {
      topk_ids[static_cast<size_t>(row) * 8u + static_cast<size_t>(lane)] = 256;
      topk_weights[static_cast<size_t>(row) * 8u + static_cast<size_t>(lane)] = hip_bfloat16(0.0f);
    }
    if (lane == 0) shared_gate_scale[row] = 0.0f;
    for (int c = lane; c < inter_local; c += 64) {
      shared_inter[static_cast<size_t>(row) * static_cast<size_t>(inter_local) +
                   static_cast<size_t>(c)] = hip_bfloat16(0.0f);
    }
    return;
  }

  const hip_bfloat16* base =
      router_shared + static_cast<size_t>(row) * static_cast<size_t>(stride_rs_row);
  float lg[4];
  float wm = -1.0e30f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    lg[j] = static_cast<float>(base[lane * 4 + j]);
    wm = fmaxf(wm, lg[j]);
  }
  wm = fmaxf(wm, __shfl_xor(wm, 32, 64));
  wm = fmaxf(wm, __shfl_xor(wm, 16, 64));
  wm = fmaxf(wm, __shfl_xor(wm, 8, 64));
  wm = fmaxf(wm, __shfl_xor(wm, 4, 64));
  wm = fmaxf(wm, __shfl_xor(wm, 2, 64));
  wm = fmaxf(wm, __shfl_xor(wm, 1, 64));

  float cur[4];
  float lsum = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    cur[j] = expf(lg[j] - wm);
    lsum += cur[j];
  }
  const float sum_exp = q4_wave64_sum(lsum);
  const float inv_sum = 1.0f / sum_exp;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    cur[j] *= inv_sum;
  }

  // Deterministic Top-8 extraction with smallest-index tie-break matching torch.topk (0 barriers).
  float topv[8];
  int topi[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = cur[0];
    int bi = lane * 4;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
      const float cv = cur[j];
      const int ci = lane * 4 + j;
      if (cv > bv) {
        bv = cv;
        bi = ci;
      }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 64);
      const int oi = __shfl_xor(bi, off, 64);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    topv[k] = bv;
    topi[k] = bi;
    if ((bi >> 2) == lane) {
      cur[bi & 3] = -1.0f;
    }
  }

  if (lane < 8) {
    const float w_tot =
        topv[0] + topv[1] + topv[2] + topv[3] + topv[4] + topv[5] + topv[6] + topv[7];
    const float denom = (w_tot > 0.0f) ? w_tot : 1.0f;
    topk_ids[static_cast<size_t>(row) * 8u + static_cast<size_t>(lane)] = topi[lane];
    topk_weights[static_cast<size_t>(row) * 8u + static_cast<size_t>(lane)] =
        hip_bfloat16(topv[lane] / denom);
  }
  if (lane == 0) {
    shared_gate_scale[row] = q4_sigmoid(static_cast<float>(base[256]));
  }
  for (int c = lane; c < inter_local; c += 64) {
    const float sg = static_cast<float>(base[264 + c]);
    const float su = static_cast<float>(base[264 + inter_local + c]);
    shared_inter[static_cast<size_t>(row) * static_cast<size_t>(inter_local) +
                 static_cast<size_t>(c)] = hip_bfloat16(q4_silu(sg) * su);
  }
}

// Decode MoE FC1 + SwiGLU (`M <= 32`): Wave64 uint4 vectorized, 4 output channels/block,
// reading `x` ONCE per Wave64 and computing BOTH gate and up dot products in registers!
__global__ void dcu_qwen4_moe_fc1_swiglu_decode_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w_gate_up,
    const int32_t* __restrict__ topk_ids,
    hip_bfloat16* __restrict__ moe_inter,
    int inter_local,
    int num_pairs) {
  const int n_blk = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (pair >= num_pairs) return;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int n = n_blk * 4 + wave_id;
  if (n >= inter_local) return;

  const int expert_id = topk_ids[pair];
  if (expert_id < 0 || expert_id >= 256) {
    if (lane == 0) {
      moe_inter[static_cast<size_t>(pair) * static_cast<size_t>(inter_local) +
                static_cast<size_t>(n)] = hip_bfloat16(0.0f);
    }
    return;
  }

  const int tok = pair >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * 2048u);
  const size_t exp_stride = static_cast<size_t>(2 * inter_local) * 2048u;
  const uint4* wg4 = reinterpret_cast<const uint4*>(
      w_gate_up + static_cast<size_t>(expert_id) * exp_stride + static_cast<size_t>(n) * 2048u);
  const uint4* wu4 = reinterpret_cast<const uint4*>(
      w_gate_up + static_cast<size_t>(expert_id) * exp_stride +
      static_cast<size_t>(inter_local + n) * 2048u);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  // 2048 BF16 = 256 uint4 = 4 iterations across 64 lanes.
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 64 + lane;
    const uint4 xv = x4[idx];
    const uint4 gv = wg4[idx];
    const uint4 uv = wu4[idx];
    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
    const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&gv);
    const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&uv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float xf = static_cast<float>(xb[j]);
      acc_g = fmaf(xf, static_cast<float>(gb[j]), acc_g);
      acc_u = fmaf(xf, static_cast<float>(ub[j]), acc_u);
    }
  }
  const float g_sum = q4_wave64_sum(acc_g);
  const float u_sum = q4_wave64_sum(acc_u);
  if (lane == 0) {
    moe_inter[static_cast<size_t>(pair) * static_cast<size_t>(inter_local) +
              static_cast<size_t>(n)] = hip_bfloat16(q4_silu(g_sum) * u_sum);
  }
}

// Decode MoE FC2 + Top-8 weighted sum + shared expert combine (`M <= 16`):
// Grid = (2048 / 4 = 512, M), 256 threads (4 Wave64s = 4 output rows `h`).
// Keeps LDS <= 8 KiB (`8 * 512 * 2B`) for full 8-WG/CU occupancy on gfx936 (9 KiB regresses -3% at M=8).
__global__ void dcu_qwen4_moe_fc2_combine_decode_kernel(
    const hip_bfloat16* __restrict__ moe_inter,
    const hip_bfloat16* __restrict__ w_down,
    const int32_t* __restrict__ topk_ids,
    const hip_bfloat16* __restrict__ topk_weights,
    const hip_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows) {
  const int h_blk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows) return;

  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int h = h_blk * 4 + wave_id;
  if (row >= num_active_rows) {
    if (lane == 0 && h < 2048) {
      moe_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)] = hip_bfloat16(0.0f);
    }
    return;
  }

  __shared__ int s_eid[8];
  __shared__ float s_w[8];
  __shared__ hip_bfloat16 s_inter[8 * 512];

  if (tid < 8) {
    const int pair = row * 8 + tid;
    s_eid[tid] = topk_ids[pair];
    s_w[tid] = static_cast<float>(topk_weights[pair]);
  }
  const int total_inter = 8 * inter_local;
  const hip_bfloat16* inter_row =
      moe_inter + static_cast<size_t>(row * 8) * static_cast<size_t>(inter_local);
  for (int i = tid; i < total_inter; i += 256) {
    s_inter[i] = inter_row[i];
  }
  __syncthreads();

  if (h >= 2048) return;

  const size_t exp_stride = 2048u * static_cast<size_t>(inter_local);
  const size_t row_off = static_cast<size_t>(h) * static_cast<size_t>(inter_local);
  float total = 0.0f;

  for (int k = 0; k < 8; ++k) {
    const int eid = s_eid[k];
    if (eid < 0 || eid >= 256) continue;
    const hip_bfloat16* wd = w_down + static_cast<size_t>(eid) * exp_stride + row_off;
    const hip_bfloat16* s_ik = s_inter + k * inter_local;
    float dot = 0.0f;
    for (int c = lane; c < inter_local; c += 64) {
      dot = fmaf(static_cast<float>(wd[c]), static_cast<float>(s_ik[c]), dot);
    }
    dot = q4_wave64_sum(dot);
    total = fmaf(s_w[k], dot, total);
  }
  if (lane == 0) {
    const float sh_s = shared_gate_scale[row];
    const float sh_v =
        static_cast<float>(shared_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)]);
    moe_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)] =
        hip_bfloat16(total + sh_s * sh_v);
  }
}

// 128-bit uint4 8-lane sub-wave MoE FC2 + Top-8 combine (`inter_local % 64 == 0`, M <= 4):
// 128 threads/block = 16 sub-waves of 8 lanes -> 16 output rows `h` per block (grid = 128 x M).
// Replaces scalar 2B loads + 6-step wave64_sum with 16B coalesced uint4 loads + 3-step sub-wave XOR.
__global__ void dcu_qwen4_moe_fc2_combine_u4_decode_kernel(
    const hip_bfloat16* __restrict__ moe_inter,
    const hip_bfloat16* __restrict__ w_down,
    const int32_t* __restrict__ topk_ids,
    const hip_bfloat16* __restrict__ topk_weights,
    const hip_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows) {
  const int h_blk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  if (row >= num_rows) return;

  const int sw = tid >> 3;      // 0..15 (16 output rows per block)
  const int lane8 = tid & 7;    // 0..7 (8 lanes * 8 BF16 = 64 BF16 per uint4 sweep)
  const int h = h_blk * 16 + sw;
  if (row >= num_active_rows) {
    if (lane8 == 0 && h < 2048) {
      moe_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)] = hip_bfloat16(0.0f);
    }
    return;
  }

  __shared__ int s_eid[8];
  __shared__ float s_w[8];
  alignas(16) __shared__ hip_bfloat16 s_inter[8 * 512];

  if (tid < 8) {
    const int pair = row * 8 + tid;
    s_eid[tid] = topk_ids[pair];
    s_w[tid] = static_cast<float>(topk_weights[pair]);
  }
  const int total_u4 = (8 * inter_local) >> 3;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(
      moe_inter + static_cast<size_t>(row * 8) * static_cast<size_t>(inter_local));
  uint4* s_inter_u4 = reinterpret_cast<uint4*>(s_inter);
  for (int i = tid; i < total_u4; i += 128) {
    s_inter_u4[i] = inter_u4[i];
  }
  __syncthreads();

  if (h >= 2048) return;

  const size_t exp_stride = 2048u * static_cast<size_t>(inter_local);
  const size_t row_off = static_cast<size_t>(h) * static_cast<size_t>(inter_local);
  const int inter_u4_cnt = inter_local >> 3;  // 8 at TP8, 16 at TP4, 32 at TP2, 64 at TP1
  float total = 0.0f;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int eid = s_eid[k];
    if (eid < 0 || eid >= 256) continue;
    const uint4* wd4 = reinterpret_cast<const uint4*>(
        w_down + static_cast<size_t>(eid) * exp_stride + row_off);
    const uint4* ik4 = reinterpret_cast<const uint4*>(s_inter + k * inter_local);
    float dot = 0.0f;
    for (int c8 = lane8; c8 < inter_u4_cnt; c8 += 8) {
      const uint4 wv = wd4[c8];
      const uint4 iv = ik4[c8];
      const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
      const hip_bfloat16* ib = reinterpret_cast<const hip_bfloat16*>(&iv);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        dot = fmaf(static_cast<float>(wb[j]), static_cast<float>(ib[j]), dot);
      }
    }
    // XOR masks 4, 2, 1 stay strictly inside each 8-lane sub-group of Wave64.
    dot += __shfl_xor(dot, 4, 64);
    dot += __shfl_xor(dot, 2, 64);
    dot += __shfl_xor(dot, 1, 64);
    total = fmaf(s_w[k], dot, total);
  }
  if (lane8 == 0) {
    const float sh_s = shared_gate_scale[row];
    const float sh_v =
        static_cast<float>(shared_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)]);
    moe_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)] =
        hip_bfloat16(total + sh_s * sh_v);
  }
}

// Pure GPU counting-sort tile alignment for `M > 16` (100% HIP-Graph-safe, zero host sync).
// Uses Wave64 warp-shuffle prefix sum across all 256 experts (no serial thread-0 loop).
__global__ void dcu_qwen4_moe_align_tiles_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_pair_ids,
    int32_t* __restrict__ expert_ids_per_tile,
    int32_t* __restrict__ num_valid_tiles,
    int num_pairs) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  __shared__ int s_cnt[256];
  __shared__ int s_wave_tot[4];
  __shared__ int s_cursor[256];

  s_cnt[tid] = 0;
  __syncthreads();

  for (int p = tid; p < num_pairs; p += 256) {
    const int e = topk_ids[p];
    if (e >= 0 && e < 256) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  const int cnt = s_cnt[tid];
  const int nt = (cnt + 15) >> 4;
  int incl = nt;
  #pragma unroll
  for (int d = 1; d < 64; d <<= 1) {
    const int up = __shfl_up(incl, d, 64);
    if (lane >= d) incl += up;
  }
  if (lane == 63) {
    s_wave_tot[wave] = incl;
  }
  __syncthreads();

  int w_off = 0;
  if (wave > 0) w_off += s_wave_tot[0];
  if (wave > 1) w_off += s_wave_tot[1];
  if (wave > 2) w_off += s_wave_tot[2];
  const int t0 = w_off + incl - nt;
  if (tid == 255) {
    num_valid_tiles[0] = w_off + incl;
  }

  s_cursor[tid] = t0 * 16;
  for (int t = 0; t < nt; ++t) {
    expert_ids_per_tile[t0 + t] = tid;
  }
  const int base_pos = t0 * 16;
  for (int k = cnt; k < nt * 16; ++k) {
    sorted_pair_ids[base_pos + k] = -1;
  }
  __syncthreads();

  for (int p = tid; p < num_pairs; p += 256) {
    const int e = topk_ids[p];
    if (e >= 0 && e < 256) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      sorted_pair_ids[pos] = p;
    }
  }
}

// Tiled MoE FC1 + SwiGLU (`BM=16, BN=16, BK=32`): 16x weight reuse for prefill & M > 32!
__global__ void dcu_qwen4_moe_fc1_swiglu_tiled_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w_gate_up,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ expert_ids_per_tile,
    const int32_t* __restrict__ num_valid_tiles,
    hip_bfloat16* __restrict__ moe_inter,
    int inter_local) {
  const int tile_id = static_cast<int>(blockIdx.x);
  const int n_blk = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tile_id >= num_valid_tiles[0]) return;

  const int expert_id = expert_ids_per_tile[tile_id];
  const int n_base = n_blk * 16;
  const int tm = tid >> 4;  // 0..15
  const int tn = tid & 15;  // 0..15

  __shared__ int s_pair[16];
  __shared__ int s_tok[16];
  __shared__ float s_x[16][32];
  __shared__ float s_wg[16][32];
  __shared__ float s_wu[16][32];

  if (tid < 16) {
    const int p = sorted_pair_ids[tile_id * 16 + tid];
    s_pair[tid] = p;
    s_tok[tid] = (p >= 0) ? (p >> 3) : 0;
  }
  __syncthreads();

  const size_t exp_stride = static_cast<size_t>(2 * inter_local) * 2048u;
  const hip_bfloat16* wg_base =
      w_gate_up + static_cast<size_t>(expert_id) * exp_stride + static_cast<size_t>(n_base) * 2048u;
  const hip_bfloat16* wu_base = wg_base + static_cast<size_t>(inter_local) * 2048u;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  const int load_r = tid >> 4;        // 0..15
  const int load_c2 = (tid & 15) * 2; // 0..30 (2 elements per thread)

  for (int k0 = 0; k0 < 2048; k0 += 32) {
    const bool valid_r = (s_pair[load_r] >= 0);
    const hip_bfloat16* xr = x + static_cast<size_t>(s_tok[load_r]) * 2048u + k0;
    s_x[load_r][load_c2 + 0] = valid_r ? static_cast<float>(xr[load_c2 + 0]) : 0.0f;
    s_x[load_r][load_c2 + 1] = valid_r ? static_cast<float>(xr[load_c2 + 1]) : 0.0f;

    const hip_bfloat16* wgr = wg_base + static_cast<size_t>(load_r) * 2048u + k0;
    const hip_bfloat16* wur = wu_base + static_cast<size_t>(load_r) * 2048u + k0;
    s_wg[load_r][load_c2 + 0] = static_cast<float>(wgr[load_c2 + 0]);
    s_wg[load_r][load_c2 + 1] = static_cast<float>(wgr[load_c2 + 1]);
    s_wu[load_r][load_c2 + 0] = static_cast<float>(wur[load_c2 + 0]);
    s_wu[load_r][load_c2 + 1] = static_cast<float>(wur[load_c2 + 1]);
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      const float xv = s_x[tm][k];
      acc_g = fmaf(xv, s_wg[tn][k], acc_g);
      acc_u = fmaf(xv, s_wu[tn][k], acc_u);
    }
    __syncthreads();
  }

  const int pair = s_pair[tm];
  if (pair >= 0) {
    moe_inter[static_cast<size_t>(pair) * static_cast<size_t>(inter_local) +
              static_cast<size_t>(n_base + tn)] = hip_bfloat16(q4_silu(acc_g) * acc_u);
  }
}

// Tiled MoE FC2 (`BM=16, BN=32, BK=32`) -> writes weighted `pair_out [num_pairs, 2048]`.
__global__ void dcu_qwen4_moe_fc2_tiled_kernel(
    const hip_bfloat16* __restrict__ moe_inter,
    const hip_bfloat16* __restrict__ w_down,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ expert_ids_per_tile,
    const int32_t* __restrict__ num_valid_tiles,
    const hip_bfloat16* __restrict__ topk_weights,
    hip_bfloat16* __restrict__ pair_out,
    int inter_local) {
  const int tile_id = static_cast<int>(blockIdx.x);
  const int n_blk = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tile_id >= num_valid_tiles[0]) return;

  const int expert_id = expert_ids_per_tile[tile_id];
  const int n_base = n_blk * 32;
  const int tm = tid >> 4;  // 0..15
  const int tn = tid & 15;  // 0..15 (computes cols tn and tn+16)

  __shared__ int s_pair[16];
  __shared__ float s_w[16];
  __shared__ float s_in[16][32];
  __shared__ float s_wd[32][32];

  if (tid < 16) {
    const int p = sorted_pair_ids[tile_id * 16 + tid];
    s_pair[tid] = p;
    s_w[tid] = (p >= 0) ? static_cast<float>(topk_weights[p]) : 0.0f;
  }
  __syncthreads();

  const size_t exp_stride = 2048u * static_cast<size_t>(inter_local);
  const hip_bfloat16* wd_base =
      w_down + static_cast<size_t>(expert_id) * exp_stride +
      static_cast<size_t>(n_base) * static_cast<size_t>(inter_local);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  const int load_r16 = tid >> 4;
  const int load_c2 = (tid & 15) * 2;
  const int wd_r = tid >> 3;         // 0..31
  const int wd_c4 = (tid & 7) * 4;   // 0..28

  for (int k0 = 0; k0 < inter_local; k0 += 32) {
    const int p = s_pair[load_r16];
    if (p >= 0) {
      const hip_bfloat16* ir =
          moe_inter + static_cast<size_t>(p) * static_cast<size_t>(inter_local) + k0;
      s_in[load_r16][load_c2 + 0] = static_cast<float>(ir[load_c2 + 0]);
      s_in[load_r16][load_c2 + 1] = static_cast<float>(ir[load_c2 + 1]);
    } else {
      s_in[load_r16][load_c2 + 0] = 0.0f;
      s_in[load_r16][load_c2 + 1] = 0.0f;
    }
    const hip_bfloat16* wr = wd_base + static_cast<size_t>(wd_r) * static_cast<size_t>(inter_local) + k0;
    s_wd[wd_r][wd_c4 + 0] = static_cast<float>(wr[wd_c4 + 0]);
    s_wd[wd_r][wd_c4 + 1] = static_cast<float>(wr[wd_c4 + 1]);
    s_wd[wd_r][wd_c4 + 2] = static_cast<float>(wr[wd_c4 + 2]);
    s_wd[wd_r][wd_c4 + 3] = static_cast<float>(wr[wd_c4 + 3]);
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      const float iv = s_in[tm][k];
      acc0 = fmaf(iv, s_wd[tn][k], acc0);
      acc1 = fmaf(iv, s_wd[tn + 16][k], acc1);
    }
    __syncthreads();
  }

  const int pair = s_pair[tm];
  if (pair >= 0) {
    const float w = s_w[tm];
    hip_bfloat16* dst = pair_out + static_cast<size_t>(pair) * 2048u + n_base;
    dst[tn] = hip_bfloat16(acc0 * w);
    dst[tn + 16] = hip_bfloat16(acc1 * w);
  }
}

__global__ void dcu_qwen4_moe_combine_top8_shared_kernel(
    const hip_bfloat16* __restrict__ pair_out,
    const hip_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ moe_out,
    int num_rows,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int col_blk = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= num_rows || col_blk >= 4 || lane >= 64) return;

  const int vec_idx = col_blk * 64 + lane;
  uint4* dst4 = reinterpret_cast<uint4*>(moe_out + static_cast<size_t>(row) * 2048u);
  if (row >= num_active_rows) {
    dst4[vec_idx] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint4* p4 = reinterpret_cast<const uint4*>(pair_out + static_cast<size_t>(row * 8) * 2048u);
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4 pv = p4[k * 256 + vec_idx];
    const hip_bfloat16* pb = reinterpret_cast<const hip_bfloat16*>(&pv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] += static_cast<float>(pb[j]);
    }
  }
  const float sh_scale = shared_gate_scale[row];
  const uint4 sv = reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(row) * 2048u)[vec_idx];
  const hip_bfloat16* sb = reinterpret_cast<const hip_bfloat16*>(&sv);
  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(acc[j] + sh_scale * static_cast<float>(sb[j]));
  }
  dst4[vec_idx] = ov;
}

// ============================================================================
// 5. Matrix-Core BMM Grouped MoE Support (`M > 16`, 100% exact with overflow)
//    Routes active pairs into `[256, cap, 2048]` for 301.6-TFLOPS hipblasLt BMM,
//    while routing any skewed `pos >= cap` overflow pairs through Wave64 GEMV.
// ============================================================================

__global__ void dcu_qwen4_moe_bmm_assign_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ overflow_pairs,
    int32_t* __restrict__ overflow_count,
    int num_pairs,
    int cap) {
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ int s_cursor[256];
  __shared__ int s_ovf;
  s_cursor[tid] = 0;
  if (tid == 0) s_ovf = 0;
  __syncthreads();

  for (int p = tid; p < num_pairs; p += 256) {
    const int e = topk_ids[p];
    if (e >= 0 && e < 256) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      if (pos < cap) {
        pair_slot[p] = e * cap + pos;
      } else {
        pair_slot[p] = -1;
        const int oi = atomicAdd(&s_ovf, 1);
        overflow_pairs[oi] = p;
      }
    } else {
      pair_slot[p] = -2;
    }
  }
  __syncthreads();
  if (tid == 0) {
    overflow_count[0] = s_ovf;
  }
}

__global__ void dcu_qwen4_moe_bmm_scatter_x_kernel(
    const hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ pair_slot,
    hip_bfloat16* __restrict__ x_pad,
    int num_pairs) {
  const int pair = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (pair >= num_pairs || tid >= 256) return;
  const int slot = pair_slot[pair];
  if (slot < 0) return;
  const int tok = pair >> 3;
  const uint4* src4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * 2048u);
  uint4* dst4 = reinterpret_cast<uint4*>(x_pad + static_cast<size_t>(slot) * 2048u);
  dst4[tid] = src4[tid];
}

__global__ void dcu_qwen4_moe_bmm_swiglu_kernel(
    const hip_bfloat16* __restrict__ gu_pad,
    hip_bfloat16* __restrict__ inter_pad,
    int total_slots,
    int inter_local) {
  const int slot = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(threadIdx.x);
  if (slot >= total_slots || c >= inter_local) return;
  const hip_bfloat16* row = gu_pad + static_cast<size_t>(slot) * static_cast<size_t>(2 * inter_local);
  const float g = static_cast<float>(row[c]);
  const float u = static_cast<float>(row[inter_local + c]);
  inter_pad[static_cast<size_t>(slot) * static_cast<size_t>(inter_local) + static_cast<size_t>(c)] =
      hip_bfloat16(q4_silu(g) * u);
}

// Vectorized 128-bit uint4 SwiGLU for inter_local == 64 (TP=8): 32 slots/block, 8 threads/slot.
// 9.20x faster than scalar bmm_swiglu on BW1000_H 16K prefill (16.5ms -> 1.8ms across 40 layers).
__global__ void dcu_qwen4_moe_bmm_swiglu_u4_k64_kernel(
    const hip_bfloat16* __restrict__ gu_pad,
    hip_bfloat16* __restrict__ inter_pad,
    int total_slots) {
  const int tid = static_cast<int>(threadIdx.x);
  const int slot = static_cast<int>(blockIdx.x) * 32 + (tid >> 3);
  const int c8 = tid & 7;
  if (slot >= total_slots) return;
  const hip_bfloat16* row = gu_pad + static_cast<size_t>(slot) * 128u;
  const uint4 gv = reinterpret_cast<const uint4*>(row)[c8];
  const uint4 uv = reinterpret_cast<const uint4*>(row + 64u)[c8];
  const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&gv);
  const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&uv);
  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(q4_silu(static_cast<float>(gb[j])) * static_cast<float>(ub[j]));
  }
  reinterpret_cast<uint4*>(inter_pad + static_cast<size_t>(slot) * 64u)[c8] = ov;
}

// Vectorized 128-bit uint4 SwiGLU for inter_local == 128 (TP=4): 16 slots/block, 16 threads/slot.
__global__ void dcu_qwen4_moe_bmm_swiglu_u4_k128_kernel(
    const hip_bfloat16* __restrict__ gu_pad,
    hip_bfloat16* __restrict__ inter_pad,
    int total_slots) {
  const int tid = static_cast<int>(threadIdx.x);
  const int slot = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
  const int c16 = tid & 15;
  if (slot >= total_slots) return;
  const hip_bfloat16* row = gu_pad + static_cast<size_t>(slot) * 256u;
  const uint4 gv = reinterpret_cast<const uint4*>(row)[c16];
  const uint4 uv = reinterpret_cast<const uint4*>(row + 128u)[c16];
  const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&gv);
  const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&uv);
  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(q4_silu(static_cast<float>(gb[j])) * static_cast<float>(ub[j]));
  }
  reinterpret_cast<uint4*>(inter_pad + static_cast<size_t>(slot) * 128u)[c16] = ov;
}

__global__ void dcu_qwen4_moe_bmm_overflow_fc1_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w_gate_up,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ overflow_pairs,
    const int32_t* __restrict__ overflow_count,
    hip_bfloat16* __restrict__ moe_inter,
    int inter_local) {
  const int ovf = overflow_count[0];
  if (ovf <= 0) return;
  const int n_blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int n = n_blk * 4 + wave_id;
  if (n >= inter_local) return;
  const size_t exp_stride = static_cast<size_t>(2 * inter_local) * 2048u;

  for (int oi = static_cast<int>(blockIdx.y); oi < ovf; oi += static_cast<int>(gridDim.y)) {
    const int pair = overflow_pairs[oi];
    const int expert_id = topk_ids[pair];
    const int tok = pair >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * 2048u);
    const uint4* wg4 = reinterpret_cast<const uint4*>(
        w_gate_up + static_cast<size_t>(expert_id) * exp_stride + static_cast<size_t>(n) * 2048u);
    const uint4* wu4 = reinterpret_cast<const uint4*>(
        w_gate_up + static_cast<size_t>(expert_id) * exp_stride +
        static_cast<size_t>(inter_local + n) * 2048u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 64 + lane;
      const uint4 xv = x4[idx];
      const uint4 gv = wg4[idx];
      const uint4 uv = wu4[idx];
      const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
      const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&gv);
      const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&uv);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float xf = static_cast<float>(xb[j]);
        acc_g = fmaf(xf, static_cast<float>(gb[j]), acc_g);
        acc_u = fmaf(xf, static_cast<float>(ub[j]), acc_u);
      }
    }
    const float g_sum = q4_wave64_sum(acc_g);
    const float u_sum = q4_wave64_sum(acc_u);
    if (lane == 0) {
      moe_inter[static_cast<size_t>(pair) * static_cast<size_t>(inter_local) +
                static_cast<size_t>(n)] = hip_bfloat16(q4_silu(g_sum) * u_sum);
    }
  }
}

__global__ void dcu_qwen4_moe_bmm_overflow_fc2_kernel(
    const hip_bfloat16* __restrict__ moe_inter,
    const hip_bfloat16* __restrict__ w_down,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ overflow_pairs,
    const int32_t* __restrict__ overflow_count,
    hip_bfloat16* __restrict__ pair_out,
    int inter_local) {
  const int ovf = overflow_count[0];
  if (ovf <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const size_t exp_stride = 2048u * static_cast<size_t>(inter_local);

  for (int oi = static_cast<int>(blockIdx.y); oi < ovf; oi += static_cast<int>(gridDim.y)) {
    const int pair = overflow_pairs[oi];
    const int eid = topk_ids[pair];
    const hip_bfloat16* inter_row =
        moe_inter + static_cast<size_t>(pair) * static_cast<size_t>(inter_local);
    const hip_bfloat16* wd_e = w_down + static_cast<size_t>(eid) * exp_stride;
    hip_bfloat16* po_row = pair_out + static_cast<size_t>(pair) * 2048u;
    for (int h_blk = static_cast<int>(blockIdx.x); h_blk < 512;
         h_blk += static_cast<int>(gridDim.x)) {
      const int h = h_blk * 4 + wave_id;
      const hip_bfloat16* wd = wd_e + static_cast<size_t>(h) * static_cast<size_t>(inter_local);
      float dot = 0.0f;
      for (int c = lane; c < inter_local; c += 64) {
        dot = fmaf(static_cast<float>(wd[c]), static_cast<float>(inter_row[c]), dot);
      }
      dot = q4_wave64_sum(dot);
      if (lane == 0) {
        po_row[h] = hip_bfloat16(dot);
      }
    }
  }
}

__global__ void dcu_qwen4_moe_bmm_gather_combine_kernel(
    const hip_bfloat16* __restrict__ dn_pad,
    const hip_bfloat16* __restrict__ pair_out,
    const int32_t* __restrict__ pair_slot,
    const hip_bfloat16* __restrict__ topk_weights,
    const hip_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ moe_out,
    int num_rows,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int col_blk = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= num_rows || col_blk >= 4 || lane >= 64) return;

  const int vec_idx = col_blk * 64 + lane;
  uint4* dst4 = reinterpret_cast<uint4*>(moe_out + static_cast<size_t>(row) * 2048u);
  if (row >= num_active_rows) {
    dst4[vec_idx] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int p = row * 8 + k;
    const int slot = pair_slot[p];
    if (slot == -2) continue;
    const float w = static_cast<float>(topk_weights[p]);
    const uint4 pv = (slot >= 0)
        ? reinterpret_cast<const uint4*>(dn_pad + static_cast<size_t>(slot) * 2048u)[vec_idx]
        : reinterpret_cast<const uint4*>(pair_out + static_cast<size_t>(p) * 2048u)[vec_idx];
    const hip_bfloat16* pb = reinterpret_cast<const hip_bfloat16*>(&pv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = fmaf(w, static_cast<float>(pb[j]), acc[j]);
    }
  }
  const float sh_scale = shared_gate_scale[row];
  const uint4 sv =
      reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(row) * 2048u)[vec_idx];
  const hip_bfloat16* sb = reinterpret_cast<const hip_bfloat16*>(&sv);
  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(acc[j] + sh_scale * static_cast<float>(sb[j]));
  }
  dst4[vec_idx] = ov;
}

// Fused M == 1 mHC down-projection [260/256, 8192] + silu(bf16(d * 0.25)) + inj split.
// Uses 2 waves/block (130 blocks > 80 CUs) and 2x-unrolled uint4 loads to saturate BW1000_H HBM.
__global__ void dcu_qwen4_hc_down_silu_gemv_m1_kernel(
    const hip_bfloat16* __restrict__ h_norm,
    const hip_bfloat16* __restrict__ w_down_inj,
    hip_bfloat16* __restrict__ low_out,
    hip_bfloat16* __restrict__ inj_out,
    int out_rows,
    int has_inject) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int n = static_cast<int>(blockIdx.x) * 2 + wave_id;
  if (n >= out_rows) return;

  const uint4* x4 = reinterpret_cast<const uint4*>(h_norm);
  const uint4* w4 = reinterpret_cast<const uint4*>(w_down_inj + static_cast<size_t>(n) * 8192u);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  // 8192 BF16 = 1024 uint4 = 16 iterations across 64 lanes, unrolled 2x to hide HBM latency.
  #pragma unroll
  for (int it = 0; it < 16; it += 2) {
    const uint4 xv0 = x4[it * 64 + lane];
    const uint4 wv0 = w4[it * 64 + lane];
    const uint4 xv1 = x4[(it + 1) * 64 + lane];
    const uint4 wv1 = w4[(it + 1) * 64 + lane];
    const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&xv0);
    const hip_bfloat16* wb0 = reinterpret_cast<const hip_bfloat16*>(&wv0);
    const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&xv1);
    const hip_bfloat16* wb1 = reinterpret_cast<const hip_bfloat16*>(&wv1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc0 = fmaf(static_cast<float>(xb0[j]), static_cast<float>(wb0[j]), acc0);
      acc1 = fmaf(static_cast<float>(xb1[j]), static_cast<float>(wb1[j]), acc1);
    }
  }
  const float sum = q4_wave64_sum(acc0 + acc1);
  if (lane == 0) {
    const float d_bf = q4_round_bf16(sum);
    if (n < 256) {
      const float scaled = q4_round_bf16(d_bf * 0.25f);
      low_out[n] = hip_bfloat16(q4_silu(scaled));
    } else if (has_inject && n < 260) {
      inj_out[n - 256] = hip_bfloat16(d_bf);
    }
  }
}

// Fused M == 1 mHC up-projection [8192, 256] + sigmoid gate * h_norm + 4-branch mean.
// Uses 32-lane half-waves with 128-bit uint4 loads (32 * 8 BF16 = 256) across 8 columns/block
// (256 blocks total) so low[256] stays in 8 FP32 registers and w_up achieves full 128B coalescing.
__global__ void dcu_qwen4_hc_up_gate_mean_gemv_m1_kernel(
    const hip_bfloat16* __restrict__ low,
    const hip_bfloat16* __restrict__ w_up,
    const hip_bfloat16* __restrict__ h_norm,
    hip_bfloat16* __restrict__ mixed_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int half_wave = tid >> 5;  // 0..7 (8 sub-waves of 32 lanes per 256-thread block)
  const int lane32 = tid & 31;     // 0..31 -> 32 * 8 BF16 = 256 BF16
  const int c = static_cast<int>(blockIdx.x) * 8 + half_wave;
  if (c >= 2048) return;

  const uint4 lv = reinterpret_cast<const uint4*>(low)[lane32];
  const hip_bfloat16* lb = reinterpret_cast<const hip_bfloat16*>(&lv);
  float lf[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) lf[j] = static_cast<float>(lb[j]);

  float acc_mix = 0.0f;
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int row_idx = b * 2048 + c;
    const uint4 wv = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(row_idx) * 256u)[lane32];
    const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      dot = fmaf(lf[j], static_cast<float>(wb[j]), dot);
    }
    dot += __shfl_xor(dot, 16, 32);
    dot += __shfl_xor(dot, 8, 32);
    dot += __shfl_xor(dot, 4, 32);
    dot += __shfl_xor(dot, 2, 32);
    dot += __shfl_xor(dot, 1, 32);
    if (lane32 == 0) {
      const float u_bf = q4_round_bf16(dot);
      const float gate = q4_round_bf16(q4_sigmoid(u_bf));
      const float h = static_cast<float>(h_norm[row_idx]);
      acc_mix += q4_round_bf16(gate * h);
    }
  }
  if (lane32 == 0) {
    mixed_out[c] = hip_bfloat16(acc_mix * 0.25f);
  }
}

typedef short q4_shortx4 __attribute__((ext_vector_type(4)));
typedef float q4_floatx4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ q4_floatx4 q4_mmac_bf16_16x16x16(
    q4_shortx4 a, q4_shortx4 b, q4_floatx4 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx928__))
  return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

__device__ __forceinline__ void q4_lds_store_u4_as_u2(hip_bfloat16* dst, uint4 v) {
  // Stride-68 BF16 LDS rows are 136 bytes apart (8B aligned, not 16B aligned on odd rows);
  // keep 128-bit coalesced global uint4 loads and emit two strictly 8B-aligned uint2 LDS stores.
  uint2* p = reinterpret_cast<uint2*>(dst);
  p[0] = make_uint2(v.x, v.y);
  p[1] = make_uint2(v.z, v.w);
}

// 128B-coalesced LDS-staged native gfx936 MMAC Ragged Active-Expert MoE FC1 + SwiGLU.
// Processes only active expert tiles (zero empty experts, zero overflow, 100% HIPGraph-safe).
// Stride-68 LDS eliminates 16-way bank conflicts on uint2 MMAC fragment loads; per-expert
// K-phase & N-block swizzling prevents power-of-2 expert-stride HBM channel camping.
__global__ void dcu_qwen4_moe_fc1_swiglu_mmac_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w_gate_up,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ expert_ids_per_tile,
    const int32_t* __restrict__ num_valid_tiles,
    hip_bfloat16* __restrict__ moe_inter,
    int inter_local) {
  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= num_valid_tiles[0]) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int eid = expert_ids_per_tile[tile_id];
  const int n_blocks = inter_local >> 6;
  const int n_blk_idx =
      (n_blocks > 1) ? ((static_cast<int>(blockIdx.y) + eid) % n_blocks) : 0;
  const int n_base_blk = n_blk_idx * 64;

  __shared__ int s_pair[16];
  __shared__ int s_tok[16];
  alignas(16) __shared__ hip_bfloat16 s_x[16][68];
  alignas(16) __shared__ hip_bfloat16 s_wg[64][68];
  alignas(16) __shared__ hip_bfloat16 s_wu[64][68];

  if (tid < 16) {
    const int p = sorted_pair_ids[tile_id * 16 + tid];
    s_pair[tid] = p;
    s_tok[tid] = (p >= 0) ? (p >> 3) : -1;
  }
  __syncthreads();

  const size_t exp_stride = static_cast<size_t>(2 * inter_local) * 2048u;
  const hip_bfloat16* wg_base =
      w_gate_up + static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(n_base_blk) * 2048u;
  const hip_bfloat16* wu_base = wg_base + static_cast<size_t>(inter_local) * 2048u;
  const int r_ld = tid >> 3;
  const int c8 = tid & 7;

  q4_floatx4 acc_g = {0.f, 0.f, 0.f, 0.f};
  q4_floatx4 acc_u = {0.f, 0.f, 0.f, 0.f};

  // Per-expert N-block swizzle (`n_blk_idx`) spreads concurrent CUs across HBM channels while
  // preserving exact K=0..2048 accumulation order (bit-identical to unswizzled Phase-4 MMAC).
  const int tok_ld = (r_ld < 16) ? s_tok[r_ld] : -1;
  uint4 nx_v = (tok_ld >= 0)
      ? reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok_ld) * 2048u)[c8]
      : make_uint4(0u, 0u, 0u, 0u);
  uint4 ng0_v = reinterpret_cast<const uint4*>(wg_base + static_cast<size_t>(r_ld) * 2048u)[c8];
  uint4 ng1_v = reinterpret_cast<const uint4*>(wg_base + static_cast<size_t>(r_ld + 32) * 2048u)[c8];
  uint4 nu0_v = reinterpret_cast<const uint4*>(wu_base + static_cast<size_t>(r_ld) * 2048u)[c8];
  uint4 nu1_v = reinterpret_cast<const uint4*>(wu_base + static_cast<size_t>(r_ld + 32) * 2048u)[c8];
  if (r_ld < 16) q4_lds_store_u4_as_u2(&s_x[r_ld][c8 * 8], nx_v);
  q4_lds_store_u4_as_u2(&s_wg[r_ld][c8 * 8], ng0_v);
  q4_lds_store_u4_as_u2(&s_wg[r_ld + 32][c8 * 8], ng1_v);
  q4_lds_store_u4_as_u2(&s_wu[r_ld][c8 * 8], nu0_v);
  q4_lds_store_u4_as_u2(&s_wu[r_ld + 32][c8 * 8], nu1_v);
  __syncthreads();

  for (int k0 = 0; k0 < 2048; k0 += 64) {
    const int k_next = k0 + 64;
    const bool has_next = (k_next < 2048);
    if (has_next) {
      if (tok_ld >= 0) {
        nx_v = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok_ld) * 2048u + k_next)[c8];
      }
      ng0_v =
          reinterpret_cast<const uint4*>(wg_base + static_cast<size_t>(r_ld) * 2048u + k_next)[c8];
      ng1_v = reinterpret_cast<const uint4*>(
          wg_base + static_cast<size_t>(r_ld + 32) * 2048u + k_next)[c8];
      nu0_v =
          reinterpret_cast<const uint4*>(wu_base + static_cast<size_t>(r_ld) * 2048u + k_next)[c8];
      nu1_v = reinterpret_cast<const uint4*>(
          wu_base + static_cast<size_t>(r_ld + 32) * 2048u + k_next)[c8];
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint2 av = *reinterpret_cast<const uint2*>(&s_x[lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
      const uint2 gv =
          *reinterpret_cast<const uint2*>(&s_wg[wave_id * 16 + lane_r][ks * 16 + lane_g * 4]);
      const uint2 uv =
          *reinterpret_cast<const uint2*>(&s_wu[wave_id * 16 + lane_r][ks * 16 + lane_g * 4]);
      acc_g = q4_mmac_bf16_16x16x16(
          a_reg, *reinterpret_cast<const q4_shortx4*>(&gv), acc_g);
      acc_u = q4_mmac_bf16_16x16x16(
          a_reg, *reinterpret_cast<const q4_shortx4*>(&uv), acc_u);
    }

    if (has_next) {
      __syncthreads();
      if (r_ld < 16) q4_lds_store_u4_as_u2(&s_x[r_ld][c8 * 8], nx_v);
      q4_lds_store_u4_as_u2(&s_wg[r_ld][c8 * 8], ng0_v);
      q4_lds_store_u4_as_u2(&s_wg[r_ld + 32][c8 * 8], ng1_v);
      q4_lds_store_u4_as_u2(&s_wu[r_ld][c8 * 8], nu0_v);
      q4_lds_store_u4_as_u2(&s_wu[r_ld + 32][c8 * 8], nu1_v);
      __syncthreads();
    }
  }

  const int pair_r = s_pair[lane_r];
  if (pair_r >= 0) {
    hip_bfloat16* dst = moe_inter + static_cast<size_t>(pair_r) * static_cast<size_t>(inter_local) +
                        n_base_blk + wave_id * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[lane_g + i * 4] = hip_bfloat16(q4_silu(acc_g[i]) * acc_u[i]);
    }
  }
}

// 128B-coalesced LDS-staged native gfx936 MMAC Ragged Active-Expert MoE FC2 (256 cols/block).
// Swizzles H-groups across experts/tiles to eliminate 256/512 KiB power-of-2 HBM channel
// camping, halves empty-tile block launches, and software-pipelines 2x128-col N-slices.
__global__ void dcu_qwen4_moe_fc2_mmac_kernel(
    const hip_bfloat16* __restrict__ moe_inter,
    const hip_bfloat16* __restrict__ w_down,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ expert_ids_per_tile,
    const int32_t* __restrict__ num_valid_tiles,
    hip_bfloat16* __restrict__ pair_out,
    int inter_local) {
  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= num_valid_tiles[0]) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int eid = expert_ids_per_tile[tile_id];
  // Per-expert H-group swizzle stays invariant to tile_id so multi-K k_phase is bitwise deterministic.
  const int h_group = (static_cast<int>(blockIdx.y) + eid * 3) & 7;
  const int h_base = h_group * 256;

  __shared__ int s_pair[16];
  alignas(16) __shared__ hip_bfloat16 s_a[16][68];
  alignas(16) __shared__ hip_bfloat16 s_w[128][68];

  if (tid < 16) s_pair[tid] = sorted_pair_ids[tile_id * 16 + tid];
  __syncthreads();

  const size_t exp_stride = 2048u * static_cast<size_t>(inter_local);
  const hip_bfloat16* wd_exp = w_down + static_cast<size_t>(eid) * exp_stride;
  const int r_ld = tid >> 3;
  const int c8 = tid & 7;
  const int pair_ld = (r_ld < 16) ? s_pair[r_ld] : -1;
  const int pair_r = s_pair[lane_r];
  const int k_tiles = inter_local >> 6;

  if (k_tiles == 1) {
    // Fast path for TP8 (inter_local == 64): load s_a ONCE and pipeline 2x128-col N-slices.
    if (r_ld < 16) {
      q4_lds_store_u4_as_u2(
          &s_a[r_ld][c8 * 8],
          (pair_ld >= 0)
              ? reinterpret_cast<const uint4*>(moe_inter + static_cast<size_t>(pair_ld) * 64u)[c8]
              : make_uint4(0u, 0u, 0u, 0u));
    }
    const hip_bfloat16* wd0 = wd_exp + static_cast<size_t>(h_base) * 64u;
    const hip_bfloat16* wd1 = wd0 + 128u * 64u;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int row = r_ld + t * 32;
      q4_lds_store_u4_as_u2(
          &s_w[row][c8 * 8],
          reinterpret_cast<const uint4*>(wd0 + static_cast<size_t>(row) * 64u)[c8]);
    }
    __syncthreads();

    // Prefetch second 128-col slice into VGPRs while MMAC runs on the first 128-col slice.
    uint4 nw[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int row = r_ld + t * 32;
      nw[t] = reinterpret_cast<const uint4*>(wd1 + static_cast<size_t>(row) * 64u)[c8];
    }

    q4_floatx4 acc0 = {0.f, 0.f, 0.f, 0.f};
    q4_floatx4 acc1 = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint2 av = *reinterpret_cast<const uint2*>(&s_a[lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
      const uint2 b0 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + lane_r][ks * 16 + lane_g * 4]);
      const uint2 b1 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + 16 + lane_r][ks * 16 + lane_g * 4]);
      acc0 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b0), acc0);
      acc1 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b1), acc1);
    }
    if (pair_r >= 0) {
      hip_bfloat16* dst = pair_out + static_cast<size_t>(pair_r) * 2048u + h_base + wave_id * 32;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst[lane_g + i * 4] = hip_bfloat16(acc0[i]);
        dst[16 + lane_g + i * 4] = hip_bfloat16(acc1[i]);
      }
    }

    __syncthreads();
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      q4_lds_store_u4_as_u2(&s_w[r_ld + t * 32][c8 * 8], nw[t]);
    }
    __syncthreads();

    acc0 = {0.f, 0.f, 0.f, 0.f};
    acc1 = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint2 av = *reinterpret_cast<const uint2*>(&s_a[lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
      const uint2 b0 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + lane_r][ks * 16 + lane_g * 4]);
      const uint2 b1 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + 16 + lane_r][ks * 16 + lane_g * 4]);
      acc0 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b0), acc0);
      acc1 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b1), acc1);
    }
    if (pair_r >= 0) {
      hip_bfloat16* dst =
          pair_out + static_cast<size_t>(pair_r) * 2048u + h_base + 128 + wave_id * 32;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst[lane_g + i * 4] = hip_bfloat16(acc0[i]);
        dst[16 + lane_g + i * 4] = hip_bfloat16(acc1[i]);
      }
    }
    return;
  }

  // Multi-K path (TP4 inter_local == 128, TP2 == 256, TP1 == 512):
  // H-group swizzle + software-pipelined prefetch across K=0..inter_local (exact K order).
  for (int h_sub = 0; h_sub < 2; ++h_sub) {
    const int h_blk = h_base + h_sub * 128;
    const hip_bfloat16* wd_base =
        wd_exp + static_cast<size_t>(h_blk) * static_cast<size_t>(inter_local);
    if (h_sub > 0) __syncthreads();
    if (r_ld < 16) {
      q4_lds_store_u4_as_u2(
          &s_a[r_ld][c8 * 8],
          (pair_ld >= 0)
              ? reinterpret_cast<const uint4*>(
                    moe_inter + static_cast<size_t>(pair_ld) * static_cast<size_t>(inter_local))[c8]
              : make_uint4(0u, 0u, 0u, 0u));
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int row = r_ld + t * 32;
      q4_lds_store_u4_as_u2(
          &s_w[row][c8 * 8],
          reinterpret_cast<const uint4*>(
              wd_base + static_cast<size_t>(row) * static_cast<size_t>(inter_local))[c8]);
    }
    __syncthreads();

    q4_floatx4 acc0 = {0.f, 0.f, 0.f, 0.f};
    q4_floatx4 acc1 = {0.f, 0.f, 0.f, 0.f};
    for (int k_step = 0; k_step < k_tiles; ++k_step) {
      const bool has_next = (k_step + 1 < k_tiles);
      uint4 na_v = make_uint4(0u, 0u, 0u, 0u);
      uint4 nw_v[4];
      if (has_next) {
        const int k_next = (k_step + 1) * 64;
        if (r_ld < 16 && pair_ld >= 0) {
          na_v = reinterpret_cast<const uint4*>(
              moe_inter + static_cast<size_t>(pair_ld) * static_cast<size_t>(inter_local) +
              k_next)[c8];
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int row = r_ld + t * 32;
          nw_v[t] = reinterpret_cast<const uint4*>(
              wd_base + static_cast<size_t>(row) * static_cast<size_t>(inter_local) + k_next)[c8];
        }
      }

      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint2 av = *reinterpret_cast<const uint2*>(&s_a[lane_r][ks * 16 + lane_g * 4]);
        const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
        const uint2 b0 =
            *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + lane_r][ks * 16 + lane_g * 4]);
        const uint2 b1 =
            *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + 16 + lane_r][ks * 16 + lane_g * 4]);
        acc0 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b0), acc0);
        acc1 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b1), acc1);
      }

      if (has_next) {
        __syncthreads();
        if (r_ld < 16) q4_lds_store_u4_as_u2(&s_a[r_ld][c8 * 8], na_v);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          q4_lds_store_u4_as_u2(&s_w[r_ld + t * 32][c8 * 8], nw_v[t]);
        }
        __syncthreads();
      }
    }

    if (pair_r >= 0) {
      hip_bfloat16* dst = pair_out + static_cast<size_t>(pair_r) * 2048u + h_blk + wave_id * 32;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst[lane_g + i * 4] = hip_bfloat16(acc0[i]);
        dst[16 + lane_g + i * 4] = hip_bfloat16(acc1[i]);
      }
    }
  }
}

// Every signed int8_t (-128..127) has exact 8-bit significand => lower 16 bits of IEEE-754 FP32 are 0.
__device__ __forceinline__ uint32_t q4_pack_i8x2_to_bf16x2(int8_t b0, int8_t b1) {
  const uint32_t u0 = __float_as_uint(static_cast<float>(b0)) >> 16;
  const uint32_t u1 = __float_as_uint(static_cast<float>(b1)) & 0xFFFF0000u;
  return u0 | u1;
}

__device__ __forceinline__ void q4_lds_store_i8_u2_as_bf16_u2(hip_bfloat16* dst, uint2 v) {
  const int8_t* b = reinterpret_cast<const int8_t*>(&v);
  uint2* p = reinterpret_cast<uint2*>(dst);
  p[0] = make_uint2(q4_pack_i8x2_to_bf16x2(b[0], b[1]), q4_pack_i8x2_to_bf16x2(b[2], b[3]));
  p[1] = make_uint2(q4_pack_i8x2_to_bf16x2(b[4], b[5]), q4_pack_i8x2_to_bf16x2(b[6], b[7]));
}

// W8A16 Decode MoE FC1 + SwiGLU (`M <= 16`): 2x lower HBM traffic via int8 weights + per-row scale.
__global__ void dcu_qwen4_moe_fc1_swiglu_decode_w8a16_kernel(
    const hip_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_gate_up_i8,
    const float* __restrict__ w_gate_up_scale,
    const int32_t* __restrict__ topk_ids,
    hip_bfloat16* __restrict__ moe_inter,
    int inter_local,
    int num_pairs) {
  const int n_blk = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (pair >= num_pairs) return;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int n = n_blk * 4 + wave_id;
  if (n >= inter_local) return;

  const int expert_id = topk_ids[pair];
  if (expert_id < 0 || expert_id >= 256) {
    if (lane == 0) {
      moe_inter[static_cast<size_t>(pair) * static_cast<size_t>(inter_local) +
                static_cast<size_t>(n)] = hip_bfloat16(0.0f);
    }
    return;
  }

  const int tok = pair >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * 2048u);
  const size_t exp_stride = static_cast<size_t>(2 * inter_local) * 2048u;
  const uint2* wg2 = reinterpret_cast<const uint2*>(
      w_gate_up_i8 + static_cast<size_t>(expert_id) * exp_stride + static_cast<size_t>(n) * 2048u);
  const uint2* wu2 = reinterpret_cast<const uint2*>(
      w_gate_up_i8 + static_cast<size_t>(expert_id) * exp_stride +
      static_cast<size_t>(inter_local + n) * 2048u);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 64 + lane;
    const uint4 xv = x4[idx];
    const uint2 gv = wg2[idx];
    const uint2 uv = wu2[idx];
    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
    const int8_t* gb = reinterpret_cast<const int8_t*>(&gv);
    const int8_t* ub = reinterpret_cast<const int8_t*>(&uv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float xf = static_cast<float>(xb[j]);
      acc_g = fmaf(xf, static_cast<float>(gb[j]), acc_g);
      acc_u = fmaf(xf, static_cast<float>(ub[j]), acc_u);
    }
  }
  const float g_scale =
      w_gate_up_scale[static_cast<size_t>(expert_id) * static_cast<size_t>(2 * inter_local) + n];
  const float u_scale = w_gate_up_scale
      [static_cast<size_t>(expert_id) * static_cast<size_t>(2 * inter_local) + inter_local + n];
  const float g_sum = q4_wave64_sum(acc_g) * g_scale;
  const float u_sum = q4_wave64_sum(acc_u) * u_scale;
  if (lane == 0) {
    moe_inter[static_cast<size_t>(pair) * static_cast<size_t>(inter_local) +
              static_cast<size_t>(n)] = hip_bfloat16(q4_silu(g_sum) * u_sum);
  }
}

// W8A16 Decode MoE FC2 + Top-8 combine (`inter_local % 64 == 0`, `M <= 16`).
__global__ void dcu_qwen4_moe_fc2_combine_u4_decode_w8a16_kernel(
    const hip_bfloat16* __restrict__ moe_inter,
    const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ w_down_scale,
    const int32_t* __restrict__ topk_ids,
    const hip_bfloat16* __restrict__ topk_weights,
    const hip_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows) {
  const int h_blk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows) return;

  const int sw = tid >> 3;
  const int lane8 = tid & 7;
  const int h = h_blk * 16 + sw;
  if (row >= num_active_rows) {
    if (lane8 == 0 && h < 2048) {
      moe_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)] = hip_bfloat16(0.0f);
    }
    return;
  }

  __shared__ int s_eid[8];
  __shared__ float s_w[8];
  alignas(16) __shared__ hip_bfloat16 s_inter[8 * 512];

  if (tid < 8) {
    const int pair = row * 8 + tid;
    s_eid[tid] = topk_ids[pair];
    s_w[tid] = static_cast<float>(topk_weights[pair]);
  }
  const int total_u4 = (8 * inter_local) >> 3;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(
      moe_inter + static_cast<size_t>(row * 8) * static_cast<size_t>(inter_local));
  uint4* s_inter_u4 = reinterpret_cast<uint4*>(s_inter);
  for (int i = tid; i < total_u4; i += 128) {
    s_inter_u4[i] = inter_u4[i];
  }
  __syncthreads();

  if (h >= 2048) return;

  const size_t exp_stride = 2048u * static_cast<size_t>(inter_local);
  const size_t row_off = static_cast<size_t>(h) * static_cast<size_t>(inter_local);
  const int inter_u4_cnt = inter_local >> 3;
  float total = 0.0f;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int eid = s_eid[k];
    if (eid < 0 || eid >= 256) continue;
    const uint2* wd2 = reinterpret_cast<const uint2*>(
        w_down_i8 + static_cast<size_t>(eid) * exp_stride + row_off);
    const uint4* ik4 = reinterpret_cast<const uint4*>(s_inter + k * inter_local);
    float dot = 0.0f;
    for (int c8 = lane8; c8 < inter_u4_cnt; c8 += 8) {
      const uint2 wv = wd2[c8];
      const uint4 iv = ik4[c8];
      const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
      const hip_bfloat16* ib = reinterpret_cast<const hip_bfloat16*>(&iv);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        dot = fmaf(static_cast<float>(wb[j]), static_cast<float>(ib[j]), dot);
      }
    }
    dot += __shfl_xor(dot, 4, 64);
    dot += __shfl_xor(dot, 2, 64);
    dot += __shfl_xor(dot, 1, 64);
    const float ds = w_down_scale[static_cast<size_t>(eid) * 2048u + static_cast<size_t>(h)];
    total = fmaf(s_w[k] * ds, dot, total);
  }
  if (lane8 == 0) {
    const float sh_s = shared_gate_scale[row];
    const float sh_v =
        static_cast<float>(shared_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)]);
    moe_out[static_cast<size_t>(row) * 2048u + static_cast<size_t>(h)] =
        hip_bfloat16(total + sh_s * sh_v);
  }
}

// W8A16 Ragged Active-Expert MoE FC1 + SwiGLU MMAC (2x less HBM traffic, exact int8->bf16 unpack).
__global__ void dcu_qwen4_moe_fc1_swiglu_mmac_w8a16_kernel(
    const hip_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_gate_up_i8,
    const float* __restrict__ w_gate_up_scale,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ expert_ids_per_tile,
    const int32_t* __restrict__ num_valid_tiles,
    hip_bfloat16* __restrict__ moe_inter,
    int inter_local) {
  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= num_valid_tiles[0]) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int eid = expert_ids_per_tile[tile_id];
  const int n_blocks = inter_local >> 6;
  const int n_blk_idx =
      (n_blocks > 1) ? ((static_cast<int>(blockIdx.y) + eid) % n_blocks) : 0;
  const int n_base_blk = n_blk_idx * 64;

  __shared__ int s_pair[16];
  __shared__ int s_tok[16];
  __shared__ float s_gs[64];
  __shared__ float s_us[64];
  alignas(16) __shared__ hip_bfloat16 s_x[16][68];
  alignas(16) __shared__ hip_bfloat16 s_wg[64][68];
  alignas(16) __shared__ hip_bfloat16 s_wu[64][68];

  if (tid < 16) {
    const int p = sorted_pair_ids[tile_id * 16 + tid];
    s_pair[tid] = p;
    s_tok[tid] = (p >= 0) ? (p >> 3) : -1;
  }
  if (tid < 64) {
    const size_t s_base =
        static_cast<size_t>(eid) * static_cast<size_t>(2 * inter_local) + n_base_blk;
    s_gs[tid] = w_gate_up_scale[s_base + tid];
    s_us[tid] = w_gate_up_scale[s_base + inter_local + tid];
  }
  __syncthreads();

  const size_t exp_stride = static_cast<size_t>(2 * inter_local) * 2048u;
  const int8_t* wg_base =
      w_gate_up_i8 + static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(n_base_blk) * 2048u;
  const int8_t* wu_base = wg_base + static_cast<size_t>(inter_local) * 2048u;
  const int r_ld = tid >> 3;
  const int c8 = tid & 7;

  q4_floatx4 acc_g = {0.f, 0.f, 0.f, 0.f};
  q4_floatx4 acc_u = {0.f, 0.f, 0.f, 0.f};

  const int tok_ld = (r_ld < 16) ? s_tok[r_ld] : -1;
  uint4 nx_v = (tok_ld >= 0)
      ? reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok_ld) * 2048u)[c8]
      : make_uint4(0u, 0u, 0u, 0u);
  uint2 ng0_v = reinterpret_cast<const uint2*>(wg_base + static_cast<size_t>(r_ld) * 2048u)[c8];
  uint2 ng1_v = reinterpret_cast<const uint2*>(wg_base + static_cast<size_t>(r_ld + 32) * 2048u)[c8];
  uint2 nu0_v = reinterpret_cast<const uint2*>(wu_base + static_cast<size_t>(r_ld) * 2048u)[c8];
  uint2 nu1_v = reinterpret_cast<const uint2*>(wu_base + static_cast<size_t>(r_ld + 32) * 2048u)[c8];
  if (r_ld < 16) q4_lds_store_u4_as_u2(&s_x[r_ld][c8 * 8], nx_v);
  q4_lds_store_i8_u2_as_bf16_u2(&s_wg[r_ld][c8 * 8], ng0_v);
  q4_lds_store_i8_u2_as_bf16_u2(&s_wg[r_ld + 32][c8 * 8], ng1_v);
  q4_lds_store_i8_u2_as_bf16_u2(&s_wu[r_ld][c8 * 8], nu0_v);
  q4_lds_store_i8_u2_as_bf16_u2(&s_wu[r_ld + 32][c8 * 8], nu1_v);
  __syncthreads();

  for (int k0 = 0; k0 < 2048; k0 += 64) {
    const int k_next = k0 + 64;
    const bool has_next = (k_next < 2048);
    if (has_next) {
      if (tok_ld >= 0) {
        nx_v = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok_ld) * 2048u + k_next)[c8];
      }
      ng0_v =
          reinterpret_cast<const uint2*>(wg_base + static_cast<size_t>(r_ld) * 2048u + k_next)[c8];
      ng1_v = reinterpret_cast<const uint2*>(
          wg_base + static_cast<size_t>(r_ld + 32) * 2048u + k_next)[c8];
      nu0_v =
          reinterpret_cast<const uint2*>(wu_base + static_cast<size_t>(r_ld) * 2048u + k_next)[c8];
      nu1_v = reinterpret_cast<const uint2*>(
          wu_base + static_cast<size_t>(r_ld + 32) * 2048u + k_next)[c8];
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint2 av = *reinterpret_cast<const uint2*>(&s_x[lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
      const uint2 gv =
          *reinterpret_cast<const uint2*>(&s_wg[wave_id * 16 + lane_r][ks * 16 + lane_g * 4]);
      const uint2 uv =
          *reinterpret_cast<const uint2*>(&s_wu[wave_id * 16 + lane_r][ks * 16 + lane_g * 4]);
      acc_g = q4_mmac_bf16_16x16x16(
          a_reg, *reinterpret_cast<const q4_shortx4*>(&gv), acc_g);
      acc_u = q4_mmac_bf16_16x16x16(
          a_reg, *reinterpret_cast<const q4_shortx4*>(&uv), acc_u);
    }

    if (has_next) {
      __syncthreads();
      if (r_ld < 16) q4_lds_store_u4_as_u2(&s_x[r_ld][c8 * 8], nx_v);
      q4_lds_store_i8_u2_as_bf16_u2(&s_wg[r_ld][c8 * 8], ng0_v);
      q4_lds_store_i8_u2_as_bf16_u2(&s_wg[r_ld + 32][c8 * 8], ng1_v);
      q4_lds_store_i8_u2_as_bf16_u2(&s_wu[r_ld][c8 * 8], nu0_v);
      q4_lds_store_i8_u2_as_bf16_u2(&s_wu[r_ld + 32][c8 * 8], nu1_v);
      __syncthreads();
    }
  }

  const int pair_r = s_pair[lane_r];
  if (pair_r >= 0) {
    const int n_wave = wave_id * 16;
    hip_bfloat16* dst = moe_inter + static_cast<size_t>(pair_r) * static_cast<size_t>(inter_local) +
                        n_base_blk + n_wave;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = lane_g + i * 4;
      const float g_val = acc_g[i] * s_gs[n_wave + col];
      const float u_val = acc_u[i] * s_us[n_wave + col];
      dst[col] = hip_bfloat16(q4_silu(g_val) * u_val);
    }
  }
}

// W8A16 Ragged Active-Expert MoE FC2 MMAC (256 cols/block, 2x less HBM traffic).
__global__ void dcu_qwen4_moe_fc2_mmac_w8a16_kernel(
    const hip_bfloat16* __restrict__ moe_inter,
    const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ w_down_scale,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ expert_ids_per_tile,
    const int32_t* __restrict__ num_valid_tiles,
    hip_bfloat16* __restrict__ pair_out,
    int inter_local) {
  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= num_valid_tiles[0]) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int eid = expert_ids_per_tile[tile_id];
  const int h_group = (static_cast<int>(blockIdx.y) + eid * 3) & 7;
  const int h_base = h_group * 256;

  __shared__ int s_pair[16];
  __shared__ float s_ds[256];
  alignas(16) __shared__ hip_bfloat16 s_a[16][68];
  alignas(16) __shared__ hip_bfloat16 s_w[128][68];

  if (tid < 16) s_pair[tid] = sorted_pair_ids[tile_id * 16 + tid];
  s_ds[tid] = w_down_scale[static_cast<size_t>(eid) * 2048u + static_cast<size_t>(h_base + tid)];
  __syncthreads();

  const size_t exp_stride = 2048u * static_cast<size_t>(inter_local);
  const int8_t* wd_exp = w_down_i8 + static_cast<size_t>(eid) * exp_stride;
  const int r_ld = tid >> 3;
  const int c8 = tid & 7;
  const int pair_ld = (r_ld < 16) ? s_pair[r_ld] : -1;
  const int pair_r = s_pair[lane_r];
  const int k_tiles = inter_local >> 6;

  if (k_tiles == 1) {
    if (r_ld < 16) {
      q4_lds_store_u4_as_u2(
          &s_a[r_ld][c8 * 8],
          (pair_ld >= 0)
              ? reinterpret_cast<const uint4*>(moe_inter + static_cast<size_t>(pair_ld) * 64u)[c8]
              : make_uint4(0u, 0u, 0u, 0u));
    }
    const int8_t* wd0 = wd_exp + static_cast<size_t>(h_base) * 64u;
    const int8_t* wd1 = wd0 + 128u * 64u;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int row = r_ld + t * 32;
      q4_lds_store_i8_u2_as_bf16_u2(
          &s_w[row][c8 * 8],
          reinterpret_cast<const uint2*>(wd0 + static_cast<size_t>(row) * 64u)[c8]);
    }
    __syncthreads();

    uint2 nw[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int row = r_ld + t * 32;
      nw[t] = reinterpret_cast<const uint2*>(wd1 + static_cast<size_t>(row) * 64u)[c8];
    }

    q4_floatx4 acc0 = {0.f, 0.f, 0.f, 0.f};
    q4_floatx4 acc1 = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint2 av = *reinterpret_cast<const uint2*>(&s_a[lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
      const uint2 b0 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + lane_r][ks * 16 + lane_g * 4]);
      const uint2 b1 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + 16 + lane_r][ks * 16 + lane_g * 4]);
      acc0 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b0), acc0);
      acc1 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b1), acc1);
    }
    if (pair_r >= 0) {
      const int h_wave = wave_id * 32;
      hip_bfloat16* dst = pair_out + static_cast<size_t>(pair_r) * 2048u + h_base + h_wave;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = lane_g + i * 4;
        dst[col] = hip_bfloat16(acc0[i] * s_ds[h_wave + col]);
        dst[16 + col] = hip_bfloat16(acc1[i] * s_ds[h_wave + 16 + col]);
      }
    }

    __syncthreads();
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      q4_lds_store_i8_u2_as_bf16_u2(&s_w[r_ld + t * 32][c8 * 8], nw[t]);
    }
    __syncthreads();

    acc0 = {0.f, 0.f, 0.f, 0.f};
    acc1 = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint2 av = *reinterpret_cast<const uint2*>(&s_a[lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
      const uint2 b0 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + lane_r][ks * 16 + lane_g * 4]);
      const uint2 b1 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + 16 + lane_r][ks * 16 + lane_g * 4]);
      acc0 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b0), acc0);
      acc1 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b1), acc1);
    }
    if (pair_r >= 0) {
      const int h_wave = 128 + wave_id * 32;
      hip_bfloat16* dst = pair_out + static_cast<size_t>(pair_r) * 2048u + h_base + h_wave;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = lane_g + i * 4;
        dst[col] = hip_bfloat16(acc0[i] * s_ds[h_wave + col]);
        dst[16 + col] = hip_bfloat16(acc1[i] * s_ds[h_wave + 16 + col]);
      }
    }
    return;
  }

  for (int h_sub = 0; h_sub < 2; ++h_sub) {
    const int h_blk = h_base + h_sub * 128;
    const int8_t* wd_base =
        wd_exp + static_cast<size_t>(h_blk) * static_cast<size_t>(inter_local);
    if (h_sub > 0) __syncthreads();
    if (r_ld < 16) {
      q4_lds_store_u4_as_u2(
          &s_a[r_ld][c8 * 8],
          (pair_ld >= 0)
              ? reinterpret_cast<const uint4*>(
                    moe_inter + static_cast<size_t>(pair_ld) * static_cast<size_t>(inter_local))[c8]
              : make_uint4(0u, 0u, 0u, 0u));
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int row = r_ld + t * 32;
      q4_lds_store_i8_u2_as_bf16_u2(
          &s_w[row][c8 * 8],
          reinterpret_cast<const uint2*>(
              wd_base + static_cast<size_t>(row) * static_cast<size_t>(inter_local))[c8]);
    }
    __syncthreads();

    q4_floatx4 acc0 = {0.f, 0.f, 0.f, 0.f};
    q4_floatx4 acc1 = {0.f, 0.f, 0.f, 0.f};
    for (int k_step = 0; k_step < k_tiles; ++k_step) {
      const bool has_next = (k_step + 1 < k_tiles);
      uint4 na_v = make_uint4(0u, 0u, 0u, 0u);
      uint2 nw_v[4];
      if (has_next) {
        const int k_next = (k_step + 1) * 64;
        if (r_ld < 16 && pair_ld >= 0) {
          na_v = reinterpret_cast<const uint4*>(
              moe_inter + static_cast<size_t>(pair_ld) * static_cast<size_t>(inter_local) +
              k_next)[c8];
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int row = r_ld + t * 32;
          nw_v[t] = reinterpret_cast<const uint2*>(
              wd_base + static_cast<size_t>(row) * static_cast<size_t>(inter_local) + k_next)[c8];
        }
      }

      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint2 av = *reinterpret_cast<const uint2*>(&s_a[lane_r][ks * 16 + lane_g * 4]);
        const q4_shortx4 a_reg = *reinterpret_cast<const q4_shortx4*>(&av);
        const uint2 b0 =
            *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + lane_r][ks * 16 + lane_g * 4]);
        const uint2 b1 =
            *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + 16 + lane_r][ks * 16 + lane_g * 4]);
        acc0 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b0), acc0);
        acc1 = q4_mmac_bf16_16x16x16(a_reg, *reinterpret_cast<const q4_shortx4*>(&b1), acc1);
      }

      if (has_next) {
        __syncthreads();
        if (r_ld < 16) q4_lds_store_u4_as_u2(&s_a[r_ld][c8 * 8], na_v);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          q4_lds_store_i8_u2_as_bf16_u2(&s_w[r_ld + t * 32][c8 * 8], nw_v[t]);
        }
        __syncthreads();
      }
    }

    if (pair_r >= 0) {
      const int h_sub_off = h_sub * 128 + wave_id * 32;
      hip_bfloat16* dst = pair_out + static_cast<size_t>(pair_r) * 2048u + h_base + h_sub_off;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = lane_g + i * 4;
        dst[col] = hip_bfloat16(acc0[i] * s_ds[h_sub_off + col]);
        dst[16 + col] = hip_bfloat16(acc1[i] * s_ds[h_sub_off + 16 + col]);
      }
    }
  }
}

__global__ void dcu_qwen4_moe_combine_u4_kernel(
    const hip_bfloat16* __restrict__ pair_out,
    const hip_bfloat16* __restrict__ topk_weights,
    const hip_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ moe_out,
    int num_rows,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= num_rows) return;
  const int h8 = static_cast<int>(threadIdx.x);
  if (row >= num_active_rows) {
    reinterpret_cast<uint4*>(moe_out + static_cast<size_t>(row) * 2048u)[h8] =
        make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const hip_bfloat16* tw = topk_weights + static_cast<size_t>(row) * 8u;
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float w = static_cast<float>(tw[k]);
    const uint4 pv =
        reinterpret_cast<const uint4*>(pair_out + static_cast<size_t>(row * 8 + k) * 2048u)[h8];
    const hip_bfloat16* pb = reinterpret_cast<const hip_bfloat16*>(&pv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum[j] = fmaf(w, static_cast<float>(pb[j]), sum[j]);
  }
  const float sh_s = shared_gate_scale[row];
  const uint4 sv = reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(row) * 2048u)[h8];
  const hip_bfloat16* sb = reinterpret_cast<const hip_bfloat16*>(&sv);
  uint4 outv;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&outv);
  #pragma unroll
  for (int j = 0; j < 8; ++j) ob[j] = hip_bfloat16(fmaf(sh_s, static_cast<float>(sb[j]), sum[j]));
  reinterpret_cast<uint4*>(moe_out + static_cast<size_t>(row) * 2048u)[h8] = outv;
}

// ============================================================================
// 6. Zero-Overflow GPU Counting-Sort Scatter & Gather for `torch._grouped_mm`
//    (`M > 128` prefill on DTK 26.10 / PyTorch 2.11+: 0 padding, 0 overflow,
//    0 host sync, 100% Matrix Core).
// ============================================================================

__global__ void dcu_qwen4_moe_grouped_plan_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ expert_offs,
    int num_pairs) {
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ int s_cnt[256];
  __shared__ int s_off[256];

  s_cnt[tid] = 0;
  __syncthreads();

  for (int p = tid; p < num_pairs; p += 256) {
    const int e = topk_ids[p];
    if (e >= 0 && e < 256) {
      pair_slot[p] = atomicAdd(&s_cnt[e], 1);
    } else {
      pair_slot[p] = -1;
    }
  }
  __syncthreads();

  if (tid == 0) {
    int acc = 0;
    for (int e = 0; e < 256; ++e) {
      s_off[e] = acc;
      acc += s_cnt[e];
      expert_offs[e] = acc;
    }
  }
  __syncthreads();

  for (int p = tid; p < num_pairs; p += 256) {
    const int e = topk_ids[p];
    const int local_pos = pair_slot[p];
    if (e >= 0 && e < 256 && local_pos >= 0) {
      pair_slot[p] = s_off[e] + local_pos;
    } else {
      pair_slot[p] = -1;
    }
  }
}

// 2x M-tiled (32 rows/iter) Weight-Stationary gfx936 MMAC Grouped FC2 for inter_local == 64 (TP=8).
// Loads w_down[eid, h_blk..+128, 64] (16 KiB) ONCE into LDS, streams all M_e tokens of expert eid
// through s_a[32][68], and stages outputs via bank-conflict-free s_o[32][136] for 128B coalesced
// uint4 stores (2.84x faster than torch._grouped_mm on BW1000_H 16K prefill).
__global__ void dcu_qwen4_moe_grouped_fc2_ws_m32_k64_kernel(
    const hip_bfloat16* __restrict__ inter_sorted,
    const hip_bfloat16* __restrict__ w_down,
    const int32_t* __restrict__ offs,
    hip_bfloat16* __restrict__ dn_sorted) {
  const int eid = static_cast<int>(blockIdx.x);
  const int h_blk = ((static_cast<int>(blockIdx.y) + eid * 3) & 15) * 128;

  const int t_start = (eid == 0) ? 0 : offs[eid - 1];
  const int t_end = offs[eid];
  if (t_start >= t_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int r_ld = tid >> 3;
  const int c8 = tid & 7;
  const int o_row = tid >> 4;
  const int o_col = tid & 15;

  alignas(16) __shared__ hip_bfloat16 s_w[128][68];
  alignas(16) __shared__ hip_bfloat16 s_a[32][68];
  alignas(16) __shared__ hip_bfloat16 s_o[32][136];

  const hip_bfloat16* wd_base =
      w_down + (static_cast<size_t>(eid) * 2048u + static_cast<size_t>(h_blk)) * 64u;
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int row = r_ld + t * 32;
    q4_lds_store_u4_as_u2(
        &s_w[row][c8 * 8],
        reinterpret_cast<const uint4*>(wd_base + static_cast<size_t>(row) * 64u)[c8]);
  }
  __syncthreads();

  int t0 = t_start;
  uint4 na_v = (t0 + r_ld < t_end)
      ? reinterpret_cast<const uint4*>(inter_sorted + static_cast<size_t>(t0 + r_ld) * 64u)[c8]
      : make_uint4(0u, 0u, 0u, 0u);

  for (; t0 < t_end; t0 += 32) {
    q4_lds_store_u4_as_u2(&s_a[r_ld][c8 * 8], na_v);
    __syncthreads();

    const int t_next = t0 + 32;
    if (t_next < t_end) {
      na_v = (t_next + r_ld < t_end)
          ? reinterpret_cast<const uint4*>(
                inter_sorted + static_cast<size_t>(t_next + r_ld) * 64u)[c8]
          : make_uint4(0u, 0u, 0u, 0u);
    }

    q4_floatx4 acc00 = {0.f, 0.f, 0.f, 0.f};
    q4_floatx4 acc01 = {0.f, 0.f, 0.f, 0.f};
    q4_floatx4 acc10 = {0.f, 0.f, 0.f, 0.f};
    q4_floatx4 acc11 = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint2 av0 = *reinterpret_cast<const uint2*>(&s_a[lane_r][ks * 16 + lane_g * 4]);
      const uint2 av1 = *reinterpret_cast<const uint2*>(&s_a[16 + lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 a0 = *reinterpret_cast<const q4_shortx4*>(&av0);
      const q4_shortx4 a1 = *reinterpret_cast<const q4_shortx4*>(&av1);
      const uint2 b0 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + lane_r][ks * 16 + lane_g * 4]);
      const uint2 b1 =
          *reinterpret_cast<const uint2*>(&s_w[wave_id * 32 + 16 + lane_r][ks * 16 + lane_g * 4]);
      const q4_shortx4 bv0 = *reinterpret_cast<const q4_shortx4*>(&b0);
      const q4_shortx4 bv1 = *reinterpret_cast<const q4_shortx4*>(&b1);
      acc00 = q4_mmac_bf16_16x16x16(a0, bv0, acc00);
      acc01 = q4_mmac_bf16_16x16x16(a0, bv1, acc01);
      acc10 = q4_mmac_bf16_16x16x16(a1, bv0, acc10);
      acc11 = q4_mmac_bf16_16x16x16(a1, bv1, acc11);
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_o[lane_r][wave_id * 32 + lane_g + i * 4] = hip_bfloat16(acc00[i]);
      s_o[lane_r][wave_id * 32 + 16 + lane_g + i * 4] = hip_bfloat16(acc01[i]);
      s_o[16 + lane_r][wave_id * 32 + lane_g + i * 4] = hip_bfloat16(acc10[i]);
      s_o[16 + lane_r][wave_id * 32 + 16 + lane_g + i * 4] = hip_bfloat16(acc11[i]);
    }
    __syncthreads();

    const int tok0 = t0 + o_row;
    if (tok0 < t_end) {
      reinterpret_cast<uint4*>(dn_sorted + static_cast<size_t>(tok0) * 2048u + h_blk)[o_col] =
          reinterpret_cast<const uint4*>(&s_o[o_row][0])[o_col];
    }
    const int tok1 = t0 + 16 + o_row;
    if (tok1 < t_end) {
      reinterpret_cast<uint4*>(dn_sorted + static_cast<size_t>(tok1) * 2048u + h_blk)[o_col] =
          reinterpret_cast<const uint4*>(&s_o[16 + o_row][0])[o_col];
    }
    if (t_next < t_end) __syncthreads();
  }
}

__global__ void dcu_qwen4_moe_grouped_combine_kernel(
    const hip_bfloat16* __restrict__ dn_sorted,
    const int32_t* __restrict__ pair_slot,
    const hip_bfloat16* __restrict__ topk_weights,
    const hip_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_scale,
    hip_bfloat16* __restrict__ moe_out,
    int num_rows,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || tid >= 256) return;

  uint4* dst4 = reinterpret_cast<uint4*>(moe_out + static_cast<size_t>(row) * 2048u);
  if (row >= num_active_rows) {
    dst4[tid] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  __shared__ int s_slot[8];
  __shared__ float s_w[8];
  __shared__ float s_sh;
  if (tid < 8) {
    const int p = row * 8 + tid;
    s_slot[tid] = pair_slot[p];
    s_w[tid] = static_cast<float>(topk_weights[p]);
  }
  if (tid == 0) s_sh = shared_gate_scale[row];
  __syncthreads();

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int slot = s_slot[k];
    if (slot < 0) continue;
    const float w = s_w[k];
    const uint4 pv = reinterpret_cast<const uint4*>(
        dn_sorted + static_cast<size_t>(slot) * 2048u)[tid];
    const hip_bfloat16* pb = reinterpret_cast<const hip_bfloat16*>(&pv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = fmaf(w, static_cast<float>(pb[j]), acc[j]);
    }
  }
  const float sh_scale = s_sh;
  const uint4 sv = reinterpret_cast<const uint4*>(
      shared_out + static_cast<size_t>(row) * 2048u)[tid];
  const hip_bfloat16* sb = reinterpret_cast<const hip_bfloat16*>(&sv);
  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ob[j] = hip_bfloat16(acc[j] + sh_scale * static_cast<float>(sb[j]));
  }
  dst4[tid] = ov;
}

// ============================================================================
// 8. MTP Input Fusion & Speculative QSA Tail Save/Restore (gfx936, Wave64)
// ============================================================================

__global__ void dcu_qwen4_ungrouped_gemma_rmsnorm_8192_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int num_rows,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || tid >= 256) return;

  const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 8192u);
  const uint4* w4 = reinterpret_cast<const uint4*>(weight);
  uint4* o4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * 8192u);

  uint4 xv[4];
  float ssq = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 256 + tid;
    xv[i] = x4[idx];
    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv[i]);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = static_cast<float>(xb[j]);
      ssq = fmaf(v, v, ssq);
    }
  }
  ssq = q4_wave64_sum(ssq);
  __shared__ float s_wave[4];
  if ((tid & 63) == 0) s_wave[tid >> 6] = ssq;
  __syncthreads();
  const float total_ssq = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
  const float inv_rms = rsqrtf(total_ssq * (1.0f / 8192.0f) + eps);

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 256 + tid;
    const uint4 wv = w4[idx];
    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv[i]);
    const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    uint4 ov;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = static_cast<float>(xb[j]);
      const float w = 1.0f + static_cast<float>(wb[j]);
      ob[j] = hip_bfloat16(v * inv_rms * w);
    }
    o4[idx] = ov;
  }
}

__global__ void dcu_qwen4_mtp_fuse_residual_kernel(
    const hip_bfloat16* __restrict__ emb_proj,
    const hip_bfloat16* __restrict__ hid_proj,
    hip_bfloat16* __restrict__ hyper_out,
    int num_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows || tid >= 256) return;

  const uint4 ev = reinterpret_cast<const uint4*>(emb_proj + static_cast<size_t>(row) * 2048u)[tid];
  const hip_bfloat16* eb = reinterpret_cast<const hip_bfloat16*>(&ev);
  const uint4* h4 = reinterpret_cast<const uint4*>(hid_proj + static_cast<size_t>(row) * 8192u);
  uint4* o4 = reinterpret_cast<uint4*>(hyper_out + static_cast<size_t>(row) * 8192u);

  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int idx = b * 256 + tid;
    const uint4 hv = h4[idx];
    const hip_bfloat16* hb = reinterpret_cast<const hip_bfloat16*>(&hv);
    uint4 ov;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      ob[j] = hip_bfloat16(static_cast<float>(eb[j]) + static_cast<float>(hb[j]));
    }
    o4[idx] = ov;
  }
}

__global__ void dcu_qwen4_copy_slot_idx_k_tail_kernel(
    hip_bfloat16* __restrict__ idx_k_tails,
    hip_bfloat16* __restrict__ scratch,
    const int32_t* __restrict__ slot_ids,
    int num_slots,
    int save) {
  const int i = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (i >= num_slots || tid >= 48) return;
  const int slot = slot_ids[i];
  if (slot < 0) return;
  uint4* live4 = reinterpret_cast<uint4*>(idx_k_tails + static_cast<size_t>(slot) * (3u * 128u));
  uint4* scr4 = reinterpret_cast<uint4*>(scratch + static_cast<size_t>(i) * (3u * 128u));
  if (save) {
    scr4[tid] = live4[tid];
  } else {
    live4[tid] = scr4[tid];
  }
}

}  // namespace xengine_dcu

extern "C" {

hipError_t xengine_dcu_qwen4_widen_streams_4x_bf16(
    const void* embed, void* out, int num_rows, hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_widen_streams_4x_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(embed),
      static_cast<hip_bfloat16*>(out),
      num_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16(
    const void* x, const void* weight, void* out, int num_rows, float eps, hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_grouped_gemma_rmsnorm_kernel,
      dim3(static_cast<unsigned int>(num_rows), 4u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<const hip_bfloat16*>(weight),
      static_cast<hip_bfloat16*>(out),
      num_rows,
      eps);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_hc_down_silu_split_bf16(
    const void* down_inj,
    void* low_out,
    void* inj_out,
    int stride_in_row,
    int num_rows,
    int has_inject,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_hc_down_silu_split_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(down_inj),
      static_cast<hip_bfloat16*>(low_out),
      static_cast<hip_bfloat16*>(inj_out),
      stride_in_row,
      num_rows,
      has_inject);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_hc_up_gate_mean_bf16(
    const void* up, const void* h_norm, void* mixed_out, int num_rows, hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  if (num_rows <= 128) {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_hc_up_gate_mean_u2_kernel,
        dim3(static_cast<unsigned int>(num_rows), 4u),
        dim3(256u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(up),
        static_cast<const hip_bfloat16*>(h_norm),
        static_cast<hip_bfloat16*>(mixed_out),
        num_rows);
  } else {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_hc_up_gate_mean_kernel,
        dim3(static_cast<unsigned int>(num_rows), 4u),
        dim3(64u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(up),
        static_cast<const hip_bfloat16*>(h_norm),
        static_cast<hip_bfloat16*>(mixed_out),
        num_rows);
  }
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_hc_combine_bf16(
    const void* sub_out,
    void* hyper,
    const void* inj_logits,
    int num_rows,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_hc_combine_kernel,
      dim3(static_cast<unsigned int>(num_rows), 4u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(sub_out),
      static_cast<hip_bfloat16*>(hyper),
      static_cast<const hip_bfloat16*>(inj_logits),
      num_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16(
    const void* sub_out,
    void* hyper,
    const void* inj_logits,
    const void* next_w,
    void* next_norm_out,
    int num_rows,
    float eps,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_hc_combine_and_grouped_rmsnorm_kernel,
      dim3(static_cast<unsigned int>(num_rows), 4u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(sub_out),
      static_cast<hip_bfloat16*>(hyper),
      static_cast<const hip_bfloat16*>(inj_logits),
      static_cast<const hip_bfloat16*>(next_w),
      static_cast<hip_bfloat16*>(next_norm_out),
      num_rows,
      eps);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_ple_ngram_lookup_decode_bf16(
    const int64_t* tokens,
    const int32_t* positions,
    const int32_t* req_slots,
    int64_t* ple_hist,
    const int64_t* multipliers,
    const int64_t* vocab_sizes,
    const int64_t* offsets,
    const void* ngram_shard,
    int64_t* mix_buf,
    void* local_embed_out,
    int64_t row_start,
    int64_t row_end,
    int64_t eos_token_id,
    int num_rows,
    int num_active_rows,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  const unsigned int mix_blks = static_cast<unsigned int>((num_active_rows + 63) / 64);
  if (mix_blks > 0) {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_ple_build_mix_decode_kernel,
        dim3(mix_blks),
        dim3(64u),
        0,
        stream,
        tokens, positions, req_slots, ple_hist, multipliers, mix_buf, eos_token_id,
        num_active_rows);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
  }
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_ple_gather_ngram_kernel,
      dim3(static_cast<unsigned int>(num_rows), 16u),
      dim3(64u),
      0,
      stream,
      mix_buf, vocab_sizes, offsets,
      static_cast<const hip_bfloat16*>(ngram_shard),
      static_cast<hip_bfloat16*>(local_embed_out),
      row_start, row_end, num_rows, num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_ple_ngram_lookup_varlen_bf16(
    const int64_t* tokens,
    const int32_t* query_start_loc,
    const int32_t* positions,
    const int32_t* req_slots,
    int64_t* ple_hist,
    const int64_t* multipliers,
    const int64_t* vocab_sizes,
    const int64_t* offsets,
    const void* ngram_shard,
    int64_t* mix_buf,
    void* local_embed_out,
    const int32_t* save_slot_ids,
    int64_t* cached_ple_hist,
    int64_t row_start,
    int64_t row_end,
    int64_t eos_token_id,
    int num_seqs,
    int num_rows,
    hipStream_t stream) {
  if (num_seqs <= 0 || num_rows <= 0) return hipErrorInvalidValue;
  const unsigned int mix_blks = static_cast<unsigned int>((num_seqs + 63) / 64);
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_ple_build_mix_varlen_kernel,
      dim3(mix_blks),
      dim3(64u),
      0,
      stream,
      tokens, query_start_loc, positions, req_slots, ple_hist, multipliers, mix_buf,
      save_slot_ids, cached_ple_hist, eos_token_id, num_seqs);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_ple_gather_ngram_kernel,
      dim3(static_cast<unsigned int>(num_rows), 16u),
      dim3(64u),
      0,
      stream,
      mix_buf, vocab_sizes, offsets,
      static_cast<const hip_bfloat16*>(ngram_shard),
      static_cast<hip_bfloat16*>(local_embed_out),
      row_start, row_end, num_rows, num_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_ple_signed_sqrt_gate_bf16(
    const void* key_normed,
    const void* query_normed,
    const void* value,
    void* gated_value_out,
    int stride_val_row,
    int num_rows,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_ple_signed_sqrt_gate_kernel,
      dim3(static_cast<unsigned int>(num_rows), 4u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(key_normed),
      static_cast<const hip_bfloat16*>(query_normed),
      static_cast<const hip_bfloat16*>(value),
      static_cast<hip_bfloat16*>(gated_value_out),
      stride_val_row,
      num_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_ple_dilated_conv1d_decode_bf16(
    const void* gv_normed,
    const void* gated_value,
    void* hyper,
    void* ple_conv_state,
    const void* conv_w,
    const int32_t* positions,
    const int32_t* req_slots,
    int num_active_rows,
    hipStream_t stream) {
  if (num_active_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_ple_dilated_conv1d_decode_kernel,
      dim3(32u, static_cast<unsigned int>(num_active_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(gv_normed),
      static_cast<const hip_bfloat16*>(gated_value),
      static_cast<hip_bfloat16*>(hyper),
      static_cast<hip_bfloat16*>(ple_conv_state),
      static_cast<const hip_bfloat16*>(conv_w),
      positions, req_slots, num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_ple_dilated_conv1d_varlen_bf16(
    const void* gv_normed,
    const void* gated_value,
    void* hyper,
    void* ple_conv_state,
    const void* conv_w,
    const int32_t* query_start_loc,
    const int32_t* positions,
    const int32_t* req_slots,
    const int32_t* save_slot_ids,
    void* cached_ple_conv,
    int num_seqs,
    hipStream_t stream) {
  if (num_seqs <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_ple_dilated_conv1d_varlen_kernel,
      dim3(32u, static_cast<unsigned int>(num_seqs)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(gv_normed),
      static_cast<const hip_bfloat16*>(gated_value),
      static_cast<hip_bfloat16*>(hyper),
      static_cast<hip_bfloat16*>(ple_conv_state),
      static_cast<const hip_bfloat16*>(conv_w),
      query_start_loc, positions, req_slots,
      save_slot_ids, static_cast<hip_bfloat16*>(cached_ple_conv),
      num_seqs);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_qsa_prologue_bf16(
    const void* qkv_idx,
    const int32_t* positions,
    const int32_t* req_slots,
    const int32_t* page_table,
    const void* q_norm_w,
    const void* k_norm_w,
    const void* idx_q_norm_w,
    const float* cos_table,
    const float* sin_table,
    void* q_out,
    void* gate_out,
    void* idx_q_out,
    void* k_cache,
    void* v_cache,
    void* k_contig_out,
    void* v_contig_out,
    int stride_in_row,
    int max_pages_per_seq,
    int n_q_local,
    int n_kv_local,
    int num_rows,
    float eps,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_qsa_prologue_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(qkv_idx),
      positions, req_slots, page_table,
      static_cast<const hip_bfloat16*>(q_norm_w),
      static_cast<const hip_bfloat16*>(k_norm_w),
      static_cast<const hip_bfloat16*>(idx_q_norm_w),
      cos_table, sin_table,
      static_cast<hip_bfloat16*>(q_out),
      static_cast<hip_bfloat16*>(gate_out),
      static_cast<hip_bfloat16*>(idx_q_out),
      static_cast<hip_bfloat16*>(k_cache),
      static_cast<hip_bfloat16*>(v_cache),
      static_cast<hip_bfloat16*>(k_contig_out),
      static_cast<hip_bfloat16*>(v_contig_out),
      stride_in_row, max_pages_per_seq, n_q_local, n_kv_local, num_rows, eps);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_qsa_idxk_decode_bf16(
    const void* qkv_idx,
    const int32_t* positions,
    const int32_t* req_slots,
    const int32_t* page_table,
    const void* idx_k_norm_w,
    const float* cos_table,
    const float* sin_table,
    void* idx_k_tail,
    void* idx_k_comp_cache,
    int stride_in_row,
    int max_pages_per_seq,
    int idx_k_offset,
    int num_active_rows,
    float eps,
    hipStream_t stream) {
  if (num_active_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_qsa_idxk_decode_kernel,
      dim3(static_cast<unsigned int>(num_active_rows)),
      dim3(128u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(qkv_idx),
      positions, req_slots, page_table,
      static_cast<const hip_bfloat16*>(idx_k_norm_w),
      cos_table, sin_table,
      static_cast<hip_bfloat16*>(idx_k_tail),
      static_cast<hip_bfloat16*>(idx_k_comp_cache),
      stride_in_row, max_pages_per_seq, idx_k_offset, num_active_rows, eps);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_qsa_idxk_varlen_bf16(
    const void* qkv_idx,
    const int32_t* query_start_loc,
    const int32_t* positions,
    const int32_t* req_slots,
    const int32_t* page_table,
    const void* idx_k_norm_w,
    const float* cos_table,
    const float* sin_table,
    void* idx_k_tail,
    void* idx_k_comp_cache,
    const int32_t* save_slot_ids,
    void* cached_idx_k_tail,
    int stride_in_row,
    int max_pages_per_seq,
    int idx_k_offset,
    int num_seqs,
    float eps,
    hipStream_t stream) {
  if (num_seqs <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_qsa_idxk_varlen_kernel,
      dim3(static_cast<unsigned int>(num_seqs)),
      dim3(128u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(qkv_idx),
      query_start_loc, positions, req_slots, page_table,
      static_cast<const hip_bfloat16*>(idx_k_norm_w),
      cos_table, sin_table,
      static_cast<hip_bfloat16*>(idx_k_tail),
      static_cast<hip_bfloat16*>(idx_k_comp_cache),
      save_slot_ids,
      static_cast<hip_bfloat16*>(cached_idx_k_tail),
      stride_in_row, max_pages_per_seq, idx_k_offset, num_seqs, eps);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_qsa_decode_sparse_bf16(
    const void* q_all,
    const void* gate_all,
    const void* idx_q,
    const void* k_cache,
    const void* v_cache,
    const void* idx_k_comp_cache,
    const int32_t* page_table,
    const int32_t* positions,
    const int32_t* vis_lens,
    const int32_t* req_slots,
    float* scores_scratch,
    int32_t* top512_blocks,
    float* partial_m,
    float* partial_l,
    float* partial_o,
    void* attn_out,
    int n_q_local,
    int n_kv_local,
    int max_pages_per_seq,
    int stride_score_row,
    int num_active_rows,
    int num_splits,
    hipStream_t stream) {
  if (num_active_rows <= 0 || num_splits <= 0) return hipErrorInvalidValue;
  const int num_score_splits =
      (num_active_rows <= 2) ? 64 : ((num_active_rows <= 8) ? 32 : ((num_active_rows <= 32) ? 8 : 2));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_qsa_score_parallel_kernel,
      dim3(static_cast<unsigned int>(num_score_splits), static_cast<unsigned int>(num_active_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(idx_q),
      static_cast<const hip_bfloat16*>(idx_k_comp_cache),
      page_table, positions, req_slots, scores_scratch,
      max_pages_per_seq, stride_score_row, num_active_rows, num_score_splits);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_qsa_top512_select_kernel,
      dim3(static_cast<unsigned int>(num_active_rows)),
      dim3(256u),
      0,
      stream,
      positions, scores_scratch, top512_blocks,
      stride_score_row, num_active_rows);
  err = hipGetLastError();
  if (err != hipSuccess) return err;

  const int q_per_kv = n_q_local / n_kv_local;
  const dim3 grid1(static_cast<unsigned int>(num_splits),
                   static_cast<unsigned int>(n_kv_local),
                   static_cast<unsigned int>(num_active_rows));
  if (q_per_kv == 2) {
    hipLaunchKernelGGL(
        (xengine_dcu::dcu_qwen4_qsa_decode_splitk_stage1_kernel<2>),
        grid1, dim3(64u), 0, stream,
        static_cast<const hip_bfloat16*>(q_all),
        static_cast<const hip_bfloat16*>(k_cache),
        static_cast<const hip_bfloat16*>(v_cache),
        page_table, req_slots, vis_lens, top512_blocks,
        partial_m, partial_l, partial_o,
        n_q_local, n_kv_local, max_pages_per_seq, num_active_rows, num_splits);
  } else if (q_per_kv == 4) {
    hipLaunchKernelGGL(
        (xengine_dcu::dcu_qwen4_qsa_decode_splitk_stage1_kernel<4>),
        grid1, dim3(64u), 0, stream,
        static_cast<const hip_bfloat16*>(q_all),
        static_cast<const hip_bfloat16*>(k_cache),
        static_cast<const hip_bfloat16*>(v_cache),
        page_table, req_slots, vis_lens, top512_blocks,
        partial_m, partial_l, partial_o,
        n_q_local, n_kv_local, max_pages_per_seq, num_active_rows, num_splits);
  } else if (q_per_kv == 8) {
    hipLaunchKernelGGL(
        (xengine_dcu::dcu_qwen4_qsa_decode_splitk_stage1_kernel<8>),
        grid1, dim3(64u), 0, stream,
        static_cast<const hip_bfloat16*>(q_all),
        static_cast<const hip_bfloat16*>(k_cache),
        static_cast<const hip_bfloat16*>(v_cache),
        page_table, req_slots, vis_lens, top512_blocks,
        partial_m, partial_l, partial_o,
        n_q_local, n_kv_local, max_pages_per_seq, num_active_rows, num_splits);
  } else {
    return hipErrorInvalidValue;
  }
  err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_qsa_decode_splitk_stage2_kernel,
      dim3(static_cast<unsigned int>(n_q_local), static_cast<unsigned int>(num_active_rows)),
      dim3(64u),
      0,
      stream,
      partial_m, partial_l, partial_o,
      static_cast<const hip_bfloat16*>(gate_all),
      static_cast<hip_bfloat16*>(attn_out),
      n_q_local, num_active_rows, num_splits);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_router_topk8_shared_act_bf16(
    const void* router_shared,
    int32_t* topk_ids,
    void* topk_weights,
    float* shared_gate_scale,
    void* shared_inter,
    int stride_rs_row,
    int inter_local,
    int num_rows,
    int num_active_rows,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_router_topk8_shared_act_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(64u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(router_shared),
      topk_ids,
      static_cast<hip_bfloat16*>(topk_weights),
      shared_gate_scale,
      static_cast<hip_bfloat16*>(shared_inter),
      stride_rs_row, inter_local, num_rows, num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_decode_bf16(
    const void* x,
    const void* w_gate_up,
    const void* w_down,
    const int32_t* topk_ids,
    const void* topk_weights,
    const void* shared_out,
    const float* shared_gate_scale,
    void* moe_inter,
    void* moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows,
    hipStream_t stream) {
  if (num_rows <= 0 || inter_local <= 0 || (inter_local & 3) != 0) return hipErrorInvalidValue;
  const int num_pairs = num_rows * 8;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_fc1_swiglu_decode_kernel,
      dim3(static_cast<unsigned int>(inter_local >> 2), static_cast<unsigned int>(num_pairs)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<const hip_bfloat16*>(w_gate_up),
      topk_ids,
      static_cast<hip_bfloat16*>(moe_inter),
      inter_local,
      num_pairs);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  if ((inter_local & 63) == 0) {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_moe_fc2_combine_u4_decode_kernel,
        dim3(128u, static_cast<unsigned int>(num_rows)),
        dim3(128u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(moe_inter),
        static_cast<const hip_bfloat16*>(w_down),
        topk_ids,
        static_cast<const hip_bfloat16*>(topk_weights),
        static_cast<const hip_bfloat16*>(shared_out),
        shared_gate_scale,
        static_cast<hip_bfloat16*>(moe_out),
        inter_local,
        num_rows,
        num_active_rows);
  } else {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_moe_fc2_combine_decode_kernel,
        dim3(512u, static_cast<unsigned int>(num_rows)),
        dim3(256u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(moe_inter),
        static_cast<const hip_bfloat16*>(w_down),
        topk_ids,
        static_cast<const hip_bfloat16*>(topk_weights),
        static_cast<const hip_bfloat16*>(shared_out),
        shared_gate_scale,
        static_cast<hip_bfloat16*>(moe_out),
        inter_local,
        num_rows,
        num_active_rows);
  }
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_tiled_bf16(
    const void* x,
    const void* w_gate_up,
    const void* w_down,
    const int32_t* topk_ids,
    const void* topk_weights,
    const void* shared_out,
    const float* shared_gate_scale,
    int32_t* sorted_pair_ids,
    int32_t* expert_ids_per_tile,
    int32_t* num_valid_tiles,
    void* moe_inter,
    void* pair_out,
    void* moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows,
    int max_tiles,
    hipStream_t stream) {
  if (num_rows <= 0 || inter_local <= 0 || (inter_local & 31) != 0 || max_tiles <= 0) {
    return hipErrorInvalidValue;
  }
  const int num_pairs = num_rows * 8;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_align_tiles_kernel,
      dim3(1u),
      dim3(256u),
      0,
      stream,
      topk_ids, sorted_pair_ids, expert_ids_per_tile, num_valid_tiles, num_pairs);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

#if defined(XENGINE_DCU_HAS_MMAC) && XENGINE_DCU_HAS_MMAC
  if ((inter_local & 63) == 0) {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_moe_fc1_swiglu_mmac_kernel,
        dim3(static_cast<unsigned int>(max_tiles), static_cast<unsigned int>(inter_local >> 6)),
        dim3(256u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(x),
        static_cast<const hip_bfloat16*>(w_gate_up),
        sorted_pair_ids, expert_ids_per_tile, num_valid_tiles,
        static_cast<hip_bfloat16*>(moe_inter),
        inter_local);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_moe_fc2_mmac_kernel,
        dim3(static_cast<unsigned int>(max_tiles), 8u),
        dim3(256u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(moe_inter),
        static_cast<const hip_bfloat16*>(w_down),
        sorted_pair_ids, expert_ids_per_tile, num_valid_tiles,
        static_cast<hip_bfloat16*>(pair_out),
        inter_local);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_moe_combine_u4_kernel,
        dim3(1u, static_cast<unsigned int>(num_rows)),
        dim3(256u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(pair_out),
        static_cast<const hip_bfloat16*>(topk_weights),
        static_cast<const hip_bfloat16*>(shared_out),
        shared_gate_scale,
        static_cast<hip_bfloat16*>(moe_out),
        num_rows,
        num_active_rows);
    return hipGetLastError();
  }
#endif

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_fc1_swiglu_tiled_kernel,
      dim3(static_cast<unsigned int>(max_tiles), static_cast<unsigned int>(inter_local >> 4)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<const hip_bfloat16*>(w_gate_up),
      sorted_pair_ids, expert_ids_per_tile, num_valid_tiles,
      static_cast<hip_bfloat16*>(moe_inter),
      inter_local);
  err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_fc2_tiled_kernel,
      dim3(static_cast<unsigned int>(max_tiles), 64u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(moe_inter),
      static_cast<const hip_bfloat16*>(w_down),
      sorted_pair_ids, expert_ids_per_tile, num_valid_tiles,
      static_cast<const hip_bfloat16*>(topk_weights),
      static_cast<hip_bfloat16*>(pair_out),
      inter_local);
  err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_combine_top8_shared_kernel,
      dim3(static_cast<unsigned int>(num_rows), 4u),
      dim3(64u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(pair_out),
      static_cast<const hip_bfloat16*>(shared_out),
      shared_gate_scale,
      static_cast<hip_bfloat16*>(moe_out),
      num_rows,
      num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_bmm_prep_bf16(
    const void* x,
    const int32_t* topk_ids,
    int32_t* pair_slot,
    int32_t* overflow_pairs,
    int32_t* overflow_count,
    void* x_pad,
    int num_rows,
    int cap,
    hipStream_t stream) {
  if (num_rows <= 0 || cap <= 0) return hipErrorInvalidValue;
  const int num_pairs = num_rows * 8;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_bmm_assign_kernel,
      dim3(1u),
      dim3(256u),
      0,
      stream,
      topk_ids, pair_slot, overflow_pairs, overflow_count, num_pairs, cap);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_bmm_scatter_x_kernel,
      dim3(static_cast<unsigned int>(num_pairs)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      pair_slot,
      static_cast<hip_bfloat16*>(x_pad),
      num_pairs);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_bmm_swiglu_bf16(
    const void* gu_pad,
    void* inter_pad,
    int total_slots,
    int inter_local,
    hipStream_t stream) {
  if (total_slots <= 0 || inter_local <= 0 || inter_local > 1024) return hipErrorInvalidValue;
  if (inter_local == 64) {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_moe_bmm_swiglu_u4_k64_kernel,
        dim3(static_cast<unsigned int>((total_slots + 31) / 32)),
        dim3(256u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(gu_pad),
        static_cast<hip_bfloat16*>(inter_pad),
        total_slots);
    return hipGetLastError();
  }
  if (inter_local == 128) {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen4_moe_bmm_swiglu_u4_k128_kernel,
        dim3(static_cast<unsigned int>((total_slots + 15) / 16)),
        dim3(256u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(gu_pad),
        static_cast<hip_bfloat16*>(inter_pad),
        total_slots);
    return hipGetLastError();
  }
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_bmm_swiglu_kernel,
      dim3(static_cast<unsigned int>(total_slots)),
      dim3(static_cast<unsigned int>(inter_local)),
      0,
      stream,
      static_cast<const hip_bfloat16*>(gu_pad),
      static_cast<hip_bfloat16*>(inter_pad),
      total_slots,
      inter_local);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_bmm_finish_bf16(
    const void* x,
    const void* w_gate_up,
    const void* w_down,
    const int32_t* topk_ids,
    const void* topk_weights,
    const void* dn_pad,
    const int32_t* pair_slot,
    const int32_t* overflow_pairs,
    const int32_t* overflow_count,
    const void* shared_out,
    const float* shared_gate_scale,
    void* moe_inter,
    void* pair_out,
    void* moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows,
    hipStream_t stream) {
  if (num_rows <= 0 || inter_local <= 0 || (inter_local & 3) != 0) return hipErrorInvalidValue;
  const unsigned int ovf_y1 = 64u;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_bmm_overflow_fc1_kernel,
      dim3(static_cast<unsigned int>(inter_local >> 2), ovf_y1),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<const hip_bfloat16*>(w_gate_up),
      topk_ids, overflow_pairs, overflow_count,
      static_cast<hip_bfloat16*>(moe_inter),
      inter_local);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_bmm_overflow_fc2_kernel,
      dim3(64u, 16u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(moe_inter),
      static_cast<const hip_bfloat16*>(w_down),
      topk_ids, overflow_pairs, overflow_count,
      static_cast<hip_bfloat16*>(pair_out),
      inter_local);
  err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_bmm_gather_combine_kernel,
      dim3(static_cast<unsigned int>(num_rows), 4u),
      dim3(64u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(dn_pad),
      static_cast<const hip_bfloat16*>(pair_out),
      pair_slot,
      static_cast<const hip_bfloat16*>(topk_weights),
      static_cast<const hip_bfloat16*>(shared_out),
      shared_gate_scale,
      static_cast<hip_bfloat16*>(moe_out),
      num_rows,
      num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_hc_mix_gemv_m1_bf16(
    const void* h_norm,
    const void* w_down_inj,
    const void* w_up,
    void* low_buf,
    void* inj_out,
    void* mixed_out,
    int down_out_rows,
    int has_inject,
    hipStream_t stream) {
  if (down_out_rows <= 0) return hipErrorInvalidValue;
  const unsigned int dn_blks = static_cast<unsigned int>((down_out_rows + 1) / 2);
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_hc_down_silu_gemv_m1_kernel,
      dim3(dn_blks),
      dim3(128u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(h_norm),
      static_cast<const hip_bfloat16*>(w_down_inj),
      static_cast<hip_bfloat16*>(low_buf),
      static_cast<hip_bfloat16*>(inj_out),
      down_out_rows,
      has_inject);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_hc_up_gate_mean_gemv_m1_kernel,
      dim3(256u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(low_buf),
      static_cast<const hip_bfloat16*>(w_up),
      static_cast<const hip_bfloat16*>(h_norm),
      static_cast<hip_bfloat16*>(mixed_out));
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_grouped_scatter_bf16(
    const void* x,
    const int32_t* topk_ids,
    int32_t* pair_slot,
    int32_t* expert_offs,
    void* x_sorted,
    int num_rows,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  const int num_pairs = num_rows * 8;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_grouped_plan_kernel,
      dim3(1u),
      dim3(256u),
      0,
      stream,
      topk_ids, pair_slot, expert_offs, num_pairs);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_bmm_scatter_x_kernel,
      dim3(static_cast<unsigned int>(num_pairs)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      pair_slot,
      static_cast<hip_bfloat16*>(x_sorted),
      num_pairs);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_grouped_fc2_k64_bf16(
    const void* inter_sorted,
    const void* w_down,
    const int32_t* offs,
    void* dn_sorted,
    hipStream_t stream) {
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_grouped_fc2_ws_m32_k64_kernel,
      dim3(256u, 16u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(inter_sorted),
      static_cast<const hip_bfloat16*>(w_down),
      offs,
      static_cast<hip_bfloat16*>(dn_sorted));
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_grouped_combine_bf16(
    const void* dn_sorted,
    const int32_t* pair_slot,
    const void* topk_weights,
    const void* shared_out,
    const float* shared_gate_scale,
    void* moe_out,
    int num_rows,
    int num_active_rows,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_grouped_combine_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(dn_sorted),
      pair_slot,
      static_cast<const hip_bfloat16*>(topk_weights),
      static_cast<const hip_bfloat16*>(shared_out),
      shared_gate_scale,
      static_cast<hip_bfloat16*>(moe_out),
      num_rows,
      num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_ungrouped_gemma_rmsnorm_8192_bf16(
    const void* x, const void* weight, void* out, int num_rows, float eps, hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_ungrouped_gemma_rmsnorm_8192_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<const hip_bfloat16*>(weight),
      static_cast<hip_bfloat16*>(out),
      num_rows,
      eps);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_mtp_fuse_residual_bf16(
    const void* emb_proj,
    const void* hid_proj,
    void* hyper_out,
    int num_rows,
    hipStream_t stream) {
  if (num_rows <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_mtp_fuse_residual_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(emb_proj),
      static_cast<const hip_bfloat16*>(hid_proj),
      static_cast<hip_bfloat16*>(hyper_out),
      num_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_copy_slot_idx_k_tail_bf16(
    void* idx_k_tails,
    void* scratch,
    const int32_t* slot_ids,
    int num_slots,
    int save,
    hipStream_t stream) {
  if (num_slots <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_copy_slot_idx_k_tail_kernel,
      dim3(static_cast<unsigned int>(num_slots)),
      dim3(64u),
      0,
      stream,
      static_cast<hip_bfloat16*>(idx_k_tails),
      static_cast<hip_bfloat16*>(scratch),
      slot_ids,
      num_slots,
      save);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_decode_w8a16(
    const void* x,
    const void* w_gate_up_i8,
    const float* w_gate_up_scale,
    const void* w_down_i8,
    const float* w_down_scale,
    const int32_t* topk_ids,
    const void* topk_weights,
    const void* shared_out,
    const float* shared_gate_scale,
    void* moe_inter,
    void* moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows,
    hipStream_t stream) {
  if (num_rows <= 0 || inter_local <= 0 || (inter_local & 63) != 0) return hipErrorInvalidValue;
  const int num_pairs = num_rows * 8;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_fc1_swiglu_decode_w8a16_kernel,
      dim3(static_cast<unsigned int>(inter_local >> 2), static_cast<unsigned int>(num_pairs)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<const int8_t*>(w_gate_up_i8),
      w_gate_up_scale,
      topk_ids,
      static_cast<hip_bfloat16*>(moe_inter),
      inter_local,
      num_pairs);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_fc2_combine_u4_decode_w8a16_kernel,
      dim3(128u, static_cast<unsigned int>(num_rows)),
      dim3(128u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(moe_inter),
      static_cast<const int8_t*>(w_down_i8),
      w_down_scale,
      topk_ids,
      static_cast<const hip_bfloat16*>(topk_weights),
      static_cast<const hip_bfloat16*>(shared_out),
      shared_gate_scale,
      static_cast<hip_bfloat16*>(moe_out),
      inter_local,
      num_rows,
      num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen4_moe_tiled_w8a16(
    const void* x,
    const void* w_gate_up_i8,
    const float* w_gate_up_scale,
    const void* w_down_i8,
    const float* w_down_scale,
    const int32_t* topk_ids,
    const void* topk_weights,
    const void* shared_out,
    const float* shared_gate_scale,
    int32_t* sorted_pair_ids,
    int32_t* expert_ids_per_tile,
    int32_t* num_valid_tiles,
    void* moe_inter,
    void* pair_out,
    void* moe_out,
    int inter_local,
    int num_rows,
    int num_active_rows,
    int max_tiles,
    hipStream_t stream) {
  if (num_rows <= 0 || inter_local <= 0 || (inter_local & 63) != 0 || max_tiles <= 0) {
    return hipErrorInvalidValue;
  }
  const int num_pairs = num_rows * 8;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_align_tiles_kernel,
      dim3(1u),
      dim3(256u),
      0,
      stream,
      topk_ids, sorted_pair_ids, expert_ids_per_tile, num_valid_tiles, num_pairs);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_fc1_swiglu_mmac_w8a16_kernel,
      dim3(static_cast<unsigned int>(max_tiles), static_cast<unsigned int>(inter_local >> 6)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<const int8_t*>(w_gate_up_i8),
      w_gate_up_scale,
      sorted_pair_ids, expert_ids_per_tile, num_valid_tiles,
      static_cast<hip_bfloat16*>(moe_inter),
      inter_local);
  err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_fc2_mmac_w8a16_kernel,
      dim3(static_cast<unsigned int>(max_tiles), 8u),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(moe_inter),
      static_cast<const int8_t*>(w_down_i8),
      w_down_scale,
      sorted_pair_ids, expert_ids_per_tile, num_valid_tiles,
      static_cast<hip_bfloat16*>(pair_out),
      inter_local);
  err = hipGetLastError();
  if (err != hipSuccess) return err;

  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen4_moe_combine_u4_kernel,
      dim3(1u, static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(pair_out),
      static_cast<const hip_bfloat16*>(topk_weights),
      static_cast<const hip_bfloat16*>(shared_out),
      shared_gate_scale,
      static_cast<hip_bfloat16*>(moe_out),
      num_rows,
      num_active_rows);
  return hipGetLastError();
}

}  // extern "C"
