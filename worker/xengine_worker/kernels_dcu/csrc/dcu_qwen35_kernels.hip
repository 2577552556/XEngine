// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Hygon DCU BW1000_H (gfx936, Wave64, 64 KiB LDS) native HIP C++ kernels for
// Qwen3.5 dense hybrid architecture (`linear_attention` GatedDeltaNet +
// `full_attention` gated GQA with partial NeoX RoPE + Top-2 exact logprob argmax).
//
// Gen-1 silicon-driven optimizations for BW1000_H (80 CUs, Wave64):
// 1. Wave64 uint2 zero-barrier FlashDecoding Split-K Paged GQA (head_dim=256 = 64x4):
//    eliminates per-token __syncthreads() and saturates all 80 CUs at M=1..64.
// 2. 1-Wave64-per-query uint2 zero-barrier Paged GQA prefill.
// 3. Register-resident 4-block-per-head GDN prefill (16 VGPRs/thread, zero HBM
//    ssm_state reads/writes inside the sequence loop) + 4-block float2 GDN decode.
// 4. Two-stage uint4 online-LSE parallel top2_argmax across 64 blocks -> 1 Wave64.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace xengine_dcu {

__device__ __forceinline__ float wave64_sum(float v) {
  v += __shfl_xor(v, 32, 64);
  v += __shfl_xor(v, 16, 64);
  v += __shfl_xor(v, 8, 64);
  v += __shfl_xor(v, 4, 64);
  v += __shfl_xor(v, 2, 64);
  v += __shfl_xor(v, 1, 64);
  return v;
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void merge_top2(
    float& a_v1,
    int& a_i1,
    float& a_v2,
    int& a_i2,
    float b_v1,
    int b_i1,
    float b_v2,
    int b_i2) {
  if (b_v1 > a_v1 || (b_v1 == a_v1 && b_i1 < a_i1)) {
    a_v2 = a_v1;
    a_i2 = a_i1;
    a_v1 = b_v1;
    a_i1 = b_i1;
  } else if (b_v1 > a_v2 || (b_v1 == a_v2 && b_i1 < a_i2)) {
    a_v2 = b_v1;
    a_i2 = b_i1;
  }
  if (b_v2 > a_v2 || (b_v2 == a_v2 && b_i2 < a_i2)) {
    a_v2 = b_v2;
    a_i2 = b_i2;
  }
}

__device__ __forceinline__ void merge_lse(float& ma, float& la, float mb, float lb) {
  if (lb > 0.0f) {
    if (la <= 0.0f) {
      ma = mb;
      la = lb;
    } else {
      const float m_new = fmaxf(ma, mb);
      la = la * expf(ma - m_new) + lb * expf(mb - m_new);
      ma = m_new;
    }
  }
}

// ============================================================================
// 1. Causal Conv1d (kernel=4) + SiLU for Qwen3.5 GDN (decode & varlen prefill)
// ============================================================================
__global__ void dcu_qwen35_conv1d_decode_kernel(
    const hip_bfloat16* __restrict__ qkvzba,
    hip_bfloat16* __restrict__ conv_state,
    const hip_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    hip_bfloat16* __restrict__ qkv_conv_out,
    int stride_qkvzba,
    int conv_dim,
    int num_active_rows) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_active_rows || c >= conv_dim) {
    return;
  }
  const int slot = req_slots[row];
  const int pos = positions[row];
  hip_bfloat16* st =
      conv_state +
      (static_cast<size_t>(slot) * static_cast<size_t>(conv_dim) + static_cast<size_t>(c)) * 3u;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  if (pos > 0) {
    s0 = static_cast<float>(st[0]);
    s1 = static_cast<float>(st[1]);
    s2 = static_cast<float>(st[2]);
  }
  const float x = static_cast<float>(
      qkvzba[static_cast<size_t>(row) * static_cast<size_t>(stride_qkvzba) + static_cast<size_t>(c)]);
  const hip_bfloat16* cw = conv_w + static_cast<size_t>(c) * 4u;
  const float acc = s0 * static_cast<float>(cw[0]) + s1 * static_cast<float>(cw[1]) +
                    s2 * static_cast<float>(cw[2]) + x * static_cast<float>(cw[3]);
  st[0] = hip_bfloat16(s1);
  st[1] = hip_bfloat16(s2);
  st[2] = hip_bfloat16(x);
  qkv_conv_out[static_cast<size_t>(row) * static_cast<size_t>(conv_dim) + static_cast<size_t>(c)] =
      hip_bfloat16(silu_f32(acc));
}

__global__ void dcu_qwen35_conv1d_prefill_kernel(
    const hip_bfloat16* __restrict__ qkvzba,
    hip_bfloat16* __restrict__ conv_state,
    const hip_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    hip_bfloat16* __restrict__ qkv_conv_out,
    const int32_t* __restrict__ save_slot_ids,
    hip_bfloat16* __restrict__ cached_conv_state,
    int stride_qkvzba,
    int conv_dim,
    int num_seqs) {
  const int seq = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (seq >= num_seqs || c >= conv_dim) {
    return;
  }
  const int q_start = query_start_loc[seq];
  const int q_end = query_start_loc[seq + 1];
  if (q_start >= q_end) {
    return;
  }
  const int slot = req_slots[q_start];
  const int start_pos = positions[q_start];
  hip_bfloat16* st =
      conv_state +
      (static_cast<size_t>(slot) * static_cast<size_t>(conv_dim) + static_cast<size_t>(c)) * 3u;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  if (start_pos > 0) {
    s0 = static_cast<float>(st[0]);
    s1 = static_cast<float>(st[1]);
    s2 = static_cast<float>(st[2]);
  }
  const hip_bfloat16* cw = conv_w + static_cast<size_t>(c) * 4u;
  const float w0 = static_cast<float>(cw[0]);
  const float w1 = static_cast<float>(cw[1]);
  const float w2 = static_cast<float>(cw[2]);
  const float w3 = static_cast<float>(cw[3]);
  for (int row = q_start; row < q_end; ++row) {
    const float x = static_cast<float>(
        qkvzba[static_cast<size_t>(row) * static_cast<size_t>(stride_qkvzba) + static_cast<size_t>(c)]);
    const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    s0 = s1;
    s1 = s2;
    s2 = x;
    qkv_conv_out[static_cast<size_t>(row) * static_cast<size_t>(conv_dim) + static_cast<size_t>(c)] =
        hip_bfloat16(silu_f32(acc));
    if (save_slot_ids != nullptr && cached_conv_state != nullptr) {
      const int s_slot = save_slot_ids[row];
      if (s_slot >= 0) {
        hip_bfloat16* dst_st =
            cached_conv_state +
            (static_cast<size_t>(s_slot) * static_cast<size_t>(conv_dim) +
             static_cast<size_t>(c)) *
                3u;
        dst_st[0] = hip_bfloat16(s0);
        dst_st[1] = hip_bfloat16(s1);
        dst_st[2] = hip_bfloat16(s2);
      }
    }
  }
  st[0] = hip_bfloat16(s0);
  st[1] = hip_bfloat16(s1);
  st[2] = hip_bfloat16(s2);
}

// ============================================================================
// 2. GDN Recurrence + Gated RMSNorm (SiLU):
//    - 2a: Zero-LDS 1-Wave64 Gated RMSNorm (`128` elems = 2/lane, zero barriers)
//    - 2b: 4-Block-Per-Head float2 Decode (saturates 80 CUs for M <= 4)
//    - 2c: 1-Block-Per-Head float2 Fused Decode (M > 4)
//    - 2d: Register-Resident 4-Block-Per-Head Prefill (zero HBM state R/W in loop)
// ============================================================================
__global__ void dcu_qwen35_gated_rmsnorm_kernel(
    const float* __restrict__ gdn_raw_out,
    const hip_bfloat16* __restrict__ qkvzba,
    const hip_bfloat16* __restrict__ gated_norm_w,
    hip_bfloat16* __restrict__ out_normed,
    int stride_qkvzba,
    int conv_dim,
    int n_v_heads,
    int num_rows,
    float eps,
    int use_sigmoid_gate) {
  const int v_head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (v_head >= n_v_heads || row >= num_rows || lane >= 64) {
    return;
  }
  const int v_dim = n_v_heads * 128;
  const size_t head_off =
      (static_cast<size_t>(row) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
      128u;
  const float x0 = gdn_raw_out[head_off + static_cast<size_t>(lane)];
  const float x1 = gdn_raw_out[head_off + static_cast<size_t>(lane + 64)];
  const float xsq = wave64_sum(x0 * x0 + x1 * x1);
  const float inv_rms = rsqrtf(xsq * (1.0f / 128.0f) + eps);

  const hip_bfloat16* z_ptr =
      qkvzba + static_cast<size_t>(row) * static_cast<size_t>(stride_qkvzba) +
      static_cast<size_t>(conv_dim) + static_cast<size_t>(v_head) * 128u;
  const float w0 = static_cast<float>(gated_norm_w[lane]);
  const float w1 = static_cast<float>(gated_norm_w[lane + 64]);
  const float z0 = static_cast<float>(z_ptr[lane]);
  const float z1 = static_cast<float>(z_ptr[lane + 64]);

  const float g0 = use_sigmoid_gate ? sigmoid_f32(z0) : silu_f32(z0);
  const float g1 = use_sigmoid_gate ? sigmoid_f32(z1) : silu_f32(z1);
  const float o0 = static_cast<float>(hip_bfloat16(x0 * inv_rms)) * w0 * g0;
  const float o1 = static_cast<float>(hip_bfloat16(x1 * inv_rms)) * w1 * g1;

  hip_bfloat16* out_ptr =
      out_normed + static_cast<size_t>(row) * static_cast<size_t>(v_dim) +
      static_cast<size_t>(v_head) * 128u;
  out_ptr[lane] = hip_bfloat16(o0);
  out_ptr[lane + 64] = hip_bfloat16(o1);
}

__device__ __forceinline__ void gdn_load_qkb_lds(
    int row,
    int v_head,
    int k_head,
    const hip_bfloat16* __restrict__ qkv_conv,
    const hip_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    float* s_q,
    float* s_k,
    float* s_wave,
    float* s_scalar) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;

  const int q_dim = n_k_heads * 128;
  const int v_dim = n_v_heads * 128;
  const int conv_dim = q_dim * 2 + v_dim;
  const int b_off = conv_dim + v_dim;
  const int a_off = b_off + n_v_heads;

  const hip_bfloat16* conv_row =
      qkv_conv + static_cast<size_t>(row) * static_cast<size_t>(conv_dim);
  const hip_bfloat16* qkv_row =
      qkvzba + static_cast<size_t>(row) * static_cast<size_t>(stride_qkvzba);

  if (tid < 128) {
    const float qv = static_cast<float>(conv_row[k_head * 128 + tid]);
    s_q[tid] = qv;
    const float qsq = wave64_sum(qv * qv);
    if (lane_id == 0) s_wave[wave_id] = qsq;
  } else {
    const int ki = tid - 128;
    const float kv = static_cast<float>(conv_row[q_dim + k_head * 128 + ki]);
    s_k[ki] = kv;
    const float ksq = wave64_sum(kv * kv);
    if (lane_id == 0) s_wave[wave_id] = ksq;
  }
  if (tid == 0) {
    const float b_raw = static_cast<float>(qkv_row[b_off + v_head]);
    const float a_raw = static_cast<float>(qkv_row[a_off + v_head]);
    const float neg_a = -expf(a_log[v_head]);
    const float sp_in = a_raw + dt_bias[v_head];
    const float softplus = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
    s_scalar[0] = sigmoid_f32(b_raw);      // beta
    s_scalar[1] = expf(neg_a * softplus);  // decay
  }
  __syncthreads();

  if (tid < 128) {
    const float q_inv = rsqrtf(s_wave[0] + s_wave[1] + 1.0e-6f) * 0.08838834764831845f;
    s_q[tid] *= q_inv;
  } else {
    const int ki = tid - 128;
    const float k_inv = rsqrtf(s_wave[2] + s_wave[3] + 1.0e-6f);
    s_k[ki] *= k_inv;
  }
  __syncthreads();
}

// 4-block-per-head float2 GDN decode (Grid = (n_v_heads * 4, num_active_rows), Block = 256)
__global__ void dcu_qwen35_gdn_decode_splitv_kernel(
    const hip_bfloat16* __restrict__ qkv_conv,
    const hip_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    float* __restrict__ gdn_raw_out,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_active_rows) {
  const int v_head = static_cast<int>(blockIdx.x) >> 2;
  const int v_blk = static_cast<int>(blockIdx.x) & 3;
  const int row = static_cast<int>(blockIdx.y);
  if (v_head >= n_v_heads || row >= num_active_rows) {
    return;
  }
  const int k_head = v_head / (n_v_heads / n_k_heads);
  const int slot = req_slots[row];
  const bool reset_state = (positions[row] == 0);
  float* state_head =
      ssm_state +
      (static_cast<size_t>(slot) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
          (128u * 128u);

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_wave[4];
  __shared__ float s_scalar[2];

  gdn_load_qkb_lds(
      row, v_head, k_head, qkv_conv, qkvzba, a_log, dt_bias, stride_qkvzba, n_k_heads, n_v_heads,
      s_q, s_k, s_wave, s_scalar);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const float beta = s_scalar[0];
  const float decay = s_scalar[1];
  const float k0 = s_k[lane_id * 2];
  const float k1 = s_k[lane_id * 2 + 1];
  const float q0 = s_q[lane_id * 2];
  const float q1 = s_q[lane_id * 2 + 1];

  const int q_dim = n_k_heads * 128;
  const int conv_dim = q_dim * 2 + n_v_heads * 128;
  const hip_bfloat16* v_ptr =
      qkv_conv + static_cast<size_t>(row) * static_cast<size_t>(conv_dim) +
      static_cast<size_t>(q_dim * 2 + v_head * 128);
  float* raw_out_head =
      gdn_raw_out +
      (static_cast<size_t>(row) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
          128u;

  const int vi_base = v_blk * 32 + wave_id * 8;
  // 2x row-pipelined float2 SSM recurrence: keep 2 global state loads in flight to hide HBM latency.
  #pragma unroll
  for (int r = 0; r < 8; r += 2) {
    const int vi0 = vi_base + r;
    const int vi1 = vi0 + 1;
    float2* st_row0 = reinterpret_cast<float2*>(state_head + static_cast<size_t>(vi0) * 128u);
    float2* st_row1 = reinterpret_cast<float2*>(state_head + static_cast<size_t>(vi1) * 128u);
    float2 st0 = reset_state ? make_float2(0.0f, 0.0f) : st_row0[lane_id];
    float2 st1 = reset_state ? make_float2(0.0f, 0.0f) : st_row1[lane_id];
    const float v_val0 = static_cast<float>(v_ptr[vi0]);
    const float v_val1 = static_cast<float>(v_ptr[vi1]);

    st0.x *= decay;
    st0.y *= decay;
    const float kv_mem0 = wave64_sum(st0.x * k0 + st0.y * k1);
    const float delta0 = (v_val0 - kv_mem0) * beta;
    st0.x = fmaf(delta0, k0, st0.x);
    st0.y = fmaf(delta0, k1, st0.y);
    st_row0[lane_id] = st0;
    const float ov0 = wave64_sum(st0.x * q0 + st0.y * q1);
    if (lane_id == 0) raw_out_head[vi0] = ov0;

    st1.x *= decay;
    st1.y *= decay;
    const float kv_mem1 = wave64_sum(st1.x * k0 + st1.y * k1);
    const float delta1 = (v_val1 - kv_mem1) * beta;
    st1.x = fmaf(delta1, k0, st1.x);
    st1.y = fmaf(delta1, k1, st1.y);
    st_row1[lane_id] = st1;
    const float ov1 = wave64_sum(st1.x * q0 + st1.y * q1);
    if (lane_id == 0) raw_out_head[vi1] = ov1;
  }
}

__device__ __forceinline__ float halfwave32_sum(float v) {
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 8);
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 2);
  v += __shfl_xor(v, 1);
  return v;
}

// 1-block-per-head 32-lane float4 (128-bit coalesced) fused GDN decode + gated RMSNorm
__global__ void dcu_qwen35_gdn_decode_fused_kernel(
    const hip_bfloat16* __restrict__ qkv_conv,
    const hip_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const hip_bfloat16* __restrict__ gated_norm_w,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    hip_bfloat16* __restrict__ out_normed,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_active_rows,
    float eps,
    int use_sigmoid_gate) {
  const int v_head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (v_head >= n_v_heads || row >= num_active_rows) {
    return;
  }
  const int k_head = v_head / (n_v_heads / n_k_heads);
  const int slot = req_slots[row];
  const bool reset_state = (positions[row] == 0);
  float* state_head =
      ssm_state +
      (static_cast<size_t>(slot) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
          (128u * 128u);

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_out[128];
  __shared__ float s_wave[4];
  __shared__ float s_scalar[2];

  gdn_load_qkb_lds(
      row, v_head, k_head, qkv_conv, qkvzba, a_log, dt_bias, stride_qkvzba, n_k_heads, n_v_heads,
      s_q, s_k, s_wave, s_scalar);

  const int tid = static_cast<int>(threadIdx.x);
  const int hw_id = tid >> 5;
  const int lane32 = tid & 31;
  const float beta = s_scalar[0];
  const float decay = s_scalar[1];
  const float4 k4 = reinterpret_cast<const float4*>(s_k)[lane32];
  const float4 q4 = reinterpret_cast<const float4*>(s_q)[lane32];

  const int q_dim = n_k_heads * 128;
  const int v_dim = n_v_heads * 128;
  const int conv_dim = q_dim * 2 + v_dim;
  const hip_bfloat16* v_ptr =
      qkv_conv + static_cast<size_t>(row) * static_cast<size_t>(conv_dim) +
      static_cast<size_t>(q_dim * 2 + v_head * 128);

  // 32-lane float4 (128-bit coalesced) + 2x row-pipelined, zero shfl_xor(32) ds_bpermute.
  for (int vi0 = hw_id; vi0 < 128; vi0 += 16) {
    const int vi1 = vi0 + 8;
    float4* st_row0 = reinterpret_cast<float4*>(state_head + static_cast<size_t>(vi0) * 128u);
    float4* st_row1 = reinterpret_cast<float4*>(state_head + static_cast<size_t>(vi1) * 128u);
    float4 st0 = reset_state ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : st_row0[lane32];
    float4 st1 = reset_state ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : st_row1[lane32];
    const float v_val0 = static_cast<float>(v_ptr[vi0]);
    const float v_val1 = static_cast<float>(v_ptr[vi1]);

    st0.x *= decay; st0.y *= decay; st0.z *= decay; st0.w *= decay;
    const float kv0 = halfwave32_sum(st0.x * k4.x + st0.y * k4.y + st0.z * k4.z + st0.w * k4.w);
    const float d0 = (v_val0 - kv0) * beta;
    st0.x = fmaf(d0, k4.x, st0.x); st0.y = fmaf(d0, k4.y, st0.y);
    st0.z = fmaf(d0, k4.z, st0.z); st0.w = fmaf(d0, k4.w, st0.w);
    st_row0[lane32] = st0;
    const float ov0 = halfwave32_sum(st0.x * q4.x + st0.y * q4.y + st0.z * q4.z + st0.w * q4.w);
    if (lane32 == 0) s_out[vi0] = ov0;

    st1.x *= decay; st1.y *= decay; st1.z *= decay; st1.w *= decay;
    const float kv1 = halfwave32_sum(st1.x * k4.x + st1.y * k4.y + st1.z * k4.z + st1.w * k4.w);
    const float d1 = (v_val1 - kv1) * beta;
    st1.x = fmaf(d1, k4.x, st1.x); st1.y = fmaf(d1, k4.y, st1.y);
    st1.z = fmaf(d1, k4.z, st1.z); st1.w = fmaf(d1, k4.w, st1.w);
    st_row1[lane32] = st1;
    const float ov1 = halfwave32_sum(st1.x * q4.x + st1.y * q4.y + st1.z * q4.z + st1.w * q4.w);
    if (lane32 == 0) s_out[vi1] = ov1;
  }
  __syncthreads();

  if (tid < 128) {
    const float x = s_out[tid];
    const float xsq = halfwave32_sum(x * x);
    if ((tid & 31) == 0) s_wave[tid >> 5] = xsq;
  }
  __syncthreads();

  if (tid < 128) {
    const float inv_rms = rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) * (1.0f / 128.0f) + eps);
    const float x = s_out[tid];
    const float w = static_cast<float>(gated_norm_w[tid]);
    const hip_bfloat16* qkv_row =
        qkvzba + static_cast<size_t>(row) * static_cast<size_t>(stride_qkvzba);
    const float z = static_cast<float>(qkv_row[conv_dim + v_head * 128 + tid]);
    const float normed = static_cast<float>(hip_bfloat16(x * inv_rms)) * w;
    const float gate_v = use_sigmoid_gate ? sigmoid_f32(z) : silu_f32(z);
    out_normed[static_cast<size_t>(row) * static_cast<size_t>(v_dim) +
               static_cast<size_t>(v_head) * 128u + static_cast<size_t>(tid)] =
        hip_bfloat16(normed * gate_v);
  }
}

// Register-resident 4-block-per-head GDN prefill:
// Holds 8 V-rows x 2 K-cols = 16 floats per thread in VGPRs across the entire
// prompt sequence (zero HBM ssm_state traffic inside the token loop!).
__global__ void dcu_qwen35_gdn_prefill_reg_kernel(
    const hip_bfloat16* __restrict__ qkv_conv,
    const hip_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    float* __restrict__ gdn_raw_out,
    const int32_t* __restrict__ save_slot_ids,
    float* __restrict__ cached_ssm_state,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_seqs) {
  const int v_head = static_cast<int>(blockIdx.x) >> 2;
  const int v_blk = static_cast<int>(blockIdx.x) & 3;
  const int seq = static_cast<int>(blockIdx.y);
  if (v_head >= n_v_heads || seq >= num_seqs) {
    return;
  }
  const int q_start = query_start_loc[seq];
  const int q_end = query_start_loc[seq + 1];
  if (q_start >= q_end) {
    return;
  }
  const int k_head = v_head / (n_v_heads / n_k_heads);
  const int slot = req_slots[q_start];
  const bool reset_initial = (positions[q_start] == 0);
  float* state_head =
      ssm_state +
      (static_cast<size_t>(slot) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
          (128u * 128u);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const int vi_base = v_blk * 32 + wave_id * 8;

  // Load 8 V-rows into VGPRs once before sequence loop (zero-init on fresh prefill).
  float st0[8];
  float st1[8];
  if (reset_initial) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      st0[r] = 0.0f;
      st1[r] = 0.0f;
    }
  } else {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float2* st_row2 =
          reinterpret_cast<const float2*>(state_head + static_cast<size_t>(vi_base + r) * 128u);
      const float2 st = st_row2[lane_id];
      st0[r] = st.x;
      st1[r] = st.y;
    }
  }

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_wave[4];
  __shared__ float s_scalar[2];

  const int q_dim = n_k_heads * 128;
  const int conv_dim = q_dim * 2 + n_v_heads * 128;

  for (int row = q_start; row < q_end; ++row) {
    gdn_load_qkb_lds(
        row, v_head, k_head, qkv_conv, qkvzba, a_log, dt_bias, stride_qkvzba, n_k_heads, n_v_heads,
        s_q, s_k, s_wave, s_scalar);

    const float beta = s_scalar[0];
    const float decay = s_scalar[1];
    const float k0 = s_k[lane_id * 2];
    const float k1 = s_k[lane_id * 2 + 1];
    const float q0 = s_q[lane_id * 2];
    const float q1 = s_q[lane_id * 2 + 1];

    const hip_bfloat16* v_ptr =
        qkv_conv + static_cast<size_t>(row) * static_cast<size_t>(conv_dim) +
        static_cast<size_t>(q_dim * 2 + v_head * 128);
    float* raw_out_head =
        gdn_raw_out +
        (static_cast<size_t>(row) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
            128u;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      st0[r] *= decay;
      st1[r] *= decay;
      const float kv_mem = wave64_sum(st0[r] * k0 + st1[r] * k1);
      const float v_val = static_cast<float>(v_ptr[vi_base + r]);
      const float delta = (v_val - kv_mem) * beta;
      st0[r] = fmaf(delta, k0, st0[r]);
      st1[r] = fmaf(delta, k1, st1[r]);
      const float ov = wave64_sum(st0[r] * q0 + st1[r] * q1);
      if (lane_id == 0) {
        raw_out_head[vi_base + r] = ov;
      }
    }
    if (save_slot_ids != nullptr && cached_ssm_state != nullptr) {
      const int s_slot = save_slot_ids[row];
      if (s_slot >= 0) {
        float* dst_head =
            cached_ssm_state +
            (static_cast<size_t>(s_slot) * static_cast<size_t>(n_v_heads) +
             static_cast<size_t>(v_head)) *
                (128u * 128u);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          float2* dst_row2 =
              reinterpret_cast<float2*>(dst_head + static_cast<size_t>(vi_base + r) * 128u);
          dst_row2[lane_id] = make_float2(st0[r], st1[r]);
        }
      }
    }
    __syncthreads();
  }

  // Write final state once after sequence loop.
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    float2* st_row2 =
        reinterpret_cast<float2*>(state_head + static_cast<size_t>(vi_base + r) * 128u);
    st_row2[lane_id] = make_float2(st0[r], st1[r]);
  }
}

// High-occupancy 16-block-per-head register-resident GDN prefill/verify kernel (num_seqs <= 16).
// Each Wave64 holds 2 V-rows (4 VGPRs -> zero spill, 4x CU utilization at B=1..8 MTP-3 verify).
// Bitwise identical recurrence and checkpoint save semantics to dcu_qwen35_gdn_prefill_reg_kernel.
__global__ void dcu_qwen35_gdn_prefill_reg_splitv_kernel(
    const hip_bfloat16* __restrict__ qkv_conv,
    const hip_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    float* __restrict__ gdn_raw_out,
    const int32_t* __restrict__ save_slot_ids,
    float* __restrict__ cached_ssm_state,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_seqs) {
  const int v_head = static_cast<int>(blockIdx.x) >> 4;
  const int v_blk = static_cast<int>(blockIdx.x) & 15;
  const int seq = static_cast<int>(blockIdx.y);
  if (v_head >= n_v_heads || seq >= num_seqs) {
    return;
  }
  const int q_start = query_start_loc[seq];
  const int q_end = query_start_loc[seq + 1];
  if (q_start >= q_end) {
    return;
  }
  const int k_head = v_head / (n_v_heads / n_k_heads);
  const int slot = req_slots[q_start];
  const bool reset_initial = (positions[q_start] == 0);
  float* state_head =
      ssm_state +
      (static_cast<size_t>(slot) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
          (128u * 128u);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const int vi0 = v_blk * 8 + wave_id * 2;
  const int vi1 = vi0 + 1;

  float2 st0 = reset_initial
      ? make_float2(0.0f, 0.0f)
      : reinterpret_cast<const float2*>(state_head + static_cast<size_t>(vi0) * 128u)[lane_id];
  float2 st1 = reset_initial
      ? make_float2(0.0f, 0.0f)
      : reinterpret_cast<const float2*>(state_head + static_cast<size_t>(vi1) * 128u)[lane_id];

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_wave[4];
  __shared__ float s_scalar[2];

  const int q_dim = n_k_heads * 128;
  const int conv_dim = q_dim * 2 + n_v_heads * 128;

  for (int row = q_start; row < q_end; ++row) {
    gdn_load_qkb_lds(
        row, v_head, k_head, qkv_conv, qkvzba, a_log, dt_bias, stride_qkvzba, n_k_heads, n_v_heads,
        s_q, s_k, s_wave, s_scalar);

    const float beta = s_scalar[0];
    const float decay = s_scalar[1];
    const float k0 = s_k[lane_id * 2];
    const float k1 = s_k[lane_id * 2 + 1];
    const float q0 = s_q[lane_id * 2];
    const float q1 = s_q[lane_id * 2 + 1];

    const hip_bfloat16* v_ptr =
        qkv_conv + static_cast<size_t>(row) * static_cast<size_t>(conv_dim) +
        static_cast<size_t>(q_dim * 2 + v_head * 128);
    float* raw_out_head =
        gdn_raw_out +
        (static_cast<size_t>(row) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
            128u;

    const float v0 = static_cast<float>(v_ptr[vi0]);
    const float v1 = static_cast<float>(v_ptr[vi1]);

    st0.x *= decay;
    st0.y *= decay;
    const float kv_mem0 = wave64_sum(st0.x * k0 + st0.y * k1);
    const float delta0 = (v0 - kv_mem0) * beta;
    st0.x = fmaf(delta0, k0, st0.x);
    st0.y = fmaf(delta0, k1, st0.y);
    const float ov0 = wave64_sum(st0.x * q0 + st0.y * q1);
    if (lane_id == 0) raw_out_head[vi0] = ov0;

    st1.x *= decay;
    st1.y *= decay;
    const float kv_mem1 = wave64_sum(st1.x * k0 + st1.y * k1);
    const float delta1 = (v1 - kv_mem1) * beta;
    st1.x = fmaf(delta1, k0, st1.x);
    st1.y = fmaf(delta1, k1, st1.y);
    const float ov1 = wave64_sum(st1.x * q0 + st1.y * q1);
    if (lane_id == 0) raw_out_head[vi1] = ov1;

    if (save_slot_ids != nullptr && cached_ssm_state != nullptr) {
      const int s_slot = save_slot_ids[row];
      if (s_slot >= 0) {
        float* dst_head =
            cached_ssm_state +
            (static_cast<size_t>(s_slot) * static_cast<size_t>(n_v_heads) +
             static_cast<size_t>(v_head)) *
                (128u * 128u);
        reinterpret_cast<float2*>(dst_head + static_cast<size_t>(vi0) * 128u)[lane_id] = st0;
        reinterpret_cast<float2*>(dst_head + static_cast<size_t>(vi1) * 128u)[lane_id] = st1;
      }
    }
    __syncthreads();
  }

  reinterpret_cast<float2*>(state_head + static_cast<size_t>(vi0) * 128u)[lane_id] = st0;
  reinterpret_cast<float2*>(state_head + static_cast<size_t>(vi1) * 128u)[lane_id] = st1;
}

// ============================================================================
// 2e. Chunkwise WY Parallel GDN Prefill Helpers (chunk_size = 64, Wave64):
//     - wy_prep_64: L2-norm Q/K + Hillis-Steele Wave64 prefix-sum gcum + scaled
//       BF16 chunk tensors for hipblasLt Matrix Core bmm.
//     - wy_inv64_and_mask: 1-Wave64 LDS unit-lower-triangular inversion
//       T = (I + A)^{-1} + causal decay mask on QK^T.
//     - gated_rmsnorm_wy: fused [B, H, L, 128] -> [B*L, H*128] gated RMSNorm.
// ============================================================================
__global__ void dcu_qwen35_gdn_wy_prep_64_kernel(
    const hip_bfloat16* __restrict__ qkv_conv,
    const hip_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_out,
    hip_bfloat16* __restrict__ rhs_uw_out,
    hip_bfloat16* __restrict__ q_scaled_out,
    hip_bfloat16* __restrict__ k_scaled_out,
    float* __restrict__ beta_out,
    float* __restrict__ gcum_out,
    float* __restrict__ g_chunk_decay_out,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_seqs,
    int seq_len,
    int num_chunks) {
  const int chunk_global = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int total_chunks = num_seqs * n_v_heads * num_chunks;
  if (chunk_global >= total_chunks || lane >= 64) {
    return;
  }
  const int chunk_idx = chunk_global % num_chunks;
  const int bh = chunk_global / num_chunks;
  const int seq = bh / n_v_heads;
  const int v_head = bh % n_v_heads;
  const int k_head = v_head / (n_v_heads / n_k_heads);

  const int q_dim = n_k_heads * 128;
  const int v_dim = n_v_heads * 128;
  const int conv_dim = q_dim * 2 + v_dim;
  const int b_off = conv_dim + v_dim;
  const int a_off = b_off + n_v_heads;

  // Lane `t` (0..63) computes beta[t], g[t], and Hillis-Steele Wave64 prefix sum gcum[t].
  const int row_t = seq * seq_len + chunk_idx * 64 + lane;
  const hip_bfloat16* qkv_row_t =
      qkvzba + static_cast<size_t>(row_t) * static_cast<size_t>(stride_qkvzba);
  const float b_raw = static_cast<float>(qkv_row_t[b_off + v_head]);
  const float a_raw = static_cast<float>(qkv_row_t[a_off + v_head]);
  const float neg_a = -expf(a_log[v_head]);
  const float sp_in = a_raw + dt_bias[v_head];
  const float softplus = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
  const float beta_t = sigmoid_f32(b_raw);
  const float g_t = neg_a * softplus;

  float gcum = g_t;
  #pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
    const float prev = __shfl_up(gcum, offset, 64);
    if (lane >= offset) {
      gcum += prev;
    }
  }

  __shared__ float s_beta[64];
  __shared__ float s_gcum[64];
  s_beta[lane] = beta_t;
  s_gcum[lane] = gcum;
  beta_out[static_cast<size_t>(chunk_global) * 64u + static_cast<size_t>(lane)] = beta_t;
  gcum_out[static_cast<size_t>(chunk_global) * 64u + static_cast<size_t>(lane)] = gcum;
  if (lane == 63) {
    g_chunk_decay_out[chunk_global] = expf(gcum);
  }
  __syncthreads();

  const float g_end = s_gcum[63];
  const size_t chunk_128_base = static_cast<size_t>(chunk_global) * (64u * 128u);
  const size_t chunk_256_base = static_cast<size_t>(chunk_global) * (64u * 256u);

  for (int t = 0; t < 64; ++t) {
    const int row = seq * seq_len + chunk_idx * 64 + t;
    const hip_bfloat16* conv_row =
        qkv_conv + static_cast<size_t>(row) * static_cast<size_t>(conv_dim);

    const float q0_raw = static_cast<float>(conv_row[k_head * 128 + lane]);
    const float q1_raw = static_cast<float>(conv_row[k_head * 128 + lane + 64]);
    const float q_inv =
        rsqrtf(wave64_sum(q0_raw * q0_raw + q1_raw * q1_raw) + 1.0e-6f) * 0.08838834764831845f;
    const float q0 = q0_raw * q_inv;
    const float q1 = q1_raw * q_inv;

    const float k0_raw = static_cast<float>(conv_row[q_dim + k_head * 128 + lane]);
    const float k1_raw = static_cast<float>(conv_row[q_dim + k_head * 128 + lane + 64]);
    const float k_inv = rsqrtf(wave64_sum(k0_raw * k0_raw + k1_raw * k1_raw) + 1.0e-6f);
    const float k0 = k0_raw * k_inv;
    const float k1 = k1_raw * k_inv;

    const float v0 = static_cast<float>(conv_row[q_dim * 2 + v_head * 128 + lane]);
    const float v1 = static_cast<float>(conv_row[q_dim * 2 + v_head * 128 + lane + 64]);

    const float bt = s_beta[t];
    const float gt = s_gcum[t];
    const float exp_gt = expf(gt);
    const float exp_kend = expf(fminf(g_end - gt, 0.0f));
    const float bw = bt * exp_gt;

    const size_t off128 = chunk_128_base + static_cast<size_t>(t) * 128u;
    const size_t off256 = chunk_256_base + static_cast<size_t>(t) * 256u;

    q_out[off128 + lane] = hip_bfloat16(q0);
    q_out[off128 + lane + 64] = hip_bfloat16(q1);
    k_out[off128 + lane] = hip_bfloat16(k0);
    k_out[off128 + lane + 64] = hip_bfloat16(k1);

    q_scaled_out[off128 + lane] = hip_bfloat16(q0 * exp_gt);
    q_scaled_out[off128 + lane + 64] = hip_bfloat16(q1 * exp_gt);
    k_scaled_out[off128 + lane] = hip_bfloat16(k0 * exp_kend);
    k_scaled_out[off128 + lane + 64] = hip_bfloat16(k1 * exp_kend);

    // Pack [rhs_u (0..127), rhs_w (128..255)] into single [BH*N, 64, 256] tensor for 1 bmm.
    rhs_uw_out[off256 + lane] = hip_bfloat16(v0 * bt);
    rhs_uw_out[off256 + lane + 64] = hip_bfloat16(v1 * bt);
    rhs_uw_out[off256 + 128 + lane] = hip_bfloat16(k0 * bw);
    rhs_uw_out[off256 + 128 + lane + 64] = hip_bfloat16(k1 * bw);
  }
}

__global__ void dcu_qwen35_wy_inv64_and_mask_kernel(
    const hip_bfloat16* __restrict__ kk_in,
    hip_bfloat16* __restrict__ qk_inout,
    const float* __restrict__ beta_in,
    const float* __restrict__ gcum_in,
    hip_bfloat16* __restrict__ t_out,
    int total_chunks) {
  const int chunk_global = static_cast<int>(blockIdx.x);
  if (chunk_global >= total_chunks) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;

  // 2x32 Schur-complement inversion: T00 & T11 inverted in parallel by 2 half-waves (4x fewer FMAs),
  // then M = A10 * T00 and T10 = -T11 * M across all 256 threads.
  __shared__ float s_A[64][64];
  __shared__ float s_M[32][32];
  __shared__ float s_g[64];
  __shared__ float s_b[64];

  if (tid < 64) {
    s_g[tid] = gcum_in[static_cast<size_t>(chunk_global) * 64u + static_cast<size_t>(tid)];
    s_b[tid] = beta_in[static_cast<size_t>(chunk_global) * 64u + static_cast<size_t>(tid)];
  }
  __syncthreads();

  const size_t mat_base = static_cast<size_t>(chunk_global) * 4096u;
  const hip_bfloat16* kk_ptr = kk_in + mat_base;
  hip_bfloat16* qk_ptr = qk_inout + mat_base;
  hip_bfloat16* t_ptr = t_out + mat_base;

  const float gc = s_g[lane];
  const int r_start = wave * 16;
  #pragma unroll
  for (int dr = 0; dr < 16; ++dr) {
    const int r = r_start + dr;
    const int idx = r * 64 + lane;
    if (lane <= r) {
      const float decay = expf(fminf(s_g[r] - gc, 0.0f));
      qk_ptr[idx] = hip_bfloat16(static_cast<float>(qk_ptr[idx]) * decay);
      s_A[r][lane] = (lane < r) ? (static_cast<float>(kk_ptr[idx]) * decay * s_b[r]) : 0.0f;
    } else {
      qk_ptr[idx] = hip_bfloat16(0.0f);
      s_A[r][lane] = 0.0f;
    }
  }
  __syncthreads();

  if (wave < 2 && lane < 32) {
    const int off = wave * 32;
    s_A[off + 0][off + lane] = (lane == 0) ? 1.0f : 0.0f;
    for (int r = 1; r < 32; ++r) {
      const float a_rc = s_A[off + r][off + lane];
      float sum = 0.0f;
      for (int j = 0; j < r; ++j) {
        const float a_rj = __shfl(a_rc, j);
        sum = fmaf(a_rj, s_A[off + j][off + lane], sum);
      }
      s_A[off + r][off + lane] = (lane < r) ? -sum : ((lane == r) ? 1.0f : 0.0f);
    }
  }
  __syncthreads();

  {
    const int col = tid & 31;
    const int row_grp = tid >> 5;
    #pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int i = row_grp * 4 + dr;
      float sum = 0.0f;
      for (int k = col; k < 32; ++k) {
        sum = fmaf(s_A[32 + i][k], s_A[k][col], sum);
      }
      s_M[i][col] = sum;
    }
  }
  __syncthreads();

  {
    const int col = tid & 31;
    const int row_grp = tid >> 5;
    #pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int i = row_grp * 4 + dr;
      float sum = 0.0f;
      for (int k = 0; k <= i; ++k) {
        sum = fmaf(s_A[32 + i][32 + k], s_M[k][col], sum);
      }
      s_A[32 + i][col] = -sum;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int dr = 0; dr < 16; ++dr) {
    const int r = r_start + dr;
    t_ptr[r * 64 + lane] = hip_bfloat16(s_A[r][lane]);
  }
}

__global__ void dcu_qwen35_gated_rmsnorm_wy_bf16_kernel(
    const hip_bfloat16* __restrict__ o_wy_bf16,
    const hip_bfloat16* __restrict__ qkvzba,
    const hip_bfloat16* __restrict__ gated_norm_w,
    hip_bfloat16* __restrict__ out_normed,
    int stride_qkvzba,
    int conv_dim,
    int n_v_heads,
    int seq_len,
    int total_rows,
    float eps,
    int use_sigmoid_gate) {
  const int v_head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (v_head >= n_v_heads || row >= total_rows || lane >= 64) {
    return;
  }
  const int seq = row / seq_len;
  const int pos = row % seq_len;
  const size_t wy_off =
      ((static_cast<size_t>(seq) * static_cast<size_t>(n_v_heads) + static_cast<size_t>(v_head)) *
           static_cast<size_t>(seq_len) +
       static_cast<size_t>(pos)) *
      128u;
  const float x0 = static_cast<float>(o_wy_bf16[wy_off + static_cast<size_t>(lane)]);
  const float x1 = static_cast<float>(o_wy_bf16[wy_off + static_cast<size_t>(lane + 64)]);
  const float xsq = wave64_sum(x0 * x0 + x1 * x1);
  const float inv_rms = rsqrtf(xsq * (1.0f / 128.0f) + eps);

  const hip_bfloat16* z_ptr =
      qkvzba + static_cast<size_t>(row) * static_cast<size_t>(stride_qkvzba) +
      static_cast<size_t>(conv_dim) + static_cast<size_t>(v_head) * 128u;
  const float w0 = static_cast<float>(gated_norm_w[lane]);
  const float w1 = static_cast<float>(gated_norm_w[lane + 64]);
  const float z0 = static_cast<float>(z_ptr[lane]);
  const float z1 = static_cast<float>(z_ptr[lane + 64]);

  const float g0 = use_sigmoid_gate ? sigmoid_f32(z0) : silu_f32(z0);
  const float g1 = use_sigmoid_gate ? sigmoid_f32(z1) : silu_f32(z1);
  const float o0 = static_cast<float>(hip_bfloat16(x0 * inv_rms)) * w0 * g0;
  const float o1 = static_cast<float>(hip_bfloat16(x1 * inv_rms)) * w1 * g1;

  const int v_dim = n_v_heads * 128;
  hip_bfloat16* out_ptr =
      out_normed + static_cast<size_t>(row) * static_cast<size_t>(v_dim) +
      static_cast<size_t>(v_head) * 128u;
  out_ptr[lane] = hip_bfloat16(o0);
  out_ptr[lane + 64] = hip_bfloat16(o1);
}

// ============================================================================
// 3. Full Attention Prologue: QK Zero-Centered RMSNorm + Partial RoPE(64) +
//    Gate Split + Paged KV Scatter (+ optional contiguous K/V prefill output)
// ============================================================================
__global__ void dcu_qwen35_attn_prologue_kernel(
    const hip_bfloat16* __restrict__ qkv_all,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ gate_out,
    hip_bfloat16* __restrict__ k_cache,
    hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ k_contig_out,
    hip_bfloat16* __restrict__ v_contig_out,
    int n_kv_heads,
    int n_q_per_kv,
    int num_pages_alloc,
    int page_size,
    int num_active_rows,
    float eps) {
  const int row = static_cast<int>(blockIdx.y);
  const int gid = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (row >= num_active_rows || d >= 256) {
    return;
  }
  const int items_per_kv = n_q_per_kv + 1;
  const int kv_h = gid / items_per_kv;
  const int local_item = gid % items_per_kv;
  const int qkv_group_dim = n_q_per_kv * 512 + 512;
  const hip_bfloat16* group_base =
      qkv_all +
      (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kv_h)) *
          static_cast<size_t>(qkv_group_dim);
  const int pos = positions[row];

  __shared__ float s_vec[256];
  __shared__ float s_wave[4];

  if (local_item < n_q_per_kv) {
    const int q_head = kv_h * n_q_per_kv + local_item;
    const hip_bfloat16* base = group_base + local_item * 512;
    const float qv = static_cast<float>(base[d]);
    const hip_bfloat16 gv = base[256 + d];
    const float sq = wave64_sum(qv * qv);
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float inv_rms =
        rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) * (1.0f / 256.0f) + eps);
    const float qn = qv * inv_rms * (1.0f + static_cast<float>(q_norm_w[d]));
    s_vec[d] = qn;
    __syncthreads();

    float q_final = s_vec[d];
    if (d < 32) {
      const float c = cos_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      const float s = sin_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      q_final = s_vec[d] * c - s_vec[d + 32] * s;
    } else if (d < 64) {
      const float c = cos_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      const float s = sin_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      q_final = s_vec[d] * c + s_vec[d - 32] * s;
    }
    const size_t out_off =
        (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads * n_q_per_kv) +
         static_cast<size_t>(q_head)) *
        256u;
    q_out[out_off + d] = hip_bfloat16(q_final);
    gate_out[out_off + d] = gv;
  } else {
    const int kv_slot = slot_mapping[row];
    if (kv_slot < 0) {
      return;
    }
    const int page_id = kv_slot / page_size;
    const int page_off = kv_slot % page_size;
    const hip_bfloat16* k_base = group_base + n_q_per_kv * 512;
    const hip_bfloat16* v_base = k_base + 256;
    const float kv = static_cast<float>(k_base[d]);
    const float sq = wave64_sum(kv * kv);
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float inv_rms =
        rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) * (1.0f / 256.0f) + eps);
    const float kn = kv * inv_rms * (1.0f + static_cast<float>(k_norm_w[d]));
    s_vec[d] = kn;
    __syncthreads();

    float k_final = s_vec[d];
    if (d < 32) {
      const float c = cos_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      const float s = sin_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      k_final = s_vec[d] * c - s_vec[d + 32] * s;
    } else if (d < 64) {
      const float c = cos_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      const float s = sin_table[static_cast<size_t>(pos) * 64u + static_cast<size_t>(d)];
      k_final = s_vec[d] * c + s_vec[d - 32] * s;
    }
    const size_t kv_off =
        ((static_cast<size_t>(kv_h) * static_cast<size_t>(num_pages_alloc) +
          static_cast<size_t>(page_id)) *
             static_cast<size_t>(page_size) +
         static_cast<size_t>(page_off)) *
        256u;
    const hip_bfloat16 kf_bf16 = hip_bfloat16(k_final);
    const hip_bfloat16 vf_bf16 = v_base[d];
    k_cache[kv_off + d] = kf_bf16;
    v_cache[kv_off + d] = vf_bf16;
    if (k_contig_out != nullptr && v_contig_out != nullptr) {
      const size_t c_off =
          (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) +
           static_cast<size_t>(kv_h)) *
          256u;
      k_contig_out[c_off + d] = kf_bf16;
      v_contig_out[c_off + d] = vf_bf16;
    }
  }
}

// Fused [B, n_q_heads, L, 256] SDPA output -> sigmoid(gate) -> [B*L, n_q_heads*256]
__global__ void dcu_qwen35_apply_gate_transpose_kernel(
    const hip_bfloat16* __restrict__ sdpa_out,
    const hip_bfloat16* __restrict__ gate_all,
    hip_bfloat16* __restrict__ attn_out,
    int n_q_heads,
    int seq_len,
    int total_rows) {
  const int q_h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_h >= n_q_heads || row >= total_rows || lane >= 64) {
    return;
  }
  const int seq = row / seq_len;
  const int pos = row % seq_len;
  const size_t sdpa_off2 =
      ((static_cast<size_t>(seq) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) *
           static_cast<size_t>(seq_len) +
       static_cast<size_t>(pos)) *
      64u;
  const size_t row_off2 =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) * 64u;
  const uint2 o_u2 = (reinterpret_cast<const uint2*>(sdpa_out) + sdpa_off2)[lane];
  const uint2 g_u2 = (reinterpret_cast<const uint2*>(gate_all) + row_off2)[lane];
  const hip_bfloat16* ob = reinterpret_cast<const hip_bfloat16*>(&o_u2);
  const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&g_u2);
  uint2 res_u2;
  hip_bfloat16* rb = reinterpret_cast<hip_bfloat16*>(&res_u2);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    rb[j] = hip_bfloat16(static_cast<float>(ob[j]) * sigmoid_f32(static_cast<float>(gb[j])));
  }
  (reinterpret_cast<uint2*>(attn_out) + row_off2)[lane] = res_u2;
}

// ============================================================================
// 4. Wave64 uint2 Zero-Barrier FlashDecoding Split-K Paged GQA (head_dim = 256)
//    64 lanes x 4 BF16/lane = 256 dims -> 1 Wave64 holds entire Q/K/V/acc in
//    registers with ZERO __syncthreads() inside the KV token loop!
// ============================================================================
// 4-Q-Head KV-Shared Wave64 Split-K Paged GQA Decode (n_q_per_kv == 4):
// Loads K and V ONCE from HBM and shares them across all 4 Q heads of kv_h in
// registers -> 4x lower KV HBM traffic at M=8..64!
__global__ void dcu_qwen35_paged_gqa_decode_kv4_splitk_kernel(
    const hip_bfloat16* __restrict__ q_all,
    const hip_bfloat16* __restrict__ gate_all,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_acc,
    hip_bfloat16* __restrict__ attn_out,
    int n_kv_heads,
    int max_pages_per_seq,
    int num_pages_alloc,
    int page_size,
    int num_active_rows,
    int num_splits) {
  const int kv_h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int split_id = static_cast<int>(blockIdx.z);
  if (kv_h >= n_kv_heads || row >= num_active_rows || split_id >= num_splits) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int n_q_heads = n_kv_heads * 4;
  const int q_base = kv_h * 4;

  const int seq_len = seq_lens[row];
  const int chunk = (seq_len + num_splits - 1) / num_splits;
  const int t_start = split_id * chunk;
  const int t_end = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;

  if (t_start >= t_end) {
    if (num_splits > 1) {
      #pragma unroll
      for (int qg = 0; qg < 4; ++qg) {
        const size_t split_idx =
            (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
             static_cast<size_t>(q_base + qg)) *
                static_cast<size_t>(num_splits) +
            static_cast<size_t>(split_id);
        if (tid == 0) {
          split_m[split_idx] = -1.0e30f;
          split_l[split_idx] = 0.0f;
        }
        if (wave_id == 0) {
          reinterpret_cast<float4*>(split_acc + split_idx * 256u)[lane] =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    } else if (wave_id == 0) {
      #pragma unroll
      for (int qg = 0; qg < 4; ++qg) {
        const size_t q_off2 =
            (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
             static_cast<size_t>(q_base + qg)) *
            64u;
        (reinterpret_cast<uint2*>(attn_out) + q_off2)[lane] = make_uint2(0u, 0u);
      }
    }
    return;
  }

  float qv[4][4];
  #pragma unroll
  for (int qg = 0; qg < 4; ++qg) {
    const size_t q_off2 =
        (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
         static_cast<size_t>(q_base + qg)) *
        64u;
    const uint2 q_u2 = (reinterpret_cast<const uint2*>(q_all) + q_off2)[lane];
    const hip_bfloat16* qb = reinterpret_cast<const hip_bfloat16*>(&q_u2);
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;
    qv[qg][0] = static_cast<float>(qb[0]) * kScaleLog2E;
    qv[qg][1] = static_cast<float>(qb[1]) * kScaleLog2E;
    qv[qg][2] = static_cast<float>(qb[2]) * kScaleLog2E;
    qv[qg][3] = static_cast<float>(qb[3]) * kScaleLog2E;
  }

  const int32_t* bt_row =
      block_table + static_cast<size_t>(row) * static_cast<size_t>(max_pages_per_seq);
  const size_t kv_head_base2 =
      static_cast<size_t>(kv_h) * static_cast<size_t>(num_pages_alloc) *
      static_cast<size_t>(page_size) * 64u;
  const uint2* k_cache2 = reinterpret_cast<const uint2*>(k_cache) + kv_head_base2;
  const uint2* v_cache2 = reinterpret_cast<const uint2*>(v_cache) + kv_head_base2;

  float m_w[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
  float l_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4][4] = {
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
  };
  constexpr float kScale = 0.0625f;

  for (int t = t_start + wave_id; t < t_end; t += 4) {
    const int page_id = bt_row[t / page_size];
    const int page_off = t % page_size;
    const size_t kv_off2 =
        (static_cast<size_t>(page_id) * static_cast<size_t>(page_size) +
         static_cast<size_t>(page_off)) *
        64u;
    const uint2 k_u2 = k_cache2[kv_off2 + static_cast<size_t>(lane)];
    const hip_bfloat16* kb = reinterpret_cast<const hip_bfloat16*>(&k_u2);
    const float k0 = static_cast<float>(kb[0]);
    const float k1 = static_cast<float>(kb[1]);
    const float k2 = static_cast<float>(kb[2]);
    const float k3 = static_cast<float>(kb[3]);

    const uint2 v_u2 = v_cache2[kv_off2 + static_cast<size_t>(lane)];
    const hip_bfloat16* vb = reinterpret_cast<const hip_bfloat16*>(&v_u2);
    const float v0 = static_cast<float>(vb[0]);
    const float v1 = static_cast<float>(vb[1]);
    const float v2 = static_cast<float>(vb[2]);
    const float v3 = static_cast<float>(vb[3]);

    #pragma unroll
    for (int qg = 0; qg < 4; ++qg) {
      const float score = wave64_sum(qv[qg][0] * k0 + qv[qg][1] * k1 + qv[qg][2] * k2 + qv[qg][3] * k3);
      if (score > m_w[qg]) {
        const float alpha = (l_w[qg] > 0.0f) ? exp2f(m_w[qg] - score) : 0.0f;
        acc[qg][0] = fmaf(acc[qg][0], alpha, v0);
        acc[qg][1] = fmaf(acc[qg][1], alpha, v1);
        acc[qg][2] = fmaf(acc[qg][2], alpha, v2);
        acc[qg][3] = fmaf(acc[qg][3], alpha, v3);
        l_w[qg] = fmaf(l_w[qg], alpha, 1.0f);
        m_w[qg] = score;
      } else {
        const float p = exp2f(score - m_w[qg]);
        acc[qg][0] = fmaf(p, v0, acc[qg][0]);
        acc[qg][1] = fmaf(p, v1, acc[qg][1]);
        acc[qg][2] = fmaf(p, v2, acc[qg][2]);
        acc[qg][3] = fmaf(p, v3, acc[qg][3]);
        l_w[qg] += p;
      }
    }
  }

  __shared__ float s_m[4][4];
  __shared__ float s_l[4][4];
  __shared__ float4 s_acc[4][4][64];

  #pragma unroll
  for (int qg = 0; qg < 4; ++qg) {
    if (lane == 0) {
      s_m[qg][wave_id] = m_w[qg];
      s_l[qg][wave_id] = l_w[qg];
    }
    s_acc[qg][wave_id][lane] = make_float4(acc[qg][0], acc[qg][1], acc[qg][2], acc[qg][3]);
  }
  __syncthreads();

  // Each of the 4 waves merges one of the 4 Q heads in parallel!
  const int qg = wave_id;
  float m_blk = -1.0e30f;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (s_l[qg][w] > 0.0f && s_m[qg][w] > m_blk) {
      m_blk = s_m[qg][w];
    }
  }
  float l_blk = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float lw = s_l[qg][w];
    if (lw > 0.0f) {
      const float sc = exp2f(s_m[qg][w] - m_blk);
      const float4 aw = s_acc[qg][w][lane];
      l_blk += lw * sc;
      o0 = fmaf(aw.x, sc, o0);
      o1 = fmaf(aw.y, sc, o1);
      o2 = fmaf(aw.z, sc, o2);
      o3 = fmaf(aw.w, sc, o3);
    }
  }

  const int q_h = q_base + qg;
  if (num_splits == 1) {
    const size_t q_off2 =
        (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) *
        64u;
    const uint2 g_u2 = (reinterpret_cast<const uint2*>(gate_all) + q_off2)[lane];
    const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&g_u2);
    const float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
    uint2 out_u2;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_u2);
    ob[0] = hip_bfloat16(o0 * inv_l * sigmoid_f32(static_cast<float>(gb[0])));
    ob[1] = hip_bfloat16(o1 * inv_l * sigmoid_f32(static_cast<float>(gb[1])));
    ob[2] = hip_bfloat16(o2 * inv_l * sigmoid_f32(static_cast<float>(gb[2])));
    ob[3] = hip_bfloat16(o3 * inv_l * sigmoid_f32(static_cast<float>(gb[3])));
    (reinterpret_cast<uint2*>(attn_out) + q_off2)[lane] = out_u2;
  } else {
    const size_t split_idx =
        (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) *
            static_cast<size_t>(num_splits) +
        static_cast<size_t>(split_id);
    if (lane == 0) {
      constexpr float kLn2 = 0.6931471805599453f;
      split_m[split_idx] = (l_blk > 0.0f) ? (m_blk * kLn2) : -1.0e30f;
      split_l[split_idx] = l_blk;
    }
    reinterpret_cast<float4*>(split_acc + split_idx * 256u)[lane] = make_float4(o0, o1, o2, o3);
  }
}

__global__ void dcu_qwen35_paged_gqa_decode_splitk_kernel(
    const hip_bfloat16* __restrict__ q_all,
    const hip_bfloat16* __restrict__ gate_all,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_acc,
    hip_bfloat16* __restrict__ attn_out,
    int n_q_heads,
    int n_q_per_kv,
    int max_pages_per_seq,
    int num_pages_alloc,
    int page_size,
    int num_active_rows,
    int num_splits) {
  const int q_h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int split_id = static_cast<int>(blockIdx.z);
  if (q_h >= n_q_heads || row >= num_active_rows || split_id >= num_splits) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;

  const int kv_h = q_h / n_q_per_kv;
  const int seq_len = seq_lens[row];
  const int chunk = (seq_len + num_splits - 1) / num_splits;
  const int t_start = split_id * chunk;
  const int t_end = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;

  const size_t split_idx =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) *
          static_cast<size_t>(num_splits) +
      static_cast<size_t>(split_id);

  if (t_start >= t_end) {
    if (num_splits > 1) {
      if (tid == 0) {
        split_m[split_idx] = -1.0e30f;
        split_l[split_idx] = 0.0f;
      }
      if (wave_id == 0) {
        float4* acc4 = reinterpret_cast<float4*>(split_acc + split_idx * 256u);
        acc4[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    } else if (wave_id == 0) {
      const size_t q_off2 =
          (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) *
          64u;
      uint2* out2 = reinterpret_cast<uint2*>(attn_out) + q_off2;
      out2[lane] = make_uint2(0u, 0u);
    }
    return;
  }

  const size_t q_off2 =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) * 64u;
  const uint2 q_u2 = (reinterpret_cast<const uint2*>(q_all) + q_off2)[lane];
  const hip_bfloat16* qb = reinterpret_cast<const hip_bfloat16*>(&q_u2);
  const float q0 = static_cast<float>(qb[0]);
  const float q1 = static_cast<float>(qb[1]);
  const float q2 = static_cast<float>(qb[2]);
  const float q3 = static_cast<float>(qb[3]);

  const int32_t* bt_row =
      block_table + static_cast<size_t>(row) * static_cast<size_t>(max_pages_per_seq);
  const size_t kv_head_base2 =
      static_cast<size_t>(kv_h) * static_cast<size_t>(num_pages_alloc) *
      static_cast<size_t>(page_size) * 64u;
  const uint2* k_cache2 = reinterpret_cast<const uint2*>(k_cache) + kv_head_base2;
  const uint2* v_cache2 = reinterpret_cast<const uint2*>(v_cache) + kv_head_base2;

  float m_w = -1.0e30f;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

  for (int t = t_start + wave_id; t < t_end; t += 4) {
    const int page_id = bt_row[t / page_size];
    const int page_off = t % page_size;
    const size_t kv_off2 =
        (static_cast<size_t>(page_id) * static_cast<size_t>(page_size) +
         static_cast<size_t>(page_off)) *
        64u;
    const uint2 k_u2 = k_cache2[kv_off2 + static_cast<size_t>(lane)];
    const hip_bfloat16* kb = reinterpret_cast<const hip_bfloat16*>(&k_u2);
    const float dot = q0 * static_cast<float>(kb[0]) + q1 * static_cast<float>(kb[1]) +
                      q2 * static_cast<float>(kb[2]) + q3 * static_cast<float>(kb[3]);
    const float score = wave64_sum(dot) * kScale;

    const float m_new = fmaxf(m_w, score);
    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    const float p = expf(score - m_new);

    const uint2 v_u2 = v_cache2[kv_off2 + static_cast<size_t>(lane)];
    const hip_bfloat16* vb = reinterpret_cast<const hip_bfloat16*>(&v_u2);
    a0 = fmaf(p, static_cast<float>(vb[0]), a0 * alpha);
    a1 = fmaf(p, static_cast<float>(vb[1]), a1 * alpha);
    a2 = fmaf(p, static_cast<float>(vb[2]), a2 * alpha);
    a3 = fmaf(p, static_cast<float>(vb[3]), a3 * alpha);
    l_w = l_w * alpha + p;
    m_w = m_new;
  }

  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float4 s_acc[4][64];

  if (lane == 0) {
    s_m[wave_id] = m_w;
    s_l[wave_id] = l_w;
  }
  s_acc[wave_id][lane] = make_float4(a0, a1, a2, a3);
  __syncthreads();

  if (wave_id == 0) {
    float m_blk = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_l[w] > 0.0f && s_m[w] > m_blk) {
        m_blk = s_m[w];
      }
    }
    float l_blk = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        const float sc = expf(s_m[w] - m_blk);
        const float4 aw = s_acc[w][lane];
        l_blk += lw * sc;
        o0 = fmaf(aw.x, sc, o0);
        o1 = fmaf(aw.y, sc, o1);
        o2 = fmaf(aw.z, sc, o2);
        o3 = fmaf(aw.w, sc, o3);
      }
    }

    if (num_splits == 1) {
      const uint2 g_u2 = (reinterpret_cast<const uint2*>(gate_all) + q_off2)[lane];
      const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&g_u2);
      const float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
      uint2 out_u2;
      hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_u2);
      ob[0] = hip_bfloat16(o0 * inv_l * sigmoid_f32(static_cast<float>(gb[0])));
      ob[1] = hip_bfloat16(o1 * inv_l * sigmoid_f32(static_cast<float>(gb[1])));
      ob[2] = hip_bfloat16(o2 * inv_l * sigmoid_f32(static_cast<float>(gb[2])));
      ob[3] = hip_bfloat16(o3 * inv_l * sigmoid_f32(static_cast<float>(gb[3])));
      (reinterpret_cast<uint2*>(attn_out) + q_off2)[lane] = out_u2;
    } else {
      if (lane == 0) {
        split_m[split_idx] = m_blk;
        split_l[split_idx] = l_blk;
      }
      float4* acc4 = reinterpret_cast<float4*>(split_acc + split_idx * 256u);
      acc4[lane] = make_float4(o0, o1, o2, o3);
    }
  }
}

__global__ void dcu_qwen35_paged_gqa_reduce_gated_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_acc,
    const hip_bfloat16* __restrict__ gate_all,
    hip_bfloat16* __restrict__ attn_out,
    int n_q_heads,
    int num_active_rows,
    int num_splits) {
  const int q_h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_h >= n_q_heads || row >= num_active_rows || lane >= 64) {
    return;
  }
  const size_t base_split =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) *
      static_cast<size_t>(num_splits);

  float m_global = -1.0e30f;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = split_l[base_split + static_cast<size_t>(s)];
    const float ms = split_m[base_split + static_cast<size_t>(s)];
    if (ls > 0.0f && ms > m_global) {
      m_global = ms;
    }
  }

  float l_global = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = split_l[base_split + static_cast<size_t>(s)];
    if (ls > 0.0f) {
      const float sc = expf(split_m[base_split + static_cast<size_t>(s)] - m_global);
      const float4* acc4 =
          reinterpret_cast<const float4*>(split_acc + (base_split + static_cast<size_t>(s)) * 256u);
      const float4 a = acc4[lane];
      l_global += ls * sc;
      o0 = fmaf(a.x, sc, o0);
      o1 = fmaf(a.y, sc, o1);
      o2 = fmaf(a.z, sc, o2);
      o3 = fmaf(a.w, sc, o3);
    }
  }

  const size_t q_off2 =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) * 64u;
  const uint2 g_u2 = (reinterpret_cast<const uint2*>(gate_all) + q_off2)[lane];
  const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&g_u2);
  const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

  uint2 out_u2;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_u2);
  ob[0] = hip_bfloat16(o0 * inv_l * sigmoid_f32(static_cast<float>(gb[0])));
  ob[1] = hip_bfloat16(o1 * inv_l * sigmoid_f32(static_cast<float>(gb[1])));
  ob[2] = hip_bfloat16(o2 * inv_l * sigmoid_f32(static_cast<float>(gb[2])));
  ob[3] = hip_bfloat16(o3 * inv_l * sigmoid_f32(static_cast<float>(gb[3])));
  (reinterpret_cast<uint2*>(attn_out) + q_off2)[lane] = out_u2;
}

// 1-Wave64-per-query uint2 zero-barrier Paged GQA prefill (4 queries per 256-thread block)
__global__ void dcu_qwen35_paged_gqa_prefill_fast_kernel(
    const hip_bfloat16* __restrict__ q_all,
    const hip_bfloat16* __restrict__ gate_all,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ row_seq_ids,
    const int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ attn_out,
    int n_q_heads,
    int n_q_per_kv,
    int max_pages_per_seq,
    int num_pages_alloc,
    int page_size,
    int num_active_rows) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int q_h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y) * 4 + wave_id;
  if (q_h >= n_q_heads || row >= num_active_rows) {
    return;
  }

  const int kv_h = q_h / n_q_per_kv;
  const int seq_id = row_seq_ids[row];
  const int seq_len = positions[row] + 1;
  const int32_t* bt_row =
      block_table + static_cast<size_t>(seq_id) * static_cast<size_t>(max_pages_per_seq);

  const size_t q_off2 =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h)) * 64u;
  const uint2 q_u2 = (reinterpret_cast<const uint2*>(q_all) + q_off2)[lane];
  const hip_bfloat16* qb = reinterpret_cast<const hip_bfloat16*>(&q_u2);
  const float q0 = static_cast<float>(qb[0]);
  const float q1 = static_cast<float>(qb[1]);
  const float q2 = static_cast<float>(qb[2]);
  const float q3 = static_cast<float>(qb[3]);

  const size_t kv_head_base2 =
      static_cast<size_t>(kv_h) * static_cast<size_t>(num_pages_alloc) *
      static_cast<size_t>(page_size) * 64u;
  const uint2* k_cache2 = reinterpret_cast<const uint2*>(k_cache) + kv_head_base2;
  const uint2* v_cache2 = reinterpret_cast<const uint2*>(v_cache) + kv_head_base2;

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  constexpr float kScale = 0.0625f;

  for (int t = 0; t < seq_len; ++t) {
    const int page_id = bt_row[t / page_size];
    const int page_off = t % page_size;
    const size_t kv_off2 =
        (static_cast<size_t>(page_id) * static_cast<size_t>(page_size) +
         static_cast<size_t>(page_off)) *
        64u;
    const uint2 k_u2 = k_cache2[kv_off2 + static_cast<size_t>(lane)];
    const hip_bfloat16* kb = reinterpret_cast<const hip_bfloat16*>(&k_u2);
    const float dot = q0 * static_cast<float>(kb[0]) + q1 * static_cast<float>(kb[1]) +
                      q2 * static_cast<float>(kb[2]) + q3 * static_cast<float>(kb[3]);
    const float score = wave64_sum(dot) * kScale;
    const float m_new = fmaxf(m_i, score);
    const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
    const float p = expf(score - m_new);
    const uint2 v_u2 = v_cache2[kv_off2 + static_cast<size_t>(lane)];
    const hip_bfloat16* vb = reinterpret_cast<const hip_bfloat16*>(&v_u2);
    a0 = fmaf(p, static_cast<float>(vb[0]), a0 * alpha);
    a1 = fmaf(p, static_cast<float>(vb[1]), a1 * alpha);
    a2 = fmaf(p, static_cast<float>(vb[2]), a2 * alpha);
    a3 = fmaf(p, static_cast<float>(vb[3]), a3 * alpha);
    l_i = l_i * alpha + p;
    m_i = m_new;
  }

  const uint2 g_u2 = (reinterpret_cast<const uint2*>(gate_all) + q_off2)[lane];
  const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&g_u2);
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  uint2 out_u2;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_u2);
  ob[0] = hip_bfloat16(a0 * inv_l * sigmoid_f32(static_cast<float>(gb[0])));
  ob[1] = hip_bfloat16(a1 * inv_l * sigmoid_f32(static_cast<float>(gb[1])));
  ob[2] = hip_bfloat16(a2 * inv_l * sigmoid_f32(static_cast<float>(gb[2])));
  ob[3] = hip_bfloat16(a3 * inv_l * sigmoid_f32(static_cast<float>(gb[3])));
  (reinterpret_cast<uint2*>(attn_out) + q_off2)[lane] = out_u2;
}

// ============================================================================
// 5. Two-Stage uint4 Online-LSE Parallel Top-2 Argmax + Exact Logprobs
//    Stage 1: Grid=(num_splits, num_rows), Block=256 (uint4 single-pass scan)
//    Stage 2: Grid=(num_rows), Block=64 (1 Wave64 __shfl_xor reduction)
// ============================================================================
__global__ void dcu_top2_argmax_stage1_kernel(
    const hip_bfloat16* __restrict__ logits,
    float* __restrict__ s1_v1,
    int32_t* __restrict__ s1_i1,
    float* __restrict__ s1_v2,
    int32_t* __restrict__ s1_i2,
    float* __restrict__ s1_m,
    float* __restrict__ s1_l,
    int num_rows,
    int vocab_size,
    int num_splits) {
  const int split_id = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (split_id >= num_splits || row >= num_rows) {
    return;
  }

  const hip_bfloat16* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
  const int v8 = vocab_size >> 3;
  const int chunk8 = (v8 + num_splits - 1) / num_splits;
  const int start8 = split_id * chunk8;
  const int end8 = (start8 + chunk8 < v8) ? (start8 + chunk8) : v8;

  float best1_v = -1.0e30f;
  int best1_i = 0x7fffffff;
  float best2_v = -1.0e30f;
  int best2_i = 0x7fffffff;
  float m_loc = -1.0e30f;
  float l_loc = 0.0f;

  const uint4* row4 = reinterpret_cast<const uint4*>(row_ptr);
  for (int i8 = start8 + tid; i8 < end8; i8 += 256) {
    const uint4 vec = row4[i8];
    const hip_bfloat16* vb = reinterpret_cast<const hip_bfloat16*>(&vec);
    const int base_idx = i8 << 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = static_cast<float>(vb[j]);
      const int idx = base_idx + j;
      if (v > best1_v || (v == best1_v && idx < best1_i)) {
        best2_v = best1_v;
        best2_i = best1_i;
        best1_v = v;
        best1_i = idx;
      } else if (v > best2_v || (v == best2_v && idx < best2_i)) {
        best2_v = v;
        best2_i = idx;
      }
      if (v > m_loc) {
        l_loc = (l_loc > 0.0f) ? (l_loc * expf(m_loc - v) + 1.0f) : 1.0f;
        m_loc = v;
      } else {
        l_loc += expf(v - m_loc);
      }
    }
  }

  if (split_id == num_splits - 1) {
    const int tail_start = v8 << 3;
    for (int idx = tail_start + tid; idx < vocab_size; idx += 256) {
      const float v = static_cast<float>(row_ptr[idx]);
      if (v > best1_v || (v == best1_v && idx < best1_i)) {
        best2_v = best1_v;
        best2_i = best1_i;
        best1_v = v;
        best1_i = idx;
      } else if (v > best2_v || (v == best2_v && idx < best2_i)) {
        best2_v = v;
        best2_i = idx;
      }
      if (v > m_loc) {
        l_loc = (l_loc > 0.0f) ? (l_loc * expf(m_loc - v) + 1.0f) : 1.0f;
        m_loc = v;
      } else {
        l_loc += expf(v - m_loc);
      }
    }
  }

  // Wave64 reduction first (zero LDS), then 4-wave LDS merge.
  #pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    const float ov1 = __shfl_xor(best1_v, offset, 64);
    const int oi1 = __shfl_xor(best1_i, offset, 64);
    const float ov2 = __shfl_xor(best2_v, offset, 64);
    const int oi2 = __shfl_xor(best2_i, offset, 64);
    const float om = __shfl_xor(m_loc, offset, 64);
    const float ol = __shfl_xor(l_loc, offset, 64);
    merge_top2(best1_v, best1_i, best2_v, best2_i, ov1, oi1, ov2, oi2);
    merge_lse(m_loc, l_loc, om, ol);
  }

  __shared__ float sw_v1[4], sw_v2[4], sw_m[4], sw_l[4];
  __shared__ int sw_i1[4], sw_i2[4];
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  if (lane == 0) {
    sw_v1[wave_id] = best1_v;
    sw_i1[wave_id] = best1_i;
    sw_v2[wave_id] = best2_v;
    sw_i2[wave_id] = best2_i;
    sw_m[wave_id] = m_loc;
    sw_l[wave_id] = l_loc;
  }
  __syncthreads();

  if (tid == 0) {
    float rv1 = sw_v1[0], rv2 = sw_v2[0], rm = sw_m[0], rl = sw_l[0];
    int ri1 = sw_i1[0], ri2 = sw_i2[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      merge_top2(rv1, ri1, rv2, ri2, sw_v1[w], sw_i1[w], sw_v2[w], sw_i2[w]);
      merge_lse(rm, rl, sw_m[w], sw_l[w]);
    }
    const size_t out_idx =
        static_cast<size_t>(row) * static_cast<size_t>(num_splits) + static_cast<size_t>(split_id);
    s1_v1[out_idx] = rv1;
    s1_i1[out_idx] = ri1;
    s1_v2[out_idx] = rv2;
    s1_i2[out_idx] = ri2;
    s1_m[out_idx] = rm;
    s1_l[out_idx] = rl;
  }
}

__global__ void dcu_top2_argmax_stage2_kernel(
    const float* __restrict__ s1_v1,
    const int32_t* __restrict__ s1_i1,
    const float* __restrict__ s1_v2,
    const int32_t* __restrict__ s1_i2,
    const float* __restrict__ s1_m,
    const float* __restrict__ s1_l,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_logprob_bits,
    int num_rows,
    int num_splits) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= num_rows || lane >= 64) {
    return;
  }
  float v1 = -1.0e30f, v2 = -1.0e30f, m = -1.0e30f, l = 0.0f;
  int i1 = 0x7fffffff, i2 = 0x7fffffff;
  if (lane < num_splits) {
    const size_t idx =
        static_cast<size_t>(row) * static_cast<size_t>(num_splits) + static_cast<size_t>(lane);
    v1 = s1_v1[idx];
    i1 = s1_i1[idx];
    v2 = s1_v2[idx];
    i2 = s1_i2[idx];
    m = s1_m[idx];
    l = s1_l[idx];
  }
  #pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    const float ov1 = __shfl_xor(v1, offset, 64);
    const int oi1 = __shfl_xor(i1, offset, 64);
    const float ov2 = __shfl_xor(v2, offset, 64);
    const int oi2 = __shfl_xor(i2, offset, 64);
    const float om = __shfl_xor(m, offset, 64);
    const float ol = __shfl_xor(l, offset, 64);
    merge_top2(v1, i1, v2, i2, ov1, oi1, ov2, oi2);
    merge_lse(m, l, om, ol);
  }
  if (lane == 0) {
    const float lse = m + logf(l);
    out_tokens[row * 2 + 0] = i1;
    out_tokens[row * 2 + 1] = i2;
    out_logprob_bits[row * 2 + 0] = __float_as_int(v1 - lse);
    out_logprob_bits[row * 2 + 1] = __float_as_int(v2 - lse);
  }
}

__global__ void dcu_top2_argmax_stage2_stats_kernel(
    const float* __restrict__ s1_v1,
    const int32_t* __restrict__ s1_i1,
    const float* __restrict__ s1_v2,
    const int32_t* __restrict__ s1_i2,
    const float* __restrict__ s1_m,
    const float* __restrict__ s1_l,
    uint32_t* __restrict__ out_stats,
    int num_rows,
    int num_splits,
    int vocab_offset) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= num_rows || lane >= 64) {
    return;
  }
  float v1 = -1.0e30f, v2 = -1.0e30f, m = -1.0e30f, l = 0.0f;
  int i1 = 0x7fffffff, i2 = 0x7fffffff;
  if (lane < num_splits) {
    const size_t idx =
        static_cast<size_t>(row) * static_cast<size_t>(num_splits) + static_cast<size_t>(lane);
    v1 = s1_v1[idx];
    i1 = s1_i1[idx];
    v2 = s1_v2[idx];
    i2 = s1_i2[idx];
    m = s1_m[idx];
    l = s1_l[idx];
  }
  #pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    const float ov1 = __shfl_xor(v1, offset, 64);
    const int oi1 = __shfl_xor(i1, offset, 64);
    const float ov2 = __shfl_xor(v2, offset, 64);
    const int oi2 = __shfl_xor(i2, offset, 64);
    const float om = __shfl_xor(m, offset, 64);
    const float ol = __shfl_xor(l, offset, 64);
    merge_top2(v1, i1, v2, i2, ov1, oi1, ov2, oi2);
    merge_lse(m, l, om, ol);
  }
  if (lane == 0) {
    uint32_t* dst = out_stats + static_cast<size_t>(row) * 6u;
    dst[0] = __float_as_uint(v1);
    dst[1] = static_cast<uint32_t>(i1 + vocab_offset);
    dst[2] = __float_as_uint(v2);
    dst[3] = static_cast<uint32_t>(i2 + vocab_offset);
    dst[4] = __float_as_uint(m);
    dst[5] = __float_as_uint(l);
  }
}

// Single-block fallback retained for unit tests / small vocab_size.
__global__ void dcu_top2_argmax_bf16_kernel(
    const hip_bfloat16* __restrict__ logits,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_logprob_bits,
    int num_rows,
    int vocab_size) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= num_rows) {
    return;
  }
  const hip_bfloat16* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);

  float best1_v = -1.0e30f;
  int best1_i = 0x7fffffff;
  float best2_v = -1.0e30f;
  int best2_i = 0x7fffffff;
  float m_loc = -1.0e30f;
  float l_loc = 0.0f;

  for (int i = tid; i < vocab_size; i += static_cast<int>(blockDim.x)) {
    const float v = static_cast<float>(row_ptr[i]);
    if (v > best1_v || (v == best1_v && i < best1_i)) {
      best2_v = best1_v;
      best2_i = best1_i;
      best1_v = v;
      best1_i = i;
    } else if (v > best2_v || (v == best2_v && i < best2_i)) {
      best2_v = v;
      best2_i = i;
    }
    if (v > m_loc) {
      l_loc = (l_loc > 0.0f) ? (l_loc * expf(m_loc - v) + 1.0f) : 1.0f;
      m_loc = v;
    } else {
      l_loc += expf(v - m_loc);
    }
  }

  #pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    const float ov1 = __shfl_xor(best1_v, offset, 64);
    const int oi1 = __shfl_xor(best1_i, offset, 64);
    const float ov2 = __shfl_xor(best2_v, offset, 64);
    const int oi2 = __shfl_xor(best2_i, offset, 64);
    const float om = __shfl_xor(m_loc, offset, 64);
    const float ol = __shfl_xor(l_loc, offset, 64);
    merge_top2(best1_v, best1_i, best2_v, best2_i, ov1, oi1, ov2, oi2);
    merge_lse(m_loc, l_loc, om, ol);
  }

  __shared__ float sw_v1[4], sw_v2[4], sw_m[4], sw_l[4];
  __shared__ int sw_i1[4], sw_i2[4];
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  if (lane == 0) {
    sw_v1[wave_id] = best1_v;
    sw_i1[wave_id] = best1_i;
    sw_v2[wave_id] = best2_v;
    sw_i2[wave_id] = best2_i;
    sw_m[wave_id] = m_loc;
    sw_l[wave_id] = l_loc;
  }
  __syncthreads();

  if (tid == 0) {
    float rv1 = sw_v1[0], rv2 = sw_v2[0], rm = sw_m[0], rl = sw_l[0];
    int ri1 = sw_i1[0], ri2 = sw_i2[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      merge_top2(rv1, ri1, rv2, ri2, sw_v1[w], sw_i1[w], sw_v2[w], sw_i2[w]);
      merge_lse(rm, rl, sw_m[w], sw_l[w]);
    }
    const float lse = rm + logf(rl);
    out_tokens[row * 2 + 0] = ri1;
    out_tokens[row * 2 + 1] = ri2;
    out_logprob_bits[row * 2 + 0] = __float_as_int(rv1 - lse);
    out_logprob_bits[row * 2 + 1] = __float_as_int(rv2 - lse);
  }
}

__global__ void dcu_qwen35_wy_state_update_f32_bf16_kernel(
    float* __restrict__ s_f32,
    const hip_bfloat16* __restrict__ ds_bf16,
    const float* __restrict__ g_dec,
    hip_bfloat16* __restrict__ s_bf16_out,
    int bh,
    int g_stride,
    int is_init) {
  const int b = static_cast<int>(blockIdx.y);
  const int vec_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (b >= bh || vec_idx >= 4096) return;
  const size_t base = static_cast<size_t>(b) * 4096u + static_cast<size_t>(vec_idx);
  const uint2 d_u2 = reinterpret_cast<const uint2*>(ds_bf16)[base];
  const hip_bfloat16* db = reinterpret_cast<const hip_bfloat16*>(&d_u2);
  float4 sn;
  if (is_init) {
    sn.x = static_cast<float>(db[0]);
    sn.y = static_cast<float>(db[1]);
    sn.z = static_cast<float>(db[2]);
    sn.w = static_cast<float>(db[3]);
  } else {
    const float g = g_dec[static_cast<size_t>(b) * static_cast<size_t>(g_stride)];
    const float4 so = reinterpret_cast<const float4*>(s_f32)[base];
    sn.x = fmaf(so.x, g, static_cast<float>(db[0]));
    sn.y = fmaf(so.y, g, static_cast<float>(db[1]));
    sn.z = fmaf(so.z, g, static_cast<float>(db[2]));
    sn.w = fmaf(so.w, g, static_cast<float>(db[3]));
  }
  reinterpret_cast<float4*>(s_f32)[base] = sn;
  if (s_bf16_out != nullptr) {
    uint2 out_u2;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_u2);
    ob[0] = hip_bfloat16(sn.x);
    ob[1] = hip_bfloat16(sn.y);
    ob[2] = hip_bfloat16(sn.z);
    ob[3] = hip_bfloat16(sn.w);
    reinterpret_cast<uint2*>(s_bf16_out)[base] = out_u2;
  }
}

}  // namespace xengine_dcu

extern "C" {

hipError_t xengine_dcu_qwen35_conv1d_decode_bf16(
    const void* qkvzba,
    void* conv_state,
    const void* conv_w,
    const int32_t* positions,
    const int32_t* req_slots,
    void* qkv_conv_out,
    int stride_qkvzba,
    int conv_dim,
    int num_active_rows,
    hipStream_t stream) {
  if (num_active_rows <= 0 || conv_dim <= 0) return hipErrorInvalidValue;
  const dim3 block(256u);
  const dim3 grid(static_cast<unsigned int>((conv_dim + 255) / 256),
                  static_cast<unsigned int>(num_active_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_conv1d_decode_kernel, grid, block, 0, stream,
      static_cast<const hip_bfloat16*>(qkvzba),
      static_cast<hip_bfloat16*>(conv_state),
      static_cast<const hip_bfloat16*>(conv_w),
      positions, req_slots,
      static_cast<hip_bfloat16*>(qkv_conv_out),
      stride_qkvzba, conv_dim, num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_conv1d_prefill_bf16(
    const void* qkvzba,
    void* conv_state,
    const void* conv_w,
    const int32_t* query_start_loc,
    const int32_t* positions,
    const int32_t* req_slots,
    void* qkv_conv_out,
    const int32_t* save_slot_ids,
    void* cached_conv_state,
    int stride_qkvzba,
    int conv_dim,
    int num_seqs,
    hipStream_t stream) {
  if (num_seqs <= 0 || conv_dim <= 0) return hipErrorInvalidValue;
  const dim3 block(256u);
  const dim3 grid(static_cast<unsigned int>((conv_dim + 255) / 256),
                  static_cast<unsigned int>(num_seqs));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_conv1d_prefill_kernel, grid, block, 0, stream,
      static_cast<const hip_bfloat16*>(qkvzba),
      static_cast<hip_bfloat16*>(conv_state),
      static_cast<const hip_bfloat16*>(conv_w),
      query_start_loc, positions, req_slots,
      static_cast<hip_bfloat16*>(qkv_conv_out),
      save_slot_ids,
      static_cast<hip_bfloat16*>(cached_conv_state),
      stride_qkvzba, conv_dim, num_seqs);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_gdn_decode_fused_bf16(
    const void* qkv_conv,
    const void* qkvzba,
    const float* a_log,
    const float* dt_bias,
    const void* gated_norm_w,
    float* ssm_state,
    const int32_t* positions,
    const int32_t* req_slots,
    void* out_normed,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_active_rows,
    float eps,
    int use_sigmoid_gate,
    hipStream_t stream) {
  if (num_active_rows <= 0 || n_v_heads <= 0 || n_k_heads <= 0) return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned int>(n_v_heads),
                  static_cast<unsigned int>(num_active_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_gdn_decode_fused_kernel, grid, dim3(256u), 0, stream,
      static_cast<const hip_bfloat16*>(qkv_conv),
      static_cast<const hip_bfloat16*>(qkvzba),
      a_log, dt_bias,
      static_cast<const hip_bfloat16*>(gated_norm_w),
      ssm_state, positions, req_slots,
      static_cast<hip_bfloat16*>(out_normed),
      stride_qkvzba, n_k_heads, n_v_heads, num_active_rows, eps, use_sigmoid_gate);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_gdn_decode_splitv_bf16(
    const void* qkv_conv,
    const void* qkvzba,
    const float* a_log,
    const float* dt_bias,
    const void* gated_norm_w,
    float* ssm_state,
    const int32_t* positions,
    const int32_t* req_slots,
    float* gdn_raw_out,
    void* out_normed,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_active_rows,
    float eps,
    int use_sigmoid_gate,
    hipStream_t stream) {
  if (num_active_rows <= 0 || n_v_heads <= 0 || n_k_heads <= 0) return hipErrorInvalidValue;
  const dim3 grid_split(static_cast<unsigned int>(n_v_heads * 4),
                        static_cast<unsigned int>(num_active_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_gdn_decode_splitv_kernel, grid_split, dim3(256u), 0, stream,
      static_cast<const hip_bfloat16*>(qkv_conv),
      static_cast<const hip_bfloat16*>(qkvzba),
      a_log, dt_bias, ssm_state, positions, req_slots, gdn_raw_out,
      stride_qkvzba, n_k_heads, n_v_heads, num_active_rows);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;
  const int conv_dim = n_k_heads * 256 + n_v_heads * 128;
  const dim3 grid_norm(static_cast<unsigned int>(n_v_heads),
                       static_cast<unsigned int>(num_active_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_gated_rmsnorm_kernel, grid_norm, dim3(64u), 0, stream,
      gdn_raw_out,
      static_cast<const hip_bfloat16*>(qkvzba),
      static_cast<const hip_bfloat16*>(gated_norm_w),
      static_cast<hip_bfloat16*>(out_normed),
      stride_qkvzba, conv_dim, n_v_heads, num_active_rows, eps, use_sigmoid_gate);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_gdn_prefill_reg_bf16(
    const void* qkv_conv,
    const void* qkvzba,
    const float* a_log,
    const float* dt_bias,
    const void* gated_norm_w,
    float* ssm_state,
    const int32_t* query_start_loc,
    const int32_t* positions,
    const int32_t* req_slots,
    float* gdn_raw_out,
    void* out_normed,
    const int32_t* save_slot_ids,
    float* cached_ssm_state,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_seqs,
    int total_rows,
    float eps,
    int use_sigmoid_gate,
    hipStream_t stream) {
  if (num_seqs <= 0 || total_rows <= 0 || n_v_heads <= 0 || n_k_heads <= 0) {
    return hipErrorInvalidValue;
  }
  if (num_seqs <= 16) {
    const dim3 grid_split(static_cast<unsigned int>(n_v_heads * 16),
                          static_cast<unsigned int>(num_seqs));
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen35_gdn_prefill_reg_splitv_kernel, grid_split, dim3(256u), 0, stream,
        static_cast<const hip_bfloat16*>(qkv_conv),
        static_cast<const hip_bfloat16*>(qkvzba),
        a_log, dt_bias, ssm_state, query_start_loc, positions, req_slots, gdn_raw_out,
        save_slot_ids, cached_ssm_state,
        stride_qkvzba, n_k_heads, n_v_heads, num_seqs);
  } else {
    const dim3 grid_reg(static_cast<unsigned int>(n_v_heads * 4),
                        static_cast<unsigned int>(num_seqs));
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen35_gdn_prefill_reg_kernel, grid_reg, dim3(256u), 0, stream,
        static_cast<const hip_bfloat16*>(qkv_conv),
        static_cast<const hip_bfloat16*>(qkvzba),
        a_log, dt_bias, ssm_state, query_start_loc, positions, req_slots, gdn_raw_out,
        save_slot_ids, cached_ssm_state,
        stride_qkvzba, n_k_heads, n_v_heads, num_seqs);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;
  const int conv_dim = n_k_heads * 256 + n_v_heads * 128;
  const dim3 grid_norm(static_cast<unsigned int>(n_v_heads),
                       static_cast<unsigned int>(total_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_gated_rmsnorm_kernel, grid_norm, dim3(64u), 0, stream,
      gdn_raw_out,
      static_cast<const hip_bfloat16*>(qkvzba),
      static_cast<const hip_bfloat16*>(gated_norm_w),
      static_cast<hip_bfloat16*>(out_normed),
      stride_qkvzba, conv_dim, n_v_heads, total_rows, eps, use_sigmoid_gate);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_gdn_wy_prep_64_bf16(
    const void* qkv_conv,
    const void* qkvzba,
    const float* a_log,
    const float* dt_bias,
    void* q_out,
    void* k_out,
    void* rhs_uw_out,
    void* q_scaled_out,
    void* k_scaled_out,
    float* beta_out,
    float* gcum_out,
    float* g_chunk_decay_out,
    int stride_qkvzba,
    int n_k_heads,
    int n_v_heads,
    int num_seqs,
    int seq_len,
    hipStream_t stream) {
  if (num_seqs <= 0 || seq_len <= 0 || (seq_len & 63) != 0) return hipErrorInvalidValue;
  const int num_chunks = seq_len >> 6;
  const int total_chunks = num_seqs * n_v_heads * num_chunks;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_gdn_wy_prep_64_kernel,
      dim3(static_cast<unsigned int>(total_chunks)),
      dim3(64u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(qkv_conv),
      static_cast<const hip_bfloat16*>(qkvzba),
      a_log, dt_bias,
      static_cast<hip_bfloat16*>(q_out),
      static_cast<hip_bfloat16*>(k_out),
      static_cast<hip_bfloat16*>(rhs_uw_out),
      static_cast<hip_bfloat16*>(q_scaled_out),
      static_cast<hip_bfloat16*>(k_scaled_out),
      beta_out, gcum_out, g_chunk_decay_out,
      stride_qkvzba, n_k_heads, n_v_heads, num_seqs, seq_len, num_chunks);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_wy_inv64_and_mask_bf16(
    const void* kk_in,
    void* qk_inout,
    const float* beta_in,
    const float* gcum_in,
    void* t_out,
    int total_chunks,
    hipStream_t stream) {
  if (total_chunks <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_wy_inv64_and_mask_kernel,
      dim3(static_cast<unsigned int>(total_chunks)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(kk_in),
      static_cast<hip_bfloat16*>(qk_inout),
      beta_in, gcum_in,
      static_cast<hip_bfloat16*>(t_out),
      total_chunks);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_gated_rmsnorm_wy_bf16(
    const void* o_wy_bf16,
    const void* qkvzba,
    const void* gated_norm_w,
    void* out_normed,
    int stride_qkvzba,
    int conv_dim,
    int n_v_heads,
    int seq_len,
    int total_rows,
    float eps,
    int use_sigmoid_gate,
    hipStream_t stream) {
  if (total_rows <= 0 || seq_len <= 0 || n_v_heads <= 0) return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned int>(n_v_heads),
                  static_cast<unsigned int>(total_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_gated_rmsnorm_wy_bf16_kernel,
      grid, dim3(64u), 0, stream,
      static_cast<const hip_bfloat16*>(o_wy_bf16),
      static_cast<const hip_bfloat16*>(qkvzba),
      static_cast<const hip_bfloat16*>(gated_norm_w),
      static_cast<hip_bfloat16*>(out_normed),
      stride_qkvzba, conv_dim, n_v_heads, seq_len, total_rows, eps, use_sigmoid_gate);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_apply_gate_transpose_bf16(
    const void* sdpa_out,
    const void* gate_all,
    void* attn_out,
    int n_q_heads,
    int seq_len,
    int total_rows,
    hipStream_t stream) {
  if (total_rows <= 0 || seq_len <= 0 || n_q_heads <= 0) return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned int>(n_q_heads),
                  static_cast<unsigned int>(total_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_apply_gate_transpose_kernel,
      grid, dim3(64u), 0, stream,
      static_cast<const hip_bfloat16*>(sdpa_out),
      static_cast<const hip_bfloat16*>(gate_all),
      static_cast<hip_bfloat16*>(attn_out),
      n_q_heads, seq_len, total_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_attn_prologue_bf16(
    const void* qkv_all,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    const int32_t* positions,
    const int32_t* slot_mapping,
    void* q_out,
    void* gate_out,
    void* k_cache,
    void* v_cache,
    void* k_contig_out,
    void* v_contig_out,
    int n_kv_heads,
    int n_q_per_kv,
    int num_pages_alloc,
    int page_size,
    int num_active_rows,
    float eps,
    hipStream_t stream) {
  if (num_active_rows <= 0 || n_kv_heads <= 0 || n_q_per_kv <= 0) return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned int>(n_kv_heads * (n_q_per_kv + 1)),
                  static_cast<unsigned int>(num_active_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_attn_prologue_kernel, grid, dim3(256u), 0, stream,
      static_cast<const hip_bfloat16*>(qkv_all),
      static_cast<const hip_bfloat16*>(q_norm_w),
      static_cast<const hip_bfloat16*>(k_norm_w),
      cos_table, sin_table, positions, slot_mapping,
      static_cast<hip_bfloat16*>(q_out),
      static_cast<hip_bfloat16*>(gate_out),
      static_cast<hip_bfloat16*>(k_cache),
      static_cast<hip_bfloat16*>(v_cache),
      static_cast<hip_bfloat16*>(k_contig_out),
      static_cast<hip_bfloat16*>(v_contig_out),
      n_kv_heads, n_q_per_kv, num_pages_alloc, page_size, num_active_rows, eps);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_paged_gqa_decode_splitk_bf16(
    const void* q_all,
    const void* gate_all,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* seq_lens,
    float* split_m,
    float* split_l,
    float* split_acc,
    void* attn_out,
    int n_q_heads,
    int n_q_per_kv,
    int max_pages_per_seq,
    int num_pages_alloc,
    int page_size,
    int num_active_rows,
    int num_splits,
    hipStream_t stream) {
  if (num_active_rows <= 0 || n_q_heads <= 0 || n_q_per_kv <= 0 || num_splits <= 0) {
    return hipErrorInvalidValue;
  }
  if (n_q_per_kv == 4 && (n_q_heads & 3) == 0) {
    const int n_kv_heads = n_q_heads >> 2;
    const dim3 grid1(static_cast<unsigned int>(n_kv_heads),
                     static_cast<unsigned int>(num_active_rows),
                     static_cast<unsigned int>(num_splits));
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen35_paged_gqa_decode_kv4_splitk_kernel, grid1, dim3(256u), 0, stream,
        static_cast<const hip_bfloat16*>(q_all),
        static_cast<const hip_bfloat16*>(gate_all),
        static_cast<const hip_bfloat16*>(k_cache),
        static_cast<const hip_bfloat16*>(v_cache),
        block_table, seq_lens, split_m, split_l, split_acc,
        static_cast<hip_bfloat16*>(attn_out),
        n_kv_heads, max_pages_per_seq, num_pages_alloc, page_size,
        num_active_rows, num_splits);
  } else {
    const dim3 grid1(static_cast<unsigned int>(n_q_heads),
                     static_cast<unsigned int>(num_active_rows),
                     static_cast<unsigned int>(num_splits));
    hipLaunchKernelGGL(
        xengine_dcu::dcu_qwen35_paged_gqa_decode_splitk_kernel, grid1, dim3(256u), 0, stream,
        static_cast<const hip_bfloat16*>(q_all),
        static_cast<const hip_bfloat16*>(gate_all),
        static_cast<const hip_bfloat16*>(k_cache),
        static_cast<const hip_bfloat16*>(v_cache),
        block_table, seq_lens, split_m, split_l, split_acc,
        static_cast<hip_bfloat16*>(attn_out),
        n_q_heads, n_q_per_kv, max_pages_per_seq, num_pages_alloc, page_size,
        num_active_rows, num_splits);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess || num_splits == 1) return err;

  const dim3 grid2(static_cast<unsigned int>(n_q_heads),
                   static_cast<unsigned int>(num_active_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_paged_gqa_reduce_gated_kernel, grid2, dim3(64u), 0, stream,
      split_m, split_l, split_acc,
      static_cast<const hip_bfloat16*>(gate_all),
      static_cast<hip_bfloat16*>(attn_out),
      n_q_heads, num_active_rows, num_splits);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_paged_gqa_gated_bf16(
    const void* q_all,
    const void* gate_all,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* row_seq_ids,
    const int32_t* attn_lens,
    void* attn_out,
    int n_q_heads,
    int n_q_per_kv,
    int max_pages_per_seq,
    int num_pages_alloc,
    int page_size,
    int num_active_rows,
    int is_decode,
    hipStream_t stream) {
  if (num_active_rows <= 0 || n_q_heads <= 0 || n_q_per_kv <= 0) return hipErrorInvalidValue;
  if (is_decode) {
    return xengine_dcu_qwen35_paged_gqa_decode_splitk_bf16(
        q_all, gate_all, k_cache, v_cache, block_table, attn_lens,
        nullptr, nullptr, nullptr, attn_out,
        n_q_heads, n_q_per_kv, max_pages_per_seq, num_pages_alloc, page_size,
        num_active_rows, 1, stream);
  }
  const dim3 grid(static_cast<unsigned int>(n_q_heads),
                  static_cast<unsigned int>((num_active_rows + 3) / 4));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_paged_gqa_prefill_fast_kernel, grid, dim3(256u), 0, stream,
      static_cast<const hip_bfloat16*>(q_all),
      static_cast<const hip_bfloat16*>(gate_all),
      static_cast<const hip_bfloat16*>(k_cache),
      static_cast<const hip_bfloat16*>(v_cache),
      block_table, row_seq_ids, attn_lens,
      static_cast<hip_bfloat16*>(attn_out),
      n_q_heads, n_q_per_kv, max_pages_per_seq, num_pages_alloc, page_size,
      num_active_rows);
  return hipGetLastError();
}

hipError_t xengine_dcu_top2_argmax_split_bf16(
    const void* logits,
    float* s1_v1,
    int32_t* s1_i1,
    float* s1_v2,
    int32_t* s1_i2,
    float* s1_m,
    float* s1_l,
    int32_t* out_tokens,
    int32_t* out_logprob_bits,
    int num_rows,
    int vocab_size,
    int num_splits,
    hipStream_t stream) {
  if (num_rows <= 0 || vocab_size <= 1 || num_splits <= 0 || num_splits > 64) {
    return hipErrorInvalidValue;
  }
  const dim3 grid1(static_cast<unsigned int>(num_splits),
                   static_cast<unsigned int>(num_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_top2_argmax_stage1_kernel, grid1, dim3(256u), 0, stream,
      static_cast<const hip_bfloat16*>(logits),
      s1_v1, s1_i1, s1_v2, s1_i2, s1_m, s1_l,
      num_rows, vocab_size, num_splits);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_top2_argmax_stage2_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(64u),
      0,
      stream,
      s1_v1, s1_i1, s1_v2, s1_i2, s1_m, s1_l,
      out_tokens, out_logprob_bits,
      num_rows, num_splits);
  return hipGetLastError();
}

hipError_t xengine_dcu_top2_argmax_local_stats_bf16(
    const void* logits,
    float* s1_v1,
    int32_t* s1_i1,
    float* s1_v2,
    int32_t* s1_i2,
    float* s1_m,
    float* s1_l,
    uint32_t* out_stats,
    int num_rows,
    int vocab_size,
    int vocab_offset,
    int num_splits,
    hipStream_t stream) {
  if (num_rows <= 0 || vocab_size <= 1 || num_splits <= 0 || num_splits > 64) {
    return hipErrorInvalidValue;
  }
  const dim3 grid1(static_cast<unsigned int>(num_splits),
                   static_cast<unsigned int>(num_rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_top2_argmax_stage1_kernel, grid1, dim3(256u), 0, stream,
      static_cast<const hip_bfloat16*>(logits),
      s1_v1, s1_i1, s1_v2, s1_i2, s1_m, s1_l,
      num_rows, vocab_size, num_splits);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_top2_argmax_stage2_stats_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(64u),
      0,
      stream,
      s1_v1, s1_i1, s1_v2, s1_i2, s1_m, s1_l,
      out_stats,
      num_rows, num_splits, vocab_offset);
  return hipGetLastError();
}

hipError_t xengine_dcu_top2_argmax_bf16(
    const void* logits,
    int32_t* out_tokens,
    int32_t* out_logprob_bits,
    int num_rows,
    int vocab_size,
    hipStream_t stream) {
  if (num_rows <= 0 || vocab_size <= 1) return hipErrorInvalidValue;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_top2_argmax_bf16_kernel,
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(256u),
      0,
      stream,
      static_cast<const hip_bfloat16*>(logits),
      out_tokens,
      out_logprob_bits,
      num_rows,
      vocab_size);
  return hipGetLastError();
}

hipError_t xengine_dcu_qwen35_wy_state_update_f32_bf16(
    float* s_f32,
    const void* ds_bf16,
    const float* g_dec,
    void* s_bf16_out,
    int bh,
    int g_stride,
    int is_init,
    hipStream_t stream) {
  if (bh <= 0) return hipErrorInvalidValue;
  const dim3 grid(16u, static_cast<unsigned int>(bh));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_qwen35_wy_state_update_f32_bf16_kernel,
      grid, dim3(256u), 0, stream,
      s_f32, static_cast<const hip_bfloat16*>(ds_bf16), g_dec,
      static_cast<hip_bfloat16*>(s_bf16_out), bh, g_stride, is_init);
  return hipGetLastError();
}

}  // extern "C"
