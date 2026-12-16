// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Hygon DCU BW1000_H (gfx936, Wave64) fused elementwise & normalization kernels:
// - RMSNorm (standard and zero-centered Qwen3.5/Qwen4 semantics) with optional
//   in-place BF16 residual addition.
// - Fused SwiGLU (`silu(gate) * up`) vectorized uint4.
// - In-place rotary positional embedding (NeoX half-split layout).

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace xengine_dcu {

// Single-Wave64 zero-LDS single-pass register-cached RMSNorm for hidden_size <= 1024
// (h8 <= 128 -> at most 2 uint4 = 16 floats per lane; eliminates second global read and barriers).
__global__ void dcu_rmsnorm_bf16_wave64_kernel(
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ residual_inout,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int hidden_size,
    float eps,
    int zero_centered,
    int has_residual) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int h8 = hidden_size >> 3;
  const size_t off8 = static_cast<size_t>(row) * static_cast<size_t>(h8);

  const uint4* x4 = reinterpret_cast<const uint4*>(x) + off8;
  uint4* res4 = has_residual ? (reinterpret_cast<uint4*>(residual_inout) + off8) : nullptr;
  const uint4* w4 = reinterpret_cast<const uint4*>(weight);
  uint4* out4 = reinterpret_cast<uint4*>(out) + off8;

  float vals0[8];
  float vals1[8];
  float sum_sq = 0.f;

  if (lane < h8) {
    const uint4 xv = x4[lane];
    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
    if (has_residual) {
      const uint4 rv = res4[lane];
      const hip_bfloat16* rb = reinterpret_cast<const hip_bfloat16*>(&rv);
      uint4 sum_v;
      hip_bfloat16* sb = reinterpret_cast<hip_bfloat16*>(&sum_v);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const hip_bfloat16 s = hip_bfloat16(static_cast<float>(xb[j]) + static_cast<float>(rb[j]));
        sb[j] = s;
        const float sf = static_cast<float>(s);
        vals0[j] = sf;
        sum_sq = fmaf(sf, sf, sum_sq);
      }
      res4[lane] = sum_v;
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float xf = static_cast<float>(xb[j]);
        vals0[j] = xf;
        sum_sq = fmaf(xf, xf, sum_sq);
      }
    }
  }
  const int idx1 = lane + 64;
  if (idx1 < h8) {
    const uint4 xv = x4[idx1];
    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
    if (has_residual) {
      const uint4 rv = res4[idx1];
      const hip_bfloat16* rb = reinterpret_cast<const hip_bfloat16*>(&rv);
      uint4 sum_v;
      hip_bfloat16* sb = reinterpret_cast<hip_bfloat16*>(&sum_v);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const hip_bfloat16 s = hip_bfloat16(static_cast<float>(xb[j]) + static_cast<float>(rb[j]));
        sb[j] = s;
        const float sf = static_cast<float>(s);
        vals1[j] = sf;
        sum_sq = fmaf(sf, sf, sum_sq);
      }
      res4[idx1] = sum_v;
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float xf = static_cast<float>(xb[j]);
        vals1[j] = xf;
        sum_sq = fmaf(xf, xf, sum_sq);
      }
    }
  }

  sum_sq += __shfl_xor(sum_sq, 32, 64);
  sum_sq += __shfl_xor(sum_sq, 16, 64);
  sum_sq += __shfl_xor(sum_sq, 8, 64);
  sum_sq += __shfl_xor(sum_sq, 4, 64);
  sum_sq += __shfl_xor(sum_sq, 2, 64);
  sum_sq += __shfl_xor(sum_sq, 1, 64);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);

  if (lane < h8) {
    const uint4 wv = w4[lane];
    const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    uint4 ov;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wf = zero_centered ? (1.f + static_cast<float>(wb[j]))
                                     : static_cast<float>(wb[j]);
      ob[j] = hip_bfloat16(vals0[j] * inv_rms * wf);
    }
    out4[lane] = ov;
  }
  if (idx1 < h8) {
    const uint4 wv = w4[idx1];
    const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    uint4 ov;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wf = zero_centered ? (1.f + static_cast<float>(wb[j]))
                                     : static_cast<float>(wb[j]);
      ob[j] = hip_bfloat16(vals1[j] * inv_rms * wf);
    }
    out4[idx1] = ov;
  }
}

__global__ void dcu_rmsnorm_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ residual_inout,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int hidden_size,
    float eps,
    int zero_centered,
    int has_residual) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int h8 = hidden_size >> 3;
  const size_t off8 = static_cast<size_t>(row) * static_cast<size_t>(h8);

  const uint4* x4 = reinterpret_cast<const uint4*>(x) + off8;
  uint4* res4 = has_residual ? (reinterpret_cast<uint4*>(residual_inout) + off8) : nullptr;

  float sum_sq = 0.f;
  for (int i = tid; i < h8; i += static_cast<int>(blockDim.x)) {
    const uint4 xv = x4[i];
    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
    if (has_residual) {
      const uint4 rv = res4[i];
      const hip_bfloat16* rb = reinterpret_cast<const hip_bfloat16*>(&rv);
      uint4 sum_v;
      hip_bfloat16* sb = reinterpret_cast<hip_bfloat16*>(&sum_v);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const hip_bfloat16 s = hip_bfloat16(static_cast<float>(xb[j]) + static_cast<float>(rb[j]));
        sb[j] = s;
        const float sf = static_cast<float>(s);
        sum_sq = fmaf(sf, sf, sum_sq);
      }
      res4[i] = sum_v;
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float xf = static_cast<float>(xb[j]);
        sum_sq = fmaf(xf, xf, sum_sq);
      }
    }
  }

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

  const uint4* src4 = has_residual ? res4 : x4;
  const uint4* w4 = reinterpret_cast<const uint4*>(weight);
  uint4* out4 = reinterpret_cast<uint4*>(out) + off8;
  for (int i = tid; i < h8; i += static_cast<int>(blockDim.x)) {
    const uint4 sv = src4[i];
    const uint4 wv = w4[i];
    const hip_bfloat16* sb = reinterpret_cast<const hip_bfloat16*>(&sv);
    const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    uint4 ov;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wf = zero_centered ? (1.f + static_cast<float>(wb[j]))
                                     : static_cast<float>(wb[j]);
      ob[j] = hip_bfloat16(static_cast<float>(sb[j]) * inv_rms * wf);
    }
    out4[i] = ov;
  }
}

__global__ void dcu_swiglu_bf16_kernel(
    const hip_bfloat16* __restrict__ gate_up,
    hip_bfloat16* __restrict__ out,
    int rows,
    int inter_size) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= rows) {
    return;
  }
  const int i8 = inter_size >> 3;
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= i8) {
    return;
  }
  const size_t gate_base = static_cast<size_t>(row) * static_cast<size_t>(2 * i8);
  const uint4* gu4 = reinterpret_cast<const uint4*>(gate_up);
  const uint4 gv = gu4[gate_base + static_cast<size_t>(idx)];
  const uint4 uv = gu4[gate_base + static_cast<size_t>(i8) + static_cast<size_t>(idx)];
  const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&gv);
  const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&uv);

  uint4 ov;
  hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float g = static_cast<float>(gb[j]);
    const float silu_g = g / (1.f + expf(-g));
    ob[j] = hip_bfloat16(silu_g * static_cast<float>(ub[j]));
  }
  uint4* out4 = reinterpret_cast<uint4*>(out);
  out4[static_cast<size_t>(row) * static_cast<size_t>(i8) + static_cast<size_t>(idx)] = ov;
}

__global__ void dcu_rope_neox_bf16_kernel(
    hip_bfloat16* __restrict__ qk,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int64_t* __restrict__ positions,
    int num_tokens,
    int num_heads,
    int head_dim,
    int rotary_dim) {
  const int tok = static_cast<int>(blockIdx.y);
  const int head = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(threadIdx.x);
  const int half_rot = rotary_dim >> 1;
  if (tok >= num_tokens || head >= num_heads || pair >= half_rot) {
    return;
  }
  const int64_t pos = positions[tok];
  const float c = cos_table[pos * static_cast<int64_t>(half_rot) + pair];
  const float s = sin_table[pos * static_cast<int64_t>(half_rot) + pair];
  hip_bfloat16* vec =
      qk + (static_cast<size_t>(tok) * static_cast<size_t>(num_heads) + static_cast<size_t>(head)) *
               static_cast<size_t>(head_dim);
  const float x0 = static_cast<float>(vec[pair]);
  const float x1 = static_cast<float>(vec[pair + half_rot]);
  vec[pair] = hip_bfloat16(x0 * c - x1 * s);
  vec[pair + half_rot] = hip_bfloat16(x1 * c + x0 * s);
}

}  // namespace xengine_dcu

extern "C" {

hipError_t xengine_dcu_rmsnorm_bf16(
    const void* x,
    void* residual_inout,
    const void* weight,
    void* out,
    int rows,
    int hidden_size,
    float eps,
    int zero_centered,
    hipStream_t stream) {
  if (rows <= 0 || hidden_size <= 0 || (hidden_size & 7) != 0) {
    return hipErrorInvalidValue;
  }
  if (hidden_size <= 1024) {
    hipLaunchKernelGGL(
        xengine_dcu::dcu_rmsnorm_bf16_wave64_kernel,
        dim3(static_cast<unsigned int>(rows)),
        dim3(64u),
        0,
        stream,
        static_cast<const hip_bfloat16*>(x),
        static_cast<hip_bfloat16*>(residual_inout),
        static_cast<const hip_bfloat16*>(weight),
        static_cast<hip_bfloat16*>(out),
        hidden_size,
        eps,
        zero_centered,
        residual_inout != nullptr ? 1 : 0);
    return hipGetLastError();
  }
  const int threads = (hidden_size >= 2048) ? 256 : 128;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_rmsnorm_bf16_kernel,
      dim3(static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      static_cast<const hip_bfloat16*>(x),
      static_cast<hip_bfloat16*>(residual_inout),
      static_cast<const hip_bfloat16*>(weight),
      static_cast<hip_bfloat16*>(out),
      hidden_size,
      eps,
      zero_centered,
      residual_inout != nullptr ? 1 : 0);
  return hipGetLastError();
}

hipError_t xengine_dcu_swiglu_bf16(
    const void* gate_up,
    void* out,
    int rows,
    int inter_size,
    hipStream_t stream) {
  if (rows <= 0 || inter_size <= 0 || (inter_size & 7) != 0) {
    return hipErrorInvalidValue;
  }
  const int i8 = inter_size >> 3;
  const int threads = 256;
  const dim3 grid(
      static_cast<unsigned int>((i8 + threads - 1) / threads),
      static_cast<unsigned int>(rows));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_swiglu_bf16_kernel,
      grid,
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      static_cast<const hip_bfloat16*>(gate_up),
      static_cast<hip_bfloat16*>(out),
      rows,
      inter_size);
  return hipGetLastError();
}

hipError_t xengine_dcu_rope_neox_bf16(
    void* qk,
    const float* cos_table,
    const float* sin_table,
    const int64_t* positions,
    int num_tokens,
    int num_heads,
    int head_dim,
    int rotary_dim,
    hipStream_t stream) {
  if (num_tokens <= 0 || num_heads <= 0 || rotary_dim <= 0 || (rotary_dim & 1) != 0) {
    return hipErrorInvalidValue;
  }
  const int half_rot = rotary_dim >> 1;
  const int threads = ((half_rot + 63) / 64) * 64;
  const dim3 grid(static_cast<unsigned int>(num_heads), static_cast<unsigned int>(num_tokens));
  hipLaunchKernelGGL(
      xengine_dcu::dcu_rope_neox_bf16_kernel,
      grid,
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      static_cast<hip_bfloat16*>(qk),
      cos_table,
      sin_table,
      positions,
      num_tokens,
      num_heads,
      head_dim,
      rotary_dim);
  return hipGetLastError();
}

}  // extern "C"
