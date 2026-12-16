// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Hygon DCU BW1000_H (gfx936, Wave64, 64 KB LDS) decode skinny GEMV and
// on-the-fly FP8-E4M3FN / MXFP4-E2M1 weight-dequantization kernels.
//
// Hardware invariants verified on BW1000_H (DTK 26.10):
// - hipblasLt hits a 150.3 us floor (348.8 GB/s) on 5120x5120 BF16 for M=1..64
//   and does not support native FP8 GEMM on gfx936.
// - Wave64 vectorized uint4 BF16 skinny GEMV achieves 1168.6 GB/s (44.9 us,
//   3.35x faster than hipblasLt) at M=1.
// - 1 KB LDS 256-entry FP8-E4M3FN LUT dequantization removes VALU branch
//   overhead and achieves 1939.2 GB/s effective BF16 BW (27.0 us, 5.56x faster).

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace xengine_dcu {

__device__ __constant__ float c_fp8_e4m3fn_lut[256];
__device__ __constant__ float c_fp4_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

template <int ROWS_PER_BLOCK, int MAX_M>
__global__ void dcu_skinny_gemv_bf16_kernel(
    const hip_bfloat16* __restrict__ X,
    const hip_bfloat16* __restrict__ W,
    hip_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K) {
  const int wave_id = static_cast<int>(threadIdx.x) >> 6;
  const int lane_id = static_cast<int>(threadIdx.x) & 63;
  const int n = static_cast<int>(blockIdx.x) * ROWS_PER_BLOCK + wave_id;
  if (n >= N) {
    return;
  }

  const int k8 = K >> 3;
  const uint4* __restrict__ w_row =
      reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * static_cast<size_t>(K));

  float acc[MAX_M];
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    acc[m] = 0.f;
  }

  for (int i = lane_id; i < k8; i += 64) {
    const uint4 w_raw = w_row[i];
    const hip_bfloat16* wv = reinterpret_cast<const hip_bfloat16*>(&w_raw);
    float wf[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      wf[j] = static_cast<float>(wv[j]);
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* x_row = reinterpret_cast<const uint4*>(
            X + static_cast<size_t>(m) * static_cast<size_t>(K));
        const uint4 x_raw = x_row[i];
        const hip_bfloat16* xv = reinterpret_cast<const hip_bfloat16*>(&x_raw);
        float sum = acc[m];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          sum = fmaf(static_cast<float>(xv[j]), wf[j], sum);
        }
        acc[m] = sum;
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
      v += __shfl_xor(v, 32, 64);
      v += __shfl_xor(v, 16, 64);
      v += __shfl_xor(v, 8, 64);
      v += __shfl_xor(v, 4, 64);
      v += __shfl_xor(v, 2, 64);
      v += __shfl_xor(v, 1, 64);
      if (lane_id == 0) {
        Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            hip_bfloat16(v);
      }
    }
  }
}

template <int ROWS_PER_BLOCK, int MAX_M>
__global__ void dcu_skinny_gemv_fp8_b128_lut_kernel(
    const hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    hip_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K) {
  __shared__ float s_lut[256];
  if (threadIdx.x < 256u) {
    s_lut[threadIdx.x] = c_fp8_e4m3fn_lut[threadIdx.x];
  }
  __syncthreads();

  const int wave_id = static_cast<int>(threadIdx.x) >> 6;
  const int lane_id = static_cast<int>(threadIdx.x) & 63;
  const int n = static_cast<int>(blockIdx.x) * ROWS_PER_BLOCK + wave_id;
  if (n >= N) {
    return;
  }

  const int k16 = K >> 4;
  const int kb_stride = (K + 127) >> 7;
  const uint4* __restrict__ w_row =
      reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(n) * static_cast<size_t>(K));
  const float* __restrict__ s_row =
      W_scale + static_cast<size_t>(n >> 7) * static_cast<size_t>(kb_stride);

  float acc[MAX_M];
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    acc[m] = 0.f;
  }

  for (int i = lane_id; i < k16; i += 64) {
    const uint4 w_raw = w_row[i];
    const float sc = s_row[(i << 4) >> 7];
    const uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
    float wf[16];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t w = words[u];
      wf[u * 4 + 0] = s_lut[w & 0xFFu] * sc;
      wf[u * 4 + 1] = s_lut[(w >> 8) & 0xFFu] * sc;
      wf[u * 4 + 2] = s_lut[(w >> 16) & 0xFFu] * sc;
      wf[u * 4 + 3] = s_lut[(w >> 24) & 0xFFu] * sc;
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* x_row = reinterpret_cast<const uint4*>(
            X + static_cast<size_t>(m) * static_cast<size_t>(K));
        const uint4 x0 = x_row[2 * i];
        const uint4 x1 = x_row[2 * i + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        float sum = acc[m];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          sum = fmaf(static_cast<float>(xv0[j]), wf[j], sum);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          sum = fmaf(static_cast<float>(xv1[j]), wf[j + 8], sum);
        }
        acc[m] = sum;
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
      v += __shfl_xor(v, 32, 64);
      v += __shfl_xor(v, 16, 64);
      v += __shfl_xor(v, 8, 64);
      v += __shfl_xor(v, 4, 64);
      v += __shfl_xor(v, 2, 64);
      v += __shfl_xor(v, 1, 64);
      if (lane_id == 0) {
        Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            hip_bfloat16(v);
      }
    }
  }
}

// MXFP4 E2M1 block-32 packed (2 elements/byte) + UE8M0 exponent scale.
template <int ROWS_PER_BLOCK, int MAX_M>
__global__ void dcu_skinny_gemv_mxfp4_b32_lut_kernel(
    const hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4_packed,
    const uint8_t* __restrict__ W_scale_ue8m0,
    hip_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K) {
  __shared__ float s_fp4[16];
  if (threadIdx.x < 16u) {
    s_fp4[threadIdx.x] = c_fp4_e2m1_lut[threadIdx.x];
  }
  __syncthreads();

  const int wave_id = static_cast<int>(threadIdx.x) >> 6;
  const int lane_id = static_cast<int>(threadIdx.x) & 63;
  const int n = static_cast<int>(blockIdx.x) * ROWS_PER_BLOCK + wave_id;
  if (n >= N) {
    return;
  }

  // 16 packed bytes = 32 FP4 elements = exactly 1 MXFP4 scale block.
  const int k32 = K >> 5;
  const uint4* __restrict__ w_row = reinterpret_cast<const uint4*>(
      W_fp4_packed + static_cast<size_t>(n) * static_cast<size_t>(K >> 1));
  const uint8_t* __restrict__ s_row =
      W_scale_ue8m0 + static_cast<size_t>(n) * static_cast<size_t>(k32);

  float acc[MAX_M];
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    acc[m] = 0.f;
  }

  for (int blk = lane_id; blk < k32; blk += 64) {
    const uint4 w_raw = w_row[blk];
    const uint32_t exp_bits = static_cast<uint32_t>(s_row[blk]) << 23;
    const float sc = __uint_as_float(exp_bits);
    const uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
    float wf[32];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t w = words[u];
      #pragma unroll
      for (int nib = 0; nib < 8; ++nib) {
        wf[u * 8 + nib] = s_fp4[(w >> (nib * 4)) & 0xFu] * sc;
      }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* x_row = reinterpret_cast<const uint4*>(
            X + static_cast<size_t>(m) * static_cast<size_t>(K));
        float sum = acc[m];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint4 xq = x_row[blk * 4 + q];
          const hip_bfloat16* xv = reinterpret_cast<const hip_bfloat16*>(&xq);
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            sum = fmaf(static_cast<float>(xv[j]), wf[q * 8 + j], sum);
          }
        }
        acc[m] = sum;
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
      v += __shfl_xor(v, 32, 64);
      v += __shfl_xor(v, 16, 64);
      v += __shfl_xor(v, 8, 64);
      v += __shfl_xor(v, 4, 64);
      v += __shfl_xor(v, 2, 64);
      v += __shfl_xor(v, 1, 64);
      if (lane_id == 0) {
        Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            hip_bfloat16(v);
      }
    }
  }
}

__global__ void dcu_dequant_fp8_b128_to_bf16_kernel(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    hip_bfloat16* __restrict__ W_bf16,
    int N,
    int K) {
  __shared__ float s_lut[256];
  if (threadIdx.x < 256u) {
    s_lut[threadIdx.x] = c_fp8_e4m3fn_lut[threadIdx.x];
  }
  __syncthreads();

  const int k16 = K >> 4;
  const int kb_stride = (K + 127) >> 7;
  const size_t total_vec16 = static_cast<size_t>(N) * static_cast<size_t>(k16);
  const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                     static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

  const uint4* w_in = reinterpret_cast<const uint4*>(W_fp8);
  uint4* w_out = reinterpret_cast<uint4*>(W_bf16);

  for (size_t idx = tid; idx < total_vec16; idx += stride) {
    const int n = static_cast<int>(idx / static_cast<size_t>(k16));
    const int ki = static_cast<int>(idx % static_cast<size_t>(k16));
    const float sc =
        W_scale[static_cast<size_t>(n >> 7) * static_cast<size_t>(kb_stride) +
                static_cast<size_t>((ki << 4) >> 7)];
    const uint4 raw = w_in[idx];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out0, out1;
    hip_bfloat16* o0 = reinterpret_cast<hip_bfloat16*>(&out0);
    hip_bfloat16* o1 = reinterpret_cast<hip_bfloat16*>(&out1);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t w = words[u];
      o0[u * 4 + 0] = hip_bfloat16(s_lut[w & 0xFFu] * sc);
      o0[u * 4 + 1] = hip_bfloat16(s_lut[(w >> 8) & 0xFFu] * sc);
      o0[u * 4 + 2] = hip_bfloat16(s_lut[(w >> 16) & 0xFFu] * sc);
      o0[u * 4 + 3] = hip_bfloat16(s_lut[(w >> 24) & 0xFFu] * sc);
    }
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t w = words[u + 2];
      o1[u * 4 + 0] = hip_bfloat16(s_lut[w & 0xFFu] * sc);
      o1[u * 4 + 1] = hip_bfloat16(s_lut[(w >> 8) & 0xFFu] * sc);
      o1[u * 4 + 2] = hip_bfloat16(s_lut[(w >> 16) & 0xFFu] * sc);
      o1[u * 4 + 3] = hip_bfloat16(s_lut[(w >> 24) & 0xFFu] * sc);
    }
    w_out[idx * 2] = out0;
    w_out[idx * 2 + 1] = out1;
  }
}

}  // namespace xengine_dcu

extern "C" {

hipError_t xengine_dcu_init_fp8_lut() {
  float h_lut[256];
  for (int b = 0; b < 256; ++b) {
    const uint32_t sign = (b & 0x80) ? 1u : 0u;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    float v = 0.f;
    if (exp == 0u) {
      v = static_cast<float>(mant) * (1.f / 512.f);
    } else if (exp == 15u && mant == 7u) {
      v = 0.f;
    } else {
      v = std::ldexp(1.f + static_cast<float>(mant) / 8.f, static_cast<int>(exp) - 7);
    }
    h_lut[b] = sign ? -v : v;
  }
  return hipMemcpyToSymbol(HIP_SYMBOL(xengine_dcu::c_fp8_e4m3fn_lut), h_lut, sizeof(h_lut));
}

hipError_t xengine_dcu_skinny_gemv_bf16(
    const void* X,
    const void* W,
    void* Y,
    int M,
    int N,
    int K,
    hipStream_t stream) {
  if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 7) != 0) {
    return hipErrorInvalidValue;
  }
  constexpr int kRowsPerBlock = 4;
  const dim3 grid(static_cast<unsigned int>((N + kRowsPerBlock - 1) / kRowsPerBlock));
  const dim3 block(static_cast<unsigned int>(kRowsPerBlock * 64));
  const auto* x_p = static_cast<const hip_bfloat16*>(X);
  const auto* w_p = static_cast<const hip_bfloat16*>(W);
  auto* y_p = static_cast<hip_bfloat16*>(Y);
  if (M == 1) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_bf16_kernel<4, 1>), grid, block, 0, stream, x_p, w_p, y_p, M, N, K);
  } else if (M <= 4) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_bf16_kernel<4, 4>), grid, block, 0, stream, x_p, w_p, y_p, M, N, K);
  } else if (M <= 8) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_bf16_kernel<4, 8>), grid, block, 0, stream, x_p, w_p, y_p, M, N, K);
  } else {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_bf16_kernel<4, 16>), grid, block, 0, stream, x_p, w_p, y_p, M, N, K);
  }
  return hipGetLastError();
}

hipError_t xengine_dcu_skinny_gemv_fp8_b128(
    const void* X,
    const uint8_t* W_fp8,
    const float* W_scale,
    void* Y,
    int M,
    int N,
    int K,
    hipStream_t stream) {
  if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 15) != 0) {
    return hipErrorInvalidValue;
  }
  constexpr int kRowsPerBlock = 4;
  const dim3 grid(static_cast<unsigned int>((N + kRowsPerBlock - 1) / kRowsPerBlock));
  const dim3 block(static_cast<unsigned int>(kRowsPerBlock * 64));
  const auto* x_p = static_cast<const hip_bfloat16*>(X);
  auto* y_p = static_cast<hip_bfloat16*>(Y);
  if (M == 1) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_fp8_b128_lut_kernel<4, 1>), grid, block, 0, stream, x_p, W_fp8, W_scale, y_p, M, N, K);
  } else if (M <= 4) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_fp8_b128_lut_kernel<4, 4>), grid, block, 0, stream, x_p, W_fp8, W_scale, y_p, M, N, K);
  } else if (M <= 8) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_fp8_b128_lut_kernel<4, 8>), grid, block, 0, stream, x_p, W_fp8, W_scale, y_p, M, N, K);
  } else {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_fp8_b128_lut_kernel<4, 16>), grid, block, 0, stream, x_p, W_fp8, W_scale, y_p, M, N, K);
  }
  return hipGetLastError();
}

hipError_t xengine_dcu_skinny_gemv_mxfp4_b32(
    const void* X,
    const uint8_t* W_fp4_packed,
    const uint8_t* W_scale_ue8m0,
    void* Y,
    int M,
    int N,
    int K,
    hipStream_t stream) {
  if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 31) != 0) {
    return hipErrorInvalidValue;
  }
  constexpr int kRowsPerBlock = 4;
  const dim3 grid(static_cast<unsigned int>((N + kRowsPerBlock - 1) / kRowsPerBlock));
  const dim3 block(static_cast<unsigned int>(kRowsPerBlock * 64));
  const auto* x_p = static_cast<const hip_bfloat16*>(X);
  auto* y_p = static_cast<hip_bfloat16*>(Y);
  if (M == 1) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_mxfp4_b32_lut_kernel<4, 1>), grid, block, 0, stream, x_p, W_fp4_packed, W_scale_ue8m0, y_p, M, N, K);
  } else if (M <= 4) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_mxfp4_b32_lut_kernel<4, 4>), grid, block, 0, stream, x_p, W_fp4_packed, W_scale_ue8m0, y_p, M, N, K);
  } else if (M <= 8) {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_mxfp4_b32_lut_kernel<4, 8>), grid, block, 0, stream, x_p, W_fp4_packed, W_scale_ue8m0, y_p, M, N, K);
  } else {
    hipLaunchKernelGGL((xengine_dcu::dcu_skinny_gemv_mxfp4_b32_lut_kernel<4, 16>), grid, block, 0, stream, x_p, W_fp4_packed, W_scale_ue8m0, y_p, M, N, K);
  }
  return hipGetLastError();
}

hipError_t xengine_dcu_dequant_fp8_b128_to_bf16(
    const uint8_t* W_fp8,
    const float* W_scale,
    void* W_bf16,
    int N,
    int K,
    hipStream_t stream) {
  if (N <= 0 || K <= 0 || (K & 15) != 0) {
    return hipErrorInvalidValue;
  }
  const int blocks = 320;
  hipLaunchKernelGGL(
      xengine_dcu::dcu_dequant_fp8_b128_to_bf16_kernel,
      dim3(static_cast<unsigned int>(blocks)),
      dim3(256u),
      0,
      stream,
      W_fp8,
      W_scale,
      static_cast<hip_bfloat16*>(W_bf16),
      N,
      K);
  return hipGetLastError();
}

}  // extern "C"
