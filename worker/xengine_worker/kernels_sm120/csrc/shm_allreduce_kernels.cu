
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cg = cooperative_groups;

#define XENGINE_CUDA_CHECK(expr)                                                      \
    do {                                                                            \
        cudaError_t _err = (expr);                                                  \
        if (_err != cudaSuccess) {                                                  \
            throw std::runtime_error(                                               \
                std::string("CUDA error: ") + cudaGetErrorString(_err));            \
        }                                                                           \
    } while (0)

namespace {

constexpr int kNumRingSlots = 4;
constexpr int kMaxRanks = 8;
constexpr int kOneShotMaxVecsLegacy = 1024;
constexpr int kPxbOneShotMinVecs = 1024;
constexpr int kPxbTwoShotMinVecs = 4097;
constexpr int64_t kShmV5AbortOffset = 98304;
constexpr int64_t kArgmaxAbortOffset = 128;
// ~90 seconds at 2.5 GHz boost clock; checked only every 4096 spin iterations.
constexpr uint64_t kSpinTimeoutCycles = 225000000000ULL;

__device__ __forceinline__ uint64_t sys_load_acquire_u64(const uint64_t* addr) {
    uint64_t val;
    asm volatile("ld.global.acquire.sys.b64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ void sys_store_release_u64(uint64_t* addr, uint64_t val) {
    asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

__device__ __forceinline__ void gpu_store_release_u64(uint64_t* addr, uint64_t val) {
    asm volatile("st.global.release.gpu.b64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

inline bool sm120_pdl_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("XENGINE_SM120_PDL");
        return v == nullptr || (v[0] != '0' || v[1] != '\0');
    }();
    return enabled;
}
__device__ __forceinline__ bool gpu_spin_wait_ge_u64(const uint64_t* flag_addr, uint64_t target, const uint64_t* abort_addr) {
    uint32_t iters = 0;
    uint64_t start_cycle = 0, val = 0;
    for (;; __nanosleep(48)) {
        asm volatile("ld.global.acquire.gpu.b64 %0, [%1];" : "=l"(val) : "l"(flag_addr) : "memory");
        if (val >= target) return true;
        if ((++iters & 0xFFFU) == 0U) {
            if (sys_load_acquire_u64(abort_addr) != 0ULL) return false;
            const uint64_t now = clock64();
            if (start_cycle == 0ULL) start_cycle = now;
            else if (now - start_cycle > kSpinTimeoutCycles) return false;
        }
    }
}

__device__ __forceinline__ bool spin_wait_ge_u64(
    const uint64_t* flag_addr,
    uint64_t target,
    const uint64_t* abort_addr) {
    uint32_t iters = 0;
    uint64_t start_cycle = 0;
    while (sys_load_acquire_u64(flag_addr) < target) {
        __nanosleep(24);
        if ((++iters & 0xFFFU) == 0U) {
            if (sys_load_acquire_u64(abort_addr) != 0ULL) {
                return false;
            }
            const uint64_t now = clock64();
            if (start_cycle == 0ULL) {
                start_cycle = now;
            } else if (now - start_cycle > kSpinTimeoutCycles) {
                return false;
            }
        }
    }
    return true;
}

__device__ __forceinline__ uint4 ld_cv_uint4(const uint4* addr) {
    uint4 v;
    asm volatile(
        "ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(addr)
        : "memory");
    return v;
}

__device__ __forceinline__ void st_wt_uint4(uint4* addr, uint4 v) {
    asm volatile(
        "st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
}

union Pack128Bf16 {
    uint4 u4;
    __nv_bfloat162 pairs[4];
    __nv_bfloat16 elems[8];
};

__device__ __forceinline__ void load_peer_vecs(
    uint4 (&vals)[kMaxRanks],
    const uint4* __restrict__ input_vec,
    char* const* peer_shm,
    int slot,
    int64_t slot_stride_bytes,
    int64_t idx,
    int rank,
    int world_size) {
    const int64_t slot_offset = 131072 + static_cast<int64_t>(slot) * slot_stride_bytes;
    if (world_size == kMaxRanks) {
        #pragma unroll
        for (int p = 0; p < kMaxRanks; ++p) {
            const uint4* p_in = reinterpret_cast<const uint4*>(peer_shm[p] + slot_offset);
            vals[p] = (p == rank) ? __ldcs(input_vec + idx) : ld_cv_uint4(p_in + idx);
        }
        return;
    }
    #pragma unroll
    for (int p = 0; p < kMaxRanks; ++p) {
        if (p < world_size) {
            const uint4* p_in = reinterpret_cast<const uint4*>(peer_shm[p] + slot_offset);
            vals[p] = (p == rank) ? __ldcs(input_vec + idx) : ld_cv_uint4(p_in + idx);
        }
    }
}

__device__ __forceinline__ void accumulate_peer_vecs(
    float (&acc)[8], const uint4 (&vals)[kMaxRanks], int world_size) {
    if (world_size == kMaxRanks) {
        Pack128Bf16 v0, v1, v2, v3, v4, v5, v6, v7;
        v0.u4 = vals[0];
        v1.u4 = vals[1];
        v2.u4 = vals[2];
        v3.u4 = vals[3];
        v4.u4 = vals[4];
        v5.u4 = vals[5];
        v6.u4 = vals[6];
        v7.u4 = vals[7];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __bfloat1622float2(v0.pairs[j]);
            const float2 f1 = __bfloat1622float2(v1.pairs[j]);
            const float2 f2 = __bfloat1622float2(v2.pairs[j]);
            const float2 f3 = __bfloat1622float2(v3.pairs[j]);
            const float2 f4 = __bfloat1622float2(v4.pairs[j]);
            const float2 f5 = __bfloat1622float2(v5.pairs[j]);
            const float2 f6 = __bfloat1622float2(v6.pairs[j]);
            const float2 f7 = __bfloat1622float2(v7.pairs[j]);
            acc[2 * j] += ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
            acc[2 * j + 1] += ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
        }
        return;
    }
    #pragma unroll
    for (int p = 0; p < kMaxRanks; ++p) {
        if (p < world_size) {
            Pack128Bf16 v;
            v.u4 = vals[p];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(v.pairs[j]);
                acc[2 * j] += f.x;
                acc[2 * j + 1] += f.y;
            }
        }
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, mask);
    }
    return val;
}

// Single-file fallback kernel used when `exchange_group is None` (standalone tests).
__global__ void host_mapped_two_shot_fused_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ output_vec,
    uint64_t* __restrict__ control,
    char* __restrict__ host_base,
    int64_t data_base_offset,
    int64_t slot_stride_bytes,
    int64_t rank_stride_bytes,
    int64_t num_vecs,
    int rank,
    int world_size) {
    uint64_t* in_flags = reinterpret_cast<uint64_t*>(host_base) + blockIdx.x * kMaxRanks;
    uint64_t* red_flags = reinterpret_cast<uint64_t*>(host_base + 4096) + blockIdx.x * kMaxRanks;
    uint64_t* done_flags = reinterpret_cast<uint64_t*>(host_base + 8192) + blockIdx.x * kMaxRanks;

    __shared__ uint64_t s_step;
    if (threadIdx.x == 0) {
        const uint64_t next_step = control[blockIdx.x] + 1ULL;
        control[blockIdx.x] = next_step;
        s_step = next_step;
    }
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kNumRingSlots - 1));

    const int64_t chunk_begin = (num_vecs * static_cast<int64_t>(blockIdx.x)) / gridDim.x;
    const int64_t chunk_end = (num_vecs * static_cast<int64_t>(blockIdx.x + 1)) / gridDim.x;
    const int64_t chunk_len = chunk_end - chunk_begin;

    if (step > static_cast<uint64_t>(kNumRingSlots)) {
        const uint64_t min_done = step - static_cast<uint64_t>(kNumRingSlots);
        if (threadIdx.x < world_size) {
            while (sys_load_acquire_u64(done_flags + threadIdx.x) < min_done) {
                __nanosleep(64);
            }
        }
        __syncthreads();
    }

    char* slot_base = host_base + data_base_offset + static_cast<int64_t>(slot) * slot_stride_bytes;
    char* slot_inputs_base = slot_base;
    char* slot_reduced_base = slot_base + static_cast<int64_t>(world_size) * rank_stride_bytes;

    uint4* local_shm_in = reinterpret_cast<uint4*>(
        slot_inputs_base + static_cast<int64_t>(rank) * rank_stride_bytes);
    for (int64_t idx = chunk_begin + threadIdx.x; idx < chunk_end; idx += blockDim.x) {
        st_wt_uint4(local_shm_in + idx, input_vec[idx]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        sys_store_release_u64(in_flags + rank, step);
    }
    if (threadIdx.x < world_size) {
        while (sys_load_acquire_u64(in_flags + threadIdx.x) < step) {
            __nanosleep(32);
        }
    }
    __syncthreads();

    if (num_vecs <= kOneShotMaxVecsLegacy) {
        for (int64_t idx = chunk_begin + threadIdx.x; idx < chunk_end; idx += blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int peer = 0; peer < kMaxRanks; ++peer) {
                if (peer < world_size) {
                    const uint4* peer_in = reinterpret_cast<const uint4*>(
                        slot_inputs_base + static_cast<int64_t>(peer) * rank_stride_bytes);
                    Pack128Bf16 p;
                    p.u4 = ld_cv_uint4(peer_in + idx);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(p.pairs[j]);
                        acc[2 * j] += f2.x;
                        acc[2 * j + 1] += f2.y;
                    }
                }
            }
            Pack128Bf16 out_pack;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out_pack.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
            }
            output_vec[idx] = out_pack.u4;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            sys_store_release_u64(done_flags + rank, step);
        }
        return;
    }

    const int64_t sub_begin = chunk_begin + (chunk_len * rank) / world_size;
    const int64_t sub_end = chunk_begin + (chunk_len * (rank + 1)) / world_size;
    uint4* local_shm_red = reinterpret_cast<uint4*>(
        slot_reduced_base + static_cast<int64_t>(rank) * rank_stride_bytes);

    for (int64_t idx = sub_begin + threadIdx.x; idx < sub_end; idx += blockDim.x) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int peer = 0; peer < kMaxRanks; ++peer) {
            if (peer < world_size) {
                const uint4* peer_in = reinterpret_cast<const uint4*>(
                    slot_inputs_base + static_cast<int64_t>(peer) * rank_stride_bytes);
                Pack128Bf16 p;
                p.u4 = ld_cv_uint4(peer_in + idx);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(p.pairs[j]);
                    acc[2 * j] += f2.x;
                    acc[2 * j + 1] += f2.y;
                }
            }
        }
        Pack128Bf16 out_pack;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_pack.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        st_wt_uint4(local_shm_red + idx, out_pack.u4);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        sys_store_release_u64(red_flags + rank, step);
    }
    if (threadIdx.x < world_size) {
        while (sys_load_acquire_u64(red_flags + threadIdx.x) < step) {
            __nanosleep(64);
        }
    }
    __syncthreads();

    for (int owner = 0; owner < world_size; ++owner) {
        const int64_t owner_begin = chunk_begin + (chunk_len * owner) / world_size;
        const int64_t owner_end = chunk_begin + (chunk_len * (owner + 1)) / world_size;
        const uint4* owner_red = reinterpret_cast<const uint4*>(
            slot_reduced_base + static_cast<int64_t>(owner) * rank_stride_bytes);
        for (int64_t idx = owner_begin + threadIdx.x; idx < owner_end; idx += blockDim.x) {
            output_vec[idx] = ld_cv_uint4(owner_red + idx);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sys_store_release_u64(done_flags + rank, step);
    }
}

// Per-rank NUMA-local SHM region layout (`shm_v5`):
// [0 .. 32768):     in_flag[block][peer]   (64B per (block, peer) -> zero false sharing & local-NUMA spin)
// [32768 .. 65536): red_flag[block][peer]  (64B per (block, peer))
// [65536 .. 98304): done_flag[block][peer] (64B per (block, peer))
// [98304 .. 98368): abort_flag             (64B cacheline-isolated cluster abort word)
// [131072 .. ):     4 ring slots * (in_data + red_data)
// Inline 128-bit `FP12 + BFP7` packet (`1x uint4` = 16B per 16 BF16s = 50% cross-SHM size):
// - `hdr16 = (h1_big << 15) | (fp12 << 3) | (sh & 7)`
//   * `fp12` (`16..0xFD0`): 8-bit FP32 exponent + 4-bit FP32 mantissa rounded up from `big_max / 63.0f`
//   * `fp12 == 0xFFF`: reserved non-finite escape header (`q[i]`: 0=0.0f, 1=+Inf, 2=-Inf, 3=qNaN)
//   * `sh`:   3-bit `4^sh` relative shift between sub-blocks `v[0..7]` and `v[8..15]` (up to 16,384x)
// - `payload`: 16x 7-bit two's-complement signed integers `[-63..+63]`
__device__ __forceinline__ uint4 pack_fp12_bfp7_words(
    uint32_t hdr16,
    const uint32_t (&q)[16]) {
    const uint32_t w0 = hdr16 | (q[0] << 16) | (q[1] << 23) | ((q[2] & 0x3U) << 30);
    const uint32_t w1 =
        (q[2] >> 2) | (q[3] << 5) | (q[4] << 12) | (q[5] << 19) | ((q[6] & 0x3FU) << 26);
    const uint32_t w2 = (q[6] >> 6) | (q[7] << 1) | (q[8] << 8) | (q[9] << 15) |
        (q[10] << 22) | ((q[11] & 0x7U) << 29);
    const uint32_t w3 =
        (q[11] >> 3) | (q[12] << 4) | (q[13] << 11) | (q[14] << 18) | (q[15] << 25);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ uint4 pack_fp12_bfp7(const float (&v)[16]) {
    float amax0 = 0.0f;
    float amax1 = 0.0f;
    uint32_t has_non_finite = 0U;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t b0 = __float_as_uint(v[i]) & 0x7FFFFFFFU;
        const uint32_t b1 = __float_as_uint(v[i + 8]) & 0x7FFFFFFFU;
        if (b0 >= 0x7F800000U || b1 >= 0x7F800000U) {
            has_non_finite = 1U;
        }
        amax0 = fmaxf(amax0, __uint_as_float(b0));
        amax1 = fmaxf(amax1, __uint_as_float(b1));
    }
    if (__builtin_expect(has_non_finite != 0U, 0)) {
        uint32_t q_nf[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t bits = __float_as_uint(v[i]);
            const uint32_t abs_bits = bits & 0x7FFFFFFFU;
            if (abs_bits > 0x7F800000U) {
                q_nf[i] = 3U;
            } else if (abs_bits == 0x7F800000U) {
                q_nf[i] = (bits & 0x80000000U) ? 2U : 1U;
            } else {
                q_nf[i] = 0U;
            }
        }
        return pack_fp12_bfp7_words(0xFFFU << 3, q_nf);
    }
    const uint32_t h1_big = (amax1 > amax0) ? 1U : 0U;
    const float big_max = h1_big ? amax1 : amax0;
    const float sml_max = h1_big ? amax0 : amax1;
    if (big_max < 1.0e-36f) {
        return make_uint4(0U, 0U, 0U, 0U);
    }
    const uint32_t raw_bits = __float_as_uint(big_max * (1.0f / 63.0f));
    uint32_t fp12 = min(0xFD0U, (raw_bits + 0x0007FFFFU) >> 19);
    if (fp12 < 16U) {
        return make_uint4(0U, 0U, 0U, 0U);
    }
    const float inv_big = 1.0f / __uint_as_float(fp12 << 19);
    uint32_t sh = 0U;
    float inv_sml = 0.0f;
    if (sml_max > 1.0e-36f) {
        const int log2_r =
            static_cast<int>((__float_as_uint(big_max / sml_max) >> 23) & 0xFFU) - 127;
        sh = static_cast<uint32_t>(min(7, max(0, log2_r >> 1)));
        inv_sml = inv_big * __uint_as_float((127U + 2U * sh) << 23);
    }
    const float inv0 = h1_big ? inv_sml : inv_big;
    const float inv1 = h1_big ? inv_big : inv_sml;

    uint32_t q[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = static_cast<uint32_t>(max(-63, min(63, __float2int_rn(v[i] * inv0)))) & 0x7FU;
        q[i + 8] =
            static_cast<uint32_t>(max(-63, min(63, __float2int_rn(v[i + 8] * inv1)))) & 0x7FU;
    }
    const uint32_t hdr16 = (h1_big << 15) | ((fp12 & 0xFFFU) << 3) | (sh & 0x7U);
    return pack_fp12_bfp7_words(hdr16, q);
}

__device__ __forceinline__ int sign_ext7(uint32_t u) {
    return static_cast<int>((u ^ 0x40U) - 0x40U);
}

__device__ __forceinline__ void unpack_accum_fp12_bfp7(uint4 pkt, float (&acc)[16]) {
    const uint32_t hdr16 = pkt.x & 0xFFFFU;
    const uint32_t fp12 = (hdr16 >> 3) & 0xFFFU;
    if (fp12 == 0U) {
        return;
    }
    const uint32_t q[16] = {
        (pkt.x >> 16) & 0x7FU,
        (pkt.x >> 23) & 0x7FU,
        ((pkt.x >> 30) | (pkt.y << 2)) & 0x7FU,
        (pkt.y >> 5) & 0x7FU,
        (pkt.y >> 12) & 0x7FU,
        (pkt.y >> 19) & 0x7FU,
        ((pkt.y >> 26) | (pkt.z << 6)) & 0x7FU,
        (pkt.z >> 1) & 0x7FU,
        (pkt.z >> 8) & 0x7FU,
        (pkt.z >> 15) & 0x7FU,
        (pkt.z >> 22) & 0x7FU,
        ((pkt.z >> 29) | (pkt.w << 3)) & 0x7FU,
        (pkt.w >> 4) & 0x7FU,
        (pkt.w >> 11) & 0x7FU,
        (pkt.w >> 18) & 0x7FU,
        (pkt.w >> 25) & 0x7FU,
    };
    if (__builtin_expect(fp12 == 0xFFFU, 0)) {
        const float pos_inf = __uint_as_float(0x7F800000U);
        const float neg_inf = __uint_as_float(0xFF800000U);
        const float quiet_nan = __uint_as_float(0x7FC00000U);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (q[i] == 1U) {
                acc[i] += pos_inf;
            } else if (q[i] == 2U) {
                acc[i] += neg_inf;
            } else if (q[i] == 3U) {
                acc[i] += quiet_nan;
            }
        }
        return;
    }
    const float s_big = __uint_as_float(fp12 << 19);
    const float s_sml = s_big * __uint_as_float((127U - 2U * (hdr16 & 0x7U)) << 23);
    const float s0 = (hdr16 & 0x8000U) ? s_sml : s_big;
    const float s1 = (hdr16 & 0x8000U) ? s_big : s_sml;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += static_cast<float>(sign_ext7(q[i])) * s0;
        acc[i + 8] += static_cast<float>(sign_ext7(q[i + 8])) * s1;
    }
}

__device__ __forceinline__ void unpack_to_bf16_pair(uint4 pkt, uint4& out0, uint4& out1) {
    float tmp[16] = {0.f};
    unpack_accum_fp12_bfp7(pkt, tmp);
    Pack128Bf16 p0, p1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        p0.pairs[j] = __floats2bfloat162_rn(tmp[2 * j], tmp[2 * j + 1]);
        p1.pairs[j] = __floats2bfloat162_rn(tmp[8 + 2 * j], tmp[8 + 2 * j + 1]);
    }
    out0 = p0.u4;
    out1 = p1.u4;
}

__device__ __forceinline__ uint4 pack_bf16_pair(const uint4* __restrict__ vec, int64_t idx0) {
    Pack128Bf16 a0, a1;
    a0.u4 = vec[idx0];
    a1.u4 = vec[idx0 + 1];
    float v[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = __bfloat162float(a0.elems[j]);
        v[8 + j] = __bfloat162float(a1.elems[j]);
    }
    return pack_fp12_bfp7(v);
}

__global__ __launch_bounds__(512, 1) void shm_v5_allreduce_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ output_vec,
    uint64_t* __restrict__ control,
    char* const* __restrict__ rank_shm,
    char* __restrict__ my_hbm,
    char* __restrict__ pt_hbm,
    int64_t slot_stride_bytes,
    int64_t pxb_slot_stride_bytes,
    int64_t num_vecs,
    int rank,
    int world_size,
    int one_shot_max_vecs,
    int64_t pxb_max_vecs,
    int flag_base,
    int pxb_bfp,
    uint64_t* __restrict__ ar_cta_done = nullptr) {
    const int b_local = blockIdx.x;
    const int b = flag_base + b_local;
    auto signal_ar_cta_done = [&]() {
        if (threadIdx.x == 0 && ar_cta_done != nullptr) {
            __threadfence();
            gpu_store_release_u64(ar_cta_done + b_local, ar_cta_done[b_local] + 1ULL);
        }
    };
    __shared__ uint64_t s_step;
    __shared__ int s_aborted;
    __shared__ char* s_peer_shm[kMaxRanks];
    if (threadIdx.x < world_size) {
        s_peer_shm[threadIdx.x] = rank_shm[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const uint64_t ns = control[b] + 1ULL;
        control[b] = ns;
        s_step = ns;
        s_aborted = 0;
    }
    __syncthreads();
    const uint64_t step = s_step;
    const bool split_regime = (flag_base > 0 || (my_hbm != nullptr && gridDim.x >= 32 && gridDim.x <= 56));
    const int slot = split_regime
        ? ((flag_base > 0 ? 2 : 0) + static_cast<int>((step - 1ULL) & 1))
        : static_cast<int>((step - 1ULL) & 3);
    const int pxb_slot = static_cast<int>((step - 1ULL) & 1);
    const uint64_t ring_depth = (split_regime || my_hbm != nullptr) ? 2ULL : 4ULL;
    char* my_shm = s_peer_shm[rank];
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(my_shm + kShmV5AbortOffset);

    const int64_t c_begin = (num_vecs * b_local) / gridDim.x;
    const int64_t c_end = (num_vecs * (b_local + 1)) / gridDim.x;
    const int64_t c_len = c_end - c_begin;

    if (step > ring_depth) {
        const uint64_t min_done = step - ring_depth;
        if (threadIdx.x < world_size) {
            const uint64_t* my_done = reinterpret_cast<const uint64_t*>(
                my_shm + 65536 + (b * 8 + threadIdx.x) * 64);
            if (!spin_wait_ge_u64(my_done, min_done, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            signal_ar_cta_done();
            return;
        }
    }

    const int64_t half_slot = slot_stride_bytes / 2;
    uint4* my_in = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes);
    const bool can_pxb =
        (my_hbm != nullptr && pt_hbm != nullptr && (world_size == 8 || world_size == 4) && num_vecs <= pxb_max_vecs && c_len >= 8);
    const int num_pairs = world_size >> 1;
    const int pair_mask = num_pairs - 1;
    const int rank_mask = world_size - 1;
    const int64_t cur_pxb_stride = (flag_base > 0) ? 1310720LL : pxb_slot_stride_bytes;
    const int64_t pxb_base_off = 131072LL + (
        (flag_base > 0)
            ? (2LL * pxb_slot_stride_bytes + pxb_slot * cur_pxb_stride)
            : (pxb_slot * pxb_slot_stride_bytes)
    );

    if (can_pxb && pxb_bfp == 1 && num_vecs > kPxbOneShotMinVecs && num_vecs <= 20480 && (num_vecs & 15) == 0 && (num_vecs >> 4) >= gridDim.x) {
        const int parity = rank & 1, pair_id = rank >> 1, tid = threadIdx.x, sh = ((num_vecs & 127) == 0 && (num_vecs >> 7) >= gridDim.x) ? 7 : 4;
        const int64_t g16 = num_vecs >> sh, fb = ((g16 * b_local) / gridDim.x) << sh, fe = (b_local + 1 == gridDim.x) ? num_vecs : (((g16 * (b_local + 1)) / gridDim.x) << sh);
        const int64_t fm = fb + (((fe - fb) >> 2) << 1), p_fb = fb >> 1, p_fm = fm >> 1, p_fe = fe >> 1;
        const int64_t my_pb = parity ? p_fm : p_fb, my_pe = parity ? p_fe : p_fm, pt_pb = parity ? p_fb : p_fm, pt_pe = parity ? p_fm : p_fe;
        uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off);
        for (int64_t p = pt_pb + tid; p < pt_pe; p += blockDim.x) st_wt_uint4(pt_in + p, pack_bf16_pair(input_vec, p << 1));
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + b * 64), step, abort_flag)) s_aborted = 1;
        }
        __syncthreads();
        if (s_aborted) { signal_ar_cta_done(); return; }
        const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_base_off);
        uint4* my_hbm_sum = reinterpret_cast<uint4*>(my_hbm + pxb_base_off + cur_pxb_stride / 2);
        for (int64_t p = my_pb + tid; p < my_pe; p += blockDim.x) {
            Pack128Bf16 a0{input_vec[p << 1]}, a1{input_vec[(p << 1) + 1]};
            float v[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = __bfloat162float(a0.elems[j]); v[8 + j] = __bfloat162float(a1.elems[j]); }
            unpack_accum_fp12_bfp7(ld_cv_uint4(from_pt + p), v);
            const uint4 rq = pack_fp12_bfp7(v);
            my_hbm_sum[p] = rq;
            st_wt_uint4(my_in + p, rq);
        }
        __syncthreads();
        if (tid == 0) __threadfence_system();
        __syncthreads();
        if (tid < world_size) {
            const int dst = (rank + tid) & rank_mask;
            sys_store_release_u64(reinterpret_cast<uint64_t*>(s_peer_shm[dst] + (b * 8 + rank) * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + dst) * 64), step, abort_flag)) s_aborted = 1;
        }
        __syncthreads();
        if (s_aborted) { signal_ar_cta_done(); return; }
        pdl_launch_dependents();
        for (int64_t p = p_fb + tid; p < p_fe; p += blockDim.x) {
            const int h_par = (p < p_fm) ? 0 : 1;
            uint4 pkts[4];
            for (int k = 0; k < num_pairs; ++k) {
                const int q = (pair_id + k) & pair_mask, src_r = q * 2 + h_par;
                pkts[q] = (src_r == rank) ? my_hbm_sum[p] : ld_cv_uint4(reinterpret_cast<const uint4*>(s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes) + p);
            }
            float acc[16] = {0.f};
            for (int q = 0; q < num_pairs; ++q) unpack_accum_fp12_bfp7(pkts[q], acc);
            Pack128Bf16 o0, o1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { o0.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]); o1.pairs[j] = __floats2bfloat162_rn(acc[8 + 2 * j], acc[8 + 2 * j + 1]); }
            output_vec[p << 1] = o0.u4;
            output_vec[(p << 1) + 1] = o1.u4;
        }
        __syncthreads();
        if (tid < world_size) sys_store_release_u64(reinterpret_cast<uint64_t*>(s_peer_shm[tid] + 65536 + (b * 8 + rank) * 64), step);
        return;
    }

    // Hybrid CX8-partner P2P + pair Host-SHM 1-Shot (`16..64 KiB`)
    if (can_pxb && num_vecs > kPxbOneShotMinVecs && num_vecs <= one_shot_max_vecs) {
        const int parity = rank & 1;
        const int64_t c_mid = c_begin + c_len / 2;
        const int64_t my_hb = (parity == 0) ? c_begin : c_mid;
        const int64_t my_he = (parity == 0) ? c_mid : c_end;
        const int64_t pt_hb = (parity == 0) ? c_mid : c_begin;
        const int64_t pt_he = (parity == 0) ? c_end : c_mid;
        const int64_t half_pxb = cur_pxb_stride / 2;

        uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off);
        for (int64_t idx = pt_hb + threadIdx.x; idx < pt_he; idx += blockDim.x) {
            st_wt_uint4(pt_in + idx, input_vec[idx]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            signal_ar_cta_done();
            return;
        }

        const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_base_off);
        uint4* my_hbm_sum = reinterpret_cast<uint4*>(my_hbm + pxb_base_off + half_pxb);
        for (int64_t idx = my_hb + threadIdx.x; idx < my_he; idx += blockDim.x) {
            Pack128Bf16 a, bp, psum;
            a.u4 = input_vec[idx];
            bp.u4 = ld_cv_uint4(from_pt + idx);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __bfloat1622float2(a.pairs[j]);
                const float2 fb = __bfloat1622float2(bp.pairs[j]);
                psum.pairs[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
            }
            my_hbm_sum[idx] = psum.u4;
            st_wt_uint4(my_in + idx, psum.u4);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < world_size) {
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + (b * 8 + rank) * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + threadIdx.x) * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            signal_ar_cta_done();
            return;
        }

        pdl_launch_dependents();
        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            const int h_par = (idx < c_mid) ? 0 : 1;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int q = 0; q < num_pairs; ++q) {
                const int src_r = q * 2 + h_par;
                Pack128Bf16 pv;
                if (src_r == rank) {
                    pv.u4 = my_hbm_sum[idx];
                } else {
                    const uint4* p_in = reinterpret_cast<const uint4*>(
                        s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes);
                    pv.u4 = ld_cv_uint4(p_in + idx);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(pv.pairs[j]);
                    acc[2 * j] += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
            Pack128Bf16 out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
            }
            output_vec[idx] = out.u4;
        }
        __syncthreads();
        if (threadIdx.x < world_size) {
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64), step);
        }
        return;
    }

    // Hybrid CX8-partner P2P + pair Host-SHM 2-Shot (`>= 128 KiB`, up to `pxb_max_vecs`)
    if (can_pxb && num_vecs >= kPxbTwoShotMinVecs) {
        if (pxb_bfp != 0 && (num_vecs & 15) == 0 && (flag_base == 0 || num_vecs >= 15360)) {
            const int bfp_mode = (pxb_bfp == 2) ? 2 : 1;
            const int parity = rank & 1;
            const int pair_id = rank >> 1;
            const int tid = threadIdx.x;
            const int sh = ((num_vecs & 127) == 0 && (num_vecs >> 7) >= gridDim.x) ? 7 : 4;
            const int64_t g16 = num_vecs >> sh;
            const int64_t n_toks = num_vecs / 640;
            const bool tok_align = (ar_cta_done != nullptr && (num_vecs % 640) == 0 && n_toks >= gridDim.x);
            // Mode 3 assigns whole 2048-element rows to CTAs. In the transport
            // buffer, group each row's eight 256-element stripes by owner:
            // [parity, pair_id, row, packet]. Only external tensor I/O is remapped.
            const bool stable = pxb_bfp == 3;
            const int64_t rows = num_vecs / 256;
            const int64_t fb = stable ? (rows * b_local / gridDim.x) * 256 :
                (tok_align ? (((n_toks * b_local) / gridDim.x) * 640) : (((g16 * b_local) / gridDim.x) << sh));
            const int64_t fe = stable ? (rows * (b_local + 1) / gridDim.x) * 256 :
                (tok_align ? (((n_toks * (b_local + 1)) / gridDim.x) * 640)
                           : ((b_local + 1 == gridDim.x) ? num_vecs : (((g16 * (b_local + 1)) / gridDim.x) << sh)));
            auto tensor_vec = [=](int64_t p) -> int64_t {
                if (!stable) return p << 1;
                const int64_t stripe_packets = (fe - fb) / 16;
                const int64_t offset = p - fb / 2;
                const int64_t owner = offset / stripe_packets;
                const int64_t within = offset - owner * stripe_packets;
                return fb + (within / 16) * 256 + owner * 32 + (within % 16) * 2;
            };
            const int64_t fm = fb + (((fe - fb) >> 2) << 1);
            const int64_t my_hb = (parity == 0) ? fb : fm;
            const int64_t my_he = (parity == 0) ? fm : fe;
            const int64_t pt_hb = (parity == 0) ? fm : fb;
            const int64_t pt_he = (parity == 0) ? fe : fm;
            const int64_t my_pairs = (my_he - my_hb) >> 1;
            const int64_t pt_pairs = (pt_he - pt_hb) >> 1;
            const int64_t my_pb = my_hb >> 1;
            const int64_t own_pb = my_pb + (my_pairs * pair_id) / num_pairs;
            const int64_t own_pe = my_pb + (my_pairs * (pair_id + 1)) / num_pairs;
            const int64_t half_pxb = cur_pxb_stride / 2;
            const bool do_pipe = (bfp_mode == 1 && flag_base == 0 && gridDim.x == 56 && num_vecs >= 81920), three_stage = true;
            const int wave_stride = (num_vecs >= 655360) ? 4 : ((num_vecs >= 327680) ? 7 : 14);
            uint64_t *g1_self = reinterpret_cast<uint64_t*>(my_hbm + 118848 + b * 64), *g2_self = reinterpret_cast<uint64_t*>(my_hbm + 122432 + b * 64);
            if (do_pipe && b_local >= wave_stride) {
                if (tid == 0 && !gpu_spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + (three_stage ? 118848 : 122432) + (b - wave_stride) * 64), step, abort_flag)) s_aborted = 1;
                __syncthreads();
                if (s_aborted) {
                    if (tid == 0 && b_local + wave_stride < gridDim.x) { gpu_store_release_u64(g1_self, step); gpu_store_release_u64(g2_self, step); }
                    signal_ar_cta_done();
                    return;
                }
            }

            uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off);
            if (bfp_mode == 1) {
                for (int64_t p = (pt_hb >> 1) + tid; p < (pt_he >> 1); p += blockDim.x) {
                    st_wt_uint4(pt_in + p, pack_bf16_pair(input_vec, tensor_vec(p)));
                }
            } else {
                for (int64_t idx = pt_hb + tid; idx < pt_he; idx += blockDim.x) {
                    st_wt_uint4(pt_in + idx, input_vec[idx]);
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                if (do_pipe && three_stage && b_local + wave_stride < gridDim.x) gpu_store_release_u64(g1_self, step);
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + b * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_hbm + b * 64), step, abort_flag)) {
                    s_aborted = 1;
                }
                if (do_pipe && three_stage && !s_aborted && b_local >= wave_stride &&
                    !gpu_spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 122432 + (b - wave_stride) * 64), step, abort_flag)) s_aborted = 1;
            }
            __syncthreads();
            if (s_aborted) {
                if (do_pipe && tid == 0 && b_local + wave_stride < gridDim.x) { gpu_store_release_u64(g1_self, step); gpu_store_release_u64(g2_self, step); }
                signal_ar_cta_done();
                return;
            }

            const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_base_off);
            uint4* my_hbm_red = reinterpret_cast<uint4*>(my_hbm + pxb_base_off + half_pxb);
            uint4* pt_hbm_red = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off + half_pxb);
            uint4* my_shm_red =
                reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes + half_slot);

            for (int64_t p = my_pb + tid; p < my_pb + my_pairs; p += blockDim.x) {
                const int64_t idx0 = p << 1;
                Pack128Bf16 a0, a1, b0, b1;
                a0.u4 = input_vec[tensor_vec(p)];
                a1.u4 = input_vec[tensor_vec(p) + 1];
                float v[16];
                if (bfp_mode == 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        v[j] = __bfloat162float(a0.elems[j]);
                        v[8 + j] = __bfloat162float(a1.elems[j]);
                    }
                    unpack_accum_fp12_bfp7(ld_cv_uint4(from_pt + p), v);
                } else {
                    b0.u4 = ld_cv_uint4(from_pt + idx0);
                    b1.u4 = ld_cv_uint4(from_pt + idx0 + 1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fa0 = __bfloat1622float2(a0.pairs[j]);
                        const float2 fb0 = __bfloat1622float2(b0.pairs[j]);
                        const float2 fa1 = __bfloat1622float2(a1.pairs[j]);
                        const float2 fb1 = __bfloat1622float2(b1.pairs[j]);
                        v[2 * j] = fa0.x + fb0.x;
                        v[2 * j + 1] = fa0.y + fb0.y;
                        v[8 + 2 * j] = fa1.x + fb1.x;
                        v[8 + 2 * j + 1] = fa1.y + fb1.y;
                    }
                }
                if (p >= own_pb && p < own_pe) {
                    Pack128Bf16 s0, s1;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s0.pairs[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
                        s1.pairs[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
                    }
                    my_hbm_red[idx0] = s0.u4;
                    my_hbm_red[idx0 + 1] = s1.u4;
                } else {
                    st_wt_uint4(my_in + p, pack_fp12_bfp7(v));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                if (do_pipe && b_local + wave_stride < gridDim.x) gpu_store_release_u64(g2_self, step);
            }
            __syncthreads();
            if (tid < num_pairs && tid != pair_id) {
                const int dst_r = tid * 2 + parity;
                sys_store_release_u64(
                    reinterpret_cast<uint64_t*>(s_peer_shm[dst_r] + (b * 8 + rank) * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + dst_r) * 64),
                        step,
                        abort_flag)) {
                    s_aborted = 1;
                }
            }
            __syncthreads();
            if (s_aborted) {
                signal_ar_cta_done();
                return;
            }

            for (int64_t p = own_pb + tid; p < own_pe; p += blockDim.x) {
                const int64_t idx0 = p << 1;
                Pack128Bf16 own0, own1;
                own0.u4 = my_hbm_red[idx0];
                own1.u4 = my_hbm_red[idx0 + 1];
                float acc[16];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(own0.pairs[j]);
                    const float2 f1 = __bfloat1622float2(own1.pairs[j]);
                    acc[2 * j] = f0.x;
                    acc[2 * j + 1] = f0.y;
                    acc[8 + 2 * j] = f1.x;
                    acc[8 + 2 * j + 1] = f1.y;
                }
                for (int q = 0; q < num_pairs; ++q) {
                    if (q == pair_id) continue;
                    const uint4* p_in = reinterpret_cast<const uint4*>(
                        s_peer_shm[q * 2 + parity] + 131072 + slot * slot_stride_bytes);
                    unpack_accum_fp12_bfp7(ld_cv_uint4(p_in + p), acc);
                }
                if (bfp_mode == 1) {
                    const uint4 rq = pack_fp12_bfp7(acc);
                    st_wt_uint4(my_shm_red + p, rq);
                    st_wt_uint4(pt_hbm_red + (my_hb + (p - my_pb)), rq);
                    // Reconstruct owner's output from `rq` for 0-ULP cross-rank bit identity.
                    unpack_to_bf16_pair(rq, output_vec[tensor_vec(p)], output_vec[tensor_vec(p) + 1]);
                } else {
                    Pack128Bf16 out0, out1;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        out0.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                        out1.pairs[j] =
                            __floats2bfloat162_rn(acc[8 + 2 * j], acc[8 + 2 * j + 1]);
                    }
                    output_vec[tensor_vec(p)] = out0.u4;
                    output_vec[tensor_vec(p) + 1] = out1.u4;
                    st_wt_uint4(pt_hbm_red + idx0, out0.u4);
                    st_wt_uint4(pt_hbm_red + idx0 + 1, out1.u4);
                    st_wt_uint4(my_shm_red + idx0, out0.u4);
                    st_wt_uint4(my_shm_red + idx0 + 1, out1.u4);
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
            }
            __syncthreads();
            if (tid < num_pairs) {
                if (tid == pair_id) {
                    sys_store_release_u64(
                        reinterpret_cast<uint64_t*>(pt_hbm + 32768 + b * 64), step);
                    if (!spin_wait_ge_u64(
                            reinterpret_cast<const uint64_t*>(my_hbm + 32768 + b * 64),
                            step,
                            abort_flag)) {
                        s_aborted = 1;
                    }
                } else {
                    const int dst_r = tid * 2 + parity;
                    sys_store_release_u64(
                        reinterpret_cast<uint64_t*>(
                            s_peer_shm[dst_r] + 32768 + (b * 8 + rank) * 64),
                        step);
                    if (!spin_wait_ge_u64(
                            reinterpret_cast<const uint64_t*>(
                                my_shm + 32768 + (b * 8 + dst_r) * 64),
                            step,
                            abort_flag)) {
                        s_aborted = 1;
                    }
                }
            }
            __syncthreads();
            if (s_aborted) {
                signal_ar_cta_done();
                return;
            }

            pdl_launch_dependents();
            for (int k = 1; k < num_pairs; ++k) {
                const int q = (pair_id + k) & pair_mask;
                const uint4* o_red = reinterpret_cast<const uint4*>(
                    s_peer_shm[q * 2 + parity] + 131072 + slot * slot_stride_bytes + half_slot);
                if (bfp_mode == 1) {
                    const int64_t qb = my_pb + (my_pairs * q) / num_pairs;
                    const int64_t qe = my_pb + (my_pairs * (q + 1)) / num_pairs;
                    for (int64_t p = qb + tid; p < qe; p += blockDim.x) {
                        const uint4 rq = ld_cv_uint4(o_red + p);
                        st_wt_uint4(pt_hbm_red + (my_hb + (p - my_pb)), rq);
                        unpack_to_bf16_pair(rq, output_vec[tensor_vec(p)], output_vec[tensor_vec(p) + 1]);
                    }
                } else {
                    const int64_t qb = (my_pb + (my_pairs * q) / num_pairs) << 1;
                    const int64_t qe = (my_pb + (my_pairs * (q + 1)) / num_pairs) << 1;
                    for (int64_t idx = qb + tid; idx < qe; idx += blockDim.x) {
                        const uint4 v = ld_cv_uint4(o_red + idx);
                        output_vec[idx] = v;
                        st_wt_uint4(pt_hbm_red + idx, v);
                    }
                }
            }
            const int64_t pt_pb = pt_hb >> 1;
            const int64_t pt_own_b = (pt_pb + (pt_pairs * pair_id) / num_pairs) << 1;
            const int64_t pt_own_e = (pt_pb + (pt_pairs * (pair_id + 1)) / num_pairs) << 1;
            if (bfp_mode == 1) {
                for (int64_t p = (pt_own_b >> 1) + tid; p < (pt_own_e >> 1); p += blockDim.x) {
                    unpack_to_bf16_pair(
                        ld_cv_uint4(my_hbm_red + (pt_hb + (p - pt_pb))),
                        output_vec[tensor_vec(p)],
                        output_vec[tensor_vec(p) + 1]);
                }
            } else {
                for (int64_t idx = pt_own_b + tid; idx < pt_own_e; idx += blockDim.x) {
                    output_vec[idx] = ld_cv_uint4(my_hbm_red + idx);
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                sys_store_release_u64(
                    reinterpret_cast<uint64_t*>(pt_hbm + 65536 + b * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_hbm + 65536 + b * 64),
                        step,
                        abort_flag)) {
                    s_aborted = 1;
                }
            }
            __syncthreads();
            if (s_aborted) {
                signal_ar_cta_done();
                return;
            }

            pdl_launch_dependents();
            for (int k = 1; k < num_pairs; ++k) {
                const int q = (pair_id + k) & pair_mask;
                const int64_t qb = (pt_pb + (pt_pairs * q) / num_pairs) << 1;
                const int64_t qe = (pt_pb + (pt_pairs * (q + 1)) / num_pairs) << 1;
                if (bfp_mode == 1) {
                    for (int64_t p = (qb >> 1) + tid; p < (qe >> 1); p += blockDim.x) {
                        unpack_to_bf16_pair(
                            ld_cv_uint4(my_hbm_red + (pt_hb + (p - pt_pb))),
                            output_vec[tensor_vec(p)],
                            output_vec[tensor_vec(p) + 1]);
                    }
                } else {
                    for (int64_t idx = qb + tid; idx < qe; idx += blockDim.x) {
                        output_vec[idx] = ld_cv_uint4(my_hbm_red + idx);
                    }
                }
            }
            __syncthreads();
            signal_ar_cta_done();
            if (tid < world_size) {
                sys_store_release_u64(
                    reinterpret_cast<uint64_t*>(
                        s_peer_shm[tid] + 65536 + (b * 8 + rank) * 64),
                    step);
            }
            return;
        }
        const int parity = rank & 1;
        const int pair_id = rank >> 1;
        const int64_t c_mid = c_begin + c_len / 2;
        const int64_t my_hb = (parity == 0) ? c_begin : c_mid;
        const int64_t my_he = (parity == 0) ? c_mid : c_end;
        const int64_t pt_hb = (parity == 0) ? c_mid : c_begin;
        const int64_t pt_he = (parity == 0) ? c_end : c_mid;
        const int64_t my_hlen = my_he - my_hb;
        const int64_t pt_hlen = pt_he - pt_hb;
        const int64_t half_pxb = cur_pxb_stride / 2;

        uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off);
        for (int64_t idx = pt_hb + threadIdx.x; idx < pt_he; idx += blockDim.x) {
            st_wt_uint4(pt_in + idx, input_vec[idx]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            signal_ar_cta_done();
            return;
        }

        const int64_t own_b = my_hb + (my_hlen * pair_id) / num_pairs;
        const int64_t own_e = my_hb + (my_hlen * (pair_id + 1)) / num_pairs;
        const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_base_off);
        uint4* my_hbm_red = reinterpret_cast<uint4*>(my_hbm + pxb_base_off + half_pxb);

        for (int64_t idx = my_hb + threadIdx.x; idx < my_he; idx += blockDim.x) {
            Pack128Bf16 a, bp, psum;
            a.u4 = input_vec[idx];
            bp.u4 = ld_cv_uint4(from_pt + idx);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __bfloat1622float2(a.pairs[j]);
                const float2 fb = __bfloat1622float2(bp.pairs[j]);
                psum.pairs[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
            }
            if (idx >= own_b && idx < own_e) {
                my_hbm_red[idx] = psum.u4;
            } else {
                st_wt_uint4(my_in + idx, psum.u4);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < num_pairs && threadIdx.x != pair_id) {
            const int dst_r = threadIdx.x * 2 + parity;
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[dst_r] + (b * 8 + rank) * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + dst_r) * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            signal_ar_cta_done();
            return;
        }

        uint4* my_shm_red = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes + half_slot);
        uint4* pt_hbm_red = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off + half_pxb);
        for (int64_t idx = own_b + threadIdx.x; idx < own_e; idx += blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int q = 0; q < num_pairs; ++q) {
                const int src_r = q * 2 + parity;
                Pack128Bf16 pv;
                if (q == pair_id) {
                    pv.u4 = my_hbm_red[idx];
                } else {
                    const uint4* p_in = reinterpret_cast<const uint4*>(
                        s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes);
                    pv.u4 = ld_cv_uint4(p_in + idx);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(pv.pairs[j]);
                    acc[2 * j] += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
            Pack128Bf16 out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
            }
            output_vec[idx] = out.u4;
            st_wt_uint4(pt_hbm_red + idx, out.u4);
            st_wt_uint4(my_shm_red + idx, out.u4);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < num_pairs) {
            if (threadIdx.x == pair_id) {
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 32768 + b * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_hbm + 32768 + b * 64), step, abort_flag)) {
                    s_aborted = 1;
                }
            } else {
                const int dst_r = threadIdx.x * 2 + parity;
                sys_store_release_u64(
                    reinterpret_cast<uint64_t*>(s_peer_shm[dst_r] + 32768 + (b * 8 + rank) * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_shm + 32768 + (b * 8 + dst_r) * 64), step, abort_flag)) {
                    s_aborted = 1;
                }
            }
        }
        __syncthreads();
        if (s_aborted) {
            signal_ar_cta_done();
            return;
        }

        for (int q = 0; q < num_pairs; ++q) {
            if (q == pair_id) continue;
            const int src_r = q * 2 + parity;
            const int64_t qb = my_hb + (my_hlen * q) / num_pairs;
            const int64_t qe = my_hb + (my_hlen * (q + 1)) / num_pairs;
            const uint4* o_red = reinterpret_cast<const uint4*>(
                s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes + half_slot);
            for (int64_t idx = qb + threadIdx.x; idx < qe; idx += blockDim.x) {
                const uint4 v = ld_cv_uint4(o_red + idx);
                output_vec[idx] = v;
                st_wt_uint4(pt_hbm_red + idx, v);
            }
        }
        const int64_t pt_own_b = pt_hb + (pt_hlen * pair_id) / num_pairs;
        const int64_t pt_own_e = pt_hb + (pt_hlen * (pair_id + 1)) / num_pairs;
        for (int64_t idx = pt_own_b + threadIdx.x; idx < pt_own_e; idx += blockDim.x) {
            output_vec[idx] = ld_cv_uint4(my_hbm_red + idx);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 65536 + b * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_hbm + 65536 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            signal_ar_cta_done();
            return;
        }

        for (int q = 0; q < num_pairs; ++q) {
            if (q == pair_id) continue;
            const int64_t qb = pt_hb + (pt_hlen * q) / num_pairs;
            const int64_t qe = pt_hb + (pt_hlen * (q + 1)) / num_pairs;
            for (int64_t idx = qb + threadIdx.x; idx < qe; idx += blockDim.x) {
                output_vec[idx] = ld_cv_uint4(my_hbm_red + idx);
            }
        }
        __syncthreads();
        if (threadIdx.x < world_size) {
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64), step);
        }
        signal_ar_cta_done();
        return;
    }

    for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
        st_wt_uint4(my_in + idx, input_vec[idx]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < world_size) {
        uint64_t* peer_in_flag = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_in_flag, step);
        const uint64_t* local_in_flag = reinterpret_cast<const uint64_t*>(
            my_shm + (b * 8 + threadIdx.x) * 64);
        if (!spin_wait_ge_u64(local_in_flag, step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    if (num_vecs <= one_shot_max_vecs) {
        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            uint4 peer_vals[kMaxRanks];
            load_peer_vecs(
                peer_vals, input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, world_size);
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            accumulate_peer_vecs(acc, peer_vals, world_size);
            Pack128Bf16 out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
            }
            output_vec[idx] = out.u4;
        }
        __syncthreads();
        if (threadIdx.x < world_size) {
            uint64_t* peer_done = reinterpret_cast<uint64_t*>(
                s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64);
            sys_store_release_u64(peer_done, step);
        }
        return;
    }

    const int64_t s_begin = c_begin + (c_len * rank) / world_size;
    const int64_t s_end = c_begin + (c_len * (rank + 1)) / world_size;
    uint4* my_red = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes + half_slot);
    for (int64_t idx = s_begin + threadIdx.x; idx < s_end; idx += blockDim.x) {
        uint4 peer_vals[kMaxRanks];
        load_peer_vecs(
            peer_vals, input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, world_size);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        accumulate_peer_vecs(acc, peer_vals, world_size);
        Pack128Bf16 out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        output_vec[idx] = out.u4;
        st_wt_uint4(my_red + idx, out.u4);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < world_size) {
        uint64_t* peer_red_flag = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + 32768 + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_red_flag, step);
        const uint64_t* local_red_flag = reinterpret_cast<const uint64_t*>(
            my_shm + 32768 + (b * 8 + threadIdx.x) * 64);
        if (!spin_wait_ge_u64(local_red_flag, step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }
    if (c_len > 0 && (c_len % world_size) == 0) {
        const int64_t sub_len = c_len / world_size;
        for (int64_t off = threadIdx.x; off < c_len; off += blockDim.x) {
            const int owner = static_cast<int>(off / sub_len);
            if (owner != rank) {
                const uint4* o_red = reinterpret_cast<const uint4*>(
                    s_peer_shm[owner] + 131072 + slot * slot_stride_bytes + half_slot);
                output_vec[c_begin + off] = ld_cv_uint4(o_red + c_begin + off);
            }
        }
    } else {
        for (int owner = 0; owner < world_size; ++owner) {
            if (owner == rank) continue;
            const int64_t o_begin = c_begin + (c_len * owner) / world_size;
            const int64_t o_end = c_begin + (c_len * (owner + 1)) / world_size;
            const uint4* o_red = reinterpret_cast<const uint4*>(
                s_peer_shm[owner] + 131072 + slot * slot_stride_bytes + half_slot);
            for (int64_t idx = o_begin + threadIdx.x; idx < o_end; idx += blockDim.x) {
                output_vec[idx] = ld_cv_uint4(o_red + idx);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < world_size) {
        uint64_t* peer_done = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_done, step);
    }
}

__device__ __forceinline__ void apply_add_rmsnorm_epilogue_single_row(
    int64_t row_base,
    int64_t vecs_per_row,
    uint4* __restrict__ residual_vec,
    const uint4* __restrict__ weight_vec,
    uint4* __restrict__ normed_out_vec,
    const Pack128Bf16 (&red_packs)[3],
    int num_iters,
    float inv_hidden,
    float eps,
    float weight_offset,
    float* s_warp_sq,
    float& s_inv_rms) {
    float s_f32[3][8];
    float thread_sq = 0.0f;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < num_iters) {
            const int64_t col = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
            if (col < vecs_per_row) {
                const int64_t idx = row_base + col;
                Pack128Bf16 res_pack;
                res_pack.u4 = residual_vec[idx];
                Pack128Bf16 sum_pack;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = __bfloat1622float2(red_packs[k].pairs[j]);
                    const float2 sf = __bfloat1622float2(res_pack.pairs[j]);
                    sum_pack.pairs[j] = __floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y);
                    const float2 sum_rt = __bfloat1622float2(sum_pack.pairs[j]);
                    s_f32[k][2 * j] = sum_rt.x;
                    s_f32[k][2 * j + 1] = sum_rt.y;
                    thread_sq += sum_rt.x * sum_rt.x + sum_rt.y * sum_rt.y;
                }
                residual_vec[idx] = sum_pack.u4;
            }
        }
    }

    const float warp_sq = warp_reduce_sum(thread_sq);
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    if (lane_id == 0) {
        s_warp_sq[warp_id] = warp_sq;
    }
    __syncthreads();
    if (warp_id == 0) {
        float acc_sq = (lane_id < num_warps) ? s_warp_sq[lane_id] : 0.0f;
        acc_sq = warp_reduce_sum(acc_sq);
        if (lane_id == 0) {
            s_inv_rms = rsqrtf(acc_sq * inv_hidden + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < num_iters) {
            const int64_t col = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
            if (col < vecs_per_row) {
                Pack128Bf16 w_pack;
                w_pack.u4 = weight_vec[col];
                Pack128Bf16 out_pack;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(w_pack.pairs[j]);
                    const float y0 = (s_f32[k][2 * j] * inv_rms) * (weight_offset + wf.x);
                    const float y1 = (s_f32[k][2 * j + 1] * inv_rms) * (weight_offset + wf.y);
                    out_pack.pairs[j] = __floats2bfloat162_rn(y0, y1);
                }
                normed_out_vec[row_base + col] = out_pack.u4;
            }
        }
    }
}

// Fused Stage-2 epilogue (`AllReduce + Residual Add + [Zero-Centered] RMSNorm`) preserving
// `done-wait`, 90s spin timeout, and strict `control[0..blocks)` ring lockstep.
__global__ __launch_bounds__(512, 1) void shm_v5_ar_add_rmsnorm_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ residual_vec,
    const uint4* __restrict__ weight_vec,
    uint4* __restrict__ normed_out_vec,
    uint64_t* __restrict__ control,
    char* const* __restrict__ rank_shm,
    char* __restrict__ my_hbm,
    char* __restrict__ pt_hbm,
    int64_t slot_stride_bytes,
    int64_t pxb_slot_stride_bytes,
    int64_t rows,
    int64_t vecs_per_row,
    float inv_hidden,
    float eps,
    float weight_offset,
    int rank,
    int world_size,
    int one_shot_max_vecs,
    int64_t pxb_max_vecs,
    int flag_base) {
    const int b_local = blockIdx.x;
    const int b = flag_base + b_local;
    const int blocks = gridDim.x;
    __shared__ uint64_t s_step;
    __shared__ int s_aborted;
    __shared__ char* s_peer_shm[kMaxRanks];
    __shared__ float s_warp_sq[16];
    __shared__ float s_inv_rms_arr[2];

    if (threadIdx.x < world_size) {
        s_peer_shm[threadIdx.x] = rank_shm[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const uint64_t ns = control[b] + 1ULL;
        control[b] = ns;
        s_step = ns;
        s_aborted = 0;
    }
    __syncthreads();
    const uint64_t step = s_step;
    const bool split_regime = (flag_base > 0 || (my_hbm != nullptr && blocks >= 32 && blocks <= 56));
    const int slot = split_regime
        ? ((flag_base > 0 ? 2 : 0) + static_cast<int>((step - 1ULL) & 1))
        : static_cast<int>((step - 1ULL) & 3);
    const int pxb_slot = static_cast<int>((step - 1ULL) & 1);
    const uint64_t ring_depth = (split_regime || my_hbm != nullptr) ? 2ULL : 4ULL;
    char* my_shm = s_peer_shm[rank];
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(my_shm + kShmV5AbortOffset);

    if (step > ring_depth) {
        const uint64_t min_done = step - ring_depth;
        if (threadIdx.x < world_size) {
            const uint64_t* my_done = reinterpret_cast<const uint64_t*>(
                my_shm + 65536 + (b * 8 + threadIdx.x) * 64);
            if (!spin_wait_ge_u64(my_done, min_done, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }
    }

    const int64_t num_vecs = rows * vecs_per_row;
    const int64_t half_slot = slot_stride_bytes / 2;
    uint4* my_in = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes);

    if (rows < blocks) {
        const int64_t c_begin = (num_vecs * b_local) / blocks;
        const int64_t c_end = (num_vecs * (b_local + 1)) / blocks;
        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            st_wt_uint4(my_in + idx, input_vec[idx]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < world_size) {
            uint64_t* peer_in_flag = reinterpret_cast<uint64_t*>(
                s_peer_shm[threadIdx.x] + (b * 8 + rank) * 64);
            sys_store_release_u64(peer_in_flag, step);
            const uint64_t* local_in_flag = reinterpret_cast<const uint64_t*>(
                my_shm + (b * 8 + threadIdx.x) * 64);
            if (!spin_wait_ge_u64(local_in_flag, step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        const int k_grp = static_cast<int>(blocks / rows);
        if ((b_local % k_grp) != 0) {
            return;
        }
        const int extra_flags = (k_grp - 1) * world_size;
        for (int f = threadIdx.x; f < extra_flags; f += blockDim.x) {
            const int b_sub = b + 1 + (f / world_size);
            const int peer = f % world_size;
            const uint64_t* local_in_flag = reinterpret_cast<const uint64_t*>(
                my_shm + (b_sub * 8 + peer) * 64);
            if (!spin_wait_ge_u64(local_in_flag, step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        const int64_t r = b_local / k_grp;
        const int64_t row_base = r * vecs_per_row;
        const int num_iters = static_cast<int>((vecs_per_row + blockDim.x - 1) / blockDim.x);
        Pack128Bf16 red_packs[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < num_iters) {
                const int64_t col = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
                if (col < vecs_per_row) {
                    const int64_t idx = row_base + col;
                    uint4 peer_vals[kMaxRanks];
                    load_peer_vecs(
                        peer_vals, input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, world_size);
                    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    accumulate_peer_vecs(acc, peer_vals, world_size);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        red_packs[k].pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                    }
                }
            }
        }
        apply_add_rmsnorm_epilogue_single_row(
            row_base, vecs_per_row, residual_vec, weight_vec, normed_out_vec,
            red_packs, num_iters, inv_hidden, eps, weight_offset, s_warp_sq, s_inv_rms_arr[0]);
        __syncthreads();
        const int total_done_flags = k_grp * world_size;
        for (int f = threadIdx.x; f < total_done_flags; f += blockDim.x) {
            const int b_sub = b + (f / world_size);
            const int peer = f % world_size;
            uint64_t* peer_done = reinterpret_cast<uint64_t*>(
                s_peer_shm[peer] + 65536 + (b_sub * 8 + rank) * 64);
            sys_store_release_u64(peer_done, step);
        }
        return;
    }

    const int64_t r_begin = (rows * b_local) / blocks;
    const int64_t r_end = (rows * (b_local + 1)) / blocks;
    const int64_t c_begin = r_begin * vecs_per_row;
    const int64_t c_end = r_end * vecs_per_row;
    const int num_iters = static_cast<int>((vecs_per_row + blockDim.x - 1) / blockDim.x);
    const bool can_pxb =
        (my_hbm != nullptr && pt_hbm != nullptr && world_size == 8 && num_vecs <= pxb_max_vecs && r_end > r_begin);
    const int64_t cur_pxb_stride = (flag_base > 0) ? 1310720LL : pxb_slot_stride_bytes;
    const int64_t pxb_base_off = 131072LL + (
        (flag_base > 0)
            ? (2LL * pxb_slot_stride_bytes + pxb_slot * cur_pxb_stride)
            : (pxb_slot * pxb_slot_stride_bytes)
    );

    // Hybrid CX8-partner P2P + 4-pair Host-SHM 1-Shot fused epilogue (`16..64 KiB`, e.g. Qwen3.5 M=8, 16)
    if (can_pxb && num_vecs > kPxbOneShotMinVecs && num_vecs <= one_shot_max_vecs && (vecs_per_row % 2) == 0) {
        const int parity = rank & 1;
        const int64_t col_half = vecs_per_row / 2;
        const int64_t my_col_b = (parity == 0) ? 0 : col_half;
        const int64_t pt_col_b = (parity == 0) ? col_half : 0;
        const int64_t r_cnt = r_end - r_begin;
        const int64_t total_half = r_cnt * col_half;
        const int64_t half_pxb = cur_pxb_stride / 2;

        uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off);
        for (int64_t t = threadIdx.x; t < total_half; t += blockDim.x) {
            const int64_t r = r_begin + (t / col_half);
            const int64_t col = pt_col_b + (t % col_half);
            const int64_t idx = r * vecs_per_row + col;
            st_wt_uint4(pt_in + idx, input_vec[idx]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_base_off);
        uint4* my_hbm_sum = reinterpret_cast<uint4*>(my_hbm + pxb_base_off + half_pxb);
        for (int64_t t = threadIdx.x; t < total_half; t += blockDim.x) {
            const int64_t r = r_begin + (t / col_half);
            const int64_t col = my_col_b + (t % col_half);
            const int64_t idx = r * vecs_per_row + col;
            Pack128Bf16 a, bp, psum;
            a.u4 = input_vec[idx];
            bp.u4 = ld_cv_uint4(from_pt + idx);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __bfloat1622float2(a.pairs[j]);
                const float2 fb = __bfloat1622float2(bp.pairs[j]);
                psum.pairs[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
            }
            my_hbm_sum[idx] = psum.u4;
            st_wt_uint4(my_in + idx, psum.u4);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + (b * 8 + rank) * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + threadIdx.x) * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        for (int64_t r = r_begin; r < r_end; ++r) {
            const int64_t row_base = r * vecs_per_row;
            Pack128Bf16 red_packs[3];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (k < num_iters) {
                    const int64_t col = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
                    if (col < vecs_per_row) {
                        const int64_t idx = row_base + col;
                        const int h_par = (col < col_half) ? 0 : 1;
                        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int src_r = q * 2 + h_par;
                            Pack128Bf16 pv;
                            if (src_r == rank) {
                                pv.u4 = my_hbm_sum[idx];
                            } else {
                                const uint4* p_in = reinterpret_cast<const uint4*>(
                                    s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes);
                                pv.u4 = ld_cv_uint4(p_in + idx);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 f = __bfloat1622float2(pv.pairs[j]);
                                acc[2 * j] += f.x;
                                acc[2 * j + 1] += f.y;
                            }
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            red_packs[k].pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                        }
                    }
                }
            }
            apply_add_rmsnorm_epilogue_single_row(
                row_base, vecs_per_row, residual_vec, weight_vec, normed_out_vec,
                red_packs, num_iters, inv_hidden, eps, weight_offset, s_warp_sq, s_inv_rms_arr[0]);
            __syncthreads();
        }
        if (threadIdx.x < 8) {
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64), step);
        }
        return;
    }

    // Hybrid CX8-partner P2P + 4-pair Host-SHM 2-Shot fused epilogue (`>= 128 KiB`, e.g. Qwen3.5 M=32..1024)
    if (can_pxb && num_vecs >= kPxbTwoShotMinVecs && (vecs_per_row % 8) == 0) {
        const int parity = rank & 1;
        const int pair_id = rank >> 1;
        const int64_t col_half = vecs_per_row / 2;
        const int64_t cols_per_rank = vecs_per_row / 8;
        const int64_t my_col_b = (parity == 0) ? 0 : col_half;
        const int64_t pt_col_b = (parity == 0) ? col_half : 0;
        const int64_t own_col_b = my_col_b + pair_id * cols_per_rank;
        const int64_t own_col_e = own_col_b + cols_per_rank;
        const int64_t r_cnt = r_end - r_begin;
        const int64_t total_half = r_cnt * col_half;
        const int64_t total_own = r_cnt * cols_per_rank;
        const int64_t half_pxb = cur_pxb_stride / 2;

        uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off);
        for (int64_t t = threadIdx.x; t < total_half; t += blockDim.x) {
            const int64_t r = r_begin + (t / col_half);
            const int64_t col = pt_col_b + (t % col_half);
            const int64_t idx = r * vecs_per_row + col;
            st_wt_uint4(pt_in + idx, input_vec[idx]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_base_off);
        uint4* my_hbm_red = reinterpret_cast<uint4*>(my_hbm + pxb_base_off + half_pxb);
        for (int64_t t = threadIdx.x; t < total_half; t += blockDim.x) {
            const int64_t r = r_begin + (t / col_half);
            const int64_t col = my_col_b + (t % col_half);
            const int64_t idx = r * vecs_per_row + col;
            Pack128Bf16 a, bp, psum;
            a.u4 = input_vec[idx];
            bp.u4 = ld_cv_uint4(from_pt + idx);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __bfloat1622float2(a.pairs[j]);
                const float2 fb = __bfloat1622float2(bp.pairs[j]);
                psum.pairs[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
            }
            if (col >= own_col_b && col < own_col_e) {
                my_hbm_red[idx] = psum.u4;
            } else {
                st_wt_uint4(my_in + idx, psum.u4);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < 4 && threadIdx.x != pair_id) {
            const int dst_r = threadIdx.x * 2 + parity;
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[dst_r] + (b * 8 + rank) * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + dst_r) * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        uint4* my_shm_red = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes + half_slot);
        uint4* pt_hbm_red = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off + half_pxb);
        for (int64_t t = threadIdx.x; t < total_own; t += blockDim.x) {
            const int64_t r = r_begin + (t / cols_per_rank);
            const int64_t col = own_col_b + (t % cols_per_rank);
            const int64_t idx = r * vecs_per_row + col;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int src_r = q * 2 + parity;
                Pack128Bf16 pv;
                if (q == pair_id) {
                    pv.u4 = my_hbm_red[idx];
                } else {
                    const uint4* p_in = reinterpret_cast<const uint4*>(
                        s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes);
                    pv.u4 = ld_cv_uint4(p_in + idx);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(pv.pairs[j]);
                    acc[2 * j] += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
            Pack128Bf16 out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
            }
            my_hbm_red[idx] = out.u4;
            st_wt_uint4(pt_hbm_red + idx, out.u4);
            st_wt_uint4(my_shm_red + idx, out.u4);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            if (threadIdx.x == pair_id) {
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 32768 + b * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_hbm + 32768 + b * 64), step, abort_flag)) {
                    s_aborted = 1;
                }
            } else {
                const int dst_r = threadIdx.x * 2 + parity;
                sys_store_release_u64(
                    reinterpret_cast<uint64_t*>(s_peer_shm[dst_r] + 32768 + (b * 8 + rank) * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_shm + 32768 + (b * 8 + dst_r) * 64), step, abort_flag)) {
                    s_aborted = 1;
                }
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        for (int q = 0; q < 4; ++q) {
            if (q == pair_id) continue;
            const int src_r = q * 2 + parity;
            const int64_t qb = my_col_b + q * cols_per_rank;
            const uint4* o_red = reinterpret_cast<const uint4*>(
                s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes + half_slot);
            for (int64_t t = threadIdx.x; t < total_own; t += blockDim.x) {
                const int64_t r = r_begin + (t / cols_per_rank);
                const int64_t col = qb + (t % cols_per_rank);
                const int64_t idx = r * vecs_per_row + col;
                const uint4 v = ld_cv_uint4(o_red + idx);
                my_hbm_red[idx] = v;
                st_wt_uint4(pt_hbm_red + idx, v);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 65536 + b * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_hbm + 65536 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }

        // All 8/8 columns of `[r_begin, r_end)` now reside in local `my_hbm_red`!
        if (vecs_per_row == 256 && blockDim.x == 512) {
            const int row_slot = threadIdx.x >> 8;
            const int sub_tid = threadIdx.x & 255;
            const int sub_warp = sub_tid >> 5;
            const int lane_id = sub_tid & 31;
            Pack128Bf16 w_pack;
            w_pack.u4 = weight_vec[sub_tid];
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[j] = __bfloat1622float2(w_pack.pairs[j]);
            }
            for (int64_t r0 = r_begin; r0 < r_end; r0 += 2) {
                const int64_t r = r0 + row_slot;
                float s_f32[8];
                float thread_sq = 0.0f;
                if (r < r_end) {
                    const int64_t idx = r * 256 + sub_tid;
                    Pack128Bf16 red_pack;
                    red_pack.u4 = ld_cv_uint4(my_hbm_red + idx);
                    Pack128Bf16 res_pack;
                    res_pack.u4 = residual_vec[idx];
                    Pack128Bf16 sum_pack;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 rf = __bfloat1622float2(red_pack.pairs[j]);
                        const float2 sf = __bfloat1622float2(res_pack.pairs[j]);
                        sum_pack.pairs[j] = __floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y);
                        const float2 sum_rt = __bfloat1622float2(sum_pack.pairs[j]);
                        s_f32[2 * j] = sum_rt.x;
                        s_f32[2 * j + 1] = sum_rt.y;
                        thread_sq += sum_rt.x * sum_rt.x + sum_rt.y * sum_rt.y;
                    }
                    residual_vec[idx] = sum_pack.u4;
                }
                const float warp_sq = warp_reduce_sum(thread_sq);
                if (lane_id == 0) {
                    s_warp_sq[row_slot * 8 + sub_warp] = warp_sq;
                }
                __syncthreads();
                if (sub_warp == 0) {
                    float acc_sq = (lane_id < 8) ? s_warp_sq[row_slot * 8 + lane_id] : 0.0f;
                    acc_sq = warp_reduce_sum(acc_sq);
                    if (lane_id == 0) {
                        s_inv_rms_arr[row_slot] = rsqrtf(acc_sq * inv_hidden + eps);
                    }
                }
                __syncthreads();
                if (r < r_end) {
                    const float inv_rms = s_inv_rms_arr[row_slot];
                    Pack128Bf16 out_pack;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float y0 = (s_f32[2 * j] * inv_rms) * (weight_offset + wf[j].x);
                        const float y1 = (s_f32[2 * j + 1] * inv_rms) * (weight_offset + wf[j].y);
                        out_pack.pairs[j] = __floats2bfloat162_rn(y0, y1);
                    }
                    normed_out_vec[r * 256 + sub_tid] = out_pack.u4;
                }
                __syncthreads();
            }
        } else {
            for (int64_t r = r_begin; r < r_end; ++r) {
                const int64_t row_base = r * vecs_per_row;
                Pack128Bf16 red_packs[3];
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    if (k < num_iters) {
                        const int64_t col = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
                        if (col < vecs_per_row) {
                            red_packs[k].u4 = ld_cv_uint4(my_hbm_red + row_base + col);
                        }
                    }
                }
                apply_add_rmsnorm_epilogue_single_row(
                    row_base, vecs_per_row, residual_vec, weight_vec, normed_out_vec,
                    red_packs, num_iters, inv_hidden, eps, weight_offset, s_warp_sq, s_inv_rms_arr[0]);
                __syncthreads();
            }
        }
        if (threadIdx.x < 8) {
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64), step);
        }
        return;
    }

    for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
        st_wt_uint4(my_in + idx, input_vec[idx]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < world_size) {
        uint64_t* peer_in_flag = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_in_flag, step);
        const uint64_t* local_in_flag = reinterpret_cast<const uint64_t*>(
            my_shm + (b * 8 + threadIdx.x) * 64);
        if (!spin_wait_ge_u64(local_in_flag, step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    if (num_vecs <= one_shot_max_vecs) {
        for (int64_t r = r_begin; r < r_end; ++r) {
            const int64_t row_base = r * vecs_per_row;
            Pack128Bf16 red_packs[3];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (k < num_iters) {
                    const int64_t col = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
                    if (col < vecs_per_row) {
                        const int64_t idx = row_base + col;
                        uint4 peer_vals[kMaxRanks];
                        load_peer_vecs(
                            peer_vals, input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, world_size);
                        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        accumulate_peer_vecs(acc, peer_vals, world_size);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            red_packs[k].pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                        }
                    }
                }
            }
            apply_add_rmsnorm_epilogue_single_row(
                row_base, vecs_per_row, residual_vec, weight_vec, normed_out_vec,
                red_packs, num_iters, inv_hidden, eps, weight_offset, s_warp_sq, s_inv_rms_arr[0]);
            __syncthreads();
        }
        if (threadIdx.x < world_size) {
            uint64_t* peer_done = reinterpret_cast<uint64_t*>(
                s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64);
            sys_store_release_u64(peer_done, step);
        }
        return;
    }

    const int64_t cols_per_rank = vecs_per_row / world_size;
    const int64_t col_s_begin = cols_per_rank * rank;
    const int64_t total_s_vecs = (r_end - r_begin) * cols_per_rank;
    uint4* my_red = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes + half_slot);

    for (int64_t t_idx = threadIdx.x; t_idx < total_s_vecs; t_idx += blockDim.x) {
        const int64_t r = r_begin + (t_idx / cols_per_rank);
        const int64_t col = col_s_begin + (t_idx % cols_per_rank);
        const int64_t idx = r * vecs_per_row + col;
        uint4 peer_vals[kMaxRanks];
        load_peer_vecs(
            peer_vals, input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, world_size);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        accumulate_peer_vecs(acc, peer_vals, world_size);
        Pack128Bf16 out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        st_wt_uint4(my_red + idx, out.u4);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < world_size) {
        uint64_t* peer_red_flag = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + 32768 + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_red_flag, step);
        const uint64_t* local_red_flag = reinterpret_cast<const uint64_t*>(
            my_shm + 32768 + (b * 8 + threadIdx.x) * 64);
        if (!spin_wait_ge_u64(local_red_flag, step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    if (vecs_per_row == 256 && blockDim.x == 512) {
        const int row_slot = threadIdx.x >> 8;
        const int sub_tid = threadIdx.x & 255;
        const int sub_warp = sub_tid >> 5;
        const int lane_id = sub_tid & 31;
        const int owner = static_cast<int>(sub_tid / cols_per_rank);
        const uint4* o_red = reinterpret_cast<const uint4*>(
            s_peer_shm[owner] + 131072 + slot * slot_stride_bytes + half_slot);
        Pack128Bf16 w_pack;
        w_pack.u4 = weight_vec[sub_tid];
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[j] = __bfloat1622float2(w_pack.pairs[j]);
        }

        for (int64_t r0 = r_begin; r0 < r_end; r0 += 2) {
            const int64_t r = r0 + row_slot;
            float s_f32[8];
            float thread_sq = 0.0f;
            if (r < r_end) {
                const int64_t idx = r * 256 + sub_tid;
                Pack128Bf16 red_pack;
                red_pack.u4 = ld_cv_uint4(o_red + idx);
                Pack128Bf16 res_pack;
                res_pack.u4 = residual_vec[idx];
                Pack128Bf16 sum_pack;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = __bfloat1622float2(red_pack.pairs[j]);
                    const float2 sf = __bfloat1622float2(res_pack.pairs[j]);
                    sum_pack.pairs[j] = __floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y);
                    const float2 sum_rt = __bfloat1622float2(sum_pack.pairs[j]);
                    s_f32[2 * j] = sum_rt.x;
                    s_f32[2 * j + 1] = sum_rt.y;
                    thread_sq += sum_rt.x * sum_rt.x + sum_rt.y * sum_rt.y;
                }
                residual_vec[idx] = sum_pack.u4;
            }
            const float warp_sq = warp_reduce_sum(thread_sq);
            if (lane_id == 0) {
                s_warp_sq[row_slot * 8 + sub_warp] = warp_sq;
            }
            __syncthreads();
            if (sub_warp == 0) {
                float acc_sq = (lane_id < 8) ? s_warp_sq[row_slot * 8 + lane_id] : 0.0f;
                acc_sq = warp_reduce_sum(acc_sq);
                if (lane_id == 0) {
                    s_inv_rms_arr[row_slot] = rsqrtf(acc_sq * inv_hidden + eps);
                }
            }
            __syncthreads();
            if (r < r_end) {
                const float inv_rms = s_inv_rms_arr[row_slot];
                Pack128Bf16 out_pack;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float y0 = (s_f32[2 * j] * inv_rms) * (weight_offset + wf[j].x);
                    const float y1 = (s_f32[2 * j + 1] * inv_rms) * (weight_offset + wf[j].y);
                    out_pack.pairs[j] = __floats2bfloat162_rn(y0, y1);
                }
                normed_out_vec[r * 256 + sub_tid] = out_pack.u4;
            }
            __syncthreads();
        }
    } else {
        for (int64_t r = r_begin; r < r_end; ++r) {
            const int64_t row_base = r * vecs_per_row;
            Pack128Bf16 red_packs[3];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (k < num_iters) {
                    const int64_t col = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
                    if (col < vecs_per_row) {
                        const int owner = static_cast<int>(col / cols_per_rank);
                        const uint4* o_red = reinterpret_cast<const uint4*>(
                            s_peer_shm[owner] + 131072 + slot * slot_stride_bytes + half_slot);
                        red_packs[k].u4 = ld_cv_uint4(o_red + row_base + col);
                    }
                }
            }
            apply_add_rmsnorm_epilogue_single_row(
                row_base, vecs_per_row, residual_vec, weight_vec, normed_out_vec,
                red_packs, num_iters, inv_hidden, eps, weight_offset, s_warp_sq, s_inv_rms_arr[0]);
            __syncthreads();
        }
    }

    if (threadIdx.x < world_size) {
        uint64_t* peer_done = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_done, step);
    }
}

// SM120 Cluster-8 DSMEM fused `AllReduce + Residual Add + RMSNorm` for `rows < 8`:
// keeps all 8 SMs reading 1/8th slice across PCIe in parallel and exchanges only 1 float (`s_cta_sq`)
// via Distributed Shared Memory (`cluster.map_shared_rank`).
__global__ __cluster_dims__(8, 1, 1) __launch_bounds__(256, 1) void shm_v5_ar_add_rmsnorm_cluster8_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ residual_vec,
    const uint4* __restrict__ weight_vec,
    uint4* __restrict__ normed_out_vec,
    uint64_t* __restrict__ control,
    char* const* __restrict__ rank_shm,
    int64_t slot_stride_bytes,
    int64_t rows,
    int64_t vecs_per_row,
    float inv_hidden,
    float eps,
    float weight_offset,
    int rank,
    int world_size,
    int flag_base,
    int pxb_active) {
    cg::cluster_group cluster = cg::this_cluster();
    const int b_local = cluster.block_rank();
    const int b = flag_base + b_local;
    constexpr int blocks = 8;

    __shared__ uint64_t s_step;
    __shared__ int s_aborted_local;
    __shared__ int s_aborted_any;
    __shared__ char* s_peer_shm[kMaxRanks];
    __shared__ float s_warp_sq[16];
    __shared__ float s_cta_sq;
    __shared__ float s_inv_rms;

    if (threadIdx.x < world_size) {
        s_peer_shm[threadIdx.x] = rank_shm[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const uint64_t ns = control[b] + 1ULL;
        control[b] = ns;
        s_step = ns;
        s_aborted_local = 0;
        s_aborted_any = 0;
    }
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = (flag_base > 0)
        ? (2 + static_cast<int>((step - 1ULL) & 1))
        : static_cast<int>((step - 1ULL) & 3);
    const uint64_t ring_depth = (flag_base > 0 || pxb_active != 0) ? 2ULL : 4ULL;
    char* my_shm = s_peer_shm[rank];
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(my_shm + kShmV5AbortOffset);

    if (step > ring_depth) {
        const uint64_t min_done = step - ring_depth;
        if (threadIdx.x < world_size) {
            const uint64_t* my_done = reinterpret_cast<const uint64_t*>(
                my_shm + 65536 + (b * 8 + threadIdx.x) * 64);
            if (!spin_wait_ge_u64(my_done, min_done, abort_flag)) {
                s_aborted_local = 1;
            }
        }
        __syncthreads();
    }

    const int64_t num_vecs = rows * vecs_per_row;
    const int64_t c_begin = (num_vecs * b_local) / blocks;
    const int64_t c_end = (num_vecs * (b_local + 1)) / blocks;
    const int64_t slice_len = c_end - c_begin;
    uint4* my_in = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes);

    if (!s_aborted_local) {
        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            st_wt_uint4(my_in + idx, input_vec[idx]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < world_size) {
            uint64_t* peer_in_flag = reinterpret_cast<uint64_t*>(
                s_peer_shm[threadIdx.x] + (b * 8 + rank) * 64);
            sys_store_release_u64(peer_in_flag, step);
            const uint64_t* local_in_flag = reinterpret_cast<const uint64_t*>(
                my_shm + (b * 8 + threadIdx.x) * 64);
            if (!spin_wait_ge_u64(local_in_flag, step, abort_flag)) {
                s_aborted_local = 1;
            }
        }
        __syncthreads();
    }

    const int k_grp = static_cast<int>(blocks / rows);
    const int64_t r = b_local / k_grp;
    const int64_t row_base = r * vecs_per_row;
    const int num_iters = static_cast<int>((slice_len + blockDim.x - 1) / blockDim.x);

    float s_f32[3][8];
    float thread_sq = 0.0f;

    if (!s_aborted_local) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < num_iters) {
                const int64_t local_off = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
                if (local_off < slice_len) {
                    const int64_t idx = c_begin + local_off;
                    uint4 peer_vals[kMaxRanks];
                    load_peer_vecs(
                        peer_vals, input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, world_size);
                    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    accumulate_peer_vecs(acc, peer_vals, world_size);
                    Pack128Bf16 red_pack;
                    Pack128Bf16 res_pack;
                    res_pack.u4 = residual_vec[idx];
                    Pack128Bf16 sum_pack;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        red_pack.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                        const float2 rf = __bfloat1622float2(red_pack.pairs[j]);
                        const float2 sf = __bfloat1622float2(res_pack.pairs[j]);
                        sum_pack.pairs[j] = __floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y);
                        const float2 sum_rt = __bfloat1622float2(sum_pack.pairs[j]);
                        s_f32[k][2 * j] = sum_rt.x;
                        s_f32[k][2 * j + 1] = sum_rt.y;
                        thread_sq += sum_rt.x * sum_rt.x + sum_rt.y * sum_rt.y;
                    }
                    residual_vec[idx] = sum_pack.u4;
                }
            }
        }
        const float warp_sq = warp_reduce_sum(thread_sq);
        const int warp_id = threadIdx.x >> 5;
        const int lane_id = threadIdx.x & 31;
        const int num_warps = blockDim.x >> 5;
        if (lane_id == 0) {
            s_warp_sq[warp_id] = warp_sq;
        }
        __syncthreads();
        if (warp_id == 0) {
            float acc_sq = (lane_id < num_warps) ? s_warp_sq[lane_id] : 0.0f;
            acc_sq = warp_reduce_sum(acc_sq);
            if (lane_id == 0) {
                s_cta_sq = acc_sq;
            }
        }
        __syncthreads();
    }

    cluster.sync();

    if (threadIdx.x == 0) {
        int any_ab = 0;
        for (int c = 0; c < blocks; ++c) {
            any_ab |= *cluster.map_shared_rank(&s_aborted_local, c);
        }
        s_aborted_any = any_ab;
        if (!any_ab) {
            float row_sq = 0.0f;
            const int grp_base = static_cast<int>(r) * k_grp;
            for (int c = 0; c < k_grp; ++c) {
                row_sq += *cluster.map_shared_rank(&s_cta_sq, grp_base + c);
            }
            s_inv_rms = rsqrtf(row_sq * inv_hidden + eps);
        }
    }
    __syncthreads();

    if (!s_aborted_any) {
        const float inv_rms = s_inv_rms;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < num_iters) {
                const int64_t local_off = threadIdx.x + static_cast<int64_t>(k) * blockDim.x;
                if (local_off < slice_len) {
                    const int64_t idx = c_begin + local_off;
                    const int64_t col = idx - row_base;
                    Pack128Bf16 w_pack;
                    w_pack.u4 = weight_vec[col];
                    Pack128Bf16 out_pack;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __bfloat1622float2(w_pack.pairs[j]);
                        const float y0 = (s_f32[k][2 * j] * inv_rms) * (weight_offset + wf.x);
                        const float y1 = (s_f32[k][2 * j + 1] * inv_rms) * (weight_offset + wf.y);
                        out_pack.pairs[j] = __floats2bfloat162_rn(y0, y1);
                    }
                    normed_out_vec[idx] = out_pack.u4;
                }
            }
        }
        if (threadIdx.x < world_size) {
            uint64_t* peer_done = reinterpret_cast<uint64_t*>(
                s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64);
            sys_store_release_u64(peer_done, step);
        }
    }

    cluster.sync();
}

// 1-shot NUMA-local SHM AllGather for `[outer_rows, vecs_per_row * 8]` ->
// `[outer_rows, world_size * vecs_per_row * 8]` BF16 tensors (handles dim=0 and dim>=1).
__device__ __forceinline__ void write_ag_out(
    uint4* out, int64_t outer_rows, int64_t vpr, int p, int64_t idx, uint4 v) {
    const int64_t row = (outer_rows == 1) ? 0 : (idx / vpr);
    out[(outer_rows == 1) ? (static_cast<int64_t>(p) * vpr + idx) : ((row * 8 + p) * vpr + (idx - row * vpr))] = v;
}

__global__ __launch_bounds__(512, 2) void shm_v5_allgather_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ output_vec,
    uint64_t* __restrict__ control,
    char* const* __restrict__ rank_shm,
    char* __restrict__ my_hbm,
    char* __restrict__ pt_hbm,
    int64_t slot_stride_bytes,
    int64_t outer_rows,
    int64_t vecs_per_row,
    int rank,
    int world_size,
    int pxb_bfp = 0) {
    const int b = blockIdx.x;
    __shared__ uint64_t s_step;
    __shared__ int s_aborted;
    __shared__ char* s_peer_shm[kMaxRanks];
    if (threadIdx.x < world_size) {
        s_peer_shm[threadIdx.x] = rank_shm[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const uint64_t ns = control[b] + 1ULL;
        control[b] = ns;
        s_step = ns;
        s_aborted = 0;
    }
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & 3);
    char* my_shm = s_peer_shm[rank];
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(my_shm + kShmV5AbortOffset);

    const int64_t num_in_vecs = outer_rows * vecs_per_row;
    const int64_t c_begin = (num_in_vecs * b) / gridDim.x;
    const int64_t c_end = (num_in_vecs * (b + 1)) / gridDim.x;

    if (step > 4ULL) {
        const uint64_t min_done = step - 4ULL;
        if (threadIdx.x < world_size) {
            const uint64_t* my_done = reinterpret_cast<const uint64_t*>(
                my_shm + 65536 + (b * 8 + threadIdx.x) * 64);
            if (!spin_wait_ge_u64(my_done, min_done, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }
    }

    uint4* my_in = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes);
    // CX8 PXB partner-relayed AllGather (`[98368..118848)` dedicated header flags across <=64 CTAs):
    // Cuts per-GPU Host-SHM reads across shared PCIe Gen5 x16 switch uplink from 7*B to 3*B (-57.1%).
    if (my_hbm != nullptr && pt_hbm != nullptr && world_size == 8) {
        if (threadIdx.x == 0) {
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 98368 + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 98368 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) return;

        const int parity = rank & 1, pair_id = rank >> 1, pt_r = rank ^ 1;
        uint4* pt_buf = reinterpret_cast<uint4*>(pt_hbm + 131072);
        const uint4* my_buf = reinterpret_cast<const uint4*>(my_hbm + 131072);
        if (pxb_bfp == 1 && (num_in_vecs & 1) == 0 && (vecs_per_row & 1) == 0 && num_in_vecs >= 4096) {
            const int64_t np = num_in_vecs >> 1, pb = (np * b) / gridDim.x, pe = (np * (b + 1)) / gridDim.x;
            auto wr = [&](int r, int64_t p, uint4 rq) {
                uint4 o0, o1; unpack_to_bf16_pair(rq, o0, o1);
                write_ag_out(output_vec, outer_rows, vecs_per_row, r, p << 1, o0);
                write_ag_out(output_vec, outer_rows, vecs_per_row, r, (p << 1) + 1, o1);
            };
            for (int64_t p = pb + threadIdx.x; p < pe; p += blockDim.x) {
                const uint4 rq = pack_bf16_pair(input_vec, p << 1);
                st_wt_uint4(my_in + p, rq); st_wt_uint4(pt_buf + p, rq); wr(rank, p, rq);
            }
            __syncthreads(); if (threadIdx.x == 0) __threadfence_system(); __syncthreads();
            if (threadIdx.x == 0) {
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 102464 + b * 64), step);
                if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 102464 + b * 64), step, abort_flag)) s_aborted = 1;
            } else if (threadIdx.x <= 3) {
                sys_store_release_u64(reinterpret_cast<uint64_t*>(s_peer_shm[((pair_id + threadIdx.x) & 3) * 2 + parity] + (b * 8 + rank) * 64), step);
            }
            __syncthreads(); if (s_aborted) return;
            for (int64_t p = pb + threadIdx.x; p < pe; p += blockDim.x) wr(pt_r, p, ld_cv_uint4(my_buf + p));
            __syncthreads();
            if (threadIdx.x == 0) {
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 106560 + b * 64), step);
                if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 106560 + b * 64), step, abort_flag)) s_aborted = 1;
            } else if (threadIdx.x <= 3) {
                if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + ((pair_id + threadIdx.x) & 3) * 2 + parity) * 64), step, abort_flag)) s_aborted = 1;
            }
            __syncthreads(); if (s_aborted) return;
            const int r1 = ((pair_id + 1) & 3) * 2 + parity, r2 = ((pair_id + 2) & 3) * 2 + parity, r3 = ((pair_id + 3) & 3) * 2 + parity;
            const uint4 *s1 = reinterpret_cast<const uint4*>(s_peer_shm[r1] + 131072 + slot * slot_stride_bytes),
                        *s2 = reinterpret_cast<const uint4*>(s_peer_shm[r2] + 131072 + slot * slot_stride_bytes),
                        *s3 = reinterpret_cast<const uint4*>(s_peer_shm[r3] + 131072 + slot * slot_stride_bytes);
            for (int64_t p = pb + threadIdx.x; p < pe; p += blockDim.x) {
                const uint4 q1 = ld_cv_uint4(s1 + p), q2 = ld_cv_uint4(s2 + p), q3 = ld_cv_uint4(s3 + p);
                st_wt_uint4(pt_buf + p, q1); st_wt_uint4(pt_buf + np + p, q2); st_wt_uint4(pt_buf + 2 * np + p, q3);
                wr(r1, p, q1); wr(r2, p, q2); wr(r3, p, q3);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                __threadfence_system();
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 110656 + b * 64), step);
                if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 110656 + b * 64), step, abort_flag)) s_aborted = 1;
            }
            __syncthreads(); if (s_aborted) return;
            for (int64_t p = pb + threadIdx.x; p < pe; p += blockDim.x) {
                wr(r1 ^ 1, p, ld_cv_uint4(my_buf + p)); wr(r2 ^ 1, p, ld_cv_uint4(my_buf + np + p)); wr(r3 ^ 1, p, ld_cv_uint4(my_buf + 2 * np + p));
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 114752 + b * 64), step);
                if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 114752 + b * 64), step, abort_flag)) s_aborted = 1;
            }
            if (threadIdx.x < 8) sys_store_release_u64(reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64), step);
            return;
        }
        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            const uint4 v = input_vec[idx];
            st_wt_uint4(my_in + idx, v);
            st_wt_uint4(pt_buf + idx, v);
            write_ag_out(output_vec, outer_rows, vecs_per_row, rank, idx, v);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 102464 + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 102464 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        } else if (threadIdx.x <= 3) {
            const int dst_r = ((pair_id + threadIdx.x) & 3) * 2 + parity;
            sys_store_release_u64(reinterpret_cast<uint64_t*>(s_peer_shm[dst_r] + (b * 8 + rank) * 64), step);
        }
        __syncthreads();
        if (s_aborted) return;

        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            write_ag_out(output_vec, outer_rows, vecs_per_row, pt_r, idx, ld_cv_uint4(my_buf + idx));
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 106560 + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 106560 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        } else if (threadIdx.x <= 3) {
            const int src_r = ((pair_id + threadIdx.x) & 3) * 2 + parity;
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + src_r) * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) return;

        const int r1 = ((pair_id + 1) & 3) * 2 + parity;
        const int r2 = ((pair_id + 2) & 3) * 2 + parity;
        const int r3 = ((pair_id + 3) & 3) * 2 + parity;
        const uint4* s1 = reinterpret_cast<const uint4*>(s_peer_shm[r1] + 131072 + slot * slot_stride_bytes);
        const uint4* s2 = reinterpret_cast<const uint4*>(s_peer_shm[r2] + 131072 + slot * slot_stride_bytes);
        const uint4* s3 = reinterpret_cast<const uint4*>(s_peer_shm[r3] + 131072 + slot * slot_stride_bytes);
        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            const uint4 v1 = ld_cv_uint4(s1 + idx);
            const uint4 v2 = ld_cv_uint4(s2 + idx);
            const uint4 v3 = ld_cv_uint4(s3 + idx);
            st_wt_uint4(pt_buf + idx, v1);
            st_wt_uint4(pt_buf + num_in_vecs + idx, v2);
            st_wt_uint4(pt_buf + 2 * num_in_vecs + idx, v3);
            write_ag_out(output_vec, outer_rows, vecs_per_row, r1, idx, v1);
            write_ag_out(output_vec, outer_rows, vecs_per_row, r2, idx, v2);
            write_ag_out(output_vec, outer_rows, vecs_per_row, r3, idx, v3);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 110656 + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 110656 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) return;

        for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
            write_ag_out(output_vec, outer_rows, vecs_per_row, r1 ^ 1, idx, ld_cv_uint4(my_buf + idx));
            write_ag_out(output_vec, outer_rows, vecs_per_row, r2 ^ 1, idx, ld_cv_uint4(my_buf + num_in_vecs + idx));
            write_ag_out(output_vec, outer_rows, vecs_per_row, r3 ^ 1, idx, ld_cv_uint4(my_buf + 2 * num_in_vecs + idx));
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 114752 + b * 64), step);
            if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + 114752 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        if (threadIdx.x < 8) {
            sys_store_release_u64(reinterpret_cast<uint64_t*>(s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64), step);
        }
        return;
    }
    for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
        st_wt_uint4(my_in + idx, input_vec[idx]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < world_size) {
        uint64_t* peer_in_flag = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_in_flag, step);
        const uint64_t* local_in_flag = reinterpret_cast<const uint64_t*>(
            my_shm + (b * 8 + threadIdx.x) * 64);
        if (!spin_wait_ge_u64(local_in_flag, step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    if (outer_rows == 1) {
        for (int p = 0; p < world_size; ++p) {
            const uint4* p_in = reinterpret_cast<const uint4*>(
                s_peer_shm[p] + 131072 + slot * slot_stride_bytes);
            const int64_t p_base = static_cast<int64_t>(p) * vecs_per_row;
            for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
                output_vec[p_base + idx] = (p == rank) ? input_vec[idx] : ld_cv_uint4(p_in + idx);
            }
        }
    } else {
        for (int p = 0; p < world_size; ++p) {
            const uint4* p_in = reinterpret_cast<const uint4*>(
                s_peer_shm[p] + 131072 + slot * slot_stride_bytes);
            for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
                const int64_t row = idx / vecs_per_row;
                const int64_t col = idx - row * vecs_per_row;
                const int64_t out_idx = (row * world_size + p) * vecs_per_row + col;
                output_vec[out_idx] = (p == rank) ? input_vec[idx] : ld_cv_uint4(p_in + idx);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < world_size) {
        uint64_t* peer_done = reinterpret_cast<uint64_t*>(
            s_peer_shm[threadIdx.x] + 65536 + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_done, step);
    }
}

// 1-pass register-fused SM120 mHC post + stream collapse + RMSNorm (`640` threads = `5120` cols,
// updating `residual` in-place to save a 2nd 4*5120 HBM pass and 160 MiB peak HBM at M=4096).
__global__ __launch_bounds__(640, 1) void sm120_mhc_post_collapse_rmsnorm_kernel(
    const uint4* __restrict__ x_vec,
    uint4* __restrict__ res_vec,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight_vec,
    uint4* __restrict__ layer_input_vec,
    uint4* __restrict__ aux_out_vec,
    float norm_eps,
    int write_aux,
    int post_only,
    int num_tokens = 0,
    int ar_blocks = 0,
    const uint64_t* __restrict__ ar_cta_done = nullptr,
    uint64_t* __restrict__ ar_cta_wait = nullptr) {
    const int tid = threadIdx.x;
    const int total_toks = (num_tokens > 0) ? num_tokens : gridDim.x;
    __shared__ float s_post[4], s_comb[16], s_pre[4], s_warp_sq[20], s_inv_rms;
    __shared__ uint64_t s_tgt;
    int last_ob = -1;
    if (ar_cta_done != nullptr && tid == 0) {
        const uint64_t t = ar_cta_wait[blockIdx.x] + 1ULL;
        ar_cta_wait[blockIdx.x] = t;
        s_tgt = t;
    }
    if (ar_cta_done != nullptr) __syncthreads();
    for (int tok = blockIdx.x; tok < total_toks; tok += gridDim.x) {
    if (ar_cta_done != nullptr) {
        const int ob = static_cast<int>((static_cast<int64_t>(tok + 1) * ar_blocks - 1) / total_toks);
        if (ob != last_ob) {
            if (tid == 0) {
                uint64_t cur = 0ULL;
                for (;;) {
                    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(cur) : "l"(ar_cta_done + ob) : "memory");
                    if (cur >= s_tgt) break;
                    __nanosleep(64);
                }
            }
            __syncthreads();
            last_ob = ob;
        }
    }
    if (tid < 4) {
        s_post[tid] = post_mix[tok * 4 + tid];
        if (!post_only) s_pre[tid] = pre_mix[tok * 4 + tid];
    }
    if (tid < 16) s_comb[tid] = comb_mix[tok * 16 + tid];
    __syncthreads();

    const int64_t base_x = static_cast<int64_t>(tok) * 640 + tid;
    const int64_t base_r = static_cast<int64_t>(tok) * 2560 + tid;
    Pack128Bf16 dx, b0, b1, b2, b3, nr0, nr1, nr2, nr3, aux_pack, w_pack, out_pack;
    b0.u4 = res_vec[base_r];
    b1.u4 = res_vec[base_r + 640];
    b2.u4 = res_vec[base_r + 1280];
    b3.u4 = res_vec[base_r + 1920];
    if (!post_only) w_pack.u4 = norm_weight_vec[tid];
    if (ar_cta_done == nullptr) pdl_wait();
    dx.u4 = x_vec[base_x];
    float collapsed[8], thread_sq = 0.0f;

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float df = __bfloat162float(dx.elems[e]);
        const float r0 = __bfloat162float(b0.elems[e]), r1 = __bfloat162float(b1.elems[e]);
        const float r2 = __bfloat162float(b2.elems[e]), r3 = __bfloat162float(b3.elems[e]);
        const __nv_bfloat16 o0 = __float2bfloat16_rn(s_post[0] * df + s_comb[0] * r0 + s_comb[4] * r1 + s_comb[8] * r2 + s_comb[12] * r3);
        const __nv_bfloat16 o1 = __float2bfloat16_rn(s_post[1] * df + s_comb[1] * r0 + s_comb[5] * r1 + s_comb[9] * r2 + s_comb[13] * r3);
        const __nv_bfloat16 o2 = __float2bfloat16_rn(s_post[2] * df + s_comb[2] * r0 + s_comb[6] * r1 + s_comb[10] * r2 + s_comb[14] * r3);
        const __nv_bfloat16 o3 = __float2bfloat16_rn(s_post[3] * df + s_comb[3] * r0 + s_comb[7] * r1 + s_comb[11] * r2 + s_comb[15] * r3);
        nr0.elems[e] = o0;
        nr1.elems[e] = o1;
        nr2.elems[e] = o2;
        nr3.elems[e] = o3;
        if (!post_only) {
            const float x0 = __bfloat162float(o0), x1 = __bfloat162float(o1);
            const float x2 = __bfloat162float(o2), x3 = __bfloat162float(o3);
            if (write_aux) {
                aux_pack.elems[e] = __float2bfloat16_rn((x0 + x1 + x2 + x3) * 0.25f);
            }
            const float val = __bfloat162float(
                __float2bfloat16_rn(s_pre[0] * x0 + s_pre[1] * x1 + s_pre[2] * x2 + s_pre[3] * x3));
            collapsed[e] = val;
            thread_sq += val * val;
        }
    }
    res_vec[base_r] = nr0.u4;
    res_vec[base_r + 640] = nr1.u4;
    res_vec[base_r + 1280] = nr2.u4;
    res_vec[base_r + 1920] = nr3.u4;
    if (!post_only) {
        if (write_aux) aux_out_vec[base_x] = aux_pack.u4;

        const float w_sq = warp_reduce_sum(thread_sq);
        const int warp_id = tid >> 5, lane = tid & 31;
        if (lane == 0) s_warp_sq[warp_id] = w_sq;
        __syncthreads();
        if (warp_id == 0) {
            float acc = warp_reduce_sum((lane < 20) ? s_warp_sq[lane] : 0.0f);
            if (lane == 0) s_inv_rms = rsqrtf(acc * (1.0f / 5120.0f) + norm_eps);
        }
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            out_pack.elems[e] = __float2bfloat16_rn(collapsed[e] * s_inv_rms * __bfloat162float(w_pack.elems[e]));
        }
        layer_input_vec[base_x] = out_pack.u4;
    }
    if (ar_cta_done != nullptr) __syncthreads();
    }
    if (ar_cta_done == nullptr) pdl_launch_dependents();
}

// 320-thread (2 blocks/SM) streaming SM120 mHC post + collapse + RMSNorm for 512..3072 prefill chunks.
__global__ __launch_bounds__(320, 2) void sm120_mhc_post_collapse_rmsnorm_320_kernel(
    const uint4* __restrict__ x_vec,
    uint4* __restrict__ res_vec,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight_vec,
    uint4* __restrict__ layer_input_vec,
    int num_tokens,
    float norm_eps) {
    const int tid = threadIdx.x;
    __shared__ float s_post[4], s_comb[16], s_pre[4], s_warp_sq[10], s_inv_rms;
    Pack128Bf16 w0{norm_weight_vec[tid]}, w1{norm_weight_vec[tid + 320]};
    for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
        if (tid < 4) {
            s_post[tid] = post_mix[tok * 4 + tid];
            s_pre[tid] = pre_mix[tok * 4 + tid];
        }
        if (tid < 16) s_comb[tid] = comb_mix[tok * 16 + tid];
        __syncthreads();
        float c0[8], c1[8], sq = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int col = tid + pass * 320;
            const int64_t bx = static_cast<int64_t>(tok) * 640 + col;
            const int64_t br = static_cast<int64_t>(tok) * 2560 + col;
            Pack128Bf16 dx{x_vec[bx]};
            Pack128Bf16 b0{res_vec[br]}, b1{res_vec[br + 640]}, b2{res_vec[br + 1280]}, b3{res_vec[br + 1920]};
            Pack128Bf16 nr0, nr1, nr2, nr3;
            float* cp = (pass == 0) ? c0 : c1;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float df = __bfloat162float(dx.elems[e]);
                const float r0 = __bfloat162float(b0.elems[e]), r1 = __bfloat162float(b1.elems[e]);
                const float r2 = __bfloat162float(b2.elems[e]), r3 = __bfloat162float(b3.elems[e]);
                const __nv_bfloat16 o0 = __float2bfloat16_rn(
                    s_post[0] * df + s_comb[0] * r0 + s_comb[4] * r1 + s_comb[8] * r2 + s_comb[12] * r3);
                const __nv_bfloat16 o1 = __float2bfloat16_rn(
                    s_post[1] * df + s_comb[1] * r0 + s_comb[5] * r1 + s_comb[9] * r2 + s_comb[13] * r3);
                const __nv_bfloat16 o2 = __float2bfloat16_rn(
                    s_post[2] * df + s_comb[2] * r0 + s_comb[6] * r1 + s_comb[10] * r2 + s_comb[14] * r3);
                const __nv_bfloat16 o3 = __float2bfloat16_rn(
                    s_post[3] * df + s_comb[3] * r0 + s_comb[7] * r1 + s_comb[11] * r2 + s_comb[15] * r3);
                nr0.elems[e] = o0;
                nr1.elems[e] = o1;
                nr2.elems[e] = o2;
                nr3.elems[e] = o3;
                const float val = __bfloat162float(__float2bfloat16_rn(
                    s_pre[0] * __bfloat162float(o0) + s_pre[1] * __bfloat162float(o1) +
                    s_pre[2] * __bfloat162float(o2) + s_pre[3] * __bfloat162float(o3)));
                cp[e] = val;
                sq += val * val;
            }
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(res_vec + br), "r"(nr0.u4.x), "r"(nr0.u4.y), "r"(nr0.u4.z), "r"(nr0.u4.w) : "memory");
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(res_vec + br + 640), "r"(nr1.u4.x), "r"(nr1.u4.y), "r"(nr1.u4.z), "r"(nr1.u4.w) : "memory");
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(res_vec + br + 1280), "r"(nr2.u4.x), "r"(nr2.u4.y), "r"(nr2.u4.z), "r"(nr2.u4.w) : "memory");
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(res_vec + br + 1920), "r"(nr3.u4.x), "r"(nr3.u4.y), "r"(nr3.u4.z), "r"(nr3.u4.w) : "memory");
        }
        const float w_sq = warp_reduce_sum(sq);
        const int warp_id = tid >> 5, lane = tid & 31;
        if (lane == 0) s_warp_sq[warp_id] = w_sq;
        __syncthreads();
        if (warp_id == 0) {
            const float acc = warp_reduce_sum((lane < 10) ? s_warp_sq[lane] : 0.0f);
            if (lane == 0) s_inv_rms = rsqrtf(acc * (1.0f / 5120.0f) + norm_eps);
        }
        __syncthreads();
        Pack128Bf16 op0, op1;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            op0.elems[e] = __float2bfloat16_rn(c0[e] * s_inv_rms * __bfloat162float(w0.elems[e]));
            op1.elems[e] = __float2bfloat16_rn(c1[e] * s_inv_rms * __bfloat162float(w1.elems[e]));
        }
        layer_input_vec[static_cast<int64_t>(tok) * 640 + tid] = op0.u4;
        layer_input_vec[static_cast<int64_t>(tok) * 640 + tid + 320] = op1.u4;
        __syncthreads();
    }
}

// 4-token-per-CTA 16-lane warp-shuffle 4x4 Sinkhorn coefficient generator for SM120 mHC overlap.
__global__ __launch_bounds__(128, 8) void sm120_mhc_sinkhorn_stats_kernel(
    const float* __restrict__ gemm_mul,
    const float* __restrict__ gemm_sqr,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ post_mix,
    float* __restrict__ comb_mix,
    float* __restrict__ pre_mix_out,
    int num_tokens,
    int n_splits,
    float inv_rms_numel,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult,
    int sinkhorn_repeat,
    int save_pre_mix) {
    const int lane = threadIdx.x & 31, tok = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (tok >= num_tokens) return;
    float sq = 0.0f, mix_val = 0.0f;
    if (lane == 0) {
        for (int s = 0; s < n_splits; ++s) {
            sq += gemm_sqr[static_cast<int64_t>(s) * num_tokens + tok];
        }
        sq = rsqrtf(sq * inv_rms_numel + rms_eps);
    }
    const float rms = __shfl_sync(0xFFFFFFFFU, sq, 0);
    if (lane < 24) {
        for (int s = 0; s < n_splits; ++s) {
            mix_val += gemm_mul[(static_cast<int64_t>(s) * num_tokens + tok) * 24 + lane];
        }
        mix_val *= rms;
    }
    const float m_post = __shfl_sync(0xFFFFFFFFU, mix_val, (lane < 4) ? (lane + 4) : 0);
    if (lane < 4) {
        if (save_pre_mix) {
            pre_mix_out[tok * 4 + lane] = (1.0f / (1.0f + expf(-(mix_val * hc_scale[0] + hc_base[lane])))) + hc_pre_eps;
        }
        post_mix[tok * 4 + lane] = (1.0f / (1.0f + expf(-(m_post * hc_scale[1] + hc_base[lane + 4])))) * hc_post_mult;
    }
    const float m_cm = __shfl_sync(0xFFFFFFFFU, mix_val, (lane < 16) ? (lane + 8) : 0);
    if (lane < 16) {
        const unsigned m16 = 0x0000FFFFU;
        float cm = m_cm * hc_scale[2] + hc_base[lane + 8];
        float rmax = fmaxf(cm, __shfl_xor_sync(m16, cm, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(m16, rmax, 2));
        cm = expf(cm - rmax);
        float rsum = cm + __shfl_xor_sync(m16, cm, 1);
        rsum += __shfl_xor_sync(m16, rsum, 2);
        cm = cm / rsum + hc_sinkhorn_eps;
        float csum = cm + __shfl_xor_sync(m16, cm, 4);
        csum += __shfl_xor_sync(m16, csum, 8);
        cm = cm / (csum + hc_sinkhorn_eps);
        for (int it = 0; it < sinkhorn_repeat - 1; ++it) {
            rsum = cm + __shfl_xor_sync(m16, cm, 1);
            rsum += __shfl_xor_sync(m16, rsum, 2);
            cm = cm / (rsum + hc_sinkhorn_eps);
            csum = cm + __shfl_xor_sync(m16, cm, 4);
            csum += __shfl_xor_sync(m16, csum, 8);
            cm = cm / (csum + hc_sinkhorn_eps);
        }
        comb_mix[tok * 16 + lane] = cm;
    }
}

__device__ __forceinline__ float to_tf32_rna(float x) {
    uint32_t bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return __uint_as_float(bits);
}

// SM120 dynamic-SMEM Split-K=32 `mHC Prenorm + Last-CTA Sinkhorn` single-kernel fusion (1 <= M <= 64).
template <int MAX_M>
__global__ __launch_bounds__(256) void sm120_mhc_prenorm_sinkhorn_smem_kernel(
    const uint2* __restrict__ res_u2, const float4* __restrict__ fn_f4,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    float* __restrict__ partial_mul, float* __restrict__ partial_sqr, int32_t* __restrict__ done_cnt,
    float* __restrict__ post_mix, float* __restrict__ comb_mix, float* __restrict__ pre_mix_out,
    int num_tokens, int m_tiles, int ring_slot, float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat, int save_pre_mix) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int s = blockIdx.x, m_blk = blockIdx.y, m_base = m_blk * MAX_M;
    const int m_cur = min(MAX_M, num_tokens - m_base);
    if (m_cur <= 0) return;
    uint2* s_res_u2 = reinterpret_cast<uint2*>(smem_raw);
    float* s_wsq = reinterpret_cast<float*>(smem_raw + MAX_M * 1280);
    int* s_is_last = reinterpret_cast<int*>(s_wsq + MAX_M * 8);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

    if (tid < 160) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cur) {
                const uint2 ru2 = res_u2[static_cast<int64_t>(m_base + m) * 5120 + s * 160 + tid];
                s_res_u2[m * 160 + tid] = ru2;
                const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru2.x));
                const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru2.y));
                const float w_sq = warp_reduce_sum(p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y);
                if (lane == 0) s_wsq[m * 8 + warp_id] = w_sq;
            }
        }
    }
    __syncthreads();
    if (tid < m_cur) {
        partial_sqr[(s * m_tiles + m_blk) * MAX_M + tid] =
            s_wsq[tid * 8] + s_wsq[tid * 8 + 1] + s_wsq[tid * 8 + 2] + s_wsq[tid * 8 + 3] + s_wsq[tid * 8 + 4];
    }

    const int r0 = warp_id * 3;
    const float4* fn0 = fn_f4 + static_cast<int64_t>(r0) * 5120 + s * 160;
    const float4 *fn1 = fn0 + 5120, *fn2 = fn0 + 10240;
    float acc[MAX_M][3];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m][0] = acc[m][1] = acc[m][2] = 0.0f;

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int col_u2 = it * 32 + lane;
        float4 f0 = __ldcs(fn0 + col_u2), f1 = __ldcs(fn1 + col_u2), f2 = __ldcs(fn2 + col_u2);
        f0.x = to_tf32_rna(f0.x); f0.y = to_tf32_rna(f0.y); f0.z = to_tf32_rna(f0.z); f0.w = to_tf32_rna(f0.w);
        f1.x = to_tf32_rna(f1.x); f1.y = to_tf32_rna(f1.y); f1.z = to_tf32_rna(f1.z); f1.w = to_tf32_rna(f1.w);
        f2.x = to_tf32_rna(f2.x); f2.y = to_tf32_rna(f2.y); f2.z = to_tf32_rna(f2.z); f2.w = to_tf32_rna(f2.w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cur) {
                const uint2 ru2 = s_res_u2[m * 160 + col_u2];
                const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru2.x));
                const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru2.y));
                acc[m][0] += f0.x * p0.x + f0.y * p0.y + f0.z * p1.x + f0.w * p1.y;
                acc[m][1] += f1.x * p0.x + f1.y * p0.y + f1.z * p1.x + f1.w * p1.y;
                acc[m][2] += f2.x * p0.x + f2.y * p0.y + f2.z * p1.x + f2.w * p1.y;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < m_cur) {
            const float sum0 = warp_reduce_sum(acc[m][0]), sum1 = warp_reduce_sum(acc[m][1]), sum2 = warp_reduce_sum(acc[m][2]);
            if (lane == 0) {
                float* dst = partial_mul + ((s * m_tiles + m_blk) * MAX_M + m) * 24 + r0;
                dst[0] = sum0; dst[1] = sum1; dst[2] = sum2;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        int32_t* cnt_ptr = done_cnt + ring_slot * 16 + m_blk;
        if (atomicAdd(cnt_ptr, 1) == 31) {
            atomicExch(cnt_ptr, 0);
            *s_is_last = 1;
        } else {
            *s_is_last = 0;
        }
    }
    __syncthreads();
    if (*s_is_last == 0) return;

    const float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
    const float b_lane = (lane < 24) ? hc_base[lane] : 0.0f;
    const float b_post = (lane < 4) ? hc_base[lane + 4] : 0.0f, b_cm = (lane < 16) ? hc_base[lane + 8] : 0.0f;
    for (int m = warp_id; m < m_cur; m += 8) {
        const int tok = m_base + m;
        float sq = 0.0f, mix_val = 0.0f;
        if (lane == 0) {
            #pragma unroll
            for (int si = 0; si < 32; ++si) sq += __ldcg(&partial_sqr[(si * m_tiles + m_blk) * MAX_M + m]);
            sq = rsqrtf(sq * inv_rms_numel + rms_eps);
        }
        const float rms = __shfl_sync(0xFFFFFFFFU, sq, 0);
        if (lane < 24) {
            #pragma unroll
            for (int si = 0; si < 32; ++si) mix_val += __ldcg(&partial_mul[((si * m_tiles + m_blk) * MAX_M + m) * 24 + lane]);
            mix_val *= rms;
        }
        const float m_post = __shfl_sync(0xFFFFFFFFU, mix_val, (lane < 4) ? (lane + 4) : 0);
        if (lane < 4) {
            if (save_pre_mix) pre_mix_out[tok * 4 + lane] = (1.0f / (1.0f + expf(-(mix_val * sc0 + b_lane)))) + hc_pre_eps;
            post_mix[tok * 4 + lane] = (1.0f / (1.0f + expf(-(m_post * sc1 + b_post)))) * hc_post_mult;
        }
        const float m_cm = __shfl_sync(0xFFFFFFFFU, mix_val, (lane < 16) ? (lane + 8) : 0);
        if (lane < 16) {
            const unsigned m16 = 0x0000FFFFU;
            float cm = m_cm * sc2 + b_cm;
            float rmax = fmaxf(cm, __shfl_xor_sync(m16, cm, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(m16, rmax, 2));
            cm = expf(cm - rmax);
            float rsum = cm + __shfl_xor_sync(m16, cm, 1); rsum += __shfl_xor_sync(m16, rsum, 2);
            cm = cm / rsum + hc_sinkhorn_eps;
            float csum = cm + __shfl_xor_sync(m16, cm, 4); csum += __shfl_xor_sync(m16, csum, 8);
            cm = cm / (csum + hc_sinkhorn_eps);
            for (int it = 0; it < sinkhorn_repeat - 1; ++it) {
                rsum = cm + __shfl_xor_sync(m16, cm, 1); rsum += __shfl_xor_sync(m16, rsum, 2);
                cm = cm / (rsum + hc_sinkhorn_eps);
                csum = cm + __shfl_xor_sync(m16, cm, 4); csum += __shfl_xor_sync(m16, csum, 8);
                cm = cm / (csum + hc_sinkhorn_eps);
            }
            comb_mix[tok * 16 + lane] = cm;
        }
    }
}

// SM120 Cluster-8 DSMEM fused `AllReduce + in-place mHC post/comb + collapse + RMSNorm`
// for low-concurrency decode / speculative verify (`rows in {1, 2, 4}`, `H = 5120`).
__global__ __cluster_dims__(8, 1, 1) __launch_bounds__(320, 1) void shm_v5_ar_mhc_cluster8_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ res_vec,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight_vec,
    uint4* __restrict__ layer_input_vec,
    uint4* __restrict__ aux_out_vec,
    uint64_t* __restrict__ control,
    char* const* __restrict__ rank_shm,
    char* __restrict__ my_hbm,
    char* __restrict__ pt_hbm,
    int64_t slot_stride_bytes,
    int64_t pxb_slot_stride_bytes,
    int rows,
    float norm_eps,
    int write_aux,
    int rank,
    int flag_base) {
    cg::cluster_group cluster = cg::this_cluster();
    const int b_local = cluster.block_rank();
    const int b = flag_base + b_local;
    const int tid = threadIdx.x;
    const int k_grp = 8 / rows;
    const int tok = b_local / k_grp;
    const int grp_sub = b_local % k_grp;

    __shared__ uint64_t s_step;
    __shared__ int s_aborted_local;
    __shared__ int s_aborted_any;
    __shared__ char* s_peer_shm[kMaxRanks];
    __shared__ float s_post[4];
    __shared__ float s_comb[16];
    __shared__ float s_pre[4];
    __shared__ float s_warp_sq[10];
    __shared__ float s_cta_sq;
    __shared__ float s_inv_rms;

    if (tid < kMaxRanks) {
        s_peer_shm[tid] = rank_shm[tid];
    }
    if (tid == 0) {
        const uint64_t ns = control[b] + 1ULL;
        control[b] = ns;
        s_step = ns;
        s_aborted_local = 0;
        s_aborted_any = 0;
    }
    if (tid < 4) {
        s_post[tid] = post_mix[tok * 4 + tid];
        s_pre[tid] = pre_mix[tok * 4 + tid];
    }
    if (tid < 16) {
        s_comb[tid] = comb_mix[tok * 16 + tid];
    }
    __syncthreads();

    const uint64_t step = s_step;
    const uint64_t ring_depth = (flag_base > 0 || my_hbm != nullptr) ? 2ULL : 4ULL;
    const int slot = (flag_base > 0)
        ? (2 + static_cast<int>((step - 1ULL) & 1))
        : static_cast<int>((step - 1ULL) & 3);
    char* my_shm = s_peer_shm[rank];
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(my_shm + kShmV5AbortOffset);

    if (step > ring_depth) {
        if (tid < kMaxRanks &&
            !spin_wait_ge_u64(
                reinterpret_cast<const uint64_t*>(my_shm + 65536 + (b * 8 + tid) * 64),
                step - ring_depth,
                abort_flag)) {
            s_aborted_local = 1;
        }
        __syncthreads();
    }

    const int64_t num_vecs = static_cast<int64_t>(rows) * 640;
    const int64_t c_begin = (num_vecs * b_local) / 8;
    const int64_t c_end = (num_vecs * (b_local + 1)) / 8;
    const int64_t slice_len = c_end - c_begin;
    const int col = grp_sub * static_cast<int>(slice_len) + tid;

    uint4* my_in = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes);
    float collapsed[8] = {0.f};
    float thread_sq = 0.0f;
    uint4 pre_b0{}, pre_b1{}, pre_b2{}, pre_b3{};
    Pack128Bf16 w_pack{};

    if (!s_aborted_local) {
        Pack128Bf16 dx;
        if (my_hbm != nullptr && pt_hbm != nullptr && num_vecs > kPxbOneShotMinVecs) {
            const int parity = rank & 1;
            const int p_slot = static_cast<int>((step - 1ULL) & 1);
            const int64_t c_mid = c_begin + slice_len / 2;
            const int64_t my_hb = (parity == 0) ? c_begin : c_mid;
            const int64_t my_he = (parity == 0) ? c_mid : c_end;
            const int64_t pt_hb = (parity == 0) ? c_mid : c_begin;
            const int64_t pt_he = (parity == 0) ? c_end : c_mid;
            const int64_t cur_pxb_stride = (flag_base > 0) ? 1310720LL : pxb_slot_stride_bytes;
            const int64_t pxb_base_off = 131072LL + (
                (flag_base > 0)
                    ? (2LL * pxb_slot_stride_bytes + p_slot * cur_pxb_stride)
                    : (p_slot * pxb_slot_stride_bytes)
            );
            const int64_t half_pxb = cur_pxb_stride / 2;

            uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_base_off);
            if (pt_hb + tid < pt_he) {
                st_wt_uint4(pt_in + pt_hb + tid, input_vec[pt_hb + tid]);
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + b * 64), step);
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_hbm + b * 64), step, abort_flag)) {
                    s_aborted_local = 1;
                }
            }
            __syncthreads();
            if (!s_aborted_local) {
                const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_base_off);
                uint4* my_hbm_sum = reinterpret_cast<uint4*>(my_hbm + pxb_base_off + half_pxb);
                const int64_t idx_my = my_hb + tid;
                if (idx_my < my_he) {
                    Pack128Bf16 a, bp, psum;
                    a.u4 = input_vec[idx_my];
                    bp.u4 = ld_cv_uint4(from_pt + idx_my);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fa = __bfloat1622float2(a.pairs[j]);
                        const float2 fb = __bfloat1622float2(bp.pairs[j]);
                        psum.pairs[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
                    }
                    my_hbm_sum[idx_my] = psum.u4;
                    st_wt_uint4(my_in + idx_my, psum.u4);
                }
                __syncthreads();
                if (tid == 0) {
                    __threadfence_system();
                }
                __syncthreads();
                if (tid < 8) {
                    sys_store_release_u64(
                        reinterpret_cast<uint64_t*>(s_peer_shm[tid] + (b * 8 + rank) * 64), step);
                }
                if (tid < slice_len) {
                    const int64_t base_r = static_cast<int64_t>(tok) * 2560 + col;
                    pre_b0 = res_vec[base_r];
                    pre_b1 = res_vec[base_r + 640];
                    pre_b2 = res_vec[base_r + 1280];
                    pre_b3 = res_vec[base_r + 1920];
                    w_pack.u4 = norm_weight_vec[col];
                }
                if (tid < 8) {
                    if (!spin_wait_ge_u64(
                            reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + tid) * 64),
                            step,
                            abort_flag)) {
                        s_aborted_local = 1;
                    }
                }
                __syncthreads();
                if (!s_aborted_local && tid < slice_len) {
                    const int64_t idx = c_begin + tid;
                    const int h_par = (idx < c_mid) ? 0 : 1;
                    float acc[8] = {0.f};
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int src_r = q * 2 + h_par;
                        Pack128Bf16 pv;
                        pv.u4 = (src_r == rank)
                            ? my_hbm_sum[idx]
                            : ld_cv_uint4(
                                  reinterpret_cast<const uint4*>(
                                      s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes) +
                                  idx);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __bfloat1622float2(pv.pairs[j]);
                            acc[2 * j] += f.x;
                            acc[2 * j + 1] += f.y;
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dx.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                    }
                }
            }
        } else {
            if (tid < slice_len) {
                st_wt_uint4(my_in + c_begin + tid, input_vec[c_begin + tid]);
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
            }
            __syncthreads();
            if (tid < kMaxRanks) {
                sys_store_release_u64(
                    reinterpret_cast<uint64_t*>(s_peer_shm[tid] + (b * 8 + rank) * 64), step);
            }
            if (tid < slice_len) {
                const int64_t base_r = static_cast<int64_t>(tok) * 2560 + col;
                pre_b0 = res_vec[base_r];
                pre_b1 = res_vec[base_r + 640];
                pre_b2 = res_vec[base_r + 1280];
                pre_b3 = res_vec[base_r + 1920];
                w_pack.u4 = norm_weight_vec[col];
            }
            if (tid < kMaxRanks) {
                if (!spin_wait_ge_u64(
                        reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + tid) * 64),
                        step,
                        abort_flag)) {
                    s_aborted_local = 1;
                }
            }
            __syncthreads();
            if (!s_aborted_local && tid < slice_len) {
                const int64_t idx = c_begin + tid;
                float acc[8] = {0.f};
                #pragma unroll
                for (int p = 0; p < kMaxRanks; ++p) {
                    Pack128Bf16 pv;
                    pv.u4 = (p == rank)
                        ? input_vec[idx]
                        : ld_cv_uint4(
                              reinterpret_cast<const uint4*>(
                                  s_peer_shm[p] + 131072 + slot * slot_stride_bytes) +
                              idx);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __bfloat1622float2(pv.pairs[j]);
                        acc[2 * j] += f.x;
                        acc[2 * j + 1] += f.y;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dx.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                }
            }
        }

        if (!s_aborted_local && tid < slice_len) {
            const int64_t base_r = static_cast<int64_t>(tok) * 2560 + col;
            const int64_t base_x = static_cast<int64_t>(tok) * 640 + col;
            Pack128Bf16 b0{pre_b0}, b1{pre_b1}, b2{pre_b2}, b3{pre_b3}, nr0, nr1, nr2, nr3, aux_pack;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float df = __bfloat162float(dx.elems[e]);
                const float r0 = __bfloat162float(b0.elems[e]);
                const float r1 = __bfloat162float(b1.elems[e]);
                const float r2 = __bfloat162float(b2.elems[e]);
                const float r3 = __bfloat162float(b3.elems[e]);
                const __nv_bfloat16 o0 = __float2bfloat16_rn(
                    s_post[0] * df + s_comb[0] * r0 + s_comb[4] * r1 + s_comb[8] * r2 +
                    s_comb[12] * r3);
                const __nv_bfloat16 o1 = __float2bfloat16_rn(
                    s_post[1] * df + s_comb[1] * r0 + s_comb[5] * r1 + s_comb[9] * r2 +
                    s_comb[13] * r3);
                const __nv_bfloat16 o2 = __float2bfloat16_rn(
                    s_post[2] * df + s_comb[2] * r0 + s_comb[6] * r1 + s_comb[10] * r2 +
                    s_comb[14] * r3);
                const __nv_bfloat16 o3 = __float2bfloat16_rn(
                    s_post[3] * df + s_comb[3] * r0 + s_comb[7] * r1 + s_comb[11] * r2 +
                    s_comb[15] * r3);
                nr0.elems[e] = o0;
                nr1.elems[e] = o1;
                nr2.elems[e] = o2;
                nr3.elems[e] = o3;
                const float x0 = __bfloat162float(o0);
                const float x1 = __bfloat162float(o1);
                const float x2 = __bfloat162float(o2);
                const float x3 = __bfloat162float(o3);
                if (write_aux) {
                    aux_pack.elems[e] = __float2bfloat16_rn((x0 + x1 + x2 + x3) * 0.25f);
                }
                const float val = __bfloat162float(
                    __float2bfloat16_rn(
                        s_pre[0] * x0 + s_pre[1] * x1 + s_pre[2] * x2 + s_pre[3] * x3));
                collapsed[e] = val;
                thread_sq += val * val;
            }
            res_vec[base_r] = nr0.u4;
            res_vec[base_r + 640] = nr1.u4;
            res_vec[base_r + 1280] = nr2.u4;
            res_vec[base_r + 1920] = nr3.u4;
            if (write_aux) {
                aux_out_vec[base_x] = aux_pack.u4;
            }
        }

        if (!s_aborted_local) {
            const float w_sq = warp_reduce_sum(thread_sq);
            const int warp_id = tid >> 5;
            const int lane = tid & 31;
            if (lane == 0) {
                s_warp_sq[warp_id] = w_sq;
            }
            __syncthreads();
            if (warp_id == 0) {
                const float acc = warp_reduce_sum((lane < 10) ? s_warp_sq[lane] : 0.0f);
                if (lane == 0) {
                    s_cta_sq = acc;
                }
            }
            __syncthreads();
        }
    }

    cluster.sync();
    if (tid == 0) {
        int any_ab = 0;
        for (int c = 0; c < 8; ++c) {
            any_ab |= *cluster.map_shared_rank(&s_aborted_local, c);
        }
        s_aborted_any = any_ab;
        if (!any_ab) {
            float row_sq = 0.0f;
            const int grp_base = tok * k_grp;
            for (int c = 0; c < k_grp; ++c) {
                row_sq += *cluster.map_shared_rank(&s_cta_sq, grp_base + c);
            }
            s_inv_rms = rsqrtf(row_sq * (1.0f / 5120.0f) + norm_eps);
        }
    }
    __syncthreads();
    cluster.sync();
    if (s_aborted_any) {
        return;
    }

    if (tid < slice_len) {
        Pack128Bf16 out_pack;
        const float inv_rms = s_inv_rms;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            out_pack.elems[e] =
                __float2bfloat16_rn(collapsed[e] * inv_rms * __bfloat162float(w_pack.elems[e]));
        }
        layer_input_vec[static_cast<int64_t>(tok) * 640 + col] = out_pack.u4;
    }
    __syncthreads();
    if (tid < kMaxRanks) {
        sys_store_release_u64(
            reinterpret_cast<uint64_t*>(s_peer_shm[tid] + 65536 + (b * 8 + rank) * 64), step);
    }
}
template <int PAIR4>
__global__ __launch_bounds__(640, 1) void shm_v5_ar_mhc_decode_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ res_vec,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight_vec,
    uint4* __restrict__ layer_input_vec,
    uint4* __restrict__ aux_out_vec,
    uint64_t* __restrict__ control,
    char* const* __restrict__ rank_shm,
    char* __restrict__ my_hbm,
    char* __restrict__ pt_hbm,
    int64_t slot_stride_bytes,
    int64_t pxb_slot_stride_bytes,
    int rows,
    float norm_eps,
    int write_aux,
    int rank) {
    // Disjoint header/control/slot layout between PAIR4=0 (rows 3..15, <=15 CTAs, 8-peer)
    // and PAIR4=1 (rows 16..128, <=128 CTAs, 4 same-parity peers, 1 token/CTA contiguous b*320):
    //   PAIR4=1 SHM flags: [0,32768) P2 ready, [32768,65536) P3 ready, [65536,98304) done; slots 2..3.
    //   Abort flag:        [98304,98368) (kShmV5AbortOffset).
    //   PAIR4=0 SHM flags: [98368,106560) P2 ready, [106560,114752) done; slots 0..1.
    //   PXB flags:         PAIR4=0 [0,1024); PAIR4=1 [4096,12288) P1, [12288,20480) P4.
    const int b = blockIdx.x, tid = threadIdx.x, parity = rank & 1, pair_id = rank >> 1;
    if (b >= rows) return;

    __shared__ uint64_t s_step;
    __shared__ int s_aborted;
    __shared__ char* s_peer_shm[kMaxRanks];
    __shared__ uint4 s_my_sum[160], s_dx_u4[640];
    __shared__ float s_post[4], s_comb[16], s_pre[4], s_warp_sq[20], s_inv_rms;

    if (tid < kMaxRanks) s_peer_shm[tid] = rank_shm[tid];
    if (tid == 0) {
        const int ctrl_idx = (PAIR4 == 0) ? b : (16 + b);
        const uint64_t ns = control[ctrl_idx] + 1ULL;
        control[ctrl_idx] = ns;
        s_step = ns;
        s_aborted = 0;
    }
    __syncthreads();

    const uint64_t step = s_step;
    const int pxb_slot = static_cast<int>((step - 1ULL) & 1);
    const int slot = (PAIR4 == 0) ? pxb_slot : (2 + pxb_slot);
    char* my_shm = s_peer_shm[rank];
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(my_shm + kShmV5AbortOffset);

    if (step > 2ULL) {
        if constexpr (PAIR4 == 0) {
            if (tid < kMaxRanks && tid != rank
                && !spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + 106560 + (b * 8 + tid) * 64),
                    step - 2ULL,
                    abort_flag)) {
                s_aborted = 1;
            }
        } else {
            if (tid < 4 && tid != pair_id
                && !spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + 65536 + (b * 4 + tid) * 64),
                    step - 2ULL,
                    abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) return;
    }

    constexpr int half_pairs = 160;
    constexpr int quarter_pairs = 40;
    const int64_t pair_base = static_cast<int64_t>(b) * 320;
    const int64_t pxb_off = 131072LL + pxb_slot * pxb_slot_stride_bytes;
    const int64_t half_slot = slot_stride_bytes / 2;
    uint4* pt_in = reinterpret_cast<uint4*>(pt_hbm + pxb_off);
    uint4* pt_red = reinterpret_cast<uint4*>(pt_hbm + pxb_off + pxb_slot_stride_bytes / 2);
    uint4* my_in = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes);
    uint4* my_red = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes + half_slot);
    const uint4* from_pt = reinterpret_cast<const uint4*>(my_hbm + pxb_off);
    const uint4* from_pt_red = reinterpret_cast<const uint4*>(my_hbm + pxb_off + pxb_slot_stride_bytes / 2);

    if (tid < half_pairs) {
        const int p_pt = (parity == 0 ? half_pairs : 0) + tid;
        st_wt_uint4(pt_in + pair_base + p_pt, pack_bf16_pair(input_vec, (pair_base + p_pt) << 1));
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const int64_t pxb_p1_off = (PAIR4 == 0) ? (b * 64LL) : (4096LL + b * 64LL);
        sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + pxb_p1_off), step);
        if (!spin_wait_ge_u64(reinterpret_cast<const uint64_t*>(my_hbm + pxb_p1_off), step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) return;

    if (tid < half_pairs) {
        const int p_my = (parity == 0 ? 0 : half_pairs) + tid;
        const int64_t idx0 = (pair_base + p_my) << 1;
        Pack128Bf16 a0{input_vec[idx0]}, a1{input_vec[idx0 + 1]};
        float v[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __bfloat162float(a0.elems[j]);
            v[8 + j] = __bfloat162float(a1.elems[j]);
        }
        unpack_accum_fp12_bfp7(ld_cv_uint4(from_pt + pair_base + p_my), v);
        const uint4 rq = pack_fp12_bfp7(v);
        s_my_sum[tid] = rq;
        if constexpr (PAIR4 == 0) {
            st_wt_uint4(my_in + pair_base + p_my, rq);
        } else if (tid < pair_id * quarter_pairs || tid >= (pair_id + 1) * quarter_pairs) {
            st_wt_uint4(my_in + pair_base + p_my, rq);
        }
    }
    __syncthreads();
    if (tid == 0) __threadfence_system();
    __syncthreads();

    if constexpr (PAIR4 == 0) {
        if (tid < kMaxRanks) {
            const int dst = (rank + tid) & 7;
            if (dst != rank) {
                sys_store_release_u64(
                    reinterpret_cast<uint64_t*>(s_peer_shm[dst] + 98368 + (b * 8 + rank) * 64), step);
            }
        }
    } else {
        if (tid < 4 && tid != pair_id) {
            const int dst = (tid << 1) | parity;
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[dst] + (b * 4 + pair_id) * 64), step);
        }
    }
    // Preload norm_weight, mHC coefficients, and residual streams while PCIe flags are in flight.
    const int64_t base_r = static_cast<int64_t>(b) * 2560 + tid;
    const int64_t base_x = static_cast<int64_t>(b) * 640 + tid;
    Pack128Bf16 w_pack{norm_weight_vec[tid]};
    const uint4 pre_b0 = res_vec[base_r];
    const uint4 pre_b1 = res_vec[base_r + 640];
    const uint4 pre_b2 = res_vec[base_r + 1280];
    const uint4 pre_b3 = res_vec[base_r + 1920];
    if (tid < 4) {
        s_post[tid] = post_mix[b * 4 + tid];
        s_pre[tid] = pre_mix[b * 4 + tid];
    }
    if (tid < 16) s_comb[tid] = comb_mix[b * 16 + tid];
    if constexpr (PAIR4 == 0) {
        if (tid < kMaxRanks) {
            const int dst = (rank + tid) & 7;
            if (dst != rank &&
                !spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + 98368 + (b * 8 + dst) * 64),
                    step,
                    abort_flag)) {
                s_aborted = 1;
            }
        }
    } else {
        if (tid < 4 && tid != pair_id &&
            !spin_wait_ge_u64(
                reinterpret_cast<const uint64_t*>(my_shm + (b * 4 + tid) * 64),
                step,
                abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) return;

    if constexpr (PAIR4 == 0) {
        if (tid < 320) {
            const int h_par = (tid < 160) ? 0 : 1;
            const int sub_idx = (tid < 160) ? tid : (tid - 160);
            uint4 pkts[4];
            float acc[16] = {0.f};
            Pack128Bf16 o0, o1;
            for (int k = 0; k < 4; ++k) {
                const int q = (pair_id + k) & 3;
                const int src_r = (q << 1) | h_par;
                pkts[q] = (src_r == rank)
                    ? s_my_sum[sub_idx]
                    : ld_cv_uint4(
                        reinterpret_cast<const uint4*>(s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes)
                        + pair_base + tid);
            }
            for (int q = 0; q < 4; ++q) unpack_accum_fp12_bfp7(pkts[q], acc);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0.pairs[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                o1.pairs[j] = __floats2bfloat162_rn(acc[8 + 2 * j], acc[8 + 2 * j + 1]);
            }
            s_dx_u4[tid << 1] = o0.u4;
            s_dx_u4[(tid << 1) + 1] = o1.u4;
        }
        __syncthreads();
        if (tid < kMaxRanks && tid != rank) {
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[tid] + 106560 + (b * 8 + rank) * 64), step);
        }
    } else {
        if (tid < quarter_pairs) {
            const int local_off = pair_id * quarter_pairs + tid;
            const int p_my = (parity == 0 ? 0 : half_pairs) + local_off;
            uint4 pkts[4];
            float acc[16] = {0.f};
            for (int k = 0; k < 4; ++k) {
                const int q = (pair_id + k) & 3;
                const int src_r = (q << 1) | parity;
                pkts[q] = (src_r == rank)
                    ? s_my_sum[local_off]
                    : ld_cv_uint4(
                        reinterpret_cast<const uint4*>(s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes)
                        + pair_base + p_my);
            }
            for (int q = 0; q < 4; ++q) unpack_accum_fp12_bfp7(pkts[q], acc);
            const uint4 rq_red = pack_fp12_bfp7(acc);
            st_wt_uint4(my_red + pair_base + p_my, rq_red);
            st_wt_uint4(pt_red + pair_base + p_my, rq_red);
            unpack_to_bf16_pair(rq_red, s_dx_u4[p_my << 1], s_dx_u4[(p_my << 1) + 1]);
        }
        __syncthreads();
        if (tid == 0) __threadfence_system();
        __syncthreads();

        if (tid < 4 && tid != pair_id) {
            const int dst = (tid << 1) | parity;
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[dst] + 32768 + (b * 4 + pair_id) * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + 32768 + (b * 4 + tid) * 64),
                    step,
                    abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) return;

        if (tid < 3 * quarter_pairs) {
            const int rem_q = tid / quarter_pairs;
            const int q = (pair_id + 1 + rem_q) & 3;
            const int local_off = q * quarter_pairs + (tid - rem_q * quarter_pairs);
            const int p_my = (parity == 0 ? 0 : half_pairs) + local_off;
            const uint4 pkt = ld_cv_uint4(
                reinterpret_cast<const uint4*>(
                    s_peer_shm[(q << 1) | parity] + 131072 + slot * slot_stride_bytes + half_slot)
                + pair_base + p_my);
            st_wt_uint4(pt_red + pair_base + p_my, pkt);
            unpack_to_bf16_pair(pkt, s_dx_u4[p_my << 1], s_dx_u4[(p_my << 1) + 1]);
        }
        __syncthreads();
        // All peer host-SHM reads are complete; release same-parity done flags early.
        if (tid < 4 && tid != pair_id) {
            const int dst = (tid << 1) | parity;
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[dst] + 65536 + (b * 4 + pair_id) * 64), step);
        }
        if (tid == 0) {
            __threadfence_system();
            sys_store_release_u64(reinterpret_cast<uint64_t*>(pt_hbm + 12288 + b * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_hbm + 12288 + b * 64), step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) return;

        if (tid < half_pairs) {
            const int p_pt = ((parity == 0) ? half_pairs : 0) + tid;
            unpack_to_bf16_pair(
                ld_cv_uint4(from_pt_red + pair_base + p_pt),
                s_dx_u4[p_pt << 1],
                s_dx_u4[(p_pt << 1) + 1]);
        }
        __syncthreads();
    }

    Pack128Bf16 dx{s_dx_u4[tid]};
    Pack128Bf16 b0{pre_b0}, b1{pre_b1}, b2{pre_b2}, b3{pre_b3};
    Pack128Bf16 nr0, nr1, nr2, nr3, aux_pack, out_pack;
    float collapsed[8], thread_sq = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float df = __bfloat162float(dx.elems[e]);
        const float r0 = __bfloat162float(b0.elems[e]);
        const float r1 = __bfloat162float(b1.elems[e]);
        const float r2 = __bfloat162float(b2.elems[e]);
        const float r3 = __bfloat162float(b3.elems[e]);
        const __nv_bfloat16 o0 = __float2bfloat16_rn(
            s_post[0] * df + s_comb[0] * r0 + s_comb[4] * r1 + s_comb[8] * r2 + s_comb[12] * r3);
        const __nv_bfloat16 o1 = __float2bfloat16_rn(
            s_post[1] * df + s_comb[1] * r0 + s_comb[5] * r1 + s_comb[9] * r2 + s_comb[13] * r3);
        const __nv_bfloat16 o2 = __float2bfloat16_rn(
            s_post[2] * df + s_comb[2] * r0 + s_comb[6] * r1 + s_comb[10] * r2 + s_comb[14] * r3);
        const __nv_bfloat16 o3 = __float2bfloat16_rn(
            s_post[3] * df + s_comb[3] * r0 + s_comb[7] * r1 + s_comb[11] * r2 + s_comb[15] * r3);
        nr0.elems[e] = o0;
        nr1.elems[e] = o1;
        nr2.elems[e] = o2;
        nr3.elems[e] = o3;
        const float x0 = __bfloat162float(o0);
        const float x1 = __bfloat162float(o1);
        const float x2 = __bfloat162float(o2);
        const float x3 = __bfloat162float(o3);
        if (write_aux) aux_pack.elems[e] = __float2bfloat16_rn((x0 + x1 + x2 + x3) * 0.25f);
        const float val = __bfloat162float(
            __float2bfloat16_rn(s_pre[0] * x0 + s_pre[1] * x1 + s_pre[2] * x2 + s_pre[3] * x3));
        collapsed[e] = val;
        thread_sq += val * val;
    }
    res_vec[base_r] = nr0.u4;
    res_vec[base_r + 640] = nr1.u4;
    res_vec[base_r + 1280] = nr2.u4;
    res_vec[base_r + 1920] = nr3.u4;
    if (write_aux) aux_out_vec[base_x] = aux_pack.u4;

    const float w_sq = warp_reduce_sum(thread_sq);
    const int warp_id = tid >> 5, lane = tid & 31;
    if (lane == 0) s_warp_sq[warp_id] = w_sq;
    __syncthreads();
    if (warp_id == 0) {
        const float acc = warp_reduce_sum((lane < 20) ? s_warp_sq[lane] : 0.0f);
        if (lane == 0) s_inv_rms = rsqrtf(acc * (1.0f / 5120.0f) + norm_eps);
    }
    __syncthreads();
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        out_pack.elems[e] = __float2bfloat16_rn(
            collapsed[e] * s_inv_rms * __bfloat162float(w_pack.elems[e]));
    }
    layer_input_vec[base_x] = out_pack.u4;
}
}  // namespace

torch::Tensor mapped_expert_view(torch::Tensor host) {
    TORCH_CHECK(host.device().is_cpu() && host.is_contiguous() &&
                host.scalar_type() == at::kByte && host.numel() && host.is_pinned(),
                "expected contiguous pinned CPU expert bytes");
    int device = 0;
    XENGINE_CUDA_CHECK(cudaGetDevice(&device));
    void* ptr = nullptr;
    XENGINE_CUDA_CHECK(cudaHostGetDevicePointer(&ptr, host.data_ptr(), 0));
    // Repacked b12x views share this storage through CUDA graph replay.
    return torch::from_blob(ptr, host.sizes(), [host](void*) {},
        torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kUInt8));
}

std::uintptr_t register_mapped_host_cuda(std::uintptr_t host_address, int64_t bytes) {
    void* host = reinterpret_cast<void*>(host_address);
    XENGINE_CUDA_CHECK(cudaHostRegister(
        host, static_cast<size_t>(bytes), cudaHostRegisterMapped));
    void* device = nullptr;
    cudaError_t status = cudaHostGetDevicePointer(&device, host, 0);
    if (status != cudaSuccess) {
        cudaHostUnregister(host);
        XENGINE_CUDA_CHECK(status);
    }
    return reinterpret_cast<std::uintptr_t>(device);
}

void unregister_mapped_host_cuda(std::uintptr_t host_address) {
    XENGINE_CUDA_CHECK(cudaHostUnregister(reinterpret_cast<void*>(host_address)));
}

torch::Tensor alloc_ipc_buffer_cuda(int64_t bytes, torch::Tensor out_ptr_u64) {
    TORCH_CHECK(bytes > 0, "IPC buffer size must be positive");
    TORCH_CHECK(
        !out_ptr_u64.is_cuda() && out_ptr_u64.is_contiguous() &&
            out_ptr_u64.scalar_type() == at::kLong && out_ptr_u64.numel() >= 1,
        "out_ptr_u64 must be a contiguous CPU int64 tensor with numel >= 1");
    void* ptr = nullptr;
    XENGINE_CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(bytes)));
    cudaError_t z_err = cudaMemset(ptr, 0, static_cast<size_t>(bytes));
    if (z_err != cudaSuccess) {
        cudaFree(ptr);
        XENGINE_CUDA_CHECK(z_err);
    }
    XENGINE_CUDA_CHECK(cudaDeviceSynchronize());
    out_ptr_u64.data_ptr<int64_t>()[0] =
        static_cast<int64_t>(reinterpret_cast<std::uintptr_t>(ptr));
    cudaIpcMemHandle_t handle;
    cudaError_t h_err = cudaIpcGetMemHandle(&handle, ptr);
    if (h_err != cudaSuccess) {
        cudaFree(ptr);
        out_ptr_u64.data_ptr<int64_t>()[0] = 0;
        XENGINE_CUDA_CHECK(h_err);
    }
    auto t = torch::empty(
        {static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))},
        torch::dtype(torch::kUInt8));
    std::memcpy(t.data_ptr<uint8_t>(), &handle, sizeof(cudaIpcMemHandle_t));
    return t;
}

std::uintptr_t open_ipc_handle_cuda(torch::Tensor handle_u8) {
    TORCH_CHECK(
        !handle_u8.is_cuda() && handle_u8.is_contiguous() &&
            handle_u8.scalar_type() == at::kByte &&
            handle_u8.numel() == static_cast<int64_t>(sizeof(cudaIpcMemHandle_t)),
        "handle_u8 must be a contiguous CPU uint8 tensor of cudaIpcMemHandle_t size");
    cudaIpcMemHandle_t handle;
    std::memcpy(&handle, handle_u8.data_ptr<uint8_t>(), sizeof(cudaIpcMemHandle_t));
    void* ptr = nullptr;
    XENGINE_CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess));
    return reinterpret_cast<std::uintptr_t>(ptr);
}

void close_ipc_handle_cuda(std::uintptr_t ptr) {
    if (ptr != 0) {
        XENGINE_CUDA_CHECK(cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr)));
    }
}

void free_ipc_buffer_cuda(std::uintptr_t ptr) {
    if (ptr != 0) {
        XENGINE_CUDA_CHECK(cudaFree(reinterpret_cast<void*>(ptr)));
    }
}

void launch_host_mapped_two_shot_cuda(
    const void* input_ptr,
    void* output_ptr,
    int64_t* control_ptr,
    std::uintptr_t host_device_address,
    int64_t data_base_offset,
    int64_t slot_stride_bytes,
    int64_t rank_stride_bytes,
    int64_t num_vecs,
    int rank,
    int world_size,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    host_mapped_two_shot_fused_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        reinterpret_cast<uint64_t*>(control_ptr),
        reinterpret_cast<char*>(host_device_address),
        data_base_offset,
        slot_stride_bytes,
        rank_stride_bytes,
        num_vecs,
        rank,
        world_size);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_shm_v5_allreduce_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* rank_shm_dev_ptrs,
    std::uintptr_t my_hbm_ptr,
    std::uintptr_t pt_hbm_ptr,
    int64_t slot_stride_bytes,
    int64_t pxb_slot_stride_bytes,
    int64_t num_vecs,
    int rank,
    int world_size,
    int blocks,
    int threads,
    int one_shot_max_vecs,
    int64_t pxb_max_vecs,
    int pxb_bfp,
    std::uintptr_t ar_cta_done_ptr,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int64_t small_lim = (pxb_bfp == 1) ? 20480 : 40960;
    const bool small_pxb = (ar_cta_done_ptr == 0 && my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && num_vecs <= small_lim);
    const int launch_blocks = small_pxb ? 8 : blocks;
    const int flag_base = small_pxb ? blocks : 0;
    const int64_t vecs_per_cta = (num_vecs + launch_blocks - 1) / launch_blocks;
    const int capped_threads = threads > 512 ? 512 : threads;
    const int launch_threads = small_pxb
        ? ((pxb_bfp == 1 && num_vecs > 2560 && num_vecs <= 20480) ? 512 : 256)
        : ((capped_threads == 256 && vecs_per_cta > 256) ? 512 : capped_threads);
    shm_v5_allreduce_kernel<<<launch_blocks, launch_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        reinterpret_cast<char* const*>(rank_shm_dev_ptrs),
        reinterpret_cast<char*>(my_hbm_ptr),
        reinterpret_cast<char*>(pt_hbm_ptr),
        slot_stride_bytes,
        pxb_slot_stride_bytes,
        num_vecs,
        rank,
        world_size,
        one_shot_max_vecs,
        pxb_max_vecs,
        flag_base,
        pxb_bfp,
        reinterpret_cast<uint64_t*>(ar_cta_done_ptr));
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_shm_v5_allreduce_add_rmsnorm_cuda(
    const void* input_ptr,
    void* residual_ptr,
    const void* weight_ptr,
    void* normed_out_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* rank_shm_dev_ptrs,
    std::uintptr_t my_hbm_ptr,
    std::uintptr_t pt_hbm_ptr,
    int64_t slot_stride_bytes,
    int64_t pxb_slot_stride_bytes,
    int64_t rows,
    int64_t vecs_per_row,
    float inv_hidden,
    float eps,
    float weight_offset,
    int rank,
    int world_size,
    int blocks,
    int threads,
    int one_shot_max_vecs,
    int64_t pxb_max_vecs,
    int use_cluster,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int64_t num_vecs = rows * vecs_per_row;
    const bool small_pxb = (my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && num_vecs <= 40960);
    const int launch_blocks = small_pxb ? 8 : blocks;
    const int flag_base = small_pxb ? blocks : 0;
    const int64_t vecs_per_cta = (num_vecs + launch_blocks - 1) / launch_blocks;

    if (use_cluster != 0 && rows < launch_blocks && launch_blocks == 8 && (launch_blocks % rows) == 0) {
        int dev = 0;
        XENGINE_CUDA_CHECK(cudaGetDevice(&dev));
        static std::atomic<uint64_t> attr_init_mask{0ULL};
        const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
        if (bit == 0ULL || (attr_init_mask.load(std::memory_order_acquire) & bit) == 0ULL) {
            XENGINE_CUDA_CHECK(cudaFuncSetAttribute(
                shm_v5_ar_add_rmsnorm_cluster8_kernel,
                cudaFuncAttributeNonPortableClusterSizeAllowed,
                1));
            if (bit != 0ULL) {
                attr_init_mask.fetch_or(bit, std::memory_order_release);
            }
        }
        shm_v5_ar_add_rmsnorm_cluster8_kernel<<<8, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(input_ptr),
            reinterpret_cast<uint4*>(residual_ptr),
            reinterpret_cast<const uint4*>(weight_ptr),
            reinterpret_cast<uint4*>(normed_out_ptr),
            control_ptr,
            reinterpret_cast<char* const*>(rank_shm_dev_ptrs),
            slot_stride_bytes,
            rows,
            vecs_per_row,
            inv_hidden,
            eps,
            weight_offset,
            rank,
            world_size,
            flag_base,
            my_hbm_ptr != 0 ? 1 : 0);
        XENGINE_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int capped_threads = threads > 512 ? 512 : threads;
    const int eff_threads = small_pxb ? 256 : capped_threads;
    const int launch_threads =
        (eff_threads == 256 && (vecs_per_cta > 256 || vecs_per_row > 256))
            ? 512
            : eff_threads;
    shm_v5_ar_add_rmsnorm_kernel<<<launch_blocks, launch_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(residual_ptr),
        reinterpret_cast<const uint4*>(weight_ptr),
        reinterpret_cast<uint4*>(normed_out_ptr),
        control_ptr,
        reinterpret_cast<char* const*>(rank_shm_dev_ptrs),
        reinterpret_cast<char*>(my_hbm_ptr),
        reinterpret_cast<char*>(pt_hbm_ptr),
        slot_stride_bytes,
        pxb_slot_stride_bytes,
        rows,
        vecs_per_row,
        inv_hidden,
        eps,
        weight_offset,
        rank,
        world_size,
        one_shot_max_vecs,
        pxb_max_vecs,
        flag_base);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_shm_v5_allgather_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* rank_shm_dev_ptrs,
    std::uintptr_t my_hbm_ptr,
    std::uintptr_t pt_hbm_ptr,
    int64_t slot_stride_bytes,
    int64_t outer_rows,
    int64_t vecs_per_row,
    int rank,
    int world_size,
    int blocks,
    int threads,
    int pxb_bfp,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int64_t num_in_vecs = outer_rows * vecs_per_row;
    const int64_t vecs_per_cta = (num_in_vecs + blocks - 1) / blocks;
    const int capped = threads > 512 ? 512 : threads;
    const int launch_threads = (capped == 256 && vecs_per_cta > 256) ? 512 : capped;
    shm_v5_allgather_kernel<<<blocks, launch_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        reinterpret_cast<char* const*>(rank_shm_dev_ptrs),
        reinterpret_cast<char*>(my_hbm_ptr),
        reinterpret_cast<char*>(pt_hbm_ptr),
        slot_stride_bytes,
        outer_rows,
        vecs_per_row,
        rank,
        world_size,
        pxb_bfp);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_post_collapse_rmsnorm_cuda(
    const void* x_ptr,
    void* residual_ptr,
    const float* post_mix_ptr,
    const float* comb_mix_ptr,
    const float* pre_mix_ptr,
    const void* norm_weight_ptr,
    void* layer_input_ptr,
    void* aux_out_ptr,
    int num_tokens,
    float norm_eps,
    int write_aux,
    int post_only,
    int ar_blocks,
    std::uintptr_t ar_cta_done_ptr,
    std::uintptr_t ar_cta_wait_ptr,
    std::uintptr_t stream_handle) {
    if (num_tokens <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (post_only == 0 && write_aux == 0 && ar_cta_done_ptr == 0 && !sm120_pdl_enabled()
        && num_tokens >= 512 && num_tokens <= 3072) {
        const int grid320 = (num_tokens < 312) ? num_tokens : 312;
        sm120_mhc_post_collapse_rmsnorm_320_kernel<<<grid320, 320, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_ptr),
            reinterpret_cast<uint4*>(residual_ptr),
            post_mix_ptr,
            comb_mix_ptr,
            pre_mix_ptr,
            reinterpret_cast<const uint4*>(norm_weight_ptr),
            reinterpret_cast<uint4*>(layer_input_ptr),
            num_tokens,
            norm_eps);
        XENGINE_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int wave_grid =
        (156 - ar_blocks) < 1 ? 1 : ((156 - ar_blocks) > 128 ? 128 : (156 - ar_blocks));
    const int grid = (ar_cta_done_ptr != 0) ? wave_grid : num_tokens;
    if (ar_cta_done_ptr == 0 && sm120_pdl_enabled()) {
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(grid, 1, 1);
        config.blockDim = dim3(640, 1, 1);
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attr;
        config.numAttrs = 1;
        XENGINE_CUDA_CHECK(cudaLaunchKernelEx(
            &config,
            sm120_mhc_post_collapse_rmsnorm_kernel,
            reinterpret_cast<const uint4*>(x_ptr),
            reinterpret_cast<uint4*>(residual_ptr),
            post_mix_ptr,
            comb_mix_ptr,
            pre_mix_ptr,
            reinterpret_cast<const uint4*>(norm_weight_ptr),
            reinterpret_cast<uint4*>(layer_input_ptr),
            reinterpret_cast<uint4*>(aux_out_ptr),
            norm_eps,
            write_aux,
            post_only,
            num_tokens,
            ar_blocks,
            reinterpret_cast<const uint64_t*>(ar_cta_done_ptr),
            reinterpret_cast<uint64_t*>(ar_cta_wait_ptr)));
        return;
    }
    sm120_mhc_post_collapse_rmsnorm_kernel<<<grid, 640, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_ptr),
        reinterpret_cast<uint4*>(residual_ptr),
        post_mix_ptr,
        comb_mix_ptr,
        pre_mix_ptr,
        reinterpret_cast<const uint4*>(norm_weight_ptr),
        reinterpret_cast<uint4*>(layer_input_ptr),
        reinterpret_cast<uint4*>(aux_out_ptr),
        norm_eps,
        write_aux,
        post_only,
        num_tokens,
        ar_blocks,
        reinterpret_cast<const uint64_t*>(ar_cta_done_ptr),
        reinterpret_cast<uint64_t*>(ar_cta_wait_ptr));
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_sinkhorn_stats_cuda(
    const float* gemm_mul_ptr,
    const float* gemm_sqr_ptr,
    const float* hc_scale_ptr,
    const float* hc_base_ptr,
    float* post_mix_ptr,
    float* comb_mix_ptr,
    float* pre_mix_out_ptr,
    int num_tokens,
    int n_splits,
    float inv_rms_numel,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult,
    int sinkhorn_repeat,
    int save_pre_mix,
    std::uintptr_t stream_handle) {
    if (num_tokens <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    sm120_mhc_sinkhorn_stats_kernel<<<(num_tokens + 3) / 4, 128, 0, stream>>>(
        gemm_mul_ptr,
        gemm_sqr_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        pre_mix_out_ptr,
        num_tokens,
        n_splits,
        inv_rms_numel,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult,
        sinkhorn_repeat,
        save_pre_mix);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_prenorm_sinkhorn_smem_cuda(
    const void* res_ptr, const float* fn_ptr, const float* hc_scale_ptr, const float* hc_base_ptr,
    float* partial_mul_ptr, float* partial_sqr_ptr, int32_t* done_cnt_ptr, float* post_mix_ptr,
    float* comb_mix_ptr, float* pre_mix_out_ptr, int num_tokens, int ring_slot, float inv_rms_numel,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult,
    int sinkhorn_repeat, int save_pre_mix, std::uintptr_t stream_handle) {
    if (num_tokens <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    auto run = [&](auto max_m_tag) {
        constexpr int kMaxM = decltype(max_m_tag)::value;
        const int m_tiles = (num_tokens + kMaxM - 1) / kMaxM;
        const size_t smem = kMaxM * 1280 + kMaxM * 32 + 16;
        sm120_mhc_prenorm_sinkhorn_smem_kernel<kMaxM><<<dim3(32, static_cast<unsigned int>(m_tiles)), 256, smem, stream>>>(
            reinterpret_cast<const uint2*>(res_ptr), reinterpret_cast<const float4*>(fn_ptr),
            hc_scale_ptr, hc_base_ptr, partial_mul_ptr, partial_sqr_ptr, done_cnt_ptr,
            post_mix_ptr, comb_mix_ptr, pre_mix_out_ptr, num_tokens, m_tiles, ring_slot,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat, save_pre_mix);
    };
    if (num_tokens <= 4) run(std::integral_constant<int, 4>{});
    else if (num_tokens <= 8) run(std::integral_constant<int, 8>{});
    else run(std::integral_constant<int, 16>{});
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_ar_mhc_cluster8_cuda(
    const void* x_ptr,
    void* residual_ptr,
    const float* post_mix_ptr,
    const float* comb_mix_ptr,
    const float* pre_mix_ptr,
    const void* norm_weight_ptr,
    void* layer_input_ptr,
    void* aux_out_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* rank_shm_dev_ptrs,
    std::uintptr_t my_hbm_ptr,
    std::uintptr_t pt_hbm_ptr,
    int64_t slot_stride_bytes,
    int64_t pxb_slot_stride_bytes,
    int rows,
    float norm_eps,
    int write_aux,
    int rank,
    int flag_base,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    int dev = 0;
    XENGINE_CUDA_CHECK(cudaGetDevice(&dev));
    static std::atomic<uint64_t> attr_init_mask{0ULL};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if (bit == 0ULL || (attr_init_mask.load(std::memory_order_acquire) & bit) == 0ULL) {
        XENGINE_CUDA_CHECK(cudaFuncSetAttribute(
            shm_v5_ar_mhc_cluster8_kernel,
            cudaFuncAttributeNonPortableClusterSizeAllowed,
            1));
        if (bit != 0ULL) {
            attr_init_mask.fetch_or(bit, std::memory_order_release);
        }
    }
    shm_v5_ar_mhc_cluster8_kernel<<<8, 320, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_ptr),
        reinterpret_cast<uint4*>(residual_ptr),
        post_mix_ptr,
        comb_mix_ptr,
        pre_mix_ptr,
        reinterpret_cast<const uint4*>(norm_weight_ptr),
        reinterpret_cast<uint4*>(layer_input_ptr),
        reinterpret_cast<uint4*>(aux_out_ptr),
        control_ptr,
        reinterpret_cast<char* const*>(rank_shm_dev_ptrs),
        reinterpret_cast<char*>(my_hbm_ptr),
        reinterpret_cast<char*>(pt_hbm_ptr),
        slot_stride_bytes,
        pxb_slot_stride_bytes,
        rows,
        norm_eps,
        write_aux,
        rank,
        flag_base);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}
void launch_ar_mhc_decode_cuda(
    const void* x,
    void* r,
    const float* pm,
    const float* cm,
    const float* pr,
    const void* nw,
    void* li,
    void* ax,
    uint64_t* ct,
    const std::uintptr_t* rs,
    std::uintptr_t mh,
    std::uintptr_t ph,
    int64_t ss,
    int64_t ps,
    int rows,
    float eps,
    int wa,
    int rk,
    std::uintptr_t st) {
    const int grid = rows;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(st);
    auto kern = (rows <= 16) ? shm_v5_ar_mhc_decode_kernel<0> : shm_v5_ar_mhc_decode_kernel<1>;
    kern<<<grid, 640, 0, stream>>>(
        reinterpret_cast<const uint4*>(x),
        reinterpret_cast<uint4*>(r),
        pm,
        cm,
        pr,
        reinterpret_cast<const uint4*>(nw),
        reinterpret_cast<uint4*>(li),
        reinterpret_cast<uint4*>(ax),
        ct,
        reinterpret_cast<char* const*>(rs),
        reinterpret_cast<char*>(mh),
        reinterpret_cast<char*>(ph),
        ss,
        ps,
        rows,
        eps,
        wa,
        rk);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

namespace {

struct alignas(8) ValIdxPair {
    float val;
    int32_t tok;
};

struct alignas(16) Top2Acc {
    float v1;
    int32_t i1;
    float v2;
    int32_t i2;
};

__device__ __forceinline__ void merge_candidate(Top2Acc& acc, float v, int32_t idx) {
    if (idx < 0) {
        return;
    }
    if (acc.i1 < 0 || v > acc.v1 || (v == acc.v1 && idx < acc.i1)) {
        acc.v2 = acc.v1;
        acc.i2 = acc.i1;
        acc.v1 = v;
        acc.i1 = idx;
    } else if (acc.i2 < 0 || v > acc.v2 || (v == acc.v2 && idx < acc.i2)) {
        acc.v2 = v;
        acc.i2 = idx;
    }
}

__device__ __forceinline__ void merge_top2(Top2Acc& acc, const Top2Acc& other) {
    merge_candidate(acc, other.v1, other.i1);
    merge_candidate(acc, other.v2, other.i2);
}

// Deterministic per-row BF16 Top-2 reduction with strict `(val DESC, idx ASC)` tie-breaking.
__global__ void local_top2_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_top2_vals,
    int32_t* __restrict__ out_top2_ids,
    int64_t stride_row,
    int vocab_per_rank) {
    __shared__ Top2Acc s_acc[256];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const __nv_bfloat16* row_ptr = logits + row * stride_row;

    Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
    for (int col = tid; col < vocab_per_rank; col += 256) {
        const float v = __bfloat162float(row_ptr[col]);
        merge_candidate(acc, v, col);
    }
    s_acc[tid] = acc;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_top2(s_acc[tid], s_acc[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_top2_vals[row * 2 + 0] = s_acc[0].v1;
        out_top2_vals[row * 2 + 1] = s_acc[0].v2;
        out_top2_ids[row * 2 + 0] = s_acc[0].i1;
        out_top2_ids[row * 2 + 1] = s_acc[0].i2;
    }
}

// Vectorized 1024-thread (32-warp) 128-bit uint4 BF16 Top-2 reduction with strict deterministic ties.
__global__ __launch_bounds__(1024, 1) void local_top2_bf16_vec1024_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_top2_vals,
    int32_t* __restrict__ out_top2_ids,
    int64_t stride_row,
    int vocab_per_rank) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int n_u4 = vocab_per_rank >> 3;
    const uint4* row_u4 = reinterpret_cast<const uint4*>(logits + row * stride_row);

    Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
    for (int u = tid; u < n_u4; u += 1024) {
        Pack128Bf16 p{row_u4[u]};
        const int base = u << 3;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            merge_candidate(acc, __bfloat162float(p.elems[e]), base + e);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        Top2Acc oth;
        oth.v1 = __shfl_xor_sync(0xFFFFFFFFU, acc.v1, o);
        oth.i1 = __shfl_xor_sync(0xFFFFFFFFU, acc.i1, o);
        oth.v2 = __shfl_xor_sync(0xFFFFFFFFU, acc.v2, o);
        oth.i2 = __shfl_xor_sync(0xFFFFFFFFU, acc.i2, o);
        if (oth.i1 >= 0) merge_candidate(acc, oth.v1, oth.i1);
        if (oth.i2 >= 0) merge_candidate(acc, oth.v2, oth.i2);
    }
    __shared__ Top2Acc s_warp[32];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_warp[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        Top2Acc f = s_warp[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            Top2Acc oth;
            oth.v1 = __shfl_xor_sync(0xFFFFFFFFU, f.v1, o);
            oth.i1 = __shfl_xor_sync(0xFFFFFFFFU, f.i1, o);
            oth.v2 = __shfl_xor_sync(0xFFFFFFFFU, f.v2, o);
            oth.i2 = __shfl_xor_sync(0xFFFFFFFFU, f.i2, o);
            if (oth.i1 >= 0) merge_candidate(f, oth.v1, oth.i1);
            if (oth.i2 >= 0) merge_candidate(f, oth.v2, oth.i2);
        }
        if (lane == 0) {
            out_top2_vals[row * 2 + 0] = f.v1;
            out_top2_vals[row * 2 + 1] = f.v2;
            out_top2_ids[row * 2 + 0] = f.i1;
            out_top2_ids[row * 2 + 1] = f.i2;
        }
    }
}

// Single-kernel fused DSpark Markov step: index_select(w1, prev_tok) + dot(w2_shard) + base_logits + Top-2.
// K = 256 (32 uint4 = 1 uint4 per warp lane), with atomic last-CTA merge across SPLIT_V segments.
template <int SPLIT_V>
__global__ __launch_bounds__(256, 4) void dspark_markov_top2_bf16_kernel(
    const __nv_bfloat16* __restrict__ w1_embed,
    const __nv_bfloat16* __restrict__ w2_shard,
    const __nv_bfloat16* __restrict__ base_logits,
    const int32_t* __restrict__ prev_tok,
    __nv_bfloat16* __restrict__ markov_emb_out,
    float* __restrict__ p_vals,
    int32_t* __restrict__ p_ids,
    int32_t* __restrict__ done_cnt,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int64_t base_row_stride,
    int64_t prev_tok_stride,
    int64_t markov_emb_stride,
    int vocab_per_rank) {
    const int row = blockIdx.y;
    const int seg = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;

    __shared__ uint4 s_vec[32];
    __shared__ Top2Acc s_warp[8];
    __shared__ int s_is_last;

    if (tid < 32) {
        const int tok = prev_tok[static_cast<int64_t>(row) * prev_tok_stride];
        const uint4 v = reinterpret_cast<const uint4*>(
            w1_embed + static_cast<int64_t>(tok) * 256)[tid];
        s_vec[tid] = v;
        if (seg == 0 && markov_emb_out != nullptr) {
            reinterpret_cast<uint4*>(
                markov_emb_out + static_cast<int64_t>(row) * markov_emb_stride)[tid] = v;
        }
    }
    __syncthreads();

    Pack128Bf16 x_p{s_vec[lane]};
    const float2 x0 = __bfloat1622float2(x_p.pairs[0]);
    const float2 x1 = __bfloat1622float2(x_p.pairs[1]);
    const float2 x2 = __bfloat1622float2(x_p.pairs[2]);
    const float2 x3 = __bfloat1622float2(x_p.pairs[3]);

    const int per_seg = (vocab_per_rank + SPLIT_V - 1) / SPLIT_V;
    const int v_start = seg * per_seg;
    const int v_end = min(vocab_per_rank, v_start + per_seg);
    const __nv_bfloat16* base_ptr = base_logits + static_cast<int64_t>(row) * base_row_stride;

    Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
    for (int v = v_start + wid; v < v_end; v += 8) {
        const uint4 w_u4 = __ldcs(
            reinterpret_cast<const uint4*>(w2_shard + static_cast<int64_t>(v) * 256) + lane);
        Pack128Bf16 w_p{w_u4};
        const float2 w0 = __bfloat1622float2(w_p.pairs[0]);
        const float2 w1 = __bfloat1622float2(w_p.pairs[1]);
        const float2 w2 = __bfloat1622float2(w_p.pairs[2]);
        const float2 w3 = __bfloat1622float2(w_p.pairs[3]);
        float dot = x0.x * w0.x + x0.y * w0.y + x1.x * w1.x + x1.y * w1.y
                  + x2.x * w2.x + x2.y * w2.y + x3.x * w3.x + x3.y * w3.y;
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            const float val = __bfloat162float(
                __float2bfloat16_rn(__bfloat162float(base_ptr[v]) + dot));
            merge_candidate(acc, val, v);
        }
    }
    if (lane == 0) s_warp[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        Top2Acc f = s_warp[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_warp[w].i1 >= 0) merge_candidate(f, s_warp[w].v1, s_warp[w].i1);
            if (s_warp[w].i2 >= 0) merge_candidate(f, s_warp[w].v2, s_warp[w].i2);
        }
        const int out_idx = (row * SPLIT_V + seg) * 2;
        p_vals[out_idx + 0] = f.v1;
        p_vals[out_idx + 1] = f.v2;
        p_ids[out_idx + 0] = f.i1;
        p_ids[out_idx + 1] = f.i2;
        __threadfence();
        if (atomicAdd(done_cnt + row, 1) == SPLIT_V - 1) {
            atomicExch(done_cnt + row, 0);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last == 0) return;

    if (wid == 0) {
        Top2Acc acc2{-1.0e38f, -1, -1.0e38f, -1};
        for (int i = lane; i < SPLIT_V; i += 32) {
            const int idx = (row * SPLIT_V + i) * 2;
            const int32_t id0 = __ldcg(p_ids + idx + 0);
            const int32_t id1 = __ldcg(p_ids + idx + 1);
            if (id0 >= 0) merge_candidate(acc2, __ldcg(p_vals + idx + 0), id0);
            if (id1 >= 0) merge_candidate(acc2, __ldcg(p_vals + idx + 1), id1);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            Top2Acc oth;
            oth.v1 = __shfl_xor_sync(0xFFFFFFFFU, acc2.v1, o);
            oth.i1 = __shfl_xor_sync(0xFFFFFFFFU, acc2.i1, o);
            oth.v2 = __shfl_xor_sync(0xFFFFFFFFU, acc2.v2, o);
            oth.i2 = __shfl_xor_sync(0xFFFFFFFFU, acc2.i2, o);
            if (oth.i1 >= 0) merge_candidate(acc2, oth.v1, oth.i1);
            if (oth.i2 >= 0) merge_candidate(acc2, oth.v2, oth.i2);
        }
        if (lane == 0) {
            out_vals[row * 2 + 0] = acc2.v1;
            out_vals[row * 2 + 1] = acc2.v2;
            out_ids[row * 2 + 0] = acc2.i1;
            out_ids[row * 2 + 1] = acc2.i2;
        }
    }
}

__global__ void tp8_argmax_gather_shm_kernel(
    const float* __restrict__ local_top2_vals,
    const int32_t* __restrict__ local_top2_ids,
    int32_t* __restrict__ out_top2_tokens,
    uint32_t* __restrict__ out_top2_logit_bits,
    uint64_t* __restrict__ step_counter,
    char* __restrict__ host_base,
    int64_t num_rows,
    int64_t max_rows_per_step,
    int rank,
    int world_size,
    int vocab_per_rank,
    int write_all_ranks) {
    uint64_t* ready_flags = reinterpret_cast<uint64_t*>(host_base);
    uint64_t* done_flags = reinterpret_cast<uint64_t*>(host_base + 64);
    const uint64_t* abort_flag =
        reinterpret_cast<const uint64_t*>(host_base + kArgmaxAbortOffset);

    __shared__ uint64_t s_step;
    __shared__ int s_aborted;
    if (threadIdx.x == 0) {
        const uint64_t next = step_counter[0] + 1ULL;
        step_counter[0] = next;
        s_step = next;
        s_aborted = 0;
    }
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kNumRingSlots - 1));

    if (step > static_cast<uint64_t>(kNumRingSlots)) {
        const uint64_t min_done = step - static_cast<uint64_t>(kNumRingSlots);
        if (threadIdx.x < world_size) {
            if (!spin_wait_ge_u64(done_flags + threadIdx.x, min_done, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }
    }

    const int64_t pairs_per_rank = max_rows_per_step * 2;
    ValIdxPair* slot_pairs = reinterpret_cast<ValIdxPair*>(host_base + 256)
        + static_cast<int64_t>(slot) * (kMaxRanks * pairs_per_rank);
    ValIdxPair* my_pairs = slot_pairs + static_cast<int64_t>(rank) * pairs_per_rank;

    const int base_tok = rank * vocab_per_rank;
    for (int64_t r = threadIdx.x; r < num_rows; r += blockDim.x) {
        ValIdxPair p0;
        p0.val = local_top2_vals[r * 2 + 0];
        p0.tok = base_tok + local_top2_ids[r * 2 + 0];
        ValIdxPair p1;
        p1.val = local_top2_vals[r * 2 + 1];
        p1.tok = base_tok + local_top2_ids[r * 2 + 1];
        my_pairs[r * 2 + 0] = p0;
        my_pairs[r * 2 + 1] = p1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        sys_store_release_u64(ready_flags + rank, step);
    }
    if (threadIdx.x < world_size) {
        if (!spin_wait_ge_u64(ready_flags + threadIdx.x, step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    if (rank == 0 || write_all_ranks != 0) {
        for (int64_t r = threadIdx.x; r < num_rows; r += blockDim.x) {
            Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
            for (int peer = 0; peer < world_size; ++peer) {
                const int64_t peer_row_base =
                    static_cast<int64_t>(peer) * pairs_per_rank + r * 2;
                const ValIdxPair p0 = slot_pairs[peer_row_base + 0];
                const ValIdxPair p1 = slot_pairs[peer_row_base + 1];
                merge_candidate(acc, p0.val, p0.tok);
                merge_candidate(acc, p1.val, p1.tok);
            }
            out_top2_tokens[r * 2 + 0] = acc.i1;
            out_top2_tokens[r * 2 + 1] = acc.i2;
            out_top2_logit_bits[r * 2 + 0] = __float_as_uint(acc.v1);
            out_top2_logit_bits[r * 2 + 1] = __float_as_uint(acc.v2);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sys_store_release_u64(done_flags + rank, step);
    }
}

__global__ void dspark_verify_prep_kernel(
    const int32_t* __restrict__ out_top2_tokens,
    const int32_t* __restrict__ verify_token_ids,
    const int64_t* __restrict__ verify_positions,
    const int64_t* __restrict__ verify_swa_slots,
    const int64_t* __restrict__ seq_meta,
    int32_t* __restrict__ out_acc_lens,
    int64_t* __restrict__ ctx_slot_mapping,
    int32_t* __restrict__ draft_tokens,
    int64_t* __restrict__ draft_positions,
    int64_t* __restrict__ draft_slot_mapping,
    int32_t* __restrict__ draft_seq_lens,
    int b,
    int width,
    int k,
    int32_t noise_token_id) {
    const int s = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
    if (s >= b) {
        return;
    }
    const int64_t ql64 = seq_meta[s * 4 + 0];
    const int64_t phys_cur = seq_meta[s * 4 + 1];
    const int64_t phys_next = seq_meta[s * 4 + 2];
    const int64_t max_ctx = seq_meta[s * 4 + 3];
    const int v_base = s * width;
    const int d_base = s * k;

    if (ql64 <= 0) {
        out_acc_lens[s] = 0;
        for (int j = 0; j < width; ++j) {
            ctx_slot_mapping[v_base + j] = -1;
        }
        draft_tokens[d_base] = 0;
        for (int j = 1; j < k; ++j) {
            draft_tokens[d_base + j] = noise_token_id;
        }
        for (int j = 0; j < k; ++j) {
            draft_positions[d_base + j] = j;
            draft_slot_mapping[d_base + j] = -1;
        }
        draft_seq_lens[s] = k;
        return;
    }

    const int ql = (ql64 > width) ? width : static_cast<int>(ql64);
    int acc = 1;
    for (int j = 1; j < ql; ++j) {
        const int32_t prev_pred = out_top2_tokens[(v_base + j - 1) * 2 + 0];
        const int32_t cur_inp = verify_token_ids[v_base + j];
        if (prev_pred != cur_inp) {
            break;
        }
        acc = j + 1;
    }
    out_acc_lens[s] = acc;

    for (int j = 0; j < width; ++j) {
        const int64_t p_val = verify_positions[v_base + j];
        if (j < acc && p_val >= 0 && p_val < max_ctx) {
            ctx_slot_mapping[v_base + j] = verify_swa_slots[v_base + j];
        } else {
            ctx_slot_mapping[v_base + j] = -1;
        }
    }

    const int32_t anchor = out_top2_tokens[(v_base + acc - 1) * 2 + 0];
    const int64_t pos_next = verify_positions[v_base + acc - 1] + 1;
    const int64_t base_col = verify_positions[v_base] >> 7;

    draft_tokens[d_base] = anchor;
    for (int j = 1; j < k; ++j) {
        draft_tokens[d_base + j] = noise_token_id;
    }

    const int64_t alloc_limit = (phys_next > 0)
        ? ((base_col + 2) * 128)
        : ((base_col + 1) * 128);
    const int64_t eff_max_ctx = (max_ctx < alloc_limit) ? max_ctx : alloc_limit;

    if (pos_next >= eff_max_ctx) {
        for (int j = 0; j < k; ++j) {
            draft_positions[d_base + j] = j;
            draft_slot_mapping[d_base + j] = -1;
        }
        draft_seq_lens[s] = k;
        return;
    }

    const int64_t end_len = pos_next + k;
    draft_seq_lens[s] = static_cast<int32_t>(
        (end_len < eff_max_ctx) ? end_len : eff_max_ctx);
    for (int j = 0; j < k; ++j) {
        const int64_t q_pos = pos_next + j;
        const int64_t clamped_pos =
            (q_pos < eff_max_ctx) ? q_pos : (eff_max_ctx - 1);
        draft_positions[d_base + j] = (clamped_pos >= 0) ? clamped_pos : j;
        if (q_pos >= 0 && q_pos < eff_max_ctx) {
            const int64_t p_col = q_pos >> 7;
            const int64_t phys_pg = (p_col == base_col)
                ? phys_cur
                : ((p_col == base_col + 1) ? phys_next : -1);
            draft_slot_mapping[d_base + j] =
                (phys_pg > 0) ? (phys_pg * 128 + (q_pos & 127)) : -1;
        } else {
            draft_slot_mapping[d_base + j] = -1;
        }
    }
}

}  // namespace

void launch_local_top2_bf16_cuda(
    const void* logits_bf16,
    float* out_top2_vals,
    int32_t* out_top2_ids,
    int64_t num_rows,
    int64_t stride_row,
    int vocab_per_rank,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if ((vocab_per_rank & 7) == 0 && (stride_row & 7) == 0
        && (reinterpret_cast<std::uintptr_t>(logits_bf16) & 15U) == 0U) {
        local_top2_bf16_vec1024_kernel<<<static_cast<unsigned int>(num_rows), 1024, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
            out_top2_vals,
            out_top2_ids,
            stride_row,
            vocab_per_rank);
    } else {
        local_top2_bf16_kernel<<<static_cast<unsigned int>(num_rows), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
            out_top2_vals,
            out_top2_ids,
            stride_row,
            vocab_per_rank);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_dspark_markov_top2_bf16_cuda(
    const void* w1_embed,
    const void* w2_shard,
    const void* base_logits,
    const int32_t* prev_tok,
    void* markov_emb_out,
    float* p_vals,
    int32_t* p_ids,
    int32_t* done_cnt,
    float* out_vals,
    int32_t* out_ids,
    int num_rows,
    int64_t base_row_stride,
    int64_t prev_tok_stride,
    int64_t markov_emb_stride,
    int vocab_per_rank,
    std::uintptr_t stream_handle) {
    if (num_rows <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (num_rows <= 4) {
        dspark_markov_top2_bf16_kernel<156><<<dim3(156, static_cast<unsigned int>(num_rows)), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(w1_embed),
            reinterpret_cast<const __nv_bfloat16*>(w2_shard),
            reinterpret_cast<const __nv_bfloat16*>(base_logits),
            prev_tok,
            reinterpret_cast<__nv_bfloat16*>(markov_emb_out),
            p_vals,
            p_ids,
            done_cnt,
            out_vals,
            out_ids,
            base_row_stride,
            prev_tok_stride,
            markov_emb_stride,
            vocab_per_rank);
    } else {
        dspark_markov_top2_bf16_kernel<64><<<dim3(64, static_cast<unsigned int>(num_rows)), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(w1_embed),
            reinterpret_cast<const __nv_bfloat16*>(w2_shard),
            reinterpret_cast<const __nv_bfloat16*>(base_logits),
            prev_tok,
            reinterpret_cast<__nv_bfloat16*>(markov_emb_out),
            p_vals,
            p_ids,
            done_cnt,
            out_vals,
            out_ids,
            base_row_stride,
            prev_tok_stride,
            markov_emb_stride,
            vocab_per_rank);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_tp8_argmax_gather_shm_cuda(
    const float* local_top2_vals,
    const int32_t* local_top2_ids,
    int32_t* out_top2_tokens,
    uint32_t* out_top2_logit_bits,
    uint64_t* step_counter,
    std::uintptr_t host_device_address,
    int64_t num_rows,
    int64_t max_rows_per_step,
    int rank,
    int world_size,
    int vocab_per_rank,
    int write_all_ranks,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    tp8_argmax_gather_shm_kernel<<<1, 128, 0, stream>>>(
        local_top2_vals,
        local_top2_ids,
        out_top2_tokens,
        out_top2_logit_bits,
        step_counter,
        reinterpret_cast<char*>(host_device_address),
        num_rows,
        max_rows_per_step,
        rank,
        world_size,
        vocab_per_rank,
        write_all_ranks);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_dspark_verify_prep_cuda(
    const int32_t* out_top2_tokens,
    const int32_t* verify_token_ids,
    const int64_t* verify_positions,
    const int64_t* verify_swa_slots,
    const int64_t* seq_meta,
    int32_t* out_acc_lens,
    int64_t* ctx_slot_mapping,
    int32_t* draft_tokens,
    int64_t* draft_positions,
    int64_t* draft_slot_mapping,
    int32_t* draft_seq_lens,
    int b,
    int width,
    int k,
    int32_t noise_token_id,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const unsigned int blocks = static_cast<unsigned int>((b + 127) / 128);
    dspark_verify_prep_kernel<<<blocks, 128, 0, stream>>>(
        out_top2_tokens,
        verify_token_ids,
        verify_positions,
        verify_swa_slots,
        seq_meta,
        out_acc_lens,
        ctx_slot_mapping,
        draft_tokens,
        draft_positions,
        draft_slot_mapping,
        draft_seq_lens,
        b,
        width,
        k,
        noise_token_id);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}


// ---------------------------------------------------------------------------
// Dual-Socket Hierarchical `shm_v5` AllReduce (8-rank CNS: {0..3} <-> {4..7})
// and Fused Qwen4 4-Stream `hc_combine_and_grouped_rmsnorm` Epilogue.
// ---------------------------------------------------------------------------
namespace {

constexpr int64_t kShmV5HierP2FlagOffset = 102400;  // 98304 + 4096, < 131072

__device__ __forceinline__ uint4 sum4_intra_socket_vecs(
    const uint4* __restrict__ input_vec,
    char* const* __restrict__ s_peer_shm,
    int slot,
    int64_t slot_stride_bytes,
    int64_t idx,
    int rank,
    int sock_base) {
    uint4 v0, v1, v2, v3;
    const int r0 = sock_base + 0;
    const int r1 = sock_base + 1;
    const int r2 = sock_base + 2;
    const int r3 = sock_base + 3;
    v0 = (r0 == rank) ? input_vec[idx]
                      : ld_cv_uint4(reinterpret_cast<const uint4*>(s_peer_shm[r0] + 131072 + slot * slot_stride_bytes) + idx);
    v1 = (r1 == rank) ? input_vec[idx]
                      : ld_cv_uint4(reinterpret_cast<const uint4*>(s_peer_shm[r1] + 131072 + slot * slot_stride_bytes) + idx);
    v2 = (r2 == rank) ? input_vec[idx]
                      : ld_cv_uint4(reinterpret_cast<const uint4*>(s_peer_shm[r2] + 131072 + slot * slot_stride_bytes) + idx);
    v3 = (r3 == rank) ? input_vec[idx]
                      : ld_cv_uint4(reinterpret_cast<const uint4*>(s_peer_shm[r3] + 131072 + slot * slot_stride_bytes) + idx);
    Pack128Bf16 p0, p1, p2, p3, out;
    p0.u4 = v0;
    p1.u4 = v1;
    p2.u4 = v2;
    p3.u4 = v3;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __bfloat1622float2(p0.pairs[j]);
        float2 b = __bfloat1622float2(p1.pairs[j]);
        float2 c = __bfloat1622float2(p2.pairs[j]);
        float2 d = __bfloat1622float2(p3.pairs[j]);
        out.pairs[j] = __floats2bfloat162_rn(a.x + b.x + c.x + d.x, a.y + b.y + c.y + d.y);
    }
    return out.u4;
}

__device__ __forceinline__ uint4 add2_bf16_vecs(uint4 a_u4, uint4 b_u4) {
    Pack128Bf16 pa, pb, out;
    pa.u4 = a_u4;
    pb.u4 = b_u4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __bfloat1622float2(pa.pairs[j]);
        float2 b = __bfloat1622float2(pb.pairs[j]);
        out.pairs[j] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    }
    return out.u4;
}

__device__ __forceinline__ void signal_hier2s_done(
    char* const* __restrict__ s_peer_shm,
    int b,
    int rank,
    int sock_base,
    int partner,
    uint64_t step) {
    if (threadIdx.x < 5) {
        const int dst = (threadIdx.x < 4) ? (sock_base + static_cast<int>(threadIdx.x)) : partner;
        uint64_t* peer_done = reinterpret_cast<uint64_t*>(
            s_peer_shm[dst] + 65536 + (b * 8 + rank) * 64);
        sys_store_release_u64(peer_done, step);
    }
}

__device__ __forceinline__ bool wait_hier2s_done(
    char* my_shm,
    int b,
    int sock_base,
    int partner,
    uint64_t min_done,
    const uint64_t* abort_flag) {
    if (threadIdx.x < 5) {
        const int src = (threadIdx.x < 4) ? (sock_base + static_cast<int>(threadIdx.x)) : partner;
        const uint64_t* my_done = reinterpret_cast<const uint64_t*>(
            my_shm + 65536 + (b * 8 + src) * 64);
        if (!spin_wait_ge_u64(my_done, min_done, abort_flag)) {
            return false;
        }
    }
    return true;
}

__global__ __launch_bounds__(512, 1) void shm_v5_allreduce_hier2s_kernel(
    const uint4* __restrict__ input_vec,
    uint4* __restrict__ output_vec,
    uint64_t* __restrict__ control,
    char* const* __restrict__ rank_shm,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank,
    int flag_base,
    int use_3stage) {
    const int b_local = blockIdx.x;
    const int b = flag_base + b_local;
    const int sock_base = rank & 4;
    const int local_idx = rank & 3;
    const int partner = rank ^ 4;

    __shared__ uint64_t s_step;
    __shared__ int s_aborted;
    __shared__ char* s_peer_shm[kMaxRanks];
    if (threadIdx.x < 8) {
        s_peer_shm[threadIdx.x] = rank_shm[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const uint64_t ns = control[b] + 1ULL;
        control[b] = ns;
        s_step = ns;
        s_aborted = 0;
    }
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = (flag_base > 0 ? 2 : 0) + static_cast<int>((step - 1ULL) & 1);
    constexpr uint64_t ring_depth = 2ULL;
    char* my_shm = s_peer_shm[rank];
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(my_shm + kShmV5AbortOffset);

    if (step > ring_depth) {
        if (!wait_hier2s_done(my_shm, b, sock_base, partner, step - ring_depth, abort_flag)) {
            s_aborted = 1;
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }
    }

    const int64_t c_begin = (num_vecs * b_local) / gridDim.x;
    const int64_t c_end = (num_vecs * (b_local + 1)) / gridDim.x;
    const int64_t c_len = c_end - c_begin;
    const int64_t half_slot = slot_stride_bytes / 2;
    uint4* my_in = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes);
    uint4* my_red = reinterpret_cast<uint4*>(my_shm + 131072 + slot * slot_stride_bytes + half_slot);

    // Stage 1: Write local input to NUMA-local SHM + intra-socket 4-rank barrier.
    for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
        st_wt_uint4(my_in + idx, input_vec[idx]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int peer = sock_base + static_cast<int>(threadIdx.x);
        sys_store_release_u64(
            reinterpret_cast<uint64_t*>(s_peer_shm[peer] + (b * 8 + rank) * 64), step);
        if (!spin_wait_ge_u64(
                reinterpret_cast<const uint64_t*>(my_shm + (b * 8 + peer) * 64), step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    if (!use_3stage || c_len < 4) {
        // 2-Stage: reduce full CTA slice across 4 intra-socket ranks -> exchange with 1 partner (r^4).
        // Keep `s4` in register (when `c_len <= blockDim.x`) or local GPU HBM (`output_vec`) so Stage 3
        // NEVER reads `my_red` back over PCIe from host RAM!
        uint4 reg_s4 = make_uint4(0, 0, 0, 0);
        if (c_len <= blockDim.x) {
            if (threadIdx.x < c_len) {
                const int64_t idx = c_begin + threadIdx.x;
                reg_s4 = sum4_intra_socket_vecs(
                    input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, sock_base);
                st_wt_uint4(my_red + idx, reg_s4);
            }
        } else {
            for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
                const uint4 s4 = sum4_intra_socket_vecs(
                    input_vec, s_peer_shm, slot, slot_stride_bytes, idx, rank, sock_base);
                output_vec[idx] = s4;
                st_wt_uint4(my_red + idx, s4);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            sys_store_release_u64(
                reinterpret_cast<uint64_t*>(s_peer_shm[partner] + kShmV5HierP2FlagOffset + b * 64), step);
            if (!spin_wait_ge_u64(
                    reinterpret_cast<const uint64_t*>(my_shm + kShmV5HierP2FlagOffset + b * 64),
                    step, abort_flag)) {
                s_aborted = 1;
            }
        }
        __syncthreads();
        if (s_aborted) {
            return;
        }
        const uint4* partner_red = reinterpret_cast<const uint4*>(
            s_peer_shm[partner] + 131072 + slot * slot_stride_bytes + half_slot);
        if (c_len <= blockDim.x) {
            if (threadIdx.x < c_len) {
                const int64_t idx = c_begin + threadIdx.x;
                output_vec[idx] = add2_bf16_vecs(reg_s4, ld_cv_uint4(partner_red + idx));
            }
        } else {
            for (int64_t idx = c_begin + threadIdx.x; idx < c_end; idx += blockDim.x) {
                const uint4 loc = output_vec[idx];
                const uint4 rem = ld_cv_uint4(partner_red + idx);
                output_vec[idx] = add2_bf16_vecs(loc, rem);
            }
        }
        __syncthreads();
        signal_hier2s_done(s_peer_shm, b, rank, sock_base, partner, step);
        return;
    }

    // 3-Stage: Intra-socket 4-way reduce-scatter -> Cross-socket 1-partner exchange (1/4 tensor over UPI!) -> Intra-socket 4-way allgather.
    const int64_t q_max = (c_len + 3) / 4;
    const int64_t q_begin = c_begin + (c_len * local_idx) / 4;
    const int64_t q_end = c_begin + (c_len * (local_idx + 1)) / 4;
    const int64_t q_len = q_end - q_begin;
    uint4* my_partial = my_red + c_begin;
    uint4* my_final = my_red + c_begin + q_max;

    uint4 reg_q4 = make_uint4(0, 0, 0, 0);
    if (q_len <= blockDim.x) {
        if (threadIdx.x < q_len) {
            reg_q4 = sum4_intra_socket_vecs(
                input_vec, s_peer_shm, slot, slot_stride_bytes, q_begin + threadIdx.x, rank, sock_base);
            st_wt_uint4(my_partial + threadIdx.x, reg_q4);
        }
    } else {
        for (int64_t i = threadIdx.x; i < q_len; i += blockDim.x) {
            const uint4 s4 = sum4_intra_socket_vecs(
                input_vec, s_peer_shm, slot, slot_stride_bytes, q_begin + i, rank, sock_base);
            output_vec[q_begin + i] = s4;
            st_wt_uint4(my_partial + i, s4);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        sys_store_release_u64(
            reinterpret_cast<uint64_t*>(s_peer_shm[partner] + kShmV5HierP2FlagOffset + b * 64), step);
        if (!spin_wait_ge_u64(
                reinterpret_cast<const uint64_t*>(my_shm + kShmV5HierP2FlagOffset + b * 64),
                step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    const uint4* partner_partial = reinterpret_cast<const uint4*>(
        s_peer_shm[partner] + 131072 + slot * slot_stride_bytes + half_slot) + c_begin;
    if (q_len <= blockDim.x) {
        if (threadIdx.x < q_len) {
            const uint4 fin = add2_bf16_vecs(reg_q4, ld_cv_uint4(partner_partial + threadIdx.x));
            output_vec[q_begin + threadIdx.x] = fin;
            st_wt_uint4(my_final + threadIdx.x, fin);
        }
    } else {
        for (int64_t i = threadIdx.x; i < q_len; i += blockDim.x) {
            const uint4 loc = output_vec[q_begin + i];
            const uint4 rem = ld_cv_uint4(partner_partial + i);
            const uint4 fin = add2_bf16_vecs(loc, rem);
            output_vec[q_begin + i] = fin;
            st_wt_uint4(my_final + i, fin);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int peer = sock_base + static_cast<int>(threadIdx.x);
        sys_store_release_u64(
            reinterpret_cast<uint64_t*>(s_peer_shm[peer] + 32768 + (b * 8 + rank) * 64), step);
        if (!spin_wait_ge_u64(
                reinterpret_cast<const uint64_t*>(my_shm + 32768 + (b * 8 + peer) * 64), step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    // Interleave loads across all 3 intra-socket peers when quarters have equal length (`c_len % 4 == 0`)
    // to keep 3x more PCIe read transactions in flight per warp!
    if ((c_len & 3) == 0) {
        const int64_t ql = c_len >> 2;
        const int q0 = (local_idx + 1) & 3;
        const int q1 = (local_idx + 2) & 3;
        const int q2 = (local_idx + 3) & 3;
        const uint4* f0 = reinterpret_cast<const uint4*>(
            s_peer_shm[sock_base + q0] + 131072 + slot * slot_stride_bytes + half_slot) + c_begin + q_max;
        const uint4* f1 = reinterpret_cast<const uint4*>(
            s_peer_shm[sock_base + q1] + 131072 + slot * slot_stride_bytes + half_slot) + c_begin + q_max;
        const uint4* f2 = reinterpret_cast<const uint4*>(
            s_peer_shm[sock_base + q2] + 131072 + slot * slot_stride_bytes + half_slot) + c_begin + q_max;
        uint4* o0 = output_vec + c_begin + q0 * ql;
        uint4* o1 = output_vec + c_begin + q1 * ql;
        uint4* o2 = output_vec + c_begin + q2 * ql;
        for (int64_t i = threadIdx.x; i < ql; i += blockDim.x) {
            const uint4 v0 = ld_cv_uint4(f0 + i);
            const uint4 v1 = ld_cv_uint4(f1 + i);
            const uint4 v2 = ld_cv_uint4(f2 + i);
            o0[i] = v0;
            o1[i] = v1;
            o2[i] = v2;
        }
    } else {
        for (int q = 0; q < 4; ++q) {
            if (q == local_idx) continue;
            const int src_r = sock_base + q;
            const int64_t qb = c_begin + (c_len * q) / 4;
            const int64_t qe = c_begin + (c_len * (q + 1)) / 4;
            const int64_t ql = qe - qb;
            const uint4* src_final = reinterpret_cast<const uint4*>(
                s_peer_shm[src_r] + 131072 + slot * slot_stride_bytes + half_slot) + c_begin + q_max;
            for (int64_t i = threadIdx.x; i < ql; i += blockDim.x) {
                output_vec[qb + i] = ld_cv_uint4(src_final + i);
            }
        }
    }
    __syncthreads();
    signal_hier2s_done(s_peer_shm, b, rank, sock_base, partner, step);
}


}  // namespace

void launch_shm_v5_allreduce_hier2s_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* rank_shm_dev_ptrs,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank,
    int launch_blocks,
    int threads,
    int flag_base,
    int use_3stage,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int capped = threads > 512 ? 512 : threads;
    shm_v5_allreduce_hier2s_kernel<<<launch_blocks, capped, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        reinterpret_cast<char* const*>(rank_shm_dev_ptrs),
        slot_stride_bytes,
        num_vecs,
        rank,
        flag_base,
        use_3stage);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}
